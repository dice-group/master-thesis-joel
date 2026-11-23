"""Protect the scientific LR selection and fresh/common-stream contract."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

from multilingual_megatron.experiments.studies.stage2_training.lr_calibration import collect_parallel
from multilingual_megatron.experiments.studies.stage2_training.lr_calibration import digest
from multilingual_megatron.experiments.studies.stage2_training.lr_calibration import followup_candidates
from multilingual_megatron.experiments.studies.stage2_training.lr_calibration import ordered_candidates
from multilingual_megatron.experiments.studies.stage2_training.lr_calibration import overrides
from multilingual_megatron.experiments.studies.stage2_training.lr_calibration import select_rate
from multilingual_megatron.experiments.studies.stage2_training.lr_calibration import sha256_file
from multilingual_megatron.experiments.studies.stage2_training.lr_calibration import write


class NativeCalibrationTest(unittest.TestCase):
    def test_launcher_uses_embedded_site_settings_without_changing_training_arguments(self):
        import tempfile
        from unittest.mock import patch
        from multilingual_megatron.experiments.studies.stage2_training.lr_calibration import _execute
        from multilingual_megatron.experiments.studies.stage2_training.lr_calibration import load_launcher_profile

        module = "multilingual_megatron.experiments.studies.stage2_training.lr_calibration"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "launcher.json"
            profile = {"schema": "stage2_native_launcher/v1", "module_init": "/example modules/init.sh",
                       "master_ports": {"qwen": 51001, "deepseek": 51002}}
            write(path, profile)
            launcher = load_launcher_profile(root, {"launcher_profile": "launcher.json"})
            self.assertEqual(launcher["source"]["sha256"], sha256_file(path))
            # A later profile edit must not silently change a prepared launch.
            write(path, dict(profile, module_init="/different/init.sh"))
            for family, port in profile["master_ports"].items():
                bundle = {"root": str(root), "source": "/example/source", "family_name": family,
                          "bundle_sha256": "fixture", "launcher": launcher,
                          "profile": {"runtime_root": "/example/runtime", "environment": {},
                                      "modules": ["CUDA/test"], "conda_env": "/example/python"},
                          "config": {"local_tmp_root": "/tmp", "slurm": {"gpu_type": "h100", "cpus": 128}}}
                arguments = ["--recipe", family, "--overrides-json", "/example/unchanged.json"]
                with patch.dict(os.environ, SLURM_JOB_ID="123", SLURM_JOB_NODELIST="node0", SLURM_GPUS_ON_NODE="4"), \
                        patch(module + ".subprocess.check_output", return_value="node0\n"), \
                        patch(module + ".subprocess.run", return_value=SimpleNamespace(returncode=0)):
                    output = _execute(bundle, family, arguments)
                launch = json.loads((output / "launch.json").read_text())
                self.assertIn(f"--master_port={port}", launch["command"])
                self.assertEqual(launch["command"][-len(arguments):], arguments)
                self.assertIn("source '/example modules/init.sh'", launch["srun"][-1])
                self.assertNotIn("/different/init.sh", launch["srun"][-1])
            write(path, dict(profile, master_ports={"qwen": 0, "deepseek": 51002}))
            with self.assertRaisesRegex(ValueError, "Invalid native launcher"):
                load_launcher_profile(root, {"launcher_profile": "launcher.json"})

    def test_retry_scores_are_matched_by_lr_and_require_exact_membership(self):
        rates = [.00015, .0002, .0003, .00045, .000675, .001, .0015]
        rows = [{"peak_lr": r, "macro_bits_per_utf8_byte": v} for r, v in
                zip(rates, [1.546, 1.541, 1.535, 1.500, 1.49, 1.514, 1.507])]
        arrival = rows[:4] + rows[5:] + rows[4:5]
        ordered = ordered_candidates(rates, arrival)
        self.assertEqual(ordered, rows)
        self.assertEqual(select_rate(rates, [x["macro_bits_per_utf8_byte"] for x in ordered], .001)
                         ["selected_peak_lr"], .000675)
        for bad in (arrival[:-1], arrival + rows[:1], arrival[:-1] + [{"peak_lr": .002}]):
            with self.assertRaises(ValueError):
                ordered_candidates(rates, bad)

    def test_tensor_ipc_uses_the_short_temporary_directory(self):
        import tempfile
        from unittest.mock import patch
        from multilingual_megatron.experiments.studies.stage2_training.lr_runtime import _dataloader_ipc_check
        with tempfile.TemporaryDirectory(prefix="s2_ipc_", dir="/tmp") as directory:
            with patch.object(tempfile, "tempdir", directory):
                result = _dataloader_ipc_check()
            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["tmpdir"], directory)
            self.assertEqual(result["tensor_items"], 8)

    def test_real_chained_optimizer_inspection_visits_all_components(self):
        # Import the pinned MCore API through the normal CPU-compatible Bridge
        # entrypoint. Its .optimizer property raised in the failed GPU run.
        repo = Path(__file__).resolve().parents[1]
        runtime = json.loads((repo / "configs/scaling_law/multilingual_moe_ab_v2/workflow_runtime.json").read_text())
        from unittest.mock import patch
        with patch.dict(os.environ, runtime["training"]["runtime_env"]):
            from multilingual_megatron.pipeline.backends.megatron_bridge import run_study_bridge_recipe  # noqa: F401
            from megatron.core.optimizer.optimizer import ChainedOptimizer
            import torch
            from multilingual_megatron.experiments.studies.stage2_training.lr_runtime import _moment_dtypes

            children = []
            for dtype in (torch.float32, torch.bfloat16):
                parameter = torch.nn.Parameter(torch.ones(3, dtype=dtype))
                adam = torch.optim.Adam([parameter])
                parameter.sum().backward()
                adam.step()
                children.append(SimpleNamespace(optimizer=adam))
            chain = ChainedOptimizer.__new__(ChainedOptimizer)
            chain.chained_optimizers = children
            # Prove that this is the exact compatibility property that failed.
            with self.assertRaises(AssertionError):
                _ = chain.optimizer
            expected = {"exp_avg": ["torch.bfloat16", "torch.float32"],
                        "exp_avg_sq": ["torch.bfloat16", "torch.float32"]}
            self.assertEqual(_moment_dtypes(chain), expected)
            # Nested wrappers and repeated references must neither fail nor omit
            # one of the actual moment precisions.
            self.assertEqual(_moment_dtypes(SimpleNamespace(optimizer=chain)), expected)
            chain.chained_optimizers = []
            self.assertEqual(_moment_dtypes(chain), {"exp_avg": [], "exp_avg_sq": []})

    def test_selection_requires_complete_finite_scores_and_interior_winner(self):
        rates = [0.00015, 0.0002, 0.0003]
        for scores in ([1.0, 0.9], [1.0, float("nan"), 0.9]):
            with self.assertRaises(ValueError):
                select_rate(rates, scores, 0.001)
        self.assertEqual(select_rate(rates, [1, 0.9, 0.8], 0.001)["status"], "boundary_followup_required")
        result = select_rate(rates, [1, 0.8005, 0.8], 0.001)
        self.assertEqual(result["selected_peak_lr"], 0.0002)

    def test_probes_share_data_schedule_and_start_fresh(self):
        repo = Path(__file__).resolve().parents[1]
        config = json.loads((repo / "configs/stage2/calibration/native_lr_20260908.json").read_text())
        for name, family in config["families"].items():
            bundle = {"config": config, "family": family, "family_name": name, "root": "/tmp/calibration",
                      "training_blend": [["native_prefix"], [1.0]],
                      "profile": {"command": ["train.train_iters=142", "checkpoint.load=/old/checkpoint"]}}
            low = overrides(bundle, "lr_1", family["rates"][0])
            high = overrides(bundle, "lr_3", family["rates"][2])
            for setting in (low, high):
                self.assertIsNone(setting["checkpoint.load"])
                self.assertEqual(setting["train.train_iters"], 2048)
                self.assertEqual(setting["scheduler.lr_warmup_iters"], 496)
                self.assertEqual(setting["scheduler.lr_wsd_decay_iters"], 0)
            differences = {key for key in low if low[key] != high[key]}
            self.assertEqual(differences, {"optimizer.lr", "optimizer.min_lr", "checkpoint.save"})
            prefix = overrides(bundle, "preflight_optimized", family["rates"][1])
            resume = overrides(bundle, "preflight_resume", family["rates"][1], resume=True)
            self.assertEqual(prefix["dataset.blend"], resume["dataset.blend"])
            self.assertEqual(prefix["train.train_iters"], resume["train.train_iters"])
            self.assertEqual(prefix["checkpoint.save"], resume["checkpoint.load"])

    def test_parallel_followup_preserves_old_scores_and_never_selects_with_missing_trials(self):
        from copy import deepcopy
        import tempfile
        from unittest.mock import patch
        module = "multilingual_megatron.experiments.studies.stage2_training.lr_calibration"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = {"root": str(root / "base"), "source": str(root / "old_source"),
                    "family_name": "qwen", "family": {"rates": [0.00015, 0.0002, 0.0003], "geometry": "fixed"},
                    "profile": {}, "training_blend": [], "raw_manifest": "fixed", "inputs": {}, "runtime_hashes": {},
                    "source_hashes": {str(root / "old_source/runtime.py"): "unchanged"},
                    "config": {key: 1 for key in ("seed", "steps", "warmup_steps", "global_batch_size",
                               "micro_batch_size", "sequence_length", "tie_relative_tolerance", "scoring_relative_tolerance")}}
            base["bundle_sha256"] = digest(base)
            base_path = root / "base/bundle.json"
            write(base_path, base)
            selection = select_rate(base["family"]["rates"], [1.5, 1.4, 1.3], .001)
            selection["bundle_sha256"] = base["bundle_sha256"]
            selection_path = root / "base/lr_selection.json"
            write(selection_path, selection)
            preflight = root / "base/preflight.json"
            write(preflight, {"status": "passed"})
            current = deepcopy(base)
            current.update(root=str(root / "new"), source=str(root / "new_source"))
            current["source_hashes"] = {str(root / "new_source/runtime.py"): "unchanged"}
            current["family"]["rates"] += [.00045, .000675, .001]
            current["config"]["followup"] = {
                "base_bundle": str(base_path), "base_bundle_sha256": sha256_file(base_path),
                "selection": str(selection_path), "selection_sha256": sha256_file(selection_path),
                "preflight_sha256": sha256_file(preflight)}
            self.assertEqual(followup_candidates(current), selection["candidates"])
            for change in ("runtime", "seed", "interior_rate"):
                changed = deepcopy(current)
                if change == "runtime":
                    changed["source_hashes"][str(root / "new_source/runtime.py")] = "different"
                elif change == "seed":
                    changed["config"]["seed"] = 2
                else:
                    changed["family"]["rates"][-1] = .00025
                with self.assertRaises(ValueError):
                    followup_candidates(changed)
            current["parallel_workers"] = [{"index": i + 3, "peak_lr": lr, "root": str(root / f"worker_{i}")}
                                             for i, lr in enumerate([.00045, .000675, .001])]
            current_path = root / "new/bundle.json"
            write(current_path, current)
            # Engine/file verification needs the production checkout; isolate that
            # transport layer while exercising actual inheritance and aggregation.
            with patch(module + ".verify_bundle"):
                result = collect_parallel(current_path)
            self.assertEqual(result["status"], "incomplete")
            self.assertIsNone(result["selected_peak_lr"])
            self.assertEqual(len(result["failures"]), 3)
            self.assertEqual(result["candidates"], selection["candidates"])


if __name__ == "__main__":
    unittest.main()
