"""Protect the two-endpoint schedule, common data stream, and saved evidence."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from multilingual_megatron.experiments.studies.stage2_training.production import make_plan
from multilingual_megatron.experiments.studies.stage2_training.production import training_overrides
from multilingual_megatron.experiments.studies.stage2_training.production import prune_recovery_states
from multilingual_megatron.experiments.studies.stage2_training.production import allocation_costs
from multilingual_megatron.experiments.studies.stage2_training.production import run_allocation
from multilingual_megatron.experiments.studies.stage2_training.production import write


class FinalTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo = Path(__file__).resolve().parents[1]
        cls.cfg = json.loads((repo / "configs/stage2/qwen3_l33/final_training_20260911.json").read_text())
        cls.deepseek_cfg = json.loads((repo / "configs/stage2/deepseek_v3_mla_moe/final_training_20260911.json").read_text())
        env = json.loads((repo / "configs/scaling_law/multilingual_moe_ab_v2/workflow_runtime.json").read_text())
        cls.environment = patch.dict(os.environ, env["training"]["runtime_env"])
        cls.environment.start()
        from multilingual_megatron.pipeline.backends.megatron_bridge import run_study_bridge_recipe  # noqa: F401
        from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
        from megatron.bridge.data.loaders import get_train_valid_test_num_samples
        cls.scheduler = OptimizerParamScheduler
        cls.sample_counts = staticmethod(get_train_valid_test_num_samples)

    @classmethod
    def tearDownClass(cls):
        cls.environment.stop()

    def plan(self):
        return make_plan(self.cfg, {"slow_step_seconds": 2.75, "median_step_seconds": 2.69,
            "fast_step_seconds": 2.68, "initial_overhead_including_save_seconds": 117,
            "resume_overhead_including_save_seconds": 118})

    def test_checkpoint_plan_fits_budget_and_preserves_one_sample_horizon(self):
        plan = self.plan()
        self.assertEqual([plan["milestones"][f"tokens_{p}pct"]["step"] for p in (25, 50, 75, 100)],
                         [65805, 131610, 197415, 263220])
        self.assertLessEqual(plan["conservative_forecast"]["endpoint_gpu_hours"]["compute"], 475)
        self.assertEqual(plan["compute_endpoint_steps"] % 20, 0)
        bundle = {"root": "/tmp/production", "production": {"plan": plan}, "config": {
            "steps": plan["total_steps"], "seed": 1234, "global_batch_size": 64,
            "micro_batch_size": 2, "warmup_steps": 496},
            "family": {"tokenizer": "/tmp/tokenizer", "tokenizer_vocab_size": 151665, "model_vocab_size": 151936},
            "profile": {"command": []}, "training_blend": [["native_data"], [1.0]]}
        for name, s in plan["segments"].items():
            setting = training_overrides(bundle, name, 0.0003)
            config = SimpleNamespace(train=SimpleNamespace(train_samples=None,
                train_iters=setting["train.train_iters"], global_batch_size=setting["train.global_batch_size"]),
                validation=SimpleNamespace(eval_interval=setting["validation.eval_interval"], eval_iters=0,
                                           eval_global_batch_size=64))
            self.assertEqual(self.sample_counts(config), (16846080, 0, 0))
            self.assertEqual(setting["dataset.path_to_cache"], "/tmp/production/training_index_cache")
            if s["branch"] == "tokens" and s["parent"]:
                self.assertEqual(plan["segments"][s["parent"]]["branch"], "tokens")
        compute_first = next(s for s in plan["segments"].values() if s["branch"] == "compute")
        self.assertEqual(compute_first["start"], plan["compute_endpoint_steps"] * 4 // 5)

    def test_real_scheduler_restores_cursor_but_uses_correct_branch_cooldown(self):
        def scheduler(endpoint):
            optimizer = SimpleNamespace(param_groups=[{}])
            return self.scheduler(optimizer, init_lr=0, max_lr=0.0003, min_lr=0.0003 * 0.0075,
                lr_warmup_steps=496 * 64, lr_decay_steps=endpoint * 64, lr_decay_style="WSD",
                start_wd=0.1, end_wd=0.1, wd_incr_steps=263220 * 64, wd_incr_style="constant",
                override_opt_param_scheduler=True, use_checkpoint_opt_param_scheduler=False,
                wsd_decay_steps=endpoint // 5 * 64, lr_wsd_decay_style="minus_sqrt")
        total, shorter = 263220, self.plan()["compute_endpoint_steps"]
        parent = 4 * shorter // 5
        main = scheduler(total)
        main.step(parent * 64)
        cooldown = scheduler(shorter)
        cooldown.load_state_dict(main.state_dict())
        self.assertEqual(cooldown.num_steps, parent * 64)
        self.assertAlmostEqual(cooldown.get_lr({}), 0.0003)
        self.assertEqual(cooldown.lr_decay_steps, shorter * 64)
        cooldown.step((shorter - parent) * 64)
        main.step((shorter - parent) * 64)
        self.assertAlmostEqual(cooldown.get_lr({}), 0.0003 * 0.0075)
        self.assertAlmostEqual(main.get_lr({}), 0.0003)
        main.step((total - shorter) * 64)
        self.assertAlmostEqual(main.get_lr({}), 0.0003 * 0.0075)

    def test_retention_protects_branch_parent_and_two_recovery_states(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            segments = {f"s{i}": {"branch": "tokens", "end": i,
                         "milestones": ["compute_cooldown_parent"] if i == 2 else []} for i in range(1, 6)}
            for name in segments:
                (root / name / "checkpoints").mkdir(parents=True)
                write(root / name / "complete.json", {"bundle_sha256": "same", "valid_full_state": True})
            bundle = {"root": directory, "bundle_sha256": "same", "production": {
                "plan": {"segments": segments}, "config": {"rolling_checkpoints_to_keep": 2}}}
            prune_recovery_states(bundle, "tokens")
            self.assertEqual({n for n in segments if (root / n / "checkpoints").exists()}, {"s2", "s4", "s5"})

    def test_deepseek_startup_schedule_and_bias_recovery(self):
        from multilingual_megatron.experiments.studies.stage2_training.lr_runtime import _verify_production_bias
        cfg = self.deepseek_cfg
        plan = make_plan(cfg, {"slow_step_seconds": 2.9634564453125, "median_step_seconds": 2.9605859375,
            "fast_step_seconds": 2.9577154296875, "initial_overhead_including_save_seconds": 244,
            "resume_overhead_including_save_seconds": 102})
        self.assertEqual(plan["compute_endpoint_steps"], 142800)
        segments = list(plan["segments"].values())
        self.assertEqual([(s["start"], s["end"], s["wall_minutes"]) for s in segments[:3]],
                         [(0, 128, 45), (128, 512, 45), (512, 6000, 420)])
        self.assertEqual(plan["milestones"]["compute_cooldown_parent"]["step"], 114240)
        with tempfile.TemporaryDirectory() as directory:
            bundle = {"root": directory, "family_name": "deepseek"}
            segment = {"parent": "tokens_0000128", "start": 128}
            bias = {"buffers": 25, "sha256": "exact", "nonzero_entries": 6000}
            write(Path(directory) / segment["parent"] / "state.rank0.json", {"final_step": 128, "expert_bias": bias})
            _verify_production_bias(bias, bundle, segment, 0)
            with self.assertRaises(RuntimeError):
                _verify_production_bias(dict(bias, sha256="changed"), bundle, segment, 0)
            with self.assertRaises(RuntimeError):
                _verify_production_bias(bias, bundle, dict(segment, start=512), 0)

    def test_checkpoint_callback_checks_the_live_training_scheduler(self):
        from megatron.bridge.training.callbacks import CallbackContext
        from multilingual_megatron.experiments.studies.stage2_training.lr_runtime import _verify_production_schedule
        # The real checkpoint callback supplies optimizer/model/state, but omits
        # scheduler. Exercise that exact context against the real scheduler API.
        optimizer = SimpleNamespace(param_groups=[{}])
        scheduler = self.scheduler(optimizer, init_lr=0, max_lr=.00045, min_lr=.00045 * .0075,
            lr_warmup_steps=496 * 64, lr_decay_steps=263220 * 64, lr_decay_style="WSD",
            start_wd=.1, end_wd=.1, wd_incr_steps=263220 * 64, wd_incr_style="constant",
            override_opt_param_scheduler=True, use_checkpoint_opt_param_scheduler=False,
            wsd_decay_steps=52644 * 64, lr_wsd_decay_style="minus_sqrt")
        scheduler.step(128 * 64)
        cfg = SimpleNamespace(train=SimpleNamespace(train_iters=263220, train_samples=None,
            global_batch_size=64, micro_batch_size=2), dataset=SimpleNamespace(path_to_cache="/tmp/run/training_index_cache"))
        state = SimpleNamespace(cfg=cfg, train_state=SimpleNamespace(step=128, consumed_train_samples=8192))
        context = CallbackContext(state=state, model=[], optimizer=optimizer)
        self.assertIsNone(context.scheduler)
        bundle = {"root": "/tmp/run", "production": {"selected_peak_lr": .00045, "plan": {"total_steps": 263220}}}
        segment = {"endpoint": 263220}
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            _verify_production_schedule(context, bundle, segment)
        _verify_production_schedule(context, bundle, segment, training_scheduler=scheduler)
        scheduler.max_lr = .0003
        with self.assertRaisesRegex(RuntimeError, "max_lr"):
            _verify_production_schedule(context, bundle, segment, training_scheduler=scheduler)

    def test_two_allocations_preserve_both_paths_and_count_shared_work_once(self):
        cfg = dict(self.cfg, allocation_mode="two_long_jobs", allocation_wall_minutes=10080)
        timing = {"slow_step_seconds": 2.75, "median_step_seconds": 2.69,
            "fast_step_seconds": 2.68, "initial_overhead_including_save_seconds": 117,
            "resume_overhead_including_save_seconds": 118}
        plan = make_plan(cfg, timing)
        self.assertEqual(len(plan["allocations"]), 2)
        single_jobs = make_plan(dict(cfg, allocation_mode="one_segment_per_job"), timing)
        self.assertEqual(plan["compute_endpoint_steps"], single_jobs["compute_endpoint_steps"])
        self.assertEqual(plan["segments"], single_jobs["segments"])
        groups = plan["allocations"]
        first, second = groups["prefix_and_compute"], groups["tokens_finish"]
        self.assertEqual(first["segments"], plan["endpoint_paths"]["compute"])
        self.assertEqual(second["parent"], "prefix_and_compute")
        self.assertEqual(len(set(first["segments"] + second["segments"])), len(plan["segments"]))
        runs = {name: {"status": "complete", "segments": [{"segment": s, "started_at": i*2, "finished_at": i*2+1}
                 for i, s in enumerate(group["segments"])]} for name, group in groups.items()}
        costs, unassigned = allocation_costs(plan, runs, {"prefix_and_compute": 475, "tokens_finish": 480})
        self.assertAlmostEqual(sum(costs.values()), 955)
        self.assertAlmostEqual(sum(costs[n] for n in first["segments"]), 475)
        self.assertEqual(unassigned, 0)
        _, unassigned = allocation_costs(plan, {}, {"prefix_and_compute": 1})
        self.assertEqual(unassigned, 1)
        with self.assertRaises(ValueError):
            make_plan(dict(cfg, allocation_wall_minutes=60), timing)

    def test_allocation_stops_before_next_segment_on_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = {"root": directory, "bundle_sha256": "test", "production": {"status": "ready", "plan": {
                "allocations": {"a": {"parent": None, "segments": ["first", "second"]}}}}}
            path = Path(directory) / "bundle.json"
            write(path, bundle)
            module = "multilingual_megatron.experiments.studies.stage2_training.production"
            with patch(module + ".verify_bundle"), patch.dict(os.environ, SLURM_JOB_ID="123"), \
                    patch(module + ".run_segment", side_effect=RuntimeError("checkpoint check failed")) as segment:
                with self.assertRaisesRegex(RuntimeError, "checkpoint check failed"):
                    run_allocation(path, "a")
                segment.assert_called_once_with(path, "first")
            receipt = json.loads((Path(directory) / "allocation_runs/a.json").read_text())
            self.assertEqual(receipt["status"], "failed")
            self.assertIn("finished_at", receipt["segments"][0])


if __name__ == "__main__":
    unittest.main()


class GroupedOrchestrationSnapshotTest(unittest.TestCase):
    def test_refresh_preserves_calibrated_code_and_original_snapshot(self):
        from multilingual_megatron.experiments.studies.stage2_training.production import refresh_orchestration
        import shutil
        import tempfile
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            original = Path(temporary) / "original"
            relative = Path("src/multilingual_megatron/pipeline/backends/megatron_bridge/run_study_bridge_recipe.py")
            runner = original / relative
            runner.parent.mkdir(parents=True)
            text = "from multilingual_megatron.experiments.thesis.stage2_lr_runtime import install\n# calibrated implementation\n"
            runner.write_text(text)
            kernel = runner.with_name("runtime_patches.py")
            kernel.write_text("# immutable calibrated kernels\n")
            copied = Path(temporary) / "copied"
            shutil.copytree(original, copied)
            refresh_orchestration(repo, copied)
            self.assertEqual(runner.read_text(), text)
            self.assertEqual((copied / relative).read_text(), text.replace("thesis.stage2_lr_runtime", "studies.stage2_training.lr_runtime"))
            self.assertEqual((copied / relative.with_name("runtime_patches.py")).read_bytes(), kernel.read_bytes())
            for name in ("stage2_training/__init__.py", "stage2_training/production.py",
                         "stage2_training/lr_runtime.py", "stage2_training/lr_calibration.py",
                         "qwen3/__init__.py", "qwen3/production.py"):
                path = Path("src/multilingual_megatron/experiments/studies") / name
                self.assertEqual((copied / path).read_bytes(), (repo / path).read_bytes())
