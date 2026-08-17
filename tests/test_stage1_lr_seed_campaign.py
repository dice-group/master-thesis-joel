from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from multilingual_megatron.experiments.thesis.ab_v2.common import WorkflowError
from multilingual_megatron.experiments.thesis.stage1_lr_seed.campaign import (
    _render_slurm,
    _validate_runtime,
    build_campaign_manifest,
    joint_moe_peak_lr,
)
from multilingual_megatron.experiments.thesis.stage1_lr_seed.a100_tp2 import (
    TP4_TOPOLOGY,
    _tp4_evaluation_spec,
    _tp4_profile_transform,
    _tp4_training_overrides,
    validation_config_data_parallel_size,
    validation_runtime_overrides,
)


SPEC_PATH = REPO_ROOT / "configs/scaling_law/stage1_lr_seed_v1/study_spec.json"
RUNTIME_TEMPLATE_PATH = (
    REPO_ROOT
    / "configs/scaling_law/stage1_lr_seed_v1/workflow_runtime_a100_template.json"
)
BASE_RUNTIME_PATH = (
    REPO_ROOT / "configs/scaling_law/multilingual_moe_ab_v2/workflow_runtime.json"
)


class Stage1LRSeedCampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_dir = tempfile.TemporaryDirectory()
        runtime = json.loads(BASE_RUNTIME_PATH.read_text(encoding="utf-8"))
        a100 = dict(runtime["resources"]["h100"])
        a100["gres"] = "gpu:a100:1"
        a100["extra_sbatch_flags"] = ["--account=test-a100"]
        runtime["resources"]["a100"] = a100
        runtime["lr_seed_campaign"] = {
            "hardware_class": "A100",
            "gpu_memory_gb": 80,
            "resource": "a100",
            "preflight_status": "complete",
            "throughput_evidence": "unit-test target-A100 measurements",
            "validated_evaluation_experts": [1, 16, 32],
            "measured_throughput_cells": [
                {"global_batch_size": gbs, "experts": experts}
                for gbs in (32, 64, 128)
                for experts in (1, 16, 32)
            ],
            "array_concurrency": 18,
        }
        cls.runtime = runtime
        cls.runtime_path = Path(cls.temp_dir.name) / "runtime.json"
        cls.runtime_path.write_text(
            json.dumps(runtime, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp_dir.cleanup()

    def _manifest(self, phase: str = "screen", policies: list[str] | None = None):
        return build_campaign_manifest(
            spec_path=SPEC_PATH,
            runtime_path=self.runtime_path,
            output_root=Path("/tmp/stage1-lr-seed-test-output"),
            data_root=Path("/tmp/stage1-lr-seed-test-data"),
            phase=phase,
            selected_policy_ids=policies,
            verify_data=False,
        )

    def test_outputs_cannot_be_written_inside_immutable_data_root(self) -> None:
        with self.assertRaisesRegex(WorkflowError, "outside the immutable data_root"):
            build_campaign_manifest(
                spec_path=SPEC_PATH,
                runtime_path=self.runtime_path,
                output_root=Path("/tmp/sealed-data/outputs"),
                data_root=Path("/tmp/sealed-data"),
                phase="screen",
                verify_data=False,
            )

    def test_screen_is_exact_54_trajectory_matched_seed_matrix(self) -> None:
        manifest = self._manifest()
        self.assertEqual(manifest["task_count"], 54)
        self.assertEqual(manifest["seeds"], [1729])
        self.assertEqual(manifest["horizon_tokens"], 2_000_000_000)
        self.assertEqual(
            set(manifest["selected_policy_ids"]),
            {
                "jointmoe_x025",
                "jointmoe_x050",
                "jointmoe_x100",
                "jointmoe_x200",
                "jointmoe_x400",
                "historical_fixed_2e-4",
            },
        )
        identities = {
            (row["experts"], row["K"], row["model_seed"], row["policy_id"])
            for row in manifest["tasks"]
        }
        self.assertEqual(len(identities), 54)
        self.assertGreater(manifest["estimated_training_accelerator_hours"], 100.0)
        self.assertLess(manifest["estimated_training_accelerator_hours"], 130.0)
        self.assertGreater(manifest["estimated_validation_accelerator_hours"], 0.0)
        self.assertGreater(
            manifest["estimated_total_accelerator_hours"], manifest["estimated_training_accelerator_hours"]
        )

    def test_tp4ep2_manifest_records_eight_gpu_execution_and_gpu_hours(self) -> None:
        runtime = json.loads(json.dumps(self.runtime))
        runtime["lr_seed_campaign"]["execution_topology"] = TP4_TOPOLOGY
        runtime["resources"]["a100"].update({"gres": "gpu:a100:4"})
        path = Path(self.temp_dir.name) / "runtime_tp4.json"
        path.write_text(
            json.dumps(runtime, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        baseline = self._manifest()
        manifest = build_campaign_manifest(
            spec_path=SPEC_PATH,
            runtime_path=path,
            output_root=Path("/tmp/stage1-lr-seed-test-output-tp4"),
            data_root=Path("/tmp/stage1-lr-seed-test-data"),
            phase="screen",
            verify_data=False,
        )
        self.assertEqual(manifest["hardware"]["execution_topology"], TP4_TOPOLOGY)
        self.assertEqual(manifest["hardware"]["allocated_gpus"], 8)
        self.assertTrue(
            all(
                row["execution_topology"] == TP4_TOPOLOGY
                and row["allocated_gpus"] == 8
                for row in manifest["tasks"]
            )
        )
        self.assertAlmostEqual(
            manifest["estimated_total_accelerator_hours"],
            8.0 * baseline["estimated_total_accelerator_hours"],
        )

    def test_tp4_enables_sequence_parallel_only_for_moe(self) -> None:
        dense = _tp4_training_overrides(
            ["model.sequence_parallel=false"], experts=1
        )
        moe = _tp4_training_overrides(
            ["model.sequence_parallel=false"], experts=16
        )
        self.assertIn("model.tensor_model_parallel_size=4", dense)
        self.assertIn("model.expert_model_parallel_size=1", dense)
        self.assertIn("model.sequence_parallel=false", dense)
        self.assertIn("model.tensor_model_parallel_size=4", moe)
        self.assertIn("model.expert_model_parallel_size=2", moe)
        self.assertIn("model.moe_token_dispatcher_type=alltoall", moe)
        self.assertIn("model.sequence_parallel=true", moe)
        self.assertIn("model.use_te_activation_func=false", moe)
        self.assertNotIn("model.sequence_parallel=false", moe)

    def test_tp4_validation_environment_is_explicit_and_rank_local(self) -> None:
        runtime = json.loads(json.dumps(self.runtime))
        runtime["lr_seed_campaign"]["execution_topology"] = TP4_TOPOLOGY
        self.assertEqual(
            validation_runtime_overrides(runtime),
            {
                "PROOF_ENABLE_BRIDGE_OPTIONAL_DEP_SHIMS": "1",
                "PROOF_REQUIRE_REAL_MODELOPT": "1",
                "PROOF_ENABLE_TORCH_DCP_NO_DIST_COMPAT": "1",
                "PROOF_TORCH_DCP_NO_DIST_COMPAT_EXPECTED_WORLD_SIZE": "8",
                "PROOF_ISOLATE_TRITON_CACHE": "1",
            },
        )

    def test_tp4_validation_batches_are_config_valid_for_training_and_checkpoint_eval(self) -> None:
        profile = {
            "training": {
                "nproc_per_node": 4,
                "train": {"micro_batch_size": 64},
                "overrides": ["validation.eval_iters=0"],
            }
        }
        transformed_profile = _tp4_profile_transform(profile, experts=16)
        self.assertEqual(validation_config_data_parallel_size(), 2)
        self.assertIn(
            "validation.eval_micro_batch_size=64",
            transformed_profile["training"]["overrides"],
        )
        self.assertIn(
            "validation.eval_global_batch_size=128",
            transformed_profile["training"]["overrides"],
        )

        spec = {
            "eval_micro_batch_size": 32,
            "model_recipe": {"overrides": [], "expected_model": {}},
        }
        transformed_spec = _tp4_evaluation_spec(spec, arguments={"experts": 32})
        self.assertEqual(transformed_spec["model_recipe"]["overrides"], [])
        self.assertEqual(
            transformed_spec["model_recipe"]["expected_model"]["moe_token_dispatcher_type"],
            "alltoall",
        )

    def test_joint_moe_uses_nonembedding_active_parameters_and_is_fixed_across_k(self) -> None:
        spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        formula = spec["learning_rate_search"]["joint_moe_formula"]
        expected = {1: 1.5596e-3, 16: 7.798e-4, 32: 6.5573e-4}
        manifest = self._manifest()
        for experts, approximate in expected.items():
            value = joint_moe_peak_lr(
                n_act_nonembed=92_012_544, experts=experts, formula=formula
            )
            self.assertTrue(math.isclose(value, approximate, rel_tol=2e-4))
            rates = {
                row["peak_lr"]
                for row in manifest["tasks"]
                if row["experts"] == experts and row["policy_id"] == "jointmoe_x100"
            }
            self.assertEqual(rates, {value})
        controls = {
            row["peak_lr"]
            for row in manifest["tasks"]
            if row["policy_id"] == "historical_fixed_2e-4"
        }
        self.assertEqual(controls, {2e-4})

    def test_full_horizon_and_confirmation_are_separate_frozen_phases(self) -> None:
        promoted = ["jointmoe_x100", "jointmoe_x050", "jointmoe_x025"]
        full = self._manifest("full_horizon", promoted)
        self.assertEqual(full["task_count"], 27)
        self.assertEqual(full["seeds"], [1729])
        self.assertEqual(full["horizon_tokens"], 16_000_000_000)
        confirm = self._manifest("seed_confirmation", ["jointmoe_x050"])
        self.assertEqual(confirm["task_count"], 27)
        self.assertEqual(set(confirm["seeds"]), {314159, 271828, 161803})
        self.assertNotIn(1729, confirm["seeds"])
        with self.assertRaisesRegex(WorkflowError, "exact Joint-MoE"):
            self._manifest(
                "full_horizon",
                ["jointmoe_x050", "jointmoe_x025", "historical_fixed_2e-4"],
            )
        with self.assertRaisesRegex(WorkflowError, "exactly one"):
            self._manifest("seed_confirmation", promoted)

    def test_checked_in_a100_runtime_is_fail_closed_until_cluster_preflight(self) -> None:
        template = json.loads(RUNTIME_TEMPLATE_PATH.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(WorkflowError, "A100"):
            _validate_runtime(template)

    def test_slurm_is_render_only_and_array_bounded(self) -> None:
        manifest = self._manifest()
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = {**manifest, "output_root": temp_dir}
            script = _render_slurm(
                Path(temp_dir) / "screen_manifest.json", manifest, self.runtime
            )
        self.assertIn("#SBATCH --array=0-53%18", script)
        self.assertIn("--account=test-a100", script)
        self.assertIn("#SBATCH --gres=gpu:a100:1", script)
        self.assertIn("stage1_lr_seed.campaign run-task", script)
        self.assertNotIn("sbatch ", script)


if __name__ == "__main__":
    unittest.main()
