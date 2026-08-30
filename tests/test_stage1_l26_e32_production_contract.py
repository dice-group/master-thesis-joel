from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


CONTRACT_PATH = REPO_ROOT / "configs/stage2/production/stage1_l26_e32_k200_law_production_v1.json"
PROFILE_PATH = REPO_ROOT / "configs/pipeline/profiles/stage1_l26_e32_k200_production.json"
ARCHITECTURE_PATH = REPO_ROOT / "configs/stage2/architectures/stage1_l26_e32_v1.json"
SYSTEMS_PATH = REPO_ROOT / "configs/stage2/l26_e32/winner_pp4_ep2_mbs8_v1.json"


class Stage1L26E32ProductionContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
        cls.profiles = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        cls.profile = cls.profiles["stage1_l26_e32_k200_law_trunk_production_v1"]
        cls.cooldown_profile = cls.profiles["stage1_l26_e32_k200_law_cooldown_production_v1"]
        cls.architecture = json.loads(ARCHITECTURE_PATH.read_text(encoding="utf-8"))
        cls.systems = json.loads(SYSTEMS_PATH.read_text(encoding="utf-8"))

    def test_frozen_model_and_systems_authorities_are_preserved(self) -> None:
        model = self.contract["model"]
        architecture = self.architecture["model"]
        self.assertEqual(self.contract["status"], "materialized_prelaunch_pending_calibration_and_confirmation")
        for field in ("layers", "hidden_size", "attention_heads", "ffn_hidden_size", "experts", "top_k"):
            self.assertEqual(model[field], architecture[field])
        self.assertEqual(model["active_parameters"], architecture["active_parameters"])
        self.assertEqual(model["total_parameters"], architecture["total_parameters"])
        self.assertEqual(model["micro_batch_size"], self.systems["systems_configuration"]["micro_batch_size"])
        self.assertEqual(model["global_batch_size"], self.systems["scientific_contract"]["global_batch_size"])

        overrides = set(self.profile["training"]["overrides"])
        for key, value in self.systems["overrides"].items():
            if key == "train.micro_batch_size":
                self.assertEqual(self.profile["training"]["train"]["micro_batch_size"], int(value))
                continue
            self.assertIn(f"{key}={value}", overrides)

    def test_corrected_lr_verification_profiles_are_short_fresh_runs(self) -> None:
        from multilingual_megatron.pipeline.config_loader import (
            load_pipeline_config_bundle,
        )
        from multilingual_megatron.pipeline.runtime import _resolve_profile
        from multilingual_megatron.pipeline.stages.sampling.tools.multilingual_moe_scaling import (
            learning_rate,
        )

        model = self.architecture["model"]
        active_nonembedding = model["active_parameters"] - (
            2 * model["vocab_size"] * model["hidden_size"]
        )
        expected_lr = learning_rate(active_nonembedding, model["experts"])
        self.assertAlmostEqual(expected_lr, 0.00010017337354820424, places=16)

        config = load_pipeline_config_bundle(REPO_ROOT / "configs/pipeline")
        expected_profiles = {
            "stage1_l26_e32_k200_lr_smoke_v1": 2_097_152,
            "stage1_l26_e32_k200_lr_confirm_r1_v1": 134_217_728,
            "stage1_l26_e32_k200_lr_confirm_r2_v1": 134_217_728,
        }
        output_roots = set()
        for name, token_budget in expected_profiles.items():
            profile = _resolve_profile(config, name)
            output_roots.add(profile["output_root"])
            self.assertNotIn("m2", name)
            self.assertNotIn("m2", profile["output_root"])
            self.assertFalse(profile["training"]["train"]["batch_policy"]["enabled"])
            self.assertEqual(
                profile["training"]["train"]["token_budget_tokens"], token_budget
            )
            self.assertEqual(
                profile["runtime"]["env"]["BRIDGE_MOE_TOKEN_DROP_METRICS"], "1"
            )
            self.assertNotIn(
                "--reservation=merlin_phase2",
                profile["executor"]["extra_sbatch_flags"],
            )
            run = profile["training"]["runs"][0]
            self.assertEqual(run["id"], "stage1_l26_e32_k200_lr_verification")
            self.assertIn(f"optimizer.lr={expected_lr}", run["overrides"])
        self.assertEqual(len(output_roots), len(expected_profiles))

    def test_k200_manifest_is_reused_without_retokenization_or_resampling(self) -> None:
        data = self.contract["data"]
        manifest_path = REPO_ROOT / data["manifest"]
        self.assertTrue(manifest_path.is_file())
        self.assertEqual(hashlib.sha256(manifest_path.read_bytes()).hexdigest(), data["manifest_file_sha256"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["tier"], "K200")
        self.assertEqual(len(manifest["languages"]), data["languages"])
        self.assertEqual(len(manifest["prefixes"]), data["languages"])
        self.assertEqual(len(manifest["weights"]), data["languages"])
        self.assertEqual(manifest["manifest_payload_sha256"], data["manifest_payload_sha256"])
        self.assertEqual(manifest["tokenizer_model_sha256"], data["tokenizer_model_sha256"])
        self.assertEqual(
            sum(int(value) for value in manifest["tokens_per_language"].values()),
            data["physical_tokens_including_eod"],
        )
        self.assertFalse(self.profile["sample"]["enabled"])
        self.assertFalse(self.profile["tokenization"]["enabled"])

    def test_checkpoint_plan_has_exact_quarters_and_one_final_cooldown_branch(self) -> None:
        from multilingual_megatron.pipeline.stages.training.batch_policy import (
            build_joint_moe_full_state_wsd_v2_plan,
            resolve_batch_policy,
        )

        train = self.profile["training"]["train"]
        policy = resolve_batch_policy(train, seq_length=2048)
        self.assertIsNotNone(policy)
        plan = build_joint_moe_full_state_wsd_v2_plan(
            policy=policy,
            plateau_micro_batch_size=8,
            data_parallel_size=2,
        )
        checkpoint_contract = self.contract["checkpoint_contract"]
        expected = checkpoint_contract["scientific_checkpoints"]
        self.assertEqual(plan["checkpoint_horizons_tokens"], checkpoint_contract["checkpoint_horizons_tokens"])
        self.assertEqual(plan["readout_horizons_tokens"], checkpoint_contract["readout_horizons_tokens"])
        self.assertEqual(len(plan["branches"]), 1)
        physical = checkpoint_contract["physical_500_h100_hour_checkpoint"]
        physical_target = physical["profile_readout_horizon_tokens"]
        scientific_readouts = [
            row for row in plan["readout_endpoints"] if row["target_tokens"] != physical_target
        ]
        self.assertEqual(
            [row["actual_tokens"] for row in scientific_readouts],
            [row["executable_consumed_tokens"] for row in expected[:-1]],
        )
        physical_readout = next(
            row for row in plan["readout_endpoints"] if row["target_tokens"] == physical_target
        )
        self.assertEqual(physical_readout["actual_tokens"], physical["executable_consumed_tokens"])
        self.assertEqual(physical_readout["expected_step"], physical["expected_step"])
        final = plan["branches"][-1]
        self.assertEqual(final["actual_end_tokens"], expected[-1]["executable_consumed_tokens"])
        self.assertEqual(final["expected_end_step"], expected[-1]["expected_step"])
        self.assertEqual(final["actual_end_tokens"] % (4 * 128 * 2048), 0)
        self.assertEqual(
            [row["executable_consumed_tokens"] for row in expected[:-1]],
            [final["actual_end_tokens"] // 4, final["actual_end_tokens"] // 2, 3 * final["actual_end_tokens"] // 4],
        )
        self.assertEqual(self.profile["training"]["train"]["token_budget_tokens"], plan["trunk"]["target_end_tokens"])
        cooldown_train = self.cooldown_profile["training"]["train"]
        self.assertEqual(cooldown_train["token_budget_tokens"], final["target_tokens"])
        self.assertEqual(cooldown_train["batch_policy"]["plan_role"], "branch")
        self.assertEqual(cooldown_train["batch_policy"]["branch_target_tokens"], final["target_tokens"])

    def test_exact_500_hour_checkpoint_is_an_explicit_prelaunch_gate(self) -> None:
        physical = self.contract["checkpoint_contract"]["physical_500_h100_hour_checkpoint"]
        self.assertTrue(physical["required"])
        self.assertEqual(physical["status"], "selected_from_complete_calibration_receipt")
        self.assertEqual(physical["profile_readout_horizon_tokens"], 45_881_412_097)
        self.assertEqual(physical["executable_consumed_tokens"], 45_881_753_600)
        self.assertEqual(physical["expected_step"], 182_655)
        self.assertEqual(
            self.contract["cost_forecast"]["allocation_request_walltime"],
            {"trunk": "96:00:00", "cooldown": "48:00:00"},
        )

    def test_reservation_profiles_bind_every_launch_to_the_formal_reservation(self) -> None:
        for name in (
            "stage1_l26_e32_k200_merlin_phase2_preflight_base_v1",
            "stage1_l26_e32_k200_law_trunk_merlin_phase2_v1",
            "stage1_l26_e32_k200_law_cooldown_merlin_phase2_v1",
            "stage1_l26_e32_k200_checkpoint_resume_merlin_phase2_v1",
        ):
            self.assertIn("--reservation=merlin_phase2", self.profiles[name]["executor"]["extra_sbatch_flags"])
        self.assertFalse(
            self.profiles["stage1_l26_e32_k200_merlin_phase2_preflight_base_v1"]
            ["training"]["train"]["batch_policy"]["enabled"]
        )
        self.assertEqual(
            self.profiles["stage1_l26_e32_k200_law_cooldown_merlin_phase2_v1"]["executor"]["time"],
            "28:00:00",
        )
        checkpoint = self.profiles["stage1_l26_e32_k200_checkpoint_resume_merlin_phase2_v1"]
        self.assertEqual(checkpoint["executor"]["time"], "01:00:00")
        self.assertTrue(
            checkpoint["training"]["train"]["batch_policy"]["require_full_state_checkpoint"]
        )


if __name__ == "__main__":
    unittest.main()
