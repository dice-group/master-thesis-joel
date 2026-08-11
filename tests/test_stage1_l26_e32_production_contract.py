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
MIDNIGHT_PLAN_PATH = REPO_ROOT / "configs/stage2/production/stage1_l26_e32_k200_merlin_phase2_midnight_v1.json"
PROFILE_PATH = REPO_ROOT / "configs/pipeline/profiles/stage1_l26_e32_k200_production.json"
ARCHITECTURE_PATH = REPO_ROOT / "configs/stage2/architectures/stage1_l26_e32_v1.json"
SYSTEMS_PATH = REPO_ROOT / "configs/stage2/l26_e32/winner_pp4_ep2_mbs8_v1.json"


class Stage1L26E32ProductionContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
        cls.midnight_plan = json.loads(MIDNIGHT_PLAN_PATH.read_text(encoding="utf-8"))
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
        self.assertEqual(
            [row["actual_tokens"] for row in plan["readout_endpoints"]],
            [row["executable_consumed_tokens"] for row in expected[:-1]],
        )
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
        self.assertEqual(physical["status"], "unresolved_until_gbs32_gbs64_and_checkpoint_cycle_calibration")
        self.assertIn("must not be used to submit production", physical["provisional_anchor_note"])
        self.assertEqual(
            self.contract["cost_forecast"]["allocation_request_walltime"],
            {"trunk": "96:00:00", "cooldown": "48:00:00"},
        )

    def test_midnight_reservation_plan_binds_every_launch_to_the_formal_reservation(self) -> None:
        reservation = self.midnight_plan["reservation"]
        self.assertEqual(self.midnight_plan["status"], "prepared_not_submitted")
        self.assertEqual(reservation["name"], "merlin_phase2")
        self.assertEqual(reservation["run_h100_gpus"], 8)
        self.assertEqual(reservation["reserved_h100_gpus"], 16)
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
        envelope = self.midnight_plan["budget"]
        self.assertLessEqual(envelope["declared_reservation_envelope_h100_gpu_hours"], 8 * 144)


if __name__ == "__main__":
    unittest.main()
