from __future__ import annotations

import json
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURE_PATH = (
    REPO_ROOT
    / "configs/stage2/architectures/deepseek_v3_mla_moe_13p95b_a1p149b_v1.json"
)


class Stage2DeepSeekV3RecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(ARCHITECTURE_PATH.read_text(encoding="utf-8"))

    def test_geometry_preserves_the_selected_deepseek_v3_contract(self) -> None:
        architecture = self.config["architecture"]
        moe = self.config["moe_and_router"]
        self.assertEqual(architecture["num_layers"], 27)
        self.assertEqual(architecture["dense_prefix_layers"], 3)
        self.assertEqual(architecture["hidden_size"], 1536)
        self.assertEqual(architecture["q_lora_rank"], 320)
        self.assertEqual(architecture["kv_lora_rank"], 128)
        self.assertEqual(architecture["mtp_num_layers"], 1)
        self.assertEqual(moe["num_routed_experts"], 256)
        self.assertEqual(moe["routed_experts_per_token"], 8)
        self.assertEqual(moe["num_shared_experts"], 1)
        self.assertEqual(moe["router_score_function"], "sigmoid")
        self.assertTrue(moe["dynamic_expert_bias"])
        self.assertFalse(moe["drop_tokens"])

    def test_analytical_parameter_ledger_reconstructs(self) -> None:
        architecture = self.config["architecture"]
        ledger = self.config["parameter_ledger"]
        dense_layers = architecture["dense_prefix_layers"]
        moe_layers = self.config["moe_and_router"]["physical_moe_layers_including_mtp"]
        dense_layer = (
            ledger["mla_parameters_per_layer"]
            + ledger["two_main_norms_per_layer"]
            + ledger["dense_mlp_parameters_per_dense_layer"]
        )
        total = (
            ledger["embedding_and_output_parameters"]
            + dense_layers * dense_layer
            + moe_layers * ledger["total_parameters_per_moe_layer"]
            + ledger["mtp_non_transformer_parameters"]
            + ledger["final_norm_parameters"]
        )
        active = (
            ledger["embedding_and_output_parameters"]
            + dense_layers * dense_layer
            + moe_layers * ledger["active_parameters_per_moe_layer"]
            + ledger["mtp_non_transformer_parameters"]
            + ledger["final_norm_parameters"]
        )
        self.assertEqual(total, ledger["total_parameters"])
        self.assertEqual(active, ledger["active_parameters"])
        self.assertEqual(total - active, ledger["inactive_routed_expert_parameters"])
        self.assertLess(abs(ledger["active_difference_percent"]), 0.1)

    def test_generation_is_honestly_classified(self) -> None:
        self.assertIn("Scaled DeepSeek-V3", self.config["source_provenance"]["classification"])
        self.assertIn("no native DSA", self.config["generation_selection"]["v3_2_rejection"])
        self.assertIn("must not be labelled V4", self.config["generation_selection"]["v4_rejection"])


if __name__ == "__main__":
    unittest.main()
