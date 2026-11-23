from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from multilingual_megatron.experiments.throughput.otus_stage2_mfu import load_profile


REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = REPO_ROOT / "configs/stage2/nemotron3_super_l35"
ARCHITECTURE = BUNDLE_ROOT / "architecture_nemotron3_super_latentmoe_7p69b_a1p14b_v1.json"
OPTIMIZATION_BASE = BUNDLE_ROOT / "optimization_base_v1.json"
ONE_NODE = BUNDLE_ROOT / "one_node_te_compute_opt_v1.json"
PREMIDNIGHT = BUNDLE_ROOT / "premidnight_search_gpu1004_v1.json"
WINNER = BUNDLE_ROOT / "winner_gpu1004_v1.json"
RUNTIME = BUNDLE_ROOT / "runtime_otus_h100_v1.json"
PRODUCTION = BUNDLE_ROOT / "production_merlin_phase2_v1.json"
HANDOFF = REPO_ROOT / "docs/records/stage2_nemotron3_optimization_handoff.md"

PRESERVED_SHA256 = {
    ARCHITECTURE: "6f0aae7f5b315909f5497c0b280b3bf6988a2db496d9c9e828b11770e9bbd276",
    OPTIMIZATION_BASE: "da022e4a306fbc5a3b016c10f13bd02e8a45dfca4ccd90edde3b8f51b24891c6",
    ONE_NODE: "200d624ef38b3ad7c770fd472be2b7cb9d52b0a7647911c213bafd02fdc3f5a1",
    PREMIDNIGHT: "1af73c73e4416b2adf0467362616fda7c61f6d7a3f21fb8c47c86d072e1f5f7e",
    WINNER: "efd3a5906f4e274831c5492f1132f7c7c9bfc1addb3166ec598b1b46517a026e",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class Stage2Nemotron3OptimizationBundleTest(unittest.TestCase):
    def test_bundle_files_exist(self) -> None:
        for path in (
            ARCHITECTURE,
            OPTIMIZATION_BASE,
            ONE_NODE,
            PREMIDNIGHT,
            WINNER,
            RUNTIME,
            PRODUCTION,
        ):
            self.assertTrue(path.is_file(), path)

    def test_recovered_authorities_are_hash_sealed(self) -> None:
        for path, expected in PRESERVED_SHA256.items():
            observed = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(observed, expected, path)

    def test_architecture_ledger_and_frozen_geometry(self) -> None:
        authority = read_json(ARCHITECTURE)
        architecture = authority["architecture"]
        moe = authority["latent_moe"]
        ledger = authority["parameter_ledger"]
        training = authority["training_contract"]

        self.assertEqual(architecture["main_decoder_layers"], 35)
        self.assertEqual(architecture["hidden_size"], 1536)
        self.assertEqual(moe["num_routed_experts"], 512)
        self.assertEqual(moe["top_k"], 22)
        self.assertEqual(moe["latent_size"], 384)
        self.assertEqual(ledger["active_parameters"], 1_142_423_296)
        self.assertEqual(ledger["total_parameters"], 7_693_401_856)
        self.assertEqual(training["sequence_length"], 8192)
        self.assertEqual(training["global_batch_size"], 32)

    def test_profiles_resolve_and_winner_settings_are_exact(self) -> None:
        load_profile(OPTIMIZATION_BASE)
        load_profile(ONE_NODE)
        load_profile(PREMIDNIGHT)
        winner = load_profile(WINNER)

        phase = winner["phases"]["bf16_ep4_mbs2_gbs32_block27_routerfusion_measure48_v1"]
        overrides = phase["overrides"]
        self.assertTrue(phase["throughput_evidence"])
        self.assertEqual(overrides["train.micro_batch_size"], "2")
        self.assertEqual(overrides["model.recompute_method"], "block")
        self.assertEqual(overrides["model.recompute_num_layers"], "27")
        self.assertEqual(overrides["model.moe_router_fusion"], "true")

        raw_winner = read_json(WINNER)
        common = raw_winner["phase_templates"]["common_one_node"]["overrides"]
        bf16 = raw_winner["phase_templates"]["bf16_control"]["overrides"]
        self.assertEqual(common["train.global_batch_size"], "32")
        self.assertEqual(common["model.expert_model_parallel_size"], "4")
        self.assertEqual(common["model.moe_token_dispatcher_type"], "allgather")
        self.assertEqual(bf16["model.moe_single_grouped_weight"], "true")
        self.assertEqual(bf16["model.use_transformer_engine_op_fuser"], "true")

    def test_headline_is_preserved_in_fail_closed_handoff(self) -> None:
        production = read_json(PRODUCTION)
        candidate = production["selected_system_candidate"]
        self.assertEqual(
            candidate["phase"], "bf16_ep4_mbs2_gbs32_block27_routerfusion_measure48_v1"
        )
        self.assertAlmostEqual(candidate["tokens_per_second"], 88_117.11121195315)
        self.assertAlmostEqual(candidate["logical_6n_mfu_pct"], 15.26028912957424)
        self.assertAlmostEqual(candidate["median_step_ms"], 2_974.95)
        self.assertTrue(candidate["finite_loss_and_gradients"])
        self.assertTrue(candidate["zero_drops_skips_and_nans"])

    def test_runtime_and_profiler_authorities_match_receipts(self) -> None:
        runtime = read_json(RUNTIME)
        profiler = runtime["profiling"]

        self.assertFalse(runtime["runtime"]["portable"])
        self.assertEqual(runtime["runtime"]["torch_cuda_observed"], "13.2")
        self.assertEqual(runtime["runtime"]["torch_nccl_observed"], "2.29.7")
        self.assertEqual(runtime["topology"]["world_size"], 4)
        self.assertEqual(runtime["selected_candidate"]["gradient_accumulation_microbatches"], 4)
        self.assertEqual(profiler["bottleneck"], "compute_kernel_efficiency")
        self.assertAlmostEqual(profiler["compute_pct"], 78.15880600996869)
        self.assertAlmostEqual(profiler["exposed_communication_pct"], 9.591457366790825)

    def test_production_handoff_is_fail_closed(self) -> None:
        production = read_json(PRODUCTION)
        candidate = production["selected_system_candidate"]
        gates = production["required_gates"]

        self.assertEqual(production["state"], "not_ready_not_authorized_for_long_run")
        self.assertAlmostEqual(candidate["tokens_per_second"], 88_117.11121195315)
        self.assertAlmostEqual(candidate["logical_6n_mfu_pct"], 15.26028912957424)
        self.assertFalse(production["projection"]["one_node_four_gpu"]["fits_recorded_reservation_window"])
        self.assertFalse(production["projection"]["two_node_eight_gpu_ideal_linear"]["measured"])
        self.assertEqual(gates["native_k200_data_state"], "missing")
        self.assertEqual(gates["manual_long_run_authorization"], "missing")
        self.assertFalse(production["launch_policy"]["production_launcher_present"])

    @unittest.skipUnless(HANDOFF.is_file(), "development record kept outside the public repository")
    def test_handoff_preserves_evidence_boundary_and_next_step(self) -> None:
        handoff = HANDOFF.read_text(encoding="utf-8")
        self.assertIn("88,117.11 tokens/s", handoff)
        self.assertIn("15.260% logical 6N MFU", handoff)
        self.assertIn("27.078% MBS3 result is **not valid evidence**", handoff)
        self.assertIn("512-step unprofiled", handoff)
        self.assertIn("PROOF_ALIGN_DDP_INIT_TO_ACTIVE_STREAM=1", handoff)
        self.assertIn("Production status — completed 2026-08-18", handoff)
        self.assertIn("No further training steps are pending", handoff)
        self.assertIn("downstream evaluation, export/benchmarking", handoff)


if __name__ == "__main__":
    unittest.main()
