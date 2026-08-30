from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from multilingual_megatron.experiments.throughput import otus_stage2_mfu


REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = REPO_ROOT / "configs/stage2/qwen3_l33/one_node_ep_compute_opt_v1.json"
FLEX_PROFILE_PATH = REPO_ROOT / "configs/stage2/qwen3_l33/flexible_search_gpu1004_v1.json"
PRODUCTION_PATH = REPO_ROOT / "configs/stage2/qwen3_l33/production_merlin_phase2_v1.json"


class Stage2Qwen3EpComputeOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = otus_stage2_mfu.load_profile(PROFILE_PATH)

    def test_frozen_one_node_batch_and_attention_contract(self) -> None:
        self.assertEqual(self.profile["required_total_gpus"], 4)
        self.assertEqual(self.profile["slurm"]["job_id"], 2413874)
        self.assertEqual(self.profile["slurm"]["nodes"], 1)
        for phase in self.profile["phases"].values():
            overrides = phase["overrides"]
            self.assertEqual(overrides["train.micro_batch_size"], "2")
            self.assertEqual(overrides["model.expert_model_parallel_size"], "4")
            self.assertEqual(overrides["model.tensor_model_parallel_size"], "1")
            self.assertEqual(overrides["model.context_parallel_size"], "1")
            self.assertFalse(any("attention" in key for key in overrides))

    def test_compute_fusions_and_grouped_gemm_are_explicit(self) -> None:
        for name in ("smoke_fused_compute8", "measure_fused_compute96"):
            overrides = self.profile["phases"][name]["overrides"]
            self.assertEqual(overrides["model.moe_grouped_gemm"], "true")
            self.assertEqual(overrides["model.moe_permute_fusion"], "true")
            self.assertEqual(overrides["model.moe_router_fusion"], "true")
            self.assertEqual(overrides["model.use_transformer_engine_op_fuser"], "true")
            self.assertEqual(overrides["model.use_te_activation_func"], "true")
            self.assertEqual(
                self.profile["phases"][name]["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"],
                "1",
            )

    def test_dispatch_candidates_are_attributable(self) -> None:
        fused = self.profile["phases"]["measure_fused_compute96"]["overrides"]
        overlap = self.profile["phases"]["measure_overlap_fused96"]["overrides"]
        deepep = self.profile["phases"]["measure_deepep_fused96"]["overrides"]
        self.assertEqual(fused["model.moe_token_dispatcher_type"], "alltoall")
        self.assertEqual(fused["model.overlap_moe_expert_parallel_comm"], "false")
        self.assertEqual(overlap["model.moe_token_dispatcher_type"], "alltoall")
        self.assertEqual(overlap["model.overlap_moe_expert_parallel_comm"], "true")
        self.assertEqual(overlap["model.delay_wgrad_compute"], "true")
        self.assertEqual(deepep["model.moe_token_dispatcher_type"], "flex")
        self.assertEqual(deepep["model.moe_flex_dispatcher_backend"], "deepep")
        retry = self.profile["phases"]["measure_deepep_fused160_retry1"]
        self.assertEqual(retry["warmup_iters"], 96)
        self.assertEqual(retry["train_iters"], 160)
        self.assertEqual(
            self.profile["phases"]["nsys_deepep_fused8"]["depends_on"],
            "measure_deepep_fused160_retry1",
        )

    def test_nsys_is_matched_and_diagnostic_only(self) -> None:
        for name in (
            "nsys_baseline8",
            "nsys_fused_compute8",
            "nsys_overlap_fused8",
            "nsys_deepep_fused8",
        ):
            phase = self.profile["phases"][name]
            self.assertFalse(phase["throughput_evidence"])
            self.assertEqual(phase["overrides"]["profiling.profile_step_start"], "4")
            self.assertEqual(phase["overrides"]["profiling.profile_step_end"], "8")
            self.assertEqual(phase["overrides"]["profiling.profile_ranks"], "[0]")
            self.assertTrue(phase["nsys_local_output_prefix"].startswith("/tmp/"))

    def test_campaign_status_reports_relative_promotion(self) -> None:
        profile = dict(self.profile)
        with tempfile.TemporaryDirectory() as tmp:
            profile["campaign_root"] = tmp
            baseline = Path(tmp) / "measure_baseline_a2a_fusedperm_grouped96_retry2"
            candidate = Path(tmp) / "measure_fused_compute96"
            baseline.mkdir()
            candidate.mkdir()
            baseline.joinpath("metrics.json").write_text(
                json.dumps({"valid": True, "throughput_evidence": True, "accepted_window": {"aggregate_tokens_per_second": 100.0, "logical_6n_mfu_pct": 10.0}})
            )
            candidate.joinpath("metrics.json").write_text(
                json.dumps({"valid": True, "throughput_evidence": True, "accepted_window": {"aggregate_tokens_per_second": 103.0, "logical_6n_mfu_pct": 10.3}})
            )
            status = otus_stage2_mfu.campaign_status(profile)
        row = status["unprofiled_comparisons"]["measure_fused_compute96"]
        self.assertAlmostEqual(row["improvement_over_baseline_pct"], 3.0)
        self.assertTrue(row["promotion_eligible"])


class Stage2Qwen3FlexibleProductionSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = otus_stage2_mfu.load_profile(FLEX_PROFILE_PATH)

    def test_runtime_allocation_and_geometry_are_frozen(self) -> None:
        self.assertEqual(self.profile["slurm"]["job_id"], 2414565)
        self.assertEqual(self.profile["slurm"]["nodes"], 1)
        self.assertEqual(self.profile["required_total_gpus"], 4)
        frozen = set(self.profile["semantically_frozen_keys"])
        self.assertTrue(otus_stage2_mfu.ARCHITECTURE_GEOMETRY_KEYS <= frozen)
        self.assertTrue(self.profile["production"]["allow_gpu_hours_above_500"])

    def test_search_expands_precision_batch_capacity_and_deepep_sms(self) -> None:
        phases = self.profile["phases"]
        self.assertEqual(
            phases["fp8_mbs4_gbs256_measure24"]["overrides"]["train.global_batch_size"],
            "256",
        )
        self.assertEqual(
            phases["fp8_mbs8_gbs64_health8"]["overrides"]["train.micro_batch_size"],
            "8",
        )
        self.assertEqual(
            phases["fp8_mbs4_gbs128_sm16_measure32"]["overrides"]["model.moe_deepep_num_sms"],
            "16",
        )
        dropping = phases["fp8_mbs4_gbs128_cap075_measure32"]
        self.assertEqual(dropping["semantic_class"], "throughput_first")
        self.assertEqual(dropping["token_drop_policy"], "allow_measured")

    def test_production_forecast_allows_more_than_500_gpu_hours(self) -> None:
        forecast = otus_stage2_mfu.production_forecast(self.profile, 150_000.0)
        self.assertGreater(forecast["conservative_gpu_hours_to_target"], 500.0)
        self.assertTrue(forecast["gpu_hours_may_exceed_500"])
        self.assertFalse(forecast["fits_reservation"])
        faster = otus_stage2_mfu.production_forecast(self.profile, 570_000.0)
        self.assertTrue(faster["fits_reservation"])

    def test_scale_out_forecast_keeps_projection_separate_from_evidence(self) -> None:
        rows = otus_stage2_mfu.scale_out_forecasts(self.profile, 55_000.0)
        self.assertEqual([row["nodes"] for row in rows], [1, 2, 3, 4])
        self.assertFalse(rows[2]["fits_reservation"])
        self.assertTrue(rows[3]["fits_wallclock_reservation"])
        self.assertFalse(rows[3]["fits_maximum_gpu_hours"])
        self.assertFalse(rows[3]["fits_reservation"])
        self.assertEqual(rows[3]["evidence"], "projection_requires_reservation_scale_gate")
        self.assertGreater(rows[3]["projected_gpu_hours_to_70b_derated"], 500.0)

    def test_production_readiness_fails_closed_on_missing_artifacts(self) -> None:
        profile = copy.deepcopy(self.profile)
        with tempfile.TemporaryDirectory() as tmp:
            missing_root = Path(tmp) / "deliberately_missing"
            artifacts = profile["production"]["readiness_artifacts"]
            for name in artifacts:
                artifacts[name] = str(missing_root / f"{name}.json")
            readiness = otus_stage2_mfu.production_readiness(profile)

        self.assertFalse(readiness["ready"])
        self.assertEqual(set(readiness["blockers"]), set(artifacts))
        self.assertTrue(all(not row["exists"] for row in readiness["artifacts"].values()))

    def test_final_bounded_matrix_is_fail_fast_and_conditionally_composed(self) -> None:
        phases = self.profile["phases"]
        health = phases["final_blockwise_fp8_health4"]
        blockwise = phases["final_blockwise_fp8_measure24"]
        no_recompute = phases["final_bf16_no_recompute_measure24"]
        fp8_graph = phases["final_blockwise_fp8_attn_graph_measure24"]
        bf16_graph = phases["final_bf16_no_recompute_attn_graph_measure24"]
        self.assertEqual(health["train_iters"], 4)
        self.assertFalse(health["throughput_evidence"])
        self.assertEqual(
            blockwise["overrides"]["mixed_precision"],
            "bf16_with_fp8_subchannel_scaling_mixed",
        )
        self.assertEqual(blockwise["warmup_iters"], 8)
        self.assertEqual(blockwise["accepted_window_steps"], 16)
        self.assertEqual(no_recompute["overrides"]["model.recompute_modules"], "[]")
        self.assertEqual(
            no_recompute["run_condition"]["operator"], "candidate_below_or_invalid"
        )
        for graph in (fp8_graph, bf16_graph):
            self.assertEqual(graph["run_condition"]["operator"], "candidate_at_least")
            self.assertEqual(graph["run_condition"]["threshold_pct"], 5.0)
            self.assertEqual(graph["overrides"]["model.cuda_graph_scope"], "attn")
            self.assertTrue(graph["requires_cuda_graph_capture_evidence"])
            self.assertEqual(graph["env"]["NCCL_GRAPH_REGISTER"], "0")

    def test_confirmation_summary_requires_repeatability_and_gain(self) -> None:
        rows = [
            {"phase": "bf16_mbs2_gbs256_measure24", "valid": True, "throughput_evidence": True, "tokens_per_second": 100.0},
            {"phase": "bf16_mbs2_gbs256_sm24_measure24", "valid": True, "throughput_evidence": True, "tokens_per_second": 103.0},
            {"phase": "bf16_mbs2_gbs256_sm24_confirm64_a", "valid": True, "throughput_evidence": True, "tokens_per_second": 102.5},
            {"phase": "bf16_mbs2_gbs256_sm24_confirm64_b", "valid": True, "throughput_evidence": True, "tokens_per_second": 103.5},
        ]
        summary = otus_stage2_mfu.confirmation_summaries(self.profile, rows)[
            "bf16_gbs256_sm24"
        ]
        self.assertTrue(summary["complete"])
        self.assertTrue(summary["promotion_eligible"])
        self.assertLess(summary["repeat_spread_pct"], 3.0)

    def test_confirmation_can_stop_when_missing_repeat_cannot_change_rejection(self) -> None:
        rows = [
            {"phase": "bf16_mbs2_gbs256_measure24", "valid": True, "throughput_evidence": True, "tokens_per_second": 100.0},
            {"phase": "bf16_mbs2_gbs256_sm24_measure24", "valid": True, "throughput_evidence": True, "tokens_per_second": 101.0},
            {"phase": "bf16_mbs2_gbs256_sm24_confirm64_a", "valid": True, "throughput_evidence": True, "tokens_per_second": 98.0},
        ]
        summary = otus_stage2_mfu.confirmation_summaries(self.profile, rows)[
            "bf16_gbs256_sm24"
        ]
        self.assertFalse(summary["complete"])
        self.assertTrue(summary["promotion_impossible"])
        self.assertEqual(summary["maximum_possible_median_tokens_per_second"], 101.0)

    def test_phase_templates_are_fully_expanded(self) -> None:
        for phase in self.profile["phases"].values():
            self.assertNotIn("extends_phase", phase)
            self.assertIn("semantic_class", phase)

    def test_production_handoff_preserves_canonical_and_emergency_data_classes(self) -> None:
        payload = json.loads(PRODUCTION_PATH.read_text(encoding="utf-8"))
        self.assertEqual(payload["reservation"]["production_nodes"], 4)
        self.assertTrue(payload["endpoints"]["allow_gpu_hours_above_500_if_at_or_below_600"])
        self.assertFalse(payload["endpoints"]["allow_gpu_hours_above_600"])
        self.assertEqual(payload["endpoints"]["target_gpu_hours_per_training"], 576.0)
        self.assertEqual(payload["canonical_data"]["semantic_class"], "confirmatory_stage2")
        self.assertEqual(
            payload["emergency_data_fallback"]["semantic_class"],
            "non_confirmatory_engineering_only",
        )
        self.assertTrue(
            payload["emergency_data_fallback"]["allow_only_with_explicit_semantic_override"]
        )


if __name__ == "__main__":
    unittest.main()
