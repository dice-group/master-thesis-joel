from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class RecomputeH100ScalingBudgetTest(unittest.TestCase):
    def test_multigpu_ep_row_contributes_per_gpu_throughput_without_gpu_hour_double_count(self) -> None:
        from multilingual_megatron.experiments.throughput.recompute_h100_scaling_budget import build_budget_rows

        measured = [
            {
                "status": "ok",
                "family": "scaling_switch_moe",
                "scale_label": "scaling_d",
                "num_experts": "32",
                "num_gpus": "4",
                "variant_label": "phase2_d_e32_ep4_a2a_mbs4_gbs128_overlap",
                "run_id": "d_e32_ep4",
                "stage": "h100_k200_ad_phase2_ep_overlap",
                "median_tokens_per_second_per_gpu": "50000",
                "median_tokens_per_second": "200000",
                "proposal_mfu_pct_of_peak": "17.0",
                "max_reserved_gb": "82.0",
            }
        ]

        rows, winners = build_budget_rows(measured, memory_gate_gb=84.0)
        d_e32_k200 = next(row for row in rows if row["ladder"] == "D" and row["E"] == 32 and row["K"] == 200)

        expected_gpu_hours = 32_000_000_000 / 50_000 / 3600
        self.assertEqual(d_e32_k200["throughput_source"], "measured")
        self.assertEqual(d_e32_k200["logical_training_gpus"], 4)
        self.assertAlmostEqual(d_e32_k200["estimated_gpu_hours"], expected_gpu_hours, places=3)
        self.assertAlmostEqual(d_e32_k200["estimated_wall_hours"], expected_gpu_hours / 4, places=3)
        self.assertEqual(winners[0]["logical_gpus"], 4)

    def test_multigpu_aggregate_throughput_is_divided_when_per_gpu_field_missing(self) -> None:
        from multilingual_megatron.experiments.throughput.recompute_h100_scaling_budget import build_budget_rows

        measured = [
            {
                "status": "ok",
                "family": "scaling_switch_moe",
                "scale_label": "scaling_c",
                "num_experts": "32",
                "num_gpus": "2",
                "variant_label": "phase2_c_e32_ep2_a2a_mbs8_gbs128_overlap",
                "run_id": "c_e32_ep2",
                "stage": "h100_k200_ad_phase2_ep_overlap",
                "median_tokens_per_second": "120000",
                "proposal_mfu_pct_of_peak": "19.0",
                "max_reserved_gb": "70.0",
            }
        ]

        rows, _winners = build_budget_rows(measured, memory_gate_gb=84.0)
        c_e32_k200 = next(row for row in rows if row["ladder"] == "C" and row["E"] == 32 and row["K"] == 200)

        self.assertEqual(c_e32_k200["throughput_source"], "measured")
        self.assertEqual(c_e32_k200["tokens_per_second_per_gpu"], 60_000)

    def test_memory_gated_rows_are_not_selected_by_default(self) -> None:
        from multilingual_megatron.experiments.throughput.recompute_h100_scaling_budget import build_budget_rows

        measured = [
            {
                "status": "ok",
                "family": "scaling_switch_moe",
                "scale_label": "scaling_d",
                "num_experts": "16",
                "num_gpus": "2",
                "variant_label": "phase2_d_e16_ep2_a2a_mbs8_gbs256_overlap",
                "run_id": "d_e16_memory_gated",
                "stage": "h100_k200_ad_phase2_d_e16_overlap",
                "median_tokens_per_second_per_gpu": "70000",
                "proposal_mfu_pct_of_peak": "25.0",
                "max_reserved_gb": "95.0",
            }
        ]

        rows, winners = build_budget_rows(measured, memory_gate_gb=84.0)
        d_e16_k200 = next(row for row in rows if row["ladder"] == "D" and row["E"] == 16 and row["K"] == 200)

        self.assertEqual(d_e16_k200["throughput_source"], "fallback_35pct_sxm")
        self.assertEqual([winner for winner in winners if winner["ladder"] == "D" and winner["experts"] == 16], [])

    def test_diagnostic_nsys_rows_are_not_selected(self) -> None:
        from multilingual_megatron.experiments.throughput.recompute_h100_scaling_budget import build_budget_rows

        measured = [
            {
                "status": "ok",
                "family": "scaling_switch_moe",
                "scale_label": "scaling_d",
                "num_experts": "32",
                "num_gpus": "4",
                "variant_label": "phase0_d_e32_ep4_a2a_mbs4_clean",
                "run_id": "clean_d_e32",
                "stage": "h100_k200_ad_phase0_clean_baselines",
                "median_tokens_per_second_per_gpu": "40000",
                "proposal_mfu_pct_of_peak": "14.0",
                "max_reserved_gb": "76.0",
            },
            {
                "status": "ok",
                "family": "scaling_switch_moe",
                "scale_label": "scaling_d",
                "num_experts": "32",
                "num_gpus": "4",
                "variant_label": "phase2_d_e32_ep4_a2a_mbs4_gbs128_baseline_nsys",
                "run_id": "profiled_d_e32",
                "stage": "h100_k200_ad_phase2_d_e32_nsys_baseline",
                "median_tokens_per_second_per_gpu": "90000",
                "proposal_mfu_pct_of_peak": "32.0",
                "max_reserved_gb": "70.0",
                "nsys_status": "ok",
            },
        ]

        rows, winners = build_budget_rows(measured, memory_gate_gb=84.0)
        d_e32_k200 = next(row for row in rows if row["ladder"] == "D" and row["E"] == 32 and row["K"] == 200)
        d_e32_winner = next(winner for winner in winners if winner["ladder"] == "D" and winner["experts"] == 32)

        self.assertEqual(d_e32_k200["throughput_source"], "measured")
        self.assertEqual(d_e32_k200["tokens_per_second_per_gpu"], 40_000)
        self.assertEqual(d_e32_winner["variant_label"], "phase0_d_e32_ep4_a2a_mbs4_clean")

    def test_unstable_high_cv_rows_are_not_selected(self) -> None:
        from multilingual_megatron.experiments.throughput.recompute_h100_scaling_budget import build_budget_rows

        measured = [
            {
                "status": "ok",
                "family": "scaling_switch_moe",
                "scale_label": "scaling_d",
                "num_experts": "32",
                "num_gpus": "4",
                "variant_label": "phase3e_fast_unstable",
                "run_id": "d_e32_fast_unstable",
                "stage": "h100_k200_ad_phase3e_d_e32_ep4_mbs8_precision_probe",
                "median_tokens_per_second_per_gpu": "53524.99",
                "proposal_mfu_pct_of_peak": "19.14",
                "max_reserved_gb": "74.608",
                "step_time_cv_pct": "5.496",
            },
            {
                "status": "ok",
                "family": "scaling_switch_moe",
                "scale_label": "scaling_d",
                "num_experts": "32",
                "num_gpus": "4",
                "variant_label": "phase3e_stable_recompute",
                "run_id": "d_e32_stable_recompute",
                "stage": "h100_k200_ad_phase3e_d_e32_ep4_mbs8_precision_probe",
                "median_tokens_per_second_per_gpu": "49362.41",
                "proposal_mfu_pct_of_peak": "17.65",
                "max_reserved_gb": "61.849",
                "step_time_cv_pct": "4.336",
            },
        ]

        rows, winners = build_budget_rows(measured, memory_gate_gb=84.0)
        d_e32_k200 = next(row for row in rows if row["ladder"] == "D" and row["E"] == 32 and row["K"] == 200)
        d_e32_winner = next(winner for winner in winners if winner["ladder"] == "D" and winner["experts"] == 32)

        self.assertEqual(d_e32_k200["throughput_source"], "measured")
        self.assertEqual(d_e32_k200["tokens_per_second_per_gpu"], 49_362.41)
        self.assertEqual(d_e32_winner["variant_label"], "phase3e_stable_recompute")
        self.assertEqual(d_e32_winner["stability_gate_status"], "pass")

    def test_excluded_stage_is_not_selected_as_budget_winner(self) -> None:
        from multilingual_megatron.experiments.throughput.recompute_h100_scaling_budget import build_budget_rows

        measured = [
            {
                "status": "ok",
                "family": "scaling_switch_moe",
                "scale_label": "scaling_b",
                "num_experts": "16",
                "num_gpus": "1",
                "variant_label": "phase5c_b_e16_lock",
                "run_id": "b_e16_lock",
                "stage": "h100_k200_ad_phase5c_e16_local_memory_edge",
                "median_tokens_per_second_per_gpu": "238486.17",
                "proposal_mfu_pct_of_peak": "27.52",
                "max_reserved_gb": "75.611",
                "step_time_cv_pct": "1.9",
            },
            {
                "status": "ok",
                "family": "scaling_switch_moe",
                "scale_label": "scaling_b",
                "num_experts": "16",
                "num_gpus": "1",
                "variant_label": "phase19_b_e16_fastpath",
                "run_id": "b_e16_fastpath",
                "stage": "h100_k200_ad_phase19_ep1_topk1_fastpath_probe",
                "median_tokens_per_second_per_gpu": "239130.12",
                "proposal_mfu_pct_of_peak": "27.60",
                "max_reserved_gb": "75.611",
                "step_time_cv_pct": "0.898",
            },
        ]

        rows, winners = build_budget_rows(
            measured,
            memory_gate_gb=84.0,
            exclude_stages={"h100_k200_ad_phase19_ep1_topk1_fastpath_probe"},
        )
        b_e16_k200 = next(row for row in rows if row["ladder"] == "B" and row["E"] == 16 and row["K"] == 200)
        b_e16_winner = next(winner for winner in winners if winner["ladder"] == "B" and winner["experts"] == 16)

        self.assertEqual(b_e16_k200["tokens_per_second_per_gpu"], 238_486.17)
        self.assertEqual(b_e16_winner["variant_label"], "phase5c_b_e16_lock")

    def test_excluded_variant_is_not_selected_as_budget_winner(self) -> None:
        from multilingual_megatron.experiments.throughput.recompute_h100_scaling_budget import build_budget_rows

        measured = [
            {
                "status": "ok",
                "family": "scaling_switch_moe",
                "scale_label": "scaling_d",
                "num_experts": "16",
                "num_gpus": "2",
                "variant_label": "phase3_d_e16_ep2_a2a_mbs8_gbs256_precision",
                "run_id": "d_e16_lock",
                "stage": "h100_k200_ad_phase3_followup",
                "median_tokens_per_second_per_gpu": "70255.40",
                "proposal_mfu_pct_of_peak": "25.13",
                "max_reserved_gb": "79.369",
                "step_time_cv_pct": "1.305",
            },
            {
                "status": "ok",
                "family": "scaling_switch_moe",
                "scale_label": "scaling_d",
                "num_experts": "16",
                "num_gpus": "2",
                "variant_label": "phase40_d_e16_ep2_a2a_mbs8_gbs256_precision_te_op_fuser",
                "run_id": "d_e16_phase40_rejected",
                "stage": "h100_k200_ad_phase40_e16_te_op_fuser_probe",
                "median_tokens_per_second_per_gpu": "71066.77",
                "proposal_mfu_pct_of_peak": "25.42",
                "max_reserved_gb": "60.125",
                "step_time_cv_pct": "3.153",
            },
        ]

        rows, winners = build_budget_rows(
            measured,
            memory_gate_gb=84.0,
            exclude_variants={"phase40_d_e16_ep2_a2a_mbs8_gbs256_precision_te_op_fuser"},
        )
        d_e16_k200 = next(row for row in rows if row["ladder"] == "D" and row["E"] == 16 and row["K"] == 200)
        d_e16_winner = next(winner for winner in winners if winner["ladder"] == "D" and winner["experts"] == 16)

        self.assertEqual(d_e16_k200["tokens_per_second_per_gpu"], 70_255.40)
        self.assertEqual(d_e16_winner["variant_label"], "phase3_d_e16_ep2_a2a_mbs8_gbs256_precision")


if __name__ == "__main__":
    unittest.main()
