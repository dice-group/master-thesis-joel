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


def _candidate_kwargs(**overrides):
    kwargs = {
        "memory_limit_gb": 84.0,
        "max_drop_rate": 0.001,
        "step_cv_limit_pct": 5.0,
        "mfu_gate_profile": "near-term",
        "global_mfu_gate_pct": None,
        "token_budget": None,
    }
    kwargs.update(overrides)
    return kwargs


class SelectThesisH100LocalConfigsTest(unittest.TestCase):
    def test_multigpu_ep_row_uses_per_gpu_throughput_for_gpu_and_wall_hours(self) -> None:
        from multilingual_megatron.experiments.thesis.select_thesis_h100_local_configs import _candidate_record

        row = {
            "status": "ok",
            "family": "thesis_switch_moe",
            "scale_label": "thesis_d",
            "num_experts": "32",
            "num_gpus": "4",
            "variant_label": "phase2_d_e32_ep4_a2a_mbs4_gbs128_overlap",
            "run_id": "d_e32_ep4",
            "stage": "h100_k200_ad_phase2_ep_overlap",
            "median_tokens_per_second_per_gpu": "50000",
            "median_tokens_per_second": "200000",
            "proposal_mfu_pct_of_peak": "17.0",
            "max_reserved_gb": "82.0",
            "step_time_cv_pct": "2.0",
            "drop_metric_lines": "3",
            "max_dropped_assignment_rate": "0.0",
            "max_tokens_with_zero_kept_experts": "0.0",
        }

        record = _candidate_record(row, **_candidate_kwargs())

        expected_gpu_hours = 32_000_000_000 / 50_000 / 3600
        self.assertTrue(record["h100_local_stable"], record["rejection_reasons"])
        self.assertEqual(record["mfu_gate_pct"], 16.0)
        self.assertEqual(record["median_tokens_per_second_per_gpu"], 50_000)
        self.assertAlmostEqual(record["estimated_token_budget_gpu_hours"], expected_gpu_hours)
        self.assertAlmostEqual(record["estimated_token_budget_wall_hours"], expected_gpu_hours / 4)

    def test_aggregate_throughput_is_divided_by_gpu_count_when_per_gpu_field_is_missing(self) -> None:
        from multilingual_megatron.experiments.thesis.select_thesis_h100_local_configs import _candidate_record

        row = {
            "status": "ok",
            "family": "thesis_switch_moe",
            "scale_label": "thesis_c",
            "num_experts": "32",
            "num_gpus": "2",
            "median_tokens_per_second": "120000",
            "proposal_mfu_pct_of_peak": "19.0",
            "max_reserved_gb": "70.0",
            "step_time_cv_pct": "2.0",
            "drop_metric_lines": "2",
            "max_dropped_assignment_rate": "0.0",
            "max_tokens_with_zero_kept_experts": "0.0",
        }

        record = _candidate_record(row, **_candidate_kwargs())

        self.assertEqual(record["median_tokens_per_second_per_gpu"], 60_000)

    def test_planning_profile_rejects_d_e32_below_planning_target(self) -> None:
        from multilingual_megatron.experiments.thesis.select_thesis_h100_local_configs import _candidate_record

        row = {
            "status": "ok",
            "family": "thesis_switch_moe",
            "scale_label": "thesis_d",
            "num_experts": "32",
            "num_gpus": "4",
            "median_tokens_per_second_per_gpu": "50000",
            "proposal_mfu_pct_of_peak": "17.0",
            "max_reserved_gb": "82.0",
            "step_time_cv_pct": "2.0",
            "drop_metric_lines": "3",
            "max_dropped_assignment_rate": "0.0",
            "max_tokens_with_zero_kept_experts": "0.0",
        }

        record = _candidate_record(row, **_candidate_kwargs(mfu_gate_profile="planning"))

        self.assertFalse(record["h100_local_stable"])
        self.assertEqual(record["mfu_gate_pct"], 18.5)
        self.assertIn("proposal_mfu<18.5", record["rejection_reasons"])

    def test_moe_rows_require_drop_metric_evidence(self) -> None:
        from multilingual_megatron.experiments.thesis.select_thesis_h100_local_configs import _candidate_record

        row = {
            "status": "ok",
            "family": "thesis_switch_moe",
            "scale_label": "thesis_b",
            "num_experts": "16",
            "num_gpus": "1",
            "median_tokens_per_second_per_gpu": "180000",
            "proposal_mfu_pct_of_peak": "27.0",
            "max_reserved_gb": "78.0",
            "step_time_cv_pct": "2.0",
        }

        record = _candidate_record(row, **_candidate_kwargs())

        self.assertFalse(record["h100_local_stable"])
        self.assertIn("missing_moe_drop_metrics", record["rejection_reasons"])

    def test_stage_exclusion_matches_exact_stage_name(self) -> None:
        from multilingual_megatron.experiments.thesis.select_thesis_h100_local_configs import _stage_is_excluded

        row = {"stage": "h100_k200_ad_phase19_ep1_topk1_fastpath_probe"}

        self.assertTrue(_stage_is_excluded(row, {"h100_k200_ad_phase19_ep1_topk1_fastpath_probe"}))
        self.assertFalse(_stage_is_excluded(row, {"h100_k200_ad_phase18_e32_allgather_dispatcher_probe"}))
        self.assertFalse(_stage_is_excluded(row, set()))

    def test_variant_exclusion_matches_exact_variant_label(self) -> None:
        from multilingual_megatron.experiments.thesis.select_thesis_h100_local_configs import _variant_is_excluded

        row = {"variant_label": "phase40_d_e16_ep2_a2a_mbs8_gbs256_precision_te_op_fuser"}

        self.assertTrue(_variant_is_excluded(row, {"phase40_d_e16_ep2_a2a_mbs8_gbs256_precision_te_op_fuser"}))
        self.assertFalse(_variant_is_excluded(row, {"phase40_b_e16_ep1_ag_mbs40_gbs160_te_op_fuser"}))
        self.assertFalse(_variant_is_excluded(row, set()))


if __name__ == "__main__":
    unittest.main()
