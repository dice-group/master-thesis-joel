from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class H100MoePhase01CheckTest(unittest.TestCase):
    def test_nccl_log_classifier_fails_for_forced_socket_env(self) -> None:
        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import classify_nccl_logs

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "nccl_host_pid.log"
            log.write_text(
                "NCCL INFO NCCL_IB_DISABLE set by environment to 1.\n"
                "NCCL INFO NCCL_NET set by environment to Socket.\n",
                encoding="utf-8",
            )

            result = classify_nccl_logs([log])

        self.assertEqual(result["transport_status"], "fail")
        self.assertIn("forced_nccl_ib_disable", result["transport_blockers"])
        self.assertIn("forced_nccl_net_socket", result["transport_blockers"])

    def test_nccl_log_classifier_passes_clean_logs(self) -> None:
        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import classify_nccl_logs

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "nccl_host_pid.log"
            log.write_text(
                "NCCL INFO Bootstrap : Using eth0\n"
                "NCCL INFO Channel 00/0 : 0[0] -> 1[1] via P2P/direct pointer\n",
                encoding="utf-8",
            )

            result = classify_nccl_logs([log])

        self.assertEqual(result["transport_status"], "pass")
        self.assertEqual(result["transport_blockers"], "")

    def test_phase0_check_reads_probe_result_and_memory_gate(self) -> None:
        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import PHASE0, check_phase0

        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            planned_path = output_root / f"{PHASE0}_planned_rows.csv"
            planned = {
                "stage": PHASE0,
                "family": "thesis_switch_moe",
                "scale_label": "thesis_d",
                "variant_label": "phase0_d_e32_ep4_a2a_mbs4_clean",
                "num_experts": "32",
                "num_gpus": "4",
            }
            with planned_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(planned))
                writer.writeheader()
                writer.writerow(planned)
            row_root = (
                output_root
                / PHASE0
                / "thesis_switch_moe"
                / "thesis_d"
                / "g4"
                / "phase0_d_e32_ep4_a2a_mbs4_clean"
            )
            row_root.mkdir(parents=True)
            (row_root / "probe_result.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "proposal_mfu_pct_of_peak": 18.5,
                        "median_tokens_per_second_per_gpu": 52000,
                        "step_time_cv_pct": 2.5,
                        "max_reserved_gb": 80.5,
                        "drop_metric_lines": 3,
                        "max_dropped_assignment_rate": 0.0,
                        "max_tokens_with_zero_kept_experts": 0.0,
                    }
                ),
                encoding="utf-8",
            )

            rows = check_phase0(output_root)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["gate_status"], "pass")
        self.assertEqual(rows[0]["proposal_mfu_pct_of_peak"], 18.5)
        self.assertEqual(rows[0]["next_action"], "candidate_for_lock_or_transfer_validation")

    def test_phase0_check_fails_high_step_time_cv(self) -> None:
        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import PHASE0, check_phase0

        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            planned_path = output_root / f"{PHASE0}_planned_rows.csv"
            planned = {
                "stage": PHASE0,
                "family": "thesis_dense",
                "scale_label": "thesis_d",
                "variant_label": "phase0_d_dense_g1_mbs16_clean",
                "num_experts": "1",
                "num_gpus": "1",
            }
            with planned_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(planned))
                writer.writeheader()
                writer.writerow(planned)
            row_root = output_root / PHASE0 / "thesis_dense" / "thesis_d" / "g1" / "phase0_d_dense_g1_mbs16_clean"
            row_root.mkdir(parents=True)
            (row_root / "probe_result.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "proposal_mfu_pct_of_peak": 40.0,
                        "median_tokens_per_second_per_gpu": 110000,
                        "step_time_cv_pct": 8.1,
                        "max_reserved_gb": 70.0,
                    }
                ),
                encoding="utf-8",
            )

            rows = check_phase0(output_root)

        self.assertEqual(rows[0]["gate_status"], "fail")
        self.assertIn("step_time_cv_pct", rows[0]["gate_notes"])
        self.assertEqual(rows[0]["next_action"], "fix_baseline_before_tuning")

    def test_phase4_check_uses_missing_lock_stage(self) -> None:
        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE4_MISSING_LOCK_ROWS,
            check_phase0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            planned_path = output_root / f"{PHASE4_MISSING_LOCK_ROWS}_planned_rows.csv"
            planned = {
                "stage": PHASE4_MISSING_LOCK_ROWS,
                "family": "thesis_dense",
                "scale_label": "thesis_a",
                "variant_label": "phase4_a_dense_g1_mbs128_clean",
                "num_experts": "1",
                "num_gpus": "1",
            }
            with planned_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(planned))
                writer.writeheader()
                writer.writerow(planned)
            row_root = (
                output_root
                / PHASE4_MISSING_LOCK_ROWS
                / "thesis_dense"
                / "thesis_a"
                / "g1"
                / "phase4_a_dense_g1_mbs128_clean"
            )
            row_root.mkdir(parents=True)
            (row_root / "probe_result.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "proposal_mfu_pct_of_peak": 41.0,
                        "median_tokens_per_second_per_gpu": 680000,
                        "step_time_cv_pct": 1.5,
                        "max_reserved_gb": 58.0,
                    }
                ),
                encoding="utf-8",
            )

            rows = check_phase0(output_root, stage=PHASE4_MISSING_LOCK_ROWS)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["stage"], PHASE4_MISSING_LOCK_ROWS)
        self.assertEqual(rows[0]["gate_status"], "pass")

    def test_phase4c_check_uses_dense_e4_cleanup_stage(self) -> None:
        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE4C_DENSE_E4_CLEANUP,
            check_phase0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            planned_path = output_root / f"{PHASE4C_DENSE_E4_CLEANUP}_planned_rows.csv"
            planned = {
                "stage": PHASE4C_DENSE_E4_CLEANUP,
                "family": "thesis_dense",
                "scale_label": "thesis_a",
                "variant_label": "phase4c_a_dense_g1_mbs64_gbs256_clean",
                "num_experts": "1",
                "num_gpus": "1",
            }
            with planned_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(planned))
                writer.writeheader()
                writer.writerow(planned)
            row_root = (
                output_root
                / PHASE4C_DENSE_E4_CLEANUP
                / "thesis_dense"
                / "thesis_a"
                / "g1"
                / "phase4c_a_dense_g1_mbs64_gbs256_clean"
            )
            row_root.mkdir(parents=True)
            (row_root / "probe_result.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "proposal_mfu_pct_of_peak": 40.5,
                        "median_tokens_per_second_per_gpu": 720000,
                        "step_time_cv_pct": 1.5,
                        "max_reserved_gb": 58.0,
                    }
                ),
                encoding="utf-8",
            )

            rows = check_phase0(output_root, stage=PHASE4C_DENSE_E4_CLEANUP)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["stage"], PHASE4C_DENSE_E4_CLEANUP)
        self.assertEqual(rows[0]["gate_status"], "pass")

    def test_phase5_e16_30pct_check_reports_target_and_improvement(self) -> None:
        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE5_E16_30PCT_PUSH,
            check_phase5_e16_30pct,
        )

        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            analysis = output_root / "analysis" / "budget"
            analysis.mkdir(parents=True)
            with (analysis / "h100_scaling_law_gpu_hour_budget.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "ladder",
                        "E",
                        "tokens_per_second_per_gpu",
                        "proposal_mfu_pct_of_peak",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "ladder": "A",
                        "E": "16",
                        "tokens_per_second_per_gpu": "486442.75",
                        "proposal_mfu_pct_of_peak": "27.37",
                    }
                )
            planned = {
                "stage": PHASE5_E16_30PCT_PUSH,
                "family": "thesis_switch_moe",
                "scale_label": "thesis_a",
                "variant_label": "phase5_a_e16_ep1_ag_mbs64_gbs512_precision",
                "num_experts": "16",
                "num_gpus": "1",
            }
            with (output_root / f"{PHASE5_E16_30PCT_PUSH}_planned_rows.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=list(planned))
                writer.writeheader()
                writer.writerow(planned)
            row_root = (
                output_root
                / PHASE5_E16_30PCT_PUSH
                / "thesis_switch_moe"
                / "thesis_a"
                / "g1"
                / planned["variant_label"]
            )
            row_root.mkdir(parents=True)
            (row_root / "probe_result.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "proposal_mfu_pct_of_peak": 28.5,
                        "median_tokens_per_second_per_gpu": 506524.0,
                        "step_time_cv_pct": 1.0,
                        "max_reserved_gb": 70.0,
                        "steps_counted": 12,
                        "throughput_window_size": 12,
                        "drop_metric_lines": 2,
                        "max_dropped_assignment_rate": 0.0,
                        "max_tokens_with_zero_kept_experts": 0.0,
                    }
                ),
                encoding="utf-8",
            )

            rows = check_phase5_e16_30pct(output_root)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["health_status"], "pass")
        self.assertEqual(rows[0]["optimization_status"], "pass")
        self.assertEqual(rows[0]["target_mfu_pct"], 30.0)
        self.assertGreater(float(rows[0]["target_tokens_per_second_per_gpu"]), 500000.0)
        self.assertGreater(float(rows[0]["throughput_improvement_pct"]), 3.0)

    def test_phase5_check_uses_previous_reference_when_candidate_is_budget_winner(self) -> None:
        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE5_E16_30PCT_PUSH,
            check_phase5_e16_30pct,
        )

        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            budget_dir = output_root / "analysis" / "budget"
            budget_dir.mkdir(parents=True)
            with (budget_dir / "h100_scaling_law_gpu_hour_budget.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "ladder",
                        "E",
                        "tokens_per_second_per_gpu",
                        "proposal_mfu_pct_of_peak",
                        "variant_label",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "ladder": "A",
                        "E": "16",
                        "tokens_per_second_per_gpu": "506524.0",
                        "proposal_mfu_pct_of_peak": "28.5",
                        "variant_label": "phase5_a_e16_candidate",
                    }
                )
            with (output_root / "analysis" / "mfu_ranked_results.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                fieldnames = [
                    "scale_label",
                    "num_experts",
                    "variant_label",
                    "status",
                    "steps_counted",
                    "throughput_window_size",
                    "median_tokens_per_second_per_gpu",
                    "proposal_mfu_pct_of_peak",
                    "max_reserved_gb",
                    "step_time_cv_pct",
                    "nsys_status",
                ]
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(
                    {
                        "scale_label": "thesis_a",
                        "num_experts": "16",
                        "variant_label": "phase5_a_e16_candidate",
                        "status": "ok",
                        "steps_counted": "12",
                        "throughput_window_size": "12",
                        "median_tokens_per_second_per_gpu": "506524.0",
                        "proposal_mfu_pct_of_peak": "28.5",
                        "max_reserved_gb": "70.0",
                        "step_time_cv_pct": "1.0",
                        "nsys_status": "",
                    }
                )
                writer.writerow(
                    {
                        "scale_label": "thesis_a",
                        "num_experts": "16",
                        "variant_label": "phase5_a_e16_previous",
                        "status": "ok",
                        "steps_counted": "12",
                        "throughput_window_size": "12",
                        "median_tokens_per_second_per_gpu": "486442.75",
                        "proposal_mfu_pct_of_peak": "27.37",
                        "max_reserved_gb": "68.0",
                        "step_time_cv_pct": "1.0",
                        "nsys_status": "",
                    }
                )
            planned = {
                "stage": PHASE5_E16_30PCT_PUSH,
                "family": "thesis_switch_moe",
                "scale_label": "thesis_a",
                "variant_label": "phase5_a_e16_candidate",
                "num_experts": "16",
                "num_gpus": "1",
            }
            with (output_root / f"{PHASE5_E16_30PCT_PUSH}_planned_rows.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=list(planned))
                writer.writeheader()
                writer.writerow(planned)
            row_root = (
                output_root
                / PHASE5_E16_30PCT_PUSH
                / "thesis_switch_moe"
                / "thesis_a"
                / "g1"
                / planned["variant_label"]
            )
            row_root.mkdir(parents=True)
            (row_root / "probe_result.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "proposal_mfu_pct_of_peak": 28.5,
                        "median_tokens_per_second_per_gpu": 506524.0,
                        "step_time_cv_pct": 1.0,
                        "max_reserved_gb": 70.0,
                        "steps_counted": 12,
                        "throughput_window_size": 12,
                        "drop_metric_lines": 2,
                        "max_dropped_assignment_rate": 0.0,
                        "max_tokens_with_zero_kept_experts": 0.0,
                    }
                ),
                encoding="utf-8",
            )

            rows = check_phase5_e16_30pct(output_root)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["reference_proposal_mfu_pct_of_peak"], 27.37)
        self.assertEqual(rows[0]["reference_median_tokens_per_second_per_gpu"], 486442.75)
        self.assertGreater(float(rows[0]["throughput_improvement_pct"]), 3.0)

    def test_phase30_check_reports_a2a_sync_metrics(self) -> None:
        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE30_A2A_SYNC_ATTRIBUTION,
            check_phase5_e16_30pct,
        )

        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            analysis = output_root / "analysis" / "budget"
            analysis.mkdir(parents=True)
            with (analysis / "h100_scaling_law_gpu_hour_budget.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "ladder",
                        "E",
                        "tokens_per_second_per_gpu",
                        "proposal_mfu_pct_of_peak",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "ladder": "D",
                        "E": "16",
                        "tokens_per_second_per_gpu": "70255.4",
                        "proposal_mfu_pct_of_peak": "25.13",
                    }
                )
            planned = {
                "stage": PHASE30_A2A_SYNC_ATTRIBUTION,
                "family": "thesis_switch_moe",
                "scale_label": "thesis_d",
                "variant_label": "phase30_d_e16_ep2_a2a_mbs8_gbs256_precision_sync_profile",
                "num_experts": "16",
                "num_gpus": "2",
            }
            with (output_root / f"{PHASE30_A2A_SYNC_ATTRIBUTION}_planned_rows.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=list(planned))
                writer.writeheader()
                writer.writerow(planned)
            row_root = (
                output_root
                / PHASE30_A2A_SYNC_ATTRIBUTION
                / "thesis_switch_moe"
                / "thesis_d"
                / "g2"
                / planned["variant_label"]
            )
            row_root.mkdir(parents=True)
            (row_root / "probe_result.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "proposal_mfu_pct_of_peak": 25.5,
                        "median_tokens_per_second_per_gpu": 71300.0,
                        "step_time_cv_pct": 1.0,
                        "max_reserved_gb": 80.0,
                        "steps_counted": 12,
                        "throughput_window_size": 12,
                        "drop_metric_lines": 2,
                        "max_dropped_assignment_rate": 0.0,
                        "max_tokens_with_zero_kept_experts": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            (row_root / "scaling_driver.log").write_text(
                '[study_moe_a2a_sync] {"calls": 192, "cuda_dtoh_point": "before_permutation_1", '
                '"cuda_sync_point": "before_ep_alltoall", "ep_size": 2, "max_ms": 3.5, '
                '"mean_ms": 0.25, "num_local_experts": 8, "point": "before_ep_alltoall", '
                '"rank": 0, "total_ms": 48.0, "tp_size": 1}\n'
                '[study_moe_a2a_sync] {"calls": 192, "cuda_dtoh_point": "before_permutation_1", '
                '"cuda_sync_point": "before_ep_alltoall", "ep_size": 2, "max_ms": 4.5, '
                '"mean_ms": 0.3, "num_local_experts": 8, "point": "before_ep_alltoall", '
                '"rank": 1, "total_ms": 57.6, "tp_size": 1}\n',
                encoding="utf-8",
            )

            rows = check_phase5_e16_30pct(output_root, stage=PHASE30_A2A_SYNC_ATTRIBUTION)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["a2a_sync_metric_lines"], 2)
        self.assertEqual(rows[0]["a2a_sync_ranks"], 2)
        self.assertEqual(rows[0]["a2a_sync_calls_max_rank"], 192)
        self.assertEqual(rows[0]["a2a_sync_total_ms_max_rank"], 57.6)
        self.assertEqual(rows[0]["a2a_sync_mean_ms_max_rank"], 0.3)
        self.assertEqual(rows[0]["a2a_sync_max_ms_max_rank"], 4.5)

    def test_phase69_d_e32_memory_edge_uses_current_budget_reference(self) -> None:
        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE69_D_E32_MBS11_MEMORY_EDGE,
            check_phase5_e16_30pct,
        )

        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            budget_dir = output_root / "analysis" / "budget"
            budget_dir.mkdir(parents=True)
            with (budget_dir / "h100_scaling_law_gpu_hour_budget.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "ladder",
                        "E",
                        "tokens_per_second_per_gpu",
                        "proposal_mfu_pct_of_peak",
                        "variant_label",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "ladder": "D",
                        "E": "32",
                        "tokens_per_second_per_gpu": "73470.85",
                        "proposal_mfu_pct_of_peak": "26.28",
                        "variant_label": "phase67_d_e32_ep4_a2a_mbs10_gbs160_precision_aware",
                    }
                )
            planned = {
                "stage": PHASE69_D_E32_MBS11_MEMORY_EDGE,
                "family": "thesis_switch_moe",
                "scale_label": "thesis_d",
                "variant_label": "phase69_d_e32_ep4_a2a_mbs11_gbs176_precision_aware",
                "num_experts": "32",
                "num_gpus": "4",
            }
            with (output_root / f"{PHASE69_D_E32_MBS11_MEMORY_EDGE}_planned_rows.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=list(planned))
                writer.writeheader()
                writer.writerow(planned)
            row_root = (
                output_root
                / PHASE69_D_E32_MBS11_MEMORY_EDGE
                / "thesis_switch_moe"
                / "thesis_d"
                / "g4"
                / planned["variant_label"]
            )
            row_root.mkdir(parents=True)
            (row_root / "probe_result.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "proposal_mfu_pct_of_peak": 27.19,
                        "median_tokens_per_second_per_gpu": 76000.0,
                        "step_time_cv_pct": 2.0,
                        "max_reserved_gb": 72.0,
                        "steps_counted": 12,
                        "throughput_window_size": 12,
                        "drop_metric_lines": 2,
                        "max_dropped_assignment_rate": 0.0,
                        "max_tokens_with_zero_kept_experts": 0.0,
                    }
                ),
                encoding="utf-8",
            )

            rows = check_phase5_e16_30pct(output_root, stage=PHASE69_D_E32_MBS11_MEMORY_EDGE)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["health_status"], "pass")
        self.assertEqual(rows[0]["optimization_status"], "pass")
        self.assertEqual(rows[0]["reference_proposal_mfu_pct_of_peak"], 26.28)
        self.assertGreater(float(rows[0]["throughput_improvement_pct"]), 3.0)

    def test_phase70_d_e32_windowed_nsys_clones_phase67_shape(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE70_D_E32_PHASE67_WINNER_WINDOWED_NSYS,
        )
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_h100_local.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        rows = _build_rows(matrix, PHASE70_D_E32_PHASE67_WINNER_WINDOWED_NSYS, max_gpus=4)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row.scale_label, row.num_experts, row.num_gpus), ("thesis_d", 32, 4))
        self.assertEqual((row.expert_parallel, row.expert_tensor_parallel), (4, 1))
        self.assertEqual((row.micro_batch_size, row.global_batch_size), (10, 160))
        self.assertEqual(row.time_limit, "00:20:00")
        self.assertEqual(row.train_iters, 96)
        self.assertEqual(row.warmup_iters, 32)
        self.assertTrue(row.nsys_profile)
        self.assertEqual(row.throughput_window_size, 8)
        self.assertIn("model.moe_token_dispatcher_type=alltoall", row.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", row.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", row.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", row.extra_overrides)
        self.assertIn("profiling.use_nsys_profiler=true", row.extra_overrides)
        self.assertIn("profiling.profile_step_start=64", row.extra_overrides)
        self.assertIn("profiling.profile_step_end=72", row.extra_overrides)
        stage = matrix["stages"][PHASE70_D_E32_PHASE67_WINNER_WINDOWED_NSYS]
        self.assertEqual(stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertEqual(stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.moe_expert_capacity_factor=null", stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", stage["overrides"])

    def test_phase71_d_e32_overlap_clones_phase67_stack(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE71_D_E32_CURRENT_STACK_OVERLAP,
        )
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_h100_local.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        rows = _build_rows(matrix, PHASE71_D_E32_CURRENT_STACK_OVERLAP, max_gpus=4)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row.scale_label, row.num_experts, row.num_gpus), ("thesis_d", 32, 4))
        self.assertEqual((row.expert_parallel, row.expert_tensor_parallel), (4, 1))
        self.assertEqual((row.micro_batch_size, row.global_batch_size), (10, 160))
        self.assertEqual(row.time_limit, "00:20:00")
        self.assertEqual(row.train_iters, 360)
        self.assertEqual(row.warmup_iters, 184)
        self.assertFalse(row.nsys_profile)
        self.assertEqual(row.throughput_window_size, 12)
        self.assertIn("model.moe_token_dispatcher_type=alltoall", row.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", row.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=true", row.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", row.extra_overrides)
        stage = matrix["stages"][PHASE71_D_E32_CURRENT_STACK_OVERLAP]
        self.assertEqual(stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertEqual(stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertEqual(stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.use_transformer_engine_op_fuser=true", stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", stage["overrides"])

    def test_phase72_d_e32_nccl_stream_clones_phase67_stack(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE72_D_E32_CURRENT_STACK_NCCL_STREAM,
        )
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_h100_local.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        rows = _build_rows(matrix, PHASE72_D_E32_CURRENT_STACK_NCCL_STREAM, max_gpus=4)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row.scale_label, row.num_experts, row.num_gpus), ("thesis_d", 32, 4))
        self.assertEqual((row.expert_parallel, row.expert_tensor_parallel), (4, 1))
        self.assertEqual((row.micro_batch_size, row.global_batch_size), (10, 160))
        self.assertEqual(row.time_limit, "00:20:00")
        self.assertEqual(row.train_iters, 360)
        self.assertEqual(row.warmup_iters, 184)
        self.assertFalse(row.nsys_profile)
        self.assertEqual(row.throughput_window_size, 12)
        self.assertIn("model.moe_token_dispatcher_type=alltoall", row.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", row.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", row.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", row.extra_overrides)
        stage = matrix["stages"][PHASE72_D_E32_CURRENT_STACK_NCCL_STREAM]
        self.assertEqual(stage["env"]["PROOF_ENABLE_MOE_A2A_NCCL_STREAM"], "1")
        self.assertEqual(stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertEqual(stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.use_transformer_engine_op_fuser=true", stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", stage["overrides"])

    def test_phase73_d_e32_batched_dispatch_clones_phase67_stack(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE73_D_E32_BATCHED_DISPATCH,
        )
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_h100_local.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        rows = _build_rows(matrix, PHASE73_D_E32_BATCHED_DISPATCH, max_gpus=4)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row.scale_label, row.num_experts, row.num_gpus), ("thesis_d", 32, 4))
        self.assertEqual((row.expert_parallel, row.expert_tensor_parallel), (4, 1))
        self.assertEqual((row.micro_batch_size, row.global_batch_size), (10, 160))
        self.assertEqual(row.time_limit, "00:20:00")
        self.assertEqual(row.train_iters, 360)
        self.assertEqual(row.warmup_iters, 184)
        self.assertFalse(row.nsys_profile)
        self.assertEqual(row.throughput_window_size, 12)
        self.assertIn("model.moe_token_dispatcher_type=alltoall", row.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", row.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", row.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", row.extra_overrides)
        stage = matrix["stages"][PHASE73_D_E32_BATCHED_DISPATCH]
        self.assertEqual(stage["env"]["PROOF_ENABLE_MOE_A2A_BATCHED_DISPATCH"], "1")
        self.assertEqual(stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertEqual(stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.use_transformer_engine_op_fuser=true", stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", stage["overrides"])

    def test_phase74_d_e32_hybridep_uses_current_phase67_shape(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE74_D_E32_CURRENT_SHAPE_HYBRIDEP,
        )
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_h100_local.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        rows = _build_rows(matrix, PHASE74_D_E32_CURRENT_SHAPE_HYBRIDEP, max_gpus=4)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row.scale_label, row.num_experts, row.num_gpus), ("thesis_d", 32, 4))
        self.assertEqual((row.expert_parallel, row.expert_tensor_parallel), (4, 1))
        self.assertEqual((row.micro_batch_size, row.global_batch_size), (10, 160))
        self.assertEqual(row.time_limit, "00:20:00")
        self.assertEqual(row.train_iters, 160)
        self.assertEqual(row.warmup_iters, 32)
        self.assertFalse(row.nsys_profile)
        self.assertEqual(row.throughput_window_size, 12)
        self.assertIn("model.moe_token_dispatcher_type=flex", row.extra_overrides)
        self.assertIn("model.moe_flex_dispatcher_backend=hybridep", row.extra_overrides)
        self.assertIn("model.moe_hybridep_num_sms=16", row.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", row.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", row.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", row.extra_overrides)
        stage = matrix["stages"][PHASE74_D_E32_CURRENT_SHAPE_HYBRIDEP]
        self.assertEqual(
            stage["env"]["BRIDGE_TRAIN_PYTHON"],
            "/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-h100-hybridep-cu126/bin/python",
        )
        self.assertEqual(stage["env"]["PROOF_PREFER_PYTHON_ENV_CUDA_LIBS"], "1")
        self.assertEqual(stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.use_transformer_engine_op_fuser=true", stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", stage["overrides"])

    def test_phase75_d_e32_padded_equal_a2a_clones_phase67_stack(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE75_D_E32_PADDED_EQUAL_A2A,
        )
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_h100_local.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        rows = _build_rows(matrix, PHASE75_D_E32_PADDED_EQUAL_A2A, max_gpus=4)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row.scale_label, row.num_experts, row.num_gpus), ("thesis_d", 32, 4))
        self.assertEqual((row.expert_parallel, row.expert_tensor_parallel), (4, 1))
        self.assertEqual((row.micro_batch_size, row.global_batch_size), (10, 160))
        self.assertEqual(row.time_limit, "00:20:00")
        self.assertEqual(row.train_iters, 360)
        self.assertEqual(row.warmup_iters, 184)
        self.assertFalse(row.nsys_profile)
        self.assertEqual(row.throughput_window_size, 12)
        self.assertIn("model.moe_token_dispatcher_type=alltoall", row.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", row.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", row.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", row.extra_overrides)
        stage = matrix["stages"][PHASE75_D_E32_PADDED_EQUAL_A2A]
        self.assertEqual(stage["env"]["PROOF_ENABLE_MOE_A2A_PADDED_EQUAL_SPLITS"], "1")
        self.assertEqual(stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertEqual(stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.use_transformer_engine_op_fuser=true", stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", stage["overrides"])

    def test_phase76_d_e32_deepep_uses_current_phase67_shape(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE76_D_E32_CURRENT_SHAPE_DEEPEP,
        )
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_h100_local.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        rows = _build_rows(matrix, PHASE76_D_E32_CURRENT_SHAPE_DEEPEP, max_gpus=4)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row.scale_label, row.num_experts, row.num_gpus), ("thesis_d", 32, 4))
        self.assertEqual((row.expert_parallel, row.expert_tensor_parallel), (4, 1))
        self.assertEqual((row.micro_batch_size, row.global_batch_size), (10, 160))
        self.assertEqual(row.time_limit, "00:20:00")
        self.assertEqual(row.train_iters, 160)
        self.assertEqual(row.warmup_iters, 32)
        self.assertFalse(row.nsys_profile)
        self.assertEqual(row.throughput_window_size, 12)
        self.assertIn("model.moe_token_dispatcher_type=flex", row.extra_overrides)
        self.assertIn("model.moe_flex_dispatcher_backend=deepep", row.extra_overrides)
        self.assertIn("model.moe_shared_expert_overlap=false", row.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", row.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", row.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", row.extra_overrides)
        stage = matrix["stages"][PHASE76_D_E32_CURRENT_SHAPE_DEEPEP]
        self.assertEqual(
            stage["env"]["BRIDGE_TRAIN_PYTHON"],
            "/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-h100-deepep-cu126/bin/python",
        )
        self.assertEqual(stage["env"]["PROOF_PREFER_PYTHON_ENV_CUDA_LIBS"], "1")
        self.assertEqual(stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("nvidia/nvshmem/lib", stage["env"]["LD_LIBRARY_PATH"])
        self.assertIn("model.use_transformer_engine_op_fuser=true", stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", stage["overrides"])

    def test_phase77_d_e32_mbs12_clones_phase67_stack(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE77_D_E32_MBS12_MEMORY_EDGE,
        )
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_h100_local.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        rows = _build_rows(matrix, PHASE77_D_E32_MBS12_MEMORY_EDGE, max_gpus=4)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row.scale_label, row.num_experts, row.num_gpus), ("thesis_d", 32, 4))
        self.assertEqual((row.expert_parallel, row.expert_tensor_parallel), (4, 1))
        self.assertEqual((row.micro_batch_size, row.global_batch_size), (12, 192))
        self.assertEqual(row.time_limit, "00:20:00")
        self.assertEqual(row.train_iters, 360)
        self.assertEqual(row.warmup_iters, 184)
        self.assertFalse(row.nsys_profile)
        self.assertEqual(row.throughput_window_size, 12)
        self.assertIn("model.moe_token_dispatcher_type=alltoall", row.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", row.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", row.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", row.extra_overrides)
        stage = matrix["stages"][PHASE77_D_E32_MBS12_MEMORY_EDGE]
        self.assertEqual(stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertEqual(stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.use_transformer_engine_op_fuser=true", stage["overrides"])
        self.assertIn("model.moe_router_topk=1", stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", stage["overrides"])

    def test_phase78_d_e32_phase77_windowed_nsys_profiles_mbs12_shape(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE78_D_E32_PHASE77_WINDOWED_NSYS,
        )
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_h100_local.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        rows = _build_rows(matrix, PHASE78_D_E32_PHASE77_WINDOWED_NSYS, max_gpus=4)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row.scale_label, row.num_experts, row.num_gpus), ("thesis_d", 32, 4))
        self.assertEqual((row.expert_parallel, row.expert_tensor_parallel), (4, 1))
        self.assertEqual((row.micro_batch_size, row.global_batch_size), (12, 192))
        self.assertEqual(row.time_limit, "00:20:00")
        self.assertEqual(row.train_iters, 216)
        self.assertEqual(row.warmup_iters, 184)
        self.assertEqual(row.throughput_window_size, 8)
        self.assertTrue(row.nsys_profile)
        self.assertEqual(row.nsys_bin, "/opt/software/pc2/EB-SW/software/CUDA/12.6.0/bin/nsys")
        self.assertIn("model.moe_token_dispatcher_type=alltoall", row.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", row.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", row.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", row.extra_overrides)
        self.assertIn("profiling.use_nsys_profiler=true", row.extra_overrides)
        self.assertIn("profiling.profile_step_start=200", row.extra_overrides)
        self.assertIn("profiling.profile_step_end=208", row.extra_overrides)
        stage = matrix["stages"][PHASE78_D_E32_PHASE77_WINDOWED_NSYS]
        self.assertEqual(stage["launch"]["nsys_trace"], ["cuda", "nvtx"])
        self.assertEqual(stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertEqual(stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.moe_expert_capacity_factor=null", stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", stage["overrides"])

    def test_phase79_c_e32_phase64_lock_windowed_nsys_profiles_locked_shape(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE79_C_E32_PHASE64_LOCK_WINDOWED_NSYS,
        )
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_h100_local.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        rows = _build_rows(matrix, PHASE79_C_E32_PHASE64_LOCK_WINDOWED_NSYS, max_gpus=2)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row.scale_label, row.num_experts, row.num_gpus), ("thesis_c", 32, 2))
        self.assertEqual((row.expert_parallel, row.expert_tensor_parallel), (2, 1))
        self.assertEqual((row.micro_batch_size, row.global_batch_size), (11, 440))
        self.assertEqual(row.time_limit, "00:20:00")
        self.assertEqual(row.train_iters, 96)
        self.assertEqual(row.warmup_iters, 32)
        self.assertEqual(row.throughput_window_size, 8)
        self.assertTrue(row.nsys_profile)
        self.assertEqual(row.nsys_bin, "/opt/software/pc2/EB-SW/software/CUDA/12.6.0/bin/nsys")
        self.assertEqual(row.nsys_trace, ("cuda", "nvtx"))
        self.assertIn("model.moe_token_dispatcher_type=alltoall", row.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", row.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=true", row.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", row.extra_overrides)
        self.assertIn("profiling.use_nsys_profiler=true", row.extra_overrides)
        self.assertIn("profiling.profile_step_start=64", row.extra_overrides)
        self.assertIn("profiling.profile_step_end=72", row.extra_overrides)
        env = dict(row.extra_env)
        self.assertEqual(env["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(env["NCCL_GRAPH_REGISTER"], "0")
        self.assertEqual(env["PROOF_PROFILE_MOE_A2A_SYNC"], "1")
        self.assertEqual(env["PROOF_PROFILE_MOE_A2A_SYNC_POINTS"], "before_ep_alltoall")
        stage = matrix["stages"][PHASE79_C_E32_PHASE64_LOCK_WINDOWED_NSYS]
        self.assertIn("model.cuda_graph_scope=attn", stage["overrides"])
        self.assertIn("model.use_transformer_engine_op_fuser=true", stage["overrides"])
        self.assertIn("model.moe_router_topk=1", stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", stage["overrides"])

    def test_phase80_c_e32_phase64_mbs12_lock_windowed_nsys_profiles_exact_lock(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE80_C_E32_PHASE64_MBS12_LOCK_WINDOWED_NSYS,
        )
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_h100_local.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        rows = _build_rows(matrix, PHASE80_C_E32_PHASE64_MBS12_LOCK_WINDOWED_NSYS, max_gpus=2)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row.scale_label, row.num_experts, row.num_gpus), ("thesis_c", 32, 2))
        self.assertEqual((row.expert_parallel, row.expert_tensor_parallel), (2, 1))
        self.assertEqual((row.micro_batch_size, row.global_batch_size), (12, 480))
        self.assertEqual(row.time_limit, "00:20:00")
        self.assertEqual(row.train_iters, 96)
        self.assertEqual(row.warmup_iters, 32)
        self.assertEqual(row.throughput_window_size, 8)
        self.assertTrue(row.nsys_profile)
        self.assertEqual(row.nsys_bin, "/opt/software/pc2/EB-SW/software/CUDA/12.6.0/bin/nsys")
        self.assertEqual(row.nsys_trace, ("cuda", "nvtx"))
        self.assertIn("model.moe_token_dispatcher_type=alltoall", row.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", row.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=true", row.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", row.extra_overrides)
        self.assertIn("profiling.use_nsys_profiler=true", row.extra_overrides)
        self.assertIn("profiling.profile_step_start=64", row.extra_overrides)
        self.assertIn("profiling.profile_step_end=72", row.extra_overrides)
        env = dict(row.extra_env)
        self.assertEqual(env["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(env["NCCL_GRAPH_REGISTER"], "0")
        self.assertEqual(env["PROOF_PROFILE_MOE_A2A_SYNC"], "1")
        self.assertEqual(env["PROOF_PROFILE_MOE_A2A_SYNC_POINTS"], "before_ep_alltoall")
        stage = matrix["stages"][PHASE80_C_E32_PHASE64_MBS12_LOCK_WINDOWED_NSYS]
        self.assertIn("model.cuda_graph_scope=attn", stage["overrides"])
        self.assertIn("model.use_transformer_engine_op_fuser=true", stage["overrides"])
        self.assertIn("model.moe_router_topk=1", stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", stage["overrides"])

    def test_phase0_check_routes_b_e32_below_target_to_local_optimization(self) -> None:
        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE0,
            PHASE1_B_E32_LOCAL,
            check_phase0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            planned_path = output_root / f"{PHASE0}_planned_rows.csv"
            planned = {
                "stage": PHASE0,
                "family": "thesis_switch_moe",
                "scale_label": "thesis_b",
                "variant_label": "phase0_b_e32_ep1_ag_mbs16_clean",
                "num_experts": "32",
                "num_gpus": "1",
            }
            with planned_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(planned))
                writer.writeheader()
                writer.writerow(planned)
            row_root = (
                output_root
                / PHASE0
                / "thesis_switch_moe"
                / "thesis_b"
                / "g1"
                / "phase0_b_e32_ep1_ag_mbs16_clean"
            )
            row_root.mkdir(parents=True)
            (row_root / "probe_result.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "proposal_mfu_pct_of_peak": 18.0,
                        "median_tokens_per_second_per_gpu": 155000,
                        "step_time_cv_pct": 2.0,
                        "max_reserved_gb": 76.0,
                        "drop_metric_lines": 2,
                        "max_dropped_assignment_rate": 0.0,
                        "max_tokens_with_zero_kept_experts": 0.0,
                    }
                ),
                encoding="utf-8",
            )

            rows = check_phase0(output_root)

        self.assertEqual(rows[0]["gate_status"], "pass")
        self.assertEqual(rows[0]["next_action"], "run_phase1_local_b_e32")
        self.assertEqual(rows[0]["recommended_stage"], PHASE1_B_E32_LOCAL)

    def test_phase0_check_accepts_missing_drop_lines_when_config_is_dropless(self) -> None:
        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import PHASE0, check_phase0

        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            planned_path = output_root / f"{PHASE0}_planned_rows.csv"
            planned = {
                "stage": PHASE0,
                "family": "thesis_switch_moe",
                "scale_label": "thesis_b",
                "variant_label": "phase0_b_e32_ep1_ag_mbs16_clean",
                "num_experts": "32",
                "num_gpus": "1",
            }
            with planned_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(planned))
                writer.writeheader()
                writer.writerow(planned)
            row_root = (
                output_root
                / PHASE0
                / "thesis_switch_moe"
                / "thesis_b"
                / "g1"
                / "phase0_b_e32_ep1_ag_mbs16_clean"
            )
            row_root.mkdir(parents=True)
            (row_root / "probe_result.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "proposal_mfu_pct_of_peak": 22.0,
                        "median_tokens_per_second_per_gpu": 190000,
                        "step_time_cv_pct": 2.0,
                        "max_reserved_gb": 63.0,
                    }
                ),
                encoding="utf-8",
            )
            (row_root / "scaling_config.json").write_text(
                json.dumps(
                    {
                        "profiles": {
                            "p": {
                                "training": {
                                    "overrides": [
                                        "model.moe_expert_capacity_factor=null",
                                        "model.moe_pad_expert_input_to_capacity=false",
                                    ]
                                }
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            rows = check_phase0(output_root)

        self.assertEqual(rows[0]["gate_status"], "pass")
        self.assertTrue(rows[0]["dropless_config_proven"])

    def test_phase2_check_rejects_clean_overlap_without_throughput_gain(self) -> None:
        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE0,
            PHASE2_EP_OVERLAP,
            check_phase2,
        )

        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            phase0_planned = {
                "stage": PHASE0,
                "family": "thesis_switch_moe",
                "scale_label": "thesis_d",
                "variant_label": "phase0_d_e32_ep4_a2a_mbs4_clean",
                "num_experts": "32",
                "num_gpus": "4",
            }
            phase2_planned = {
                "stage": PHASE2_EP_OVERLAP,
                "family": "thesis_switch_moe",
                "scale_label": "thesis_d",
                "variant_label": "phase2_d_e32_ep4_a2a_mbs4_gbs256_overlap",
                "num_experts": "32",
                "num_gpus": "4",
            }
            for stage, planned in ((PHASE0, phase0_planned), (PHASE2_EP_OVERLAP, phase2_planned)):
                with (output_root / f"{stage}_planned_rows.csv").open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(planned))
                    writer.writeheader()
                    writer.writerow(planned)

            phase0_root = output_root / PHASE0 / "thesis_switch_moe" / "thesis_d" / "g4" / phase0_planned["variant_label"]
            phase2_root = (
                output_root / PHASE2_EP_OVERLAP / "thesis_switch_moe" / "thesis_d" / "g4" / phase2_planned["variant_label"]
            )
            for root, mfu, tok in ((phase0_root, 14.36, 40143.33), (phase2_root, 14.4, 41945.73)):
                root.mkdir(parents=True)
                (root / "probe_result.json").write_text(
                    json.dumps(
                        {
                            "status": "ok",
                            "proposal_mfu_pct_of_peak": mfu,
                            "median_tokens_per_second_per_gpu": tok,
                            "step_time_cv_pct": 2.0,
                            "max_reserved_gb": 80.0,
                            "drop_metric_lines": 2,
                            "max_dropped_assignment_rate": 0.0,
                            "max_tokens_with_zero_kept_experts": 0.0,
                        }
                    ),
                    encoding="utf-8",
                )

            rows = check_phase2(output_root)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["health_status"], "pass")
        self.assertEqual(rows[0]["optimization_status"], "fail")
        self.assertEqual(rows[0]["next_action"], "overlap_not_effective_try_next_controlled_path")
        self.assertLess(float(rows[0]["throughput_improvement_pct"]), 10.0)

    def test_phase1_check_rejects_partial_measurement_window(self) -> None:
        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE0,
            PHASE1_B_E32_LOCAL,
            check_phase1,
        )

        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            phase0_planned = {
                "stage": PHASE0,
                "family": "thesis_switch_moe",
                "scale_label": "thesis_b",
                "variant_label": "phase0_b_e32_ep1_ag_mbs16_clean",
                "num_experts": "32",
                "num_gpus": "1",
            }
            phase1_planned = {
                "stage": PHASE1_B_E32_LOCAL,
                "family": "thesis_switch_moe",
                "scale_label": "thesis_b",
                "variant_label": "phase1_b_e32_ep1_ag_mbs16_gbs128_bf16",
                "num_experts": "32",
                "num_gpus": "1",
            }
            for stage, planned in ((PHASE0, phase0_planned), (PHASE1_B_E32_LOCAL, phase1_planned)):
                with (output_root / f"{stage}_planned_rows.csv").open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(planned))
                    writer.writeheader()
                    writer.writerow(planned)

            phase0_root = output_root / PHASE0 / "thesis_switch_moe" / "thesis_b" / "g1" / phase0_planned["variant_label"]
            phase1_root = (
                output_root / PHASE1_B_E32_LOCAL / "thesis_switch_moe" / "thesis_b" / "g1" / phase1_planned["variant_label"]
            )
            phase0_root.mkdir(parents=True)
            phase1_root.mkdir(parents=True)
            common = {
                "status": "ok",
                "proposal_mfu_pct_of_peak": 21.0,
                "median_tokens_per_second_per_gpu": 181937.05,
                "step_time_cv_pct": 2.0,
                "max_reserved_gb": 63.0,
                "drop_metric_lines": 2,
                "max_dropped_assignment_rate": 0.0,
                "max_tokens_with_zero_kept_experts": 0.0,
            }
            (phase0_root / "probe_result.json").write_text(
                json.dumps(common | {"steps_counted": 12, "throughput_window_size": 12}),
                encoding="utf-8",
            )
            (phase1_root / "probe_result.json").write_text(
                json.dumps(
                    common
                    | {
                        "proposal_mfu_pct_of_peak": 26.0,
                        "median_tokens_per_second_per_gpu": 225000.0,
                        "steps_counted": 3,
                        "throughput_window_size": 12,
                    }
                ),
                encoding="utf-8",
            )

            rows = check_phase1(output_root)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["health_status"], "fail")
        self.assertIn("steps_counted=3 below 12", rows[0]["health_notes"])

    def test_h100_phase1_and_phase2_stages_match_goal_loop(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.check_h100_moe_phase01 import (
            PHASE1_B_E32_LOCAL,
            PHASE2_C_E32_OVERLAP,
            PHASE2_EP_OVERLAP,
            PHASE5B_E16_LOCAL_30PCT_PUSH,
            PHASE5C_E16_LOCAL_MEMORY_EDGE,
            PHASE5_E16_30PCT_PUSH,
            PHASE6_E32_LOCAL_MEMORY_RELIEF,
            PHASE7_E32_COMM_30PCT_PUSH,
            PHASE8_E32_MEMORY_EDGE_RECOMPUTE,
            PHASE9_CURRENT_WINNER_NSYS,
            PHASE10_COMM_ENV_ABLATION,
            PHASE11_FP8_CURRENT_LOCK_VIABILITY,
            PHASE12_FP8_NO_ROUTER_PADDING_ANCHOR,
            PHASE13_BF16_CUDA_GRAPH_ATTN_CURRENT_LOCK,
            PHASE14_D_E16_EP4_LAYOUT_CROSSOVER,
            PHASE15_COMM_CPU_AFFINITY_PROBE,
            PHASE16_D_E32_STABILITY_REPLAY,
            PHASE19_EP1_TOPK1_FASTPATH_PROBE,
            PHASE20_NEARMISS_MEMORY_STABILITY_PROBE,
            PHASE21_C_E32_PHASE20_WINNER_NSYS,
            PHASE22_C_E32_LIGHT_NSYS,
            PHASE23_MAX_CONNECTIONS32_PROBE,
            PHASE24_ETP_LAYOUT_CROSSOVER,
            PHASE25_EP1_DISPATCHER_CROSSOVER,
            PHASE26_D_HARD_LOCKS_LIGHT_NSYS,
            PHASE27_D_E32_RECOMPUTE_OVERLAP_PROBE,
            PHASE28_DISPATCH_WGRAD_OVERLAP_PROBE,
            PHASE29_MEMORY_RELIEF_NEARMISS_PROBE,
            PHASE30_A2A_SYNC_ATTRIBUTION,
            PHASE31_A2A_SYNC_POINT_REPLAY,
            PHASE32_A2A_NCCL_STREAM_PROBE,
            PHASE34_E32_HYBRIDEP_DISPATCHER_PROBE,
            PHASE35_E32_HYBRIDEP_UNFUSED_PROBE,
            PHASE36_E16_CORE_ATTN_RECOMPUTE_PROBE,
            PHASE39_E32_HYBRIDEP_CUDA126_PROBE,
            PHASE40_E16_TE_OP_FUSER_PROBE,
            PHASE41_E16_RESIDUAL_30PCT_PROBE,
            PHASE42_E32_LOCAL_TE_OP_FUSER_PROBE,
            PHASE43_E32_LOCAL_MEMORY_EDGE_PROBE,
            PHASE44_D_E16_CUDA_GRAPH_TE_OP_FUSER_PROBE,
            PHASE45_D_E16_GRAPH_OPFUSER_NSYS,
            PHASE46_AB_E32_LOCAL_WINNER_LIGHT_NSYS,
            PHASE47_D_E16_LOCK_NSYS_REPLAY,
            PHASE48_A_E32_CUDA_GRAPH_ATTN_PROBE,
            PHASE49_D_E32_PRECISION_STABILITY_REPLAY,
            PHASE50_D_E32_PRECISION_PLATEAU_CONFIRM,
            PHASE52_A2A_CPU_SPLIT_LISTS_PROBE,
            PHASE53_B_E32_MEMORY_EDGE_REFINE,
            PHASE54_D_E16_CURRENT_STACK_OVERLAP_PROBE,
            PHASE55_D_E16_OVERLAP_WINNER_LIGHT_NSYS,
            PHASE56_D_E16_SOCKET_GRAPH_REGISTER_PROBE,
            PHASE57_D_E16_GBS384_PROBE,
            PHASE58_E32_LOCAL_GBS_AMORTIZATION_PROBE,
            PHASE59_D_E32_SPLIT_LISTS_TRANSFER_PROBE,
            PHASE60_E32_A2A_TE_OP_FUSER_TRANSFER,
            PHASE61_D_E32_SPLIT_LISTS_WINNER_LIGHT_NSYS,
            PHASE62_C_E32_MBS_EDGE_TE_OP_FUSER_PROBE,
            PHASE63_C_E32_PHASE62_WINNER_LIGHT_NSYS,
            PHASE64_C_E32_PRECISION_MBS_EDGE_PROBE,
            PHASE65_D_E32_SPLIT_LISTS_OP_FUSER_MBS_EDGE,
            PHASE66_D_E32_PHASE65_WINNER_LIGHT_NSYS,
            PHASE67_D_E32_MBS10_MEMORY_EDGE,
            PHASE68_D_E32_PHASE67_WINNER_LIGHT_NSYS,
        )
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_h100_local.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))

        phase1_rows = _build_rows(matrix, PHASE1_B_E32_LOCAL, max_gpus=4)
        phase2_rows = _build_rows(matrix, PHASE2_EP_OVERLAP, max_gpus=4)
        phase2_c_rows = _build_rows(matrix, PHASE2_C_E32_OVERLAP, max_gpus=4)
        phase2_c_nsys_rows = _build_rows(matrix, "h100_k200_ad_phase2_c_e32_nsys_winner", max_gpus=4)
        phase5_rows = _build_rows(matrix, PHASE5_E16_30PCT_PUSH, max_gpus=4)
        phase5b_rows = _build_rows(matrix, PHASE5B_E16_LOCAL_30PCT_PUSH, max_gpus=4)
        phase5c_rows = _build_rows(matrix, PHASE5C_E16_LOCAL_MEMORY_EDGE, max_gpus=4)
        phase6_rows = _build_rows(matrix, PHASE6_E32_LOCAL_MEMORY_RELIEF, max_gpus=4)
        phase7_rows = _build_rows(matrix, PHASE7_E32_COMM_30PCT_PUSH, max_gpus=4)
        phase8_rows = _build_rows(matrix, PHASE8_E32_MEMORY_EDGE_RECOMPUTE, max_gpus=4)
        phase9_rows = _build_rows(matrix, PHASE9_CURRENT_WINNER_NSYS, max_gpus=4)
        phase10_rows = _build_rows(matrix, PHASE10_COMM_ENV_ABLATION, max_gpus=4)
        phase11_rows = _build_rows(matrix, PHASE11_FP8_CURRENT_LOCK_VIABILITY, max_gpus=4)
        phase12_rows = _build_rows(matrix, PHASE12_FP8_NO_ROUTER_PADDING_ANCHOR, max_gpus=4)
        phase13_rows = _build_rows(matrix, PHASE13_BF16_CUDA_GRAPH_ATTN_CURRENT_LOCK, max_gpus=4)
        phase14_rows = _build_rows(matrix, PHASE14_D_E16_EP4_LAYOUT_CROSSOVER, max_gpus=4)
        phase15_rows = _build_rows(matrix, PHASE15_COMM_CPU_AFFINITY_PROBE, max_gpus=4)
        phase16_rows = _build_rows(matrix, PHASE16_D_E32_STABILITY_REPLAY, max_gpus=4)
        phase19_rows = _build_rows(matrix, PHASE19_EP1_TOPK1_FASTPATH_PROBE, max_gpus=4)
        phase20_rows = _build_rows(matrix, PHASE20_NEARMISS_MEMORY_STABILITY_PROBE, max_gpus=4)
        phase21_rows = _build_rows(matrix, PHASE21_C_E32_PHASE20_WINNER_NSYS, max_gpus=4)
        phase22_rows = _build_rows(matrix, PHASE22_C_E32_LIGHT_NSYS, max_gpus=4)
        phase23_rows = _build_rows(matrix, PHASE23_MAX_CONNECTIONS32_PROBE, max_gpus=4)
        phase24_rows = _build_rows(matrix, PHASE24_ETP_LAYOUT_CROSSOVER, max_gpus=4)
        phase25_rows = _build_rows(matrix, PHASE25_EP1_DISPATCHER_CROSSOVER, max_gpus=4)
        phase26_rows = _build_rows(matrix, PHASE26_D_HARD_LOCKS_LIGHT_NSYS, max_gpus=4)
        phase27_rows = _build_rows(matrix, PHASE27_D_E32_RECOMPUTE_OVERLAP_PROBE, max_gpus=4)
        phase28_rows = _build_rows(matrix, PHASE28_DISPATCH_WGRAD_OVERLAP_PROBE, max_gpus=4)
        phase29_rows = _build_rows(matrix, PHASE29_MEMORY_RELIEF_NEARMISS_PROBE, max_gpus=4)
        phase30_rows = _build_rows(matrix, PHASE30_A2A_SYNC_ATTRIBUTION, max_gpus=4)
        phase31_rows = _build_rows(matrix, PHASE31_A2A_SYNC_POINT_REPLAY, max_gpus=4)
        phase32_rows = _build_rows(matrix, PHASE32_A2A_NCCL_STREAM_PROBE, max_gpus=4)
        phase34_rows = _build_rows(matrix, PHASE34_E32_HYBRIDEP_DISPATCHER_PROBE, max_gpus=4)
        phase35_rows = _build_rows(matrix, PHASE35_E32_HYBRIDEP_UNFUSED_PROBE, max_gpus=4)
        phase36_rows = _build_rows(matrix, PHASE36_E16_CORE_ATTN_RECOMPUTE_PROBE, max_gpus=4)
        phase39_rows = _build_rows(matrix, PHASE39_E32_HYBRIDEP_CUDA126_PROBE, max_gpus=4)
        phase40_rows = _build_rows(matrix, PHASE40_E16_TE_OP_FUSER_PROBE, max_gpus=4)
        phase41_rows = _build_rows(matrix, PHASE41_E16_RESIDUAL_30PCT_PROBE, max_gpus=4)
        phase42_rows = _build_rows(matrix, PHASE42_E32_LOCAL_TE_OP_FUSER_PROBE, max_gpus=4)
        phase43_rows = _build_rows(matrix, PHASE43_E32_LOCAL_MEMORY_EDGE_PROBE, max_gpus=4)
        phase44_rows = _build_rows(matrix, PHASE44_D_E16_CUDA_GRAPH_TE_OP_FUSER_PROBE, max_gpus=4)
        phase45_rows = _build_rows(matrix, PHASE45_D_E16_GRAPH_OPFUSER_NSYS, max_gpus=4)
        phase46_rows = _build_rows(matrix, PHASE46_AB_E32_LOCAL_WINNER_LIGHT_NSYS, max_gpus=4)
        phase47_rows = _build_rows(matrix, PHASE47_D_E16_LOCK_NSYS_REPLAY, max_gpus=4)
        phase48_rows = _build_rows(matrix, PHASE48_A_E32_CUDA_GRAPH_ATTN_PROBE, max_gpus=4)
        phase49_rows = _build_rows(matrix, PHASE49_D_E32_PRECISION_STABILITY_REPLAY, max_gpus=4)
        phase50_rows = _build_rows(matrix, PHASE50_D_E32_PRECISION_PLATEAU_CONFIRM, max_gpus=4)
        phase52_rows = _build_rows(matrix, PHASE52_A2A_CPU_SPLIT_LISTS_PROBE, max_gpus=4)
        phase53_rows = _build_rows(matrix, PHASE53_B_E32_MEMORY_EDGE_REFINE, max_gpus=4)
        phase54_rows = _build_rows(matrix, PHASE54_D_E16_CURRENT_STACK_OVERLAP_PROBE, max_gpus=4)
        phase55_rows = _build_rows(matrix, PHASE55_D_E16_OVERLAP_WINNER_LIGHT_NSYS, max_gpus=4)
        phase56_rows = _build_rows(matrix, PHASE56_D_E16_SOCKET_GRAPH_REGISTER_PROBE, max_gpus=4)
        phase57_rows = _build_rows(matrix, PHASE57_D_E16_GBS384_PROBE, max_gpus=4)
        phase58_rows = _build_rows(matrix, PHASE58_E32_LOCAL_GBS_AMORTIZATION_PROBE, max_gpus=4)
        phase59_rows = _build_rows(matrix, PHASE59_D_E32_SPLIT_LISTS_TRANSFER_PROBE, max_gpus=4)
        phase60_rows = _build_rows(matrix, PHASE60_E32_A2A_TE_OP_FUSER_TRANSFER, max_gpus=4)
        phase61_rows = _build_rows(matrix, PHASE61_D_E32_SPLIT_LISTS_WINNER_LIGHT_NSYS, max_gpus=4)
        phase62_rows = _build_rows(matrix, PHASE62_C_E32_MBS_EDGE_TE_OP_FUSER_PROBE, max_gpus=4)
        phase63_rows = _build_rows(matrix, PHASE63_C_E32_PHASE62_WINNER_LIGHT_NSYS, max_gpus=4)
        phase64_rows = _build_rows(matrix, PHASE64_C_E32_PRECISION_MBS_EDGE_PROBE, max_gpus=4)
        phase65_rows = _build_rows(matrix, PHASE65_D_E32_SPLIT_LISTS_OP_FUSER_MBS_EDGE, max_gpus=4)
        phase66_rows = _build_rows(matrix, PHASE66_D_E32_PHASE65_WINNER_LIGHT_NSYS, max_gpus=4)
        phase67_rows = _build_rows(matrix, PHASE67_D_E32_MBS10_MEMORY_EDGE, max_gpus=4)
        phase68_rows = _build_rows(matrix, PHASE68_D_E32_PHASE67_WINNER_LIGHT_NSYS, max_gpus=4)

        self.assertEqual(len(phase1_rows), 3)
        self.assertEqual({row.scale_label for row in phase1_rows}, {"thesis_b"})
        self.assertEqual({row.num_experts for row in phase1_rows}, {32})
        self.assertEqual({row.expert_parallel for row in phase1_rows}, {1})
        self.assertEqual(
            {(row.micro_batch_size, row.global_batch_size) for row in phase1_rows},
            {(16, 128), (32, 128), (32, 256)},
        )

        self.assertEqual(len(phase2_rows), 6)
        self.assertEqual({row.expert_parallel for row in phase2_rows}, {2, 4})
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.expert_parallel) for row in phase2_rows},
            {("thesis_d", 32, 4), ("thesis_d", 16, 2), ("thesis_c", 32, 2)},
        )
        self.assertEqual({row.micro_batch_size for row in phase2_rows if row.num_experts == 32}, {4, 8})
        self.assertEqual({row.global_batch_size for row in phase2_rows}, {128, 256})
        self.assertEqual(len(phase5_rows), 8)
        self.assertEqual({row.num_experts for row in phase5_rows}, {16})
        self.assertEqual(
            {(row.scale_label, row.expert_parallel) for row in phase5_rows},
            {("thesis_a", 1), ("thesis_b", 1), ("thesis_c", 1), ("thesis_d", 2)},
        )
        self.assertTrue(all(row.time_limit == "00:20:00" for row in phase5_rows))
        self.assertTrue(any("optimizer.use_precision_aware_optimizer=true" in row.extra_overrides for row in phase5_rows))

        self.assertEqual(len(phase5b_rows), 8)
        self.assertEqual({row.num_experts for row in phase5b_rows}, {16})
        self.assertEqual({row.scale_label for row in phase5b_rows}, {"thesis_a", "thesis_b", "thesis_c"})
        self.assertEqual({row.expert_parallel for row in phase5b_rows}, {1})
        self.assertTrue(all(row.time_limit == "00:20:00" for row in phase5b_rows))
        phase5b_precision_rows = [
            row for row in phase5b_rows if "optimizer.use_precision_aware_optimizer=true" in row.extra_overrides
        ]
        self.assertEqual(len(phase5b_precision_rows), 2)
        self.assertTrue(
            all("optimizer.use_distributed_optimizer=true" in row.extra_overrides for row in phase5b_precision_rows)
        )
        self.assertTrue(all("ddp.use_distributed_optimizer=true" in row.extra_overrides for row in phase5b_precision_rows))

        self.assertEqual(len(phase5c_rows), 4)
        self.assertEqual({row.num_experts for row in phase5c_rows}, {16})
        self.assertEqual({row.scale_label for row in phase5c_rows}, {"thesis_b", "thesis_c"})
        self.assertEqual({row.expert_parallel for row in phase5c_rows}, {1})
        self.assertEqual(
            {(row.scale_label, row.micro_batch_size, row.global_batch_size) for row in phase5c_rows},
            {
                ("thesis_b", 40, 160),
                ("thesis_b", 44, 176),
                ("thesis_c", 17, 136),
                ("thesis_c", 18, 144),
            },
        )
        self.assertTrue(all(row.time_limit == "00:20:00" for row in phase5c_rows))

        self.assertEqual(len(phase6_rows), 6)
        self.assertEqual({row.num_experts for row in phase6_rows}, {32})
        self.assertEqual({row.scale_label for row in phase6_rows}, {"thesis_a", "thesis_b"})
        self.assertEqual({row.expert_parallel for row in phase6_rows}, {1})
        self.assertEqual(
            {(row.scale_label, row.micro_batch_size, row.global_batch_size) for row in phase6_rows},
            {
                ("thesis_a", 72, 144),
                ("thesis_a", 80, 160),
                ("thesis_b", 24, 192),
                ("thesis_b", 28, 168),
                ("thesis_b", 32, 128),
            },
        )
        phase6_precision_rows = [
            row for row in phase6_rows if "optimizer.use_precision_aware_optimizer=true" in row.extra_overrides
        ]
        self.assertEqual(len(phase6_precision_rows), 1)
        self.assertIn("optimizer.use_distributed_optimizer=true", phase6_precision_rows[0].extra_overrides)
        self.assertIn("ddp.use_distributed_optimizer=true", phase6_precision_rows[0].extra_overrides)
        self.assertTrue(all(row.time_limit == "00:20:00" for row in phase6_rows))

        self.assertEqual(len(phase7_rows), 8)
        self.assertEqual({row.num_experts for row in phase7_rows}, {32})
        self.assertEqual({row.scale_label for row in phase7_rows}, {"thesis_c", "thesis_d"})
        self.assertEqual({row.num_gpus for row in phase7_rows}, {2, 4})
        self.assertEqual({row.expert_parallel for row in phase7_rows}, {2, 4})
        self.assertEqual({row.time_limit for row in phase7_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase7_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase7_rows}, {32})
        self.assertEqual(
            {(row.scale_label, row.expert_parallel, row.micro_batch_size, row.global_batch_size) for row in phase7_rows},
            {
                ("thesis_c", 2, 8, 384),
                ("thesis_c", 2, 10, 240),
                ("thesis_c", 2, 12, 240),
                ("thesis_d", 4, 8, 128),
                ("thesis_d", 4, 8, 256),
                ("thesis_d", 4, 10, 160),
            },
        )
        phase7_precision_rows = [
            row for row in phase7_rows if "optimizer.use_precision_aware_optimizer=true" in row.extra_overrides
        ]
        self.assertEqual(len(phase7_precision_rows), 5)
        self.assertTrue(
            all("optimizer.use_distributed_optimizer=true" in row.extra_overrides for row in phase7_precision_rows)
        )
        self.assertTrue(all("ddp.use_distributed_optimizer=true" in row.extra_overrides for row in phase7_precision_rows))

        self.assertEqual(len(phase8_rows), 6)
        self.assertEqual({row.num_experts for row in phase8_rows}, {32})
        self.assertEqual({row.scale_label for row in phase8_rows}, {"thesis_c", "thesis_d"})
        self.assertEqual({row.num_gpus for row in phase8_rows}, {2, 4})
        self.assertEqual({row.expert_parallel for row in phase8_rows}, {2, 4})
        self.assertEqual({row.time_limit for row in phase8_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase8_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase8_rows}, {32})
        self.assertEqual(
            {(row.scale_label, row.expert_parallel, row.micro_batch_size, row.global_batch_size) for row in phase8_rows},
            {
                ("thesis_c", 2, 10, 240),
                ("thesis_c", 2, 12, 240),
                ("thesis_d", 4, 8, 256),
                ("thesis_d", 4, 10, 160),
                ("thesis_d", 4, 12, 192),
                ("thesis_d", 4, 16, 256),
            },
        )
        self.assertTrue(all("model.recompute_granularity=selective" in row.extra_overrides for row in phase8_rows))
        phase8_precision_rows = [
            row for row in phase8_rows if "optimizer.use_precision_aware_optimizer=true" in row.extra_overrides
        ]
        self.assertEqual(len(phase8_precision_rows), 4)
        self.assertTrue(
            all("optimizer.use_distributed_optimizer=true" in row.extra_overrides for row in phase8_precision_rows)
        )
        self.assertTrue(all("ddp.use_distributed_optimizer=true" in row.extra_overrides for row in phase8_precision_rows))

        self.assertEqual(len(phase9_rows), 3)
        self.assertEqual({row.scale_label for row in phase9_rows}, {"thesis_c", "thesis_d"})
        self.assertEqual({row.num_experts for row in phase9_rows}, {16, 32})
        self.assertEqual({row.num_gpus for row in phase9_rows}, {2, 4})
        self.assertEqual({row.time_limit for row in phase9_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase9_rows}, {96})
        self.assertEqual({row.warmup_iters for row in phase9_rows}, {16})
        self.assertTrue(all(row.nsys_profile for row in phase9_rows))
        self.assertEqual({row.nsys_bin for row in phase9_rows}, {"/opt/software/pc2/EB-SW/software/CUDA/12.6.0/bin/nsys"})
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.expert_parallel, row.micro_batch_size, row.global_batch_size) for row in phase9_rows},
            {
                ("thesis_d", 16, 2, 8, 256),
                ("thesis_c", 32, 2, 8, 384),
                ("thesis_d", 32, 4, 8, 128),
            },
        )
        self.assertTrue(all("profiling.use_nsys_profiler=true" in row.extra_overrides for row in phase9_rows))

        self.assertEqual(len(phase10_rows), 7)
        self.assertEqual({row.scale_label for row in phase10_rows}, {"thesis_c", "thesis_d"})
        self.assertEqual({row.num_experts for row in phase10_rows}, {16, 32})
        self.assertEqual({row.num_gpus for row in phase10_rows}, {2, 4})
        self.assertEqual({row.expert_parallel for row in phase10_rows}, {2, 4})
        self.assertEqual({row.time_limit for row in phase10_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase10_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase10_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase10_rows))
        self.assertEqual(
            {
                (row.scale_label, row.num_experts, row.expert_parallel, row.micro_batch_size, row.global_batch_size)
                for row in phase10_rows
            },
            {
                ("thesis_d", 16, 2, 8, 256),
                ("thesis_c", 32, 2, 8, 384),
                ("thesis_d", 32, 4, 8, 128),
            },
        )
        self.assertEqual(
            sum(1 for row in phase10_rows if dict(row.extra_env).get("NCCL_PROTO") == "Simple"),
            3,
        )
        self.assertEqual(
            sum(1 for row in phase10_rows if dict(row.extra_env).get("NCCL_PROTO") == "LL128"),
            3,
        )
        maxconn1_rows = [row for row in phase10_rows if dict(row.extra_env).get("CUDA_DEVICE_MAX_CONNECTIONS") == "1"]
        self.assertEqual(len(maxconn1_rows), 1)
        self.assertEqual(maxconn1_rows[0].scale_label, "thesis_d")
        self.assertEqual(maxconn1_rows[0].num_experts, 32)
        phase10_d_e32_rows = [row for row in phase10_rows if row.scale_label == "thesis_d" and row.num_experts == 32]
        self.assertEqual(len(phase10_d_e32_rows), 3)
        self.assertTrue(
            all("model.overlap_moe_expert_parallel_comm=false" in row.extra_overrides for row in phase10_d_e32_rows)
        )
        self.assertTrue(all("model.recompute_granularity=selective" in row.extra_overrides for row in phase10_d_e32_rows))
        phase10_precision_rows = [
            row for row in phase10_rows if "optimizer.use_precision_aware_optimizer=true" in row.extra_overrides
        ]
        self.assertEqual(len(phase10_precision_rows), 5)

        self.assertEqual(len(phase11_rows), 8)
        self.assertEqual({row.scale_label for row in phase11_rows}, {"thesis_a", "thesis_b", "thesis_c", "thesis_d"})
        self.assertEqual({row.num_experts for row in phase11_rows}, {16, 32})
        self.assertEqual({row.num_gpus for row in phase11_rows}, {1, 2, 4})
        self.assertEqual({row.time_limit for row in phase11_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase11_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase11_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase11_rows))
        self.assertEqual(
            {
                (row.scale_label, row.num_experts, row.expert_parallel, row.micro_batch_size, row.global_batch_size)
                for row in phase11_rows
            },
            {
                ("thesis_a", 16, 1, 64, 256),
                ("thesis_b", 16, 1, 40, 160),
                ("thesis_c", 16, 1, 20, 160),
                ("thesis_d", 16, 2, 8, 256),
                ("thesis_a", 32, 1, 72, 144),
                ("thesis_b", 32, 1, 32, 128),
                ("thesis_c", 32, 2, 8, 384),
                ("thesis_d", 32, 4, 8, 128),
            },
        )
        self.assertTrue(
            all("mixed_precision=bf16_with_fp8_current_scaling_mixed" in row.extra_overrides for row in phase11_rows)
        )
        self.assertTrue(all("model.moe_router_dtype=fp32" in row.extra_overrides for row in phase11_rows))
        self.assertTrue(all("model.moe_router_padding_for_fp8=true" in row.extra_overrides for row in phase11_rows))
        self.assertTrue(all("model.moe_expert_capacity_factor=null" in row.extra_overrides for row in phase11_rows))
        self.assertTrue(all("model.moe_pad_expert_input_to_capacity=false" in row.extra_overrides for row in phase11_rows))
        phase11_ep1_rows = [row for row in phase11_rows if row.expert_parallel == 1]
        self.assertTrue(
            all("model.overlap_moe_expert_parallel_comm=false" in row.extra_overrides for row in phase11_ep1_rows)
        )
        self.assertTrue(all("model.delay_wgrad_compute=false" in row.extra_overrides for row in phase11_ep1_rows))
        phase11_precision_rows = [
            row for row in phase11_rows if "optimizer.use_precision_aware_optimizer=true" in row.extra_overrides
        ]
        self.assertEqual(len(phase11_precision_rows), 4)
        self.assertTrue(
            all("optimizer.use_distributed_optimizer=true" in row.extra_overrides for row in phase11_precision_rows)
        )
        self.assertTrue(all("ddp.use_distributed_optimizer=true" in row.extra_overrides for row in phase11_precision_rows))
        phase11_d_e32 = [
            row for row in phase11_rows if row.scale_label == "thesis_d" and row.num_experts == 32
        ][0]
        self.assertIn("model.recompute_granularity=selective", phase11_d_e32.extra_overrides)
        self.assertIn("model.recompute_modules=['moe_act']", phase11_d_e32.extra_overrides)

        self.assertEqual(len(phase12_rows), 6)
        self.assertEqual({row.scale_label for row in phase12_rows}, {"thesis_b", "thesis_c", "thesis_d"})
        self.assertEqual({row.num_experts for row in phase12_rows}, {16, 32})
        self.assertEqual({row.num_gpus for row in phase12_rows}, {1, 2, 4})
        self.assertEqual({row.time_limit for row in phase12_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase12_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase12_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase12_rows))
        self.assertEqual(
            {
                (row.scale_label, row.num_experts, row.expert_parallel, row.micro_batch_size, row.global_batch_size)
                for row in phase12_rows
            },
            {
                ("thesis_b", 16, 1, 40, 160),
                ("thesis_c", 16, 1, 20, 160),
                ("thesis_d", 16, 2, 8, 256),
                ("thesis_b", 32, 1, 32, 128),
                ("thesis_c", 32, 2, 8, 384),
                ("thesis_d", 32, 4, 8, 128),
            },
        )
        self.assertTrue(
            all("mixed_precision=bf16_with_fp8_current_scaling_mixed" in row.extra_overrides for row in phase12_rows)
        )
        self.assertTrue(all("model.moe_router_dtype=fp32" in row.extra_overrides for row in phase12_rows))
        self.assertTrue(all("model.moe_router_padding_for_fp8=false" in row.extra_overrides for row in phase12_rows))
        self.assertTrue(all("model.moe_expert_capacity_factor=null" in row.extra_overrides for row in phase12_rows))
        self.assertTrue(all("model.moe_pad_expert_input_to_capacity=false" in row.extra_overrides for row in phase12_rows))
        phase12_ep1_rows = [row for row in phase12_rows if row.expert_parallel == 1]
        self.assertTrue(
            all("model.overlap_moe_expert_parallel_comm=false" in row.extra_overrides for row in phase12_ep1_rows)
        )
        self.assertTrue(all("model.delay_wgrad_compute=false" in row.extra_overrides for row in phase12_ep1_rows))
        phase12_precision_rows = [
            row for row in phase12_rows if "optimizer.use_precision_aware_optimizer=true" in row.extra_overrides
        ]
        self.assertEqual(len(phase12_precision_rows), 4)
        self.assertTrue(
            all("optimizer.use_distributed_optimizer=true" in row.extra_overrides for row in phase12_precision_rows)
        )
        self.assertTrue(all("ddp.use_distributed_optimizer=true" in row.extra_overrides for row in phase12_precision_rows))
        phase12_d_e32 = [
            row for row in phase12_rows if row.scale_label == "thesis_d" and row.num_experts == 32
        ][0]
        self.assertIn("model.recompute_granularity=selective", phase12_d_e32.extra_overrides)
        self.assertIn("model.recompute_modules=['moe_act']", phase12_d_e32.extra_overrides)

        self.assertEqual(len(phase13_rows), 8)
        self.assertEqual({row.scale_label for row in phase13_rows}, {"thesis_a", "thesis_b", "thesis_c", "thesis_d"})
        self.assertEqual({row.num_experts for row in phase13_rows}, {16, 32})
        self.assertEqual({row.num_gpus for row in phase13_rows}, {1, 2, 4})
        self.assertEqual({row.time_limit for row in phase13_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase13_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase13_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase13_rows))
        self.assertEqual(
            {
                (row.scale_label, row.num_experts, row.expert_parallel, row.micro_batch_size, row.global_batch_size)
                for row in phase13_rows
            },
            {
                ("thesis_a", 16, 1, 64, 256),
                ("thesis_b", 16, 1, 40, 160),
                ("thesis_c", 16, 1, 20, 160),
                ("thesis_d", 16, 2, 8, 256),
                ("thesis_a", 32, 1, 72, 144),
                ("thesis_b", 32, 1, 32, 128),
                ("thesis_c", 32, 2, 8, 384),
                ("thesis_d", 32, 4, 8, 128),
            },
        )
        phase13_stage = matrix["stages"][PHASE13_BF16_CUDA_GRAPH_ATTN_CURRENT_LOCK]
        phase13_env = phase13_stage["env"]
        phase13_stage_overrides = phase13_stage["overrides"]
        self.assertEqual(phase13_env["PROOF_DISABLE_MCORE_CUDA_GRAPHS_IMPORT_SHIM"], "1")
        self.assertEqual(phase13_env["NCCL_GRAPH_REGISTER"], "0")
        self.assertTrue(all("model.cuda_graph_impl=transformer_engine" in row.extra_overrides for row in phase13_rows))
        self.assertTrue(all("model.cuda_graph_scope=attn" in row.extra_overrides for row in phase13_rows))
        self.assertTrue(all("model.cuda_graph_warmup_steps=5" in row.extra_overrides for row in phase13_rows))
        self.assertTrue(all("model.use_te_rng_tracker=true" in row.extra_overrides for row in phase13_rows))
        self.assertTrue(all("rng.te_rng_tracker=true" in row.extra_overrides for row in phase13_rows))
        self.assertFalse(any("mixed_precision=bf16_with_fp8_current_scaling_mixed" in row.extra_overrides for row in phase13_rows))
        self.assertIn("model.moe_expert_capacity_factor=null", phase13_stage_overrides)
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase13_stage_overrides)
        phase13_c_e32 = [
            row for row in phase13_rows if row.scale_label == "thesis_c" and row.num_experts == 32
        ][0]
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase13_c_e32.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=true", phase13_c_e32.extra_overrides)
        phase13_d_e32 = [
            row for row in phase13_rows if row.scale_label == "thesis_d" and row.num_experts == 32
        ][0]
        self.assertIn("model.recompute_granularity=selective", phase13_d_e32.extra_overrides)
        self.assertIn("model.recompute_modules=['moe_act']", phase13_d_e32.extra_overrides)

        self.assertEqual(len(phase14_rows), 4)
        self.assertEqual({row.scale_label for row in phase14_rows}, {"thesis_d"})
        self.assertEqual({row.num_experts for row in phase14_rows}, {16})
        self.assertEqual({row.num_gpus for row in phase14_rows}, {4})
        self.assertEqual({row.expert_parallel for row in phase14_rows}, {4})
        self.assertEqual({row.time_limit for row in phase14_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase14_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase14_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase14_rows))
        self.assertEqual(
            {(row.micro_batch_size, row.global_batch_size) for row in phase14_rows},
            {(4, 128), (8, 128), (8, 256), (12, 192)},
        )
        self.assertTrue(all("model.moe_token_dispatcher_type=alltoall" in row.extra_overrides for row in phase14_rows))
        self.assertTrue(all("optimizer.use_precision_aware_optimizer=true" in row.extra_overrides for row in phase14_rows))
        self.assertTrue(all("optimizer.use_distributed_optimizer=true" in row.extra_overrides for row in phase14_rows))
        phase14_overlap_rows = [
            row for row in phase14_rows if "model.overlap_moe_expert_parallel_comm=true" in row.extra_overrides
        ]
        self.assertEqual(
            {(row.micro_batch_size, row.global_batch_size) for row in phase14_overlap_rows},
            {(8, 256), (12, 192)},
        )

        self.assertEqual(len(phase15_rows), 4)
        self.assertEqual({row.scale_label for row in phase15_rows}, {"thesis_c", "thesis_d"})
        self.assertEqual({row.num_experts for row in phase15_rows}, {16, 32})
        self.assertEqual({row.num_gpus for row in phase15_rows}, {2, 4})
        self.assertEqual({row.time_limit for row in phase15_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase15_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase15_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase15_rows))
        self.assertEqual(
            {
                (row.scale_label, row.num_experts, row.expert_parallel, row.micro_batch_size, row.global_batch_size)
                for row in phase15_rows
            },
            {
                ("thesis_d", 16, 2, 8, 256),
                ("thesis_c", 32, 2, 8, 384),
                ("thesis_d", 32, 4, 8, 128),
            },
        )
        phase15_stage = matrix["stages"][PHASE15_COMM_CPU_AFFINITY_PROBE]
        self.assertEqual(phase15_stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertIn("model.moe_expert_capacity_factor=null", phase15_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase15_stage["overrides"])
        rank_chunk_rows = [
            row for row in phase15_rows if dict(row.extra_env).get("PROOF_BIND_LOCAL_RANK_CPUS") == "rank"
        ]
        self.assertEqual(len(rank_chunk_rows), 1)
        self.assertEqual(rank_chunk_rows[0].scale_label, "thesis_d")
        self.assertEqual(rank_chunk_rows[0].num_experts, 32)
        phase15_c_e32 = [
            row for row in phase15_rows if row.scale_label == "thesis_c" and row.num_experts == 32
        ][0]
        self.assertIn("model.cuda_graph_impl=transformer_engine", phase15_c_e32.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase15_c_e32.extra_overrides)
        phase15_d_e32_rows = [
            row for row in phase15_rows if row.scale_label == "thesis_d" and row.num_experts == 32
        ]
        self.assertEqual(len(phase15_d_e32_rows), 2)
        self.assertTrue(all("model.recompute_granularity=selective" in row.extra_overrides for row in phase15_d_e32_rows))
        self.assertTrue(all("model.recompute_modules=['moe_act']" in row.extra_overrides for row in phase15_d_e32_rows))

        self.assertEqual(len(phase16_rows), 3)
        self.assertEqual({row.scale_label for row in phase16_rows}, {"thesis_d"})
        self.assertEqual({row.num_experts for row in phase16_rows}, {32})
        self.assertEqual({row.num_gpus for row in phase16_rows}, {4})
        self.assertEqual({row.expert_parallel for row in phase16_rows}, {4})
        self.assertEqual({row.time_limit for row in phase16_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase16_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase16_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase16_rows))
        self.assertEqual(
            {(row.micro_batch_size, row.global_batch_size) for row in phase16_rows},
            {(8, 128), (8, 256)},
        )
        self.assertTrue(all("model.moe_token_dispatcher_type=alltoall" in row.extra_overrides for row in phase16_rows))
        self.assertTrue(all("model.overlap_moe_expert_parallel_comm=false" in row.extra_overrides for row in phase16_rows))
        self.assertTrue(all("model.delay_wgrad_compute=false" in row.extra_overrides for row in phase16_rows))
        self.assertTrue(all("optimizer.use_precision_aware_optimizer=true" in row.extra_overrides for row in phase16_rows))
        self.assertTrue(all("optimizer.use_distributed_optimizer=true" in row.extra_overrides for row in phase16_rows))
        self.assertFalse(any("model.recompute_granularity=selective" in row.extra_overrides for row in phase16_rows))
        self.assertEqual(
            sum(1 for row in phase16_rows if dict(row.extra_env).get("NCCL_MAX_NCHANNELS") == "8"),
            1,
        )

        self.assertEqual(len(phase19_rows), 5)
        self.assertEqual({row.scale_label for row in phase19_rows}, {"thesis_a", "thesis_b", "thesis_c"})
        self.assertEqual({row.num_experts for row in phase19_rows}, {16, 32})
        self.assertEqual({row.num_gpus for row in phase19_rows}, {1})
        self.assertEqual({row.expert_parallel for row in phase19_rows}, {1})
        self.assertEqual({row.time_limit for row in phase19_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase19_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase19_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase19_rows))
        self.assertEqual(
            {
                (row.scale_label, row.num_experts, row.expert_parallel, row.micro_batch_size, row.global_batch_size)
                for row in phase19_rows
            },
            {
                ("thesis_a", 16, 1, 64, 256),
                ("thesis_b", 16, 1, 40, 160),
                ("thesis_c", 16, 1, 20, 160),
                ("thesis_a", 32, 1, 72, 144),
                ("thesis_b", 32, 1, 32, 128),
            },
        )
        phase19_stage = matrix["stages"][PHASE19_EP1_TOPK1_FASTPATH_PROBE]
        phase19_env = phase19_stage["env"]
        phase19_stage_overrides = phase19_stage["overrides"]
        self.assertEqual(phase19_env["PROOF_ENABLE_MOE_EP1_TOPK1_FASTPATH"], "1")
        self.assertEqual(phase19_env["PROOF_MOE_EP1_TOPK1_FASTPATH_VERBOSE"], "1")
        self.assertIn("model.moe_expert_capacity_factor=null", phase19_stage_overrides)
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase19_stage_overrides)
        self.assertTrue(all("model.moe_token_dispatcher_type=allgather" in row.extra_overrides for row in phase19_rows))
        self.assertTrue(all("model.overlap_moe_expert_parallel_comm=false" in row.extra_overrides for row in phase19_rows))
        self.assertTrue(all("model.delay_wgrad_compute=false" in row.extra_overrides for row in phase19_rows))
        phase19_cuda_graph_rows = [
            row for row in phase19_rows if "model.cuda_graph_impl=transformer_engine" in row.extra_overrides
        ]
        self.assertEqual(
            {(row.scale_label, row.num_experts) for row in phase19_cuda_graph_rows},
            {("thesis_c", 16), ("thesis_b", 32)},
        )
        phase19_precision_rows = [
            row for row in phase19_rows if "optimizer.use_precision_aware_optimizer=true" in row.extra_overrides
        ]
        self.assertEqual(
            {(row.scale_label, row.num_experts) for row in phase19_precision_rows},
            {("thesis_c", 16), ("thesis_b", 32)},
        )
        self.assertTrue(
            all("optimizer.use_distributed_optimizer=true" in row.extra_overrides for row in phase19_precision_rows)
        )

        self.assertEqual(len(phase20_rows), 4)
        self.assertEqual({row.scale_label for row in phase20_rows}, {"thesis_c", "thesis_d"})
        self.assertEqual({row.num_experts for row in phase20_rows}, {16, 32})
        self.assertEqual({row.num_gpus for row in phase20_rows}, {2})
        self.assertEqual({row.expert_parallel for row in phase20_rows}, {2})
        self.assertEqual({row.time_limit for row in phase20_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase20_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase20_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase20_rows))
        self.assertEqual(
            {
                (row.scale_label, row.num_experts, row.expert_parallel, row.micro_batch_size, row.global_batch_size)
                for row in phase20_rows
            },
            {
                ("thesis_d", 16, 2, 9, 252),
                ("thesis_d", 16, 2, 9, 288),
                ("thesis_c", 32, 2, 9, 360),
                ("thesis_c", 32, 2, 10, 240),
            },
        )
        phase20_d_e16_rows = [row for row in phase20_rows if row.scale_label == "thesis_d" and row.num_experts == 16]
        self.assertEqual(len(phase20_d_e16_rows), 2)
        self.assertTrue(
            all("optimizer.use_precision_aware_optimizer=true" in row.extra_overrides for row in phase20_d_e16_rows)
        )
        self.assertTrue(
            all("optimizer.use_distributed_optimizer=true" in row.extra_overrides for row in phase20_d_e16_rows)
        )
        self.assertTrue(
            all("ddp.use_distributed_optimizer=true" in row.extra_overrides for row in phase20_d_e16_rows)
        )
        phase20_c_e32_rows = [row for row in phase20_rows if row.scale_label == "thesis_c" and row.num_experts == 32]
        self.assertEqual(len(phase20_c_e32_rows), 2)
        self.assertTrue(
            all(dict(row.extra_env).get("PROOF_BIND_LOCAL_RANK_CPUS") == "socket" for row in phase20_c_e32_rows)
        )
        self.assertTrue(all(dict(row.extra_env).get("NCCL_GRAPH_REGISTER") == "0" for row in phase20_c_e32_rows))
        self.assertTrue(
            all(
                dict(row.extra_env).get("PROOF_DISABLE_MCORE_CUDA_GRAPHS_IMPORT_SHIM") == "1"
                for row in phase20_c_e32_rows
            )
        )
        self.assertTrue(all("model.cuda_graph_impl=transformer_engine" in row.extra_overrides for row in phase20_c_e32_rows))
        self.assertTrue(all("model.cuda_graph_scope=attn" in row.extra_overrides for row in phase20_c_e32_rows))
        phase20_stage = matrix["stages"][PHASE20_NEARMISS_MEMORY_STABILITY_PROBE]
        self.assertIn("model.moe_expert_capacity_factor=null", phase20_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase20_stage["overrides"])
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase20_stage["overrides"])
        self.assertIn("model.delay_wgrad_compute=true", phase20_stage["overrides"])

        self.assertEqual(len(phase21_rows), 1)
        phase21_row = phase21_rows[0]
        self.assertEqual(phase21_row.scale_label, "thesis_c")
        self.assertEqual(phase21_row.num_experts, 32)
        self.assertEqual(phase21_row.num_gpus, 2)
        self.assertEqual(phase21_row.expert_parallel, 2)
        self.assertEqual(phase21_row.micro_batch_size, 9)
        self.assertEqual(phase21_row.global_batch_size, 360)
        self.assertEqual(phase21_row.time_limit, "00:20:00")
        self.assertEqual(phase21_row.train_iters, 96)
        self.assertEqual(phase21_row.warmup_iters, 16)
        self.assertTrue(phase21_row.nsys_profile)
        self.assertEqual(phase21_row.nsys_bin, "/opt/software/pc2/EB-SW/software/CUDA/12.6.0/bin/nsys")
        self.assertIn("profiling.use_nsys_profiler=true", phase21_row.extra_overrides)
        self.assertIn("profiling.profile_step_start=32", phase21_row.extra_overrides)
        self.assertIn("profiling.profile_step_end=48", phase21_row.extra_overrides)
        self.assertIn("model.cuda_graph_impl=transformer_engine", phase21_row.extra_overrides)
        phase21_stage = matrix["stages"][PHASE21_C_E32_PHASE20_WINNER_NSYS]
        self.assertEqual(phase21_stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(phase21_stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase21_stage["overrides"])
        self.assertIn("model.delay_wgrad_compute=true", phase21_stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", phase21_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase21_stage["overrides"])

        self.assertEqual(len(phase22_rows), 1)
        phase22_row = phase22_rows[0]
        self.assertEqual(phase22_row.scale_label, "thesis_c")
        self.assertEqual(phase22_row.num_experts, 32)
        self.assertEqual(phase22_row.num_gpus, 2)
        self.assertEqual(phase22_row.expert_parallel, 2)
        self.assertEqual(phase22_row.micro_batch_size, 9)
        self.assertEqual(phase22_row.global_batch_size, 360)
        self.assertEqual(phase22_row.time_limit, "00:20:00")
        self.assertEqual(phase22_row.train_iters, 40)
        self.assertEqual(phase22_row.warmup_iters, 12)
        self.assertEqual(phase22_row.throughput_window_size, 8)
        self.assertTrue(phase22_row.nsys_profile)
        self.assertEqual(phase22_row.nsys_bin, "/opt/software/pc2/EB-SW/software/CUDA/12.6.0/bin/nsys")
        self.assertIn("profiling.use_nsys_profiler=true", phase22_row.extra_overrides)
        self.assertIn("profiling.profile_step_start=28", phase22_row.extra_overrides)
        self.assertIn("profiling.profile_step_end=32", phase22_row.extra_overrides)
        phase22_stage = matrix["stages"][PHASE22_C_E32_LIGHT_NSYS]
        self.assertEqual(phase22_stage["launch"]["nsys_trace"], ["cuda", "nvtx"])
        self.assertEqual(phase22_stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase22_stage["overrides"])
        self.assertIn("model.delay_wgrad_compute=true", phase22_stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", phase22_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase22_stage["overrides"])

        self.assertEqual(len(phase23_rows), 2)
        self.assertEqual({row.scale_label for row in phase23_rows}, {"thesis_c", "thesis_d"})
        self.assertEqual({row.num_experts for row in phase23_rows}, {16, 32})
        self.assertEqual({row.num_gpus for row in phase23_rows}, {2})
        self.assertEqual({row.expert_parallel for row in phase23_rows}, {2})
        self.assertEqual({row.time_limit for row in phase23_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase23_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase23_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase23_rows))
        self.assertEqual(
            {
                (row.scale_label, row.num_experts, row.expert_parallel, row.micro_batch_size, row.global_batch_size)
                for row in phase23_rows
            },
            {
                ("thesis_d", 16, 2, 8, 256),
                ("thesis_c", 32, 2, 9, 360),
            },
        )
        phase23_stage = matrix["stages"][PHASE23_MAX_CONNECTIONS32_PROBE]
        self.assertEqual(phase23_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "32")
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase23_stage["overrides"])
        self.assertIn("model.delay_wgrad_compute=true", phase23_stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", phase23_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase23_stage["overrides"])
        phase23_d_e16 = [row for row in phase23_rows if row.scale_label == "thesis_d"][0]
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase23_d_e16.extra_overrides)
        self.assertIn("optimizer.use_distributed_optimizer=true", phase23_d_e16.extra_overrides)
        phase23_c_e32 = [row for row in phase23_rows if row.scale_label == "thesis_c"][0]
        self.assertEqual(dict(phase23_c_e32.extra_env).get("PROOF_BIND_LOCAL_RANK_CPUS"), "socket")
        self.assertIn("model.cuda_graph_impl=transformer_engine", phase23_c_e32.extra_overrides)
        self.assertIn("model.cuda_graph_scope=attn", phase23_c_e32.extra_overrides)

        self.assertEqual(len(phase24_rows), 3)
        self.assertEqual({row.scale_label for row in phase24_rows}, {"thesis_d"})
        self.assertEqual({row.num_gpus for row in phase24_rows}, {4})
        self.assertEqual({row.expert_parallel for row in phase24_rows}, {2})
        self.assertEqual({row.expert_tensor_parallel for row in phase24_rows}, {2})
        self.assertEqual({row.time_limit for row in phase24_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase24_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase24_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase24_rows))
        self.assertEqual(
            {
                (row.num_experts, row.expert_parallel, row.expert_tensor_parallel, row.micro_batch_size, row.global_batch_size)
                for row in phase24_rows
            },
            {
                (32, 2, 2, 8, 128),
                (32, 2, 2, 8, 256),
                (16, 2, 2, 12, 192),
            },
        )
        phase24_stage = matrix["stages"][PHASE24_ETP_LAYOUT_CROSSOVER]
        self.assertEqual(phase24_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertEqual(phase24_stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.moe_expert_capacity_factor=null", phase24_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase24_stage["overrides"])
        self.assertTrue(all("model.sequence_parallel=true" in row.extra_overrides for row in phase24_rows))
        self.assertTrue(all("model.moe_token_dispatcher_type=alltoall" in row.extra_overrides for row in phase24_rows))
        self.assertTrue(
            all("optimizer.use_precision_aware_optimizer=true" in row.extra_overrides for row in phase24_rows)
        )
        self.assertTrue(all("optimizer.use_distributed_optimizer=true" in row.extra_overrides for row in phase24_rows))
        phase24_d_e32_overlap = [
            row for row in phase24_rows if row.num_experts == 32 and row.global_batch_size == 256
        ][0]
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase24_d_e32_overlap.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=true", phase24_d_e32_overlap.extra_overrides)

        self.assertEqual(len(phase25_rows), 3)
        self.assertEqual({row.num_gpus for row in phase25_rows}, {1})
        self.assertEqual({row.expert_parallel for row in phase25_rows}, {1})
        self.assertEqual({row.expert_tensor_parallel for row in phase25_rows}, {1})
        self.assertEqual({row.time_limit for row in phase25_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase25_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase25_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase25_rows))
        self.assertEqual(
            {
                (row.scale_label, row.num_experts, row.micro_batch_size, row.global_batch_size)
                for row in phase25_rows
            },
            {
                ("thesis_b", 16, 40, 160),
                ("thesis_c", 16, 20, 160),
                ("thesis_b", 32, 32, 128),
            },
        )
        phase25_stage = matrix["stages"][PHASE25_EP1_DISPATCHER_CROSSOVER]
        self.assertEqual(phase25_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertIn("model.moe_expert_capacity_factor=null", phase25_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase25_stage["overrides"])
        self.assertTrue(all("model.moe_token_dispatcher_type=alltoall" in row.extra_overrides for row in phase25_rows))
        self.assertTrue(all("model.overlap_moe_expert_parallel_comm=false" in row.extra_overrides for row in phase25_rows))
        self.assertTrue(all("model.delay_wgrad_compute=false" in row.extra_overrides for row in phase25_rows))
        phase25_precision_rows = [
            row for row in phase25_rows if "optimizer.use_precision_aware_optimizer=true" in row.extra_overrides
        ]
        self.assertEqual(
            {(row.scale_label, row.num_experts) for row in phase25_precision_rows},
            {("thesis_c", 16), ("thesis_b", 32)},
        )
        self.assertTrue(all("model.cuda_graph_impl=transformer_engine" in row.extra_overrides for row in phase25_precision_rows))

        self.assertEqual(len(phase26_rows), 2)
        self.assertEqual({row.scale_label for row in phase26_rows}, {"thesis_d"})
        self.assertEqual({row.num_experts for row in phase26_rows}, {16, 32})
        self.assertEqual({row.num_gpus for row in phase26_rows}, {2, 4})
        self.assertEqual({row.time_limit for row in phase26_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase26_rows}, {40})
        self.assertEqual({row.warmup_iters for row in phase26_rows}, {12})
        self.assertEqual({row.throughput_window_size for row in phase26_rows}, {8})
        self.assertTrue(all(row.nsys_profile for row in phase26_rows))
        self.assertEqual({row.nsys_bin for row in phase26_rows}, {"/opt/software/pc2/EB-SW/software/CUDA/12.6.0/bin/nsys"})
        self.assertEqual({row.nsys_trace for row in phase26_rows}, {("cuda", "nvtx")})
        self.assertEqual(
            {
                (row.num_experts, row.expert_parallel, row.micro_batch_size, row.global_batch_size)
                for row in phase26_rows
            },
            {
                (16, 2, 8, 256),
                (32, 4, 8, 128),
            },
        )
        phase26_stage = matrix["stages"][PHASE26_D_HARD_LOCKS_LIGHT_NSYS]
        self.assertEqual(phase26_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertEqual(phase26_stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.moe_expert_capacity_factor=null", phase26_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase26_stage["overrides"])
        phase26_d_e16 = [row for row in phase26_rows if row.num_experts == 16][0]
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase26_d_e16.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=true", phase26_d_e16.extra_overrides)
        phase26_d_e32 = [row for row in phase26_rows if row.num_experts == 32][0]
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", phase26_d_e32.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", phase26_d_e32.extra_overrides)
        self.assertIn("model.recompute_granularity=selective", phase26_d_e32.extra_overrides)
        self.assertIn("model.recompute_modules=['moe_act']", phase26_d_e32.extra_overrides)
        self.assertTrue(all("profiling.use_nsys_profiler=true" in row.extra_overrides for row in phase26_rows))
        self.assertTrue(all("profiling.profile_step_start=28" in row.extra_overrides for row in phase26_rows))
        self.assertTrue(all("profiling.profile_step_end=32" in row.extra_overrides for row in phase26_rows))

        self.assertEqual(len(phase27_rows), 2)
        self.assertEqual({row.scale_label for row in phase27_rows}, {"thesis_d"})
        self.assertEqual({row.num_experts for row in phase27_rows}, {32})
        self.assertEqual({row.num_gpus for row in phase27_rows}, {4})
        self.assertEqual({row.expert_parallel for row in phase27_rows}, {4})
        self.assertEqual({row.micro_batch_size for row in phase27_rows}, {8})
        self.assertEqual({row.global_batch_size for row in phase27_rows}, {128, 256})
        self.assertEqual({row.time_limit for row in phase27_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase27_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase27_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase27_rows))
        phase27_stage = matrix["stages"][PHASE27_D_E32_RECOMPUTE_OVERLAP_PROBE]
        self.assertEqual(phase27_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertIn("model.moe_expert_capacity_factor=null", phase27_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase27_stage["overrides"])
        self.assertTrue(all("model.overlap_moe_expert_parallel_comm=true" in row.extra_overrides for row in phase27_rows))
        self.assertTrue(all("model.delay_wgrad_compute=true" in row.extra_overrides for row in phase27_rows))
        self.assertTrue(all("model.recompute_granularity=selective" in row.extra_overrides for row in phase27_rows))
        self.assertTrue(all("model.recompute_modules=['moe_act']" in row.extra_overrides for row in phase27_rows))

        self.assertEqual(len(phase28_rows), 3)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase28_rows},
            {
                ("thesis_d", 16, 2, 2),
                ("thesis_c", 32, 2, 2),
                ("thesis_d", 32, 4, 4),
            },
        )
        self.assertEqual({row.time_limit for row in phase28_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase28_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase28_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase28_rows))
        phase28_stage = matrix["stages"][PHASE28_DISPATCH_WGRAD_OVERLAP_PROBE]
        self.assertEqual(phase28_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertIn("model.moe_expert_capacity_factor=null", phase28_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase28_stage["overrides"])
        self.assertTrue(
            all("model.overlap_dispatch_backward_with_experts_wgrad=true" in row.extra_overrides for row in phase28_rows)
        )
        self.assertTrue(all("model.overlap_moe_expert_parallel_comm=false" in row.extra_overrides for row in phase28_rows))
        self.assertTrue(all("model.delay_wgrad_compute=false" in row.extra_overrides for row in phase28_rows))

        self.assertEqual(len(phase29_rows), 3)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase29_rows},
            {
                ("thesis_a", 32, 1, 1),
                ("thesis_c", 32, 2, 2),
                ("thesis_d", 16, 2, 2),
            },
        )
        self.assertEqual({row.time_limit for row in phase29_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase29_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase29_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase29_rows))
        phase29_stage = matrix["stages"][PHASE29_MEMORY_RELIEF_NEARMISS_PROBE]
        self.assertEqual(phase29_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertIn("model.moe_expert_capacity_factor=null", phase29_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase29_stage["overrides"])
        self.assertTrue(
            all("optimizer.use_precision_aware_optimizer=true" in row.extra_overrides for row in phase29_rows)
        )
        self.assertTrue(all("optimizer.use_distributed_optimizer=true" in row.extra_overrides for row in phase29_rows))
        self.assertTrue(all("ddp.use_distributed_optimizer=true" in row.extra_overrides for row in phase29_rows))
        phase29_recompute_rows = [
            row for row in phase29_rows if "model.recompute_granularity=selective" in row.extra_overrides
        ]
        self.assertEqual(len(phase29_recompute_rows), 1)
        self.assertEqual(phase29_recompute_rows[0].scale_label, "thesis_d")
        self.assertEqual(phase29_recompute_rows[0].num_experts, 16)

        self.assertEqual(len(phase30_rows), 3)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase30_rows},
            {
                ("thesis_d", 16, 2, 2),
                ("thesis_c", 32, 2, 2),
                ("thesis_d", 32, 4, 4),
            },
        )
        self.assertEqual({row.time_limit for row in phase30_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase30_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase30_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase30_rows))
        phase30_stage = matrix["stages"][PHASE30_A2A_SYNC_ATTRIBUTION]
        self.assertEqual(phase30_stage["env"]["PROOF_PROFILE_MOE_A2A_SYNC"], "1")
        self.assertEqual(phase30_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertIn("model.moe_expert_capacity_factor=null", phase30_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase30_stage["overrides"])
        self.assertTrue(all("model.moe_token_dispatcher_type=alltoall" in row.extra_overrides for row in phase30_rows))
        phase30_d_e32 = [row for row in phase30_rows if row.scale_label == "thesis_d" and row.num_experts == 32][0]
        self.assertIn("model.recompute_granularity=selective", phase30_d_e32.extra_overrides)
        self.assertIn("model.recompute_modules=['moe_act']", phase30_d_e32.extra_overrides)

        self.assertEqual(len(phase31_rows), 3)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase31_rows},
            {
                ("thesis_d", 16, 2, 2),
                ("thesis_c", 32, 2, 2),
                ("thesis_d", 32, 4, 4),
            },
        )
        self.assertEqual({row.time_limit for row in phase31_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase31_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase31_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase31_rows))
        phase31_stage = matrix["stages"][PHASE31_A2A_SYNC_POINT_REPLAY]
        self.assertEqual(phase31_stage["env"]["PROOF_PROFILE_MOE_A2A_SYNC"], "1")
        self.assertEqual(phase31_stage["env"]["PROOF_PROFILE_MOE_A2A_SYNC_POINTS"], "before_ep_alltoall")
        self.assertEqual(phase31_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertIn("model.moe_expert_capacity_factor=null", phase31_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase31_stage["overrides"])
        self.assertTrue(all("model.moe_token_dispatcher_type=alltoall" in row.extra_overrides for row in phase31_rows))
        phase31_d_e32 = [row for row in phase31_rows if row.scale_label == "thesis_d" and row.num_experts == 32][0]
        self.assertIn("model.recompute_granularity=selective", phase31_d_e32.extra_overrides)
        self.assertIn("model.recompute_modules=['moe_act']", phase31_d_e32.extra_overrides)

        self.assertEqual(len(phase32_rows), 3)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase32_rows},
            {
                ("thesis_d", 16, 2, 2),
                ("thesis_c", 32, 2, 2),
                ("thesis_d", 32, 4, 4),
            },
        )
        self.assertEqual({row.time_limit for row in phase32_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase32_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase32_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase32_rows))
        phase32_stage = matrix["stages"][PHASE32_A2A_NCCL_STREAM_PROBE]
        self.assertEqual(phase32_stage["env"]["PROOF_ENABLE_MOE_A2A_NCCL_STREAM"], "1")
        self.assertEqual(phase32_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertIn("model.moe_expert_capacity_factor=null", phase32_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase32_stage["overrides"])
        self.assertTrue(all("model.moe_token_dispatcher_type=alltoall" in row.extra_overrides for row in phase32_rows))
        phase32_d_e32 = [row for row in phase32_rows if row.scale_label == "thesis_d" and row.num_experts == 32][0]
        self.assertIn("model.recompute_granularity=selective", phase32_d_e32.extra_overrides)
        self.assertIn("model.recompute_modules=['moe_act']", phase32_d_e32.extra_overrides)

        self.assertEqual(len(phase34_rows), 2)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase34_rows},
            {
                ("thesis_c", 32, 2, 2),
                ("thesis_d", 32, 4, 4),
            },
        )
        self.assertEqual({row.time_limit for row in phase34_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase34_rows}, {80})
        self.assertEqual({row.warmup_iters for row in phase34_rows}, {20})
        self.assertTrue(all(not row.nsys_profile for row in phase34_rows))
        phase34_stage = matrix["stages"][PHASE34_E32_HYBRIDEP_DISPATCHER_PROBE]
        self.assertEqual(phase34_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertIn("bridge-train-h100-hybridep-cu126", phase34_stage["env"]["BRIDGE_TRAIN_PYTHON"])
        self.assertTrue(all("model.moe_token_dispatcher_type=flex" in row.extra_overrides for row in phase34_rows))
        self.assertTrue(all("model.moe_flex_dispatcher_backend=hybridep" in row.extra_overrides for row in phase34_rows))
        self.assertTrue(all("model.moe_hybridep_num_sms=16" in row.extra_overrides for row in phase34_rows))
        phase34_c_e32 = [row for row in phase34_rows if row.scale_label == "thesis_c"][0]
        self.assertEqual(phase34_c_e32.micro_batch_size, 9)
        self.assertEqual(phase34_c_e32.global_batch_size, 360)
        self.assertIn("model.cuda_graph_impl=transformer_engine", phase34_c_e32.extra_overrides)
        phase34_d_e32 = [row for row in phase34_rows if row.scale_label == "thesis_d"][0]
        self.assertEqual(phase34_d_e32.micro_batch_size, 8)
        self.assertEqual(phase34_d_e32.global_batch_size, 128)
        self.assertIn("model.recompute_granularity=selective", phase34_d_e32.extra_overrides)
        self.assertIn("model.recompute_modules=['moe_act']", phase34_d_e32.extra_overrides)

        self.assertEqual(len(phase35_rows), 1)
        phase35_row = phase35_rows[0]
        self.assertEqual((phase35_row.scale_label, phase35_row.num_experts, phase35_row.num_gpus), ("thesis_c", 32, 2))
        self.assertEqual(phase35_row.expert_parallel, 2)
        self.assertEqual(phase35_row.time_limit, "00:20:00")
        self.assertEqual(phase35_row.train_iters, 80)
        self.assertEqual(phase35_row.warmup_iters, 20)
        self.assertFalse(phase35_row.nsys_profile)
        self.assertEqual(phase35_row.micro_batch_size, 9)
        self.assertEqual(phase35_row.global_batch_size, 360)
        phase35_stage = matrix["stages"][PHASE35_E32_HYBRIDEP_UNFUSED_PROBE]
        self.assertEqual(phase35_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertIn("bridge-train-h100-hybridep-cu126", phase35_stage["env"]["BRIDGE_TRAIN_PYTHON"])
        self.assertIn("model.moe_token_dispatcher_type=flex", phase35_row.extra_overrides)
        self.assertIn("model.moe_flex_dispatcher_backend=hybridep", phase35_row.extra_overrides)
        self.assertIn("model.moe_permute_fusion=false", phase35_row.extra_overrides)
        self.assertIn("model.moe_permute_fusion_into_hybridep=false", phase35_row.extra_overrides)
        self.assertIn("model.cuda_graph_impl=none", phase35_row.extra_overrides)

        self.assertEqual(len(phase36_rows), 2)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase36_rows},
            {
                ("thesis_b", 16, 1, 1),
                ("thesis_d", 16, 2, 2),
            },
        )
        self.assertEqual({row.time_limit for row in phase36_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase36_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase36_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase36_rows))
        phase36_stage = matrix["stages"][PHASE36_E16_CORE_ATTN_RECOMPUTE_PROBE]
        self.assertEqual(phase36_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertIn("model.moe_expert_capacity_factor=null", phase36_stage["overrides"])

        self.assertEqual(len(phase39_rows), 2)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase39_rows},
            {
                ("thesis_c", 32, 2, 2),
                ("thesis_d", 32, 4, 4),
            },
        )
        self.assertEqual({row.time_limit for row in phase39_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase39_rows}, {80})
        self.assertEqual({row.warmup_iters for row in phase39_rows}, {20})
        self.assertTrue(all(not row.nsys_profile for row in phase39_rows))
        phase39_stage = matrix["stages"][PHASE39_E32_HYBRIDEP_CUDA126_PROBE]
        self.assertEqual(phase39_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertIn("bridge-train-h100-hybridep-cu126", phase39_stage["env"]["BRIDGE_TRAIN_PYTHON"])
        self.assertTrue(all("model.moe_token_dispatcher_type=flex" in row.extra_overrides for row in phase39_rows))
        self.assertTrue(all("model.moe_flex_dispatcher_backend=hybridep" in row.extra_overrides for row in phase39_rows))
        self.assertTrue(all("model.moe_hybridep_num_sms=16" in row.extra_overrides for row in phase39_rows))
        self.assertEqual(len(phase40_rows), 4)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase40_rows},
            {
                ("thesis_a", 16, 1, 1),
                ("thesis_b", 16, 1, 1),
                ("thesis_c", 16, 1, 1),
                ("thesis_d", 16, 2, 2),
            },
        )
        self.assertEqual({row.time_limit for row in phase40_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase40_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase40_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase40_rows))
        phase40_stage = matrix["stages"][PHASE40_E16_TE_OP_FUSER_PROBE]
        self.assertEqual(phase40_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertEqual(phase40_stage["env"]["PROOF_INSPECT_TE_GROUPED_MLP"], "1")
        self.assertEqual(phase40_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase40_stage["overrides"])
        self.assertIn("model.use_te_activation_func=true", phase40_stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", phase40_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase40_stage["overrides"])
        phase40_d = [row for row in phase40_rows if row.scale_label == "thesis_d"][0]
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase40_d.extra_overrides)
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase40_d.extra_overrides)

        self.assertEqual(len(phase41_rows), 4)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase41_rows},
            {
                ("thesis_c", 16, 1, 1),
                ("thesis_d", 16, 2, 2),
            },
        )
        self.assertEqual({row.time_limit for row in phase41_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase41_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase41_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase41_rows))
        phase41_stage = matrix["stages"][PHASE41_E16_RESIDUAL_30PCT_PROBE]
        self.assertEqual(phase41_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertEqual(phase41_stage["env"]["PROOF_INSPECT_TE_GROUPED_MLP"], "1")
        self.assertIn("model.moe_expert_capacity_factor=null", phase41_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase41_stage["overrides"])
        phase41_c_rows = [row for row in phase41_rows if row.scale_label == "thesis_c"]
        self.assertEqual({(row.micro_batch_size, row.global_batch_size) for row in phase41_c_rows}, {(20, 160), (22, 176)})
        self.assertTrue(all("model.cuda_graph_scope=attn" in row.extra_overrides for row in phase41_c_rows))
        self.assertTrue(all("model.use_transformer_engine_op_fuser=true" in row.extra_overrides for row in phase41_c_rows))
        self.assertTrue(all(("PROOF_REQUIRE_TE_GROUPED_MLP_FUSED", "1") in row.extra_env for row in phase41_c_rows))
        phase41_d_rows = [row for row in phase41_rows if row.scale_label == "thesis_d"]
        self.assertEqual({(row.micro_batch_size, row.global_batch_size) for row in phase41_d_rows}, {(8, 384)})
        self.assertTrue(all("optimizer.use_precision_aware_optimizer=true" in row.extra_overrides for row in phase41_d_rows))
        self.assertEqual(
            sum("model.use_transformer_engine_op_fuser=true" in row.extra_overrides for row in phase41_d_rows),
            1,
        )
        self.assertEqual(len(phase42_rows), 4)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase42_rows},
            {
                ("thesis_a", 32, 1, 1),
                ("thesis_b", 32, 1, 1),
            },
        )
        self.assertEqual({row.time_limit for row in phase42_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase42_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase42_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase42_rows))
        phase42_stage = matrix["stages"][PHASE42_E32_LOCAL_TE_OP_FUSER_PROBE]
        self.assertEqual(phase42_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertEqual(phase42_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase42_stage["overrides"])
        self.assertIn("model.use_te_activation_func=true", phase42_stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", phase42_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase42_stage["overrides"])
        phase42_a_rows = [row for row in phase42_rows if row.scale_label == "thesis_a"]
        self.assertEqual({(row.micro_batch_size, row.global_batch_size) for row in phase42_a_rows}, {(72, 144), (80, 160)})
        phase42_b_rows = [row for row in phase42_rows if row.scale_label == "thesis_b"]
        self.assertEqual({(row.micro_batch_size, row.global_batch_size) for row in phase42_b_rows}, {(32, 128), (36, 144)})
        self.assertTrue(all("model.moe_token_dispatcher_type=allgather" in row.extra_overrides for row in phase42_rows))
        self.assertTrue(all("optimizer.use_precision_aware_optimizer=true" in row.extra_overrides for row in phase42_b_rows))
        self.assertTrue(all("model.cuda_graph_scope=attn" in row.extra_overrides for row in phase42_b_rows))
        self.assertEqual(len(phase43_rows), 4)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase43_rows},
            {
                ("thesis_a", 32, 1, 1),
                ("thesis_b", 32, 1, 1),
            },
        )
        self.assertEqual({row.time_limit for row in phase43_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase43_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase43_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase43_rows))
        phase43_stage = matrix["stages"][PHASE43_E32_LOCAL_MEMORY_EDGE_PROBE]
        self.assertEqual(phase43_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertEqual(phase43_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase43_stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", phase43_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase43_stage["overrides"])
        phase43_a_rows = [row for row in phase43_rows if row.scale_label == "thesis_a"]
        self.assertEqual({(row.micro_batch_size, row.global_batch_size) for row in phase43_a_rows}, {(88, 176), (80, 320)})
        phase43_b_rows = [row for row in phase43_rows if row.scale_label == "thesis_b"]
        self.assertEqual({(row.micro_batch_size, row.global_batch_size) for row in phase43_b_rows}, {(40, 160), (44, 176)})
        self.assertTrue(all("optimizer.use_precision_aware_optimizer=true" in row.extra_overrides for row in phase43_b_rows))
        self.assertTrue(all("model.cuda_graph_scope=attn" in row.extra_overrides for row in phase43_b_rows))
        self.assertEqual(len(phase44_rows), 3)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase44_rows},
            {("thesis_d", 16, 2, 2)},
        )
        self.assertEqual({row.time_limit for row in phase44_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase44_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase44_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase44_rows))
        phase44_stage = matrix["stages"][PHASE44_D_E16_CUDA_GRAPH_TE_OP_FUSER_PROBE]
        self.assertEqual(phase44_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertEqual(phase44_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase44_stage["overrides"])
        self.assertIn("model.use_te_activation_func=true", phase44_stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", phase44_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase44_stage["overrides"])
        self.assertEqual({(row.micro_batch_size, row.global_batch_size) for row in phase44_rows}, {(8, 256), (8, 320), (8, 384)})
        self.assertTrue(all("model.moe_token_dispatcher_type=alltoall" in row.extra_overrides for row in phase44_rows))
        self.assertTrue(all("optimizer.use_precision_aware_optimizer=true" in row.extra_overrides for row in phase44_rows))
        self.assertTrue(all("model.cuda_graph_scope=attn" in row.extra_overrides for row in phase44_rows))
        self.assertEqual(len(phase45_rows), 2)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase45_rows},
            {("thesis_d", 16, 2, 2)},
        )
        self.assertEqual({row.time_limit for row in phase45_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase45_rows}, {40})
        self.assertEqual({row.warmup_iters for row in phase45_rows}, {12})
        self.assertTrue(all(row.nsys_profile for row in phase45_rows))
        phase45_stage = matrix["stages"][PHASE45_D_E16_GRAPH_OPFUSER_NSYS]
        self.assertEqual(phase45_stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertNotIn("PROOF_REQUIRE_TE_GROUPED_MLP_FUSED", phase45_stage["env"])
        self.assertIn("model.moe_expert_capacity_factor=null", phase45_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase45_stage["overrides"])
        self.assertEqual({(row.micro_batch_size, row.global_batch_size) for row in phase45_rows}, {(8, 256), (8, 320)})
        self.assertTrue(all("model.moe_token_dispatcher_type=alltoall" in row.extra_overrides for row in phase45_rows))
        self.assertTrue(all("optimizer.use_precision_aware_optimizer=true" in row.extra_overrides for row in phase45_rows))
        self.assertTrue(all("profiling.use_nsys_profiler=true" in row.extra_overrides for row in phase45_rows))
        phase45_nearmiss = [row for row in phase45_rows if row.global_batch_size == 320][0]
        self.assertIn(("PROOF_REQUIRE_TE_GROUPED_MLP_FUSED", "1"), phase45_nearmiss.extra_env)
        self.assertIn("model.cuda_graph_scope=attn", phase45_nearmiss.extra_overrides)
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase45_nearmiss.extra_overrides)
        self.assertIn(("PROOF_REQUIRE_TE_GROUPED_MLP_FUSED", "1"), phase45_nearmiss.extra_env)
        phase45_lock = [row for row in phase45_rows if row.global_batch_size == 256][0]
        self.assertNotIn("model.cuda_graph_scope=attn", phase45_lock.extra_overrides)
        self.assertNotIn("model.use_transformer_engine_op_fuser=true", phase45_lock.extra_overrides)
        self.assertNotIn(("PROOF_REQUIRE_TE_GROUPED_MLP_FUSED", "1"), phase45_lock.extra_env)
        self.assertEqual(len(phase46_rows), 2)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase46_rows},
            {("thesis_a", 32, 1, 1), ("thesis_b", 32, 1, 1)},
        )
        self.assertEqual({row.time_limit for row in phase46_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase46_rows}, {48})
        self.assertEqual({row.warmup_iters for row in phase46_rows}, {12})
        self.assertTrue(all(row.nsys_profile for row in phase46_rows))
        phase46_stage = matrix["stages"][PHASE46_AB_E32_LOCAL_WINNER_LIGHT_NSYS]
        self.assertEqual(phase46_stage["launch"]["nsys_trace"], ["cuda", "nvtx"])
        self.assertEqual(phase46_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase46_stage["overrides"])
        self.assertIn("model.use_te_activation_func=true", phase46_stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", phase46_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase46_stage["overrides"])
        phase46_a = [row for row in phase46_rows if row.scale_label == "thesis_a"][0]
        phase46_b = [row for row in phase46_rows if row.scale_label == "thesis_b"][0]
        self.assertEqual((phase46_a.micro_batch_size, phase46_a.global_batch_size), (80, 160))
        self.assertEqual((phase46_b.micro_batch_size, phase46_b.global_batch_size), (36, 144))
        self.assertTrue(all("model.moe_token_dispatcher_type=allgather" in row.extra_overrides for row in phase46_rows))
        self.assertTrue(all("profiling.use_nsys_profiler=true" in row.extra_overrides for row in phase46_rows))
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase46_b.extra_overrides)
        self.assertIn("model.cuda_graph_scope=attn", phase46_b.extra_overrides)
        self.assertEqual(len(phase47_rows), 1)
        phase47 = phase47_rows[0]
        self.assertEqual((phase47.scale_label, phase47.num_experts, phase47.num_gpus, phase47.expert_parallel), ("thesis_d", 16, 2, 2))
        self.assertEqual((phase47.micro_batch_size, phase47.global_batch_size), (8, 256))
        self.assertEqual(phase47.time_limit, "00:20:00")
        self.assertEqual(phase47.train_iters, 40)
        self.assertEqual(phase47.warmup_iters, 12)
        self.assertTrue(phase47.nsys_profile)
        phase47_stage = matrix["stages"][PHASE47_D_E16_LOCK_NSYS_REPLAY]
        self.assertEqual(phase47_stage["launch"]["nsys_trace"], ["cuda", "nvtx"])
        self.assertNotIn("PROOF_REQUIRE_TE_GROUPED_MLP_FUSED", phase47_stage["env"])
        self.assertIn("model.moe_expert_capacity_factor=null", phase47_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase47_stage["overrides"])
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase47.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase47.extra_overrides)
        self.assertIn("profiling.use_nsys_profiler=true", phase47.extra_overrides)
        self.assertNotIn("model.cuda_graph_scope=attn", phase47.extra_overrides)
        self.assertNotIn("model.use_transformer_engine_op_fuser=true", phase47.extra_overrides)
        self.assertEqual(len(phase48_rows), 2)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase48_rows},
            {("thesis_a", 32, 1, 1)},
        )
        self.assertEqual({row.time_limit for row in phase48_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase48_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase48_rows}, {32})
        self.assertTrue(all(not row.nsys_profile for row in phase48_rows))
        self.assertEqual(
            {(row.micro_batch_size, row.global_batch_size) for row in phase48_rows},
            {(80, 160), (80, 320)},
        )
        phase48_stage = matrix["stages"][PHASE48_A_E32_CUDA_GRAPH_ATTN_PROBE]
        self.assertEqual(phase48_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase48_stage["overrides"])
        self.assertIn("model.cuda_graph_scope=attn", phase48_stage["overrides"])
        self.assertIn("model.cuda_graph_impl=transformer_engine", phase48_stage["overrides"])
        self.assertIn("model.moe_expert_capacity_factor=null", phase48_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase48_stage["overrides"])
        self.assertTrue(all("model.moe_token_dispatcher_type=allgather" in row.extra_overrides for row in phase48_rows))
        self.assertEqual(len(phase49_rows), 1)
        phase49 = phase49_rows[0]
        self.assertEqual((phase49.scale_label, phase49.num_experts, phase49.num_gpus, phase49.expert_parallel), ("thesis_d", 32, 4, 4))
        self.assertEqual((phase49.micro_batch_size, phase49.global_batch_size), (8, 128))
        self.assertEqual(phase49.time_limit, "00:20:00")
        self.assertEqual(phase49.train_iters, 240)
        self.assertEqual(phase49.warmup_iters, 48)
        self.assertFalse(phase49.nsys_profile)
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase49.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase49.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", phase49.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", phase49.extra_overrides)
        self.assertNotIn("model.recompute_granularity=selective", phase49.extra_overrides)
        phase49_stage = matrix["stages"][PHASE49_D_E32_PRECISION_STABILITY_REPLAY]
        self.assertIn("model.moe_expert_capacity_factor=null", phase49_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase49_stage["overrides"])
        self.assertEqual(len(phase50_rows), 1)
        phase50 = phase50_rows[0]
        self.assertEqual((phase50.scale_label, phase50.num_experts, phase50.num_gpus, phase50.expert_parallel), ("thesis_d", 32, 4, 4))
        self.assertEqual((phase50.micro_batch_size, phase50.global_batch_size), (8, 128))
        self.assertEqual(phase50.time_limit, "00:20:00")
        self.assertEqual(phase50.train_iters, 360)
        self.assertEqual(phase50.warmup_iters, 184)
        self.assertFalse(phase50.nsys_profile)
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase50.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase50.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", phase50.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", phase50.extra_overrides)
        self.assertNotIn("model.recompute_granularity=selective", phase50.extra_overrides)
        phase50_stage = matrix["stages"][PHASE50_D_E32_PRECISION_PLATEAU_CONFIRM]
        self.assertIn("model.moe_expert_capacity_factor=null", phase50_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase50_stage["overrides"])
        self.assertEqual(len(phase52_rows), 2)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase52_rows},
            {("thesis_d", 16, 2, 2), ("thesis_c", 32, 2, 2)},
        )
        self.assertEqual({row.time_limit for row in phase52_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase52_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase52_rows}, {32})
        self.assertFalse(any(row.nsys_profile for row in phase52_rows))
        phase52_stage = matrix["stages"][PHASE52_A2A_CPU_SPLIT_LISTS_PROBE]
        self.assertEqual(phase52_stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertIn("model.moe_expert_capacity_factor=null", phase52_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase52_stage["overrides"])
        phase52_d = [row for row in phase52_rows if row.scale_label == "thesis_d"][0]
        self.assertEqual((phase52_d.micro_batch_size, phase52_d.global_batch_size), (8, 320))
        self.assertIn("model.num_moe_experts=16", phase52_d.extra_overrides)
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase52_d.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", phase52_d.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", phase52_d.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase52_d.extra_overrides)
        self.assertIn("model.cuda_graph_impl=transformer_engine", phase52_d.extra_overrides)
        self.assertIn("model.cuda_graph_scope=attn", phase52_d.extra_overrides)
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase52_d.extra_overrides)
        phase52_d_env = dict(phase52_d.extra_env)
        self.assertEqual(phase52_d_env["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        phase52_c = [row for row in phase52_rows if row.scale_label == "thesis_c"][0]
        self.assertEqual((phase52_c.micro_batch_size, phase52_c.global_batch_size), (9, 360))
        self.assertIn("model.num_moe_experts=32", phase52_c.extra_overrides)
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase52_c.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase52_c.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=true", phase52_c.extra_overrides)
        self.assertIn("model.cuda_graph_impl=transformer_engine", phase52_c.extra_overrides)
        self.assertIn("model.cuda_graph_scope=attn", phase52_c.extra_overrides)
        phase52_c_env = dict(phase52_c.extra_env)
        self.assertEqual(phase52_c_env["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(len(phase53_rows), 3)
        self.assertEqual({(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase53_rows}, {("thesis_b", 32, 1, 1)})
        self.assertEqual({row.time_limit for row in phase53_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase53_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase53_rows}, {32})
        self.assertFalse(any(row.nsys_profile for row in phase53_rows))
        self.assertEqual(
            {(row.micro_batch_size, row.global_batch_size) for row in phase53_rows},
            {(41, 164), (42, 168), (43, 172)},
        )
        phase53_stage = matrix["stages"][PHASE53_B_E32_MEMORY_EDGE_REFINE]
        self.assertIn("model.moe_expert_capacity_factor=null", phase53_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase53_stage["overrides"])
        self.assertEqual(phase53_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertTrue(all("model.moe_token_dispatcher_type=allgather" in row.extra_overrides for row in phase53_rows))
        self.assertTrue(all("model.num_moe_experts=32" in row.extra_overrides for row in phase53_rows))
        self.assertTrue(all("optimizer.use_precision_aware_optimizer=true" in row.extra_overrides for row in phase53_rows))
        self.assertTrue(all("model.cuda_graph_scope=attn" in row.extra_overrides for row in phase53_rows))
        self.assertEqual(len(phase54_rows), 1)
        phase54_d = phase54_rows[0]
        self.assertEqual((phase54_d.scale_label, phase54_d.num_experts, phase54_d.num_gpus, phase54_d.expert_parallel), ("thesis_d", 16, 2, 2))
        self.assertEqual((phase54_d.micro_batch_size, phase54_d.global_batch_size), (8, 320))
        self.assertEqual(phase54_d.time_limit, "00:20:00")
        self.assertEqual(phase54_d.train_iters, 160)
        self.assertEqual(phase54_d.warmup_iters, 32)
        self.assertFalse(phase54_d.nsys_profile)
        phase54_stage = matrix["stages"][PHASE54_D_E16_CURRENT_STACK_OVERLAP_PROBE]
        self.assertIn("model.moe_expert_capacity_factor=null", phase54_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase54_stage["overrides"])
        self.assertEqual(phase54_stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase54_d.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase54_d.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=true", phase54_d.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase54_d.extra_overrides)
        self.assertIn("model.cuda_graph_scope=attn", phase54_d.extra_overrides)
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase54_d.extra_overrides)
        self.assertEqual(len(phase55_rows), 1)
        phase55_d = phase55_rows[0]
        self.assertEqual((phase55_d.scale_label, phase55_d.num_experts, phase55_d.num_gpus, phase55_d.expert_parallel), ("thesis_d", 16, 2, 2))
        self.assertEqual((phase55_d.micro_batch_size, phase55_d.global_batch_size), (8, 320))
        self.assertEqual(phase55_d.time_limit, "00:20:00")
        self.assertEqual(phase55_d.train_iters, 40)
        self.assertEqual(phase55_d.warmup_iters, 12)
        self.assertTrue(phase55_d.nsys_profile)
        phase55_stage = matrix["stages"][PHASE55_D_E16_OVERLAP_WINNER_LIGHT_NSYS]
        self.assertEqual(phase55_stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase55_d.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=true", phase55_d.extra_overrides)
        self.assertIn("model.cuda_graph_scope=attn", phase55_d.extra_overrides)
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase55_d.extra_overrides)
        self.assertIn("profiling.use_nsys_profiler=true", phase55_d.extra_overrides)
        self.assertIn("profiling.profile_step_start=28", phase55_d.extra_overrides)
        self.assertIn("profiling.profile_step_end=32", phase55_d.extra_overrides)
        self.assertEqual(len(phase56_rows), 1)
        phase56_d = phase56_rows[0]
        self.assertEqual((phase56_d.scale_label, phase56_d.num_experts, phase56_d.num_gpus, phase56_d.expert_parallel), ("thesis_d", 16, 2, 2))
        self.assertEqual((phase56_d.micro_batch_size, phase56_d.global_batch_size), (8, 320))
        self.assertEqual(phase56_d.time_limit, "00:20:00")
        self.assertEqual(phase56_d.train_iters, 160)
        self.assertEqual(phase56_d.warmup_iters, 32)
        self.assertFalse(phase56_d.nsys_profile)
        phase56_stage = matrix["stages"][PHASE56_D_E16_SOCKET_GRAPH_REGISTER_PROBE]
        self.assertEqual(phase56_stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertEqual(phase56_stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(phase56_stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase56_d.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase56_d.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=true", phase56_d.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase56_d.extra_overrides)
        self.assertIn("model.cuda_graph_scope=attn", phase56_d.extra_overrides)
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase56_d.extra_overrides)
        self.assertEqual(len(phase57_rows), 1)
        phase57_d = phase57_rows[0]
        self.assertEqual((phase57_d.scale_label, phase57_d.num_experts, phase57_d.num_gpus, phase57_d.expert_parallel), ("thesis_d", 16, 2, 2))
        self.assertEqual((phase57_d.micro_batch_size, phase57_d.global_batch_size), (8, 384))
        self.assertEqual(phase57_d.time_limit, "00:20:00")
        self.assertEqual(phase57_d.train_iters, 160)
        self.assertEqual(phase57_d.warmup_iters, 32)
        self.assertFalse(phase57_d.nsys_profile)
        phase57_stage = matrix["stages"][PHASE57_D_E16_GBS384_PROBE]
        self.assertEqual(phase57_stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertEqual(phase57_stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(phase57_stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.moe_expert_capacity_factor=null", phase57_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase57_stage["overrides"])
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase57_d.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase57_d.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=true", phase57_d.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase57_d.extra_overrides)
        self.assertIn("model.cuda_graph_scope=attn", phase57_d.extra_overrides)
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase57_d.extra_overrides)
        self.assertEqual(len(phase58_rows), 2)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase58_rows},
            {("thesis_a", 32, 1, 1), ("thesis_b", 32, 1, 1)},
        )
        self.assertEqual({row.time_limit for row in phase58_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase58_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase58_rows}, {32})
        self.assertFalse(any(row.nsys_profile for row in phase58_rows))
        self.assertEqual(
            {(row.scale_label, row.micro_batch_size, row.global_batch_size) for row in phase58_rows},
            {("thesis_a", 80, 640), ("thesis_b", 41, 328)},
        )
        phase58_stage = matrix["stages"][PHASE58_E32_LOCAL_GBS_AMORTIZATION_PROBE]
        self.assertIn("model.moe_expert_capacity_factor=null", phase58_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase58_stage["overrides"])
        self.assertEqual(phase58_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertTrue(all("model.moe_token_dispatcher_type=allgather" in row.extra_overrides for row in phase58_rows))
        self.assertTrue(all("model.overlap_moe_expert_parallel_comm=false" in row.extra_overrides for row in phase58_rows))
        self.assertTrue(all("model.delay_wgrad_compute=false" in row.extra_overrides for row in phase58_rows))
        phase58_b = [row for row in phase58_rows if row.scale_label == "thesis_b"][0]
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase58_b.extra_overrides)
        self.assertIn("model.cuda_graph_scope=attn", phase58_stage["overrides"])
        self.assertEqual(len(phase59_rows), 1)
        phase59_d = phase59_rows[0]
        self.assertEqual((phase59_d.scale_label, phase59_d.num_experts, phase59_d.num_gpus), ("thesis_d", 32, 4))
        self.assertEqual((phase59_d.expert_parallel, phase59_d.expert_tensor_parallel), (4, 1))
        self.assertEqual((phase59_d.micro_batch_size, phase59_d.global_batch_size), (8, 128))
        self.assertEqual(phase59_d.time_limit, "00:20:00")
        self.assertEqual(phase59_d.train_iters, 360)
        self.assertEqual(phase59_d.warmup_iters, 184)
        self.assertFalse(phase59_d.nsys_profile)
        phase59_stage = matrix["stages"][PHASE59_D_E32_SPLIT_LISTS_TRANSFER_PROBE]
        self.assertEqual(phase59_stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertEqual(phase59_stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(phase59_stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase59_d.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", phase59_d.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", phase59_d.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase59_d.extra_overrides)
        self.assertIn("model.moe_expert_capacity_factor=null", phase59_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase59_stage["overrides"])
        self.assertEqual(len(phase60_rows), 2)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase60_rows},
            {("thesis_c", 32, 2, 2), ("thesis_d", 32, 4, 4)},
        )
        self.assertEqual({row.time_limit for row in phase60_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase60_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase60_rows}, {32})
        self.assertFalse(any(row.nsys_profile for row in phase60_rows))
        phase60_stage = matrix["stages"][PHASE60_E32_A2A_TE_OP_FUSER_TRANSFER]
        self.assertEqual(phase60_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertIn("model.moe_expert_capacity_factor=null", phase60_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase60_stage["overrides"])
        self.assertIn("model.cuda_graph_scope=attn", phase60_stage["overrides"])
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase60_stage["overrides"])
        phase60_c = [row for row in phase60_rows if row.scale_label == "thesis_c"][0]
        self.assertEqual((phase60_c.micro_batch_size, phase60_c.global_batch_size), (9, 360))
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase60_c.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase60_c.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=true", phase60_c.extra_overrides)
        phase60_c_env = dict(phase60_c.extra_env)
        self.assertEqual(phase60_c_env["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(phase60_c_env["NCCL_GRAPH_REGISTER"], "0")
        phase60_d = [row for row in phase60_rows if row.scale_label == "thesis_d"][0]
        self.assertEqual((phase60_d.micro_batch_size, phase60_d.global_batch_size), (8, 128))
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase60_d.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", phase60_d.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", phase60_d.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase60_d.extra_overrides)
        self.assertEqual(len(phase61_rows), 1)
        phase61_d = phase61_rows[0]
        self.assertEqual((phase61_d.scale_label, phase61_d.num_experts, phase61_d.num_gpus), ("thesis_d", 32, 4))
        self.assertEqual((phase61_d.expert_parallel, phase61_d.expert_tensor_parallel), (4, 1))
        self.assertEqual((phase61_d.micro_batch_size, phase61_d.global_batch_size), (8, 128))
        self.assertEqual(phase61_d.time_limit, "00:20:00")
        self.assertEqual(phase61_d.train_iters, 40)
        self.assertEqual(phase61_d.warmup_iters, 12)
        self.assertTrue(phase61_d.nsys_profile)
        phase61_stage = matrix["stages"][PHASE61_D_E32_SPLIT_LISTS_WINNER_LIGHT_NSYS]
        self.assertEqual(phase61_stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertEqual(phase61_stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(phase61_stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.moe_expert_capacity_factor=null", phase61_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase61_stage["overrides"])
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase61_d.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", phase61_d.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", phase61_d.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase61_d.extra_overrides)
        self.assertIn("profiling.use_nsys_profiler=true", phase61_d.extra_overrides)
        self.assertIn("profiling.profile_step_start=28", phase61_d.extra_overrides)
        self.assertIn("profiling.profile_step_end=32", phase61_d.extra_overrides)
        self.assertEqual(len(phase62_rows), 2)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase62_rows},
            {("thesis_c", 32, 2, 2)},
        )
        self.assertEqual({row.time_limit for row in phase62_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase62_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase62_rows}, {32})
        self.assertFalse(any(row.nsys_profile for row in phase62_rows))
        self.assertEqual(
            {(row.micro_batch_size, row.global_batch_size) for row in phase62_rows},
            {(10, 400), (11, 440)},
        )
        phase62_stage = matrix["stages"][PHASE62_C_E32_MBS_EDGE_TE_OP_FUSER_PROBE]
        self.assertEqual(phase62_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertIn("model.moe_expert_capacity_factor=null", phase62_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase62_stage["overrides"])
        self.assertIn("model.cuda_graph_scope=attn", phase62_stage["overrides"])
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase62_stage["overrides"])
        self.assertTrue(all("model.moe_token_dispatcher_type=alltoall" in row.extra_overrides for row in phase62_rows))
        self.assertTrue(all("model.overlap_moe_expert_parallel_comm=true" in row.extra_overrides for row in phase62_rows))
        self.assertTrue(all("model.delay_wgrad_compute=true" in row.extra_overrides for row in phase62_rows))
        self.assertTrue(all(dict(row.extra_env)["PROOF_BIND_LOCAL_RANK_CPUS"] == "socket" for row in phase62_rows))
        self.assertTrue(all(dict(row.extra_env)["NCCL_GRAPH_REGISTER"] == "0" for row in phase62_rows))
        self.assertEqual(len(phase63_rows), 1)
        phase63_c = phase63_rows[0]
        self.assertEqual((phase63_c.scale_label, phase63_c.num_experts, phase63_c.num_gpus), ("thesis_c", 32, 2))
        self.assertEqual(phase63_c.expert_parallel, 2)
        self.assertEqual((phase63_c.micro_batch_size, phase63_c.global_batch_size), (11, 440))
        self.assertEqual(phase63_c.time_limit, "00:20:00")
        self.assertEqual(phase63_c.train_iters, 40)
        self.assertEqual(phase63_c.warmup_iters, 12)
        self.assertTrue(phase63_c.nsys_profile)
        phase63_stage = matrix["stages"][PHASE63_C_E32_PHASE62_WINNER_LIGHT_NSYS]
        self.assertEqual(phase63_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertIn("model.moe_expert_capacity_factor=null", phase63_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase63_stage["overrides"])
        self.assertIn("model.cuda_graph_scope=attn", phase63_stage["overrides"])
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase63_stage["overrides"])
        self.assertEqual(dict(phase63_c.extra_env)["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(dict(phase63_c.extra_env)["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase63_c.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase63_c.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=true", phase63_c.extra_overrides)
        self.assertIn("profiling.use_nsys_profiler=true", phase63_c.extra_overrides)
        self.assertIn("profiling.profile_step_start=28", phase63_c.extra_overrides)
        self.assertIn("profiling.profile_step_end=32", phase63_c.extra_overrides)
        self.assertEqual(len(phase64_rows), 2)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase64_rows},
            {("thesis_c", 32, 2, 2)},
        )
        self.assertEqual({row.time_limit for row in phase64_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase64_rows}, {160})
        self.assertEqual({row.warmup_iters for row in phase64_rows}, {32})
        self.assertFalse(any(row.nsys_profile for row in phase64_rows))
        self.assertEqual(
            {(row.micro_batch_size, row.global_batch_size) for row in phase64_rows},
            {(11, 440), (12, 480)},
        )
        phase64_stage = matrix["stages"][PHASE64_C_E32_PRECISION_MBS_EDGE_PROBE]
        self.assertEqual(phase64_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertIn("model.moe_expert_capacity_factor=null", phase64_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase64_stage["overrides"])
        self.assertTrue(all("model.moe_token_dispatcher_type=alltoall" in row.extra_overrides for row in phase64_rows))
        self.assertTrue(all("model.overlap_moe_expert_parallel_comm=true" in row.extra_overrides for row in phase64_rows))
        self.assertTrue(all("model.delay_wgrad_compute=true" in row.extra_overrides for row in phase64_rows))
        self.assertTrue(all("optimizer.use_precision_aware_optimizer=true" in row.extra_overrides for row in phase64_rows))
        self.assertTrue(all(dict(row.extra_env)["PROOF_BIND_LOCAL_RANK_CPUS"] == "socket" for row in phase64_rows))
        self.assertTrue(all(dict(row.extra_env)["NCCL_GRAPH_REGISTER"] == "0" for row in phase64_rows))
        self.assertEqual(len(phase65_rows), 2)
        self.assertEqual(
            {(row.scale_label, row.num_experts, row.num_gpus, row.expert_parallel) for row in phase65_rows},
            {("thesis_d", 32, 4, 4)},
        )
        self.assertEqual({row.time_limit for row in phase65_rows}, {"00:20:00"})
        self.assertEqual({row.train_iters for row in phase65_rows}, {360})
        self.assertEqual({row.warmup_iters for row in phase65_rows}, {184})
        self.assertFalse(any(row.nsys_profile for row in phase65_rows))
        self.assertEqual(
            {(row.micro_batch_size, row.global_batch_size) for row in phase65_rows},
            {(8, 128), (9, 144)},
        )
        phase65_stage = matrix["stages"][PHASE65_D_E32_SPLIT_LISTS_OP_FUSER_MBS_EDGE]
        self.assertEqual(phase65_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertEqual(phase65_stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertEqual(phase65_stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(phase65_stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.moe_expert_capacity_factor=null", phase65_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase65_stage["overrides"])
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase65_stage["overrides"])
        self.assertTrue(all("model.moe_token_dispatcher_type=alltoall" in row.extra_overrides for row in phase65_rows))
        self.assertTrue(all("model.overlap_moe_expert_parallel_comm=false" in row.extra_overrides for row in phase65_rows))
        self.assertTrue(all("model.delay_wgrad_compute=false" in row.extra_overrides for row in phase65_rows))
        self.assertTrue(all("optimizer.use_precision_aware_optimizer=true" in row.extra_overrides for row in phase65_rows))
        self.assertEqual(len(phase66_rows), 1)
        phase66_d = phase66_rows[0]
        self.assertEqual((phase66_d.scale_label, phase66_d.num_experts, phase66_d.num_gpus), ("thesis_d", 32, 4))
        self.assertEqual((phase66_d.expert_parallel, phase66_d.expert_tensor_parallel), (4, 1))
        self.assertEqual((phase66_d.micro_batch_size, phase66_d.global_batch_size), (9, 144))
        self.assertEqual(phase66_d.time_limit, "00:20:00")
        self.assertEqual(phase66_d.train_iters, 40)
        self.assertEqual(phase66_d.warmup_iters, 12)
        self.assertTrue(phase66_d.nsys_profile)
        phase66_stage = matrix["stages"][PHASE66_D_E32_PHASE65_WINNER_LIGHT_NSYS]
        self.assertEqual(phase66_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertEqual(phase66_stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertEqual(phase66_stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(phase66_stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.moe_expert_capacity_factor=null", phase66_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase66_stage["overrides"])
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase66_stage["overrides"])
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase66_d.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", phase66_d.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", phase66_d.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase66_d.extra_overrides)
        self.assertIn("profiling.use_nsys_profiler=true", phase66_d.extra_overrides)
        self.assertIn("profiling.profile_step_start=28", phase66_d.extra_overrides)
        self.assertIn("profiling.profile_step_end=32", phase66_d.extra_overrides)
        self.assertEqual(len(phase67_rows), 1)
        phase67_d = phase67_rows[0]
        self.assertEqual((phase67_d.scale_label, phase67_d.num_experts, phase67_d.num_gpus), ("thesis_d", 32, 4))
        self.assertEqual((phase67_d.expert_parallel, phase67_d.expert_tensor_parallel), (4, 1))
        self.assertEqual((phase67_d.micro_batch_size, phase67_d.global_batch_size), (10, 160))
        self.assertEqual(phase67_d.time_limit, "00:20:00")
        self.assertEqual(phase67_d.train_iters, 360)
        self.assertEqual(phase67_d.warmup_iters, 184)
        self.assertFalse(phase67_d.nsys_profile)
        phase67_stage = matrix["stages"][PHASE67_D_E32_MBS10_MEMORY_EDGE]
        self.assertEqual(phase67_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertEqual(phase67_stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertEqual(phase67_stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(phase67_stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.moe_expert_capacity_factor=null", phase67_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase67_stage["overrides"])
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase67_stage["overrides"])
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase67_d.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", phase67_d.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", phase67_d.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase67_d.extra_overrides)
        self.assertEqual(len(phase68_rows), 1)
        phase68_d = phase68_rows[0]
        self.assertEqual((phase68_d.scale_label, phase68_d.num_experts, phase68_d.num_gpus), ("thesis_d", 32, 4))
        self.assertEqual((phase68_d.expert_parallel, phase68_d.expert_tensor_parallel), (4, 1))
        self.assertEqual((phase68_d.micro_batch_size, phase68_d.global_batch_size), (10, 160))
        self.assertEqual(phase68_d.time_limit, "00:20:00")
        self.assertEqual(phase68_d.train_iters, 40)
        self.assertEqual(phase68_d.warmup_iters, 12)
        self.assertTrue(phase68_d.nsys_profile)
        phase68_stage = matrix["stages"][PHASE68_D_E32_PHASE67_WINNER_LIGHT_NSYS]
        self.assertEqual(phase68_stage["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"], "1")
        self.assertEqual(phase68_stage["env"]["PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS"], "1")
        self.assertEqual(phase68_stage["env"]["PROOF_BIND_LOCAL_RANK_CPUS"], "socket")
        self.assertEqual(phase68_stage["env"]["NCCL_GRAPH_REGISTER"], "0")
        self.assertIn("model.moe_expert_capacity_factor=null", phase68_stage["overrides"])
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase68_stage["overrides"])
        self.assertIn("model.use_transformer_engine_op_fuser=true", phase68_stage["overrides"])
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase68_d.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=false", phase68_d.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=false", phase68_d.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase68_d.extra_overrides)
        self.assertIn("profiling.use_nsys_profiler=true", phase68_d.extra_overrides)
        self.assertIn("profiling.profile_step_start=28", phase68_d.extra_overrides)
        self.assertIn("profiling.profile_step_end=32", phase68_d.extra_overrides)
        self.assertIn("model.moe_pad_expert_input_to_capacity=false", phase36_stage["overrides"])
        self.assertTrue(all("model.recompute_granularity=selective" in row.extra_overrides for row in phase36_rows))
        self.assertTrue(all("model.recompute_modules=['core_attn']" in row.extra_overrides for row in phase36_rows))
        phase36_b = [row for row in phase36_rows if row.scale_label == "thesis_b"][0]
        self.assertEqual((phase36_b.micro_batch_size, phase36_b.global_batch_size), (48, 192))
        self.assertIn("model.moe_token_dispatcher_type=allgather", phase36_b.extra_overrides)
        phase36_d = [row for row in phase36_rows if row.scale_label == "thesis_d"][0]
        self.assertEqual((phase36_d.micro_batch_size, phase36_d.global_batch_size), (10, 240))
        self.assertIn("model.moe_token_dispatcher_type=alltoall", phase36_d.extra_overrides)
        self.assertIn("optimizer.use_precision_aware_optimizer=true", phase36_d.extra_overrides)
        self.assertIn("model.overlap_moe_expert_parallel_comm=true", phase36_d.extra_overrides)
        self.assertIn("model.delay_wgrad_compute=true", phase36_d.extra_overrides)

        self.assertEqual(len(phase2_c_rows), 2)
        self.assertEqual({row.scale_label for row in phase2_c_rows}, {"thesis_c"})
        self.assertEqual({row.num_experts for row in phase2_c_rows}, {32})
        self.assertEqual({row.num_gpus for row in phase2_c_rows}, {2})
        self.assertEqual({row.expert_parallel for row in phase2_c_rows}, {2})
        self.assertEqual({row.time_limit for row in phase2_c_rows}, {"00:20:00"})
        self.assertEqual({row.throughput_window_size for row in phase2_c_rows}, {12})

        self.assertEqual(len(phase2_c_nsys_rows), 1)
        nsys_row = phase2_c_nsys_rows[0]
        self.assertEqual(nsys_row.scale_label, "thesis_c")
        self.assertEqual(nsys_row.num_experts, 32)
        self.assertEqual(nsys_row.num_gpus, 2)
        self.assertEqual(nsys_row.expert_parallel, 2)
        self.assertEqual(nsys_row.global_batch_size, 256)
        self.assertEqual(nsys_row.micro_batch_size, 8)
        self.assertEqual(nsys_row.time_limit, "00:20:00")
        self.assertTrue(nsys_row.nsys_profile)
        self.assertEqual(nsys_row.nsys_bin, "/opt/software/pc2/EB-SW/software/CUDA/12.6.0/bin/nsys")
        self.assertIn("profiling.use_nsys_profiler=true", nsys_row.extra_overrides)


if __name__ == "__main__":
    unittest.main()
