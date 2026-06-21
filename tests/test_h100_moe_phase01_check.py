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
        )
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_h100_local.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))

        phase1_rows = _build_rows(matrix, PHASE1_B_E32_LOCAL, max_gpus=4)
        phase2_rows = _build_rows(matrix, PHASE2_EP_OVERLAP, max_gpus=4)
        phase2_c_rows = _build_rows(matrix, PHASE2_C_E32_OVERLAP, max_gpus=4)
        phase2_c_nsys_rows = _build_rows(matrix, "h100_k200_ad_phase2_c_e32_nsys_winner", max_gpus=4)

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
