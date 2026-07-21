from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class ThroughputAttemptLogTest(unittest.TestCase):
    def test_summarizer_reads_attempt_scoped_train_slurm_logs(self) -> None:
        from multilingual_megatron.experiments.throughput.summarize_bridge_throughput import _rows

        with tempfile.TemporaryDirectory() as tmp:
            logs_root = Path(tmp) / "logs"
            train_root = logs_root / "attempts" / "attempt-a" / "stages" / "train" / "run_a"
            train_root.mkdir(parents=True)
            (train_root / "train.slurm.log").write_text(
                "\n".join(
                    [
                        "[SLURM_START] 2026-06-03T12:00:00Z job=1",
                        " [2026-06-03 14:00:01] iteration        1/       2 | elapsed time per iteration (ms): 1000.0 | throughput per GPU (TFLOP/s/GPU): 12.0 | global batch size:     4 |",
                        "[moe_token_drop] dropped_assignment_rate: 0.0005 tokens_with_zero_kept_experts: 0",
                        "[Rank 0] memory (GB) | mem-max-allocated-gigabytes: 3.5 | mem-max-reserved-gigabytes: 4.5 |",
                        " [2026-06-03 14:00:02] iteration        2/       2 | elapsed time per iteration (ms): 2000.0 | throughput per GPU (TFLOP/s/GPU): 24.0 | global batch size:     4 |",
                        "[SLURM_END] 2026-06-03T12:00:02Z exit_code=0",
                    ]
                ),
                encoding="utf-8",
            )
            (train_root / "train.gpu.csv").write_text(
                "\n".join(
                    [
                        "timestamp,index,uuid,utilization_gpu_pct,memory_used_mib,memory_total_mib,power_draw_w",
                        "2026/06/03 14:00:01.000,0,GPU-a,50,1024,4096,120.0",
                        "2026/06/03 14:00:02.000,0,GPU-a,75,2048,4096,180.0",
                    ]
                ),
                encoding="utf-8",
            )

            rows = _rows(logs_root, seq_length=2048, warmup_iters=0, peak_tflops_per_gpu=149.7)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["run_id"], "run_a")
        self.assertEqual(rows[0]["steps_counted"], 2)
        self.assertEqual(rows[0]["median_step_ms"], 1500.0)
        self.assertEqual(rows[0]["p90_step_ms"], 1900.0)
        self.assertEqual(rows[0]["step_time_cv_pct"], 33.333)
        self.assertEqual(rows[0]["mean_model_tflops_per_gpu"], 18.0)
        self.assertEqual(rows[0]["mean_mfu_pct_of_peak"], 12.02)
        self.assertEqual(rows[0]["drop_metric_lines"], 1)
        self.assertEqual(rows[0]["max_dropped_assignment_rate"], 0.0005)
        self.assertEqual(rows[0]["max_tokens_with_zero_kept_experts"], 0.0)
        self.assertEqual(rows[0]["max_vram_used_pct"], 50.0)

    def test_summarizer_reads_attempt_scoped_chain_slurm_logs(self) -> None:
        from multilingual_megatron.experiments.throughput.summarize_bridge_throughput import _rows

        with tempfile.TemporaryDirectory() as tmp:
            logs_root = Path(tmp) / "logs"
            chain_root = logs_root / "attempts" / "attempt-b" / "chain" / "slurm"
            chain_root.mkdir(parents=True)
            (chain_root / "chain_train.run_b.123.slurm.log").write_text(
                "\n".join(
                    [
                        "[SLURM_START] 2026-06-03T12:00:00Z job=123",
                        " [2026-06-03 14:00:01] iteration        1/       2 | elapsed time per iteration (ms): 500.0 | throughput per GPU (TFLOP/s/GPU): 30.0 | global batch size:     8 |",
                        "[Rank 0] memory (GB) | mem-max-allocated-gigabytes: 5.0 | mem-max-reserved-gigabytes: 6.0 |",
                        " [2026-06-03 14:00:02] iteration        2/       2 | elapsed time per iteration (ms): 1000.0 | throughput per GPU (TFLOP/s/GPU): 45.0 | global batch size:     8 |",
                        "[SLURM_END] 2026-06-03T12:00:02Z exit_code=0",
                    ]
                ),
                encoding="utf-8",
            )
            (chain_root / "chain_train.run_b.123.gpu.csv").write_text(
                "\n".join(
                    [
                        "timestamp,index,uuid,utilization_gpu_pct,memory_used_mib,memory_total_mib,power_draw_w",
                        "2026/06/03 14:00:01.000,0,GPU-b,70,2048,4096,200.0",
                        "2026/06/03 14:00:02.000,0,GPU-b,90,3072,4096,220.0",
                    ]
                ),
                encoding="utf-8",
            )

            rows = _rows(logs_root, seq_length=2048, warmup_iters=0, peak_tflops_per_gpu=149.7)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["run_id"], "run_b")
        self.assertEqual(rows[0]["median_step_ms"], 750.0)
        self.assertEqual(rows[0]["mean_model_tflops_per_gpu"], 37.5)
        self.assertEqual(rows[0]["mean_mfu_pct_of_peak"], 25.05)
        self.assertEqual(rows[0]["max_vram_used_pct"], 75.0)

    def test_summarizer_reads_segmented_runner_logs_when_wrapper_has_no_metrics(self) -> None:
        from multilingual_megatron.experiments.throughput.summarize_bridge_throughput import _rows

        with tempfile.TemporaryDirectory() as tmp:
            row_root = Path(tmp) / "row"
            logs_root = row_root / "logs"
            chain_root = logs_root / "attempts" / "attempt-c" / "chain" / "slurm"
            chain_root.mkdir(parents=True)
            (chain_root / "chain_train.run_c.123.slurm.log").write_text(
                "\n".join(
                    [
                        "[SLURM_START] 2026-06-03T12:00:00Z job=123",
                        "[SLURM_END] 2026-06-03T12:00:02Z exit_code=0",
                    ]
                ),
                encoding="utf-8",
            )
            segments_root = row_root / "runs" / "run_c" / "segments"
            segments_root.mkdir(parents=True)
            (segments_root / "02_gbs128.train.log").write_text(
                "\n".join(
                    [
                        "[SEGMENT] start index=2",
                        " [2026-06-03 14:00:01] iteration        3/       4 | elapsed time per iteration (ms): 250.0 | throughput per GPU (TFLOP/s/GPU): 42.0 | global batch size:   128 |",
                        " [2026-06-03 14:00:02] iteration        4/       4 | elapsed time per iteration (ms): 500.0 | throughput per GPU (TFLOP/s/GPU): 84.0 | global batch size:   128 |",
                        "[SEGMENT] end index=2 return_code=0",
                    ]
                ),
                encoding="utf-8",
            )

            rows = _rows(logs_root, seq_length=2048, warmup_iters=0, peak_tflops_per_gpu=989.5)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["run_id"], "run_c")
        self.assertEqual(rows[0]["steps_counted"], 2)
        self.assertEqual(rows[0]["global_batch_size"], 128)
        self.assertEqual(rows[0]["median_step_ms"], 375.0)
        self.assertIn("segments/02_gbs128.train.log", rows[0]["log_path"])

    def test_scaling_runner_reads_attempt_scoped_slurm_exit_code(self) -> None:
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _slurm_exit_code

        with tempfile.TemporaryDirectory() as tmp:
            row_root = Path(tmp) / "row"
            train_root = row_root / "logs" / "attempts" / "attempt-a" / "stages" / "train" / "run_a"
            train_root.mkdir(parents=True)
            (train_root / "train.slurm.log").write_text(
                "[SLURM_START] 2026-06-03T12:00:00Z job=1\n"
                "[SLURM_END] 2026-06-03T12:00:02Z exit_code=1\n",
                encoding="utf-8",
            )

            self.assertEqual(_slurm_exit_code(row_root), 1)

    def test_scaling_runner_reads_attempt_scoped_chain_slurm_exit_code(self) -> None:
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _slurm_exit_code

        with tempfile.TemporaryDirectory() as tmp:
            row_root = Path(tmp) / "row"
            chain_root = row_root / "logs" / "attempts" / "attempt-b" / "chain" / "slurm"
            chain_root.mkdir(parents=True)
            (chain_root / "chain_train.run_b.123.slurm.log").write_text(
                "[SLURM_START] 2026-06-03T12:00:00Z job=123\n"
                "[SLURM_END] 2026-06-03T12:00:02Z exit_code=7\n",
                encoding="utf-8",
            )

            self.assertEqual(_slurm_exit_code(row_root), 7)

    def test_scaling_runner_classifies_cancelled_log_before_ok_metrics(self) -> None:
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _classify_failure

        with tempfile.TemporaryDirectory() as tmp:
            row_root = Path(tmp) / "row"
            chain_root = row_root / "logs" / "attempts" / "attempt-c" / "chain" / "slurm"
            chain_root.mkdir(parents=True)
            (chain_root / "chain_train.run_c.123.slurm.log").write_text(
                "[SLURM_START] 2026-06-03T12:00:00Z job=123\n"
                "[SLURM_SIGNAL] 2026-06-03T12:04:00Z signal=TERM forwarding_to_pid=123\n"
                "torch.distributed.elastic.multiprocessing.api.SignalException: Process 456 got signal: 15\n",
                encoding="utf-8",
            )

            status = _classify_failure(row_root, exit_code=0, metrics={"median_step_ms": "1000"})

        self.assertEqual(status, "cancelled")

    def test_scaling_runner_does_not_treat_false_cuda_preflight_field_as_failure(self) -> None:
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _classify_failure

        with tempfile.TemporaryDirectory() as tmp:
            row_root = Path(tmp)
            (row_root / "cuda_preflight.jsonl").write_text(
                '{"bad_cuda13_runtime": false, "cuda_available": true}\n',
                encoding="utf-8",
            )
            status = _classify_failure(
                row_root, exit_code=0, metrics={"median_step_ms": "1000"}
            )
        self.assertEqual(status, "ok")

    def test_batch_autotune_selection_prefers_highest_near_best_mbs(self) -> None:
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import (
            _write_batch_autotune_selection,
        )

        base = {
            "stage": "a40_b_ladder_mfu_autoselect",
            "family": "thesis_switch_moe",
            "scale_label": "thesis_b",
            "batch_autotune_group": "b_e4_ep1_g1_auto",
            "batch_autotune_kind": "fixed_gbs",
            "batch_autotune_target_mfu_pct": "35.0",
            "batch_autotune_promotion_mfu_pct": "35.0",
            "batch_autotune_max_reserved_gb": "40.0",
            "batch_autotune_throughput_tolerance_pct": "2.0",
            "num_experts": "4",
            "num_gpus": "1",
            "tp": "1",
            "pp": "1",
            "cp": "1",
            "ep": "1",
            "etp": "1",
            "global_batch_size": "128",
            "status": "ok",
        }
        rows = [
            base
            | {
                "variant_label": "mbs1",
                "micro_batch_size": "1",
                "median_tokens_per_second": "100.0",
                "median_step_ms": "1000.0",
                "mean_mfu_pct_of_peak": "20.0",
                "max_reserved_gb": "10.0",
            },
            base
            | {
                "variant_label": "mbs16",
                "micro_batch_size": "16",
                "median_tokens_per_second": "99.0",
                "median_step_ms": "1010.0",
                "mean_mfu_pct_of_peak": "19.0",
                "max_reserved_gb": "30.0",
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            _write_batch_autotune_selection(output_dir, rows)
            csv_text = (output_dir / "batch_autotune_selection.csv").read_text(encoding="utf-8")

        self.assertIn("mbs16", csv_text)
        self.assertIn(",16,", csv_text)

    def test_selected_batch_rows_promote_to_locked_rows_for_multiple_groups(self) -> None:
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import (
            _build_rows,
            _promoted_selection_plans,
        )

        matrix = {
            "defaults": {
                "max_gpus_per_node": 3,
                "extra_sbatch_flags": ["--exclude=fpga1710"],
                "launch": {"srun_args": ["--mpi=pmix"]},
            },
            "stages": {
                "batch_probe": {
                    "families": ["thesis_switch_moe"],
                    "scales": ["thesis_b"],
                    "gpus": [1, 2],
                    "train_iters": 20,
                    "warmup_iters": 4,
                    "global_batch_size": 128,
                    "micro_batch_size": 1,
                    "batch_autotune": {
                        "enabled": True,
                        "candidate_micro_batch_sizes_by_scale": {"thesis_b": [2, 4, 8]},
                    },
                    "variants": [
                        {
                            "label": "e4_g1_auto",
                            "family": "thesis_switch_moe",
                            "scale": "thesis_b",
                            "gpus": [1],
                            "global_batch_size": 128,
                            "overrides": ["model.num_moe_experts=4"],
                            "parallelism": {"tp": 1, "pp": 1, "cp": 1, "ep": 1, "etp": 1},
                        },
                        {
                            "label": "e16_g2_auto",
                            "family": "thesis_switch_moe",
                            "scale": "thesis_b",
                            "gpus": [2],
                            "global_batch_size": 128,
                            "overrides": ["model.num_moe_experts=16"],
                            "parallelism": {"tp": 1, "pp": 1, "cp": 1, "ep": 1, "etp": 1},
                        },
                    ],
                },
                "locked_train": {
                    "train_iters": 400,
                    "warmup_iters": 40,
                    "log_interval": 20,
                    "time": "04:00:00",
                    "extra_sbatch_flags": ["--qos=test"],
                    "launch": {"srun_args": ["--mpi=pmix", "--cpu-bind=none"]},
                },
            },
        }

        source_rows = _build_rows(matrix, "batch_probe", max_gpus=2)
        plans = _promoted_selection_plans(
            matrix=matrix,
            source_rows=source_rows,
            selections=[
                {
                    "stage": "batch_probe",
                    "family": "thesis_switch_moe",
                    "scale_label": "thesis_b",
                    "batch_autotune_group": "e4_g1_auto",
                    "num_experts": "4",
                    "num_gpus": "1",
                    "selected_variant_label": "e4_g1_auto_gbs128_mbs4_batch",
                    "selected_global_batch_size": "128",
                    "selected_micro_batch_size": "4",
                    "selected_status": "selectable",
                    "selected_memory_risky": "false",
                    "selected_meets_target": "true",
                    "selected_meets_promotion": "false",
                },
                {
                    "stage": "batch_probe",
                    "family": "thesis_switch_moe",
                    "scale_label": "thesis_b",
                    "batch_autotune_group": "e16_g2_auto",
                    "num_experts": "16",
                    "num_gpus": "2",
                    "selected_variant_label": "e16_g2_auto_gbs128_mbs8_batch",
                    "selected_global_batch_size": "128",
                    "selected_micro_batch_size": "8",
                    "selected_status": "ok",
                    "selected_memory_risky": "false",
                    "selected_meets_target": "true",
                    "selected_meets_promotion": "true",
                },
                {
                    "stage": "batch_probe",
                    "family": "thesis_switch_moe",
                    "scale_label": "thesis_b",
                    "batch_autotune_group": "e16_g2_auto",
                    "num_experts": "16",
                    "num_gpus": "2",
                    "selected_variant_label": "e16_g2_auto_gbs128_mbs4_batch",
                    "selected_global_batch_size": "128",
                    "selected_micro_batch_size": "4",
                    "selected_status": "ok",
                    "selected_memory_risky": "true",
                    "selected_meets_target": "true",
                    "selected_meets_promotion": "true",
                },
            ],
            promotion_stage="locked_train",
            label_suffix="locked",
            require_target=False,
            require_promotion=False,
        )

        self.assertEqual(len(plans), 2)
        rows_by_experts = {plan.row.num_experts: plan.row for plan in plans}
        self.assertEqual(rows_by_experts[4].stage, "locked_train")
        self.assertEqual(rows_by_experts[4].micro_batch_size, 4)
        self.assertEqual(rows_by_experts[4].train_iters, 400)
        self.assertEqual(rows_by_experts[4].warmup_iters, 40)
        self.assertEqual(rows_by_experts[4].batch_autotune_group, "")
        self.assertIn("--qos=test", rows_by_experts[4].extra_sbatch_flags)
        self.assertEqual(rows_by_experts[16].num_gpus, 2)
        self.assertEqual(rows_by_experts[16].data_parallel, 2)
        self.assertEqual(rows_by_experts[16].micro_batch_size, 8)
        self.assertIn("locked_gbs128_mbs8", rows_by_experts[16].variant_label)

    def test_promote_selected_rows_dry_run_writes_multiple_locked_manifests(self) -> None:
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import (
            _build_rows,
            _peak_tflops_per_gpu,
            _promote_selected_rows,
            _row_root,
            _write_result,
        )

        matrix = {
            "hardware": "a40",
            "peak_tflops_per_gpu": 149.7,
            "defaults": {"max_gpus_per_node": 3},
            "stages": {
                "batch_probe": {
                    "families": ["thesis_switch_moe"],
                    "scales": ["thesis_b"],
                    "gpus": [1, 2],
                    "train_iters": 20,
                    "warmup_iters": 4,
                    "global_batch_size": 128,
                    "micro_batch_size": 1,
                    "mfu_gate_pct": 35.0,
                    "batch_autotune": {
                        "enabled": True,
                        "target_mfu_pct": 35.0,
                        "promotion_mfu_pct": 35.0,
                        "max_reserved_gb": 40.0,
                        "candidate_micro_batch_sizes_by_scale": {"thesis_b": [2, 4, 8]},
                    },
                    "variants": [
                        {
                            "label": "e4_g1_auto",
                            "family": "thesis_switch_moe",
                            "scale": "thesis_b",
                            "gpus": [1],
                            "global_batch_size": 128,
                            "overrides": ["model.num_moe_experts=4"],
                            "parallelism": {"tp": 1, "pp": 1, "cp": 1, "ep": 1, "etp": 1},
                        },
                        {
                            "label": "e16_g2_auto",
                            "family": "thesis_switch_moe",
                            "scale": "thesis_b",
                            "gpus": [2],
                            "global_batch_size": 128,
                            "overrides": ["model.num_moe_experts=16"],
                            "parallelism": {"tp": 1, "pp": 1, "cp": 1, "ep": 1, "etp": 1},
                        },
                    ],
                },
                "locked_train": {
                    "train_iters": 400,
                    "warmup_iters": 40,
                    "log_interval": 20,
                    "time": "04:00:00",
                },
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp) / "source"
            promotion_root = Path(tmp) / "locked"
            source_rows = _build_rows(matrix, "batch_probe", max_gpus=2)
            peak = _peak_tflops_per_gpu(matrix, "batch_probe")
            for row in source_rows:
                reserved_gb = "30.0"
                if row.variant_label.startswith("e4_g1_auto"):
                    tok_s = 1000.0 + row.micro_batch_size
                    mfu = 32.0 + row.micro_batch_size
                    if row.micro_batch_size == 8:
                        reserved_gb = "45.0"
                elif row.variant_label.startswith("e16_g2_auto"):
                    tok_s = 2000.0 + row.micro_batch_size
                    mfu = 30.0 + row.micro_batch_size
                else:
                    continue
                row_root = _row_root(output_root, row)
                row_root.mkdir(parents=True, exist_ok=True)
                _write_result(
                    row,
                    row_root,
                    0,
                    {
                        "median_tokens_per_second": str(tok_s),
                        "mean_mfu_pct_of_peak": str(mfu),
                        "max_reserved_gb": reserved_gb,
                    },
                    matrix,
                    peak_tflops_per_gpu=peak,
                )

            with patch(
                "multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix._run_pipeline",
                return_value=0,
            ) as run_pipeline:
                _promote_selected_rows(
                    config_path=REPO_ROOT / "configs" / "pipeline",
                    base_profile_name="bridge_arch_fair_t15_a40_scaling_probe_fixture",
                    matrix=matrix,
                    source_rows=source_rows,
                    output_root=output_root,
                    promotion_output_root=promotion_root,
                    promotion_stage="locked_train",
                    label_suffix="locked",
                    require_target=False,
                    require_promotion=False,
                    promotion_groups=set(),
                    promotion_limit=0,
                    dry_run=True,
                    force=True,
                    submit_only=False,
                    parallelism=2,
                )

            manifest = json.loads(
                (promotion_root / "analysis" / "locked_train_selected_production_runs.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertEqual(run_pipeline.call_count, 2)
        self.assertEqual(len(manifest["runs"]), 2)
        self.assertTrue(all(row["status"] == "dry_run" for row in manifest["runs"]))
        self.assertEqual({int(row["micro_batch_size"]) for row in manifest["runs"]}, {4, 8})

    def test_promote_selected_rows_filters_by_group(self) -> None:
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import (
            _build_rows,
            _promoted_selection_plans,
        )

        matrix = {
            "defaults": {"max_gpus_per_node": 3},
            "stages": {
                "batch_probe": {
                    "families": ["thesis_switch_moe"],
                    "scales": ["thesis_b"],
                    "gpus": [1],
                    "global_batch_size": 128,
                    "micro_batch_size": 1,
                    "batch_autotune": {
                        "enabled": True,
                        "candidate_micro_batch_sizes_by_scale": {"thesis_b": [4, 8]},
                    },
                    "variants": [
                        {
                            "label": "e1_g1_auto",
                            "family": "thesis_switch_moe",
                            "scale": "thesis_b",
                            "gpus": [1],
                            "overrides": ["model.num_moe_experts=1"],
                        },
                        {
                            "label": "e4_g1_auto",
                            "family": "thesis_switch_moe",
                            "scale": "thesis_b",
                            "gpus": [1],
                            "overrides": ["model.num_moe_experts=4"],
                        },
                    ],
                },
                "locked_train": {"train_iters": 40},
            },
        }
        source_rows = _build_rows(matrix, "batch_probe", max_gpus=1)
        selections = [
            {
                "stage": "batch_probe",
                "family": "thesis_switch_moe",
                "scale_label": "thesis_b",
                "batch_autotune_group": "e1_g1_auto",
                "num_experts": "1",
                "num_gpus": "1",
                "selected_variant_label": "e1_g1_auto_gbs128_mbs8_batch",
                "selected_global_batch_size": "128",
                "selected_micro_batch_size": "8",
                "selected_status": "ok",
                "selected_memory_risky": "false",
            },
            {
                "stage": "batch_probe",
                "family": "thesis_switch_moe",
                "scale_label": "thesis_b",
                "batch_autotune_group": "e4_g1_auto",
                "num_experts": "4",
                "num_gpus": "1",
                "selected_variant_label": "e4_g1_auto_gbs128_mbs4_batch",
                "selected_global_batch_size": "128",
                "selected_micro_batch_size": "4",
                "selected_status": "ok",
                "selected_memory_risky": "false",
            },
        ]
        filtered = [
            selection
            for selection in selections
            if selection["batch_autotune_group"] == "e4_g1_auto"
        ]
        plans = _promoted_selection_plans(
            matrix=matrix,
            source_rows=source_rows,
            selections=filtered,
            promotion_stage="locked_train",
            label_suffix="locked",
            require_target=False,
            require_promotion=False,
        )

        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].row.num_experts, 4)
        self.assertEqual(plans[0].row.micro_batch_size, 4)

    def test_scaling_runner_allows_variant_gpu_layout_override(self) -> None:
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix = {
            "defaults": {"max_gpus_per_node": 3},
            "stages": {
                "layout_probe": {
                    "families": ["thesis_switch_moe"],
                    "scales": ["thesis_b"],
                    "gpus": [4],
                    "variants": [
                        {
                            "label": "e32_ep4_two_per_node",
                            "family": "thesis_switch_moe",
                            "scale": "thesis_b",
                            "gpus": [4],
                            "max_gpus_per_node": 2,
                            "micro_batch_size": 4,
                            "global_batch_size": 128,
                            "overrides": ["model.num_moe_experts=32"],
                            "parallelism": {"tp": 1, "pp": 1, "cp": 1, "ep": 4, "etp": 1},
                        }
                    ],
                }
            },
        }

        rows = _build_rows(matrix, "layout_probe", max_gpus=4)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].num_nodes, 2)
        self.assertEqual(rows[0].gpus_per_node, 2)
        self.assertEqual(rows[0].expert_parallel, 4)

    def test_scaling_runner_rejects_invalid_distopt_instances(self) -> None:
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix = {
            "defaults": {"max_gpus_per_node": 3},
            "stages": {
                "distopt_probe": {
                    "families": ["thesis_switch_moe"],
                    "scales": ["thesis_b"],
                    "gpus": [6],
                    "variants": [
                        {
                            "label": "edp3_instances2",
                            "family": "thesis_switch_moe",
                            "scale": "thesis_b",
                            "gpus": [6],
                            "micro_batch_size": 8,
                            "global_batch_size": 192,
                            "overrides": [
                                "model.num_moe_experts=32",
                                "ddp.num_distributed_optimizer_instances=2",
                            ],
                            "parallelism": {"tp": 1, "pp": 1, "cp": 1, "ep": 2, "etp": 1},
                        }
                    ],
                }
            },
        }

        with self.assertRaisesRegex(SystemExit, "expert_data_parallel_size=3"):
            _build_rows(matrix, "distopt_probe", max_gpus=6)

    def test_a40_ep2_dpcomm_stage_drops_ep4_and_deepep(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_a40.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))

        dp_rows = _build_rows(matrix, "a40_b_ladder_ep2_dpcomm_profile", max_gpus=6)

        self.assertEqual(len(dp_rows), 8)
        self.assertNotIn("a40_b_ladder_ep2_deepep_profile", matrix.get("stages", {}))
        self.assertTrue(all(row.expert_parallel == 2 for row in dp_rows))
        self.assertFalse(any(row.expert_parallel == 4 for row in dp_rows))

    def test_a40_ep1_clean_stage_matches_expert_plan(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_a40.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        stage = matrix["stages"]["a40_b_ladder_ep1_replicated_mbs_clean"]

        rows = _build_rows(matrix, "a40_b_ladder_ep1_replicated_mbs_clean", max_gpus=2)
        labels = {row.variant_label for row in rows}

        self.assertEqual(len(rows), 8)
        self.assertTrue(all(row.expert_parallel == 1 for row in rows))
        self.assertTrue(all(row.tensor_parallel == 1 for row in rows))
        self.assertTrue(all(row.pipeline_parallel == 1 for row in rows))
        self.assertTrue(all(row.context_parallel == 1 for row in rows))
        self.assertTrue(all(row.global_batch_size == 128 for row in rows))
        self.assertEqual(stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], None)
        self.assertIn("BRIDGE_MOE_TOKEN_DROP_METRICS", stage["env"])
        self.assertIn("train.manual_gc=true", stage["overrides"])
        self.assertIn("profiling.use_pytorch_profiler=false", stage["overrides"])
        self.assertIn("b_e16_ep1_g2_mbs32_allgather_nodistopt_clean", labels)
        self.assertIn("b_e32_ep1_g2_mbs16_allgather_distopt_clean", labels)
        self.assertNotIn("a40_b_ladder_ep2_deepep_profile", matrix.get("stages", {}))

    def test_a40_ep2_cuda_connections_probe_covers_unset_and_gt1(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_a40.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))

        rows = _build_rows(matrix, "a40_b_ladder_ep2_cuda_connections_probe", max_gpus=2)
        conn_values = {
            dict(row.extra_env).get("CUDA_DEVICE_MAX_CONNECTIONS")
            for row in rows
        }

        self.assertEqual(len(rows), 5)
        self.assertEqual(conn_values, {None, "1", "2", "4", "8"})
        self.assertTrue(all(row.expert_parallel == 2 for row in rows))
        self.assertTrue(all(row.num_experts == 16 for row in rows))
        self.assertTrue(all(row.micro_batch_size == 8 for row in rows))

    def test_a40_ep1_mbs_boundary_stage_uses_expert_pairs(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_a40.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        stage = matrix["stages"]["a40_b_ladder_ep1_mbs_boundary_clean"]

        rows = _build_rows(matrix, "a40_b_ladder_ep1_mbs_boundary_clean", max_gpus=2)
        batch_pairs = {(row.micro_batch_size, row.global_batch_size) for row in rows}

        self.assertEqual(len(rows), 6)
        self.assertEqual(batch_pairs, {(16, 128), (18, 144), (20, 160), (22, 176), (24, 192), (26, 208)})
        self.assertTrue(all(row.num_experts == 16 for row in rows))
        self.assertTrue(all(row.num_gpus == 2 for row in rows))
        self.assertTrue(all(row.expert_parallel == 1 for row in rows))
        self.assertTrue(all(row.tensor_parallel == 1 for row in rows))
        self.assertTrue(all(row.pipeline_parallel == 1 for row in rows))
        self.assertTrue(all(row.context_parallel == 1 for row in rows))
        self.assertTrue(all(row.global_batch_size == row.micro_batch_size * row.data_parallel * 4 for row in rows))
        self.assertEqual(stage["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], None)
        self.assertIn("BRIDGE_THROUGHPUT_WINDOW_SIZE", stage["env"])
        self.assertIn("profiling.use_pytorch_profiler=false", stage["overrides"])

    def test_a40_ab_ladder_autocalibrate_covers_proposal_a_b_experts(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_a40.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))

        rows = _build_rows(matrix, "a40_ab_ladder_mbs_autocalibrate", max_gpus=2)
        groups = {row.batch_autotune_group for row in rows}
        a_pairs = {
            (row.global_batch_size, row.micro_batch_size)
            for row in rows
            if row.scale_label == "thesis_a"
        }
        b_pairs = {
            (row.global_batch_size, row.micro_batch_size)
            for row in rows
            if row.scale_label == "thesis_b"
        }

        self.assertEqual(len(rows), 72)
        self.assertEqual(
            groups,
            {
                "a_e1_dense_g1_auto",
                "a_e4_ep1_g1_auto",
                "a_e16_ep1_g1_auto",
                "a_e32_ep1_g1_auto",
                "b_e1_dense_g2_auto",
                "b_e4_ep1_g2_auto",
                "b_e16_ep1_g2_auto",
                "b_e32_ep2_g2_auto",
            },
        )
        self.assertIn((256, 64), a_pairs)
        self.assertIn((176, 22), b_pairs)
        self.assertTrue(all(row.global_batch_size % (row.micro_batch_size * row.data_parallel) == 0 for row in rows))
        self.assertTrue(all(row.batch_autotune_max_reserved_gb == 43.0 for row in rows))
        dense_rows = [row for row in rows if row.family == "thesis_dense"]
        self.assertEqual({row.num_experts for row in dense_rows}, {1})
        self.assertEqual({row.batch_autotune_group for row in dense_rows}, {"a_e1_dense_g1_auto", "b_e1_dense_g2_auto"})

    def test_a40_checkpoint_save_smoke_is_tiny_and_checkpointed(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_a40.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))

        rows = _build_rows(matrix, "a40_checkpoint_save_smoke", max_gpus=1)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].train_iters, 4)
        self.assertEqual(rows[0].save_interval, 2)
        self.assertEqual(rows[0].num_gpus, 1)
        self.assertEqual(rows[0].num_experts, 1)

        distopt_rows = _build_rows(matrix, "a40_checkpoint_save_distopt_smoke", max_gpus=2)
        self.assertEqual(len(distopt_rows), 1)
        self.assertEqual(distopt_rows[0].train_iters, 4)
        self.assertEqual(distopt_rows[0].save_interval, 2)
        self.assertEqual(distopt_rows[0].num_gpus, 2)
        self.assertEqual(distopt_rows[0].data_parallel, 2)
        self.assertIn("optimizer.use_distributed_optimizer=true", distopt_rows[0].extra_overrides)

    def test_a40_ab_ladder_profile50_materializes_realdata_nsys_stage(self) -> None:
        import yaml

        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import (
            _build_rows,
            _materialize_config,
            _projection_token_budget_tokens,
        )

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_a40.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        rows = _build_rows(matrix, "a40_ab_ladder_realdata_calibrated_profile_50", max_gpus=2)

        self.assertEqual(len(rows), 8)
        self.assertTrue(all(row.train_iters == 50 for row in rows))
        self.assertTrue(all(row.warmup_iters == 15 for row in rows))
        self.assertTrue(all(row.nsys_profile for row in rows))
        self.assertEqual(_projection_token_budget_tokens(matrix, rows[0].stage, "thesis_a"), 8000000000)
        self.assertEqual(_projection_token_budget_tokens(matrix, rows[0].stage, "thesis_b"), 16000000000)

        dense_labels = {row.variant_label for row in rows if row.family == "thesis_dense"}
        self.assertEqual(dense_labels, {"a_e1_dense_g1_profile50", "b_e1_dense_g2_profile50"})
        self.assertEqual({row.num_experts for row in rows if row.family == "thesis_dense"}, {1})

        b_e32 = next(row for row in rows if row.variant_label == "b_e32_ep2_g2_profile50")
        self.assertEqual(b_e32.num_experts, 32)
        self.assertEqual(b_e32.num_gpus, 2)
        self.assertEqual(b_e32.expert_parallel, 2)
        self.assertIn("model.moe_token_dispatcher_type=alltoall", b_e32.extra_overrides)

        with tempfile.TemporaryDirectory() as tmp:
            dense_row = next(row for row in rows if row.variant_label == "a_e1_dense_g1_profile50")
            config_path, _profile_name, _row_root = _materialize_config(
                config_path=REPO_ROOT / "configs" / "pipeline",
                base_profile_name="thesis_fw2_k001_a40_ladder_train",
                output_root=Path(tmp),
                matrix=matrix,
                row=dense_row,
            )
            config = json.loads(config_path.read_text(encoding="utf-8"))
            profile = next(iter(config["profiles"].values()))
            training = profile["training"]
            override_map = {
                item.split("=", 1)[0]: item.split("=", 1)[1]
                for item in training["overrides"]
                if "=" in item
            }

        self.assertTrue(training["calibration"]["enabled"])
        self.assertFalse(training["calibration"]["profile_probes"])
        self.assertTrue(training["launch"]["nsys_profile"])
        self.assertEqual(training["runs"][0]["recipe"], "thesis_dense_scale_thesis_a_pretrain_config")
        self.assertEqual(training["runs"][0]["tokenizer_id"], "thesis_fw2_k200_64k")
        self.assertEqual(training["launch"]["nsys_trace"], ["cuda", "nvtx", "osrt", "cublas", "cudnn"])
        self.assertEqual(override_map["profiling.use_nsys_profiler"], "true")
        self.assertEqual(override_map["profiling.profile_step_start"], "35")
        self.assertEqual(override_map["profiling.profile_step_end"], "45")
        self.assertEqual(override_map["dataset.split"], "'100,0,0'")
        self.assertFalse(any(key.startswith("model.moe_") for key in override_map))
        self.assertNotIn("model.num_moe_experts", override_map)

    def test_scaling_matrix_materializes_row_root_env_templates(self) -> None:
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import (
            _build_rows,
            _materialize_config,
        )

        matrix = {
            "defaults": {
                "max_gpus_per_node": 1,
                "env": {
                    "PYTHON_EXEC": "{row_root}/venv/bin/python",
                    "DEFAULT_TRACE_FILE": "{row_root}/default.trace",
                },
            },
            "stages": {
                "env_probe": {
                    "families": ["thesis_switch_moe"],
                    "scales": ["thesis_b"],
                    "gpus": [1],
                    "train_iters": 2,
                    "global_batch_size": 8,
                    "micro_batch_size": 1,
                    "env": {
                        "NCCL_DEBUG_FILE": "{row_root}/nccl_%h_%p.log",
                    },
                    "variants": [
                        {
                            "label": "e4_env_probe",
                            "family": "thesis_switch_moe",
                            "scale": "thesis_b",
                            "gpus": [1],
                            "overrides": ["model.num_moe_experts=4"],
                            "parallelism": {"tp": 1, "pp": 1, "cp": 1, "ep": 1, "etp": 1},
                        }
                    ],
                }
            },
        }

        rows = _build_rows(matrix, "env_probe", max_gpus=1)

        with tempfile.TemporaryDirectory() as tmp:
            config_path, _profile_name, row_root = _materialize_config(
                config_path=REPO_ROOT / "configs" / "pipeline",
                base_profile_name="thesis_fw2_k001_a40_ladder_train",
                output_root=Path(tmp),
                matrix=matrix,
                row=rows[0],
            )
            config = json.loads(config_path.read_text(encoding="utf-8"))
            profile = next(iter(config["profiles"].values()))
            env = profile["runtime"]["env"]
            training = profile["training"]

        self.assertEqual(env["PYTHON_EXEC"], str(row_root / "venv" / "bin" / "python"))
        self.assertEqual(env["DEFAULT_TRACE_FILE"], str(row_root / "default.trace"))
        self.assertEqual(env["NCCL_DEBUG_FILE"], str(row_root / "nccl_%h_%p.log"))
        self.assertEqual(training["python_executable"], str(row_root / "venv" / "bin" / "python"))
        self.assertFalse(any("{row_root}" in str(value) for value in env.values()))

    def test_profiled_matrix_row_fails_before_launch_without_nsys(self) -> None:
        import yaml
        from dataclasses import replace

        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows, _run_pipeline

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_a40.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        row = replace(_build_rows(matrix, "a40_ab_ladder_realdata_calibrated_profile_50", max_gpus=1)[0], nsys_bin="")

        with tempfile.TemporaryDirectory() as tmp:
            row_root = Path(tmp) / "row"
            row_root.mkdir()
            with patch.dict("os.environ", {}, clear=True), patch(
                "multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix.shutil.which",
                return_value=None,
            ):
                exit_code = _run_pipeline(
                    config_path=Path(tmp) / "missing_config",
                    profile_name="missing_profile",
                    row=row,
                    row_root=row_root,
                    dry_run=False,
                    force=True,
                    submit_only=False,
                )

            log_text = (row_root / "scaling_driver.log").read_text(encoding="utf-8")

        self.assertEqual(exit_code, 2)
        self.assertIn("[NSYS_PREFLIGHT_FAIL]", log_text)

    def test_a40_ab_ladder_promotion_materializes_token_budget_and_training_calibration(self) -> None:
        import csv
        import json
        import yaml

        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import (
            _build_rows,
            _promote_selected_rows,
        )

        matrix_path = REPO_ROOT / "configs" / "scaling" / "thesis_switch_moe_scaling_law_a40.yaml"
        matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
        source_rows = _build_rows(matrix, "a40_ab_ladder_mbs_autocalibrate", max_gpus=2)

        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp) / "calibration"
            analysis = output_root / "analysis"
            analysis.mkdir(parents=True)
            rows = [
                {
                    "decision": "selected_best_stable_below_target",
                    "stage": "a40_ab_ladder_mbs_autocalibrate",
                    "family": "thesis_switch_moe",
                    "scale_label": "thesis_b",
                    "batch_autotune_group": "b_e16_ep1_g2_auto",
                    "batch_autotune_kind": "fixed_pairs",
                    "num_experts": "16",
                    "num_gpus": "2",
                    "selected_variant_label": "b_e16_ep1_g2_auto_gbs176_mbs22_batch",
                    "selected_global_batch_size": "176",
                    "selected_micro_batch_size": "22",
                    "selected_status": "ok",
                    "selected_memory_risky": "false",
                    "selected_meets_target": "false",
                    "selected_meets_promotion": "false",
                }
            ]
            with (analysis / "batch_autotune_selection.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

            promotion_root = Path(tmp) / "production"
            exit_code = _promote_selected_rows(
                config_path=REPO_ROOT / "configs" / "pipeline",
                base_profile_name="thesis_fw2_k001_a40_ladder_train",
                matrix=matrix,
                source_rows=source_rows,
                output_root=output_root,
                promotion_output_root=promotion_root,
                promotion_stage="a40_ab_ladder_locked_production",
                label_suffix="locked",
                require_target=False,
                require_promotion=False,
                promotion_groups={"b_e16_ep1_g2_auto"},
                promotion_limit=1,
                dry_run=True,
                force=True,
                submit_only=False,
                parallelism=1,
            )

            self.assertEqual(exit_code, 0)
            manifest = json.loads(
                (promotion_root / "analysis" / "a40_ab_ladder_locked_production_selected_production_runs.json").read_text(
                    encoding="utf-8"
                )
            )
            config_path = Path(manifest["runs"][0]["config_path"])
            config = json.loads(config_path.read_text(encoding="utf-8"))
            profile = next(iter(config["profiles"].values()))
            training = profile["training"]
            overrides = training["overrides"]
            override_map = {
                item.split("=", 1)[0]: item.split("=", 1)[1]
                for item in overrides
                if "=" in item
            }

        self.assertEqual(manifest["runs"][0]["token_budget_tokens"], 16000000000)
        self.assertEqual(manifest["runs"][0]["save_interval"], 1388)
        self.assertEqual(training["train"]["token_budget_tokens"], 16000000000)
        self.assertTrue(profile["cooldown_readout"]["enabled"])
        self.assertEqual(profile["cooldown_readout"]["horizons_tokens_by_scale"]["thesis_b"][-1], 16000000000)
        self.assertTrue(profile["checkpoint_conversion"]["enabled"])
        self.assertTrue(profile["final_loss"]["enabled"])
        self.assertEqual(override_map["checkpoint.async_save"], "true")
        self.assertEqual(override_map["checkpoint.async_strategy"], "mcore")
        self.assertTrue(training["calibration"]["enabled"])
        self.assertIn({"global_batch_size": 176, "micro_batch_size": 22}, training["calibration"]["candidate_batch_pairs"])

    def test_a40_profile50_training_calibration_selection_feeds_promotion(self) -> None:
        import csv
        import json

        from multilingual_megatron.experiments.throughput.run_a40_ab_ladder_pipeline import (
            SOURCE_STAGE,
            _write_profile_calibration_selection,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "profile"
            row_root = root / "a40_ab_ladder_realdata_calibrated_profile_50" / "thesis_dense" / "thesis_b" / "g2" / "b_e1_dense_g2_profile50"
            run_id = "thesis_dense_scale_thesis_b_g2_b_e1_dense_g2_profile50"
            (row_root / "runs" / run_id).mkdir(parents=True)
            (row_root / "probe_result.json").write_text(
                json.dumps(
                    {
                        "row_root": str(row_root),
                        "run_id": run_id,
                        "family": "thesis_dense",
                        "scale_label": "thesis_b",
                        "variant_label": "b_e1_dense_g2_profile50",
                        "num_experts": 1,
                        "num_gpus": 2,
                        "dp": 2,
                        "status": "ok",
                    }
                ),
                encoding="utf-8",
            )
            (row_root / "runs" / run_id / "training_calibration.json").write_text(
                json.dumps(
                    {
                        "selected_candidate": {
                            "status": "selectable",
                            "global_batch_size": 176,
                            "micro_batch_size": 22,
                            "mean_mfu_pct_of_peak": 36.0,
                            "max_reserved_gb": 39.5,
                            "selection_rationale": "largest_stable",
                        }
                    }
                ),
                encoding="utf-8",
            )

            selection_path = _write_profile_calibration_selection(root)
            with selection_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["stage"], SOURCE_STAGE)
        self.assertEqual(rows[0]["batch_autotune_group"], "b_e1_dense_g2_auto")
        self.assertEqual(rows[0]["selected_variant_label"], "b_e1_dense_g2_auto_gbs176_mbs22_batch")
        self.assertEqual(rows[0]["selected_status"], "selectable")
        self.assertEqual(rows[0]["selected_gradient_accumulation"], "4")

    def test_a40_profile50_strict_selection_requires_all_expected_rows(self) -> None:
        import json
        from types import SimpleNamespace

        from multilingual_megatron.experiments.throughput.run_a40_ab_ladder_pipeline import (
            _write_profile_calibration_selection,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "profile"
            row_root = root / "a40_ab_ladder_realdata_calibrated_profile_50" / "thesis_dense" / "thesis_a" / "g1" / "a_e1_dense_g1_profile50"
            run_id = "thesis_dense_scale_thesis_a_g1_a_e1_dense_g1_profile50"
            (row_root / "runs" / run_id).mkdir(parents=True)
            (row_root / "probe_result.json").write_text(
                json.dumps(
                    {
                        "row_root": str(row_root),
                        "run_id": run_id,
                        "family": "thesis_dense",
                        "scale_label": "thesis_a",
                        "variant_label": "a_e1_dense_g1_profile50",
                        "num_experts": 1,
                        "num_gpus": 1,
                        "dp": 1,
                        "status": "ok",
                    }
                ),
                encoding="utf-8",
            )
            (row_root / "runs" / run_id / "training_calibration.json").write_text(
                json.dumps(
                    {
                        "selected_candidate": {
                            "status": "ok",
                            "global_batch_size": 128,
                            "micro_batch_size": 32,
                            "mean_mfu_pct_of_peak": 32.0,
                            "max_reserved_gb": 33.0,
                        }
                    }
                ),
                encoding="utf-8",
            )
            expected_rows = [
                SimpleNamespace(
                    family="thesis_dense",
                    scale_label="thesis_a",
                    variant_label="a_e1_dense_g1_profile50",
                    data_parallel=1,
                    nsys_profile=False,
                ),
                SimpleNamespace(
                    family="thesis_switch_moe",
                    scale_label="thesis_a",
                    variant_label="a_e4_ep1_g1_profile50",
                    data_parallel=1,
                    nsys_profile=False,
                ),
            ]

            with self.assertRaisesRegex(SystemExit, "missing profile result rows"):
                _write_profile_calibration_selection(root, expected_rows=expected_rows, strict=True)

    def test_a40_profile50_strict_selection_requires_valid_nsys_status(self) -> None:
        import json
        from types import SimpleNamespace

        from multilingual_megatron.experiments.throughput.run_a40_ab_ladder_pipeline import (
            _write_profile_calibration_selection,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "profile"
            row_root = root / "a40_ab_ladder_realdata_calibrated_profile_50" / "thesis_dense" / "thesis_a" / "g1" / "a_e1_dense_g1_profile50"
            run_id = "thesis_dense_scale_thesis_a_g1_a_e1_dense_g1_profile50"
            nsys_dir = row_root / "analysis" / "nsys"
            (row_root / "runs" / run_id).mkdir(parents=True)
            nsys_dir.mkdir(parents=True)
            (row_root / "nsys").mkdir()
            (row_root / "nsys" / "profile.nsys-rep").write_text("placeholder", encoding="utf-8")
            (nsys_dir / "phase_summary.json").write_text(json.dumps({"phases": [{"phase": "te_gemm"}]}), encoding="utf-8")
            (row_root / "probe_result.json").write_text(
                json.dumps(
                    {
                        "row_root": str(row_root),
                        "run_id": run_id,
                        "family": "thesis_dense",
                        "scale_label": "thesis_a",
                        "variant_label": "a_e1_dense_g1_profile50",
                        "num_experts": 1,
                        "num_gpus": 1,
                        "dp": 1,
                        "status": "ok",
                        "nsys_status": "failed",
                        "nsys_report_path": str(row_root / "nsys" / "profile.nsys-rep"),
                        "nsys_summary_dir": str(nsys_dir),
                    }
                ),
                encoding="utf-8",
            )
            (row_root / "runs" / run_id / "training_calibration.json").write_text(
                json.dumps(
                    {
                        "selected_candidate": {
                            "status": "ok",
                            "global_batch_size": 128,
                            "micro_batch_size": 32,
                            "mean_mfu_pct_of_peak": 32.0,
                            "max_reserved_gb": 33.0,
                        }
                    }
                ),
                encoding="utf-8",
            )
            expected_rows = [
                SimpleNamespace(
                    family="thesis_dense",
                    scale_label="thesis_a",
                    variant_label="a_e1_dense_g1_profile50",
                    data_parallel=1,
                    nsys_profile=True,
                ),
            ]

            with self.assertRaisesRegex(SystemExit, "missing valid Nsight profiler evidence"):
                _write_profile_calibration_selection(root, expected_rows=expected_rows, strict=True)


if __name__ == "__main__":
    unittest.main()
