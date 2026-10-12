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
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.pipeline_config = Path(temporary.name) / "pipeline.json"
        self.pipeline_config.write_text(
            json.dumps({"defaults": {}, "profiles": {"fixture": {}}}),
            encoding="utf-8",
        )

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
            "family": "scaling_switch_moe",
            "scale_label": "scaling_b",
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
                    "families": ["scaling_switch_moe"],
                    "scales": ["scaling_b"],
                    "gpus": [1, 2],
                    "train_iters": 20,
                    "warmup_iters": 4,
                    "global_batch_size": 128,
                    "micro_batch_size": 1,
                    "batch_autotune": {
                        "enabled": True,
                        "candidate_micro_batch_sizes_by_scale": {"scaling_b": [2, 4, 8]},
                    },
                    "variants": [
                        {
                            "label": "e4_g1_auto",
                            "family": "scaling_switch_moe",
                            "scale": "scaling_b",
                            "gpus": [1],
                            "global_batch_size": 128,
                            "overrides": ["model.num_moe_experts=4"],
                            "parallelism": {"tp": 1, "pp": 1, "cp": 1, "ep": 1, "etp": 1},
                        },
                        {
                            "label": "e16_g2_auto",
                            "family": "scaling_switch_moe",
                            "scale": "scaling_b",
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
                    "family": "scaling_switch_moe",
                    "scale_label": "scaling_b",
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
                    "family": "scaling_switch_moe",
                    "scale_label": "scaling_b",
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
                    "family": "scaling_switch_moe",
                    "scale_label": "scaling_b",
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
                    "families": ["scaling_switch_moe"],
                    "scales": ["scaling_b"],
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
                        "candidate_micro_batch_sizes_by_scale": {"scaling_b": [2, 4, 8]},
                    },
                    "variants": [
                        {
                            "label": "e4_g1_auto",
                            "family": "scaling_switch_moe",
                            "scale": "scaling_b",
                            "gpus": [1],
                            "global_batch_size": 128,
                            "overrides": ["model.num_moe_experts=4"],
                            "parallelism": {"tp": 1, "pp": 1, "cp": 1, "ep": 1, "etp": 1},
                        },
                        {
                            "label": "e16_g2_auto",
                            "family": "scaling_switch_moe",
                            "scale": "scaling_b",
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
                    config_path=self.pipeline_config,
                    base_profile_name="fixture",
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
                    "families": ["scaling_switch_moe"],
                    "scales": ["scaling_b"],
                    "gpus": [1],
                    "global_batch_size": 128,
                    "micro_batch_size": 1,
                    "batch_autotune": {
                        "enabled": True,
                        "candidate_micro_batch_sizes_by_scale": {"scaling_b": [4, 8]},
                    },
                    "variants": [
                        {
                            "label": "e1_g1_auto",
                            "family": "scaling_switch_moe",
                            "scale": "scaling_b",
                            "gpus": [1],
                            "overrides": ["model.num_moe_experts=1"],
                        },
                        {
                            "label": "e4_g1_auto",
                            "family": "scaling_switch_moe",
                            "scale": "scaling_b",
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
                "family": "scaling_switch_moe",
                "scale_label": "scaling_b",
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
                "family": "scaling_switch_moe",
                "scale_label": "scaling_b",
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
                    "families": ["scaling_switch_moe"],
                    "scales": ["scaling_b"],
                    "gpus": [4],
                    "variants": [
                        {
                            "label": "e32_ep4_two_per_node",
                            "family": "scaling_switch_moe",
                            "scale": "scaling_b",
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
                    "families": ["scaling_switch_moe"],
                    "scales": ["scaling_b"],
                    "gpus": [6],
                    "variants": [
                        {
                            "label": "edp3_instances2",
                            "family": "scaling_switch_moe",
                            "scale": "scaling_b",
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
                    "families": ["scaling_switch_moe"],
                    "scales": ["scaling_b"],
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
                            "family": "scaling_switch_moe",
                            "scale": "scaling_b",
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
                config_path=self.pipeline_config,
                base_profile_name="fixture",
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
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows, _run_pipeline

        matrix = {
            "defaults": {"launch": {"nsys_profile": True, "nsys_bin": ""}},
            "stages": {
                "profile": {
                    "families": ["scaling_dense"],
                    "scales": ["scaling_a"],
                    "gpus": [1],
                }
            },
        }
        row = _build_rows(matrix, "profile", max_gpus=1)[0]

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


if __name__ == "__main__":
    unittest.main()
