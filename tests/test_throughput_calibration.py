from __future__ import annotations

import csv
import os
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


class ThroughputCalibrationTest(unittest.TestCase):
    def test_training_metrics_parse_inline_tflops_and_chain_gpu_csv(self) -> None:
        from multilingual_megatron.pipeline.stages.training.metrics import parse_training_log_metrics

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_path = root / "chain_train.run_a.123.slurm.log"
            log_path.write_text(
                "\n".join(
                    [
                        "iteration 1/ 2 | consumed samples: 4 | elapsed time per iteration (ms): 1000.0 | "
                        "throughput per GPU (TFLOP/s/GPU): 12.0 | global batch size: 4 | "
                        "lm loss: 3.0E+00 | grad norm: 0.5 | number of skipped iterations: 0 | "
                        "number of nan iterations: 0 |",
                        "mem-max-allocated-gigabytes: 3.5 | mem-max-reserved-gigabytes: 4.5",
                        "iteration 2/ 2 | consumed samples: 8 | elapsed time per iteration (ms): 2000.0 | "
                        "throughput per GPU (TFLOP/s/GPU): 24.0 | global batch size: 4 | "
                        "lm loss: 2.5E+00 | grad norm: 0.4 | number of skipped iterations: 0 | "
                        "number of nan iterations: 0 |",
                        "[moe_token_drop] iteration: 2 | dropped_assignment_rate: 0.000000 | "
                        "tokens_with_zero_kept_experts: 0 | routed_tokens: 8192",
                    ]
                ),
                encoding="utf-8",
            )
            (root / "chain_train.run_a.123.gpu.csv").write_text(
                "\n".join(
                    [
                        "timestamp,index,uuid,utilization_gpu_pct,memory_used_mib,memory_total_mib,power_draw_w",
                        "2026/06/03 14:00:01.000,0,GPU-a,50,1024,4096,120.0",
                        "2026/06/03 14:00:02.000,0,GPU-a,75,2048,4096,180.0",
                    ]
                ),
                encoding="utf-8",
            )

            metrics = parse_training_log_metrics(
                log_path,
                seq_length=2048,
                warmup_iters=0,
                peak_tflops_per_gpu=989.5,
            )

        self.assertEqual(metrics["steps_counted"], 2)
        self.assertEqual(metrics["median_step_ms"], 1500.0)
        self.assertEqual(metrics["p90_step_ms"], 1900.0)
        self.assertEqual(metrics["p99_step_ms"], 1990.0)
        self.assertEqual(metrics["step_time_cv_pct"], 33.333)
        self.assertEqual(metrics["p99_over_median_step_time"], 1.326667)
        self.assertEqual(metrics["mean_model_tflops_per_gpu"], 18.0)
        self.assertEqual(metrics["max_reserved_gb"], 4.5)
        self.assertEqual(metrics["max_vram_used_pct"], 50.0)
        self.assertEqual(metrics["drop_metric_lines"], 1)
        self.assertEqual(metrics["max_dropped_assignment_rate"], 0.0)
        self.assertEqual(metrics["max_tokens_with_zero_kept_experts"], 0.0)
        self.assertEqual(metrics["last_iteration"], 2)
        self.assertEqual(metrics["reported_total_iterations"], 2)
        self.assertEqual(metrics["last_consumed_samples"], 8)
        self.assertEqual(metrics["observed_tokens"], 16_384)
        self.assertTrue(metrics["finite_loss_and_gradients"])
        self.assertEqual(metrics["max_skipped_iterations"], 0)
        self.assertEqual(metrics["max_nan_iterations"], 0)

    def test_training_metrics_can_use_final_window(self) -> None:
        from multilingual_megatron.pipeline.stages.training.metrics import parse_training_log_metrics

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "train.slurm.log"
            log_path.write_text(
                "\n".join(
                    [
                        "iteration 1/ 4 | elapsed time per iteration (ms): 4000.0 | throughput per GPU (TFLOP/s/GPU): 10.0 | global batch size: 4",
                        "iteration 2/ 4 | elapsed time per iteration (ms): 3000.0 | throughput per GPU (TFLOP/s/GPU): 20.0 | global batch size: 4",
                        "iteration 3/ 4 | elapsed time per iteration (ms): 1000.0 | throughput per GPU (TFLOP/s/GPU): 30.0 | global batch size: 4",
                        "iteration 4/ 4 | elapsed time per iteration (ms): 1000.0 | throughput per GPU (TFLOP/s/GPU): 30.0 | global batch size: 4",
                    ]
                ),
                encoding="utf-8",
            )

            metrics = parse_training_log_metrics(
                log_path,
                seq_length=2048,
                warmup_iters=0,
                peak_tflops_per_gpu=100.0,
                window_size=2,
            )

        self.assertEqual(metrics["steps_counted"], 2)
        self.assertEqual(metrics["median_step_ms"], 1000.0)
        self.assertEqual(metrics["step_time_cv_pct"], 0.0)
        self.assertEqual(metrics["mean_mfu_pct_of_peak"], 30.0)

    def test_training_metrics_can_use_controller_gpu_csv(self) -> None:
        from multilingual_megatron.pipeline.stages.training.metrics import parse_training_log_metrics

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_path = root / "worker.train.slurm.log"
            log_path.write_text(
                "iteration 1/ 1 | elapsed time per iteration (ms): 1000.0 | "
                "throughput per GPU (TFLOP/s/GPU): 25.0 | global batch size: 4\n",
                encoding="utf-8",
            )
            controller_csv = root / "controller.gpu.csv"
            controller_csv.write_text(
                "\n".join(
                    [
                        "timestamp,index,uuid,utilization_gpu_pct,memory_used_mib,memory_total_mib,power_draw_w",
                        "2026/07/23 08:00:00.000,0,GPU-a,80,32768,81920,450.0",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"PROOF_GPU_MONITOR_CSV": str(controller_csv)}):
                metrics = parse_training_log_metrics(
                    log_path,
                    seq_length=2048,
                    warmup_iters=0,
                    peak_tflops_per_gpu=100.0,
                )

        self.assertEqual(metrics["gpu_monitor_csv"], str(controller_csv))
        self.assertEqual(metrics["max_vram_used_pct"], 40.0)

    def test_batch_autotune_selection_prefers_largest_near_best_mbs(self) -> None:
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import (
            _write_batch_autotune_selection,
        )

        base = {
            "stage": "h100_batch_autotune",
            "family": "scaling_switch_moe",
            "scale_label": "scaling_b",
            "batch_autotune_group": "b_e4_ep1_auto",
            "batch_autotune_kind": "fixed_gbs",
            "batch_autotune_target_mfu_pct": "35.0",
            "batch_autotune_promotion_mfu_pct": "35.0",
            "batch_autotune_max_reserved_gb": "80.0",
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
                "promotion_mfu_pct_of_peak": "24.0",
                "max_reserved_gb": "10.0",
            },
            base
            | {
                "variant_label": "mbs16",
                "micro_batch_size": "16",
                "median_tokens_per_second": "99.0",
                "promotion_mfu_pct_of_peak": "23.0",
                "max_reserved_gb": "30.0",
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            _write_batch_autotune_selection(output_dir, rows)
            with (output_dir / "batch_autotune_selection.csv").open(newline="", encoding="utf-8") as handle:
                selected = list(csv.DictReader(handle))

        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["selected_variant_label"], "mbs16")
        self.assertEqual(selected[0]["selected_micro_batch_size"], "16")

    def test_scaling_runner_rejects_invalid_batch_shape(self) -> None:
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix = {
            "defaults": {},
            "stages": {
                "invalid_batch": {
                    "families": ["scaling_switch_moe"],
                    "scales": ["scaling_b"],
                    "gpus": [2],
                    "variants": [
                        {
                            "label": "bad_gbs",
                            "family": "scaling_switch_moe",
                            "scale": "scaling_b",
                            "gpus": [2],
                            "global_batch_size": 130,
                            "micro_batch_size": 16,
                            "overrides": ["model.num_moe_experts=32"],
                            "parallelism": {"tp": 1, "pp": 1, "cp": 1, "ep": 2, "etp": 1},
                        }
                    ],
                }
            },
        }

        with self.assertRaisesRegex(SystemExit, "global_batch_size=130"):
            _build_rows(matrix, "invalid_batch", max_gpus=2)

    def test_scaling_runner_allows_variant_gpu_layout_override(self) -> None:
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows

        matrix = {
            "defaults": {"max_gpus_per_node": 4},
            "stages": {
                "layout_probe": {
                    "families": ["scaling_switch_moe"],
                    "scales": ["scaling_b"],
                    "gpus": [4],
                    "variants": [
                        {
                            "label": "two_per_node",
                            "family": "scaling_switch_moe",
                            "scale": "scaling_b",
                            "gpus": [4],
                            "max_gpus_per_node": 2,
                            "global_batch_size": 128,
                            "micro_batch_size": 16,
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

    def test_slurm_gres_count_is_replaced_by_row_gpu_count(self) -> None:
        from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _gres_with_count

        self.assertEqual(_gres_with_count("gpu:h100:4", 1), "gpu:h100:1")
        self.assertEqual(_gres_with_count("gpu:h100:4", 2), "gpu:h100:2")
        self.assertEqual(_gres_with_count("gpu:h100", 2), "gpu:h100:2")
        self.assertEqual(_gres_with_count("gpu", 1), "gpu:1")
        self.assertEqual(_gres_with_count("none", 1), "none")


if __name__ == "__main__":
    unittest.main()
