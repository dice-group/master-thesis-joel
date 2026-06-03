from __future__ import annotations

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
        self.assertEqual(rows[0]["mean_model_tflops_per_gpu"], 18.0)
        self.assertEqual(rows[0]["mean_mfu_pct_of_peak"], 12.02)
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


if __name__ == "__main__":
    unittest.main()
