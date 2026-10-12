from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from multilingual_megatron.experiments.scaling.stage1_training.c_v1.performance_report import CPerformanceReportError
from multilingual_megatron.experiments.scaling.stage1_training.c_v1.performance_report import build_report


class CPerformanceReportTests(unittest.TestCase):
    def _write_fixture(
        self, root: Path, *, graph: bool = True, complete: bool = True
    ) -> Path:
        log = root / "train.log"
        completed_line = (
            "iteration 512/512 | lm loss: 4.1 | number of skipped iterations: 0 | "
            "number of nan iterations: 0 |\n"
            if complete
            else ""
        )
        log.write_text(
            "iteration 1 | lm loss: 4.2 | number of skipped iterations: 0 | "
            "number of nan iterations: 0 |\n"
            "[moe_token_drop] iteration 1 | dropped_assignment_rate: 0.000000 | "
            "tokens_with_zero_kept_experts: 0\n"
            + completed_line,
            encoding="utf-8",
        )
        csv_path = root / "all_probe_results.csv"
        fields = [
            "status", "scale_label", "variant_label", "num_experts",
            "global_batch_size", "micro_batch_size", "num_gpus",
            "token_budget_tokens", "warmup_iters", "throughput_window_size",
            "steps_counted", "max_vram_used_pct", "max_reserved_gb", "log_path",
            "median_tokens_per_second", "mean_tokens_per_second",
            "mean_mfu_pct_of_peak", "megatron_mfu_pct_of_peak", "dp",
        ]
        layouts = {1: (16, 1), 4: (32, 1), 16: (16, 1), 32: (8, 2)}
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for experts, (mbs, gpus) in layouts.items():
                writer.writerow(
                    {
                        "status": "ok",
                        "scale_label": "scaling_c",
                        "variant_label": (
                            f"c_e{experts}_te_attn_graph" if graph else f"c_e{experts}"
                        ),
                        "num_experts": experts,
                        "global_batch_size": 128,
                        "micro_batch_size": mbs,
                        "num_gpus": gpus,
                        "token_budget_tokens": 134217728,
                        "warmup_iters": 64,
                        "throughput_window_size": 32,
                        "steps_counted": 32,
                        "max_vram_used_pct": 70,
                        "max_reserved_gb": 70,
                        "log_path": str(log),
                        "median_tokens_per_second": 100000,
                        "mean_tokens_per_second": 100000,
                        "mean_mfu_pct_of_peak": 20,
                        "megatron_mfu_pct_of_peak": 20,
                        "dp": 1,
                    }
                )
        return csv_path

    def test_build_report_seals_all_selected_graph_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            csv_path = self._write_fixture(Path(directory))
            report = build_report(input_csvs=[csv_path], global_batch_size=128)
        self.assertEqual(report["status"], "complete")
        self.assertEqual([row["experts"] for row in report["rows"]], [1, 4, 16, 32])
        self.assertEqual(report["rows"][-1]["GA"], 16)
        self.assertTrue(report["payload_sha256"])

    def test_build_report_rejects_non_graph_execution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            csv_path = self._write_fixture(Path(directory), graph=False)
            with self.assertRaises(CPerformanceReportError):
                build_report(input_csvs=[csv_path], global_batch_size=128)

    def test_build_report_rejects_a_partial_probe(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            csv_path = self._write_fixture(Path(directory), complete=False)
            with self.assertRaises(CPerformanceReportError):
                build_report(input_csvs=[csv_path], global_batch_size=128)


if __name__ == "__main__":
    unittest.main()
