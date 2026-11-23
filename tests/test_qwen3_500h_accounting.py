from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class Qwen3500hAccountingTest(unittest.TestCase):
    def test_completed_and_charged_failed_rows_are_accounted_separately(self) -> None:
        from multilingual_megatron.experiments.studies.qwen3.budget_accounting import parse_sacct_rows

        rows = parse_sacct_rows(
            "2454715|qwen3-500h-segment_0000000_0007000|COMPLETED|0:0|1800|cpu=256,gres/gpu=8,mem=1T\n"
            "2456315|qwen3-500h-segment_0021000_0024060|FAILED|1:0|31|cpu=256,gres/gpu=8,mem=1T\n",
            expected_job_ids=["2454715", "2456315"],
            expected_gpus=8,
            charge_terminal_failures=True,
        )
        self.assertFalse(rows[0]["charged_failed_attempt"])
        self.assertTrue(rows[1]["charged_failed_attempt"])
        self.assertEqual(rows[0]["allocated_h100_gpu_seconds"], 14_400.0)
        self.assertEqual(rows[1]["allocated_h100_gpu_seconds"], 248.0)

    def test_running_and_wrong_shape_rows_fail_closed(self) -> None:
        from multilingual_megatron.experiments.studies.qwen3.budget_accounting import Qwen3500hAccountingError
        from multilingual_megatron.experiments.studies.qwen3.budget_accounting import parse_sacct_rows

        with self.assertRaises(Qwen3500hAccountingError):
            parse_sacct_rows(
                "2456319|qwen3-500h-segment_0021000_0024060|RUNNING|0:0|1|cpu=256,gres/gpu=8\n",
                expected_job_ids=["2456319"],
                expected_gpus=8,
                charge_terminal_failures=True,
            )
        with self.assertRaises(Qwen3500hAccountingError):
            parse_sacct_rows(
                "2454715|qwen3-500h-segment_0000000_0007000|COMPLETED|0:0|1|cpu=256,gres/gpu=4\n",
                expected_job_ids=["2454715"],
                expected_gpus=8,
                charge_terminal_failures=False,
            )


if __name__ == "__main__":
    unittest.main()
