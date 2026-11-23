from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class Qwen3CalibrationAccountingTest(unittest.TestCase):
    def test_completed_eight_gpu_rows_are_metered_and_capped(self) -> None:
        from multilingual_megatron.experiments.studies.qwen3.calibration_accounting import build_budget_receipt
        from multilingual_megatron.experiments.studies.qwen3.calibration_accounting import parse_sacct_rows
        from multilingual_megatron.experiments.studies.qwen3.production import load_contract

        contract = load_contract(
            ROOT / "configs/stage2/qwen3_l33/production_merlin_phase2_2node_69b_v1.json"
        )
        rows = parse_sacct_rows(
            "2444001|qwen3-prod-startup16|COMPLETED|0:0|180|cpu=256,gres/gpu=8,mem=1T\n"
            "2444002|qwen3-prod-throughput512-a|COMPLETED|0:0|1200|cpu=256,gres/gpu=8,mem=1T\n",
            expected_job_ids=["2444001", "2444002"],
            expected_gpus=8,
        )
        receipt = build_budget_receipt(contract, rows)
        self.assertEqual(receipt["status"], "within_cap")
        self.assertAlmostEqual(receipt["allocated_h100_gpu_hours"], 3.066666666666667)
        self.assertGreater(receipt["remaining_h100_gpu_hours"], 44.0)

    def test_noncompleted_or_wrong_gpu_rows_fail_closed(self) -> None:
        from multilingual_megatron.experiments.studies.qwen3.calibration_accounting import Qwen3CalibrationAccountingError
        from multilingual_megatron.experiments.studies.qwen3.calibration_accounting import parse_sacct_rows

        with self.assertRaises(Qwen3CalibrationAccountingError):
            parse_sacct_rows(
                "2444003|qwen3-prod-lr150|RUNNING|0:0|1|cpu=256,gres/gpu=8\n",
                expected_job_ids=["2444003"],
                expected_gpus=8,
            )
        with self.assertRaises(Qwen3CalibrationAccountingError):
            parse_sacct_rows(
                "2444004|qwen3-prod-lr150|COMPLETED|0:0|1|cpu=256,gres/gpu=4\n",
                expected_job_ids=["2444004"],
                expected_gpus=8,
            )

    def test_terminal_failed_attempt_can_be_explicitly_charged(self) -> None:
        from multilingual_megatron.experiments.studies.qwen3.calibration_accounting import parse_sacct_rows

        rows = parse_sacct_rows(
            "2444005|qwen3-prod-checkpoint-resume|FAILED|1:0|180|cpu=256,gres/gpu=8,mem=1T\n",
            expected_job_ids=["2444005"],
            expected_gpus=8,
            charge_terminal_failures=True,
        )
        self.assertEqual(rows[0]["allocated_h100_gpu_hours"], 0.4)
        self.assertTrue(rows[0]["charged_failed_attempt"])


if __name__ == "__main__":
    unittest.main()
