from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class Qwen3500hTrajectoryTest(unittest.TestCase):
    def test_500h_plan_is_derated_and_has_exact_quarters(self) -> None:
        from multilingual_megatron.experiments.studies.qwen3.budget_trajectory import OverheadModel
        from multilingual_megatron.experiments.studies.qwen3.budget_trajectory import derive_trajectory
        from multilingual_megatron.experiments.studies.qwen3.production import THROUGHPUT_GATE_SCHEMA
        from multilingual_megatron.experiments.studies.qwen3.production import load_contract
        from multilingual_megatron.experiments.studies.qwen3.production import payload_sha256

        contract = load_contract(
            ROOT / "configs/stage2/qwen3_l33/production_merlin_phase2_2node_69b_v1.json"
        )
        with tempfile.TemporaryDirectory() as temporary:
            gate_path = Path(temporary) / "throughput_gate.json"
            gate = {
                "schema": THROUGHPUT_GATE_SCHEMA,
                "status": "passed",
                "run_id": contract.run_id,
                "contract_sha256": contract.digest,
                "confirmed_tokens_per_second": 130_000.0,
            }
            gate["receipt_payload_sha256"] = payload_sha256(gate)
            gate_path.write_text(json.dumps(gate), encoding="utf-8")
            plan = derive_trajectory(
                contract,
                throughput_gate_path=gate_path,
                overhead=OverheadModel(
                    initial_allocation_gpu_seconds=4_800.0,
                    resume_allocation_gpu_seconds=2_400.0,
                    full_checkpoint_gpu_seconds=1_200.0,
                    segment_wall_seconds=43_200.0,
                ),
            )

        trajectory = plan["trajectory"]
        final_step = trajectory["final_step"]
        self.assertLess(final_step, contract.payload["token_contract"]["final_step"])
        self.assertEqual(final_step % 20, 0)
        self.assertEqual(trajectory["wsd_cooldown_iters"], final_step // 5)
        self.assertEqual(
            trajectory["immutable_checkpoint_steps"]["50_percent"], final_step // 2
        )
        self.assertEqual(trajectory["segment_end_steps"][-1], final_step)
        self.assertLessEqual(plan["forecast"]["maximum_segment_steps"], 7_000)
        self.assertLessEqual(
            plan["forecast"]["maximum_segment_productive_wall_seconds"], 43_200.0
        )
        self.assertLessEqual(plan["forecast"]["allocated_h100_gpu_hours"], 500.0)
        self.assertFalse(plan["reference_69_182b"]["fits_500_h100_gpu_hours"])


if __name__ == "__main__":
    unittest.main()
