from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class Qwen3500hProductionTest(unittest.TestCase):
    def test_materialized_contract_keeps_the_calibrated_segment_sequence(self) -> None:
        from multilingual_megatron.experiments.studies.qwen3.budget_production import RECOVERY_GATE_SCHEMA
        from multilingual_megatron.experiments.studies.qwen3.budget_production import materialize_contract
        from multilingual_megatron.experiments.studies.qwen3.budget_production import load_contract
        from multilingual_megatron.experiments.studies.qwen3.budget_production import write_next_segment_spec
        from multilingual_megatron.experiments.studies.qwen3.budget_trajectory import OverheadModel
        from multilingual_megatron.experiments.studies.qwen3.budget_trajectory import derive_trajectory
        from multilingual_megatron.experiments.studies.qwen3.budget_overhead import SCHEMA as OVERHEAD_SCHEMA
        from multilingual_megatron.experiments.studies.qwen3.calibration_accounting import SCHEMA as BUDGET_SCHEMA
        from multilingual_megatron.experiments.studies.qwen3.production import LR_RECEIPT_SCHEMA
        from multilingual_megatron.experiments.studies.qwen3.production import THROUGHPUT_GATE_SCHEMA
        from multilingual_megatron.experiments.studies.qwen3.production import load_contract as load_calibration_contract
        from multilingual_megatron.experiments.studies.qwen3.production import payload_sha256
        from multilingual_megatron.experiments.studies.qwen3.production import sha256_file

        source = load_calibration_contract(
            ROOT / "configs/stage2/qwen3_l33/production_merlin_phase2_2node_69b_v1.json"
        )
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as temporary:
            root = Path(temporary)
            gate_path = root / "throughput_gate.json"
            gate = {
                "schema": THROUGHPUT_GATE_SCHEMA,
                "status": "passed",
                "run_id": source.run_id,
                "contract_sha256": source.digest,
                "confirmed_tokens_per_second": 130_000.0,
            }
            gate["receipt_payload_sha256"] = payload_sha256(gate)
            gate_path.write_text(json.dumps(gate), encoding="utf-8")
            overhead_path = root / "overhead.json"
            overhead = {
                "schema": OVERHEAD_SCHEMA,
                "status": "measured_conservative",
                "run_id": source.run_id,
                "contract_sha256": source.digest,
                "selected_for_trajectory": {
                    "initial_allocation_gpu_seconds": 4_800.0,
                    "resume_allocation_gpu_seconds": 2_400.0,
                    "full_checkpoint_gpu_seconds": 1_200.0,
                },
            }
            overhead["receipt_payload_sha256"] = payload_sha256(overhead)
            overhead_path.write_text(json.dumps(overhead), encoding="utf-8")
            trajectory = derive_trajectory(
                source,
                throughput_gate_path=gate_path,
                overhead=OverheadModel(
                    initial_allocation_gpu_seconds=4_800.0,
                    resume_allocation_gpu_seconds=2_400.0,
                    full_checkpoint_gpu_seconds=1_200.0,
                    segment_wall_seconds=21_600.0,
                ),
                overhead_receipt_path=overhead_path,
            )
            trajectory_path = root / "trajectory.json"
            trajectory_path.write_text(json.dumps(trajectory), encoding="utf-8")

            selection = {
                "schema": LR_RECEIPT_SCHEMA,
                "status": "selected",
                "run_id": source.run_id,
                "contract_sha256": source.digest,
                "selected_peak_lr": 0.0002,
                "candidates": [
                    {"peak_lr": 0.00015},
                    {"peak_lr": 0.0002},
                    {"peak_lr": 0.0003},
                ],
            }
            selection["receipt_payload_sha256"] = payload_sha256(selection)
            selection_path = root / "selection.json"
            selection_path.write_text(json.dumps(selection), encoding="utf-8")

            budget = {
                "schema": BUDGET_SCHEMA,
                "status": "within_cap",
                "run_id": source.run_id,
                "contract_sha256": source.digest,
                "allocated_h100_gpu_hours": 30.0,
                "jobs": [
                    {
                        "job_name": name,
                        "state": "COMPLETED",
                        "exit_code": "0:0",
                        "allocated_h100_gpus": 8,
                    }
                    for name in (
                        "qwen3-prod-startup16",
                        "qwen3-prod-throughput512-a",
                        "qwen3-prod-throughput512-b",
                        "qwen3-prod-lr150",
                        "qwen3-prod-lr200",
                        "qwen3-prod-lr300",
                        "qwen3-prod-checkpoint-save",
                        "qwen3-prod-checkpoint-resume",
                        "qwen3-prod-byte-eval",
                        "qwen3-prod-byte-eval",
                        "qwen3-prod-byte-eval",
                    )
                ]
                + [
                    {
                        "job_id": "2444012",
                        "job_name": "qwen3-prod-checkpoint-resume",
                        "state": "FAILED",
                        "exit_code": "1:0",
                        "allocated_h100_gpus": 8,
                        "charged_failed_attempt": True,
                    }
                ],
                "charged_failed_attempts": [
                    {
                        "job_id": "2444012",
                        "job_name": "qwen3-prod-checkpoint-resume",
                        "state": "FAILED",
                        "exit_code": "1:0",
                    }
                ],
            }
            budget["receipt_payload_sha256"] = payload_sha256(budget)
            budget_path = root / "budget.json"
            budget_path.write_text(json.dumps(budget), encoding="utf-8")

            recovery_artifacts = {}
            for name in (
                "checkpoint_save_health",
                "checkpoint_save_audit",
                "checkpoint_resume_health",
                "checkpoint_resume_audit",
                "requested_resume_audit",
            ):
                artifact = root / f"{name}.json"
                artifact.write_text("{}\n", encoding="utf-8")
                recovery_artifacts[name] = {"path": str(artifact), "sha256": sha256_file(artifact)}
            recovery = {
                "schema": RECOVERY_GATE_SCHEMA,
                "status": "passed",
                "run_id": source.run_id,
                "source_calibration_contract_sha256": source.digest,
                "recovery_boundary": {"save_step": 64, "resume_start_step": 64, "resume_end_step": 80},
                "artifacts": recovery_artifacts,
            }
            recovery["receipt_payload_sha256"] = payload_sha256(recovery)
            recovery_path = root / "recovery.json"
            recovery_path.write_text(json.dumps(recovery), encoding="utf-8")

            contract_path = root / "qwen_500h_contract.json"
            materialize_contract(
                source_contract_path=source.path,
                trajectory_path=trajectory_path,
                lr_selection_path=selection_path,
                calibration_budget_path=budget_path,
                recovery_gate_path=recovery_path,
                output_root=root / "run",
                checkpoint_root=root / "run" / "checkpoints",
                output_contract=contract_path,
            )
            contract = load_contract(contract_path)
            spec_path = root / "first_segment.json"
            write_next_segment_spec(contract, spec_path)
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            plan = subprocess.run(
                [
                    str(ROOT / "scripts/slurm/submit_qwen3_merlin_phase2_2node_500h.sh"),
                    "plan",
                    "--contract",
                    str(contract_path),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

        self.assertEqual(spec["start_step"], 0)
        self.assertLessEqual(spec["end_step"], 7_000)
        self.assertEqual(
            spec["end_step"], contract.payload["checkpoints"]["segment_end_steps"][0]
        )
        self.assertIn('"target_h100_gpu_hours": 500.0', plan.stdout)


if __name__ == "__main__":
    unittest.main()
