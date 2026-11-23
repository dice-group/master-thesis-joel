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


class Qwen3500hOverheadTest(unittest.TestCase):
    def test_measured_save_resume_receipt_separates_checkpoint_cost(self) -> None:
        from multilingual_megatron.experiments.studies.qwen3.budget_overhead import build_overhead_receipt
        from multilingual_megatron.experiments.studies.qwen3.budget_overhead import gate_timing
        from multilingual_megatron.experiments.studies.qwen3.budget_overhead import parse_sacct_job
        from multilingual_megatron.experiments.studies.qwen3.production import TRAINING_HEALTH_SCHEMA
        from multilingual_megatron.experiments.studies.qwen3.production import load_contract
        from multilingual_megatron.experiments.studies.qwen3.production import payload_sha256
        from multilingual_megatron.experiments.studies.qwen3.production import sha256_file

        contract = load_contract(
            ROOT / "configs/stage2/qwen3_l33/production_merlin_phase2_2node_69b_v1.json"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def make_gate(
                *,
                phase: str,
                start: int,
                end: int,
                checkpoint_ms: float,
            ) -> tuple[Path, Path]:
                log = root / f"{phase}.out"
                lines = [
                    f" [2026-08-16 00:00:00] iteration {step:8d}/{end:8d} | elapsed time per iteration (ms): 1000.0"
                    for step in range(start + 1, end + 1)
                ]
                lines.extend(
                    [
                        f"saving checkpoint at iteration {end}",
                        f"    save-checkpoint ................................: (1000.00, {checkpoint_ms:.2f})",
                    ]
                )
                log.write_text("\n".join(lines) + "\n", encoding="utf-8")
                health = {
                    "schema": TRAINING_HEALTH_SCHEMA,
                    "status": "complete",
                    "contract_sha256": contract.digest,
                    "phase": phase,
                    "expected_start_step": start,
                    "expected_end_step": end,
                    "log": {"path": str(log), "sha256": sha256_file(log)},
                }
                health["receipt_payload_sha256"] = payload_sha256(health)
                health_path = root / f"{phase}.json"
                health_path.write_text(json.dumps(health), encoding="utf-8")
                # The real launcher prints the receipt path after it records
                # the log snapshot hash; the overhead reader must accept only
                # this exact append-only suffix.
                log.write_text(
                    log.read_text(encoding="utf-8") + str(health_path.resolve()) + "\n",
                    encoding="utf-8",
                )
                return health_path, log

            save_health, _ = make_gate(
                phase="checkpoint_save", start=0, end=64, checkpoint_ms=2_000.0
            )
            resume_health, _ = make_gate(
                phase="checkpoint_resume", start=64, end=80, checkpoint_ms=3_000.0
            )
            save_job = parse_sacct_job(
                "991|qwen3-prod-checkpoint-save|COMPLETED|0:0|100|billing=365,cpu=256,gres/gpu:h100=8,gres/gpu=8\n",
                job_id="991",
                expected_gpus=8,
            )
            resume_job = parse_sacct_job(
                "992|qwen3-prod-checkpoint-resume|COMPLETED|0:0|30|billing=365,cpu=256,gres/gpu:h100=8,gres/gpu=8\n",
                job_id="992",
                expected_gpus=8,
            )
            save = gate_timing(
                contract,
                job=save_job,
                health_path=save_health,
                phase="checkpoint_save",
                start_step=0,
                end_step=64,
            )
            resume = gate_timing(
                contract,
                job=resume_job,
                health_path=resume_health,
                phase="checkpoint_resume",
                start_step=64,
                end_step=80,
            )
            receipt = build_overhead_receipt(
                contract,
                checkpoint_save=save,
                checkpoint_resume=resume,
                safety_margin_fraction=0.0,
            )

        # save: 100 - 64 - 2 = 34 wall seconds; resume: 30 - 16 - 3 = 11.
        # Each value is metered on all eight H100s; checkpoint uses the slower
        # 3-second resume write.
        self.assertEqual(
            receipt["selected_for_trajectory"],
            {
                "initial_allocation_gpu_seconds": 272.0,
                "resume_allocation_gpu_seconds": 88.0,
                "full_checkpoint_gpu_seconds": 24.0,
            },
        )
        self.assertEqual(receipt["checkpoint_save"]["setup_or_reload_h100_gpu_seconds"], 272.0)
        self.assertEqual(receipt["checkpoint_resume"]["setup_or_reload_h100_gpu_seconds"], 88.0)


if __name__ == "__main__":
    unittest.main()
