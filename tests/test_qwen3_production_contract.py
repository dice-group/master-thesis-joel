from __future__ import annotations

import json
from pathlib import Path

from multilingual_megatron.experiments.studies.qwen3.production import LR_PROBE_RECEIPT_SCHEMA
from multilingual_megatron.experiments.studies.qwen3.production import TRAINING_HEALTH_SCHEMA
from multilingual_megatron.experiments.studies.qwen3.production import compare_throughput_receipts
from multilingual_megatron.experiments.studies.qwen3.production import load_contract
from multilingual_megatron.experiments.studies.qwen3.production import payload_sha256
from multilingual_megatron.experiments.studies.qwen3.production import select_lr
from multilingual_megatron.experiments.studies.qwen3.production import verify_training_log


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "configs/stage2/qwen3_l33/production_merlin_phase2_2node_69b_v1.json"


def _iteration_line(step: int, limit: int, elapsed: float = 2_000.0) -> str:
    return (
        f"iteration {step:8d}/ {limit:7d} | elapsed time per iteration (ms): {elapsed:.1f} | "
        "learning rate: 2.000000E-04 | lm loss: 1.100000E+01 | grad norm: 1.000 | "
        "number of skipped iterations:   0 | number of nan iterations:   0 |"
    )


def _drop_line(step: int) -> str:
    return (
        f"[moe_token_drop] iteration {step} | routed_assignments: 1 | kept_assignments: 1 | "
        "dropped_assignments: 0 | dropped_assignment_rate: 0.000000"
    )


def _write_health_receipt(path: Path, contract, phase: str, rate: float) -> None:
    payload = {
        "schema": TRAINING_HEALTH_SCHEMA,
        "status": "complete",
        "run_id": contract.run_id,
        "contract_sha256": contract.digest,
        "phase": phase,
        "log": {"path": "/tmp/log", "sha256": "0" * 64},
        "expected_start_step": 0,
        "expected_end_step": 512,
        "iteration_count": 512,
        "tokens_per_optimizer_step": 262144,
        "warmup_excluded_steps": 16,
        "zero_skipped_steps": True,
        "zero_nan_inf": True,
        "zero_routed_token_drops": True,
        "steady_state": {"aggregate_tokens_per_second": rate},
        "endpoint": {"lm_loss": 1.0, "grad_norm": 1.0},
    }
    payload["receipt_payload_sha256"] = payload_sha256(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_lr_probe_receipt(path: Path, contract, lr: float, macro: float) -> None:
    payload = {
        "schema": LR_PROBE_RECEIPT_SCHEMA,
        "status": "complete",
        "run_id": contract.run_id,
        "contract_sha256": contract.digest,
        "peak_lr": lr,
        "checkpoint_step": 2048,
        "macro_bits_per_utf8_byte": macro,
        "pooled_bits_per_utf8_byte": macro + 0.01,
        "zero_nan_inf": True,
        "zero_skipped_steps": True,
        "zero_routed_token_drops": True,
        "training_health": {"path": "/tmp/health", "sha256": "1" * 64},
        "byte_validation": {"path": "/tmp/byte", "sha256": "2" * 64},
    }
    payload["receipt_payload_sha256"] = payload_sha256(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_registered_qwen3_contract_is_valid() -> None:
    contract = load_contract(CONTRACT_PATH)
    assert contract.payload["token_contract"]["final_step"] == 263910
    assert contract.payload["token_contract"]["final_actual_tokens"] == 69182423040


def test_training_log_receipt_requires_every_iteration_and_drop_line(tmp_path: Path) -> None:
    contract = load_contract(CONTRACT_PATH)
    log = tmp_path / "slurm.out"
    log.write_text(
        "\n".join(
            [
                _drop_line(1),
                _iteration_line(1, 2),
                _drop_line(2),
                _iteration_line(2, 2),
            ]
        ),
        encoding="utf-8",
    )
    output = tmp_path / "health.json"
    verify_training_log(
        contract,
        log_path=log,
        phase="test",
        expected_start_step=0,
        expected_end_step=2,
        warmup_excluded_steps=0,
        output_path=output,
    )
    receipt = json.loads(output.read_text(encoding="utf-8"))
    assert receipt["zero_routed_token_drops"] is True
    assert receipt["steady_state"]["aggregate_tokens_per_second"] == 131072.0


def test_throughput_gate_and_lr_tie_break_are_deterministic(tmp_path: Path) -> None:
    contract = load_contract(CONTRACT_PATH)
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    _write_health_receipt(first, contract, "throughput512_a", 100_000.0)
    _write_health_receipt(second, contract, "throughput512_b", 102_000.0)
    gate = tmp_path / "gate.json"
    compare_throughput_receipts(contract, first_path=first, second_path=second, output_path=gate)
    assert json.loads(gate.read_text(encoding="utf-8"))["status"] == "passed"

    low, middle, high = tmp_path / "low.json", tmp_path / "middle.json", tmp_path / "high.json"
    _write_lr_probe_receipt(low, contract, 0.00015, 1.0009)
    _write_lr_probe_receipt(middle, contract, 0.0002, 1.0)
    _write_lr_probe_receipt(high, contract, 0.0003, 1.1)
    selection = tmp_path / "selection.json"
    select_lr(contract, {0.00015: low, 0.0002: middle, 0.0003: high}, selection)
    assert json.loads(selection.read_text(encoding="utf-8"))["selected_peak_lr"] == 0.00015
