"""Derive a fail-closed 500-H100-hour Qwen Stage-2 trajectory.

The Qwen 69.18B-token quantity is a logical-compute reference.  The primary
Stage-2 comparison is instead the calibrated 500 allocated-H100-GPU-hour
trajectory.  This module converts the accepted native-data throughput receipt
and measured operational overhead into one exact WSD horizon and immutable
quarter readouts.  It deliberately performs no scheduler submission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .production import THROUGHPUT_GATE_SCHEMA
from .production import ProductionContract
from .production import Qwen3ProductionError
from .production import load_contract
from .production import payload_sha256
from .budget_overhead import load_overhead_receipt


SCHEMA = "stage2_qwen3_500h_trajectory_plan/v1"


class Qwen3500hTrajectoryError(ValueError):
    """Raised when the measured inputs cannot support a safe trajectory plan."""


@dataclass(frozen=True, slots=True)
class OverheadModel:
    """Measured, allocated-GPU-second costs used only for budget forecasting."""

    initial_allocation_gpu_seconds: float
    resume_allocation_gpu_seconds: float
    full_checkpoint_gpu_seconds: float
    segment_wall_seconds: float

    def validate(self) -> None:
        for name, value in (
            ("initial_allocation_gpu_seconds", self.initial_allocation_gpu_seconds),
            ("resume_allocation_gpu_seconds", self.resume_allocation_gpu_seconds),
            ("full_checkpoint_gpu_seconds", self.full_checkpoint_gpu_seconds),
            ("segment_wall_seconds", self.segment_wall_seconds),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise Qwen3500hTrajectoryError(f"{name} must be a finite non-negative value")
        if self.segment_wall_seconds <= 0.0:
            raise Qwen3500hTrajectoryError("segment_wall_seconds must be positive")


def _load_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Qwen3500hTrajectoryError(f"cannot read {label}: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise Qwen3500hTrajectoryError(f"{label} must be a JSON object: {path}")
    return payload


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_finite_positive(value: object, *, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise Qwen3500hTrajectoryError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise Qwen3500hTrajectoryError(f"{field} must be finite and positive")
    return result


def _load_throughput(contract: ProductionContract, path: Path) -> tuple[dict[str, Any], float]:
    resolved = path.resolve()
    payload = _load_json(resolved, label="throughput gate")
    if payload.get("schema") != THROUGHPUT_GATE_SCHEMA or payload.get("status") != "passed":
        raise Qwen3500hTrajectoryError("throughput gate is not a passed registered receipt")
    if payload.get("contract_sha256") != contract.digest:
        raise Qwen3500hTrajectoryError("throughput gate belongs to a different Qwen contract")
    expected = payload.get("receipt_payload_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise Qwen3500hTrajectoryError("throughput gate lacks a valid payload SHA-256")
    if payload_sha256(payload, omit=("receipt_payload_sha256",)) != expected:
        raise Qwen3500hTrajectoryError("throughput gate payload hash mismatch")
    return payload, _require_finite_positive(
        payload.get("confirmed_tokens_per_second"), field="confirmed_tokens_per_second"
    )


def _readout_steps(final_step: int) -> tuple[int, int, int, int]:
    if final_step <= 0 or final_step % 20:
        raise Qwen3500hTrajectoryError("final_step must be a positive multiple of 20")
    return (final_step // 4, final_step // 2, (3 * final_step) // 4, final_step)


def _checkpoint_steps(final_step: int, rolling_interval: int) -> set[int]:
    rolling = set(range(rolling_interval, final_step + 1, rolling_interval))
    rolling.update(_readout_steps(final_step))
    return rolling


def _segment_end_steps(final_step: int, rolling_interval: int) -> tuple[int, ...]:
    """Return the restart-safe production segments implied by the checkpoint policy.

    The run intentionally ends every submitted allocation at either a rolling
    recovery checkpoint or an immutable scientific readout.  This is more
    conservative than forecasting a handful of ideal 12-hour chunks: every
    actual post-segment restart is charged to the 500-H100-hour meter.
    """

    return tuple(sorted(_checkpoint_steps(final_step, rolling_interval)))


def _forecast(
    *,
    final_step: int,
    tokens_per_step: int,
    gpu_count: int,
    derated_tokens_per_second: float,
    rolling_interval: int,
    overhead: OverheadModel,
) -> dict[str, float | int]:
    """Forecast allocated GPU seconds, accounting for checkpoints and restarts.

    ``segment_wall_seconds`` is a hard per-segment walltime guard, not an
    average.  The launcher will submit exactly one restart-safe segment for
    each returned checkpoint boundary, so its restart charge cannot be hidden
    inside an optimistic long-allocation estimate.
    """

    productive_gpu_seconds = (
        float(final_step) * float(tokens_per_step) / derated_tokens_per_second * float(gpu_count)
    )
    segment_end_steps = _segment_end_steps(final_step, rolling_interval)
    segment_starts = (0, *segment_end_steps[:-1])
    segment_lengths = tuple(end - start for start, end in zip(segment_starts, segment_end_steps, strict=True))
    if not segment_lengths or min(segment_lengths) <= 0:
        raise Qwen3500hTrajectoryError("invalid recovery/scientific segment boundaries")
    max_segment_productive_wall_seconds = (
        max(segment_lengths) * float(tokens_per_step) / derated_tokens_per_second
    )
    if max_segment_productive_wall_seconds > overhead.segment_wall_seconds:
        raise Qwen3500hTrajectoryError(
            "the frozen rolling-checkpoint cadence cannot fit within the configured per-segment walltime"
        )
    checkpoint_count = len(segment_end_steps)
    checkpoint_gpu_seconds = checkpoint_count * overhead.full_checkpoint_gpu_seconds
    segment_count = len(segment_end_steps)
    total_gpu_seconds = (
        productive_gpu_seconds
        + checkpoint_gpu_seconds
        + overhead.initial_allocation_gpu_seconds
        + (segment_count - 1) * overhead.resume_allocation_gpu_seconds
    )
    return {
        "productive_h100_gpu_seconds": productive_gpu_seconds,
        "checkpoint_h100_gpu_seconds": checkpoint_gpu_seconds,
        "initial_h100_gpu_seconds": overhead.initial_allocation_gpu_seconds,
        "resume_h100_gpu_seconds": (segment_count - 1) * overhead.resume_allocation_gpu_seconds,
        "allocated_h100_gpu_seconds": total_gpu_seconds,
        "allocated_h100_gpu_hours": total_gpu_seconds / 3600.0,
        "segment_count": segment_count,
        "checkpoint_count": checkpoint_count,
        "maximum_segment_steps": max(segment_lengths),
        "maximum_segment_productive_wall_seconds": max_segment_productive_wall_seconds,
    }


def derive_trajectory(
    contract: ProductionContract,
    *,
    throughput_gate_path: Path,
    overhead: OverheadModel,
    overhead_receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Return the longest legal WSD trajectory fitting the frozen 500h meter."""

    overhead.validate()
    _gate, measured_rate = _load_throughput(contract, throughput_gate_path)
    payload = contract.payload
    physical = payload.get("physical_accounting")
    checkpoints = payload.get("checkpoints")
    token = payload.get("token_contract")
    schedule = payload.get("schedule")
    reservation = payload.get("reservation")
    if not all(isinstance(value, dict) for value in (physical, checkpoints, token, schedule, reservation)):
        raise Qwen3500hTrajectoryError("registered contract lacks a required planning section")
    assert isinstance(physical, dict) and isinstance(checkpoints, dict)
    assert isinstance(token, dict) and isinstance(schedule, dict) and isinstance(reservation, dict)
    safety_factor = _require_finite_positive(physical.get("forecast_safety_factor"), field="forecast_safety_factor")
    if safety_factor > 1.0:
        raise Qwen3500hTrajectoryError("forecast_safety_factor must not exceed one")
    target_hours = _require_finite_positive(
        checkpoints.get("physical_500h", {}).get("target_h100_gpu_hours")
        if isinstance(checkpoints.get("physical_500h"), dict)
        else None,
        field="checkpoints.physical_500h.target_h100_gpu_hours",
    )
    if target_hours != 500.0:
        raise Qwen3500hTrajectoryError("scientific trajectory must use the 500 H100-hour endpoint")
    tokens_per_step = int(token.get("tokens_per_optimizer_step", 0))
    reference_step = int(token.get("final_step", 0))
    gpu_count = int(reservation.get("world_size", 0))
    rolling_interval = int(checkpoints.get("rolling_interval_steps", 0))
    if min(tokens_per_step, reference_step, gpu_count, rolling_interval) <= 0:
        raise Qwen3500hTrajectoryError("contract planning values must be positive")
    if rolling_interval != 7000:
        raise Qwen3500hTrajectoryError("the registered recovery cadence must remain 7,000 steps")

    derated_rate = measured_rate * safety_factor
    cap_gpu_seconds = target_hours * 3600.0
    # Both the WSD cooldown and quarter readouts need exact integer boundaries.
    # A multiple of twenty also remains a legal multiple of five for the WSD
    # 80/20 split.
    low, high = 20, reference_step - (reference_step % 20)
    if _forecast(
        final_step=low,
        tokens_per_step=tokens_per_step,
        gpu_count=gpu_count,
        derated_tokens_per_second=derated_rate,
        rolling_interval=rolling_interval,
        overhead=overhead,
    )["allocated_h100_gpu_seconds"] > cap_gpu_seconds:
        raise Qwen3500hTrajectoryError("even the smallest legal trajectory exceeds 500 H100 hours")
    while low < high:
        midpoint = ((low + high + 20) // 40) * 20
        midpoint = min(midpoint, high)
        forecast = _forecast(
            final_step=midpoint,
            tokens_per_step=tokens_per_step,
            gpu_count=gpu_count,
            derated_tokens_per_second=derated_rate,
            rolling_interval=rolling_interval,
            overhead=overhead,
        )
        if float(forecast["allocated_h100_gpu_seconds"]) <= cap_gpu_seconds:
            low = midpoint
        else:
            high = midpoint - 20
    final_step = low
    if final_step - (final_step // 5) <= 496:
        raise Qwen3500hTrajectoryError("500-hour final step leaves no stable WSD phase")
    forecast = _forecast(
        final_step=final_step,
        tokens_per_step=tokens_per_step,
        gpu_count=gpu_count,
        derated_tokens_per_second=derated_rate,
        rolling_interval=rolling_interval,
        overhead=overhead,
    )
    reference_forecast = _forecast(
        final_step=reference_step - (reference_step % 20),
        tokens_per_step=tokens_per_step,
        gpu_count=gpu_count,
        derated_tokens_per_second=derated_rate,
        rolling_interval=rolling_interval,
        overhead=overhead,
    )
    quarter, half, three_quarter, final = _readout_steps(final_step)
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "planned_from_calibrated_throughput",
        "source_contract": {"path": str(contract.path), "sha256": contract.digest},
        "throughput_gate": {"path": str(throughput_gate_path.resolve()), "sha256": _sha256_file(throughput_gate_path.resolve())},
        "measured_aggregate_tokens_per_second": measured_rate,
        "forecast_safety_factor": safety_factor,
        "derated_aggregate_tokens_per_second": derated_rate,
        "meter": "allocated H100 GPU-seconds while post-calibration training allocations are active; queue and evaluator time excluded; startup, resume, and synchronous checkpoints included",
        "target_h100_gpu_hours": target_hours,
        "overhead_model": {
            "initial_allocation_gpu_seconds": overhead.initial_allocation_gpu_seconds,
            "resume_allocation_gpu_seconds": overhead.resume_allocation_gpu_seconds,
            "full_checkpoint_gpu_seconds": overhead.full_checkpoint_gpu_seconds,
            "segment_wall_seconds": overhead.segment_wall_seconds,
        },
        "trajectory": {
            "final_step": final_step,
            "final_tokens": final_step * tokens_per_step,
            "tokens_per_step": tokens_per_step,
            "warmup_iters": 496,
            "stable_iters": final_step - (final_step // 5) - 496,
            "wsd_cooldown_iters": final_step // 5,
            "immutable_checkpoint_steps": {
                "25_percent": quarter,
                "50_percent": half,
                "75_percent": three_quarter,
                "final_500h": final,
            },
            "rolling_checkpoint_interval_steps": rolling_interval,
            "segment_end_steps": list(_segment_end_steps(final_step, rolling_interval)),
        },
        "forecast": forecast,
        "reference_69_182b": {
            "reference_step_rounded_down_for_quarter_readouts": reference_step - (reference_step % 20),
            "reference_tokens_rounded_down_for_quarter_readouts": (reference_step - (reference_step % 20)) * tokens_per_step,
            "forecast": reference_forecast,
            "fits_500_h100_gpu_hours": float(reference_forecast["allocated_h100_gpu_seconds"]) <= cap_gpu_seconds,
        },
    }
    if overhead_receipt_path is not None:
        resolved_overhead = overhead_receipt_path.resolve()
        result["overhead_receipt"] = {
            "path": str(resolved_overhead),
            "sha256": _sha256_file(resolved_overhead),
        }
    result["plan_payload_sha256"] = payload_sha256(result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--throughput-gate", type=Path, required=True)
    parser.add_argument("--initial-allocation-gpu-seconds", type=float)
    parser.add_argument("--resume-allocation-gpu-seconds", type=float)
    parser.add_argument("--full-checkpoint-gpu-seconds", type=float)
    parser.add_argument(
        "--overhead-receipt",
        type=Path,
        help="Immutable measured overhead receipt; mutually exclusive with the three manual values.",
    )
    parser.add_argument("--segment-wall-seconds", type=float, default=43_200.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite trajectory plan: {output}")
    try:
        contract = load_contract(args.contract)
        manual_values = (
            args.initial_allocation_gpu_seconds,
            args.resume_allocation_gpu_seconds,
            args.full_checkpoint_gpu_seconds,
        )
        if args.overhead_receipt is not None:
            if any(value is not None for value in manual_values):
                raise Qwen3500hTrajectoryError(
                    "--overhead-receipt cannot be combined with manual overhead values"
                )
            overhead_payload = load_overhead_receipt(contract, args.overhead_receipt)
            selected = overhead_payload["selected_for_trajectory"]
            assert isinstance(selected, dict)
            overhead = OverheadModel(
                initial_allocation_gpu_seconds=float(selected["initial_allocation_gpu_seconds"]),
                resume_allocation_gpu_seconds=float(selected["resume_allocation_gpu_seconds"]),
                full_checkpoint_gpu_seconds=float(selected["full_checkpoint_gpu_seconds"]),
                segment_wall_seconds=args.segment_wall_seconds,
            )
            overhead_receipt_path: Path | None = args.overhead_receipt
        else:
            if any(value is None for value in manual_values):
                raise Qwen3500hTrajectoryError(
                    "provide --overhead-receipt or all three manual overhead values"
                )
            overhead = OverheadModel(
                initial_allocation_gpu_seconds=float(args.initial_allocation_gpu_seconds),
                resume_allocation_gpu_seconds=float(args.resume_allocation_gpu_seconds),
                full_checkpoint_gpu_seconds=float(args.full_checkpoint_gpu_seconds),
                segment_wall_seconds=args.segment_wall_seconds,
            )
            overhead_receipt_path = None
        result = derive_trajectory(
            contract,
            throughput_gate_path=args.throughput_gate,
            overhead=overhead,
            overhead_receipt_path=overhead_receipt_path,
        )
    except (Qwen3ProductionError, Qwen3500hTrajectoryError) as exc:
        raise SystemExit(str(exc)) from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
