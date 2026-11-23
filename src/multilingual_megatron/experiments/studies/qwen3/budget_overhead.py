"""Measure conservative restart/checkpoint overhead for Qwen's 500-H100h plan.

The 500-H100-hour trajectory must charge work that does not appear in the
per-step throughput receipt: process setup, checkpoint reload, and the full
state write at every restart-safe segment boundary.  This module converts the
registered 64-step save and 64->80 resume gates into an immutable, auditable
overhead receipt.  It does not submit jobs or modify checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .production import TRAINING_HEALTH_SCHEMA
from .production import ProductionContract
from .production import Qwen3ProductionError
from .production import load_contract
from .production import payload_sha256
from .production import sha256_file


SCHEMA = "stage2_qwen3_l33_500h_overhead_receipt/v1"


class Qwen3500hOverheadError(ValueError):
    """Raised when save/resume evidence cannot support a conservative plan."""


_ITERATION_LINE = re.compile(
    r"iteration\s+(?P<step>\d+)\s*/\s*(?P<limit>\d+)"
    r".*?elapsed time per iteration \(ms\):\s*(?P<elapsed>[0-9.eE+-]+)"
)
_CHECKPOINT_TIMER = re.compile(
    r"save-checkpoint\s+\.{3,}:\s*\(\s*(?P<minimum>[0-9.eE+-]+)\s*,\s*"
    r"(?P<maximum>[0-9.eE+-]+)\s*\)"
)


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def _payload_sha256(payload: Mapping[str, Any], *, omit: Sequence[str] = ()) -> str:
    omitted = set(omit)
    return hashlib.sha256(
        _canonical_bytes({key: value for key, value in payload.items() if key not in omitted})
    ).hexdigest()


def _load_object(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise Qwen3500hOverheadError(f"missing {label}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise Qwen3500hOverheadError(f"invalid JSON in {label}: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise Qwen3500hOverheadError(f"{label} must be a JSON object: {path}")
    return payload


def _require_hash(value: object, *, field: str) -> str:
    result = str(value)
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise Qwen3500hOverheadError(f"{field} must be a lowercase SHA-256 digest")
    return result


def _require_number(value: object, *, field: str, minimum: float = 0.0) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise Qwen3500hOverheadError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise Qwen3500hOverheadError(f"{field} must be finite and >= {minimum}")
    return result


def _require_int(value: object, *, field: str, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise Qwen3500hOverheadError(f"{field} must be an integer >= {minimum}")
    return int(value)


def _parse_gpu_count(alloc_tres: str) -> int:
    for item in alloc_tres.split(","):
        key, separator, raw = item.partition("=")
        if separator and key.strip() in {"gres/gpu", "gpu"}:
            try:
                value = int(raw)
            except ValueError as exc:
                raise Qwen3500hOverheadError(f"invalid GPU TRES value: {item!r}") from exc
            if value <= 0:
                raise Qwen3500hOverheadError(f"non-positive GPU TRES value: {item!r}")
            return value
    raise Qwen3500hOverheadError(f"Slurm accounting lacks a GPU allocation: {alloc_tres!r}")


@dataclass(frozen=True, slots=True)
class SlurmJob:
    job_id: str
    job_name: str
    elapsed_seconds: int
    allocated_gpus: int

    @property
    def allocated_gpu_seconds(self) -> float:
        return float(self.elapsed_seconds * self.allocated_gpus)


@dataclass(frozen=True, slots=True)
class GateTiming:
    job: SlurmJob
    health_path: Path
    log_path: Path
    phase: str
    start_step: int
    end_step: int
    rank_zero_iteration_seconds: float
    checkpoint_wall_seconds: float

    @property
    def rank_zero_training_gpu_seconds(self) -> float:
        return self.rank_zero_iteration_seconds * self.job.allocated_gpus

    @property
    def checkpoint_gpu_seconds(self) -> float:
        return self.checkpoint_wall_seconds * self.job.allocated_gpus

    @property
    def non_iteration_gpu_seconds(self) -> float:
        value = self.job.allocated_gpu_seconds - self.rank_zero_training_gpu_seconds
        # A negative residual would indicate a parser mismatch, accounting
        # skew, or a non-rank-zero timing inconsistency; never mask it.
        if value < -1e-6:
            raise Qwen3500hOverheadError(
                f"{self.phase} has negative non-iteration allocation residual: {value:.3f} GPU-s"
            )
        return max(0.0, value)

    @property
    def setup_or_reload_gpu_seconds(self) -> float:
        value = self.non_iteration_gpu_seconds - self.checkpoint_gpu_seconds
        if value < -1e-6:
            raise Qwen3500hOverheadError(
                f"{self.phase} checkpoint timer exceeds its non-iteration allocation residual"
            )
        return max(0.0, value)


def parse_sacct_job(text: str, *, job_id: str, expected_gpus: int) -> SlurmJob:
    """Parse one top-level ``sacct -X -P`` row and reject ambiguous state."""

    found: SlurmJob | None = None
    for raw_line in text.splitlines():
        if not raw_line.strip():
            continue
        fields = raw_line.strip().split("|")
        if len(fields) < 6:
            raise Qwen3500hOverheadError(f"unexpected sacct row: {raw_line!r}")
        raw_id, name, state, exit_code, elapsed_raw, alloc_tres = fields[:6]
        if raw_id != str(job_id):
            continue
        if found is not None:
            raise Qwen3500hOverheadError(f"duplicate top-level sacct row for job {job_id}")
        if state != "COMPLETED" or exit_code != "0:0":
            raise Qwen3500hOverheadError(f"job {job_id} is not a successful completed receipt: {state}/{exit_code}")
        if not name.startswith("qwen3-prod-"):
            raise Qwen3500hOverheadError(f"job {job_id} is not a Qwen calibration job: {name}")
        try:
            elapsed = int(elapsed_raw)
        except ValueError as exc:
            raise Qwen3500hOverheadError(f"invalid elapsed seconds for job {job_id}: {elapsed_raw!r}") from exc
        if elapsed <= 0:
            raise Qwen3500hOverheadError(f"job {job_id} has non-positive elapsed seconds")
        allocated = _parse_gpu_count(alloc_tres)
        if allocated != expected_gpus:
            raise Qwen3500hOverheadError(
                f"job {job_id} allocated {allocated} GPUs, expected {expected_gpus}"
            )
        found = SlurmJob(job_id=str(job_id), job_name=name, elapsed_seconds=elapsed, allocated_gpus=allocated)
    if found is None:
        raise Qwen3500hOverheadError(f"sacct is missing top-level job {job_id}")
    return found


def _load_gate_health(
    contract: ProductionContract,
    path: Path,
    *,
    phase: str,
    start_step: int,
    end_step: int,
) -> tuple[dict[str, Any], Path]:
    payload = _load_object(path.resolve(), label=f"{phase} health receipt")
    if payload.get("schema") != TRAINING_HEALTH_SCHEMA or payload.get("status") != "complete":
        raise Qwen3500hOverheadError(f"{phase} health receipt is incomplete")
    if payload.get("contract_sha256") != contract.digest:
        raise Qwen3500hOverheadError(f"{phase} health receipt belongs to another contract")
    declared = _require_hash(payload.get("receipt_payload_sha256"), field=f"{phase}.receipt_payload_sha256")
    if payload_sha256(payload, omit=("receipt_payload_sha256",)) != declared:
        raise Qwen3500hOverheadError(f"{phase} health receipt payload hash mismatch")
    if (
        payload.get("phase") != phase
        or payload.get("expected_start_step") != start_step
        or payload.get("expected_end_step") != end_step
    ):
        raise Qwen3500hOverheadError(f"{phase} health receipt has an unexpected step boundary")
    log = payload.get("log")
    if not isinstance(log, Mapping):
        raise Qwen3500hOverheadError(f"{phase} health receipt lacks a log identity")
    raw_log_path = log.get("path")
    if not isinstance(raw_log_path, str) or not raw_log_path:
        raise Qwen3500hOverheadError(f"{phase} health log path is invalid")
    log_path = Path(raw_log_path).resolve()
    if not log_path.is_file():
        raise Qwen3500hOverheadError(f"{phase} health log is missing: {log_path}")
    expected_log_hash = _require_hash(log.get("sha256"), field=f"{phase}.log.sha256")
    if sha256_file(log_path) != expected_log_hash:
        # The registered launcher writes the receipt path to stdout immediately
        # after ``verify-training-log`` computes its snapshot hash.  Slurm logs
        # are append-only, so accept only that exact, auditable suffix; any
        # other mutation remains a hard failure.
        raw_log = log_path.read_bytes()
        known_suffix = (str(path.resolve()) + "\n").encode("utf-8")
        if not raw_log.endswith(known_suffix) or hashlib.sha256(
            raw_log[: -len(known_suffix)]
        ).hexdigest() != expected_log_hash:
            raise Qwen3500hOverheadError(f"{phase} health log SHA-256 drift")
    return payload, log_path


def _parse_log_timing(log_path: Path, *, start_step: int, end_step: int) -> tuple[float, float]:
    """Return exact rank-zero training wall time and max full-save wall time."""

    iterations: dict[int, float] = {}
    checkpoint_maxima_ms: list[float] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        iteration = _ITERATION_LINE.search(line)
        if iteration:
            step = int(iteration.group("step"))
            if start_step < step <= end_step:
                if step in iterations:
                    raise Qwen3500hOverheadError(f"duplicate rank-zero iteration timing at step {step}")
                elapsed = float(iteration.group("elapsed"))
                if not math.isfinite(elapsed) or elapsed <= 0.0:
                    raise Qwen3500hOverheadError(f"invalid rank-zero iteration timing at step {step}")
                iterations[step] = elapsed / 1000.0
        checkpoint = _CHECKPOINT_TIMER.search(line)
        if checkpoint:
            maximum = float(checkpoint.group("maximum"))
            if not math.isfinite(maximum) or maximum <= 0.0:
                raise Qwen3500hOverheadError("invalid save-checkpoint timer")
            checkpoint_maxima_ms.append(maximum)
    expected = set(range(start_step + 1, end_step + 1))
    if set(iterations) != expected:
        missing = sorted(expected - set(iterations))
        unexpected = sorted(set(iterations) - expected)
        raise Qwen3500hOverheadError(
            f"incomplete rank-zero timing in {log_path}; missing={missing[:8]} unexpected={unexpected[:8]}"
        )
    if not checkpoint_maxima_ms:
        raise Qwen3500hOverheadError(f"{log_path} has no synchronous save-checkpoint timer")
    return sum(iterations.values()), max(checkpoint_maxima_ms) / 1000.0


def gate_timing(
    contract: ProductionContract,
    *,
    job: SlurmJob,
    health_path: Path,
    phase: str,
    start_step: int,
    end_step: int,
) -> GateTiming:
    _health, log_path = _load_gate_health(
        contract, health_path, phase=phase, start_step=start_step, end_step=end_step
    )
    training_seconds, checkpoint_seconds = _parse_log_timing(
        log_path, start_step=start_step, end_step=end_step
    )
    return GateTiming(
        job=job,
        health_path=health_path.resolve(),
        log_path=log_path,
        phase=phase,
        start_step=start_step,
        end_step=end_step,
        rank_zero_iteration_seconds=training_seconds,
        checkpoint_wall_seconds=checkpoint_seconds,
    )


def _timing_payload(timing: GateTiming) -> dict[str, Any]:
    return {
        "job_id": timing.job.job_id,
        "job_name": timing.job.job_name,
        "job_elapsed_seconds": timing.job.elapsed_seconds,
        "allocated_h100_gpus": timing.job.allocated_gpus,
        "allocated_h100_gpu_seconds": timing.job.allocated_gpu_seconds,
        "health": {"path": str(timing.health_path), "sha256": sha256_file(timing.health_path)},
        "log": {"path": str(timing.log_path), "sha256": sha256_file(timing.log_path)},
        "step_boundary": {"start": timing.start_step, "end": timing.end_step},
        "rank_zero_iteration_wall_seconds": timing.rank_zero_iteration_seconds,
        "rank_zero_iteration_h100_gpu_seconds": timing.rank_zero_training_gpu_seconds,
        "save_checkpoint_wall_seconds": timing.checkpoint_wall_seconds,
        "save_checkpoint_h100_gpu_seconds": timing.checkpoint_gpu_seconds,
        "non_iteration_h100_gpu_seconds": timing.non_iteration_gpu_seconds,
        "setup_or_reload_h100_gpu_seconds": timing.setup_or_reload_gpu_seconds,
    }


def build_overhead_receipt(
    contract: ProductionContract,
    *,
    checkpoint_save: GateTiming,
    checkpoint_resume: GateTiming,
    safety_margin_fraction: float,
) -> dict[str, Any]:
    """Build a conservative, non-overlapping overhead model for trajectory math."""

    margin = _require_number(safety_margin_fraction, field="safety_margin_fraction", minimum=0.0)
    if margin > 0.5:
        raise Qwen3500hOverheadError("safety_margin_fraction must not exceed 0.5")
    if checkpoint_save.job.allocated_gpus != checkpoint_resume.job.allocated_gpus:
        raise Qwen3500hOverheadError("save/resume GPU allocations differ")

    # The save and resume jobs each contain exactly one full checkpoint.  Keep
    # the checkpoint cost separate, then charge only setup/reload under the
    # initial/resume terms.  A margin is applied to each component, so the
    # planned budget cannot hide a faster-than-observed operation.
    full_checkpoint = max(
        checkpoint_save.checkpoint_gpu_seconds,
        checkpoint_resume.checkpoint_gpu_seconds,
    )

    def conservative(value: float) -> float:
        return float(math.ceil(value * (1.0 + margin)))

    selected = {
        "initial_allocation_gpu_seconds": conservative(checkpoint_save.setup_or_reload_gpu_seconds),
        "resume_allocation_gpu_seconds": conservative(checkpoint_resume.setup_or_reload_gpu_seconds),
        "full_checkpoint_gpu_seconds": conservative(full_checkpoint),
    }
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "measured_conservative",
        "run_id": contract.run_id,
        "contract_sha256": contract.digest,
        "meter": "Slurm top-level elapsed seconds times allocated H100 GPUs; rank-zero logged step time and the maximum all-rank save-checkpoint timer are subtracted before a per-component contingency.",
        "safety_margin_fraction": margin,
        "checkpoint_save": _timing_payload(checkpoint_save),
        "checkpoint_resume": _timing_payload(checkpoint_resume),
        "selected_for_trajectory": selected,
    }
    payload["receipt_payload_sha256"] = _payload_sha256(payload)
    return payload


def load_overhead_receipt(contract: ProductionContract, path: Path) -> dict[str, Any]:
    """Load the one immutable overhead model admissible for a 500-hour plan."""

    payload = _load_object(path.resolve(), label="500-hour overhead receipt")
    if payload.get("schema") != SCHEMA or payload.get("status") != "measured_conservative":
        raise Qwen3500hOverheadError("overhead receipt is incomplete or has an unsupported schema")
    if payload.get("contract_sha256") != contract.digest:
        raise Qwen3500hOverheadError("overhead receipt belongs to another calibration contract")
    declared = _require_hash(payload.get("receipt_payload_sha256"), field="receipt_payload_sha256")
    if _payload_sha256(payload, omit=("receipt_payload_sha256",)) != declared:
        raise Qwen3500hOverheadError("overhead receipt payload hash mismatch")
    selected = payload.get("selected_for_trajectory")
    if not isinstance(selected, Mapping):
        raise Qwen3500hOverheadError("overhead receipt lacks selected trajectory values")
    for key in (
        "initial_allocation_gpu_seconds",
        "resume_allocation_gpu_seconds",
        "full_checkpoint_gpu_seconds",
    ):
        _require_number(selected.get(key), field=f"selected_for_trajectory.{key}", minimum=0.0)
    return payload


def _sacct_text(sacct: str, job_id: str) -> str:
    command = [
        sacct,
        "-X",
        "-j",
        str(job_id),
        "--format=JobIDRaw,JobName,State,ExitCode,ElapsedRaw,AllocTRES",
        "-P",
        "-n",
    ]
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise Qwen3500hOverheadError(f"unable to read sacct for job {job_id}: {exc}") from exc


def write_overhead_receipt(
    *,
    contract_path: Path,
    checkpoint_save_job_id: str,
    checkpoint_save_health: Path,
    checkpoint_resume_job_id: str,
    checkpoint_resume_health: Path,
    safety_margin_fraction: float,
    sacct: str,
    output_path: Path,
) -> Path:
    destination = output_path.resolve()
    if destination.exists():
        raise Qwen3500hOverheadError(f"refusing to overwrite overhead receipt: {destination}")
    contract = load_contract(contract_path.resolve())
    expected_gpus = _require_int(contract.payload["reservation"].get("world_size"), field="reservation.world_size", minimum=1)
    save_job = parse_sacct_job(_sacct_text(sacct, checkpoint_save_job_id), job_id=checkpoint_save_job_id, expected_gpus=expected_gpus)
    resume_job = parse_sacct_job(_sacct_text(sacct, checkpoint_resume_job_id), job_id=checkpoint_resume_job_id, expected_gpus=expected_gpus)
    save = gate_timing(
        contract,
        job=save_job,
        health_path=checkpoint_save_health,
        phase="checkpoint_save",
        start_step=0,
        end_step=64,
    )
    resume = gate_timing(
        contract,
        job=resume_job,
        health_path=checkpoint_resume_health,
        phase="checkpoint_resume",
        start_step=64,
        end_step=80,
    )
    receipt = build_overhead_receipt(
        contract,
        checkpoint_save=save,
        checkpoint_resume=resume,
        safety_margin_fraction=safety_margin_fraction,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--checkpoint-save-job-id", required=True)
    parser.add_argument("--checkpoint-save-health", type=Path, required=True)
    parser.add_argument("--checkpoint-resume-job-id", required=True)
    parser.add_argument("--checkpoint-resume-health", type=Path, required=True)
    parser.add_argument("--safety-margin-fraction", type=float, default=0.10)
    parser.add_argument("--sacct", default="sacct")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = write_overhead_receipt(
            contract_path=args.contract,
            checkpoint_save_job_id=args.checkpoint_save_job_id,
            checkpoint_save_health=args.checkpoint_save_health,
            checkpoint_resume_job_id=args.checkpoint_resume_job_id,
            checkpoint_resume_health=args.checkpoint_resume_health,
            safety_margin_fraction=args.safety_margin_fraction,
            sacct=args.sacct,
            output_path=args.output,
        )
    except (OSError, Qwen3ProductionError, Qwen3500hOverheadError) as exc:
        raise SystemExit(str(exc)) from exc
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
