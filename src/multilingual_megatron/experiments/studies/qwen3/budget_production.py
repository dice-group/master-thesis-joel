"""Fail-closed materialization and operation of Qwen's equal-500-H100h run.

The historical 69.18B-token contract remains the authority for calibration,
but it is deliberately not executable as the matched Stage-2 trajectory.  This
module turns completed, loss-blind calibration evidence into a separate,
immutable 500-H100-hour contract and a sequence of restart-safe 7k-or-less
segments.  It never submits Slurm work itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from multilingual_megatron.repo import find_repo_root

from .budget_trajectory import SCHEMA as TRAJECTORY_SCHEMA
from .budget_overhead import load_overhead_receipt
from .calibration_accounting import SCHEMA as CALIBRATION_BUDGET_SCHEMA
from .production import LR_RECEIPT_SCHEMA
from .production import SOURCE_LOCK_SCHEMA as CALIBRATION_SOURCE_LOCK_SCHEMA
from .production import TRAINING_HEALTH_SCHEMA
from .production import Qwen3ProductionError
from .production import load_contract as load_calibration_contract
from .production import payload_sha256
from .production import sha256_file


CONTRACT_SCHEMA = "stage2_qwen3_l33_500h_production/v1"
SOURCE_LOCK_SCHEMA = "stage2_qwen3_l33_500h_production_source_lock/v1"
RECOVERY_GATE_SCHEMA = "stage2_qwen3_l33_500h_recovery_gate/v1"
SEGMENT_SPEC_SCHEMA = "stage2_qwen3_l33_500h_segment_spec/v1"
SEGMENT_RECEIPT_SCHEMA = "stage2_qwen3_l33_500h_segment_receipt/v1"
RETENTION_RECEIPT_SCHEMA = "stage2_qwen3_l33_500h_rolling_retention/v1"


class Qwen3500hProductionError(ValueError):
    """Raised when a 500-hour production artifact is incomplete or inconsistent."""


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def _load_json(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise Qwen3500hProductionError(f"missing {label}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise Qwen3500hProductionError(f"invalid JSON in {label} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise Qwen3500hProductionError(f"{label} must be a JSON object: {path}")
    return payload


def _resolve(root: Path, value: object, *, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise Qwen3500hProductionError(f"{field} must be a non-empty path")
    candidate = Path(value)
    return (candidate if candidate.is_absolute() else root / candidate).resolve()


def _require_sha(value: object, *, field: str) -> str:
    result = str(value)
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise Qwen3500hProductionError(f"{field} must be a lowercase SHA-256 digest")
    return result


def _require_nonnegative_integer(value: object, *, field: str, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise Qwen3500hProductionError(f"{field} must be an integer >= {minimum}")
    return int(value)


def _require_finite(value: object, *, field: str, minimum: float = 0.0) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise Qwen3500hProductionError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise Qwen3500hProductionError(f"{field} must be finite and >= {minimum}")
    return result


def _write_new_json(path: Path, payload: Mapping[str, Any]) -> Path:
    destination = path.resolve()
    if destination.exists():
        raise Qwen3500hProductionError(f"refusing to overwrite immutable artifact: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


def _verify_payload_hash(payload: Mapping[str, Any], *, field: str) -> None:
    expected = _require_sha(payload.get(field), field=field)
    if payload_sha256(payload, omit=(field,)) != expected:
        raise Qwen3500hProductionError(f"{field} payload hash mismatch")


def _artifact(root: Path, payload: Mapping[str, Any], key: str, *, label: str) -> Path:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise Qwen3500hProductionError(f"missing {label} artifact reference")
    path = _resolve(root, value.get("path"), field=f"{label}.path")
    expected = _require_sha(value.get("sha256"), field=f"{label}.sha256")
    if sha256_file(path) != expected:
        raise Qwen3500hProductionError(f"{label} artifact SHA-256 drift: {path}")
    return path


def _checkpoint_dir(root: Path, step: int) -> Path:
    for width in (7, 10, 0):
        name = f"iter_{step:{width}d}" if width else f"iter_{step}"
        candidate = root / name
        if candidate.is_dir():
            return candidate
    return root / f"iter_{step:07d}"


def _git_value(root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    )
    return completed.stdout.strip()


@dataclass(frozen=True, slots=True)
class Production500hContract:
    path: Path
    repo_root: Path
    payload: Mapping[str, Any]
    digest: str

    @property
    def output_root(self) -> Path:
        artifacts = self.payload.get("artifacts")
        if not isinstance(artifacts, Mapping):
            raise Qwen3500hProductionError("production contract lacks artifacts")
        return _resolve(self.repo_root, artifacts.get("output_root"), field="artifacts.output_root")

    @property
    def checkpoint_root(self) -> Path:
        artifacts = self.payload.get("artifacts")
        if not isinstance(artifacts, Mapping):
            raise Qwen3500hProductionError("production contract lacks artifacts")
        return _resolve(
            self.repo_root, artifacts.get("production_checkpoint_root"), field="artifacts.production_checkpoint_root"
        )


def _load_calibration_reference(root: Path, raw: Mapping[str, Any]):
    source = raw.get("source_calibration_contract")
    if not isinstance(source, Mapping):
        raise Qwen3500hProductionError("source_calibration_contract must be an object")
    path = _resolve(root, source.get("path"), field="source_calibration_contract.path")
    expected = _require_sha(source.get("sha256"), field="source_calibration_contract.sha256")
    contract = load_calibration_contract(path)
    if contract.digest != expected:
        raise Qwen3500hProductionError("source calibration contract SHA-256 drift")
    return contract


def _validate_trajectory(source_contract: Any, path: Path) -> dict[str, Any]:
    payload = _load_json(path, label="500-hour trajectory plan")
    if payload.get("schema") != TRAJECTORY_SCHEMA or payload.get("status") != "planned_from_calibrated_throughput":
        raise Qwen3500hProductionError("trajectory plan is not a completed calibrated 500-hour plan")
    _verify_payload_hash(payload, field="plan_payload_sha256")
    source = payload.get("source_contract")
    if not isinstance(source, Mapping) or source.get("sha256") != source_contract.digest:
        raise Qwen3500hProductionError("trajectory plan belongs to another calibration contract")
    if _require_finite(payload.get("target_h100_gpu_hours"), field="trajectory.target_h100_gpu_hours") != 500.0:
        raise Qwen3500hProductionError("trajectory plan does not use the 500-H100-hour endpoint")
    overhead_ref = payload.get("overhead_receipt")
    if not isinstance(overhead_ref, Mapping):
        raise Qwen3500hProductionError("trajectory plan does not bind a measured overhead receipt")
    overhead_path = _resolve(path.parent, overhead_ref.get("path"), field="trajectory.overhead_receipt.path")
    if sha256_file(overhead_path) != _require_sha(
        overhead_ref.get("sha256"), field="trajectory.overhead_receipt.sha256"
    ):
        raise Qwen3500hProductionError("trajectory overhead receipt SHA-256 drift")
    try:
        load_overhead_receipt(source_contract, overhead_path)
    except ValueError as exc:
        raise Qwen3500hProductionError(f"trajectory overhead receipt is invalid: {exc}") from exc
    trajectory = payload.get("trajectory")
    forecast = payload.get("forecast")
    if not isinstance(trajectory, Mapping) or not isinstance(forecast, Mapping):
        raise Qwen3500hProductionError("trajectory plan lacks trajectory or forecast")
    final_step = _require_nonnegative_integer(trajectory.get("final_step"), field="trajectory.final_step", minimum=20)
    if final_step % 20:
        raise Qwen3500hProductionError("trajectory final step must be divisible by 20")
    if _require_nonnegative_integer(trajectory.get("tokens_per_step"), field="trajectory.tokens_per_step", minimum=1) != int(
        source_contract.payload["token_contract"]["tokens_per_optimizer_step"]
    ):
        raise Qwen3500hProductionError("trajectory tokens-per-step differs from the frozen calibration contract")
    if _require_nonnegative_integer(trajectory.get("wsd_cooldown_iters"), field="trajectory.wsd_cooldown_iters", minimum=1) != final_step // 5:
        raise Qwen3500hProductionError("trajectory does not preserve the exact 80/20 WSD split")
    endpoints = trajectory.get("segment_end_steps")
    if not isinstance(endpoints, list) or not endpoints or endpoints[-1] != final_step:
        raise Qwen3500hProductionError("trajectory lacks its exact restart-safe segment boundaries")
    if any(not isinstance(step, int) or step <= 0 for step in endpoints) or endpoints != sorted(set(endpoints)):
        raise Qwen3500hProductionError("trajectory segment boundaries are invalid")
    rolling = _require_nonnegative_integer(
        trajectory.get("rolling_checkpoint_interval_steps"), field="trajectory.rolling_checkpoint_interval_steps", minimum=1
    )
    starts = [0, *endpoints[:-1]]
    if any(end - start > rolling for start, end in zip(starts, endpoints, strict=True)):
        raise Qwen3500hProductionError("trajectory has a recovery gap longer than the rolling interval")
    if _require_finite(forecast.get("allocated_h100_gpu_hours"), field="forecast.allocated_h100_gpu_hours") > 500.0:
        raise Qwen3500hProductionError("trajectory forecast exceeds the 500-H100-hour cap")
    return payload


def _validate_lr_selection(source_contract: Any, path: Path) -> dict[str, Any]:
    payload = _load_json(path, label="LR selection receipt")
    if payload.get("schema") != LR_RECEIPT_SCHEMA or payload.get("status") != "selected":
        raise Qwen3500hProductionError("LR selection receipt is incomplete")
    _verify_payload_hash(payload, field="receipt_payload_sha256")
    if payload.get("contract_sha256") != source_contract.digest:
        raise Qwen3500hProductionError("LR selection belongs to another calibration contract")
    selected = _require_finite(payload.get("selected_peak_lr"), field="selected_peak_lr", minimum=0.0)
    if selected not in {float(value) for value in source_contract.payload["calibration"]["candidate_peak_lrs"]}:
        raise Qwen3500hProductionError("selected peak LR is not a registered candidate")
    candidates = payload.get("candidates")
    expected_lrs = {float(value) for value in source_contract.payload["calibration"]["candidate_peak_lrs"]}
    if not isinstance(candidates, list) or {row.get("peak_lr") for row in candidates if isinstance(row, Mapping)} != expected_lrs:
        raise Qwen3500hProductionError("LR selection does not bind all three registered probes")
    return payload


def _validate_calibration_budget(source_contract: Any, path: Path) -> dict[str, Any]:
    payload = _load_json(path, label="calibration budget receipt")
    if payload.get("schema") != CALIBRATION_BUDGET_SCHEMA or payload.get("status") != "within_cap":
        raise Qwen3500hProductionError("calibration budget receipt is incomplete or over cap")
    _verify_payload_hash(payload, field="receipt_payload_sha256")
    if payload.get("contract_sha256") != source_contract.digest:
        raise Qwen3500hProductionError("calibration budget belongs to another calibration contract")
    if _require_finite(payload.get("allocated_h100_gpu_hours"), field="allocated_h100_gpu_hours") > 48.0:
        raise Qwen3500hProductionError("calibration budget exceeds the registered 48 H100-hour cap")
    jobs = payload.get("jobs")
    if not isinstance(jobs, list):
        raise Qwen3500hProductionError("calibration budget lacks job accounting")
    successful_names: list[str] = []
    charged_failures: list[tuple[str, str, str, str]] = []
    for row in jobs:
        if not isinstance(row, Mapping):
            raise Qwen3500hProductionError("calibration budget contains an invalid job row")
        if row.get("allocated_h100_gpus") != 8:
            raise Qwen3500hProductionError("calibration budget contains a non-eight-GPU job")
        succeeded = row.get("state") == "COMPLETED" and row.get("exit_code") == "0:0"
        if succeeded:
            successful_names.append(str(row.get("job_name")))
            continue
        if row.get("charged_failed_attempt") is not True:
            raise Qwen3500hProductionError("calibration budget includes an uncharged failed job")
        charged_failures.append(
            (
                str(row.get("job_id")),
                str(row.get("job_name")),
                str(row.get("state")),
                str(row.get("exit_code")),
            )
        )
    if charged_failures:
        declared = payload.get("charged_failed_attempts")
        if not isinstance(declared, list):
            raise Qwen3500hProductionError("calibration budget omits its charged failed attempts")
        declared_failures = {
            (
                str(row.get("job_id")),
                str(row.get("job_name")),
                str(row.get("state")),
                str(row.get("exit_code")),
            )
            for row in declared
            if isinstance(row, Mapping)
        }
        if set(charged_failures) != declared_failures:
            raise Qwen3500hProductionError("calibration budget has inconsistent charged failed attempts")
    required = {
        "qwen3-prod-startup16",
        "qwen3-prod-throughput512-a",
        "qwen3-prod-throughput512-b",
        "qwen3-prod-lr150",
        "qwen3-prod-lr200",
        "qwen3-prod-lr300",
        "qwen3-prod-checkpoint-save",
        "qwen3-prod-checkpoint-resume",
    }
    if not required.issubset(set(successful_names)) or successful_names.count("qwen3-prod-byte-eval") < 3:
        raise Qwen3500hProductionError("calibration budget does not account for every registered GPU gate")
    return payload


def _validate_calibration_source_lock(source_contract: Any, path: Path) -> dict[str, Any]:
    """Validate the sealed calibration-source identity without rehashing later code.

    Calibration evidence remains valid after the separate 500-hour launcher is
    added.  Rehashing every old source file here would incorrectly require the
    calibration lock to describe the later production implementation; instead
    the final contract records its own fresh source lock.
    """

    payload = _load_json(path, label="calibration source lock")
    if payload.get("schema") != CALIBRATION_SOURCE_LOCK_SCHEMA:
        raise Qwen3500hProductionError("unsupported calibration source-lock schema")
    _verify_payload_hash(payload, field="source_lock_payload_sha256")
    if payload.get("contract_sha256") != source_contract.digest:
        raise Qwen3500hProductionError("calibration source lock belongs to another contract")
    if not isinstance(payload.get("files"), Mapping) or not payload["files"]:
        raise Qwen3500hProductionError("calibration source lock has no frozen files")
    return payload


def _validate_health(source_contract: Any, path: Path, *, phase: str, start: int, end: int) -> dict[str, Any]:
    payload = _load_json(path, label=f"{phase} training health receipt")
    if payload.get("schema") != TRAINING_HEALTH_SCHEMA or payload.get("status") != "complete":
        raise Qwen3500hProductionError(f"{phase} health receipt is incomplete")
    _verify_payload_hash(payload, field="receipt_payload_sha256")
    if payload.get("contract_sha256") != source_contract.digest:
        raise Qwen3500hProductionError(f"{phase} health receipt belongs to another calibration contract")
    if payload.get("phase") != phase or payload.get("expected_start_step") != start or payload.get("expected_end_step") != end:
        raise Qwen3500hProductionError(f"{phase} health receipt has the wrong boundary")
    for key in ("zero_skipped_steps", "zero_nan_inf", "zero_routed_token_drops"):
        if payload.get(key) is not True:
            raise Qwen3500hProductionError(f"{phase} health gate failed: {key}")
    return payload


def _validate_checkpoint_audit(
    path: Path, *, step: int, consumed_samples: int, label: str, allow_later_latest: bool = False
) -> dict[str, Any]:
    payload = _load_json(path, label=label)
    if payload.get("valid_full_state") is not True:
        raise Qwen3500hProductionError(f"{label} does not prove a valid full-state checkpoint")
    if payload.get("selected_step") != step or payload.get("train_state_step") != step:
        raise Qwen3500hProductionError(f"{label} checkpoint step is not {step}")
    latest = payload.get("latest_step")
    if not allow_later_latest and latest != step:
        raise Qwen3500hProductionError(f"{label} latest checkpoint step is not {step}")
    if allow_later_latest and (not isinstance(latest, int) or latest < step):
        raise Qwen3500hProductionError(f"{label} latest checkpoint precedes {step}")
    if payload.get("consumed_train_samples") != consumed_samples or payload.get("scheduler_num_steps") != consumed_samples:
        raise Qwen3500hProductionError(f"{label} consumed-sample/scheduler state is not exact")
    return payload


def build_recovery_gate(
    source_contract: Any,
    *,
    checkpoint_save_health: Path,
    checkpoint_save_audit: Path,
    checkpoint_resume_health: Path,
    checkpoint_resume_audit: Path,
    requested_resume_audit: Path,
) -> dict[str, Any]:
    """Bind the full-state 64 -> 80 recovery proof before production launch."""

    _validate_health(source_contract, checkpoint_save_health, phase="checkpoint_save", start=0, end=64)
    _validate_checkpoint_audit(
        checkpoint_save_audit, step=64, consumed_samples=64 * 64, label="checkpoint-save audit"
    )
    _validate_health(source_contract, checkpoint_resume_health, phase="checkpoint_resume", start=64, end=80)
    _validate_checkpoint_audit(
        checkpoint_resume_audit, step=80, consumed_samples=80 * 64, label="checkpoint-resume audit"
    )
    _validate_checkpoint_audit(
        requested_resume_audit,
        step=64,
        consumed_samples=64 * 64,
        label="requested-resume audit",
        allow_later_latest=True,
    )
    artifacts = {
        "checkpoint_save_health": checkpoint_save_health.resolve(),
        "checkpoint_save_audit": checkpoint_save_audit.resolve(),
        "checkpoint_resume_health": checkpoint_resume_health.resolve(),
        "checkpoint_resume_audit": checkpoint_resume_audit.resolve(),
        "requested_resume_audit": requested_resume_audit.resolve(),
    }
    payload: dict[str, Any] = {
        "schema": RECOVERY_GATE_SCHEMA,
        "status": "passed",
        "run_id": source_contract.run_id,
        "source_calibration_contract_sha256": source_contract.digest,
        "recovery_boundary": {"save_step": 64, "resume_start_step": 64, "resume_end_step": 80},
        "artifacts": {
            key: {"path": str(path), "sha256": sha256_file(path)} for key, path in artifacts.items()
        },
    }
    payload["receipt_payload_sha256"] = payload_sha256(payload)
    return payload


def _validate_recovery_gate(source_contract: Any, path: Path) -> dict[str, Any]:
    payload = _load_json(path, label="recovery gate receipt")
    if payload.get("schema") != RECOVERY_GATE_SCHEMA or payload.get("status") != "passed":
        raise Qwen3500hProductionError("recovery gate receipt is incomplete")
    _verify_payload_hash(payload, field="receipt_payload_sha256")
    if payload.get("source_calibration_contract_sha256") != source_contract.digest:
        raise Qwen3500hProductionError("recovery gate belongs to another calibration contract")
    boundary = payload.get("recovery_boundary")
    if boundary != {"save_step": 64, "resume_start_step": 64, "resume_end_step": 80}:
        raise Qwen3500hProductionError("recovery gate has an unexpected checkpoint boundary")
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise Qwen3500hProductionError("recovery gate lacks its evidence artifacts")
    for key in (
        "checkpoint_save_health",
        "checkpoint_save_audit",
        "checkpoint_resume_health",
        "checkpoint_resume_audit",
        "requested_resume_audit",
    ):
        _artifact(path.parent, artifacts, key, label=f"recovery.{key}")
    return payload


def materialize_contract(
    *,
    source_contract_path: Path,
    trajectory_path: Path,
    lr_selection_path: Path,
    calibration_budget_path: Path,
    recovery_gate_path: Path,
    output_root: Path,
    checkpoint_root: Path,
    output_contract: Path,
    segment_wall_seconds: int = 21_600,
) -> Path:
    """Create the only contract permitted to launch Qwen's 500-hour trajectory."""

    source = load_calibration_contract(source_contract_path.resolve())
    trajectory_path = trajectory_path.resolve()
    lr_selection_path = lr_selection_path.resolve()
    calibration_budget_path = calibration_budget_path.resolve()
    recovery_gate_path = recovery_gate_path.resolve()
    trajectory = _validate_trajectory(source, trajectory_path)
    selection = _validate_lr_selection(source, lr_selection_path)
    _validate_calibration_budget(source, calibration_budget_path)
    _validate_recovery_gate(source, recovery_gate_path)
    calibration_lock_path = _resolve(
        source.repo_root, source.payload["artifacts"].get("source_lock"), field="calibration.artifacts.source_lock"
    )
    _validate_calibration_source_lock(source, calibration_lock_path)
    if segment_wall_seconds <= 0 or segment_wall_seconds > 43_200:
        raise Qwen3500hProductionError("segment walltime must be in (0, 43200] seconds")
    forecast = trajectory["forecast"]
    max_segment_seconds = _require_finite(
        forecast.get("maximum_segment_productive_wall_seconds"),
        field="forecast.maximum_segment_productive_wall_seconds",
    )
    if max_segment_seconds >= segment_wall_seconds:
        raise Qwen3500hProductionError("production segment walltime has no room for checkpoint overhead")
    source_payload = source.payload
    trajectory_body = trajectory["trajectory"]
    final_step = int(trajectory_body["final_step"])
    tokens_per_step = int(trajectory_body["tokens_per_step"])
    raw_validation_path = _resolve(
        source.repo_root,
        source_payload["artifacts"].get("raw_byte_validation_manifest"),
        field="calibration.artifacts.raw_byte_validation_manifest",
    )
    raw_validation = _load_json(raw_validation_path, label="sealed raw-byte validation manifest")
    if raw_validation.get("contract_sha256") != source.digest:
        raise Qwen3500hProductionError("raw-byte validation manifest belongs to another calibration contract")
    _verify_payload_hash(raw_validation, field="manifest_payload_sha256")
    output_root = output_root.resolve()
    checkpoint_root = checkpoint_root.resolve()
    contract_path = output_contract.resolve()
    repo_root = find_repo_root(contract_path)
    if contract_path.exists():
        raise Qwen3500hProductionError(f"refusing to overwrite production contract: {contract_path}")
    immutable = trajectory_body.get("immutable_checkpoint_steps")
    if not isinstance(immutable, Mapping):
        raise Qwen3500hProductionError("trajectory lacks immutable checkpoint steps")
    payload: dict[str, Any] = {
        "schema": CONTRACT_SCHEMA,
        "state": "frozen_ready_for_segmented_500h_launch",
        "run_id": "stage2_qwen3_l33_native_k200_500h_8h100_v1",
        "purpose": "Scientifically matched equal-500-allocated-H100-GPU-hour Qwen Stage-2 recipe-family trajectory.",
        "source_calibration_contract": {"path": str(source.path), "sha256": source.digest},
        "authority": {
            "stage1_5_decision": source_payload["authority"]["stage1_5_decision"],
            "stage2_decision": source_payload["authority"]["stage2_decision"],
            "endpoint_reconciliation": "docs/records/stage2_qwen3_500h_endpoint_reconciliation_2026-08-16.md",
        },
        "artifacts": {
            "output_root": str(output_root),
            "production_checkpoint_root": str(checkpoint_root),
            "source_lock": str(output_root / "source_lock.json"),
            "trajectory_plan": {"path": str(trajectory_path), "sha256": sha256_file(trajectory_path)},
            "lr_selection": {"path": str(lr_selection_path), "sha256": sha256_file(lr_selection_path)},
            "calibration_budget": {"path": str(calibration_budget_path), "sha256": sha256_file(calibration_budget_path)},
            "recovery_gate": {"path": str(recovery_gate_path), "sha256": sha256_file(recovery_gate_path)},
            "calibration_source_lock": {
                "path": str(calibration_lock_path),
                "sha256": sha256_file(calibration_lock_path),
            },
            "raw_byte_validation_manifest": {
                "path": str(raw_validation_path),
                "sha256": sha256_file(raw_validation_path),
            },
        },
        "reservation": {
            **source_payload["reservation"],
            "segment_wall_seconds": segment_wall_seconds,
            "segment_walltime": f"{segment_wall_seconds // 3600:02d}:{(segment_wall_seconds % 3600) // 60:02d}:00",
        },
        "model": source_payload["model"],
        "systems": source_payload["systems"],
        "data_contract": source_payload["data_contract"],
        "token_contract": {
            "global_batch_size": source_payload["token_contract"]["global_batch_size"],
            "micro_batch_size": source_payload["token_contract"]["micro_batch_size"],
            "tokens_per_optimizer_step": tokens_per_step,
            "final_step": final_step,
            "final_actual_tokens": final_step * tokens_per_step,
            "rounding_policy": "Loss-blind throughput-calibrated floor to a legal GBS64 step divisible by 20 for exact quarters and the 80/20 WSD split.",
        },
        "schedule": {
            "lr_decay_style": "WSD",
            "lr_wsd_decay_style": "minus_sqrt",
            "peak_lr": float(selection["selected_peak_lr"]),
            "minimum_lr_ratio": source_payload["schedule"]["minimum_lr_ratio"],
            "warmup_iters": int(trajectory_body["warmup_iters"]),
            "wsd_cooldown_iters": int(trajectory_body["wsd_cooldown_iters"]),
        },
        "checkpoints": {
            "rolling_interval_steps": int(trajectory_body["rolling_checkpoint_interval_steps"]),
            "rolling_retention": 2,
            "immutable_steps": dict(immutable),
            "segment_end_steps": list(trajectory_body["segment_end_steps"]),
        },
        "physical_accounting": {
            "meter": trajectory["meter"],
            "target_h100_gpu_hours": 500.0,
            "forecast": forecast,
            "selection_rule": "last completed optimizer update plus synchronous full-state checkpoint at or below the calibrated 500-H100-hour cap",
        },
        "comparison_contract": source_payload["comparison_contract"],
        "failure_policy": source_payload["failure_policy"],
        "source_lock_paths": [
            str(contract_path.relative_to(repo_root)),
            "scripts/slurm/submit_qwen3_merlin_phase2_2node_500h.sh",
            "scripts/slurm/run_qwen3_raw_byte_eval.sh",
            "src/multilingual_megatron/experiments/studies/qwen3/budget_production.py",
            "src/multilingual_megatron/experiments/studies/qwen3/budget_trajectory.py",
            "src/multilingual_megatron/experiments/studies/qwen3/budget_overhead.py",
            "src/multilingual_megatron/experiments/studies/qwen3/production.py",
            "src/multilingual_megatron/pipeline/backends/megatron_bridge/run_megatron_bridge_training.py",
            "src/multilingual_megatron/pipeline/backends/megatron_bridge/run_study_bridge_recipe.py",
            "src/multilingual_megatron/pipeline/backends/megatron_bridge/study_bridge_recipes.py",
            "src/multilingual_megatron/pipeline/stages/final_loss/raw_byte_checkpoint_eval.py",
            "src/multilingual_megatron/pipeline/stages/training/checkpoint_state.py",
        ],
    }
    payload["contract_payload_sha256"] = payload_sha256(payload)
    return _write_new_json(contract_path, payload)


def validate_contract(contract: Production500hContract) -> None:
    payload = contract.payload
    if payload.get("schema") != CONTRACT_SCHEMA:
        raise Qwen3500hProductionError(f"unsupported 500-hour Qwen contract schema: {payload.get('schema')!r}")
    _verify_payload_hash(payload, field="contract_payload_sha256")
    source = _load_calibration_reference(contract.repo_root, payload)
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise Qwen3500hProductionError("500-hour production contract lacks artifacts")
    trajectory_path = _artifact(contract.repo_root, artifacts, "trajectory_plan", label="trajectory")
    selection_path = _artifact(contract.repo_root, artifacts, "lr_selection", label="LR selection")
    budget_path = _artifact(contract.repo_root, artifacts, "calibration_budget", label="calibration budget")
    recovery_path = _artifact(contract.repo_root, artifacts, "recovery_gate", label="recovery gate")
    calibration_lock_path = _artifact(
        contract.repo_root, artifacts, "calibration_source_lock", label="calibration source lock"
    )
    raw_validation_path = _artifact(
        contract.repo_root, artifacts, "raw_byte_validation_manifest", label="raw-byte validation"
    )
    trajectory = _validate_trajectory(source, trajectory_path)
    selection = _validate_lr_selection(source, selection_path)
    _validate_calibration_budget(source, budget_path)
    _validate_recovery_gate(source, recovery_path)
    _validate_calibration_source_lock(source, calibration_lock_path)
    raw_validation = _load_json(raw_validation_path, label="raw-byte validation manifest")
    if raw_validation.get("contract_sha256") != source.digest:
        raise Qwen3500hProductionError("500-hour raw-byte validation belongs to another calibration contract")
    _verify_payload_hash(raw_validation, field="manifest_payload_sha256")
    for inherited in ("model", "systems", "data_contract"):
        if payload.get(inherited) != source.payload.get(inherited):
            raise Qwen3500hProductionError(f"500-hour contract changes frozen {inherited}")
    token = payload.get("token_contract")
    schedule = payload.get("schedule")
    checkpoints = payload.get("checkpoints")
    reservation = payload.get("reservation")
    accounting = payload.get("physical_accounting")
    if not all(isinstance(item, Mapping) for item in (token, schedule, checkpoints, reservation, accounting)):
        raise Qwen3500hProductionError("500-hour contract lacks a required planning section")
    assert isinstance(token, Mapping) and isinstance(schedule, Mapping) and isinstance(checkpoints, Mapping)
    assert isinstance(reservation, Mapping) and isinstance(accounting, Mapping)
    final_step = _require_nonnegative_integer(token.get("final_step"), field="token_contract.final_step", minimum=20)
    if final_step != int(trajectory["trajectory"]["final_step"]) or final_step % 20:
        raise Qwen3500hProductionError("500-hour final step differs from its calibrated trajectory")
    tokens_per_step = _require_nonnegative_integer(
        token.get("tokens_per_optimizer_step"), field="token_contract.tokens_per_optimizer_step", minimum=1
    )
    if tokens_per_step != int(source.payload["token_contract"]["tokens_per_optimizer_step"]):
        raise Qwen3500hProductionError("500-hour tokens-per-step differs from calibration")
    if token.get("final_actual_tokens") != final_step * tokens_per_step:
        raise Qwen3500hProductionError("500-hour final token total is inconsistent")
    if schedule.get("peak_lr") != selection.get("selected_peak_lr"):
        raise Qwen3500hProductionError("500-hour peak LR differs from the selected calibration receipt")
    if schedule.get("lr_decay_style") != "WSD" or schedule.get("lr_wsd_decay_style") != "minus_sqrt":
        raise Qwen3500hProductionError("500-hour production requires WSD minus_sqrt")
    if schedule.get("wsd_cooldown_iters") != final_step // 5:
        raise Qwen3500hProductionError("500-hour WSD cooldown is not exactly 20 percent")
    if checkpoints.get("rolling_interval_steps") != 7000 or checkpoints.get("rolling_retention") != 2:
        raise Qwen3500hProductionError("500-hour checkpoint recovery policy drift")
    if checkpoints.get("immutable_steps") != trajectory["trajectory"]["immutable_checkpoint_steps"]:
        raise Qwen3500hProductionError("500-hour immutable checkpoints differ from the calibrated trajectory")
    if checkpoints.get("segment_end_steps") != trajectory["trajectory"]["segment_end_steps"]:
        raise Qwen3500hProductionError("500-hour segment sequence differs from the calibrated trajectory")
    if reservation.get("segment_wall_seconds") != 21_600:
        raise Qwen3500hProductionError("500-hour production requires the registered 6-hour segment walltime")
    if _require_finite(accounting.get("target_h100_gpu_hours"), field="physical_accounting.target_h100_gpu_hours") != 500.0:
        raise Qwen3500hProductionError("500-hour contract has the wrong physical budget")
    if not contract.output_root.is_absolute() or not contract.checkpoint_root.is_absolute():
        raise Qwen3500hProductionError("500-hour artifact roots must resolve absolutely")


def load_contract(path: Path) -> Production500hContract:
    resolved = path.resolve()
    payload = _load_json(resolved, label="500-hour Qwen production contract")
    contract = Production500hContract(
        path=resolved,
        repo_root=find_repo_root(resolved),
        payload=payload,
        digest=sha256_file(resolved),
    )
    validate_contract(contract)
    return contract


def create_source_lock(contract: Production500hContract, output_path: Path | None = None) -> Path:
    destination = (output_path or contract.output_root / "source_lock.json").resolve()
    authority = contract.payload.get("source_lock_paths")
    if not isinstance(authority, list) or not authority:
        raise Qwen3500hProductionError("source_lock_paths must be a non-empty list")
    files: dict[str, str] = {}
    for raw in authority:
        path = _resolve(contract.repo_root, raw, field="source_lock_paths")
        if not path.is_file():
            raise Qwen3500hProductionError(f"source lock path is not a file: {path}")
        files[str(path.relative_to(contract.repo_root))] = sha256_file(path)
    bridge_root = contract.repo_root / "external" / "Megatron-Bridge"
    payload: dict[str, Any] = {
        "schema": SOURCE_LOCK_SCHEMA,
        "run_id": contract.payload["run_id"],
        "contract_path": str(contract.path),
        "contract_sha256": contract.digest,
        "source_calibration_lock_schema": CALIBRATION_SOURCE_LOCK_SCHEMA,
        "repo_git_head": _git_value(contract.repo_root, "rev-parse", "HEAD"),
        "repo_diff_sha256": hashlib.sha256(
            subprocess.run(
                ["git", "-C", str(contract.repo_root), "diff", "--binary"], capture_output=True, check=True
            ).stdout
        ).hexdigest(),
        "bridge_git_head": _git_value(bridge_root, "rev-parse", "HEAD"),
        "files": files,
    }
    payload["source_lock_payload_sha256"] = payload_sha256(payload)
    return _write_new_json(destination, payload)


def verify_source_lock(path: Path) -> None:
    lock = _load_json(path.resolve(), label="500-hour Qwen source lock")
    if lock.get("schema") != SOURCE_LOCK_SCHEMA:
        raise Qwen3500hProductionError("unsupported 500-hour Qwen source lock schema")
    _verify_payload_hash(lock, field="source_lock_payload_sha256")
    repo_root = find_repo_root(path.resolve())
    files = lock.get("files")
    if not isinstance(files, Mapping) or not files:
        raise Qwen3500hProductionError("500-hour source lock contains no files")
    for raw, expected in files.items():
        candidate = (repo_root / str(raw)).resolve()
        if not candidate.is_file() or sha256_file(candidate) != _require_sha(expected, field=f"source lock {raw}"):
            raise Qwen3500hProductionError(f"500-hour source lock drift: {candidate}")


def _segment_boundaries(contract: Production500hContract) -> tuple[int, ...]:
    checkpoints = contract.payload["checkpoints"]
    boundaries = checkpoints.get("segment_end_steps")
    if not isinstance(boundaries, list) or not boundaries:
        raise Qwen3500hProductionError("contract lacks segment boundaries")
    return tuple(int(value) for value in boundaries)


def _receipt_path_for_end(contract: Production500hContract, end_step: int) -> Path:
    boundaries = _segment_boundaries(contract)
    index = boundaries.index(end_step)
    start = 0 if index == 0 else boundaries[index - 1]
    return contract.output_root / "segments" / f"segment_{start:07d}_{end_step:07d}" / "segment_receipt.json"


def _load_segment_receipt(contract: Production500hContract, path: Path) -> dict[str, Any]:
    payload = _load_json(path, label="production segment receipt")
    if payload.get("schema") != SEGMENT_RECEIPT_SCHEMA or payload.get("status") != "complete":
        raise Qwen3500hProductionError(f"incomplete segment receipt: {path}")
    _verify_payload_hash(payload, field="receipt_payload_sha256")
    if payload.get("contract_sha256") != contract.digest:
        raise Qwen3500hProductionError(f"segment receipt belongs to another production contract: {path}")
    return payload


def write_next_segment_spec(contract: Production500hContract, output_path: Path) -> Path:
    """Freeze the one legal next segment; reject missing previous evidence."""

    checkpoint_root = contract.checkpoint_root
    pointer = checkpoint_root / "latest_checkpointed_iteration.txt"
    if pointer.exists():
        try:
            start = int(pointer.read_text(encoding="utf-8").strip())
        except ValueError as exc:
            raise Qwen3500hProductionError("invalid production checkpoint pointer") from exc
    else:
        start = 0
        if checkpoint_root.exists() and any(checkpoint_root.iterdir()):
            raise Qwen3500hProductionError("non-empty production checkpoint root lacks latest pointer")
    boundaries = _segment_boundaries(contract)
    if start == boundaries[-1]:
        raise Qwen3500hProductionError("the 500-hour production trajectory is already complete")
    if start and start not in boundaries:
        raise Qwen3500hProductionError("checkpoint pointer is not an approved segment boundary")
    if start:
        previous = _load_segment_receipt(contract, _receipt_path_for_end(contract, start))
        if previous.get("end_step") != start:
            raise Qwen3500hProductionError("previous segment receipt does not bind the checkpoint pointer")
    try:
        end = next(step for step in boundaries if step > start)
    except StopIteration as exc:
        raise Qwen3500hProductionError("no legal next segment") from exc
    rolling = int(contract.payload["checkpoints"]["rolling_interval_steps"])
    immutable = contract.payload["checkpoints"]["immutable_steps"]
    if not isinstance(immutable, Mapping):
        raise Qwen3500hProductionError("contract immutable checkpoints are invalid")
    immutable_labels = sorted(str(label) for label, step in immutable.items() if step == end)
    phase = f"segment_{start:07d}_{end:07d}"
    segment_root = contract.output_root / "segments" / phase
    payload: dict[str, Any] = {
        "schema": SEGMENT_SPEC_SCHEMA,
        "contract_path": str(contract.path),
        "contract_sha256": contract.digest,
        "start_step": start,
        "end_step": end,
        "expected_consumed_samples": end * int(contract.payload["token_contract"]["global_batch_size"]),
        "save_interval": rolling if end % rolling == 0 else end,
        "checkpoint_kind": "immutable" if immutable_labels else "rolling",
        "immutable_labels": immutable_labels,
        "phase": phase,
        "output_dir": str(segment_root),
        "checkpoint_root": str(checkpoint_root),
        "resume": {
            "enabled": start > 0,
            "step": start if start else None,
            "consumed_samples": start * int(contract.payload["token_contract"]["global_batch_size"]),
        },
    }
    payload["spec_payload_sha256"] = payload_sha256(payload)
    return _write_new_json(output_path.resolve(), payload)


def load_segment_spec(contract: Production500hContract, path: Path) -> dict[str, Any]:
    payload = _load_json(path.resolve(), label="500-hour segment spec")
    if payload.get("schema") != SEGMENT_SPEC_SCHEMA:
        raise Qwen3500hProductionError("unsupported 500-hour segment spec schema")
    _verify_payload_hash(payload, field="spec_payload_sha256")
    if payload.get("contract_sha256") != contract.digest:
        raise Qwen3500hProductionError("segment spec belongs to another 500-hour contract")
    start = _require_nonnegative_integer(payload.get("start_step"), field="segment.start_step")
    end = _require_nonnegative_integer(payload.get("end_step"), field="segment.end_step", minimum=1)
    boundaries = _segment_boundaries(contract)
    if end not in boundaries or start not in (0, *boundaries) or start >= end:
        raise Qwen3500hProductionError("segment spec has an invalid boundary")
    if end != next(step for step in boundaries if step > start):
        raise Qwen3500hProductionError("segment spec skips an approved recovery/readout boundary")
    expected_samples = end * int(contract.payload["token_contract"]["global_batch_size"])
    if payload.get("expected_consumed_samples") != expected_samples:
        raise Qwen3500hProductionError("segment spec consumed-sample target drift")
    if _resolve(path.parent, payload.get("checkpoint_root"), field="segment.checkpoint_root") != contract.checkpoint_root:
        raise Qwen3500hProductionError("segment spec uses another checkpoint root")
    return payload


def assemble_segment_receipt(
    contract: Production500hContract,
    *,
    spec_path: Path,
    training_health_path: Path,
    checkpoint_audit_path: Path,
    output_path: Path,
) -> Path:
    """Join native training telemetry and an audited full state for one segment."""

    spec = load_segment_spec(contract, spec_path)
    source = _load_calibration_reference(contract.repo_root, contract.payload)
    start, end = int(spec["start_step"]), int(spec["end_step"])
    health = _validate_health(source, training_health_path, phase=str(spec["phase"]), start=start, end=end)
    audit = _validate_checkpoint_audit(
        checkpoint_audit_path,
        step=end,
        consumed_samples=int(spec["expected_consumed_samples"]),
        label="production segment checkpoint audit",
    )
    payload: dict[str, Any] = {
        "schema": SEGMENT_RECEIPT_SCHEMA,
        "status": "complete",
        "run_id": contract.payload["run_id"],
        "contract_sha256": contract.digest,
        "spec": {"path": str(spec_path.resolve()), "sha256": sha256_file(spec_path.resolve())},
        "start_step": start,
        "end_step": end,
        "checkpoint_kind": spec["checkpoint_kind"],
        "immutable_labels": spec["immutable_labels"],
        "training_health": {"path": str(training_health_path.resolve()), "sha256": sha256_file(training_health_path.resolve())},
        "checkpoint_audit": {"path": str(checkpoint_audit_path.resolve()), "sha256": sha256_file(checkpoint_audit_path.resolve())},
        "zero_skipped_steps": health["zero_skipped_steps"],
        "zero_nan_inf": health["zero_nan_inf"],
        "zero_routed_token_drops": health["zero_routed_token_drops"],
        "valid_full_state": audit["valid_full_state"],
    }
    payload["receipt_payload_sha256"] = payload_sha256(payload)
    return _write_new_json(output_path.resolve(), payload)


def _existing_checkpoint_steps(root: Path) -> set[int]:
    steps: set[int] = set()
    if not root.is_dir():
        return steps
    for candidate in root.iterdir():
        if not candidate.is_dir() or not candidate.name.startswith("iter_"):
            continue
        suffix = candidate.name.removeprefix("iter_")
        if suffix.isdigit():
            steps.add(int(suffix))
    return steps


def prune_rolling_checkpoints(
    contract: Production500hContract,
    *,
    segment_receipt_path: Path,
    output_path: Path,
    apply: bool,
) -> Path:
    """Keep two verified rolling states without ever deleting scientific readouts."""

    latest_receipt = _load_segment_receipt(contract, segment_receipt_path)
    latest = _require_nonnegative_integer(latest_receipt.get("end_step"), field="segment receipt end_step", minimum=1)
    root = contract.checkpoint_root
    pointer = root / "latest_checkpointed_iteration.txt"
    if not pointer.is_file() or pointer.read_text(encoding="utf-8").strip() != str(latest):
        raise Qwen3500hProductionError("checkpoint pointer does not match the just-audited segment")
    present = _existing_checkpoint_steps(root)
    if latest not in present:
        raise Qwen3500hProductionError("latest audited checkpoint directory is missing")
    immutable = contract.payload["checkpoints"]["immutable_steps"]
    assert isinstance(immutable, Mapping)
    protected = {int(step) for step in immutable.values() if int(step) <= latest}
    rolling_interval = int(contract.payload["checkpoints"]["rolling_interval_steps"])
    rolling = sorted(step for step in present if step % rolling_interval == 0 and step not in protected)
    retained = set(rolling[-int(contract.payload["checkpoints"]["rolling_retention"]):])
    deleted = sorted(set(rolling) - retained)
    for step in sorted(protected | retained):
        if step not in present:
            raise Qwen3500hProductionError(f"required retained checkpoint is missing: {step}")
        receipt = _load_segment_receipt(contract, _receipt_path_for_end(contract, step))
        if receipt.get("end_step") != step or receipt.get("valid_full_state") is not True:
            raise Qwen3500hProductionError(f"retained checkpoint lacks a valid full-state receipt: {step}")
    for step in deleted:
        receipt = _load_segment_receipt(contract, _receipt_path_for_end(contract, step))
        if receipt.get("end_step") != step or receipt.get("valid_full_state") is not True:
            raise Qwen3500hProductionError(f"rolling checkpoint is unsafe to prune: {step}")
    if latest in deleted or protected & set(deleted):
        raise Qwen3500hProductionError("retention calculation would delete the latest or an immutable checkpoint")
    if apply:
        for step in deleted:
            target = _checkpoint_dir(root, step)
            if not target.is_dir():
                raise Qwen3500hProductionError(f"checkpoint to prune disappeared: {target}")
            shutil.rmtree(target)
    payload: dict[str, Any] = {
        "schema": RETENTION_RECEIPT_SCHEMA,
        "status": "applied" if apply else "planned",
        "run_id": contract.payload["run_id"],
        "contract_sha256": contract.digest,
        "segment_receipt": {"path": str(segment_receipt_path.resolve()), "sha256": sha256_file(segment_receipt_path.resolve())},
        "checkpoint_root": str(root),
        "latest_step": latest,
        "immutable_retained_steps": sorted(protected),
        "rolling_retained_steps": sorted(retained),
        "rolling_pruned_steps": deleted,
    }
    payload["receipt_payload_sha256"] = payload_sha256(payload)
    return _write_new_json(output_path.resolve(), payload)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    materialize = subparsers.add_parser("materialize-contract")
    materialize.add_argument("--source-contract", type=Path, required=True)
    materialize.add_argument("--trajectory", type=Path, required=True)
    materialize.add_argument("--lr-selection", type=Path, required=True)
    materialize.add_argument("--calibration-budget", type=Path, required=True)
    materialize.add_argument("--recovery-gate", type=Path, required=True)
    materialize.add_argument("--output-root", type=Path, required=True)
    materialize.add_argument("--checkpoint-root", type=Path, required=True)
    materialize.add_argument("--output", type=Path, required=True)
    materialize.add_argument("--segment-wall-seconds", type=int, default=21_600)
    validate = subparsers.add_parser("validate")
    validate.add_argument("--contract", type=Path, required=True)
    recovery = subparsers.add_parser("write-recovery-gate")
    recovery.add_argument("--source-contract", type=Path, required=True)
    recovery.add_argument("--checkpoint-save-health", type=Path, required=True)
    recovery.add_argument("--checkpoint-save-audit", type=Path, required=True)
    recovery.add_argument("--checkpoint-resume-health", type=Path, required=True)
    recovery.add_argument("--checkpoint-resume-audit", type=Path, required=True)
    recovery.add_argument("--requested-resume-audit", type=Path, required=True)
    recovery.add_argument("--output", type=Path, required=True)
    source = subparsers.add_parser("create-source-lock")
    source.add_argument("--contract", type=Path, required=True)
    source.add_argument("--output", type=Path, default=None)
    verify_source = subparsers.add_parser("verify-source-lock")
    verify_source.add_argument("--path", type=Path, required=True)
    next_segment = subparsers.add_parser("write-next-segment-spec")
    next_segment.add_argument("--contract", type=Path, required=True)
    next_segment.add_argument("--output", type=Path, required=True)
    receipt = subparsers.add_parser("assemble-segment-receipt")
    receipt.add_argument("--contract", type=Path, required=True)
    receipt.add_argument("--spec", type=Path, required=True)
    receipt.add_argument("--training-health", type=Path, required=True)
    receipt.add_argument("--checkpoint-audit", type=Path, required=True)
    receipt.add_argument("--output", type=Path, required=True)
    retention = subparsers.add_parser("prune-rolling")
    retention.add_argument("--contract", type=Path, required=True)
    retention.add_argument("--segment-receipt", type=Path, required=True)
    retention.add_argument("--output", type=Path, required=True)
    retention.add_argument("--apply", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "materialize-contract":
            result = materialize_contract(
                source_contract_path=args.source_contract,
                trajectory_path=args.trajectory,
                lr_selection_path=args.lr_selection,
                calibration_budget_path=args.calibration_budget,
                recovery_gate_path=args.recovery_gate,
                output_root=args.output_root,
                checkpoint_root=args.checkpoint_root,
                output_contract=args.output,
                segment_wall_seconds=args.segment_wall_seconds,
            )
        elif args.command == "write-recovery-gate":
            source = load_calibration_contract(args.source_contract.resolve())
            result = _write_new_json(
                args.output.resolve(),
                build_recovery_gate(
                    source,
                    checkpoint_save_health=args.checkpoint_save_health,
                    checkpoint_save_audit=args.checkpoint_save_audit,
                    checkpoint_resume_health=args.checkpoint_resume_health,
                    checkpoint_resume_audit=args.checkpoint_resume_audit,
                    requested_resume_audit=args.requested_resume_audit,
                ),
            )
        elif args.command == "validate":
            contract = load_contract(args.contract)
            print(json.dumps({"status": "valid", "contract": str(contract.path), "sha256": contract.digest}, sort_keys=True))
            return 0
        elif args.command == "create-source-lock":
            result = create_source_lock(load_contract(args.contract), args.output)
        elif args.command == "verify-source-lock":
            verify_source_lock(args.path)
            print(json.dumps({"status": "valid", "source_lock": str(args.path.resolve())}, sort_keys=True))
            return 0
        elif args.command == "write-next-segment-spec":
            result = write_next_segment_spec(load_contract(args.contract), args.output)
        elif args.command == "assemble-segment-receipt":
            result = assemble_segment_receipt(
                load_contract(args.contract),
                spec_path=args.spec,
                training_health_path=args.training_health,
                checkpoint_audit_path=args.checkpoint_audit,
                output_path=args.output,
            )
        elif args.command == "prune-rolling":
            result = prune_rolling_checkpoints(
                load_contract(args.contract),
                segment_receipt_path=args.segment_receipt,
                output_path=args.output,
                apply=args.apply,
            )
        else:  # pragma: no cover - argparse makes this unreachable.
            raise Qwen3500hProductionError(f"unknown command: {args.command}")
    except (OSError, Qwen3ProductionError, Qwen3500hProductionError) as exc:
        raise SystemExit(str(exc)) from exc
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
