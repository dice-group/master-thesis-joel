"""Write immutable, receipt-backed actual compute ledgers for Qwen 500H.

The production contract forecasts a 500 allocated-H100-GPU-hour trajectory,
but each completed segment must report two distinct measured quantities:

* allocated H100 GPU time from Slurm's top-level terminal-job accounting; and
* productive H100 GPU time estimated from the signed rank-zero iteration log.

Failed GPU allocations are charged to the former and never to the latter.  A
successful allocation counts only when its signed segment receipt, full-state
audit, and health flags all validate.  The module is reporting-only: it never
submits, cancels, or resumes Slurm work.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .budget_production import Production500hContract
from .budget_production import Qwen3500hProductionError
from .budget_production import _load_segment_receipt
from .budget_production import _write_new_json
from .budget_production import load_contract
from .production import payload_sha256
from .production import sha256_file


SCHEMA = "stage2_qwen3_l33_500h_actual_compute_ledger/v1"

_SEGMENT_JOB = re.compile(r"^qwen3-500h-segment_(?P<start>\d{7})_(?P<end>\d{7})$")
_CHARGEABLE_FAILURE_STATES = {
    "BOOT_FAIL",
    "CANCELLED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "TIMEOUT",
}


class Qwen3500hAccountingError(ValueError):
    """Raised when Slurm accounting or production evidence is incomplete."""


def _state_base(value: str) -> str:
    return value.strip().split(maxsplit=1)[0].split("+", maxsplit=1)[0]


def _parse_gpu_count(value: str) -> int:
    for item in value.split(","):
        key, separator, raw = item.partition("=")
        if separator and key.strip() in {"gres/gpu", "gpu"}:
            try:
                count = int(raw)
            except ValueError as exc:
                raise Qwen3500hAccountingError(f"invalid GPU TRES value: {item!r}") from exc
            if count <= 0:
                raise Qwen3500hAccountingError(f"non-positive GPU TRES value: {item!r}")
            return count
    raise Qwen3500hAccountingError(f"Slurm accounting has no allocated GPU TRES: {value!r}")


def parse_sacct_rows(
    text: str,
    *,
    expected_job_ids: Iterable[str],
    expected_gpus: int,
    charge_terminal_failures: bool,
) -> list[dict[str, Any]]:
    """Parse exact top-level sacct rows and charge only terminal GPU jobs."""

    wanted = {str(value) for value in expected_job_ids}
    if not wanted:
        raise Qwen3500hAccountingError("at least one production job id is required")
    found: dict[str, dict[str, Any]] = {}
    for raw_line in text.splitlines():
        if not raw_line.strip():
            continue
        fields = raw_line.strip().split("|")
        if len(fields) < 6:
            raise Qwen3500hAccountingError(f"unexpected sacct row: {raw_line!r}")
        job_id, job_name, raw_state, exit_code, elapsed_raw, alloc_tres = fields[:6]
        if job_id not in wanted:
            continue
        if job_id in found:
            raise Qwen3500hAccountingError(f"duplicate top-level sacct row for job {job_id}")
        match = _SEGMENT_JOB.fullmatch(job_name)
        if match is None:
            raise Qwen3500hAccountingError(f"job {job_id} is not a Qwen 500H segment: {job_name!r}")
        state = _state_base(raw_state)
        succeeded = state == "COMPLETED" and exit_code == "0:0"
        charged_failed_attempt = not succeeded
        if charged_failed_attempt:
            if not charge_terminal_failures:
                raise Qwen3500hAccountingError(
                    f"production job {job_id} is not a successful receipt: {raw_state}/{exit_code}"
                )
            if state not in _CHARGEABLE_FAILURE_STATES:
                raise Qwen3500hAccountingError(
                    f"production job {job_id} is not a chargeable terminal failure: {raw_state}/{exit_code}"
                )
        try:
            elapsed_seconds = int(elapsed_raw)
        except ValueError as exc:
            raise Qwen3500hAccountingError(
                f"invalid elapsed seconds for job {job_id}: {elapsed_raw!r}"
            ) from exc
        if elapsed_seconds <= 0:
            raise Qwen3500hAccountingError(f"non-positive elapsed seconds for job {job_id}")
        allocated_gpus = _parse_gpu_count(alloc_tres)
        if allocated_gpus != expected_gpus:
            raise Qwen3500hAccountingError(
                f"production job {job_id} allocated {allocated_gpus} GPUs, expected {expected_gpus}"
            )
        start, end = int(match.group("start")), int(match.group("end"))
        found[job_id] = {
            "job_id": job_id,
            "job_name": job_name,
            "state": state,
            "exit_code": exit_code,
            "elapsed_seconds": elapsed_seconds,
            "allocated_h100_gpus": allocated_gpus,
            "allocated_h100_gpu_seconds": float(elapsed_seconds * allocated_gpus),
            "allocated_h100_gpu_hours": float(elapsed_seconds * allocated_gpus) / 3600.0,
            "start_step": start,
            "end_step": end,
            "charged_failed_attempt": charged_failed_attempt,
        }
    missing = sorted(wanted - set(found), key=int)
    if missing:
        raise Qwen3500hAccountingError("sacct is missing expected production rows: " + ", ".join(missing))
    return [found[job_id] for job_id in sorted(found, key=int)]


def _load_json(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise Qwen3500hAccountingError(f"missing {label}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise Qwen3500hAccountingError(f"invalid JSON in {label}: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise Qwen3500hAccountingError(f"{label} must be a JSON object: {path}")
    return payload


def _require_positive_number(value: object, *, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise Qwen3500hAccountingError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise Qwen3500hAccountingError(f"{field} must be finite and positive")
    return result


def _successful_row(contract: Production500hContract, row: Mapping[str, Any]) -> dict[str, Any]:
    start, end = int(row["start_step"]), int(row["end_step"])
    segment_root = contract.output_root / "segments" / f"segment_{start:07d}_{end:07d}"
    receipt_path = segment_root / "segment_receipt.json"
    try:
        receipt = _load_segment_receipt(contract, receipt_path)
    except Qwen3500hProductionError as exc:
        raise Qwen3500hAccountingError(f"job {row['job_id']} lacks a valid segment receipt: {exc}") from exc
    if receipt.get("start_step") != start or receipt.get("end_step") != end:
        raise Qwen3500hAccountingError(f"job {row['job_id']} segment receipt has the wrong boundary")
    if receipt.get("valid_full_state") is not True or any(
        receipt.get(key) is not True
        for key in ("zero_skipped_steps", "zero_nan_inf", "zero_routed_token_drops")
    ):
        raise Qwen3500hAccountingError(f"job {row['job_id']} segment receipt failed a production health gate")
    health_ref = receipt.get("training_health")
    if not isinstance(health_ref, Mapping):
        raise Qwen3500hAccountingError(f"job {row['job_id']} receipt lacks a training-health reference")
    health_path = Path(str(health_ref.get("path", ""))).resolve()
    expected_health_sha = str(health_ref.get("sha256", ""))
    if len(expected_health_sha) != 64 or sha256_file(health_path) != expected_health_sha:
        raise Qwen3500hAccountingError(f"job {row['job_id']} health receipt SHA-256 drift")
    health = _load_json(health_path, label=f"job {row['job_id']} training health")
    declared_health_sha = health.get("receipt_payload_sha256")
    if not isinstance(declared_health_sha, str) or payload_sha256(
        health, omit=("receipt_payload_sha256",)
    ) != declared_health_sha:
        raise Qwen3500hAccountingError(f"job {row['job_id']} health receipt payload hash mismatch")
    if health.get("iteration_count") != end - start:
        raise Qwen3500hAccountingError(f"job {row['job_id']} health iteration count does not match its boundary")
    if health.get("tokens_per_optimizer_step") != int(contract.payload["token_contract"]["tokens_per_optimizer_step"]):
        raise Qwen3500hAccountingError(f"job {row['job_id']} health token geometry drift")
    steady = health.get("steady_state")
    if not isinstance(steady, Mapping):
        raise Qwen3500hAccountingError(f"job {row['job_id']} health lacks steady-state timing")
    mean_elapsed_ms = _require_positive_number(steady.get("mean_elapsed_ms"), field="steady_state.mean_elapsed_ms")
    productive_seconds = float(end - start) * mean_elapsed_ms / 1000.0 * float(row["allocated_h100_gpus"])
    if productive_seconds > float(row["allocated_h100_gpu_seconds"]) + 1e-6:
        raise Qwen3500hAccountingError(
            f"job {row['job_id']} log-derived productive time exceeds Slurm allocated time"
        )
    result = dict(row)
    result.update(
        {
            "kind": "valid_segment",
            "productive_h100_gpu_seconds": productive_seconds,
            "productive_h100_gpu_hours": productive_seconds / 3600.0,
            "realized_tokens": (end - start) * int(contract.payload["token_contract"]["tokens_per_optimizer_step"]),
            "segment_receipt": {"path": str(receipt_path.resolve()), "sha256": sha256_file(receipt_path)},
            "training_health": {"path": str(health_path), "sha256": expected_health_sha},
        }
    )
    return result


def _failed_row(contract: Production500hContract, row: Mapping[str, Any]) -> dict[str, Any]:
    archive = contract.output_root / "failed_attempts" / f"attempt_{row['job_id']}"
    readme = archive / "README.md"
    if not readme.is_file() or str(row["job_id"]) not in readme.read_text(encoding="utf-8", errors="replace"):
        raise Qwen3500hAccountingError(
            f"charged failed job {row['job_id']} lacks its required immutable failure archive"
        )
    result = dict(row)
    result.update(
        {
            "kind": "charged_failed_attempt",
            "productive_h100_gpu_seconds": 0.0,
            "productive_h100_gpu_hours": 0.0,
            "realized_tokens": 0,
            "failure_archive": {"path": str(archive.resolve()), "readme_sha256": sha256_file(readme)},
        }
    )
    return result


def build_compute_ledger(contract: Production500hContract, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build one immutable actual-use ledger from terminal Slurm job rows."""

    if not rows:
        raise Qwen3500hAccountingError("at least one terminal production row is required")
    expected_gpus = int(contract.payload["reservation"]["world_size"])
    if expected_gpus != 8:
        raise Qwen3500hAccountingError("the registered 500H trajectory no longer uses eight H100 GPUs")
    boundaries = tuple(int(item) for item in contract.payload["checkpoints"]["segment_end_steps"])
    enriched: list[dict[str, Any]] = []
    successful_ends: list[int] = []
    for row in rows:
        if int(row["allocated_h100_gpus"]) != expected_gpus:
            raise Qwen3500hAccountingError("ledger row GPU count drift")
        if row.get("charged_failed_attempt"):
            enriched.append(_failed_row(contract, row))
        else:
            enriched_row = _successful_row(contract, row)
            successful_ends.append(int(enriched_row["end_step"]))
            enriched.append(enriched_row)
    if len(successful_ends) != len(set(successful_ends)):
        raise Qwen3500hAccountingError("multiple successful receipts claim the same checkpoint boundary")
    ordered_ends = sorted(successful_ends)
    if tuple(ordered_ends) != boundaries[: len(ordered_ends)]:
        raise Qwen3500hAccountingError("successful receipts are not a contiguous registered trajectory prefix")
    allocated_seconds = sum(float(row["allocated_h100_gpu_seconds"]) for row in enriched)
    productive_seconds = sum(float(row["productive_h100_gpu_seconds"]) for row in enriched)
    realized_tokens = sum(int(row["realized_tokens"]) for row in enriched)
    target_hours = float(contract.payload["physical_accounting"]["target_h100_gpu_hours"])
    completed_final = bool(ordered_ends) and ordered_ends[-1] == boundaries[-1]
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "complete" if completed_final else "partial_at_verified_boundary",
        "run_id": contract.payload["run_id"],
        "contract_path": str(contract.path),
        "contract_sha256": contract.digest,
        "meter": {
            "allocated": "Slurm top-level terminal-job elapsed seconds times AllocTRES GPU count; includes failed GPU allocations and excludes CPU-only controllers.",
            "productive": "signed rank-zero mean iteration time times completed iterations times eight H100 GPUs; excludes failed launches, setup, resume, and full-checkpoint overhead.",
        },
        "target_allocated_h100_gpu_hours": target_hours,
        "budget_within_target_so_far": allocated_seconds / 3600.0 <= target_hours,
        "completed_verified_step": ordered_ends[-1] if ordered_ends else 0,
        "completed_verified_tokens": realized_tokens,
        "allocated_h100_gpu_seconds": allocated_seconds,
        "allocated_h100_gpu_hours": allocated_seconds / 3600.0,
        "productive_h100_gpu_seconds": productive_seconds,
        "productive_h100_gpu_hours": productive_seconds / 3600.0,
        "nonproductive_allocated_h100_gpu_seconds": allocated_seconds - productive_seconds,
        "nonproductive_allocated_h100_gpu_hours": (allocated_seconds - productive_seconds) / 3600.0,
        "charged_failed_attempts": [row for row in enriched if row["kind"] == "charged_failed_attempt"],
        "jobs": enriched,
    }
    payload["receipt_payload_sha256"] = payload_sha256(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--job-id", action="append", required=True)
    parser.add_argument("--charge-terminal-failures", action="store_true")
    parser.add_argument("--sacct", default="sacct")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite immutable actual-use ledger: {output}")
    try:
        contract = load_contract(args.contract.resolve())
        command = [
            args.sacct,
            "-X",
            "-j",
            ",".join(args.job_id),
            "--format=JobIDRaw,JobName,State,ExitCode,ElapsedRaw,AllocTRES",
            "-P",
            "-n",
        ]
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        rows = parse_sacct_rows(
            completed.stdout,
            expected_job_ids=args.job_id,
            expected_gpus=int(contract.payload["reservation"]["world_size"]),
            charge_terminal_failures=bool(args.charge_terminal_failures),
        )
        ledger = build_compute_ledger(contract, rows)
        result = _write_new_json(output, ledger)
    except (
        OSError,
        subprocess.CalledProcessError,
        Qwen3500hProductionError,
        Qwen3500hAccountingError,
    ) as exc:
        raise SystemExit(str(exc)) from exc
    print(str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
