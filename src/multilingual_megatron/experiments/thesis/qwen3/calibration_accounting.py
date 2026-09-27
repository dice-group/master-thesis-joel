"""Write a bounded, allocated-H100-hour receipt for Qwen calibration jobs."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, Iterable, Sequence

from .production import Qwen3ProductionError
from .production import ProductionContract
from .production import load_contract
from .production import payload_sha256


SCHEMA = "stage2_qwen3_calibration_budget_receipt/v1"

_CHARGEABLE_TERMINAL_FAILURE_STATES = {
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


class Qwen3CalibrationAccountingError(ValueError):
    """Raised for incomplete Slurm accounting or a cap violation."""


def _parse_tres(value: str) -> int:
    for item in value.split(","):
        key, separator, raw = item.partition("=")
        if separator and key.strip() in {"gres/gpu", "gpu"}:
            try:
                count = int(raw)
            except ValueError as exc:
                raise Qwen3CalibrationAccountingError(f"invalid GPU TRES value: {item!r}") from exc
            if count <= 0:
                raise Qwen3CalibrationAccountingError(f"non-positive GPU TRES value: {item!r}")
            return count
    raise Qwen3CalibrationAccountingError(f"Slurm accounting has no allocated GPU TRES: {value!r}")


def parse_sacct_rows(
    text: str,
    *,
    expected_job_ids: Iterable[str],
    expected_gpus: int,
    charge_terminal_failures: bool = False,
) -> list[dict[str, Any]]:
    """Parse `sacct -X -P` rows and reject anything incomplete or ambiguous.

    Failed attempts are rejected by default.  A caller may explicitly charge a
    terminal failed attempt, which preserves its allocated GPU time in the
    calibration cap without allowing it to stand in for a successful gate.
    """

    wanted = {str(value) for value in expected_job_ids}
    if not wanted:
        raise Qwen3CalibrationAccountingError("at least one calibration job id is required")
    found: dict[str, dict[str, Any]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split("|")
        if len(fields) < 6:
            raise Qwen3CalibrationAccountingError(f"unexpected sacct row: {raw_line!r}")
        job_id, job_name, state, exit_code, elapsed_raw, alloc_tres = fields[:6]
        if job_id not in wanted:
            continue
        if job_id in found:
            raise Qwen3CalibrationAccountingError(f"duplicate sacct row for job {job_id}")
        succeeded = state == "COMPLETED" and exit_code == "0:0"
        charged_failed_attempt = not succeeded
        if charged_failed_attempt and not charge_terminal_failures:
            raise Qwen3CalibrationAccountingError(
                f"calibration job {job_id} is not a successful completed receipt: {state}/{exit_code}"
            )
        if charged_failed_attempt and state not in _CHARGEABLE_TERMINAL_FAILURE_STATES:
            raise Qwen3CalibrationAccountingError(
                f"calibration job {job_id} is not a chargeable terminal failed attempt: {state}/{exit_code}"
            )
        if not job_name.startswith("qwen3-prod-"):
            raise Qwen3CalibrationAccountingError(f"job {job_id} is not a Qwen GPU calibration job: {job_name}")
        try:
            elapsed_seconds = int(elapsed_raw)
        except ValueError as exc:
            raise Qwen3CalibrationAccountingError(f"invalid elapsed seconds for job {job_id}: {elapsed_raw!r}") from exc
        if elapsed_seconds <= 0:
            raise Qwen3CalibrationAccountingError(f"non-positive elapsed seconds for job {job_id}")
        gpu_count = _parse_tres(alloc_tres)
        if gpu_count != expected_gpus:
            raise Qwen3CalibrationAccountingError(
                f"calibration job {job_id} allocated {gpu_count} GPUs, expected {expected_gpus}"
            )
        found[job_id] = {
            "job_id": job_id,
            "job_name": job_name,
            "state": state,
            "exit_code": exit_code,
            "elapsed_seconds": elapsed_seconds,
            "allocated_h100_gpus": gpu_count,
            "allocated_h100_gpu_seconds": elapsed_seconds * gpu_count,
            "allocated_h100_gpu_hours": elapsed_seconds * gpu_count / 3600.0,
            "charged_failed_attempt": charged_failed_attempt,
        }
    missing = sorted(wanted - set(found))
    if missing:
        raise Qwen3CalibrationAccountingError("sacct is missing expected calibration job rows: " + ", ".join(missing))
    return [found[job_id] for job_id in sorted(found, key=int)]


def build_budget_receipt(contract: ProductionContract, rows: list[dict[str, Any]]) -> dict[str, Any]:
    calibration = contract.payload.get("calibration")
    reservation = contract.payload.get("reservation")
    if not isinstance(calibration, dict) or not isinstance(reservation, dict):
        raise Qwen3CalibrationAccountingError("contract lacks calibration/reservation sections")
    cap = calibration.get("max_h100_gpu_hours")
    expected_gpus = reservation.get("world_size")
    if cap != 48.0 or expected_gpus != 8:
        raise Qwen3CalibrationAccountingError("registered calibration cap or GPU count drift")
    total = sum(float(row["allocated_h100_gpu_hours"]) for row in rows)
    if total > float(cap):
        raise Qwen3CalibrationAccountingError(
            f"calibration consumed {total:.6f} H100 GPU-hours, exceeding the 48-hour cap"
        )
    failed_attempts = [
        {
            "job_id": row["job_id"],
            "job_name": row["job_name"],
            "state": row["state"],
            "exit_code": row["exit_code"],
            "allocated_h100_gpu_hours": row["allocated_h100_gpu_hours"],
        }
        for row in rows
        if row.get("charged_failed_attempt")
    ]
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "within_cap",
        "run_id": contract.run_id,
        "contract_sha256": contract.digest,
        "meter": "Slurm terminal-job elapsed seconds multiplied by AllocTRES gres/gpu; CPU-only validation jobs excluded",
        "cap_h100_gpu_hours": float(cap),
        "jobs": rows,
        "charged_failed_attempts": failed_attempts,
        "allocated_h100_gpu_hours": total,
        "remaining_h100_gpu_hours": float(cap) - total,
    }
    payload["receipt_payload_sha256"] = payload_sha256(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--job-id", action="append", required=True)
    parser.add_argument(
        "--charge-terminal-failures",
        action="store_true",
        help="Charge failed terminal calibration jobs without treating them as successful receipts.",
    )
    parser.add_argument("--sacct", default="sacct")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite calibration budget receipt: {output}")
    try:
        contract = load_contract(args.contract)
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
        receipt = build_budget_receipt(contract, rows)
    except (OSError, subprocess.CalledProcessError, Qwen3ProductionError, Qwen3CalibrationAccountingError) as exc:
        raise SystemExit(str(exc)) from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
