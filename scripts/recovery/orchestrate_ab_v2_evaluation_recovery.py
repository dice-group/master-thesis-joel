#!/usr/bin/env python3
"""Replace incompatible frozen B evaluations without touching training jobs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


EVALUATION_ID_RE = re.compile(
    r"^prod_eval_b_e(?:1|4|16|32)_k(?:001|012|050|200)_d[0-9]+$"
)
NONTERMINAL_DEPENDENCY_STATES = {
    "PENDING",
    "RUNNING",
    "CONFIGURING",
    "COMPLETING",
    "SUSPENDED",
    "RESIZING",
}


class OrchestrationError(RuntimeError):
    """Raised when queue replacement cannot proceed without ambiguity."""


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _payload_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise OrchestrationError(f"cannot read JSON object {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise OrchestrationError(f"JSON evidence is not an object: {path}")
    return payload


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _run(command: Sequence[str], *, mutate: bool = True) -> str:
    if not mutate:
        return "DRY_RUN"
    completed = subprocess.run(
        list(command),
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if completed.returncode:
        raise OrchestrationError(
            f"command failed ({completed.returncode}): {shlex.join(command)}: "
            f"{completed.stderr.strip()}"
        )
    return completed.stdout.strip()


def _mapping(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    required = {
        "branch_job_id",
        "new_branch_slurm_id",
        "evaluation_job_id",
        "evaluation_slurm_id",
    }
    if len(rows) != 96 or not rows or not required <= set(rows[0]):
        raise OrchestrationError("mapping is not the expected 96-row B contract")
    if len({row["branch_job_id"] for row in rows}) != 96 or len(
        {row["evaluation_job_id"] for row in rows}
    ) != 96:
        raise OrchestrationError("mapping contains duplicate branch or evaluation jobs")
    if any(not EVALUATION_ID_RE.fullmatch(row["evaluation_job_id"]) for row in rows):
        raise OrchestrationError("mapping contains a non-B-production evaluation")
    return rows


def _manifest_jobs(manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    jobs = manifest.get("jobs")
    if not isinstance(jobs, list):
        raise OrchestrationError("manifest has no jobs list")
    result = {str(row.get("job_id")): dict(row) for row in jobs if isinstance(row, dict)}
    if len(result) != len(jobs):
        raise OrchestrationError("manifest job IDs are missing or duplicated")
    return result


def _load_branch_repair_validator(queue_receipt: Mapping[str, Any]):
    raw_path = queue_receipt.get("repair_script")
    expected_sha = queue_receipt.get("repair_script_sha256")
    if not isinstance(raw_path, str) or not isinstance(expected_sha, str):
        raise OrchestrationError("branch-repair receipt lacks its validator identity")
    path = Path(raw_path).resolve()
    actual_sha = _file_sha256(path)
    if actual_sha != expected_sha:
        raise OrchestrationError(
            f"branch-repair validator hash mismatch: expected={expected_sha} actual={actual_sha}"
        )
    spec = importlib.util.spec_from_file_location("ab_v2_branch_receipt_validator", path)
    if spec is None or spec.loader is None:
        raise OrchestrationError(f"cannot load branch-repair validator: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _verify_contract(
    *,
    manifest: Mapping[str, Any],
    rows: Sequence[Mapping[str, str]],
    queue_receipt: Mapping[str, Any],
    expected_manifest_sha256: str,
) -> dict[str, Mapping[str, Any]]:
    if manifest.get("manifest_sha256") != expected_manifest_sha256:
        raise OrchestrationError("manifest declaration differs from the recovery contract")
    candidate = dict(manifest)
    candidate.pop("manifest_sha256", None)
    if _payload_sha256(candidate) != expected_manifest_sha256:
        raise OrchestrationError("manifest payload hash differs from its declaration")
    if queue_receipt.get("manifest_sha256") != expected_manifest_sha256:
        raise OrchestrationError("branch-repair receipt targets another manifest")
    jobs = _manifest_jobs(manifest)
    mapped_evaluations = {row["evaluation_job_id"] for row in rows}
    expected_evaluations = {
        job_id
        for job_id, job in jobs.items()
        if job.get("action") == "per_language_eval"
        and job.get("stage") == "validation"
        and job.get("arguments", {}).get("purpose") == "production"
        and job.get("arguments", {}).get("ladder") == "B"
    }
    if mapped_evaluations != expected_evaluations or len(expected_evaluations) != 96:
        raise OrchestrationError("mapping does not cover exactly all 96 frozen B evaluations")
    for row in rows:
        evaluation = jobs[row["evaluation_job_id"]]
        if evaluation.get("dependencies") != [row["branch_job_id"]]:
            raise OrchestrationError(
                f"evaluation dependency drifted: {row['evaluation_job_id']}"
            )
        branch = jobs.get(row["branch_job_id"])
        if (
            not isinstance(branch, dict)
            or branch.get("action") != "production_train"
            or branch.get("arguments", {}).get("role") != "branch"
            or branch.get("arguments", {}).get("ladder") != "B"
        ):
            raise OrchestrationError(f"mapped branch contract drifted: {row['branch_job_id']}")
    repair_rows = queue_receipt.get("rows")
    if not isinstance(repair_rows, list) or len(repair_rows) != 96:
        raise OrchestrationError("branch-repair receipt is not the expected 96-row record")
    by_evaluation = {
        str(row.get("evaluation_job_id")): row
        for row in repair_rows
        if isinstance(row, Mapping)
    }
    if set(by_evaluation) != mapped_evaluations:
        raise OrchestrationError("branch-repair receipt does not match the recovery mapping")
    return by_evaluation


def _replacement_command(args: argparse.Namespace, job_id: str) -> list[str]:
    return [
        args.python_executable,
        str(args.launcher.resolve()),
        "--manifest",
        str(args.manifest.resolve()),
        "--job-id",
        job_id,
        "--expected-manifest-sha256",
        args.expected_manifest_sha256,
        "--sealed-repo-root",
        str(args.sealed_repo_root.resolve()),
        "--expected-sealed-commit",
        args.expected_sealed_commit,
        "--expected-bridge-commit",
        args.expected_bridge_commit,
        "--launcher-sha256",
        args.launcher_sha256,
    ]


def _render_replacement(
    *,
    source: Path,
    target: Path,
    job_id: str,
    command: Sequence[str],
    logs: Path,
) -> dict[str, str]:
    text = source.read_text(encoding="utf-8")
    command_lines = [
        line
        for line in text.splitlines()
        if line.startswith("setsid bash -c ") and " execute-job " in line
    ]
    if len(command_lines) != 1 or f"--job-id {job_id}" not in command_lines[0]:
        raise OrchestrationError(f"original script command is ambiguous: {source}")
    replacements = {
        "job_name": 0,
        "output": 0,
        "gpu_csv": 0,
        "command": 0,
    }
    rendered: list[str] = []
    for line in text.splitlines():
        if line.startswith("#SBATCH --job-name="):
            line = f"#SBATCH --job-name=abv2r_{job_id.removeprefix('prod_eval_b_')}"
            replacements["job_name"] += 1
        elif line.startswith("#SBATCH --output="):
            line = f"#SBATCH --output={logs / (job_id + '.%j.log')}"
            replacements["output"] += 1
        elif line.lstrip().startswith('GPU_MONITOR_CSV="/'):
            indentation = line[: len(line) - len(line.lstrip())]
            line = (
                f'{indentation}GPU_MONITOR_CSV="{logs / (job_id + ".gpu.${SLURM_JOB_ID}.csv")}"'
            )
            replacements["gpu_csv"] += 1
        elif line == command_lines[0]:
            inner = "exec " + shlex.join(command)
            line = f"setsid bash -c {shlex.quote(inner)} &"
            replacements["command"] += 1
        rendered.append(line)
    if replacements != {"job_name": 1, "output": 1, "gpu_csv": 1, "command": 1}:
        raise OrchestrationError(
            f"replacement script transformation was incomplete for {job_id}: {replacements}"
        )
    rendered_text = "\n".join(rendered) + "\n"
    _atomic_text(target, rendered_text)
    syntax = subprocess.run(
        ["bash", "-n", str(target)],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if syntax.returncode:
        raise OrchestrationError(f"generated script has invalid shell syntax: {target}")
    return {
        "original_script": str(source.resolve()),
        "original_script_sha256": _file_sha256(source),
        "replacement_script": str(target.resolve()),
        "replacement_script_sha256": _file_sha256(target),
    }


def _live_jobs(job_ids: Sequence[str]) -> dict[str, dict[str, str]]:
    unique = sorted(set(job_ids), key=int)
    if not unique:
        return {}
    output = _run(
        ["squeue", "-h", "-j", ",".join(unique), "-o", "%i|%T|%r|%E|%j"],
        mutate=True,
    )
    lines = [line for line in output.splitlines() if line.strip()]
    result: dict[str, dict[str, str]] = {}
    for line in lines:
        fields = line.split("|", 4)
        if len(fields) != 5 or fields[0] in result:
            raise OrchestrationError(f"cannot parse unique live Slurm state: {line}")
        result[fields[0]] = dict(
            zip(("job_id", "state", "reason", "dependency", "name"), fields)
        )
    return result


def _dependency_for(
    *,
    output_root: Path,
    manifest: Mapping[str, Any],
    row: Mapping[str, str],
    repair: Mapping[str, Any],
    repair_validator: Any,
    live_jobs: Mapping[str, Mapping[str, str]],
) -> tuple[str | None, str]:
    receipt = output_root / "control" / "receipts" / f"{row['branch_job_id']}.json"
    if receipt.is_file():
        repair_validator._verify_receipt(
            repair_validator._load_json(receipt),
            manifest,
            repair_validator._job(manifest, row["branch_job_id"]),
        )
        return None, "hash_valid_branch_receipt_present"
    repair_id = repair.get("repair_slurm_job_id")
    if not isinstance(repair_id, str) or not repair_id.isdigit():
        raise OrchestrationError(
            f"missing branch receipt has no repair job: {row['branch_job_id']}"
        )
    live = live_jobs.get(repair_id)
    if live is None or live["state"] not in NONTERMINAL_DEPENDENCY_STATES:
        raise OrchestrationError(
            f"branch repair is not safely nonterminal: {row['branch_job_id']} repair={repair_id} state={live}"
        )
    return f"afterok:{repair_id}", "pending_hash_bound_receipt_repair"


def _assert_old_evaluations_safe(
    rows: Sequence[Mapping[str, str]],
    live_jobs: Mapping[str, Mapping[str, str]],
) -> list[str]:
    held: list[str] = []
    for row in rows:
        old_id = row["evaluation_slurm_id"]
        live = live_jobs.get(old_id)
        if live is None:
            continue
        if live["state"] != "PENDING" or live["reason"] != "JobHeldUser":
            raise OrchestrationError(
                f"obsolete evaluation is neither terminal nor held: {old_id} {live}"
            )
        held.append(old_id)
    return held


def _assert_clean_evaluation_outputs(
    *, output_root: Path, rows: Sequence[Mapping[str, str]]
) -> None:
    for row in rows:
        job_id = row["evaluation_job_id"]
        job_root = output_root / "jobs" / job_id
        receipt = output_root / "control" / "receipts" / f"{job_id}.json"
        if receipt.exists() or (job_root.exists() and any(job_root.iterdir())):
            raise OrchestrationError(
                f"refusing to mix replacement evaluation with existing artifacts: {job_id}"
            )


def orchestrate(args: argparse.Namespace) -> dict[str, Any]:
    launcher = args.launcher.resolve()
    actual_launcher_sha = _file_sha256(launcher)
    if actual_launcher_sha != args.launcher_sha256:
        raise OrchestrationError(
            f"launcher hash mismatch: expected={args.launcher_sha256} actual={actual_launcher_sha}"
        )
    manifest = _load_json(args.manifest.resolve())
    rows = _mapping(args.mapping.resolve())
    queue_receipt = _load_json(args.branch_queue_receipt.resolve())
    repairs = _verify_contract(
        manifest=manifest,
        rows=rows,
        queue_receipt=queue_receipt,
        expected_manifest_sha256=args.expected_manifest_sha256,
    )
    repair_validator = _load_branch_repair_validator(queue_receipt)
    output_root = Path(str(manifest["output_root"])).resolve()
    repo_root = Path(str(manifest["repo_root"])).resolve()
    if args.incident_dir.resolve().parent.parent != output_root / "control":
        raise OrchestrationError("incident directory is outside workflow control")
    incident = args.incident_dir.resolve()
    logs = incident / "logs"
    scripts = incident / "submitted_sbatch"
    receipt_path = incident / "evaluation_queue_recovery_receipt.json"
    if receipt_path.exists():
        raise OrchestrationError(f"refusing to overwrite an existing recovery receipt: {receipt_path}")
    logs.mkdir(parents=True, exist_ok=True)
    scripts.mkdir(parents=True, exist_ok=True)
    repair_ids = [
        str(row.get("repair_slurm_job_id"))
        for row in repairs.values()
        if isinstance(row.get("repair_slurm_job_id"), str)
        and str(row.get("repair_slurm_job_id")).isdigit()
    ]
    live_jobs = _live_jobs(
        [
            *(row["evaluation_slurm_id"] for row in rows),
            *repair_ids,
            args.old_final_summary_slurm_id,
        ]
    )
    held_old_ids = (
        _assert_old_evaluations_safe(rows, live_jobs) if args.apply else []
    )
    _assert_clean_evaluation_outputs(output_root=output_root, rows=rows)

    jobs = _manifest_jobs(manifest)
    ordered = sorted(
        rows,
        key=lambda row: (
            float(jobs[row["evaluation_job_id"]].get("predicted_wall_hours", 0.0)),
            int(jobs[row["evaluation_job_id"]].get("arguments", {}).get("K", 0)),
            int(jobs[row["evaluation_job_id"]].get("arguments", {}).get("experts", 0)),
        ),
        reverse=True,
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "applying" if args.apply else "dry_run",
        "recovery_kind": "sealed_source_launch_root_output_compatibility_v1",
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": args.expected_manifest_sha256,
        "launcher": str(launcher),
        "launcher_sha256": actual_launcher_sha,
        "orchestrator": str(Path(__file__).resolve()),
        "orchestrator_sha256": _file_sha256(Path(__file__).resolve()),
        "sealed_repo_root": str(args.sealed_repo_root.resolve()),
        "sealed_orchestration_commit": args.expected_sealed_commit,
        "sealed_bridge_commit": args.expected_bridge_commit,
        "branch_queue_receipt": str(args.branch_queue_receipt.resolve()),
        "branch_queue_receipt_sha256": _file_sha256(args.branch_queue_receipt.resolve()),
        "mapping": str(args.mapping.resolve()),
        "mapping_sha256": _file_sha256(args.mapping.resolve()),
        "obsolete_evaluations_held_before_replacement": held_old_ids,
        "rows": [],
        "final_summary": None,
    }
    if args.apply:
        _atomic_json(receipt_path, report)

    original_scripts = output_root / "control" / "submitted_sbatch"
    for source_row in ordered:
        job_id = source_row["evaluation_job_id"]
        dependency, dependency_basis = _dependency_for(
            output_root=output_root,
            manifest=manifest,
            row=source_row,
            repair=repairs[job_id],
            repair_validator=repair_validator,
            live_jobs=live_jobs,
        )
        script_identity = _render_replacement(
            source=original_scripts / f"{job_id}.controller.sbatch.sh",
            target=scripts / f"{job_id}.recovery.sbatch.sh",
            job_id=job_id,
            command=_replacement_command(args, job_id),
            logs=logs,
        )
        submit = ["sbatch", "--parsable"]
        if dependency is not None:
            submit.append(f"--dependency={dependency}")
        submit.append(script_identity["replacement_script"])
        replacement_id = _run(submit, mutate=args.apply).split(";", 1)[0]
        if args.apply and not replacement_id.isdigit():
            raise OrchestrationError(f"Slurm returned invalid job ID: {replacement_id!r}")
        report["rows"].append(
            {
                **source_row,
                **script_identity,
                "replacement_evaluation_slurm_id": replacement_id,
                "replacement_dependency": dependency,
                "dependency_basis": dependency_basis,
            }
        )
        if args.apply:
            _atomic_json(receipt_path, report)

    replacement_ids = [
        str(row["replacement_evaluation_slurm_id"]) for row in report["rows"]
    ]
    summary_command = _replacement_command(args, "final_summary")
    summary_script = _render_replacement(
        source=original_scripts / "final_summary.controller.sbatch.sh",
        target=scripts / "final_summary.recovery.sbatch.sh",
        job_id="final_summary",
        command=summary_command,
        logs=logs,
    )
    summary_dependency = "afterok:" + ":".join(replacement_ids)
    summary_id = _run(
        [
            "sbatch",
            "--parsable",
            f"--dependency={summary_dependency}",
            summary_script["replacement_script"],
        ],
        mutate=args.apply,
    ).split(";", 1)[0]
    if args.apply and not summary_id.isdigit():
        raise OrchestrationError(f"Slurm returned invalid summary job ID: {summary_id!r}")
    report["final_summary"] = {
        **summary_script,
        "obsolete_slurm_id": args.old_final_summary_slurm_id,
        "replacement_slurm_id": summary_id,
        "replacement_dependency": summary_dependency,
    }
    if args.apply:
        _atomic_json(receipt_path, report)
        cancel_ids = [*held_old_ids, args.old_final_summary_slurm_id]
        _run(["scancel", *cancel_ids], mutate=True)
        report["obsolete_jobs_cancelled"] = cancel_ids
        report["status"] = "applied"
    else:
        report["obsolete_jobs_cancelled"] = []
    report["completed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["counts"] = {
        "replacement_evaluations": len(report["rows"]),
        "immediately_releasable": sum(
            row["replacement_dependency"] is None for row in report["rows"]
        ),
        "awaiting_branch_receipt_repair": sum(
            row["replacement_dependency"] is not None for row in report["rows"]
        ),
        "obsolete_pending_evaluations_cancelled": len(
            report["obsolete_jobs_cancelled"]
        )
        - (1 if report["obsolete_jobs_cancelled"] else 0),
        "replacement_final_summaries": 1,
    }
    _atomic_json(receipt_path, report)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--branch-queue-receipt", type=Path, required=True)
    parser.add_argument("--launcher", type=Path, required=True)
    parser.add_argument("--incident-dir", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--launcher-sha256", required=True)
    parser.add_argument("--sealed-repo-root", type=Path, required=True)
    parser.add_argument("--expected-sealed-commit", required=True)
    parser.add_argument("--expected-bridge-commit", required=True)
    parser.add_argument("--python-executable", required=True)
    parser.add_argument("--old-final-summary-slurm-id", required=True)
    parser.add_argument("--apply", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = orchestrate(args)
    except (OrchestrationError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"[ORCHESTRATION_ERROR] {exc}", flush=True)
        return 2
    print(json.dumps(report["counts"], indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
