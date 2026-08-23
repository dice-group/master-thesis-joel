#!/usr/bin/env python3
"""Preserve B-branch GPU jobs and route evaluations through receipt repair."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


class OrchestrationError(RuntimeError):
    """Raised when the queue cannot be changed without ambiguity."""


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
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _run(command: Sequence[str], *, mutate: bool) -> str:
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


def _load_repair_module(path: Path):
    spec = importlib.util.spec_from_file_location("ab_v2_receipt_repair", path)
    if spec is None or spec.loader is None:
        raise OrchestrationError(f"cannot load repair implementation: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(mapping_path: Path) -> list[dict[str, str]]:
    with mapping_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    required = {
        "branch_job_id",
        "new_branch_slurm_id",
        "evaluation_job_id",
        "evaluation_slurm_id",
    }
    if len(rows) != 96 or not rows or not required <= set(rows[0]):
        raise OrchestrationError("recovery mapping is not the expected 96-row contract")
    if len({row["branch_job_id"] for row in rows}) != 96:
        raise OrchestrationError("recovery mapping contains duplicate branch jobs")
    return rows


def orchestrate(args: argparse.Namespace) -> dict[str, Any]:
    repair_script = args.repair_script.resolve()
    repair = _load_repair_module(repair_script)
    own_sha = repair._file_sha256(repair_script)
    if own_sha != args.recovery_script_sha256:
        raise OrchestrationError(
            f"repair script hash mismatch: expected={args.recovery_script_sha256} actual={own_sha}"
        )
    manifest = repair._manifest(args.manifest.resolve(), args.expected_manifest_sha256)
    output_root = Path(str(manifest["output_root"])).resolve()
    repo_root = Path(str(manifest["repo_root"])).resolve()
    if args.evidence_dir.resolve().parent != args.output.resolve().parent:
        raise OrchestrationError("evidence and queue receipt must share one incident directory")
    logs = args.output.resolve().parent / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    prior: dict[str, Any] = {}
    if args.output.exists():
        loaded = json.loads(args.output.read_text(encoding="utf-8"))
        if loaded.get("status") not in {"applying", "dry_run"}:
            raise OrchestrationError(f"refusing to overwrite terminal queue receipt: {args.output}")
        prior = {row["branch_job_id"]: row for row in loaded.get("rows", [])}

    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "applying" if args.apply else "dry_run",
        "recovery_kind": repair.RECOVERY_KIND,
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": args.expected_manifest_sha256,
        "repair_script": str(repair_script),
        "repair_script_sha256": own_sha,
        "mapping": str(args.mapping.resolve()),
        "rows": [],
    }

    for source in _rows(args.mapping.resolve()):
        branch_id = source["branch_job_id"]
        branch_slurm_id = source["new_branch_slurm_id"]
        evaluation_id = source["evaluation_job_id"]
        evaluation_slurm_id = source["evaluation_slurm_id"]
        receipt_path = output_root / "control" / "receipts" / f"{branch_id}.json"
        existing = prior.get(branch_id)
        if existing and existing.get("evaluation_dependency_updated") is True:
            report["rows"].append(existing)
            continue

        if receipt_path.exists():
            repair._verify_receipt(
                repair._load_json(receipt_path), manifest, repair._job(manifest, branch_id)
            )
            repair_job_id = None
            dependency = ""
            action = "released_from_valid_receipt"
        else:
            command = [
                args.python_executable,
                str(repair_script),
                "--manifest",
                str(args.manifest.resolve()),
                "--job-id",
                branch_id,
                "--expected-manifest-sha256",
                args.expected_manifest_sha256,
                "--evidence-dir",
                str(args.evidence_dir.resolve()),
                "--source-slurm-job-id",
                branch_slurm_id,
                "--recovery-script-sha256",
                own_sha,
            ]
            repair_job_id = _run(
                [
                    "sbatch",
                    "--parsable",
                    f"--dependency=afterany:{branch_slurm_id}",
                    f"--job-name=abv2_repair_{branch_id.removeprefix('prod_branch_b_')}",
                    "--partition=normal",
                    "--cpus-per-task=1",
                    "--mem=2G",
                    "--time=00:15:00",
                    f"--output={logs / (branch_id + '.%j.log')}",
                    f"--chdir={repo_root}",
                    "--export=NONE",
                    f"--wrap={shlex.join(command)}",
                ],
                mutate=args.apply,
            ).split(";", 1)[0]
            if args.apply and not repair_job_id.isdigit():
                raise OrchestrationError(f"Slurm returned invalid repair job ID: {repair_job_id!r}")
            dependency = f"afterok:{repair_job_id}"
            action = "repair_after_branch"

        _run(
            [
                "scontrol",
                "update",
                f"JobId={evaluation_slurm_id}",
                f"Dependency={dependency}",
            ],
            mutate=args.apply,
        )
        row = {
            **source,
            "action": action,
            "branch_receipt_present_at_update": receipt_path.exists(),
            "repair_slurm_job_id": repair_job_id,
            "evaluation_dependency": dependency or None,
            "evaluation_dependency_updated": bool(args.apply),
        }
        report["rows"].append(row)
        if args.apply:
            _atomic_json(args.output.resolve(), report)

    report["status"] = "applied" if args.apply else "dry_run"
    report["completed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["counts"] = {
        "branches": len(report["rows"]),
        "released_from_valid_receipt": sum(
            row["action"] == "released_from_valid_receipt" for row in report["rows"]
        ),
        "repair_jobs_submitted": sum(
            row["action"] == "repair_after_branch" for row in report["rows"]
        ),
        "evaluations_rewired": sum(
            row["evaluation_dependency_updated"] for row in report["rows"]
        ),
    }
    _atomic_json(args.output.resolve(), report)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--repair-script", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--recovery-script-sha256", required=True)
    parser.add_argument("--python-executable", required=True)
    parser.add_argument("--apply", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = orchestrate(args)
    except (OrchestrationError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[ORCHESTRATION_ERROR] {exc}", flush=True)
        return 2
    print(json.dumps(report["counts"], indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
