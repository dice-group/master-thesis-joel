#!/usr/bin/env python3
"""Recover C/D trunks stranded by the former fatal source-drift check."""

from __future__ import annotations

import argparse
import getpass
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.experiments.scaling.ab_v2 import api as _api
from multilingual_megatron.experiments.scaling.ab_v2.artifacts import (
    _retry_history_entry,
)
from multilingual_megatron.experiments.scaling.ab_v2.common import (
    REPO_ROOT,
    STATE_NAME,
    WorkflowError,
    _atomic_json,
    _file_sha256,
    _load_object,
    _payload_sha256,
)
from multilingual_megatron.experiments.scaling.stage1_training.c_production import C_JOINTMOE_VARIANT
from multilingual_megatron.experiments.scaling.stage1_training.c_production import validate_manifest as validate_c_manifest
from multilingual_megatron.experiments.scaling.stage1_training.d_production import D_JOINTMOE_VARIANT
from multilingual_megatron.experiments.scaling.stage1_training.d_production import validate_manifest as validate_d_manifest


C_ROOT = REPO_ROOT / "outputs/pipeline_runs/stage1_c_jointmoe_x1_production_v1"
D_ROOT = REPO_ROOT / "outputs/pipeline_runs/stage1_d_jointmoe_x1_production_v1"
CONTROL_ROOT = (
    REPO_ROOT
    / "outputs/pipeline_runs/stage1_cd_jointmoe_x1_production_v1/control"
    / "source_drift_queue_recovery"
)
TARGETS = (
    ("D", "prod_trunk_d_e16_k200"),
    ("C", "prod_trunk_c_e32_k050"),
    ("C", "prod_trunk_c_e32_k012"),
    ("C", "prod_trunk_c_e32_k001"),
    ("C", "prod_trunk_c_e16_k200"),
    ("C", "prod_trunk_c_e16_k050"),
    ("C", "prod_trunk_c_e16_k012"),
    ("C", "prod_trunk_c_e16_k001"),
    ("C", "prod_trunk_c_e4_k200"),
    ("C", "prod_trunk_c_e4_k050"),
    ("C", "prod_trunk_c_e4_k012"),
    ("C", "prod_trunk_c_e4_k001"),
    ("C", "prod_trunk_c_e1_k200"),
    ("C", "prod_trunk_c_e1_k050"),
    ("C", "prod_trunk_c_e1_k012"),
    ("C", "prod_trunk_c_e1_k001"),
)


def _run(arguments: Sequence[str]) -> str:
    completed = subprocess.run(
        list(arguments),
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        raise WorkflowError(
            f"command failed ({completed.returncode}): {' '.join(arguments)}: "
            f"{completed.stderr.strip()}"
        )
    return completed.stdout.strip()


def _queue_rows() -> list[dict[str, str]]:
    output = _run(
        [
            "squeue",
            "-u",
            getpass.getuser(),
            "-h",
            "-o",
            "%i|%200j|%T|%R|%E",
        ]
    )
    rows: list[dict[str, str]] = []
    for raw in output.splitlines():
        fields = [field.strip() for field in raw.split("|", 4)]
        if len(fields) != 5:
            raise WorkflowError(f"malformed squeue row: {raw!r}")
        rows.append(
            dict(
                zip(
                    ("slurm_job_id", "job_name", "state", "reason", "dependency"),
                    fields,
                    strict=True,
                )
            )
        )
    return rows


def _manifest_context(ladder: str) -> dict[str, Any]:
    if ladder == "C":
        root = C_ROOT
        variant = C_JOINTMOE_VARIANT
        validator = validate_c_manifest
    else:
        root = D_ROOT
        variant = D_JOINTMOE_VARIANT
        validator = validate_d_manifest
    manifest_path = root / "control/launch_manifest.json"
    manifest = _load_object(manifest_path)
    validation = validator(manifest)
    if validation.get("source_drift_policy") != "record_and_continue_never_blocks_execution":
        raise WorkflowError(f"{ladder} source-drift policy is not advisory-only")
    if not validation.get("source_drift_advisories"):
        raise WorkflowError(f"{ladder} recovery expected documented source drift")
    return {
        "root": root,
        "variant": variant,
        "validator": validator,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "validation": validation,
    }


def _job_by_id(manifest: Mapping[str, Any], job_id: str) -> Mapping[str, Any]:
    matches = [row for row in manifest["jobs"] if row.get("job_id") == job_id]
    if len(matches) != 1:
        raise WorkflowError(f"manifest has {len(matches)} rows for {job_id}")
    return matches[0]


def _branch_rows(
    manifest: Mapping[str, Any], queue: Sequence[Mapping[str, str]], trunk_id: str
) -> list[dict[str, str]]:
    branch_ids = {
        str(row["job_id"])
        for row in manifest["jobs"]
        if row.get("dependencies") == [trunk_id]
        and str(row.get("job_id", "")).startswith("prod_branch_")
    }
    if len(branch_ids) != 7:
        raise WorkflowError(f"{trunk_id} has {len(branch_ids)} manifest branches, expected 7")
    matches = [
        dict(row)
        for row in queue
        if any(str(row["job_name"]).endswith(branch_id) for branch_id in branch_ids)
    ]
    if len(matches) != 7:
        raise WorkflowError(f"{trunk_id} has {len(matches)} queued branches, expected 7")
    if any("DependencyNeverSatisfied" not in row["reason"] for row in matches):
        raise WorkflowError(f"{trunk_id} branches are not all safely stranded dependencies")
    return sorted(matches, key=lambda row: row["job_name"])


def _sbatch_script(root: Path, job_id: str) -> Path:
    path = root / "control/submitted_sbatch" / f"{job_id}.controller.sbatch.sh"
    if not path.is_file():
        raise WorkflowError(f"missing frozen sbatch script: {path}")
    text = path.read_text(encoding="utf-8")
    if job_id == "prod_trunk_d_e16_k200":
        if "#SBATCH --mem=256G" not in text or "PROOF_AB_V2_RETRY_FAILED=\"1\"" not in text:
            raise WorkflowError("D/E16/K200 recovery script lost its 256G clean-retry contract")
    return path


def _update_state(
    context: Mapping[str, Any],
    *,
    job_id: str,
    slurm_job_id: str,
) -> None:
    root = Path(context["root"])
    manifest = context["manifest"]
    state_path = root / "control" / STATE_NAME
    state = _load_object(state_path)
    prior = dict(state["jobs"][job_id])
    job = _job_by_id(manifest, job_id)
    history = list(prior.get("submission_history", []))
    history.append(
        _retry_history_entry(
            prior=prior,
            job=job,
            quarantined_receipts=[],
            reason=(
                "production recovery after source-code fixed-input drift was corrected "
                "from fatal to documented advisory"
            ),
            output_root=root,
        )
    )
    state["jobs"][job_id] = {
        "slurm_job_id": slurm_job_id,
        "state": "SUBMITTED",
        "resource": job["resource"],
        "array": job.get("array"),
        "dependencies": list(job.get("dependencies", [])),
        "slurm_time_limit": job.get("slurm_time_limit"),
        "slurm_time_min": job.get("slurm_time_min"),
        "submission_history": history,
    }
    _atomic_json(state_path, state)


def recover(*, apply: bool) -> dict[str, Any]:
    contexts = {ladder: _manifest_context(ladder) for ladder in ("C", "D")}
    if apply:
        for ladder, context in contexts.items():
            _api.reconcile_workflow(
                context["manifest_path"],
                variant=context["variant"],
                validate_manifest_fn=context["validator"],
            )
    queue_before = _queue_rows()
    plan: list[dict[str, Any]] = []
    for ladder, trunk_id in TARGETS:
        context = contexts[ladder]
        branches = _branch_rows(context["manifest"], queue_before, trunk_id)
        script = _sbatch_script(Path(context["root"]), trunk_id)
        plan.append(
            {
                "ladder": ladder,
                "trunk_job_id": trunk_id,
                "sbatch_script": str(script),
                "sbatch_sha256": _file_sha256(script),
                "stranded_branches": branches,
            }
        )
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "status": "dry_run" if not apply else "applying",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": {
            "git_and_source_drift": "record_and_continue_never_blocks_execution",
            "non_code_scientific_inputs": "fail_closed",
            "running_jobs_changed": False,
        },
        "manifests": {
            ladder: {
                "path": str(context["manifest_path"]),
                "manifest_sha256": context["manifest"]["manifest_sha256"],
                "source_drift_advisories": context["validation"][
                    "source_drift_advisories"
                ],
            }
            for ladder, context in contexts.items()
        },
        "plan": plan,
        "submissions": [],
    }
    if not apply:
        receipt["receipt_sha256"] = _payload_sha256(receipt)
        return receipt

    try:
        for row in plan:
            raw_job_id = _run(["sbatch", "--parsable", row["sbatch_script"]])
            slurm_job_id = raw_job_id.split(";", 1)[0]
            if not slurm_job_id.isdigit():
                raise WorkflowError(f"sbatch returned malformed job ID: {raw_job_id!r}")
            rewired: list[dict[str, str]] = []
            for branch in row["stranded_branches"]:
                dependency = f"afterok:{slurm_job_id}"
                _run(
                    [
                        "scontrol",
                        "update",
                        f"JobId={branch['slurm_job_id']}",
                        f"Dependency={dependency}",
                    ]
                )
                rewired.append(
                    {
                        "slurm_job_id": branch["slurm_job_id"],
                        "job_name": branch["job_name"],
                        "dependency": dependency,
                    }
                )
            _update_state(
                contexts[row["ladder"]],
                job_id=row["trunk_job_id"],
                slurm_job_id=slurm_job_id,
            )
            receipt["submissions"].append(
                {
                    "ladder": row["ladder"],
                    "trunk_job_id": row["trunk_job_id"],
                    "slurm_job_id": slurm_job_id,
                    "rewired_branches": rewired,
                }
            )
        queue_after = _queue_rows()
        rewired_ids = {
            branch["slurm_job_id"]
            for submission in receipt["submissions"]
            for branch in submission["rewired_branches"]
        }
        post_rows = [row for row in queue_after if row["slurm_job_id"] in rewired_ids]
        bad = [
            row
            for row in post_rows
            if "DependencyNeverSatisfied" in row["reason"]
            or not row["dependency"].startswith("afterok:")
        ]
        if len(post_rows) != 112 or bad:
            raise WorkflowError(
                f"post-rewire audit failed: observed={len(post_rows)} bad={bad[:3]}"
            )
        receipt["post_rewire_audit"] = {
            "rewired_branch_count": len(post_rows),
            "dependency_never_satisfied_count": sum(
                "DependencyNeverSatisfied" in row["reason"] for row in queue_after
            ),
            "all_rewired_jobs_dependency_bound": True,
        }
        receipt["status"] = "applied_and_audited"
    except Exception as exc:
        receipt["status"] = "partial_failure"
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        receipt["receipt_sha256"] = _payload_sha256(receipt)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        _atomic_json(CONTROL_ROOT / stamp / "recovery_receipt.json", receipt)
    return receipt


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        print(json.dumps(recover(apply=args.apply), indent=2, sort_keys=True))
    except (OSError, ValueError, WorkflowError) as exc:
        print(f"[ERROR] {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
