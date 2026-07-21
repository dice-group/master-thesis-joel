#!/usr/bin/env python3
"""Authorize and operate the retained C/K200 legacy-manifest recovery.

The original C-v1 manifest remains immutable.  This module creates a sidecar
authorization for one exact execution commit, verifies the four completed
trunks and their full-state checkpoints, and resubmits only the 28 K200 WSD
branches plus their 28 evaluations behind a three-cell canary gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.experiments.thesis import c_v1_workflow as c_workflow
from multilingual_megatron.experiments.thesis import ab_v2_workflow as workflow


DEFAULT_MANIFEST = Path(
    "outputs/pipeline_runs/h100_c_v1_k12_fixed_lr_e32nodefix_v5/"
    "control/launch_manifest.json"
)
DEFAULT_AUTHORIZATION = Path(
    "outputs/pipeline_runs/h100_c_v1_k12_fixed_lr_e32nodefix_v5/"
    "control/recovery/c_k200_recovery_authorization.json"
)
DEFAULT_SUBMISSION = Path(
    "outputs/pipeline_runs/h100_c_v1_k12_fixed_lr_e32nodefix_v5/"
    "control/recovery/c_k200_recovery_submission.json"
)
DEFAULT_CANARY_GATE = Path(
    "outputs/pipeline_runs/h100_c_v1_k12_fixed_lr_e32nodefix_v5/"
    "control/recovery/c_k200_recovery_canary_gate.json"
)
EXPECTED_MANIFEST_SHA256 = (
    "b8e0b62006aef2aa89c45c46f92f4968bd08ca8bb20dbca185f527e98b6a8269"
)
EXPECTED_LAUNCH_COMMIT = "0d85415acc050ab9fdd997ec8f6eed8105c6c6a1"
EXPECTED_BRIDGE_COMMIT = "f79fe71e2093e65db3917d9e2ebed66456d4a3f2"
EXPECTED_TRUNK_TOKENS = 25_600_983_040
EXPECTED_FIXED_INPUT_CHANGE = (
    "src/multilingual_megatron/experiments/thesis/ab_v2_workflow.py"
)
EXPECTED_EXECUTION_DIFF_PATHS = {
    ".gitmodules",
    "external/lm-evaluation-harness",
    "external/research/research-vault",
    EXPECTED_FIXED_INPUT_CHANGE,
    "src/multilingual_megatron/experiments/thesis/c_v1_recovery.py",
    "tests/test_ab_v2_workflow.py",
    "tests/test_c_v1_recovery.py",
}
BRANCH_RE = re.compile(
    r"^prod_branch_c_e(?P<experts>1|4|16|32)_k200_d(?P<tokens>[0-9]+)$"
)
EVAL_RE = re.compile(
    r"^prod_eval_c_e(?P<experts>1|4|16|32)_k200_d(?P<tokens>[0-9]+)$"
)
CANARY_BRANCH_IDS = (
    "prod_branch_c_e1_k200_d500000000",
    "prod_branch_c_e16_k200_d500000000",
    "prod_branch_c_e32_k200_d500000000",
)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _abs(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (workflow.REPO_ROOT / path).resolve()


def _manifest(path: Path) -> dict[str, Any]:
    payload = workflow._load_object(_abs(path))
    expected = str(payload.get("manifest_sha256", ""))
    actual = workflow._payload_sha256(workflow._manifest_without_hash(payload))
    if expected != EXPECTED_MANIFEST_SHA256 or actual != expected:
        raise workflow.WorkflowError(
            f"unexpected C-v1 manifest identity: expected={EXPECTED_MANIFEST_SHA256} "
            f"declared={expected} actual={actual}"
        )
    if payload.get("study_id") != "multilingual_moe_c_v1":
        raise workflow.WorkflowError("recovery manifest is not C-v1")
    launch_commit = payload.get("git_provenance", {}).get(
        "orchestration_repo", {}
    ).get("commit")
    bridge_commit = payload.get("git_provenance", {}).get(
        "megatron_bridge_submodule", {}
    ).get("commit")
    if launch_commit != EXPECTED_LAUNCH_COMMIT or bridge_commit != EXPECTED_BRIDGE_COMMIT:
        raise workflow.WorkflowError("frozen launch Git identities are unexpected")
    return payload


def _selected_jobs(
    manifest: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ordered = workflow._topological(manifest["jobs"])
    branches = [dict(job) for job in ordered if BRANCH_RE.fullmatch(str(job["job_id"]))]
    evaluations = [dict(job) for job in ordered if EVAL_RE.fullmatch(str(job["job_id"]))]
    if len(branches) != 28 or len(evaluations) != 28:
        raise workflow.WorkflowError(
            f"C/K200 recovery must select 28 branches and 28 evaluations, got "
            f"{len(branches)} and {len(evaluations)}"
        )
    for job in branches:
        dependencies = list(job.get("dependencies", []))
        if len(dependencies) != 1 or not str(dependencies[0]).startswith("prod_trunk_c_"):
            raise workflow.WorkflowError(f"unexpected branch dependency for {job['job_id']}")
    for job in evaluations:
        dependencies = list(job.get("dependencies", []))
        if len(dependencies) != 1 or not BRANCH_RE.fullmatch(str(dependencies[0])):
            raise workflow.WorkflowError(f"unexpected evaluation dependency for {job['job_id']}")
    return branches, evaluations


def _declared_outputs(
    manifest: Mapping[str, Any], job: Mapping[str, Any]
) -> list[Path]:
    root = Path(str(manifest["output_root"])).resolve()
    launch_repo_root = Path(str(manifest["repo_root"])).resolve()
    paths: list[Path] = []
    for raw in job.get("outputs", []):
        path = Path(str(raw))
        path = (
            path.resolve()
            if path.is_absolute()
            else (launch_repo_root / path).resolve()
        )
        path.relative_to(root)
        paths.append(path)
    return paths


def _trunk_evidence(manifest: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(str(manifest["output_root"]))
    evidence: dict[str, Any] = {}
    for experts in (1, 4, 16, 32):
        job_id = f"prod_trunk_c_e{experts}_k200"
        workflow._verified_receipt_evidence(manifest, job_id)
        result_path = root / "jobs" / job_id / "result.json"
        result = workflow._load_object(result_path)
        if (
            result.get("status") != "complete"
            or result.get("role") != "trunk"
            or int(result.get("actual_end_tokens", 0)) != EXPECTED_TRUNK_TOKENS
            or result.get("training_health", {}).get("status") != "ok"
            or result.get("training_health", {}).get("errors")
        ):
            raise workflow.WorkflowError(f"trunk result is not reusable: {job_id}")
        audits = sorted((root / "jobs" / job_id).rglob("checkpoint_state_audit.json"))
        if len(audits) != 9:
            raise workflow.WorkflowError(
                f"{job_id} must have nine checkpoint-state audits, got {len(audits)}"
            )
        audit_hashes: dict[str, str] = {}
        for audit_path in audits:
            audit = workflow._load_object(audit_path)
            if audit.get("valid_full_state") is not True or audit.get("errors"):
                raise workflow.WorkflowError(f"invalid trunk checkpoint audit: {audit_path}")
            audit_hashes[str(audit_path.resolve())] = workflow._file_sha256(audit_path)
        receipt_path = workflow._receipt_path(manifest, job_id)
        evidence[job_id] = {
            "result": str(result_path.resolve()),
            "result_sha256": workflow._file_sha256(result_path),
            "receipt": str(receipt_path.resolve()),
            "receipt_sha256": workflow._file_sha256(receipt_path),
            "actual_end_tokens": EXPECTED_TRUNK_TOKENS,
            "checkpoint_audits": audit_hashes,
        }
    return evidence


def _require_no_recovery_outputs(
    manifest: Mapping[str, Any], jobs: Sequence[Mapping[str, Any]]
) -> None:
    for job in jobs:
        job_id = str(job["job_id"])
        receipt = workflow._receipt_path(manifest, job_id)
        if receipt.exists():
            raise workflow.WorkflowError(f"recovery target already has a receipt: {receipt}")
        existing = [str(path) for path in _declared_outputs(manifest, job) if path.exists()]
        if existing:
            raise workflow.WorkflowError(
                f"recovery target already owns outputs: {job_id}: {existing}"
            )


def _git_ancestor(root: Path, ancestor: str, descendant: str) -> None:
    completed = subprocess.run(
        ["git", "-C", str(root), "merge-base", "--is-ancestor", ancestor, descendant],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode:
        raise workflow.WorkflowError(
            f"recovery execution commit {descendant} does not descend from {ancestor}"
        )


def authorize(manifest_path: Path, output_path: Path) -> dict[str, Any]:
    manifest = _manifest(manifest_path)
    branches, evaluations = _selected_jobs(manifest)
    _require_no_recovery_outputs(manifest, [*branches, *evaluations])
    trunks = _trunk_evidence(manifest)

    execution_provenance = workflow._git_provenance()
    orchestration = execution_provenance["orchestration_repo"]
    bridge = execution_provenance["megatron_bridge_submodule"]
    if orchestration["tracked_diff_sha256"] != hashlib.sha256(b"").hexdigest():
        raise workflow.WorkflowError("recovery execution checkout has tracked changes")
    if bridge["commit"] != EXPECTED_BRIDGE_COMMIT:
        raise workflow.WorkflowError("recovery Bridge submodule commit changed")
    if bridge["tracked_diff_sha256"] != hashlib.sha256(b"").hexdigest():
        raise workflow.WorkflowError("recovery Bridge submodule has tracked changes")
    execution_commit = str(orchestration["commit"])
    _git_ancestor(workflow.REPO_ROOT, EXPECTED_LAUNCH_COMMIT, execution_commit)
    diff_identity = workflow._git_diff_identity(
        workflow.REPO_ROOT, EXPECTED_LAUNCH_COMMIT, execution_commit
    )
    changed_paths = {str(row["path"]) for row in diff_identity["changed_paths"]}
    if changed_paths != EXPECTED_EXECUTION_DIFF_PATHS:
        raise workflow.WorkflowError(
            "recovery execution diff has unexpected paths: "
            f"observed={sorted(changed_paths)} expected={sorted(EXPECTED_EXECUTION_DIFF_PATHS)}"
        )

    allowed_fixed_changes: dict[str, dict[str, str]] = {}
    observed_fixed_changes: set[str] = set()
    for raw_path, launch_sha in manifest["fixed_input_sha256"].items():
        execution_path = workflow._abs(str(raw_path))
        if not execution_path.is_file():
            raise workflow.WorkflowError(f"recovery fixed input is missing: {execution_path}")
        execution_sha = workflow._file_sha256(execution_path)
        if execution_sha != launch_sha:
            observed_fixed_changes.add(str(raw_path))
            allowed_fixed_changes[str(raw_path)] = {
                "launch_sha256": str(launch_sha),
                "execution_sha256": execution_sha,
            }
    if observed_fixed_changes != {EXPECTED_FIXED_INPUT_CHANGE}:
        raise workflow.WorkflowError(
            "recovery changed frozen inputs are not provenance-only: "
            f"{sorted(observed_fixed_changes)}"
        )

    allowed_jobs = [str(job["job_id"]) for job in [*branches, *evaluations]]
    payload: dict[str, Any] = {
        "schema_version": 1,
        "kind": "legacy_c_v1_k200_provenance_recovery",
        "status": "authorized",
        "created_at_utc": _utc_now(),
        "study_id": manifest["study_id"],
        "manifest_path": str(_abs(manifest_path)),
        "manifest_sha256": manifest["manifest_sha256"],
        "launch_git_provenance": manifest["git_provenance"],
        "execution_git_provenance": execution_provenance,
        "execution_diff": diff_identity,
        "allowed_fixed_input_changes": allowed_fixed_changes,
        "allowed_job_ids": allowed_jobs,
        "canary_branch_job_ids": list(CANARY_BRANCH_IDS),
        "source_trunks": trunks,
        "scope": {
            "language_count": 200,
            "experts": [1, 4, 16, 32],
            "branch_jobs": len(branches),
            "evaluation_jobs": len(evaluations),
            "non_k200_revival_forbidden": True,
        },
    }
    payload["authorization_sha256"] = workflow._payload_sha256(payload)
    output = _abs(output_path)
    workflow._atomic_json(output, payload)
    return payload


def _install_authorization_env(path: Path) -> dict[str, Any]:
    resolved = _abs(path)
    os.environ[workflow.RECOVERY_AUTHORIZATION_ENV] = str(resolved)
    os.environ[workflow.RECOVERY_AUTHORIZATION_SHA256_ENV] = workflow._file_sha256(
        resolved
    )
    return workflow._load_object(resolved)


def preflight(manifest_path: Path, authorization_path: Path) -> dict[str, Any]:
    _install_authorization_env(authorization_path)
    manifest = _manifest(manifest_path)
    validated = c_workflow.validate_manifest(manifest)
    branches, evaluations = _selected_jobs(manifest)
    for job in [*branches, *evaluations]:
        workflow._validate_recovery_job_authorization(manifest, str(job["job_id"]))
    _require_no_recovery_outputs(manifest, [*branches, *evaluations])
    trunks = _trunk_evidence(manifest)
    state_path = Path(str(manifest["output_root"])) / "control" / workflow.STATE_NAME
    state = workflow._load_state(state_path, manifest)
    cleanup_ids = [
        str(state["jobs"].get(str(job["job_id"]), {}).get("slurm_job_id", ""))
        for job in evaluations
    ]
    if any(not value for value in cleanup_ids):
        raise workflow.WorkflowError("one or more blocked evaluations lack a Slurm ID")
    return {
        "schema_version": 1,
        "status": "ready",
        "manifest_validation": validated,
        "authorization": str(_abs(authorization_path)),
        "authorization_file_sha256": workflow._file_sha256(_abs(authorization_path)),
        "branches": [str(job["job_id"]) for job in branches],
        "evaluations": [str(job["job_id"]) for job in evaluations],
        "canaries": list(CANARY_BRANCH_IDS),
        "blocked_evaluation_slurm_ids": cleanup_ids,
        "source_trunks": trunks,
    }


def _preflight_terminal_states(
    manifest: Mapping[str, Any],
    state: Mapping[str, Any],
    branches: Sequence[Mapping[str, Any]],
    evaluations: Sequence[Mapping[str, Any]],
) -> None:
    for job, expected in (
        *((job, "FAILED") for job in branches),
        *((job, "CANCELLED") for job in evaluations),
    ):
        job_id = str(job["job_id"])
        prior = state["jobs"].get(job_id, {})
        observed = workflow._normalized_slurm_state(prior.get("state"))
        if observed != expected:
            raise workflow.WorkflowError(
                f"{job_id} must be {expected} before recovery submission, got {observed!r}"
            )
        if workflow._receipt_path(manifest, job_id).exists():
            raise workflow.WorkflowError(f"recovery target unexpectedly has receipt: {job_id}")
        existing = [str(path) for path in _declared_outputs(manifest, job) if path.exists()]
        if existing:
            raise workflow.WorkflowError(f"recovery target has outputs: {job_id}: {existing}")


def _submit_one(
    manifest: Mapping[str, Any],
    runtime: Mapping[str, Any],
    state: dict[str, Any],
    state_path: Path,
    manifest_path: Path,
    job: Mapping[str, Any],
    *,
    dependency: str | None,
) -> str:
    job_id = str(job["job_id"])
    prior = dict(state["jobs"][job_id])
    history = list(prior.get("submission_history", []))
    history.append(
        workflow._retry_history_entry(
            prior=prior,
            job=job,
            quarantined_receipts=[],
            reason="authorized C/K200 legacy-manifest provenance recovery",
            output_root=Path(str(manifest["output_root"])),
        )
    )
    executor = workflow._resource_executor(runtime, str(job["resource"]))
    output_root = Path(str(manifest["output_root"]))
    job_env = workflow._job_env(manifest, job, runtime)
    job_env["PROOF_AB_V2_RETRY_FAILED"] = "1"
    slurm_id = executor.submit(
        cmd=workflow._runner_command(
            manifest_path, job_id, str(runtime["bridge_python_executable"])
        ),
        env=job_env,
        dry_run=False,
        log_path=output_root / "logs" / f"{job_id}.controller.log",
        dependency=dependency,
        job_name=f"cv1r_{job_id}",
        script_dir=output_root / "control" / "recovery" / "submitted_sbatch",
        slurm_output=output_root / "logs" / f"{job_id}.%j.log",
    )
    if not slurm_id:
        raise workflow.WorkflowError(f"Slurm returned no ID for {job_id}")
    state["jobs"][job_id] = {
        "slurm_job_id": str(slurm_id),
        "state": "SUBMITTED",
        "resource": job["resource"],
        "array": job.get("array"),
        "dependencies": list(job.get("dependencies", [])),
        "submission_history": history,
    }
    workflow._atomic_json(state_path, state)
    return str(slurm_id)


def _gate_env(manifest: Mapping[str, Any], runtime: Mapping[str, Any]) -> dict[str, str]:
    return {
        "PYTHONPATH": (
            f"{workflow.REPO_ROOT / 'external' / 'Megatron-Bridge' / '3rdparty' / 'Megatron-LM'}:"
            "src:."
        ),
        "PROOF_PIPELINE_REPO_ROOT": str(workflow.REPO_ROOT),
        "PROOF_EXPECTED_PYTHON_EXECUTABLE": str(runtime["bridge_python_executable"]),
        workflow.RECOVERY_AUTHORIZATION_ENV: os.environ[
            workflow.RECOVERY_AUTHORIZATION_ENV
        ],
        workflow.RECOVERY_AUTHORIZATION_SHA256_ENV: os.environ[
            workflow.RECOVERY_AUTHORIZATION_SHA256_ENV
        ],
    }


def _submission_plan(
    branches: Sequence[Mapping[str, Any]], evaluations: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    canaries = set(CANARY_BRANCH_IDS)
    return {
        "canary_branches": list(CANARY_BRANCH_IDS),
        "gated_branches": [
            str(job["job_id"]) for job in branches if str(job["job_id"]) not in canaries
        ],
        "evaluations": [str(job["job_id"]) for job in evaluations],
        "slurm_submit_slots": len(branches) + len(evaluations) + 1,
    }


def submit(
    manifest_path: Path,
    authorization_path: Path,
    submission_path: Path,
    *,
    dry_run: bool,
) -> dict[str, Any]:
    _install_authorization_env(authorization_path)
    manifest_path = _abs(manifest_path)
    manifest = _manifest(manifest_path)
    c_workflow.validate_manifest(manifest)
    branches, evaluations = _selected_jobs(manifest)
    plan = _submission_plan(branches, evaluations)
    if dry_run:
        return {"schema_version": 1, "status": "dry_run", **plan}

    runtime = workflow._load_object(Path(str(manifest["runtime_path"])))
    output_root = Path(str(manifest["output_root"]))
    state_path = output_root / "control" / workflow.STATE_NAME
    state = workflow._load_state(state_path, manifest)
    _preflight_terminal_states(manifest, state, branches, evaluations)
    _require_no_recovery_outputs(manifest, [*branches, *evaluations])
    _trunk_evidence(manifest)

    submission_record: dict[str, Any] = {
        "schema_version": 1,
        "status": "submitting",
        "started_at_utc": _utc_now(),
        "manifest_sha256": manifest["manifest_sha256"],
        "authorization_file_sha256": workflow._file_sha256(_abs(authorization_path)),
        "plan": plan,
        "slurm_job_ids": {},
    }
    submission_output = _abs(submission_path)
    if submission_output.exists():
        raise workflow.WorkflowError(
            f"recovery submission artifact already exists: {submission_output}"
        )
    workflow._atomic_json(submission_output, submission_record)

    jobs_by_id = {str(job["job_id"]): job for job in manifest["jobs"]}
    new_ids: dict[str, str] = {}
    for job_id in CANARY_BRANCH_IDS:
        new_ids[job_id] = _submit_one(
            manifest,
            runtime,
            state,
            state_path,
            manifest_path,
            jobs_by_id[job_id],
            dependency=None,
        )
        submission_record["slurm_job_ids"] = dict(new_ids)
        workflow._atomic_json(submission_output, submission_record)

    gate_executor = workflow._resource_executor(runtime, "cpu")
    gate_output = _abs(DEFAULT_CANARY_GATE)
    if gate_output.exists():
        raise workflow.WorkflowError(f"canary gate artifact already exists: {gate_output}")
    gate_command = [
        str(runtime["bridge_python_executable"]),
        "-m",
        "multilingual_megatron.experiments.thesis.c_v1_recovery",
        "gate",
        "--manifest",
        str(manifest_path),
        "--authorization",
        str(_abs(authorization_path)),
        "--output",
        str(gate_output),
    ]
    gate_id = gate_executor.submit(
        cmd=gate_command,
        env=_gate_env(manifest, runtime),
        dry_run=False,
        log_path=output_root / "logs" / "c_k200_recovery_canary_gate.controller.log",
        dependency="afterok:" + ":".join(new_ids[value] for value in CANARY_BRANCH_IDS),
        job_name="cv1r_c_k200_canary_gate",
        script_dir=output_root / "control" / "recovery" / "submitted_sbatch",
        slurm_output=output_root / "logs" / "c_k200_recovery_canary_gate.%j.log",
    )
    if not gate_id:
        raise workflow.WorkflowError("Slurm returned no ID for the recovery canary gate")
    submission_record["canary_gate_slurm_job_id"] = str(gate_id)
    workflow._atomic_json(submission_output, submission_record)

    for job in branches:
        job_id = str(job["job_id"])
        if job_id in new_ids:
            continue
        new_ids[job_id] = _submit_one(
            manifest,
            runtime,
            state,
            state_path,
            manifest_path,
            job,
            dependency=f"afterok:{gate_id}",
        )
        submission_record["slurm_job_ids"] = dict(new_ids)
        workflow._atomic_json(submission_output, submission_record)

    for job in evaluations:
        job_id = str(job["job_id"])
        branch_id = str(job["dependencies"][0])
        dependency = (
            f"afterok:{gate_id}"
            if branch_id in CANARY_BRANCH_IDS
            else f"afterok:{new_ids[branch_id]}"
        )
        new_ids[job_id] = _submit_one(
            manifest,
            runtime,
            state,
            state_path,
            manifest_path,
            job,
            dependency=dependency,
        )
        submission_record["slurm_job_ids"] = dict(new_ids)
        workflow._atomic_json(submission_output, submission_record)

    state["last_submission"] = {
        "through_stage": "authorized_c_k200_recovery",
        "submit_slots": len(new_ids) + 1,
        "canary_gate_slurm_job_id": str(gate_id),
        "authorization_file_sha256": submission_record["authorization_file_sha256"],
    }
    workflow._atomic_json(state_path, state)
    submission_record.update(
        {
            "status": "submitted",
            "completed_at_utc": _utc_now(),
            "slurm_job_ids": dict(new_ids),
        }
    )
    workflow._atomic_json(submission_output, submission_record)
    return submission_record


def gate(manifest_path: Path, authorization_path: Path, output_path: Path) -> dict[str, Any]:
    _install_authorization_env(authorization_path)
    manifest = _manifest(manifest_path)
    c_workflow.validate_manifest(manifest)
    root = Path(str(manifest["output_root"]))
    jobs_by_id = {str(job["job_id"]): job for job in manifest["jobs"]}
    rows: list[dict[str, Any]] = []
    for job_id in CANARY_BRANCH_IDS:
        job = jobs_by_id[job_id]
        workflow._validate_recovery_job_authorization(manifest, job_id)
        workflow._verified_receipt_evidence(manifest, job_id)
        result_path = root / "jobs" / job_id / "result.json"
        result = workflow._load_object(result_path)
        expected_arguments = dict(job["arguments"])
        target = int(expected_arguments["D"])
        actual = int(result.get("actual_end_tokens", 0))
        health = result.get("training_health", {})
        if (
            result.get("status") != "complete"
            or result.get("role") != "branch"
            or result.get("arguments") != expected_arguments
            or actual < target
            or actual - target >= 128 * 2048
            or health.get("status") != "ok"
            or health.get("errors")
        ):
            raise workflow.WorkflowError(f"canary branch result is invalid: {job_id}")
        plan_path = Path(str(result.get("segment_plan", "")))
        plan = workflow._load_object(plan_path)
        segments = plan.get("segments")
        if not isinstance(segments, list) or not segments:
            raise workflow.WorkflowError(f"canary segment plan is empty: {job_id}")
        final = segments[-1]
        audit_path = Path(str(final.get("metadata", {}).get("checkpoint_state_audit", "")))
        audit = workflow._load_object(audit_path)
        if audit.get("valid_full_state") is not True or audit.get("errors"):
            raise workflow.WorkflowError(f"canary final checkpoint is invalid: {job_id}")
        health_segments = health.get("segments")
        if not isinstance(health_segments, list) or not health_segments:
            raise workflow.WorkflowError(f"canary health has no segments: {job_id}")
        for segment in health_segments:
            if (
                segment.get("status") != "ok"
                or segment.get("max_skipped_iterations") not in (0, None)
                or segment.get("max_nan_iterations") not in (0, None)
            ):
                raise workflow.WorkflowError(f"canary training health failed: {job_id}")
        rows.append(
            {
                "job_id": job_id,
                "result": str(result_path.resolve()),
                "result_sha256": workflow._file_sha256(result_path),
                "actual_end_tokens": actual,
                "final_checkpoint_audit": str(audit_path.resolve()),
                "final_checkpoint_audit_sha256": workflow._file_sha256(audit_path),
                "receipt_sha256": workflow._file_sha256(
                    workflow._receipt_path(manifest, job_id)
                ),
            }
        )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "status": "passed",
        "completed_at_utc": _utc_now(),
        "manifest_sha256": manifest["manifest_sha256"],
        "authorization_file_sha256": workflow._file_sha256(_abs(authorization_path)),
        "canaries": rows,
    }
    payload["gate_payload_sha256"] = workflow._payload_sha256(payload)
    output = _abs(output_path)
    if output.exists():
        raise workflow.WorkflowError(f"refusing to overwrite canary gate: {output}")
    workflow._atomic_json(output, payload)
    return payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("authorize", "preflight", "reconcile", "submit", "gate"):
        child = subparsers.add_parser(name)
        child.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        if name != "authorize":
            child.add_argument("--authorization", type=Path, default=DEFAULT_AUTHORIZATION)
        if name == "authorize":
            child.add_argument("--output", type=Path, default=DEFAULT_AUTHORIZATION)
        elif name == "submit":
            child.add_argument("--output", type=Path, default=DEFAULT_SUBMISSION)
            child.add_argument("--dry-run", action="store_true")
        elif name == "gate":
            child.add_argument("--output", type=Path, default=DEFAULT_CANARY_GATE)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "authorize":
            report = authorize(args.manifest, args.output)
        elif args.command == "preflight":
            report = preflight(args.manifest, args.authorization)
        elif args.command == "reconcile":
            _install_authorization_env(args.authorization)
            report = workflow.reconcile_workflow(_abs(args.manifest))
        elif args.command == "submit":
            report = submit(
                args.manifest,
                args.authorization,
                args.output,
                dry_run=bool(args.dry_run),
            )
        elif args.command == "gate":
            report = gate(args.manifest, args.authorization, args.output)
        else:
            raise AssertionError(args.command)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    except workflow.WorkflowError as exc:
        print(f"[ERROR] {exc}", file=os.sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CANARY_BRANCH_IDS",
    "authorize",
    "gate",
    "main",
    "preflight",
    "submit",
]
