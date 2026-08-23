#!/usr/bin/env python3
"""Repair an A/B-v2 branch receipt after successful training-only completion.

This is a deliberately narrow incident-recovery tool.  It never starts or
resumes training.  It writes a completion receipt only after the frozen job
contract, result, health report, segment plan, and final full-state checkpoint
all validate.  Any missing or inconsistent evidence fails closed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


BRANCH_ID_RE = re.compile(
    r"^prod_branch_b_e(?:1|4|16|32)_k(?:001|012|050|200)_d[0-9]+$"
)
RECOVERY_KIND = "sealed_worktree_output_root_receipt_repair_v1"


class RecoveryError(RuntimeError):
    """Raised when completion evidence is insufficient or inconsistent."""


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _payload_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RecoveryError(f"cannot read JSON evidence {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RecoveryError(f"JSON evidence is not an object: {path}")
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


def _under(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise RecoveryError(f"evidence escapes expected root: {resolved} not under {root}") from exc
    return resolved


def _require_file(path: Path, root: Path) -> Path:
    resolved = _under(path, root)
    if not resolved.is_file() or resolved.is_symlink():
        raise RecoveryError(f"required regular evidence file is missing: {resolved}")
    return resolved


def _manifest(path: Path, expected_sha256: str) -> dict[str, Any]:
    manifest = _load_json(path.resolve())
    declared = str(manifest.get("manifest_sha256", ""))
    candidate = dict(manifest)
    candidate.pop("manifest_sha256", None)
    actual = _payload_sha256(candidate)
    if declared != expected_sha256 or actual != declared:
        raise RecoveryError(
            "frozen manifest identity mismatch: "
            f"expected={expected_sha256} declared={declared} actual={actual}"
        )
    return manifest


def _job(manifest: Mapping[str, Any], job_id: str) -> dict[str, Any]:
    matches = [job for job in manifest.get("jobs", []) if job.get("job_id") == job_id]
    if len(matches) != 1 or not isinstance(matches[0], dict):
        raise RecoveryError(f"manifest must contain exactly one job {job_id}")
    job = dict(matches[0])
    arguments = job.get("arguments")
    if (
        not BRANCH_ID_RE.fullmatch(job_id)
        or job.get("action") != "production_train"
        or not isinstance(arguments, dict)
        or arguments.get("role") != "branch"
        or arguments.get("ladder") != "B"
        or job.get("array")
    ):
        raise RecoveryError(f"job is outside the narrow B-branch recovery scope: {job_id}")
    return job


def _hash_bound_file(raw: Any, expected_sha: Any, root: Path, label: str) -> Path:
    if not isinstance(raw, str) or not raw:
        raise RecoveryError(f"{label} path is missing")
    path = _require_file(Path(raw), root)
    actual = _file_sha256(path)
    if actual != expected_sha:
        raise RecoveryError(
            f"{label} hash mismatch: expected={expected_sha} actual={actual} path={path}"
        )
    return path


def _validate_health(health: Any, job_root: Path) -> list[dict[str, Any]]:
    if not isinstance(health, dict) or health.get("status") != "ok" or health.get("errors"):
        raise RecoveryError("training health is absent, non-ok, or contains errors")
    segments = health.get("segments")
    if not isinstance(segments, list) or not segments:
        raise RecoveryError("training health contains no segment evidence")
    evidence: list[dict[str, Any]] = []
    for index, segment in enumerate(segments):
        metrics = segment.get("metrics") if isinstance(segment, dict) else None
        if (
            not isinstance(segment, dict)
            or segment.get("status") != "ok"
            or segment.get("errors")
            or segment.get("max_nan_iterations") not in (0, None)
            or segment.get("max_skipped_iterations") not in (0, None)
            or not isinstance(metrics, dict)
            or metrics.get("finite_loss_and_gradients") is not True
            or int(metrics.get("nonfinite_grad_norm_count", -1)) != 0
            or int(metrics.get("nonfinite_lm_loss_count", -1)) != 0
        ):
            raise RecoveryError(f"training health failed for segment {index}")
        log = _hash_bound_file(
            segment.get("log_path"), segment.get("log_sha256"), job_root, f"segment {index} log"
        )
        evidence.append(
            {
                "segment_index": index,
                "log": str(log),
                "log_sha256": _file_sha256(log),
                "last_iteration": metrics.get("last_iteration"),
                "observed_tokens": metrics.get("observed_tokens"),
                "loss_observations": segment.get("loss_observations"),
                "gradient_norm_observations": segment.get("gradient_norm_observations"),
            }
        )
    return evidence


def _validate_completion(
    manifest: Mapping[str, Any], job: Mapping[str, Any]
) -> tuple[Path, dict[str, Any]]:
    output_root = Path(str(manifest["output_root"])).resolve()
    repo_root = Path(str(manifest["repo_root"])).resolve()
    job_id = str(job["job_id"])
    job_root = _under(output_root / "jobs" / job_id, output_root)
    outputs = job.get("outputs")
    if not isinstance(outputs, list) or len(outputs) != 1:
        raise RecoveryError(f"{job_id} must declare exactly one completion output")
    raw_output = Path(str(outputs[0]))
    result_path = raw_output.resolve() if raw_output.is_absolute() else (repo_root / raw_output).resolve()
    result_path = _require_file(result_path, job_root)
    if result_path != job_root / "result.json":
        raise RecoveryError(f"unexpected branch completion output: {result_path}")

    result = _load_json(result_path)
    arguments = dict(job["arguments"])
    target = int(arguments["D"])
    actual = int(result.get("actual_end_tokens", 0))
    if (
        result.get("status") != "complete"
        or result.get("role") != "branch"
        or result.get("job_id") != job_id
        or result.get("arguments") != arguments
        or result.get("peak_lr") != arguments.get("peak_lr")
        or actual < target
    ):
        raise RecoveryError(f"branch result does not satisfy its frozen contract: {job_id}")

    plan_path = _hash_bound_file(
        result.get("segment_plan"), result.get("segment_plan_sha256"), job_root, "segment plan"
    )
    training_manifest_path = _hash_bound_file(
        result.get("training_manifest"),
        result.get("training_manifest_sha256"),
        job_root,
        "training manifest",
    )
    plan = _load_json(plan_path)
    training_manifest = _load_json(training_manifest_path)
    expected_samples = int(result.get("expected_consumed_samples", -1))
    final_step = int(result.get("final_checkpoint_step", -1))
    sequence_length = int(plan.get("policy", {}).get("seq_length", -1))
    if (
        plan.get("plan_role") != "branch"
        or int(plan.get("branch_target_tokens", -1)) != target
        or int(plan.get("actual_end_tokens", plan.get("expected_tokens", -1))) != actual
        or int(plan.get("expected_consumed_samples", -1)) != expected_samples
        or int(plan.get("final_cumulative_step", -1)) != final_step
        or sequence_length <= 0
        or expected_samples * sequence_length != actual
    ):
        raise RecoveryError(f"segment plan disagrees with result: {job_id}")
    if training_manifest.get("status") not in ("complete", None):
        raise RecoveryError(f"training manifest is not complete: {job_id}")

    health_evidence = _validate_health(result.get("training_health"), job_root)
    segments = plan.get("segments")
    if not isinstance(segments, list) or not segments:
        raise RecoveryError("segment plan contains no segments")
    final_segment = segments[-1]
    metadata = final_segment.get("metadata") if isinstance(final_segment, dict) else None
    audit_raw = metadata.get("checkpoint_state_audit") if isinstance(metadata, dict) else None
    if not isinstance(audit_raw, str) or not audit_raw:
        candidates = sorted(job_root.rglob("checkpoint_state_audit.json"))
        if len(candidates) != len(segments):
            raise RecoveryError("cannot uniquely bind checkpoint audits to the segment plan")
        audit_path = candidates[-1]
    else:
        audit_path = Path(audit_raw)
    audit_path = _require_file(audit_path, job_root)
    audit = _load_json(audit_path)
    checkpoint_root = _under(Path(str(result.get("final_checkpoint_root", ""))), job_root)
    latest = _require_file(checkpoint_root / "latest_checkpointed_iteration.txt", checkpoint_root)
    latest_step = int(latest.read_text(encoding="utf-8").strip())
    required_state = (
        "has_model_state",
        "has_optimizer_state",
        "has_rng_state",
        "has_scheduler_state",
    )
    if (
        audit.get("valid_full_state") is not True
        or audit.get("errors")
        or any(audit.get(field) is not True for field in required_state)
        or Path(str(audit.get("checkpoint_root", ""))).resolve() != checkpoint_root
        or int(audit.get("latest_step", -1)) != final_step
        or int(audit.get("selected_step", -1)) != final_step
        or int(audit.get("train_state_step", -1)) != final_step
        or int(audit.get("consumed_train_samples", -1)) != expected_samples
        or latest_step != final_step
    ):
        raise RecoveryError(f"final checkpoint is not valid reusable full state: {job_id}")

    output_key = str(result_path.relative_to(repo_root))
    evidence = {
        "schema_version": 1,
        "status": "passed",
        "recovery_kind": RECOVERY_KIND,
        "manifest_sha256": manifest["manifest_sha256"],
        "job_id": job_id,
        "target_tokens": target,
        "actual_end_tokens": actual,
        "expected_consumed_samples": expected_samples,
        "final_checkpoint_step": final_step,
        "result": str(result_path),
        "result_sha256": _file_sha256(result_path),
        "segment_plan": str(plan_path),
        "segment_plan_sha256": _file_sha256(plan_path),
        "training_manifest": str(training_manifest_path),
        "training_manifest_sha256": _file_sha256(training_manifest_path),
        "checkpoint_state_audit": str(audit_path),
        "checkpoint_state_audit_sha256": _file_sha256(audit_path),
        "checkpoint_root": str(checkpoint_root),
        "health_segments": health_evidence,
        "declared_output_key": output_key,
    }
    return result_path, evidence


def _verify_receipt(
    receipt: Mapping[str, Any], manifest: Mapping[str, Any], job: Mapping[str, Any]
) -> None:
    candidate = dict(receipt)
    declared_hash = candidate.pop("receipt_sha256", None)
    if declared_hash != _payload_sha256(candidate):
        raise RecoveryError("receipt payload hash mismatch")
    result_path, _ = _validate_completion(manifest, job)
    repo_root = Path(str(manifest["repo_root"])).resolve()
    key = str(result_path.relative_to(repo_root))
    if (
        receipt.get("schema_version") != 1
        or receipt.get("manifest_sha256") != manifest.get("manifest_sha256")
        or receipt.get("job_id") != job.get("job_id")
        or receipt.get("array_task_id") is not None
        or receipt.get("status") != "complete"
        or receipt.get("output_sha256") != {key: _file_sha256(result_path)}
    ):
        raise RecoveryError(f"completion receipt is invalid for {job['job_id']}")


def repair(
    manifest_path: Path,
    job_id: str,
    expected_manifest_sha256: str,
    evidence_dir: Path,
    source_slurm_job_id: str,
    recovery_script_sha256: str,
) -> dict[str, Any]:
    manifest = _manifest(manifest_path, expected_manifest_sha256)
    job = _job(manifest, job_id)
    output_root = Path(str(manifest["output_root"])).resolve()
    receipts = output_root / "control" / "receipts"
    receipt_path = receipts / f"{job_id}.json"
    if receipt_path.exists():
        receipt = _load_json(receipt_path)
        _verify_receipt(receipt, manifest, job)
        return {"status": "already_complete", "job_id": job_id, "receipt": str(receipt_path)}

    result_path, evidence = _validate_completion(manifest, job)
    evidence.update(
        {
            "repaired_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source_slurm_job_id": source_slurm_job_id,
            "repair_slurm_job_id": os.getenv("SLURM_JOB_ID", "local"),
            "recovery_script_sha256": recovery_script_sha256,
        }
    )
    evidence["evidence_sha256"] = _payload_sha256(evidence)
    evidence_path = evidence_dir.resolve() / f"{job_id}.json"
    if evidence_path.exists():
        existing = _load_json(evidence_path)
        if existing != evidence:
            raise RecoveryError(f"refusing to overwrite differing recovery evidence: {evidence_path}")
    else:
        _atomic_json(evidence_path, evidence)

    repo_root = Path(str(manifest["repo_root"])).resolve()
    output_key = str(result_path.relative_to(repo_root))
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "manifest_sha256": manifest["manifest_sha256"],
        "job_id": job_id,
        "slurm_job_id": source_slurm_job_id,
        "array_task_id": None,
        "status": "complete",
        "output_sha256": {output_key: _file_sha256(result_path)},
        "details": {
            "recovery_kind": RECOVERY_KIND,
            "repair_slurm_job_id": os.getenv("SLURM_JOB_ID", "local"),
            "evidence": str(evidence_path),
            "evidence_sha256": _file_sha256(evidence_path),
            "recovery_script_sha256": recovery_script_sha256,
        },
    }
    receipt["receipt_sha256"] = _payload_sha256(receipt)
    _atomic_json(receipt_path, receipt)
    _verify_receipt(_load_json(receipt_path), manifest, job)
    return {
        "status": "repaired",
        "job_id": job_id,
        "receipt": str(receipt_path),
        "receipt_sha256": _file_sha256(receipt_path),
        "evidence": str(evidence_path),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--source-slurm-job-id", required=True)
    parser.add_argument("--recovery-script-sha256", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        own_sha = _file_sha256(Path(__file__).resolve())
        if own_sha != args.recovery_script_sha256:
            raise RecoveryError(
                f"recovery script identity mismatch: expected={args.recovery_script_sha256} actual={own_sha}"
            )
        report = repair(
            args.manifest,
            args.job_id,
            args.expected_manifest_sha256,
            args.evidence_dir,
            args.source_slurm_job_id,
            args.recovery_script_sha256,
        )
    except RecoveryError as exc:
        print(f"[RECOVERY_ERROR] {exc}", flush=True)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
