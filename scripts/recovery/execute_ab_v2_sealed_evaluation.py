#!/usr/bin/env python3
"""Execute frozen A/B-v2 evaluations with launch-root-compatible receipts.

This incident-recovery launcher imports the exact source bundle that created the
sealed production manifest.  It changes no evaluation, checkpoint, data, or
model behavior.  Its only compatibility adaptation is to resolve declared
outputs against the manifest's original repository root when writing receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


EVALUATION_ID_RE = re.compile(
    r"^prod_eval_b_e(?:1|4|16|32)_k(?:001|012|050|200)_d"
    r"(?:500000000|1000000000|2000000000|4000000000|8000000000|16000000000)$"
)
RECOVERY_KIND = "sealed_source_launch_root_output_compatibility_v1"
WORKFLOW_MODULE = (
    "multilingual_megatron.experiments.scaling."
    "stage1_ab_jointmoe_x1_production_workflow"
)


class RecoveryError(RuntimeError):
    """Raised when the sealed execution contract cannot be proven."""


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
        raise RecoveryError(f"cannot read JSON object {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RecoveryError(f"JSON evidence is not an object: {path}")
    return payload


def _git(root: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if completed.returncode:
        raise RecoveryError(
            f"git {' '.join(arguments)} failed for {root}: {completed.stderr.strip()}"
        )
    return completed.stdout.strip()


def _require_commit(root: Path, expected: str, label: str) -> None:
    actual = _git(root, "rev-parse", "HEAD")
    if actual != expected:
        raise RecoveryError(
            f"{label} commit mismatch: expected={expected} actual={actual} root={root}"
        )
    tracked = _git(root, "status", "--porcelain", "--untracked-files=no")
    if tracked:
        raise RecoveryError(f"{label} has tracked modifications: {root}\n{tracked}")


def _require_under(path: Path, root: Path, label: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise RecoveryError(f"{label} escapes {root}: {resolved}") from exc
    return resolved


def _manifest(path: Path, expected_sha256: str) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise RecoveryError(f"manifest is not a regular file: {path}")
    manifest = _load_json(path)
    declared = str(manifest.get("manifest_sha256", ""))
    candidate = dict(manifest)
    candidate.pop("manifest_sha256", None)
    actual = _payload_sha256(candidate)
    if declared != expected_sha256 or actual != declared:
        raise RecoveryError(
            "manifest identity mismatch: "
            f"expected={expected_sha256} declared={declared} actual={actual}"
        )
    return manifest


def _job(manifest: Mapping[str, Any], job_id: str) -> dict[str, Any]:
    matches = [row for row in manifest.get("jobs", []) if row.get("job_id") == job_id]
    if len(matches) != 1 or not isinstance(matches[0], dict):
        raise RecoveryError(f"manifest must contain exactly one job {job_id}")
    job = dict(matches[0])
    if job_id == "final_summary":
        if job.get("action") != "final_summary" or job.get("resource") != "cpu":
            raise RecoveryError("final summary job contract drifted")
    elif (
        not EVALUATION_ID_RE.fullmatch(job_id)
        or job.get("action") != "per_language_eval"
        or job.get("resource") != "h100"
        or job.get("stage") != "validation"
        or job.get("array") is not None
        or job.get("arguments", {}).get("ladder") != "B"
        or job.get("arguments", {}).get("purpose") != "production"
    ):
        raise RecoveryError(f"job is outside the narrow B-evaluation scope: {job_id}")
    return job


def _output_paths(
    manifest: Mapping[str, Any], job: Mapping[str, Any]
) -> tuple[Path, Path, dict[str, Path]]:
    launch_root = Path(str(manifest["repo_root"])).resolve()
    output_root = Path(str(manifest["output_root"])).resolve()
    outputs: dict[str, Path] = {}
    for raw in job.get("outputs", []):
        candidate = Path(str(raw))
        if candidate.is_symlink():
            raise RecoveryError(f"declared output is a symlink: {candidate}")
        resolved = (
            candidate.resolve()
            if candidate.is_absolute()
            else (launch_root / candidate).resolve()
        )
        _require_under(resolved, output_root, "declared output")
        try:
            key = str(resolved.relative_to(launch_root))
        except ValueError:
            key = str(resolved)
        if key in outputs:
            raise RecoveryError(f"duplicate declared output key: {key}")
        outputs[key] = resolved
    if len(outputs) != 1:
        raise RecoveryError(
            f"recovery job {job['job_id']} must declare exactly one output"
        )
    return launch_root, output_root, outputs


def _configure_sealed_imports(sealed_root: Path) -> None:
    if any(name == "multilingual_megatron" or name.startswith("multilingual_megatron.") for name in sys.modules):
        raise RecoveryError("multilingual_megatron was imported before sealed-source setup")
    source = sealed_root / "src"
    megatron_lm = sealed_root / "external" / "Megatron-Bridge" / "3rdparty" / "Megatron-LM"
    if not (source / "multilingual_megatron").is_dir() or not megatron_lm.is_dir():
        raise RecoveryError(f"sealed source bundle is incomplete: {sealed_root}")
    sealed_paths = [str(megatron_lm), str(source), str(sealed_root)]
    os.environ["PROOF_PIPELINE_REPO_ROOT"] = str(sealed_root)
    os.environ["PYTHONPATH"] = os.pathsep.join(sealed_paths)
    retained = [
        entry
        for entry in sys.path
        if entry and "multilingual-megatron-study" not in str(Path(entry).resolve())
    ]
    sys.path[:] = sealed_paths + retained
    os.chdir(sealed_root)


def _install_compatibility(
    *,
    manifest: Mapping[str, Any],
    job: Mapping[str, Any],
    launcher_sha256: str,
    sealed_commit: str,
    bridge_commit: str,
) -> tuple[Any, Any]:
    workflow = importlib.import_module(WORKFLOW_MODULE)
    runner = importlib.import_module(
        "multilingual_megatron.experiments.scaling.ab_v2.runner"
    )
    artifacts = importlib.import_module(
        "multilingual_megatron.experiments.scaling.ab_v2.artifacts"
    )
    common = importlib.import_module(
        "multilingual_megatron.experiments.scaling.ab_v2.common"
    )
    source_path = Path(workflow.__file__).resolve()
    _require_under(source_path, Path(str(common.REPO_ROOT)), "workflow source")
    workflow.validate_manifest(manifest)

    _launch_root, _output_root, expected_outputs = _output_paths(manifest, job)

    def compatible_output_hashes(executed_job: Mapping[str, Any]) -> dict[str, str]:
        if executed_job.get("job_id") != job.get("job_id"):
            raise RecoveryError("compatibility launcher received a different job")
        _unused_launch, verified_root, resolved = _output_paths(manifest, executed_job)
        hashes: dict[str, str] = {}
        for key, path in resolved.items():
            if not path.is_file() or path.is_symlink():
                raise RecoveryError(
                    f"job {executed_job['job_id']} did not produce a regular declared output: {path}"
                )
            _require_under(path, verified_root, "completed output")
            hashes[key] = _file_sha256(path)
        return hashes

    original_write_receipt = artifacts._write_receipt

    def compatible_write_receipt(
        *,
        manifest: Mapping[str, Any],
        job: Mapping[str, Any],
        status: str,
        output_hashes: Mapping[str, str],
        details: Mapping[str, Any] | None = None,
    ) -> None:
        merged = dict(details or {})
        merged["source_compatibility_recovery"] = {
            "kind": RECOVERY_KIND,
            "launcher_sha256": launcher_sha256,
            "sealed_orchestration_commit": sealed_commit,
            "sealed_bridge_commit": bridge_commit,
            "adaptation": "declared_output_resolution_only",
        }
        original_write_receipt(
            manifest=manifest,
            job=job,
            status=status,
            output_hashes=output_hashes,
            details=merged,
        )

    runner._declared_output_hashes = compatible_output_hashes
    runner._write_receipt = compatible_write_receipt
    artifacts._declared_output_hashes = compatible_output_hashes
    return workflow, expected_outputs


def _dependency_preflight(
    manifest: Mapping[str, Any], job: Mapping[str, Any], artifacts: Any
) -> dict[str, Any]:
    valid: list[str] = []
    missing: list[str] = []
    invalid: list[str] = []
    output_root = Path(str(manifest["output_root"])).resolve()
    for dependency in job.get("dependencies", []):
        receipt = output_root / "control" / "receipts" / f"{dependency}.json"
        if not receipt.is_file():
            missing.append(str(dependency))
            continue
        try:
            artifacts._verified_receipt_evidence(manifest, str(dependency))
        except Exception as exc:  # The frozen implementation owns exact receipt validation.
            invalid.append(f"{dependency}: {exc}")
        else:
            valid.append(str(dependency))
    return {"valid": valid, "missing": missing, "invalid": invalid}


def execute(args: argparse.Namespace) -> dict[str, Any]:
    launcher = Path(__file__).resolve()
    actual_launcher_sha = _file_sha256(launcher)
    if actual_launcher_sha != args.launcher_sha256:
        raise RecoveryError(
            "launcher hash mismatch: "
            f"expected={args.launcher_sha256} actual={actual_launcher_sha}"
        )
    manifest_path = args.manifest.resolve()
    manifest = _manifest(manifest_path, args.expected_manifest_sha256)
    job = _job(manifest, args.job_id)
    sealed_root = args.sealed_repo_root.resolve()
    if sealed_root == Path(str(manifest["repo_root"])).resolve():
        raise RecoveryError("sealed execution root must differ from the launch repository")
    _require_commit(sealed_root, args.expected_sealed_commit, "sealed orchestration source")
    bridge_root = sealed_root / "external" / "Megatron-Bridge"
    _require_commit(bridge_root, args.expected_bridge_commit, "sealed Bridge source")
    _configure_sealed_imports(sealed_root)
    workflow, expected_outputs = _install_compatibility(
        manifest=manifest,
        job=job,
        launcher_sha256=actual_launcher_sha,
        sealed_commit=args.expected_sealed_commit,
        bridge_commit=args.expected_bridge_commit,
    )
    artifacts = importlib.import_module(
        "multilingual_megatron.experiments.scaling.ab_v2.artifacts"
    )
    dependencies = _dependency_preflight(manifest, job, artifacts)
    if dependencies["invalid"]:
        raise RecoveryError(
            "dependency receipts failed frozen validation: " + "; ".join(dependencies["invalid"])
        )
    report = {
        "status": "preflight_ok" if args.preflight else "execution_started",
        "recovery_kind": RECOVERY_KIND,
        "job_id": args.job_id,
        "action": job["action"],
        "manifest_sha256": args.expected_manifest_sha256,
        "launcher_sha256": actual_launcher_sha,
        "sealed_repo_root": str(sealed_root),
        "sealed_orchestration_commit": args.expected_sealed_commit,
        "sealed_bridge_commit": args.expected_bridge_commit,
        "declared_outputs": {key: str(path) for key, path in expected_outputs.items()},
        "dependencies": {
            "valid_count": len(dependencies["valid"]),
            "missing_count": len(dependencies["missing"]),
            "missing": dependencies["missing"],
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if args.preflight:
        return report
    if dependencies["missing"]:
        raise RecoveryError(
            "execution lacks hash-valid dependency receipts: "
            + ", ".join(dependencies["missing"])
        )
    workflow._api.execute_job(
        manifest_path,
        args.job_id,
        variant=workflow.VARIANT,
    )
    report["status"] = "complete"
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--sealed-repo-root", type=Path, required=True)
    parser.add_argument("--expected-sealed-commit", required=True)
    parser.add_argument("--expected-bridge-commit", required=True)
    parser.add_argument("--launcher-sha256", required=True)
    parser.add_argument("--preflight", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        execute(args)
    except (RecoveryError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"[RECOVERY_ERROR] {exc}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
