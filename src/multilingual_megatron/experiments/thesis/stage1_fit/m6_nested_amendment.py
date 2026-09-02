"""One-shot numerical-convergence amendment for one failed M6 inner audit cell.

This sidecar never scores a held-out trajectory and never changes the retained
fit.  It reruns the three already-registered basin starts once under the
repository's existing strict optimizer settings, while preserving the original
failed audit as immutable evidence.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import sys
from typing import Any, Mapping

import numpy as np

from .data import canonical_json_sha256, sha256_file
from .execution import (
    _bounds,
    _fit_record,
    load_manifest,
    load_problem,
    read_json,
    result_path,
    runtime_provenance,
    write_json_once,
    write_text_once,
)
from .fit import (
    OBJECTIVE_RELATIVE_TOLERANCE,
    PREDICTION_ABSOLUTE_TOLERANCE,
    StartPoint,
    equivalence_check,
    run_projected_start,
)
from . import m6_nested as nested


PLAN_SCHEMA = "stage1_m6_nested_basin_amendment_plan/v1"
CLAIM_SCHEMA = "stage1_m6_nested_basin_amendment_claim/v1"
TASK_SCHEMA = "stage1_m6_nested_basin_amendment_task/v1"
RUN_SCHEMA = "stage1_m6_nested_basin_amendment_run/v1"
ACCEPTANCE_SCHEMA = "stage1_m6_nested_basin_amendment_acceptance/v1"
PROTOCOL = "stage1_m6_nested_one_cell_strict_basin/v1"

TARGET_MODEL = "M6"
TARGET_CELL = "outer_B__K200_common_languages"
STRICT_FTOL = 1e-14
STRICT_GTOL = 1e-8
STRICT_MAX_ITERATIONS = 20_000
EXPECTED_STARTS = 3
CONSUMER_FILENAME = "m6_nested_amended.py"
THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
SCHEDULER_VARIABLES = (
    "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
    "SLURM_ARRAY_TASK_COUNT", "SLURM_ARRAY_TASK_MIN", "SLURM_ARRAY_TASK_MAX",
    "SLURM_ARRAY_TASK_STEP", "SLURM_CPUS_PER_TASK", "SLURM_RESTART_COUNT",
)

CLAIM_BOUNDARY = (
    "The registered inner numerical audit failed one M6 cell under the original "
    "optimizer settings. This disclosed post-observation, one-shot stricter-convergence "
    "rerun uses the same three starts and unchanged 1e-6/1e-4 equivalence thresholds. "
    "No model, lambda, membership, retained fit, selection rule, or outer score changes. "
    "Acceptance only restores eligibility for the predeclared inner and final gates. "
    "The campaign remains post-selection, winner-only same-64-trajectory nested internal "
    "sensitivity, not prospective confirmation; registered M2 remains authoritative."
)

DIAGNOSTIC_DISCLOSURE = {
    "status": "unsealed_motivation_only",
    "strict_diagnostic_was_run_before_plan": True,
    "accepted_as_evidence": False,
    "observed_maximum_absolute_prediction_differences": [
        5.769595787086246e-05,
        6.290991381607824e-05,
        6.140004821553191e-05,
    ],
}


class M6NestedAmendmentError(RuntimeError):
    """Raised when the one-cell amendment loses its frozen identity."""


def _seal(payload: Mapping[str, Any], field: str) -> dict[str, Any]:
    value = dict(payload)
    value[field] = canonical_json_sha256(payload)
    return value


def _sealed(path: Path, *, field: str, schema: str) -> Mapping[str, Any]:
    payload = read_json(path)
    unsigned = dict(payload)
    digest = unsigned.pop(field, None)
    if payload.get("schema_version") != schema or digest != canonical_json_sha256(unsigned):
        raise M6NestedAmendmentError(f"invalid {schema} artifact: {path}")
    return payload


def _binding(path: Path, *, embedded_field: str) -> dict[str, str]:
    path = path.resolve()
    payload = read_json(path)
    embedded = payload.get(embedded_field)
    if not isinstance(embedded, str):
        raise M6NestedAmendmentError(f"{path} lacks {embedded_field}")
    return {
        "path": str(path),
        "file_sha256": sha256_file(path),
        embedded_field: embedded,
    }


def _file_binding(path: Path) -> dict[str, str]:
    path = path.resolve()
    if not path.is_file():
        raise M6NestedAmendmentError(f"bound file is missing: {path}")
    return {"path": str(path), "file_sha256": sha256_file(path)}


def _verify_binding(binding: Mapping[str, Any], *, embedded_field: str) -> Path:
    if set(binding) != {"path", "file_sha256", embedded_field}:
        raise M6NestedAmendmentError("artifact binding is malformed")
    path = Path(str(binding["path"]))
    if not path.is_file() or sha256_file(path) != binding["file_sha256"]:
        raise M6NestedAmendmentError(f"bound artifact changed: {path}")
    if read_json(path).get(embedded_field) != binding[embedded_field]:
        raise M6NestedAmendmentError(f"embedded {embedded_field} changed: {path}")
    return path


def _verify_file_binding(binding: Mapping[str, Any]) -> Path:
    if set(binding) != {"path", "file_sha256"}:
        raise M6NestedAmendmentError("file binding is malformed")
    path = Path(str(binding["path"]))
    if not path.is_file() or sha256_file(path) != binding["file_sha256"]:
        raise M6NestedAmendmentError(f"bound file changed: {path}")
    return path


def _source_binding() -> dict[str, str]:
    path = Path(__file__).resolve()
    return {"path": str(path), "file_sha256": sha256_file(path)}


def _consumer_source_binding() -> dict[str, str]:
    path = Path(__file__).with_name(CONSUMER_FILENAME).resolve()
    return _file_binding(path)


def _verify_source(binding: Mapping[str, Any]) -> None:
    if set(binding) != {"path", "file_sha256"}:
        raise M6NestedAmendmentError("amendment source binding is malformed")
    path = Path(str(binding["path"]))
    if path != Path(__file__).resolve() or not path.is_file() \
            or sha256_file(path) != binding["file_sha256"]:
        raise M6NestedAmendmentError("amendment runner source changed")


def _task_path(plan: Mapping[str, Any], task_index: int) -> Path:
    return Path(str(plan["output_root"])) / "m6_nested" / "amendments" / "tasks" \
        / str(plan["plan_sha256"])[:20] / f"task-{task_index:02d}.json"


def _claim_path(plan: Mapping[str, Any], task_index: int) -> Path:
    return Path(str(plan["output_root"])) / "m6_nested" / "amendments" / "claims" \
        / str(plan["plan_sha256"])[:20] / f"task-{task_index:02d}.json"


def _run_path(plan: Mapping[str, Any]) -> Path:
    return Path(str(plan["output_root"])) / "m6_nested" / "amendments" / "runs" \
        / f"run-{str(plan['plan_sha256'])[:20]}.json"


def _acceptance_path(plan: Mapping[str, Any]) -> Path:
    return Path(str(plan["output_root"])) / "m6_nested" / "amendments" / "accepted" \
        / f"acceptance-{str(plan['plan_sha256'])[:20]}.json"


def _original_checks(*, retained: Mapping[str, Any], base_manifest: Mapping[str, Any],
        basin_result: Mapping[str, Any], basin_manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    retained_prediction = nested._record_prediction(retained, manifest=base_manifest)
    records = list(nested._records(basin_manifest))
    records.sort(key=lambda item: int(item.get("start_index", -1)))
    if len(records) != EXPECTED_STARTS:
        raise M6NestedAmendmentError("original basin result does not contain exactly three starts")
    checks = []
    for record in records:
        if record.get("success") is not True or not isinstance(record.get("coordinates"), list) \
                or not isinstance(record.get("objective"), (int, float)) \
                or not math.isfinite(float(record["objective"])):
            raise M6NestedAmendmentError("original basin start is not a successful finite fit")
        check = equivalence_check(
            float(retained["objective"]),
            float(record["objective"]),
            retained_prediction,
            nested._record_prediction(record, manifest=basin_manifest),
        )
        checks.append({
            "start_index": int(record["start_index"]),
            "start_id": str(record["start_id"]),
            "relative_objective_difference": check.relative_objective_difference,
            "maximum_absolute_prediction_difference":
                check.maximum_absolute_prediction_difference,
            "equivalent": check.equivalent,
        })
    return checks


def _scientific_contract(manifest: Mapping[str, Any]) -> dict[str, Any]:
    fit = manifest["fit"]
    return {
        "input": manifest["input"],
        "fit": {key: fit.get(key) for key in (
            "model", "fold_id", "replicate_id", "objective", "delta", "bounds",
            "regularization")},
        "membership": manifest["membership"],
        "review_only": manifest["review_only"],
        "provenance": manifest["provenance"],
    }


def _eligibility(index_path: Path, audit_index_path: Path,
        failed_audit_path: Path) -> dict[str, Any]:
    index = nested._index(index_path, schemas=(nested.INDEX_SCHEMA,))
    audit_index = nested._index(audit_index_path, schemas=(nested.AUDIT_INDEX_SCHEMA,))
    failed = nested._sealed(read_json(failed_audit_path), "audit_sha256")
    if index.get("stage") != "inner" or audit_index.get("stage") != "inner-audit":
        raise M6NestedAmendmentError("amendment applies only to the registered inner campaign")
    audit_parent = audit_index.get("base_index", {})
    if audit_parent.get("index_sha256") != index["index_sha256"] \
            or Path(str(audit_parent.get("path"))).resolve() != index_path.resolve():
        raise M6NestedAmendmentError("audit index belongs to another inner index")
    if failed.get("schema_version") != nested.AUDIT_SCHEMA \
            or failed.get("status") != "failed" \
            or failed.get("base_index_sha256") != index["index_sha256"] \
            or failed.get("audit_index_sha256") != audit_index["index_sha256"]:
        raise M6NestedAmendmentError("amendment requires the exact bound failed audit")
    profile_path = Path(str(index.get("profile", {}).get("path")))
    if not profile_path.is_file() \
            or sha256_file(profile_path) != index.get("profile", {}).get("file_sha256"):
        raise M6NestedAmendmentError("inner index profile binding changed")
    profile = nested.load_profile(profile_path)
    receipt_path = Path(str(index.get("confirmation_receipt", {}).get("path")))
    receipt = nested._confirmation_receipt(receipt_path, profile)
    if receipt.get("receipt_sha256") \
            != index.get("confirmation_receipt", {}).get("receipt_sha256"):
        raise M6NestedAmendmentError("inner index confirmation receipt changed")

    expected = {(str(model), str(cell)) for model, cells in index["manifests"].items()
        for cell in cells}
    items = {(str(item.get("model")), str(item.get("cell"))): item
        for item in failed.get("items", [])}
    if set(items) != expected or len(items) != len(failed.get("items", [])):
        raise M6NestedAmendmentError("failed audit inventory is incomplete or duplicated")
    failed_keys = [key for key, item in items.items() if item.get("status") != "healthy"]
    target_key = (TARGET_MODEL, TARGET_CELL)
    if failed_keys != [target_key]:
        raise M6NestedAmendmentError("exactly the registered one-cell basin failure is required")
    item = items[target_key]
    minimum_alpha = float(item.get("minimum_alpha", math.nan))
    minimum_beta = float(item.get("minimum_beta", math.nan))
    if int(item.get("equivalent_basin_starts", -1)) != 1 \
            or item.get("direct_equivalence", {}).get("resolved") is not True \
            or item.get("rejected_boundary_contacts") != [] \
            or not bool(item.get("bound_scaled_shared_prediction_jacobian", {}).get("full_rank")) \
            or not math.isfinite(minimum_alpha) or minimum_alpha <= 0.0 \
            or not math.isfinite(minimum_beta) or minimum_beta <= 0.0:
        raise M6NestedAmendmentError("failed cell has a non-basin numerical failure")

    base_manifest_path = Path(str(index["manifests"][TARGET_MODEL][TARGET_CELL]))
    basin_manifest_path = Path(str(
        audit_index["manifests"][TARGET_MODEL][f"{TARGET_CELL}:basin"]))
    direct_manifest_path = Path(str(
        audit_index["manifests"][TARGET_MODEL][f"{TARGET_CELL}:direct"]))
    base_result, base_manifest = nested._current_result(base_manifest_path, index)
    basin_result, basin_manifest = nested._current_result(basin_manifest_path, audit_index)
    direct_result, direct_manifest = nested._current_result(direct_manifest_path, audit_index)
    if item.get("base_result_sha256") != base_result["result_sha256"] \
            or item.get("basin_result_sha256") != basin_result["result_sha256"] \
            or item.get("direct_result_sha256") != direct_result["result_sha256"]:
        raise M6NestedAmendmentError("failed audit result bindings changed")
    if direct_result.get("selected", {}).get("direct_equivalence") \
            != item.get("direct_equivalence"):
        raise M6NestedAmendmentError("direct-equivalence evidence changed")
    scientific_contract = _scientific_contract(base_manifest)
    if _scientific_contract(basin_manifest) != scientific_contract \
            or _scientific_contract(direct_manifest) != scientific_contract:
        raise M6NestedAmendmentError(
            "base, basin, and direct manifests do not share one scientific contract")

    explicit = list(basin_manifest.get("fit", {}).get("explicit_starts", []))
    if len(explicit) != EXPECTED_STARTS or int(basin_manifest["fit"]["start_count"]) \
            != EXPECTED_STARTS:
        raise M6NestedAmendmentError("basin manifest does not freeze exactly three starts")
    starts = [{
        "start_index": number,
        "start_id": str(start["start_id"]),
        "kind": str(start["kind"]),
        "values": [float(value) for value in start["values"]],
    } for number, start in enumerate(explicit)]
    if any(start["kind"] != "basin" for start in starts):
        raise M6NestedAmendmentError("amendment target is not the original basin start set")

    checks = _original_checks(retained=base_result["selected"],
        base_manifest=base_manifest, basin_result=basin_result,
        basin_manifest=basin_manifest)
    if [check["start_id"] for check in checks] != [start["start_id"] for start in starts] \
            or any(check["relative_objective_difference"]
                > OBJECTIVE_RELATIVE_TOLERANCE for check in checks) \
            or sum(bool(check["equivalent"]) for check in checks) != 1 \
            or sum(check["maximum_absolute_prediction_difference"]
                > PREDICTION_ABSOLUTE_TOLERANCE for check in checks) != 2:
        raise M6NestedAmendmentError("observed failure is not the registered marginal basin case")

    fit = base_manifest["fit"]
    return {
        "index_path": index_path.resolve(),
        "audit_index_path": audit_index_path.resolve(),
        "failed_audit_path": failed_audit_path.resolve(),
        "index": index,
        "audit_index": audit_index,
        "failed_audit": failed,
        "failed_item": item,
        "base_result": base_result,
        "base_manifest": base_manifest,
        "base_manifest_path": base_manifest_path,
        "basin_result": basin_result,
        "basin_manifest": basin_manifest,
        "basin_manifest_path": basin_manifest_path,
        "direct_result": direct_result,
        "direct_manifest": direct_manifest,
        "direct_manifest_path": direct_manifest_path,
        "profile": profile,
        "profile_path": profile_path,
        "receipt": receipt,
        "receipt_path": receipt_path,
        "starts": starts,
        "original_checks": checks,
        "fit_contract": {
            "model": fit["model"],
            "fold_id": fit["fold_id"],
            "objective": fit["objective"],
            "delta": fit["delta"],
            "bounds": fit["bounds"],
            "regularization": fit.get("regularization"),
            "fit_rows_content_sha256": base_manifest["input"]["fit_rows_content_sha256"],
            "membership_sha256": base_manifest["membership"]["membership_sha256"],
        },
        "scientific_contract": scientific_contract,
    }


def _execution_contract(eligible: Mapping[str, Any]) -> dict[str, Any]:
    execution = eligible["base_manifest"]["execution"]
    return {
        "blas_threads": 1,
        "memory": execution["memory"],
        "time_limit": execution["time_limit"],
        "partition": execution.get("partition"),
        "account": execution.get("account"),
        "reservation": execution.get("reservation"),
        "repository": str(Path(__file__).resolve().parents[5]),
        "python": str(Path(sys.executable).resolve()),
        "slurm_array": "0-2%3",
        "cpus_per_task": 1,
        "requeue": False,
    }


def _amendment_id(failed_audit_sha256: str) -> str:
    return canonical_json_sha256({
        "protocol": PROTOCOL,
        "failed_audit_sha256": failed_audit_sha256,
    })


def _plan_path(root: Path, amendment_id: str) -> Path:
    return root / "m6_nested" / "amendments" / "plans" \
        / f"plan-{amendment_id[:20]}.json"


def _script_path(root: Path, amendment_id: str) -> Path:
    return root / "slurm" / f"m6-nested-inner-basin-amendment-{amendment_id[:12]}.sbatch"


def _attempt_root(root: Path, amendment_id: str) -> Path:
    return root / "logs" / "attempts" / f"amendment-{amendment_id[:20]}"


def _slurm_script(plan_path: Path, amendment_id: str,
        execution: Mapping[str, Any]) -> str:
    root = Path(str(execution["repository"]))
    attempt_root = _attempt_root(Path(str(plan_path.parents[3])), amendment_id)
    directives = [
        "#!/bin/bash",
        "#SBATCH --job-name=s1fit-m6-inner-amend",
        f"#SBATCH --array={execution['slurm_array']}",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={execution['cpus_per_task']}",
        f"#SBATCH --mem={execution['memory']}",
        f"#SBATCH --time={execution['time_limit']}",
        "#SBATCH --no-requeue",
        f"#SBATCH --chdir={root}",
        f"#SBATCH --output={attempt_root / 'slurm-%A_%a.out'}",
    ]
    for key, flag in (("partition", "partition"), ("account", "account"),
            ("reservation", "reservation")):
        if execution.get(key):
            directives.append(f"#SBATCH --{flag}={execution[key]}")
    body = ["set -euo pipefail"]
    body.extend(f"export {name}=1" for name in THREAD_VARIABLES)
    body.append("export PYTHONPATH=" + shlex.quote(f"{root / 'src'}:{root}"))
    body.append(
        shlex.quote(str(execution["python"]))
        + " -m multilingual_megatron.experiments.thesis.stage1_fit.m6_nested_amendment"
        + " run-task --plan " + shlex.quote(str(plan_path.resolve()))
        + ' --task-index "$SLURM_ARRAY_TASK_ID"'
    )
    return "\n".join(directives + [""] + body) + "\n"


def _plan_unsigned(eligible: Mapping[str, Any], *, root: Path,
        amendment_id: str, submission_script: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": PLAN_SCHEMA,
        "protocol": PROTOCOL,
        "amendment_id": amendment_id,
        "status": "planned",
        "exploratory": True,
        "output_root": str(root.resolve()),
        "amendment_source": _source_binding(),
        "consumer_source": _consumer_source_binding(),
        "submission_script": dict(submission_script),
        "base_index": _binding(eligible["index_path"], embedded_field="index_sha256"),
        "audit_index": _binding(eligible["audit_index_path"], embedded_field="index_sha256"),
        "failed_audit": _binding(eligible["failed_audit_path"],
            embedded_field="audit_sha256"),
        "profile": _file_binding(eligible["profile_path"]),
        "confirmation_receipt": _binding(eligible["receipt_path"],
            embedded_field="receipt_sha256"),
        "base_manifest": _binding(eligible["base_manifest_path"],
            embedded_field="manifest_sha256"),
        "base_result": _binding(result_path(eligible["base_manifest"]),
            embedded_field="result_sha256"),
        "basin_manifest": _binding(eligible["basin_manifest_path"],
            embedded_field="manifest_sha256"),
        "basin_result": _binding(result_path(eligible["basin_manifest"]),
            embedded_field="result_sha256"),
        "direct_manifest": _binding(eligible["direct_manifest_path"],
            embedded_field="manifest_sha256"),
        "direct_result": _binding(result_path(eligible["direct_manifest"]),
            embedded_field="result_sha256"),
        "target": {"model": TARGET_MODEL, "cell": TARGET_CELL},
        "fit_contract": eligible["fit_contract"],
        "scientific_contract": eligible["scientific_contract"],
        "numerical_provenance": eligible["base_manifest"]["provenance"],
        "starts": eligible["starts"],
        "original_failed_checks": eligible["original_checks"],
        "strict_settings": {
            "ftol": STRICT_FTOL,
            "gtol": STRICT_GTOL,
            "maximum_iterations": STRICT_MAX_ITERATIONS,
        },
        "equivalence_thresholds": {
            "relative_objective": OBJECTIVE_RELATIVE_TOLERANCE,
            "maximum_absolute_prediction": PREDICTION_ABSOLUTE_TOLERANCE,
        },
        "execution": _execution_contract(eligible),
        "diagnostic_disclosure": DIAGNOSTIC_DISCLOSURE,
        "claim_boundary": CLAIM_BOUNDARY,
    }


def _existing_plan_for_audit(root: Path, failed_audit_sha256: str) -> Path | None:
    directory = root / "m6_nested" / "amendments" / "plans"
    if not directory.is_dir():
        return None
    for path in sorted(directory.glob("plan-*.json")):
        payload = _sealed(path, field="plan_sha256", schema=PLAN_SCHEMA)
        if payload.get("failed_audit", {}).get("audit_sha256") == failed_audit_sha256:
            return path
    return None


def plan(index_path: Path, audit_index_path: Path,
        failed_audit_path: Path) -> dict[str, Any]:
    eligible = _eligibility(index_path, audit_index_path, failed_audit_path)
    root = Path(str(eligible["index"]["output_root"])).resolve()
    previous = _existing_plan_for_audit(root, eligible["failed_audit"]["audit_sha256"])
    if previous is not None:
        raise M6NestedAmendmentError(
            f"the one-shot amendment was already planned: {previous}")
    amendment_id = _amendment_id(eligible["failed_audit"]["audit_sha256"])
    plan_path = _plan_path(root, amendment_id)
    script_path = _script_path(root, amendment_id)
    _attempt_root(root, amendment_id).mkdir(parents=True, exist_ok=True)
    execution = _execution_contract(eligible)
    write_text_once(script_path,
        _slurm_script(plan_path, amendment_id, execution))
    script_binding = _file_binding(script_path)
    payload = _seal(_plan_unsigned(eligible, root=root,
        amendment_id=amendment_id, submission_script=script_binding), "plan_sha256")
    if not write_json_once(plan_path, payload):
        raise M6NestedAmendmentError(f"the one-shot amendment was already planned: {plan_path}")
    return {
        "plan_path": str(plan_path),
        "plan_sha256": payload["plan_sha256"],
        "script_path": str(script_path),
        "script_file_sha256": script_binding["file_sha256"],
        "tasks": EXPECTED_STARTS,
        "submitted": False,
    }


def _load_plan(path: Path) -> Mapping[str, Any]:
    value = _sealed(path, field="plan_sha256", schema=PLAN_SCHEMA)
    required = {
        "schema_version", "protocol", "amendment_id", "status", "exploratory",
        "output_root", "amendment_source", "consumer_source", "submission_script",
        "base_index", "audit_index", "failed_audit", "profile",
        "confirmation_receipt", "base_manifest", "base_result", "basin_manifest",
        "basin_result", "direct_manifest", "direct_result", "target", "fit_contract",
        "scientific_contract", "numerical_provenance", "starts",
        "original_failed_checks", "strict_settings", "equivalence_thresholds",
        "execution", "diagnostic_disclosure", "claim_boundary", "plan_sha256",
    }
    if set(value) != required:
        raise M6NestedAmendmentError("amendment plan contract changed")
    _verify_source(value.get("amendment_source", {}))
    _verify_file_binding(value.get("consumer_source", {}))
    index_path = _verify_binding(value["base_index"], embedded_field="index_sha256")
    audit_index_path = _verify_binding(value["audit_index"], embedded_field="index_sha256")
    failed_path = _verify_binding(value["failed_audit"], embedded_field="audit_sha256")
    _verify_file_binding(value["profile"])
    _verify_binding(value["confirmation_receipt"], embedded_field="receipt_sha256")
    for name, field in (
        ("base_manifest", "manifest_sha256"),
        ("base_result", "result_sha256"),
        ("basin_manifest", "manifest_sha256"),
        ("basin_result", "result_sha256"),
        ("direct_manifest", "manifest_sha256"),
        ("direct_result", "result_sha256"),
    ):
        _verify_binding(value[name], embedded_field=field)
    eligible = _eligibility(index_path, audit_index_path, failed_path)
    root = Path(str(eligible["index"]["output_root"])).resolve()
    amendment_id = _amendment_id(eligible["failed_audit"]["audit_sha256"])
    expected_plan_path = _plan_path(root, amendment_id)
    if path.resolve() != expected_plan_path.resolve():
        raise M6NestedAmendmentError("amendment plan path changed")
    expected_script_path = _script_path(root, amendment_id)
    script_binding = _file_binding(expected_script_path)
    if value["submission_script"] != script_binding \
            or expected_script_path.read_text(encoding="utf-8") != _slurm_script(
                expected_plan_path, amendment_id, _execution_contract(eligible)):
        raise M6NestedAmendmentError("amendment Slurm script changed")
    expected = _seal(_plan_unsigned(eligible, root=root,
        amendment_id=amendment_id, submission_script=script_binding), "plan_sha256")
    if value != expected:
        raise M6NestedAmendmentError("amendment plan no longer matches the failed cell")
    return value


def _thread_environment() -> dict[str, str | None]:
    value = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    if set(value.values()) != {"1"}:
        raise M6NestedAmendmentError("formal amendment tasks require single-threaded BLAS")
    return value


def _validate_scheduler_environment(value: Mapping[str, Any], task_index: int) -> None:
    if set(value) != set(SCHEDULER_VARIABLES) \
            or any(not isinstance(item, str) for item in value.values()) \
            or not str(value["SLURM_JOB_ID"]).isdigit() \
            or not str(value["SLURM_ARRAY_JOB_ID"]).isdigit() \
            or value["SLURM_ARRAY_TASK_ID"] != str(task_index) \
            or value["SLURM_ARRAY_TASK_COUNT"] != str(EXPECTED_STARTS) \
            or value["SLURM_ARRAY_TASK_MIN"] != "0" \
            or value["SLURM_ARRAY_TASK_MAX"] != str(EXPECTED_STARTS - 1) \
            or value["SLURM_ARRAY_TASK_STEP"] != "1" \
            or value["SLURM_CPUS_PER_TASK"] != "1" \
            or value["SLURM_RESTART_COUNT"] != "0":
        raise M6NestedAmendmentError(
            "formal amendment requires the exact non-requeued three-task Slurm array")


def _scheduler_environment(task_index: int) -> dict[str, str]:
    value = {name: os.environ.get(name, "0") if name == "SLURM_RESTART_COUNT"
        else os.environ.get(name) for name in SCHEDULER_VARIABLES}
    _validate_scheduler_environment(value, task_index)
    return {name: str(item) for name, item in value.items()}


def _claim_unsigned(plan_path: Path, plan_value: Mapping[str, Any], task_index: int,
        *, thread_environment: Mapping[str, Any],
        scheduler_environment: Mapping[str, Any], provenance: Mapping[str, Any]) \
        -> dict[str, Any]:
    return {
        "schema_version": CLAIM_SCHEMA,
        "protocol": PROTOCOL,
        "status": "claimed_before_optimization",
        "one_shot_no_retry": True,
        "outer_scores_accessed": False,
        "plan": _binding(plan_path, embedded_field="plan_sha256"),
        "task_index": task_index,
        "start": plan_value["starts"][task_index],
        "strict_settings": plan_value["strict_settings"],
        "basin_manifest": plan_value["basin_manifest"],
        "amendment_source": plan_value["amendment_source"],
        "consumer_source": plan_value["consumer_source"],
        "thread_environment": dict(thread_environment),
        "scheduler_environment": dict(scheduler_environment),
        "provenance": dict(provenance),
        "claim_boundary": CLAIM_BOUNDARY,
    }


def _validated_claim(plan_path: Path, plan_value: Mapping[str, Any],
        task_index: int) -> Mapping[str, Any]:
    path = _claim_path(plan_value, task_index)
    claim = _sealed(path, field="claim_sha256", schema=CLAIM_SCHEMA)
    _validate_scheduler_environment(claim.get("scheduler_environment", {}), task_index)
    if set(claim.get("thread_environment", {}).values()) != {"1"} \
            or claim.get("provenance") != plan_value["numerical_provenance"]:
        raise M6NestedAmendmentError("one-shot claim runtime identity changed")
    expected = _seal(_claim_unsigned(plan_path, plan_value, task_index,
        thread_environment=claim["thread_environment"],
        scheduler_environment=claim["scheduler_environment"],
        provenance=claim["provenance"]), "claim_sha256")
    if claim != expected:
        raise M6NestedAmendmentError("one-shot claim identity changed")
    return claim


def _finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) \
        and math.isfinite(float(value))


def _validate_record(record: Mapping[str, Any], *, expected_start: Mapping[str, Any],
        manifest: Mapping[str, Any], expected_languages: set[str]) -> None:
    base_fields = {
        "start_index", "start_id", "success", "status", "message", "objective",
        "iterations", "function_evaluations",
    }
    if not isinstance(record, Mapping) or not base_fields <= set(record) \
            or record.get("start_index") != expected_start["start_index"] \
            or record.get("start_id") != expected_start["start_id"] \
            or not isinstance(record.get("success"), bool) \
            or isinstance(record.get("status"), bool) \
            or not isinstance(record.get("status"), int) \
            or not isinstance(record.get("message"), str) \
            or any(isinstance(record.get(name), bool)
                or not isinstance(record.get(name), int) or int(record[name]) < 0
                for name in ("iterations", "function_evaluations")):
        raise M6NestedAmendmentError("strict fit record identity is malformed")
    if record["success"] is not True:
        if set(record) != base_fields or (record["objective"] is not None
                and not _finite_number(record["objective"])):
            raise M6NestedAmendmentError("failed strict fit record is malformed")
        return
    success_fields = base_fields | {
        "coordinates", "shared_parameters", "language_coefficients",
        "boundary_contacts", "objective_components",
    }
    coordinates = record.get("coordinates")
    shared = record.get("shared_parameters")
    coefficients = record.get("language_coefficients")
    contacts = record.get("boundary_contacts")
    components = record.get("objective_components")
    expected_shared = {
        "alpha_0", "alpha_1", "beta_0", "beta_1", "delta", "omega",
        "phi_0", "phi_1", "psi_0", "psi_1", "gamma_n", "gamma_d",
        "eta_family", "eta_script", "gamma_other",
    }
    if set(record) != success_fields or not _finite_number(record["objective"]) \
            or not isinstance(coordinates, list) \
            or len(coordinates) != len(manifest["fit"]["bounds"]) \
            or not all(_finite_number(item) for item in coordinates) \
            or not isinstance(shared, Mapping) or set(shared) != expected_shared \
            or not all(_finite_number(item) for item in shared.values()) \
            or not isinstance(coefficients, list) or not coefficients \
            or not isinstance(contacts, list) \
            or not isinstance(components, Mapping) \
            or set(components) != {"data_fit", "regularization", "total"} \
            or not all(_finite_number(components[name])
                for name in ("data_fit", "regularization", "total")) \
            or float(components["regularization"]) < 0.0 \
            or float(components["data_fit"]) + float(components["regularization"]) \
                != float(components["total"]) \
            or float(components["total"]) != float(record["objective"]):
        raise M6NestedAmendmentError("successful strict M6 record is noncanonical")
    languages = []
    for coefficient in coefficients:
        if not isinstance(coefficient, Mapping) or set(coefficient) != {
                "language", "L_inf", "A", "B", "floor_fraction", "floor_saturated"} \
                or not isinstance(coefficient.get("language"), str) \
                or not coefficient["language"] \
                or not all(_finite_number(coefficient.get(name))
                    for name in ("L_inf", "A", "B", "floor_fraction")) \
                or not isinstance(coefficient.get("floor_saturated"), bool):
            raise M6NestedAmendmentError("strict M6 language coefficients are malformed")
        languages.append(str(coefficient["language"]))
    if len(languages) != len(set(languages)) or set(languages) != expected_languages:
        raise M6NestedAmendmentError("strict M6 language coefficient coverage changed")
    for contact in contacts:
        if not isinstance(contact, Mapping) or set(contact) != {
                "name", "side", "value", "distance", "interval_width"} \
                or not isinstance(contact.get("name"), str) \
                or contact.get("side") not in {"lower", "upper"} \
                or not all(_finite_number(contact.get(name))
                    for name in ("value", "distance", "interval_width")):
            raise M6NestedAmendmentError("strict M6 boundary contacts are malformed")
    prediction = nested._record_prediction(record, manifest=manifest)
    if prediction.ndim != 1 or prediction.size < 1 or not np.isfinite(prediction).all():
        raise M6NestedAmendmentError("strict M6 fitted prediction is malformed")


def _validated_task(plan_path: Path, plan_value: Mapping[str, Any], task_index: int,
        *, manifest: Mapping[str, Any], expected_languages: set[str]) -> Mapping[str, Any]:
    claim = _validated_claim(plan_path, plan_value, task_index)
    path = _task_path(plan_value, task_index)
    task = _sealed(path, field="task_sha256", schema=TASK_SCHEMA)
    expected_fields = {
        "schema_version", "protocol", "plan", "claim", "task_index", "start",
        "strict_settings", "record", "thread_environment", "scheduler_environment",
        "provenance", "outer_scores_accessed", "task_sha256",
    }
    if set(task) != expected_fields \
            or task.get("protocol") != PROTOCOL \
            or task.get("plan") != _binding(plan_path, embedded_field="plan_sha256") \
            or task.get("claim") != _binding(
                _claim_path(plan_value, task_index), embedded_field="claim_sha256") \
            or task.get("task_index") != task_index \
            or task.get("start") != plan_value["starts"][task_index] \
            or task.get("strict_settings") != plan_value["strict_settings"] \
            or task.get("thread_environment") != claim["thread_environment"] \
            or task.get("scheduler_environment") != claim["scheduler_environment"] \
            or task.get("provenance") != plan_value["numerical_provenance"] \
            or task.get("outer_scores_accessed") is not False:
        raise M6NestedAmendmentError("strict task identity changed")
    _validate_record(task["record"], expected_start=plan_value["starts"][task_index],
        manifest=manifest, expected_languages=expected_languages)
    return task


def run_task(plan_path: Path, task_index: int) -> dict[str, Any]:
    plan_value = _load_plan(plan_path)
    if task_index not in range(EXPECTED_STARTS):
        raise M6NestedAmendmentError("task index must be 0, 1, or 2")
    thread_environment = _thread_environment()
    scheduler_environment = _scheduler_environment(task_index)
    provenance = runtime_provenance()
    if provenance != plan_value["numerical_provenance"]:
        raise M6NestedAmendmentError("formal amendment numerical provenance changed")
    manifest = load_manifest(Path(str(plan_value["basin_manifest"]["path"])))
    if manifest.get("provenance") != plan_value["numerical_provenance"] \
            or _scientific_contract(manifest) != plan_value["scientific_contract"]:
        raise M6NestedAmendmentError("formal amendment basin contract changed")
    problem = load_problem(manifest)
    item = plan_value["starts"][task_index]
    manifest_start = manifest["fit"]["explicit_starts"][task_index]
    if manifest_start != {key: item[key] for key in ("start_id", "kind", "values")}:
        raise M6NestedAmendmentError("formal amendment start changed")
    if _task_path(plan_value, task_index).exists():
        raise M6NestedAmendmentError("strict task artifact exists without a fresh one-shot claim")
    claim_payload = _seal(_claim_unsigned(plan_path, plan_value, task_index,
        thread_environment=thread_environment,
        scheduler_environment=scheduler_environment, provenance=provenance), "claim_sha256")
    claim_path = _claim_path(plan_value, task_index)
    if not write_json_once(claim_path, claim_payload):
        raise M6NestedAmendmentError(
            f"one-shot task {task_index} was already claimed and cannot be retried")
    point = StartPoint(
        str(item["start_id"]),
        int(item["start_index"]),
        np.asarray(item["values"], dtype=np.float64),
        str(item["kind"]),
    )
    result = run_projected_start(
        manifest["fit"]["model"],
        point,
        problem,
        delta=manifest["fit"]["delta"],
        bounds=_bounds(manifest),
        ftol=STRICT_FTOL,
        gtol=STRICT_GTOL,
        maximum_iterations=STRICT_MAX_ITERATIONS,
    )
    record = _fit_record(result)
    _validate_record(record, expected_start=item, manifest=manifest,
        expected_languages=set(problem.language_ids))
    payload = _seal({
        "schema_version": TASK_SCHEMA,
        "protocol": PROTOCOL,
        "plan": _binding(plan_path, embedded_field="plan_sha256"),
        "claim": _binding(claim_path, embedded_field="claim_sha256"),
        "task_index": task_index,
        "start": item,
        "strict_settings": plan_value["strict_settings"],
        "record": record,
        "thread_environment": thread_environment,
        "scheduler_environment": scheduler_environment,
        "provenance": provenance,
        "outer_scores_accessed": False,
    }, "task_sha256")
    path = _task_path(plan_value, task_index)
    write_json_once(path, payload)
    return {"path": str(path), "task_sha256": payload["task_sha256"],
        "success": bool(record.get("success"))}


def status(plan_path: Path) -> dict[str, Any]:
    plan_value = _load_plan(plan_path)
    manifest = load_manifest(Path(str(plan_value["basin_manifest"]["path"])))
    expected_languages = set(load_problem(manifest).language_ids)
    index = nested._index(Path(str(plan_value["base_index"]["path"])),
        schemas=(nested.INDEX_SCHEMA,))
    base_result, base_manifest = nested._current_result(
        Path(str(plan_value["base_manifest"]["path"])), index)
    retained = base_result["selected"]
    retained_prediction = nested._record_prediction(retained, manifest=base_manifest)
    rows = []
    for task_index in range(EXPECTED_STARTS):
        claim_path = _claim_path(plan_value, task_index)
        task_path = _task_path(plan_value, task_index)
        if task_path.is_file() and not claim_path.is_file():
            raise M6NestedAmendmentError("strict task exists without its pre-fit claim")
        if not claim_path.is_file():
            state = "pending"
            success = None
        elif not task_path.is_file():
            _validated_claim(plan_path, plan_value, task_index)
            state = "claimed_running_or_incomplete"
            success = None
        else:
            task = _validated_task(plan_path, plan_value, task_index,
                manifest=manifest, expected_languages=expected_languages)
            success = bool(task["record"]["success"])
            equivalent = False
            if success:
                record = task["record"]
                equivalent = equivalence_check(
                    float(retained["objective"]), float(record["objective"]),
                    retained_prediction,
                    nested._record_prediction(record, manifest=manifest),
                ).equivalent
            state = ("completed_equivalent" if equivalent else
                "completed_nonequivalent_terminal" if success else
                "completed_failed_terminal")
        rows.append({"task_index": task_index, "claim_path": str(claim_path),
            "task_path": str(task_path), "state": state, "success": success,
            "equivalent": equivalent if task_path.is_file() else None})
    return {
        "execution_complete": all(item["task_path"] and Path(item["task_path"]).is_file()
            for item in rows),
        "acceptance_ready": all(item["state"] == "completed_equivalent" for item in rows),
        "terminal_failure": any(item["state"] in {
            "completed_failed_terminal", "completed_nonequivalent_terminal"}
            for item in rows),
        "claimed_without_result": [item["task_index"] for item in rows
            if item["state"] == "claimed_running_or_incomplete"],
        "rows": rows,
    }


def finalize(plan_path: Path) -> dict[str, Any]:
    plan_value = _load_plan(plan_path)
    index = nested._index(Path(str(plan_value["base_index"]["path"])),
        schemas=(nested.INDEX_SCHEMA,))
    base_result, base_manifest = nested._current_result(
        Path(str(plan_value["base_manifest"]["path"])), index)
    retained = base_result["selected"]
    retained_prediction = nested._record_prediction(retained, manifest=base_manifest)
    basin_manifest = load_manifest(Path(str(plan_value["basin_manifest"]["path"])))
    expected_languages = set(load_problem(basin_manifest).language_ids)
    checks = []
    tasks = []
    claims = []
    slurm_array_job_ids = set()
    for task_index, expected_start in enumerate(plan_value["starts"]):
        path = _task_path(plan_value, task_index)
        task = _validated_task(plan_path, plan_value, task_index,
            manifest=basin_manifest, expected_languages=expected_languages)
        record = task.get("record", {})
        resolved = False
        relative = None
        maximum = None
        if record.get("success") is True:
            check = equivalence_check(
                float(retained["objective"]),
                float(record["objective"]),
                retained_prediction,
                nested._record_prediction(record, manifest=basin_manifest),
            )
            resolved = check.equivalent
            relative = check.relative_objective_difference
            maximum = check.maximum_absolute_prediction_difference
        checks.append({
            "task_index": task_index,
            "start_id": str(record.get("start_id")),
            "success": record.get("success") is True,
            "relative_objective_difference": relative,
            "maximum_absolute_prediction_difference": maximum,
            "resolved": resolved,
        })
        tasks.append(_binding(path, embedded_field="task_sha256"))
        claims.append(_binding(_claim_path(plan_value, task_index),
            embedded_field="claim_sha256"))
        slurm_array_job_ids.add(str(task["scheduler_environment"]["SLURM_ARRAY_JOB_ID"]))
    if len(slurm_array_job_ids) != 1:
        raise M6NestedAmendmentError("strict tasks did not execute in one Slurm array wave")
    slurm_array_job_id = next(iter(slurm_array_job_ids))
    complete = len(checks) == EXPECTED_STARTS \
        and [item["start_id"] for item in checks] \
            == [str(item["start_id"]) for item in plan_value["starts"]] \
        and all(item["success"] and item["resolved"] for item in checks)
    run_payload = _seal({
        "schema_version": RUN_SCHEMA,
        "protocol": PROTOCOL,
        "status": "complete" if complete else "failed",
        "plan": _binding(plan_path, embedded_field="plan_sha256"),
        "one_shot_claims": claims,
        "slurm_array_job_id": slurm_array_job_id,
        "tasks": tasks,
        "checks_against_unchanged_retained_fit": checks,
        "retained_result": plan_value["base_result"],
        "retained_result_unchanged": True,
        "numerical_provenance": plan_value["numerical_provenance"],
        "submission_script": plan_value["submission_script"],
        "strict_settings": plan_value["strict_settings"],
        "equivalence_thresholds": plan_value["equivalence_thresholds"],
        "outer_scores_accessed": False,
        "diagnostic_disclosure": plan_value["diagnostic_disclosure"],
        "claim_boundary": CLAIM_BOUNDARY,
    }, "run_sha256")
    run_path = _run_path(plan_value)
    write_json_once(run_path, run_payload)
    acceptance_path = None
    if complete:
        failed_audit = nested._sealed(
            read_json(Path(str(plan_value["failed_audit"]["path"]))), "audit_sha256")
        failed_item = next(item for item in failed_audit["items"]
            if item.get("model") == TARGET_MODEL and item.get("cell") == TARGET_CELL)
        minimum_alpha = float(failed_item.get("minimum_alpha", math.nan))
        minimum_beta = float(failed_item.get("minimum_beta", math.nan))
        if failed_item.get("status") != "failed" \
                or failed_item.get("equivalent_basin_starts") != 1 \
                or failed_item.get("direct_equivalence", {}).get("resolved") is not True \
                or failed_item.get("rejected_boundary_contacts") != [] \
                or not bool(failed_item.get(
                    "bound_scaled_shared_prediction_jacobian", {}).get("full_rank")) \
                or not math.isfinite(minimum_alpha) or minimum_alpha <= 0.0 \
                or not math.isfinite(minimum_beta) or minimum_beta <= 0.0:
            raise M6NestedAmendmentError("original passing non-basin evidence changed")
        acceptance_payload = _seal({
            "schema_version": ACCEPTANCE_SCHEMA,
            "protocol": PROTOCOL,
            "status": "accepted_via_post_observation_numerical_amendment",
            "plan": _binding(plan_path, embedded_field="plan_sha256"),
            "run": _binding(run_path, embedded_field="run_sha256"),
            "one_shot_claims": claims,
            "slurm_array_job_id": slurm_array_job_id,
            "base_index": plan_value["base_index"],
            "original_failed_audit": plan_value["failed_audit"],
            "target": plan_value["target"],
            "strict_checks": checks,
            "original_non_basin_evidence": {
                "direct_equivalence": failed_item["direct_equivalence"],
                "rejected_boundary_contacts": failed_item["rejected_boundary_contacts"],
                "minimum_alpha": failed_item["minimum_alpha"],
                "minimum_beta": failed_item["minimum_beta"],
                "bound_scaled_shared_prediction_jacobian":
                    failed_item["bound_scaled_shared_prediction_jacobian"],
            },
            "retained_result": plan_value["base_result"],
            "retained_result_unchanged": True,
            "numerical_provenance": plan_value["numerical_provenance"],
            "submission_script": plan_value["submission_script"],
            "strict_settings": plan_value["strict_settings"],
            "equivalence_thresholds": plan_value["equivalence_thresholds"],
            "outer_scores_accessed": False,
            "one_shot_complete": True,
            "diagnostic_disclosure": plan_value["diagnostic_disclosure"],
            "claim_boundary": CLAIM_BOUNDARY,
        }, "acceptance_sha256")
        acceptance_path = _acceptance_path(plan_value)
        write_json_once(acceptance_path, acceptance_payload)
    return {
        "status": run_payload["status"],
        "run_path": str(run_path),
        "run_sha256": run_payload["run_sha256"],
        "acceptance_path": None if acceptance_path is None else str(acceptance_path),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    planned = commands.add_parser("plan")
    planned.add_argument("--index", type=Path, required=True)
    planned.add_argument("--audit-index", type=Path, required=True)
    planned.add_argument("--failed-audit", type=Path, required=True)
    task = commands.add_parser("run-task")
    task.add_argument("--plan", type=Path, required=True)
    task.add_argument("--task-index", type=int, required=True)
    state = commands.add_parser("status")
    state.add_argument("--plan", type=Path, required=True)
    final = commands.add_parser("finalize")
    final.add_argument("--plan", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "plan":
        result = plan(args.index, args.audit_index, args.failed_audit)
    elif args.command == "run-task":
        result = run_task(args.plan, args.task_index)
    elif args.command == "status":
        result = status(args.plan)
    else:
        result = finalize(args.plan)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
