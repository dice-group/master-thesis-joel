"""One-shot M6 numerical-amendment contracts, lineage, and planning."""

from __future__ import annotations

import math
import shlex
import sys
from pathlib import Path
from typing import Any, Mapping

from ..campaign import _records
from ..data import canonical_json_sha256, sha256_file
from ..execution import (
    read_json,
    result_path,
    write_json_once,
    write_text_once,
)
from ..fit import (
    OBJECTIVE_RELATIVE_TOLERANCE,
    PREDICTION_ABSOLUTE_TOLERANCE,
    equivalence_check,
)
from ..interaction import _sealed as validate_sealed_payload
from ..m5_m6_workflow.analysis import _record_prediction
from ..workflow_source import bind_source_bundle
from . import contracts as nested_contracts
from . import state as nested_state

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
    from .. import m6_nested_amendment as facade

    entrypoint = Path(str(facade.__file__)).resolve()
    return bind_source_bundle(
        entrypoint=entrypoint,
        source_root=entrypoint.parent,
        expected_sources=facade.SOURCE_BUNDLE,
        error_type=M6NestedAmendmentError,
    )


def _consumer_source_binding() -> dict[str, str]:
    from .. import m6_nested_amended as consumer

    return consumer._source_binding()


def _verify_source(binding: Mapping[str, Any]) -> None:
    if binding != _source_binding():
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
    retained_prediction = _record_prediction(retained, manifest=base_manifest)
    records = list(_records(basin_manifest))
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
            _record_prediction(record, manifest=basin_manifest),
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
    index = nested_state._index(index_path, schemas=(nested_contracts.INDEX_SCHEMA,))
    audit_index = nested_state._index(audit_index_path, schemas=(nested_contracts.AUDIT_INDEX_SCHEMA,))
    failed = validate_sealed_payload(read_json(failed_audit_path), "audit_sha256")
    if index.get("stage") != "inner" or audit_index.get("stage") != "inner-audit":
        raise M6NestedAmendmentError("amendment applies only to the registered inner campaign")
    audit_parent = audit_index.get("base_index", {})
    if audit_parent.get("index_sha256") != index["index_sha256"] \
            or Path(str(audit_parent.get("path"))).resolve() != index_path.resolve():
        raise M6NestedAmendmentError("audit index belongs to another inner index")
    if failed.get("schema_version") != nested_contracts.AUDIT_SCHEMA \
            or failed.get("status") != "failed" \
            or failed.get("base_index_sha256") != index["index_sha256"] \
            or failed.get("audit_index_sha256") != audit_index["index_sha256"]:
        raise M6NestedAmendmentError("amendment requires the exact bound failed audit")
    profile_path = Path(str(index.get("profile", {}).get("path")))
    if not profile_path.is_file() \
            or sha256_file(profile_path) != index.get("profile", {}).get("file_sha256"):
        raise M6NestedAmendmentError("inner index profile binding changed")
    profile = nested_contracts.load_profile(profile_path)
    receipt_path = Path(str(index.get("confirmation_receipt", {}).get("path")))
    receipt = nested_contracts._confirmation_receipt(receipt_path, profile)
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
    base_result, base_manifest = nested_state._current_result(base_manifest_path, index)
    basin_result, basin_manifest = nested_state._current_result(basin_manifest_path, audit_index)
    direct_result, direct_manifest = nested_state._current_result(direct_manifest_path, audit_index)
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
        "repository": str(Path(__file__).resolve().parents[6]),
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
