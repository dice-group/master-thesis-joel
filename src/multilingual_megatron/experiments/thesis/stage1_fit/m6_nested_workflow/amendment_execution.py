"""Claimed task execution and finalization for the one-shot M6 amendment."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..execution import (
    _bounds,
    _fit_record,
    load_manifest,
    load_problem,
    read_json,
    runtime_provenance,
    write_json_once,
)
from ..fit import StartPoint, equivalence_check, run_projected_start
from ..interaction import _sealed as validate_sealed_payload
from ..m5_m6_workflow.analysis import _record_prediction
from . import contracts as nested_contracts
from . import state as nested_state
from .amendment_contracts import (
    ACCEPTANCE_SCHEMA,
    CLAIM_BOUNDARY,
    CLAIM_SCHEMA,
    EXPECTED_STARTS,
    M6NestedAmendmentError,
    PROTOCOL,
    RUN_SCHEMA,
    SCHEDULER_VARIABLES,
    STRICT_FTOL,
    STRICT_GTOL,
    STRICT_MAX_ITERATIONS,
    TARGET_CELL,
    TARGET_MODEL,
    TASK_SCHEMA,
    THREAD_VARIABLES,
    _acceptance_path,
    _binding,
    _claim_path,
    _load_plan,
    _run_path,
    _scientific_contract,
    _seal,
    _sealed,
    _task_path,
)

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
    prediction = _record_prediction(record, manifest=manifest)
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
    index = nested_state._index(Path(str(plan_value["base_index"]["path"])),
        schemas=(nested_contracts.INDEX_SCHEMA,))
    base_result, base_manifest = nested_state._current_result(
        Path(str(plan_value["base_manifest"]["path"])), index)
    retained = base_result["selected"]
    retained_prediction = _record_prediction(retained, manifest=base_manifest)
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
                    _record_prediction(record, manifest=manifest),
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
    index = nested_state._index(Path(str(plan_value["base_index"]["path"])),
        schemas=(nested_contracts.INDEX_SCHEMA,))
    base_result, base_manifest = nested_state._current_result(
        Path(str(plan_value["base_manifest"]["path"])), index)
    retained = base_result["selected"]
    retained_prediction = _record_prediction(retained, manifest=base_manifest)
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
                _record_prediction(record, manifest=basin_manifest),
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
        failed_audit = validate_sealed_payload(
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
