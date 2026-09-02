"""Accepted-amendment validation, inner selection, and final disclosure."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from ..data import canonical_json_sha256, sha256_file
from ..execution import (
    load_manifest,
    load_problem,
    read_json,
    result_path,
    write_json_once,
    write_text_once,
)
from ..fit import equivalence_check
from ..selection import (
    PAIRED_BOOTSTRAP_REPLICATES,
    select_model_paired_one_standard_error,
)
from ..interaction import _seal as seal_payload
from ..interaction import _sealed as validate_sealed_payload
from ..m5_m6_workflow.analysis import _metric, _record_prediction
from ..workflow_source import bind_source_bundle
from . import amendment_contracts as amendment
from . import amendment_execution
from . import contracts as nested_contracts
from . import reporting as nested_reporting
from . import state as nested_state

INNER_REPORT_SCHEMA = "stage1_m6_nested_inner_report_amended/v1"


FINAL_DISCLOSURE_SCHEMA = "stage1_m6_nested_final_disclosure/v1"


DISPOSITION = "accepted_via_post_observation_numerical_amendment"


CLAIM_BOUNDARY = (
    "The original registered inner numerical audit remains failed. A disclosed, one-shot "
    "post-observation strict-convergence amendment restored numerical eligibility for its "
    "single marginal M6 basin cell without changing the retained fit or any score. This "
    "remains post-selection, winner-only same-64-trajectory nested internal sensitivity, "
    "not prospective confirmation; registered M2 remains authoritative. The frozen final "
    "gates can only nominate M6 for a fresh prospective panel."
)


class M6NestedAmendedError(RuntimeError):
    """Raised when amended-report or downstream planning lineage changes."""


def _seal(payload: Mapping[str, Any], field: str) -> dict[str, Any]:
    value = dict(payload)
    value[field] = canonical_json_sha256(payload)
    return value


def _source_binding() -> dict[str, str]:
    from .. import m6_nested_amended as facade

    entrypoint = Path(str(facade.__file__)).resolve()
    return bind_source_bundle(
        entrypoint=entrypoint,
        source_root=entrypoint.parent,
        expected_sources=facade.SOURCE_BUNDLE,
        error_type=M6NestedAmendedError,
    )


def _verify_source(binding: Mapping[str, Any]) -> None:
    expected = _source_binding()
    if binding != expected:
        raise M6NestedAmendedError("amendment consumer source changed")


def _file_binding(path: Path, *, embedded_field: str) -> dict[str, str]:
    path = path.resolve()
    payload = read_json(path)
    embedded = payload.get(embedded_field)
    if not isinstance(embedded, str):
        raise M6NestedAmendedError(f"{path} lacks {embedded_field}")
    return {"path": str(path), "file_sha256": sha256_file(path),
        embedded_field: embedded}


def _verify_file_binding(binding: Mapping[str, Any], *, embedded_field: str) -> Path:
    if set(binding) != {"path", "file_sha256", embedded_field}:
        raise M6NestedAmendedError("artifact binding is malformed")
    path = Path(str(binding["path"]))
    if not path.is_file() or sha256_file(path) != binding["file_sha256"] \
            or read_json(path).get(embedded_field) != binding[embedded_field]:
        raise M6NestedAmendedError(f"bound artifact changed: {path}")
    return path


def validate_acceptance(path: Path, *, expected_index: Mapping[str, Any] | None = None,
        expected_failed_audit: Path | None = None) -> Mapping[str, Any]:
    accepted = amendment._sealed(path, field="acceptance_sha256",
        schema=amendment.ACCEPTANCE_SCHEMA)
    if accepted.get("protocol") != amendment.PROTOCOL \
            or accepted.get("status") != DISPOSITION \
            or accepted.get("target") != {
                "model": amendment.TARGET_MODEL,
                "cell": amendment.TARGET_CELL,
            } \
            or accepted.get("retained_result_unchanged") is not True \
            or accepted.get("outer_scores_accessed") is not False \
            or accepted.get("one_shot_complete") is not True \
            or accepted.get("claim_boundary") != amendment.CLAIM_BOUNDARY:
        raise M6NestedAmendedError("amendment acceptance contract changed")
    acceptance_fields = {
        "schema_version", "protocol", "status", "plan", "run", "one_shot_claims",
        "slurm_array_job_id", "base_index", "original_failed_audit", "target",
        "strict_checks",
        "original_non_basin_evidence", "retained_result", "retained_result_unchanged",
        "numerical_provenance", "submission_script", "strict_settings",
        "equivalence_thresholds", "outer_scores_accessed", "one_shot_complete",
        "diagnostic_disclosure", "claim_boundary", "acceptance_sha256",
    }
    if set(accepted) != acceptance_fields:
        raise M6NestedAmendedError("amendment acceptance fields changed")
    plan_path = amendment._verify_binding(accepted["plan"], embedded_field="plan_sha256")
    plan = amendment._load_plan(plan_path)
    if plan.get("consumer_source") != _source_binding():
        raise M6NestedAmendedError("formal plan did not freeze this amendment consumer")
    run_path = amendment._verify_binding(accepted["run"], embedded_field="run_sha256")
    run = amendment._sealed(run_path, field="run_sha256", schema=amendment.RUN_SCHEMA)
    run_fields = {
        "schema_version", "protocol", "status", "plan", "one_shot_claims", "tasks",
        "slurm_array_job_id", "checks_against_unchanged_retained_fit", "retained_result",
        "retained_result_unchanged", "numerical_provenance", "submission_script",
        "strict_settings", "equivalence_thresholds", "outer_scores_accessed",
        "diagnostic_disclosure", "claim_boundary", "run_sha256",
    }
    if run.get("protocol") != amendment.PROTOCOL or run.get("status") != "complete" \
            or set(run) != run_fields \
            or run.get("plan") != accepted["plan"] \
            or run.get("retained_result") != plan["base_result"] \
            or run.get("retained_result_unchanged") is not True \
            or run.get("outer_scores_accessed") is not False \
            or run.get("claim_boundary") != amendment.CLAIM_BOUNDARY \
            or accepted.get("run") != _file_binding(run_path, embedded_field="run_sha256") \
            or accepted.get("base_index") != plan["base_index"] \
            or accepted.get("original_failed_audit") != plan["failed_audit"] \
            or accepted.get("retained_result") != plan["base_result"] \
            or run.get("numerical_provenance") != plan["numerical_provenance"] \
            or accepted.get("numerical_provenance") != plan["numerical_provenance"] \
            or run.get("submission_script") != plan["submission_script"] \
            or accepted.get("submission_script") != plan["submission_script"] \
            or run.get("strict_settings") != plan["strict_settings"] \
            or accepted.get("strict_settings") != plan["strict_settings"] \
            or run.get("equivalence_thresholds") != plan["equivalence_thresholds"] \
            or accepted.get("equivalence_thresholds") != plan["equivalence_thresholds"] \
            or run.get("diagnostic_disclosure") != plan["diagnostic_disclosure"] \
            or accepted.get("diagnostic_disclosure") != plan["diagnostic_disclosure"]:
        raise M6NestedAmendedError("amendment run or acceptance lineage changed")

    index_path = amendment._verify_binding(plan["base_index"], embedded_field="index_sha256")
    index = nested_state._index(index_path, schemas=(nested_contracts.INDEX_SCHEMA,))
    if expected_index is not None and index.get("index_sha256") \
            != expected_index.get("index_sha256"):
        raise M6NestedAmendedError("acceptance belongs to another inner index")
    failed_path = amendment._verify_binding(plan["failed_audit"],
        embedded_field="audit_sha256")
    if expected_failed_audit is not None and failed_path.resolve() \
            != expected_failed_audit.resolve():
        raise M6NestedAmendedError("acceptance binds another failed audit")
    failed = validate_sealed_payload(read_json(failed_path), "audit_sha256")
    if failed.get("status") != "failed" \
            or failed.get("base_index_sha256") != index["index_sha256"]:
        raise M6NestedAmendedError("original audit is no longer the preserved failure")

    base_result, base_manifest = nested_state._current_result(
        Path(str(plan["base_manifest"]["path"])), index)
    retained = base_result["selected"]
    retained_prediction = _record_prediction(retained, manifest=base_manifest)
    basin_manifest = load_manifest(Path(str(plan["basin_manifest"]["path"])))
    expected_languages = set(load_problem(basin_manifest).language_ids)
    recomputed = []
    task_bindings = list(run.get("tasks", []))
    expected_claims = [amendment._binding(
        amendment._claim_path(plan, task_index), embedded_field="claim_sha256")
        for task_index in range(amendment.EXPECTED_STARTS)]
    if len(task_bindings) != amendment.EXPECTED_STARTS \
            or run.get("one_shot_claims") != expected_claims \
            or accepted.get("one_shot_claims") != expected_claims \
            or run.get("slurm_array_job_id") != accepted.get("slurm_array_job_id"):
        raise M6NestedAmendedError("amendment run does not bind exactly three tasks")
    array_job_ids = set()
    for task_index, (binding, expected_start) in enumerate(
            zip(task_bindings, plan["starts"], strict=True)):
        task_path = amendment._verify_binding(binding, embedded_field="task_sha256")
        task = amendment_execution._validated_task(plan_path, plan, task_index,
            manifest=basin_manifest, expected_languages=expected_languages)
        record = task.get("record", {})
        if task_path != amendment._task_path(plan, task_index) \
                or record.get("success") is not True:
            raise M6NestedAmendedError("formal strict task changed or failed")
        array_job_ids.add(str(
            task["scheduler_environment"]["SLURM_ARRAY_JOB_ID"]))
        check = equivalence_check(
            float(retained["objective"]),
            float(record["objective"]),
            retained_prediction,
            _record_prediction(record, manifest=basin_manifest),
        )
        recomputed.append({
            "task_index": task_index,
            "start_id": str(record["start_id"]),
            "success": True,
            "relative_objective_difference": check.relative_objective_difference,
            "maximum_absolute_prediction_difference":
                check.maximum_absolute_prediction_difference,
            "resolved": check.equivalent,
        })
    if array_job_ids != {str(run["slurm_array_job_id"])}:
        raise M6NestedAmendedError("formal tasks did not execute in one Slurm array wave")
    if not all(item["resolved"] for item in recomputed) \
            or run.get("checks_against_unchanged_retained_fit") != recomputed \
            or accepted.get("strict_checks") != recomputed:
        raise M6NestedAmendedError("strict equivalence evidence does not recompute")

    failed_item = next((item for item in failed.get("items", [])
        if item.get("model") == amendment.TARGET_MODEL
        and item.get("cell") == amendment.TARGET_CELL), None)
    if not isinstance(failed_item, Mapping) or failed_item.get("status") != "failed" \
            or accepted.get("original_non_basin_evidence") != {
                "direct_equivalence": failed_item["direct_equivalence"],
                "rejected_boundary_contacts": failed_item["rejected_boundary_contacts"],
                "minimum_alpha": failed_item["minimum_alpha"],
                "minimum_beta": failed_item["minimum_beta"],
                "bound_scaled_shared_prediction_jacobian":
                    failed_item["bound_scaled_shared_prediction_jacobian"],
            }:
        raise M6NestedAmendedError("original non-basin evidence changed")
    return accepted


def build_inner_report(index_path: Path, failed_audit_path: Path,
        acceptance_path: Path) -> dict[str, Any]:
    index = nested_state._index(index_path, schemas=(nested_contracts.INDEX_SCHEMA,))
    if index.get("stage") != "inner":
        raise M6NestedAmendedError("amended report requires the inner M6 index")
    acceptance = validate_acceptance(acceptance_path, expected_index=index,
        expected_failed_audit=failed_audit_path)
    frame = nested_reporting._component_frame(index)
    reports = {}
    sources = []
    for outer in nested_contracts.LADDERS:
        errors: dict[str, dict[str, dict[str, float]]] = {
            model: {} for model in nested_contracts.MODEL_ORDER}
        metrics: dict[str, dict[str, Any]] = {
            model: {} for model in nested_contracts.MODEL_ORDER}
        for axis in nested_contracts.INNER_AXES:
            membership_id = f"outer_{outer}__{axis}"
            m2_result, m2_manifest = nested_contracts._historical_result(
                Path(str(index["comparator_manifests"][membership_id])))
            m6_result, m6_manifest = nested_state._current_result(
                Path(str(index["manifests"][nested_contracts.MODEL][membership_id])), index)
            for model, result, manifest in (
                    ("M2", m2_result, m2_manifest),
                    (nested_contracts.MODEL, m6_result, m6_manifest)):
                metric = _metric(frame, manifest["membership"],
                    result["selected"], model)
                metrics[model][axis] = metric
                errors[model][axis] = metric["trajectory_mse"]
                sources.append({
                    "outer_ladder": outer,
                    "inner_axis": axis,
                    "model": model,
                    "path": str(result_path(manifest)),
                    "result_sha256": result["result_sha256"],
                })
        selection = select_model_paired_one_standard_error(
            errors,
            model_order=nested_contracts.MODEL_ORDER,
            fold_order=nested_contracts.INNER_AXES,
            replicates=PAIRED_BOOTSTRAP_REPLICATES,
        )
        reports[outer] = {
            "selection": selection.to_dict(),
            "metrics": metrics,
            "outer_scores_accessed": False,
        }
    payload = _seal({
        "schema_version": INNER_REPORT_SCHEMA,
        "status": "complete",
        "validation_disposition": DISPOSITION,
        "exploratory": True,
        "consumer_source": _source_binding(),
        "inner_index": _file_binding(index_path, embedded_field="index_sha256"),
        "anchor_index": index["anchor_index"],
        "profile": index["profile"],
        "confirmation_receipt": index["confirmation_receipt"],
        "fixed_candidate": index["fixed_candidate"],
        "method_label": nested_contracts.METHOD_LABEL,
        "original_failed_numerical_audit":
            _file_binding(failed_audit_path, embedded_field="audit_sha256"),
        "numerical_amendment_acceptance":
            _file_binding(acceptance_path, embedded_field="acceptance_sha256"),
        "outer_ladders": reports,
        "source_results": sources,
        "selection_protocol": (
            "fixed M6@lambda=0.01 versus M2; paired 10000-bootstrap whole-trajectory "
            "one-standard-error rule inside each outer training set; original retained "
            "M6 fits only, with no strict-retry parameters or scores substituted"),
        "claim_boundary": CLAIM_BOUNDARY,
    }, "report_sha256")
    root = Path(str(index["output_root"]))
    path = root / "reports" / f"inner_selection_amended-{index['index_sha256'][:12]}.json"
    write_json_once(path, payload)
    return {"path": str(path), **payload}


def _inner_report(path: Path, profile: Mapping[str, Any]) -> Mapping[str, Any]:
    report = validate_sealed_payload(read_json(path), "report_sha256")
    if report.get("schema_version") != INNER_REPORT_SCHEMA \
            or report.get("status") != "complete" \
            or report.get("validation_disposition") != DISPOSITION \
            or report.get("profile") != {
                "path": profile["profile_path"],
                "file_sha256": profile["profile_file_sha256"],
            } \
            or report.get("fixed_candidate") != {
                "model": nested_contracts.MODEL,
                "lambda": nested_contracts.FIXED_LAMBDA,
            } \
            or report.get("method_label") != nested_contracts.METHOD_LABEL \
            or report.get("claim_boundary") != CLAIM_BOUNDARY:
        raise M6NestedAmendedError("amended inner report contract changed")
    _verify_source(report.get("consumer_source", {}))
    index_path = _verify_file_binding(report["inner_index"],
        embedded_field="index_sha256")
    index = nested_state._index(index_path, schemas=(nested_contracts.INDEX_SCHEMA,))
    anchor_path = _verify_file_binding(report["anchor_index"],
        embedded_field="index_sha256")
    anchors = nested_state._index(anchor_path, schemas=(nested_contracts.INDEX_SCHEMA,))
    if index.get("stage") != "inner" \
            or report["inner_index"]["index_sha256"] != index["index_sha256"] \
            or report.get("confirmation_receipt") != index.get("confirmation_receipt") \
            or report.get("anchor_index") != index.get("anchor_index") \
            or anchors.get("stage") != "anchors" \
            or anchors.get("index_sha256") != report["anchor_index"]["index_sha256"] \
            or anchors.get("confirmation_receipt") != index.get("confirmation_receipt"):
        raise M6NestedAmendedError("amended report index or anchor lineage changed")
    failed_path = _verify_file_binding(report["original_failed_numerical_audit"],
        embedded_field="audit_sha256")
    acceptance_path = _verify_file_binding(report["numerical_amendment_acceptance"],
        embedded_field="acceptance_sha256")
    validate_acceptance(acceptance_path, expected_index=index,
        expected_failed_audit=failed_path)
    if set(report.get("outer_ladders", {})) != set(nested_contracts.LADDERS) \
            or any(value.get("outer_scores_accessed") is not False
                or value.get("selection", {}).get("selected_model")
                    not in nested_contracts.MODEL_ORDER
                for value in report["outer_ladders"].values()):
        raise M6NestedAmendedError("amended inner report selection inventory changed")
    return report


def _bind_outer_amendment(manifest: Mapping[str, Any], *, report_path: Path,
        report: Mapping[str, Any]) -> dict[str, Any]:
    unsigned = dict(manifest)
    unsigned.pop("manifest_sha256", None)
    unsigned["m6_nested_numerical_amendment"] = {
        "validation_disposition": DISPOSITION,
        "consumer_source": _source_binding(),
        "amended_inner_report": _file_binding(report_path,
            embedded_field="report_sha256"),
        "original_failed_numerical_audit": report["original_failed_numerical_audit"],
        "numerical_amendment_acceptance": report["numerical_amendment_acceptance"],
        "outer_scores_entered_inner_selection": False,
    }
    return seal_payload(unsigned, "manifest_sha256")


def build_final_disclosure(final_report_path: Path, outer_index_path: Path,
        inner_report_path: Path) -> dict[str, Any]:
    final = validate_sealed_payload(read_json(final_report_path), "report_sha256")
    outer = nested_state._index(outer_index_path, schemas=(nested_contracts.INDEX_SCHEMA,))
    profile_path = Path(str(outer.get("profile", {}).get("path")))
    profile = nested_contracts.load_profile(profile_path)
    inner = _inner_report(inner_report_path, profile)
    if final.get("schema_version") != nested_contracts.FINAL_REPORT_SCHEMA \
            or final.get("status") != "complete" \
            or final.get("outer_index_sha256") != outer["index_sha256"] \
            or outer.get("stage") != "outer" \
            or outer.get("validation_disposition") != DISPOSITION \
            or outer.get("inner_report", {}).get("report_sha256") \
                != inner["report_sha256"]:
        raise M6NestedAmendedError("final report does not belong to the amended outer campaign")
    payload = _seal({
        "schema_version": FINAL_DISCLOSURE_SCHEMA,
        "status": "complete",
        "validation_disposition": DISPOSITION,
        "exploratory": True,
        "consumer_source": _source_binding(),
        "underlying_final_report": _file_binding(final_report_path,
            embedded_field="report_sha256"),
        "outer_index": _file_binding(outer_index_path, embedded_field="index_sha256"),
        "amended_inner_report": _file_binding(inner_report_path,
            embedded_field="report_sha256"),
        "original_failed_numerical_audit":
            inner["original_failed_numerical_audit"],
        "numerical_amendment_acceptance":
            inner["numerical_amendment_acceptance"],
        "decision": final["decision"],
        "inner_selection_counts": final["inner_selection_counts"],
        "paired_comparison": final["paired_comparison"],
        "outer_k200_common_comparison": final["outer_k200_common_comparison"],
        "exact_membership_m1_k200": final["exact_membership_m1_k200"],
        "method_label": nested_contracts.METHOD_LABEL,
        "claim_boundary": CLAIM_BOUNDARY,
    }, "disclosure_sha256")
    root = Path(str(outer["output_root"]))
    json_path = root / "reports" \
        / f"nested_final_disclosure-{outer['index_sha256'][:12]}.json"
    write_json_once(json_path, payload)
    m1 = final["exact_membership_m1_k200"]
    lines = [
        "# M6 nested internal-validation disclosure",
        "",
        f"Decision: **{final['decision']}**",
        "",
        f"Validation disposition: `{DISPOSITION}`",
        "",
        CLAIM_BOUNDARY,
        "",
        f"M2 outer RMSE: `{final['paired_comparison']['m2_rmse']:.8f}`",
        "Nested procedure outer RMSE: "
            f"`{final['paired_comparison']['nested_selected_procedure_rmse']:.8f}`",
        f"M2 outer K200-common RMSE: `{final['outer_k200_common_comparison']['m2_rmse']:.8f}`",
        "Nested procedure outer K200-common RMSE: "
            f"`{final['outer_k200_common_comparison']['nested_selected_procedure_rmse']:.8f}`",
        f"Exact-fold M1 outer K200-common RMSE: `{m1['m1_rmse']:.8f}`",
        f"Fixed M6 outer K200-common RMSE: `{m1['fixed_m6_rmse']:.8f}`",
        f"Fixed M6 - M1 K200 RMSE: `{m1['difference_fixed_m6_minus_m1']:.8f}`",
        "Paired p90 fixed M6 - M1: "
            f"`{m1['difference_percentiles_2_5_10_50_90_97_5'][3]:.8f}`",
        "Exact-fold M1 K200 gate: "
            f"`{'pass' if m1['supports_outer_k200_below_m1'] else 'fail'}`",
        "",
    ]
    markdown_path = root / "reports" \
        / f"nested_final_disclosure-{outer['index_sha256'][:12]}.md"
    write_text_once(markdown_path, "\n".join(lines))
    return {"path": str(json_path), "markdown_path": str(markdown_path), **payload}
