"""Small D1--D16 campaign planner and the required post-grid checks.

This module deliberately has no scheduler state.  A caller supplies immutable
completed result paths; the planner emits the next immutable manifests.  The
same manifests are consumed locally or by the Slurm-array worker in
``execution.py``.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .data import canonical_json_sha256
from .execution import (
    ExecutionError, build_manifest, chunk_path, load_manifest, load_problem,
    read_json, result_path, run_serial, validate_chunk, write_json_once,
    write_manifest,
)
from .fit import (
    OBJECTIVE_RELATIVE_TOLERANCE, PREDICTION_ABSOLUTE_TOLERANCE, StartPoint,
    deterministic_local_perturbations, equivalence_check, expand_contacted_bounds,
    nested_warm_start, predict,
)

PRIMARY_FOLDS = ("largest_N_act", "E32", "K200_common_languages")
STAGES = ("m0_ols", "m0_huber", "m1_huber", "m2_huber")
STAGE_MODEL = {"m0_ols": "M0", "m0_huber": "M0", "m1_huber": "M1", "m2_huber": "M2"}
STAGE_OBJECTIVE = {"m0_ols": "ols", "m0_huber": "huber", "m1_huber": "huber", "m2_huber": "huber"}
TARGET_STAGE = {"M0": "m0_huber", "M1": "m1_huber", "M2": "m2_huber"}
AUDIT_SCHEMA = "stage1_fit_grid_audit/v1"
CANDIDATE_REPORT_SCHEMA = "stage1_fit_candidate_report/v4"


class CampaignError(RuntimeError):
    pass


def _sealed(payload: Mapping[str, Any], field: str) -> Mapping[str, Any]:
    unsigned = dict(payload); digest = unsigned.pop(field, None)
    if not isinstance(digest, str) or digest != canonical_json_sha256(unsigned):
        raise CampaignError(f"invalid {field}")
    return payload


def _reduced(path: Path) -> Mapping[str, Any]:
    result = _sealed(read_json(path), "result_sha256")
    if result.get("schema_version") != "stage1_fit_reduced/v2":
        raise CampaignError(f"not a reduced fit result: {path}")
    return result


def _completion_receipt(result: Mapping[str, Any]) -> None:
    path = result.get("receipt_path")
    if not isinstance(path, str):
        raise CampaignError("reduced result lacks a completion receipt")
    receipt = _sealed(read_json(Path(path)), "receipt_sha256")
    if receipt.get("schema_version") != "stage1_fit_complete/v2" or receipt.get("manifest_sha256") != result["manifest_sha256"]:
        raise CampaignError("completion receipt does not bind the reduced result")
    if receipt["receipt_sha256"] != result.get("receipt_sha256"):
        raise CampaignError("completion receipt hash differs")


def audit_path(result: Mapping[str, Any], *, output_root: Path) -> Path:
    return output_root / "audits" / f"{str(result['manifest_sha256'])[:20]}.json"


def scientific_result(path: Path) -> Mapping[str, Any]:
    """Return only a non-review result that passed its immutable grid audit."""
    result = _reduced(path)
    _completion_receipt(result)
    if result.get("review_only") or result.get("status") != "reduced" or not result.get("selected"):
        raise CampaignError(f"result is not a complete definitive grid: {path}")
    audit = _sealed(read_json(audit_path(result, output_root=path.parent.parent)), "audit_sha256")
    if audit.get("schema_version") != AUDIT_SCHEMA or audit.get("status") != "complete":
        raise CampaignError(f"post-grid checks are incomplete: {path}")
    if audit.get("manifest_sha256") != result["manifest_sha256"] or audit.get("result_sha256") != result["result_sha256"]:
        raise CampaignError(f"audit does not bind result: {path}")
    manifest_path = result.get("manifest_path")
    if not isinstance(manifest_path, str):
        raise CampaignError(f"result lacks its immutable manifest: {path}")
    try:
        manifest = load_manifest(Path(manifest_path))
    except ExecutionError as error:
        raise CampaignError(f"result manifest is no longer valid: {error}") from error
    identity = {key: manifest["fit"][key] for key in
        ("model", "fold_id", "replicate_id", "objective", "bound_version")}
    if (manifest["manifest_sha256"] != result["manifest_sha256"]
            or manifest["input"]["fit_rows_content_sha256"] != result.get("fit_rows_content_sha256")
            or manifest.get("membership") != result.get("membership")
            or manifest.get("review_only") != result.get("review_only")
            or identity != result.get("fit_identity")
            or manifest.get("parents") != result.get("parents")
            or manifest.get("selection_report") != result.get("selection_report")):
        raise CampaignError(f"reduced result does not match its immutable manifest: {path}")
    return result


def _input_receipt(path: Path) -> Mapping[str, Any]:
    receipt = read_json(path)
    needed = {"fit_rows_path", "fit_rows_content_sha256"}
    if not needed <= set(receipt):
        raise CampaignError("input receipt is incomplete")
    return receipt


def _check_membership_input(path: Path, receipt: Mapping[str, Any]) -> None:
    if read_json(path).get("input_sha256") != receipt["fit_rows_content_sha256"]:
        raise CampaignError("membership manifest belongs to different fit rows")


def _selected_model(path: Path) -> str:
    report = read_json(path); unsigned = dict(report); digest = unsigned.pop("report_sha256", None)
    if report.get("schema_version") != CANDIDATE_REPORT_SCHEMA or digest != canonical_json_sha256(unsigned):
        raise CampaignError("candidate report is not sealed")
    model = report.get("selection", {}).get("selected_model")
    if model not in TARGET_STAGE:
        raise CampaignError("candidate report has no registered selected model")
    return str(model)


def _profile(value: Mapping[str, Any]) -> Mapping[str, Any]:
    normalized = dict(value)
    if "array_concurrency" not in normalized and "concurrency" in normalized:
        normalized["array_concurrency"] = normalized["concurrency"]
    needed = {"output_root", "chunk_size", "blas_threads", "memory", "time_limit", "array_concurrency"}
    if not needed <= set(normalized):
        raise CampaignError("execution profile is incomplete")
    return normalized


def _membership_equal(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    return first.get("membership_sha256") == second.get("membership_sha256") and first.get("kind") == second.get("kind")


def _validate_parent(result: Mapping[str, Any], *, receipt: Mapping[str, Any], membership: Mapping[str, Any],
    model: str | None = None, objective: str | None = None, fold_id: str | None = None) -> None:
    identity = result.get("fit_identity", {})
    if result.get("fit_rows_content_sha256") != receipt["fit_rows_content_sha256"]:
        raise CampaignError("parent uses different fit rows")
    if not isinstance(result.get("membership"), Mapping) or not _membership_equal(result["membership"], membership):
        raise CampaignError("parent uses different frozen membership")
    if model is not None and identity.get("model") != model:
        raise CampaignError("parent model differs")
    if objective is not None and identity.get("objective") != objective:
        raise CampaignError("parent objective differs")
    if fold_id is not None and identity.get("fold_id") != fold_id:
        raise CampaignError("parent fold differs")


def _delta(ols: Mapping[str, Any], *, receipt: Mapping[str, Any], membership: Mapping[str, Any], fold_id: str) -> tuple[str, float | None]:
    _validate_parent(ols, receipt=receipt, membership=membership, model="M0", objective="ols", fold_id=fold_id)
    scale = ols.get("adaptive_huber_scale")
    if not isinstance(scale, Mapping) or not isinstance(scale.get("use_ols"), bool):
        raise CampaignError("validated M0-OLS parent lacks frozen adaptive Huber delta")
    if scale["use_ols"]:
        return ("ols", None)
    delta = scale.get("delta")
    if not isinstance(delta, (int, float)) or not math.isfinite(float(delta)) or float(delta) <= 0.0:
        raise CampaignError("M0-OLS parent has invalid frozen adaptive Huber delta")
    return ("huber", float(delta))


def _parent_paths(manifest: Mapping[str, Any]) -> dict[str, Path]:
    return {str(item["kind"]): Path(str(item["path"])) for item in manifest.get("parents", [])}


def _make_manifest(*, receipt: Mapping[str, Any], profile: Mapping[str, Any], phase: str, model: str,
    fold_id: str, objective: str, membership: Mapping[str, Any], delta: float | None = None,
    parents: Mapping[str, Path] | None = None, bounds: Sequence[Any] | None = None,
    bound_version: int = 0, replicate_id: int | None = None, action: str = "grid",
    explicit_starts: Sequence[StartPoint] | None = None, selection_report: Path | None = None) -> Path:
    profile = _profile(profile)
    manifest = build_manifest(
        output_root=Path(str(profile["output_root"])), fit_rows_path=Path(str(receipt["fit_rows_path"])),
        fit_rows_content_sha256=str(receipt["fit_rows_content_sha256"]), phase=phase, model=model,
        fold_id=fold_id, objective=objective, delta=delta, chunk_size=int(profile["chunk_size"]),
        bounds=bounds, bound_version=bound_version, replicate_id=replicate_id,
        parent_results=parents, selection_report=selection_report, membership=membership, explicit_starts=explicit_starts,
        action=action, blas_threads=int(profile["blas_threads"]), partition=profile.get("partition"),
        account=profile.get("account"), reservation=profile.get("reservation"), memory=str(profile["memory"]),
        time_limit=str(profile["time_limit"]), concurrency=int(profile["array_concurrency"]),
    )
    return write_manifest(manifest)


def _stage_manifest(*, stage: str, scope: str, fold_id: str, membership: Mapping[str, Any], receipt: Mapping[str, Any],
    profile: Mapping[str, Any], completed: Mapping[str, Path], replicate_id: int | None = None,
    selection_report: Path | None = None) -> Path:
    index = STAGES.index(stage)
    parents: dict[str, Path] = {}
    if stage != "m0_ols":
        ols = scientific_result(completed[f"{scope}/m0_ols"])
        ols_path = completed[f"{scope}/m0_ols"]
        objective, delta = _delta(ols, receipt=receipt, membership=membership, fold_id=fold_id)
        parents["scale_m0_ols"] = ols_path
        if stage == "m0_huber":
            # The initial robust grid inherits the M0-OLS bounds.  A later audit
            # may expand only the robust grid through its bound-repeat parent.
            parent_manifest = _manifest_for_result(ols_path, ols)
            bounds = tuple(_bounds(parent_manifest))
        else:
            bounds = None
            warm_stage = "m0_huber" if stage == "m1_huber" else "m1_huber"
            warm_path = completed[f"{scope}/{warm_stage}"]
            warm = scientific_result(warm_path)
            _validate_parent(warm, receipt=receipt, membership=membership, fold_id=fold_id)
            parents["warm"] = warm_path
        return _make_manifest(receipt=receipt, profile=profile, phase=f"{scope}-{stage}", model=STAGE_MODEL[stage],
            fold_id=fold_id, objective=objective, membership=membership, delta=delta, parents=parents,
            bounds=bounds, replicate_id=replicate_id, selection_report=selection_report)
    return _make_manifest(receipt=receipt, profile=profile, phase=f"{scope}-{stage}", model="M0", fold_id=fold_id,
        objective="ols", membership=membership, replicate_id=replicate_id, selection_report=selection_report)


def _manifest_for_result(path: Path, result: Mapping[str, Any]) -> Mapping[str, Any]:
    manifest_path = result.get("manifest_path")
    if not isinstance(manifest_path, str):
        raise CampaignError(f"result lacks its immutable manifest path: {path}")
    manifest = load_manifest(Path(manifest_path))
    if manifest["manifest_sha256"] != result["manifest_sha256"]:
        raise CampaignError("result manifest identity differs")
    return manifest


def _bounds(manifest: Mapping[str, Any]) -> tuple[Any, ...]:
    from .fit import OuterBound
    return tuple(OuterBound(**item) for item in manifest["fit"]["bounds"])


def _plan_stage(*, scope_memberships: Mapping[str, Mapping[str, Any]], receipt: Mapping[str, Any], profile: Mapping[str, Any],
    completed: Mapping[str, Path], target_stage: str, replicate_ids: Mapping[str, int | None] | None = None,
    selection_report: Path | None = None) -> dict[str, Path]:
    upto = STAGES.index(target_stage)
    for stage in STAGES[:upto + 1]:
        missing = [scope for scope in sorted(scope_memberships) if f"{scope}/{stage}" not in completed]
        if not missing:
            continue
        for scope in missing:
            for previous in STAGES[:STAGES.index(stage)]:
                key = f"{scope}/{previous}"
                if key not in completed:
                    raise CampaignError(f"missing prerequisite {key}")
                scientific_result(completed[key])
        return {f"{scope}/{stage}": _stage_manifest(stage=stage, scope=scope,
            fold_id="d16" if scope.startswith("d16:") else scope.rsplit(":", 1)[-1],
            membership=scope_memberships[scope], receipt=receipt, profile=profile, completed=completed,
            replicate_id=None if replicate_ids is None else replicate_ids[scope], selection_report=selection_report) for scope in missing}
    return {}


def plan_candidate_campaign(*, input_receipt_path: Path, holdouts_path: Path, profile: Mapping[str, Any],
    completed: Mapping[str, Path] | None = None) -> dict[str, Path]:
    """Plan the next exact candidate stage for all three primary folds."""
    from .execution import bind_membership
    receipt = _input_receipt(input_receipt_path)
    _check_membership_input(holdouts_path, receipt)
    memberships = {fold: bind_membership(holdouts_path, kind="primary", membership_id=fold) for fold in PRIMARY_FOLDS}
    return _plan_stage(scope_memberships=memberships, receipt=receipt, profile=profile, completed=dict(completed or {}),
        target_stage="m2_huber")


def plan_selected_all_data(*, candidate_report_path: Path, input_receipt_path: Path, holdouts_path: Path,
    profile: Mapping[str, Any], completed: Mapping[str, Path] | None = None) -> dict[str, Path]:
    from .execution import bind_membership
    selected_model = _selected_model(candidate_report_path)
    receipt = _input_receipt(input_receipt_path); _check_membership_input(holdouts_path, receipt)
    return _plan_stage(scope_memberships={"all_data": bind_membership(holdouts_path, kind="all")},
        receipt=receipt, profile=profile, completed=dict(completed or {}), target_stage=TARGET_STAGE[selected_model],
        selection_report=candidate_report_path)


def plan_d16_refits(*, candidate_report_path: Path, input_receipt_path: Path, resampling_path: Path,
    profile: Mapping[str, Any], completed: Mapping[str, Path] | None = None) -> dict[str, Path]:
    """Plan only the next common D16 stage; execution remains post-selection."""
    from .execution import bind_membership
    selected_model = _selected_model(candidate_report_path)
    payload = read_json(resampling_path)
    receipt = _input_receipt(input_receipt_path); _check_membership_input(resampling_path, receipt)
    subsets = payload.get("subsets")
    if not isinstance(subsets, list) or len(subsets) != 100:
        raise CampaignError("D16 requires exactly 100 frozen subsets")
    scopes = {f"d16:{int(item['replicate_id']):03d}": bind_membership(resampling_path, kind="d16", membership_id=int(item["replicate_id"])) for item in subsets}
    ids = {scope: int(scope.rsplit(":", 1)[1]) for scope in scopes}
    return _plan_stage(scope_memberships=scopes, receipt=receipt, profile=profile,
        completed=dict(completed or {}), target_stage=TARGET_STAGE[selected_model], replicate_ids=ids,
        selection_report=candidate_report_path)


def plan_secondary_diagnostic(*, diagnostic: str, candidate_report_path: Path, input_receipt_path: Path, holdouts_path: Path,
    profile: Mapping[str, Any], completed: Mapping[str, Path] | None = None) -> dict[str, Path]:
    from .execution import bind_membership
    kinds = {"random": ("random", "random_13_of_64"), "lowest": ("lowest", "lowest_terminal_macro_loss_30"),
        "terminal": ("terminal", None)}
    if diagnostic not in kinds:
        raise CampaignError("unknown secondary diagnostic")
    selected_model = _selected_model(candidate_report_path)
    kind, identifier = kinds[diagnostic]
    scope = f"secondary:{diagnostic}"
    receipt = _input_receipt(input_receipt_path); _check_membership_input(holdouts_path, receipt)
    target = "m2_huber" if diagnostic == "lowest" else TARGET_STAGE[selected_model]
    return _plan_stage(scope_memberships={scope: bind_membership(holdouts_path, kind=kind, membership_id=identifier)},
        receipt=receipt, profile=profile, completed=dict(completed or {}), target_stage=target,
        selection_report=candidate_report_path)


def _records(manifest: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    records: list[Mapping[str, Any]] = []
    for task in manifest["tasks"]:
        chunk = read_json(chunk_path(manifest, int(task["task_index"])))
        validate_chunk(chunk, manifest, task)
        records.extend(chunk["records"])
    return records


def _record_prediction(record: Mapping[str, Any], *, manifest: Mapping[str, Any]) -> np.ndarray:
    selected = record
    if not {"shared_parameters", "language_coefficients"} <= set(selected):
        raise CampaignError("derived start lacks complete coefficients")
    from .fit import SharedParameters
    problem = load_problem(manifest); shared = SharedParameters(**selected["shared_parameters"])
    by_language = {str(item["language"]): item for item in selected["language_coefficients"]}
    nuisance = [by_language[str(language)] for language in problem.language_ids]
    return predict(manifest["fit"]["model"], shared, problem.N, problem.D, problem.E, problem.K,
        [item["L_inf"] for item in nuisance], [item["A"] for item in nuisance], [item["B"] for item in nuisance])


def _equivalent_to_retained(records: Sequence[Mapping[str, Any]], *, manifest: Mapping[str, Any],
    retained: Mapping[str, Any], retained_manifest: Mapping[str, Any]) -> bool:
    """Require three derived starts to return to the grid's retained basin."""
    usable = [record for record in records if record.get("success") and isinstance(record.get("objective"), (int, float))]
    if len(usable) < 3:
        return False
    if not isinstance(retained.get("objective"), (int, float)):
        raise CampaignError("retained grid optimum lacks a finite objective")
    prediction = _record_prediction(retained, manifest=retained_manifest)
    count = 0
    for record in usable:
        check = equivalence_check(float(retained["objective"]), float(record["objective"]), prediction,
            _record_prediction(record, manifest=manifest), objective_tolerance=OBJECTIVE_RELATIVE_TOLERANCE,
            prediction_tolerance=PREDICTION_ABSOLUTE_TOLERANCE)
        count += int(check.equivalent)
    return count >= 3


def _derived(*, base: Mapping[str, Any], manifest_path: Path, action: str, starts: Sequence[StartPoint]) -> tuple[Path, Mapping[str, Any]]:
    parents = _parent_paths(base)
    parents["grid"] = result_path(base)
    manifest = _make_manifest(receipt={"fit_rows_path": base["input"]["fit_rows_path"],
        "fit_rows_content_sha256": base["input"]["fit_rows_content_sha256"]}, profile=base["execution"],
        phase=f"{base['phase']}-{action}", model=base["fit"]["model"], fold_id=base["fit"]["fold_id"],
        objective=base["fit"]["objective"], membership=base["membership"], delta=base["fit"]["delta"], parents=parents,
        bounds=_bounds(base), bound_version=base["fit"]["bound_version"], replicate_id=base["fit"]["replicate_id"],
        action=action, explicit_starts=starts,
        selection_report=None if base["selection_report"] is None else Path(base["selection_report"]["path"]))
    derived_manifest = load_manifest(manifest)
    return (manifest, run_serial(derived_manifest))


def _audit_payload(*, manifest: Mapping[str, Any], result: Mapping[str, Any], status: str, actions: Sequence[Mapping[str, Any]],
    reason: str | None = None, followup: Path | None = None) -> Mapping[str, Any]:
    unsigned = {"schema_version": AUDIT_SCHEMA, "manifest_sha256": manifest["manifest_sha256"],
        "result_sha256": result["result_sha256"], "status": status, "actions": list(actions), "reason": reason,
        "followup_manifest": None if followup is None else str(followup)}
    return {**unsigned, "audit_sha256": canonical_json_sha256(unsigned)}


def _validate_scale_binding(manifest: Mapping[str, Any]) -> None:
    """Require every robust-stage delta to come from its exact M0-OLS parent."""
    if manifest["fit"]["model"] == "M0" and manifest["fit"]["objective"] == "ols":
        return
    parent = _parent_paths(manifest).get("scale_m0_ols")
    if parent is None:
        raise CampaignError("non-OLS stage lacks its M0-OLS scale parent")
    source = scientific_result(parent)
    receipt = {"fit_rows_content_sha256": manifest["input"]["fit_rows_content_sha256"]}
    _validate_parent(source, receipt=receipt, membership=manifest["membership"], model="M0", objective="ols",
        fold_id=manifest["fit"]["fold_id"])
    scale = source.get("adaptive_huber_scale")
    if not isinstance(scale, Mapping) or not isinstance(scale.get("use_ols"), bool):
        raise CampaignError("M0-OLS scale parent is invalid")
    expected_objective = "ols" if scale["use_ols"] else "huber"
    expected_delta = None if scale["use_ols"] else scale.get("delta")
    if manifest["fit"]["objective"] != expected_objective or manifest["fit"]["delta"] != expected_delta:
        raise CampaignError("stage does not use its parent’s frozen Huber delta")
    if manifest["fit"]["model"] == "M0" and source.get("fit_bounds") != manifest["fit"]["bounds"]:
        repeat = _parent_paths(manifest).get("bound_repeat")
        if repeat is None:
            raise CampaignError("initial M0 Huber stage does not use its M0-OLS parent bounds")
        previous = _reduced(repeat)
        _validate_parent(previous, receipt=receipt, membership=manifest["membership"], model="M0",
            objective=manifest["fit"]["objective"], fold_id=manifest["fit"]["fold_id"])
        if previous.get("fit_identity", {}).get("bound_version") != manifest["fit"]["bound_version"] - 1:
            raise CampaignError("M0 Huber bound repeat has a non-contiguous bound version")


def audit_grid(manifest_path: Path) -> Mapping[str, Any]:
    """Run the compact mandatory post-grid sequence, or emit a required bound rerun."""
    manifest = load_manifest(manifest_path)
    result = _reduced(result_path(manifest))
    _completion_receipt(result)
    if result.get("review_only") or result.get("status") != "reduced" or not result.get("selected"):
        raise CampaignError("only a complete definitive reduced grid may be audited")
    if manifest["fit"]["start_mode"] != "grid" or manifest["fit"]["start_count"] != {"M0": 81, "M1": 6561, "M2": 59049}[manifest["fit"]["model"]]:
        raise CampaignError("partial grid cannot be scientifically audited")
    _validate_scale_binding(manifest)
    selected = result["selected"]; actions: list[Mapping[str, Any]] = []
    contacts = selected.get("boundary_contacts", [])
    if contacts:
        from .fit import BoundaryContact
        expansion = expand_contacted_bounds(_bounds(manifest), tuple(BoundaryContact(**item) for item in contacts))
        actions.append({"action": "boundary", "contacts": contacts, "nonidentified": list(expansion.nonidentified)})
        if expansion.nonidentified:
            payload = _audit_payload(manifest=manifest, result=result, status="failed", actions=actions,
                reason="non-identification after frozen bound-expansion limit")
        else:
            parents = _parent_paths(manifest); parents["bound_repeat"] = result_path(manifest)
            followup = _make_manifest(receipt={"fit_rows_path": manifest["input"]["fit_rows_path"],
                "fit_rows_content_sha256": manifest["input"]["fit_rows_content_sha256"]}, profile=manifest["execution"],
                phase=f"{manifest['phase']}-bounds-{manifest['fit']['bound_version'] + 1}", model=manifest["fit"]["model"],
                fold_id=manifest["fit"]["fold_id"], objective=manifest["fit"]["objective"], membership=manifest["membership"],
                delta=manifest["fit"]["delta"], parents=parents, bounds=expansion.bounds,
                bound_version=int(manifest["fit"]["bound_version"]) + 1, replicate_id=manifest["fit"]["replicate_id"],
                selection_report=None if manifest["selection_report"] is None
                    else Path(manifest["selection_report"]["path"]))
            payload = _audit_payload(manifest=manifest, result=result, status="needs_bound_repeat", actions=actions,
                followup=followup)
        write_json_once(audit_path(result, output_root=Path(manifest["execution"]["output_root"])), payload)
        return payload
    if manifest["fit"]["model"] in {"M1", "M2"}:
        parent = _parent_paths(manifest).get("warm")
        if parent is None:
            raise CampaignError("nested model grid lacks frozen warm parent")
        warm_source = scientific_result(parent)["selected"]
        from .fit import SharedParameters
        warm = nested_warm_start(manifest["fit"]["model"], SharedParameters(**warm_source["shared_parameters"]))
        warm_path, _ = _derived(base=manifest, manifest_path=manifest_path, action="warm", starts=(warm,))
        try:
            warm_records = _records(load_manifest(warm_path))
            warm_record = next((item for item in warm_records if item.get("success")), None)
            if warm_record is None:
                equivalent = False
            else:
                equivalent = equivalence_check(float(selected["objective"]), float(warm_record["objective"]),
                    _record_prediction(selected, manifest=manifest),
                    _record_prediction(warm_record, manifest=load_manifest(warm_path)),
                    objective_tolerance=OBJECTIVE_RELATIVE_TOLERANCE,
                    prediction_tolerance=PREDICTION_ABSOLUTE_TOLERANCE).equivalent
        except (CampaignError, ExecutionError, KeyError, TypeError, ValueError):
            equivalent = False
        actions.append({"action": "warm", "resolved": equivalent})
        if not equivalent:
            payload = _audit_payload(manifest=manifest, result=result, status="failed", actions=actions, reason="nested warm start disagrees")
            write_json_once(audit_path(result, output_root=Path(manifest["execution"]["output_root"])), payload); return payload
    grid_records = [record for record in _records(manifest) if record.get("success") and record.get("coordinates")]
    grid_records.sort(key=lambda item: (float(item["objective"]), str(item["start_id"])))
    starts = tuple(StartPoint(str(item["start_id"]), None, np.asarray(item["coordinates"], dtype=np.float64), "basin") for item in grid_records[:3])
    basin_ok = False
    if len(starts) == 3:
        basin_path, _ = _derived(base=manifest, manifest_path=manifest_path, action="basin", starts=starts)
        basin_manifest = load_manifest(basin_path)
        basin_ok = _equivalent_to_retained(_records(basin_manifest), manifest=basin_manifest,
            retained=selected, retained_manifest=manifest)
        actions.append({"action": "basin", "resolved": basin_ok, "manifest": str(basin_path)})
    if not basin_ok:
        center = np.asarray(selected["coordinates"], dtype=np.float64)
        local_starts = (StartPoint("local:center", None, center, "local"),) + deterministic_local_perturbations(center, _bounds(manifest))
        local_path, _ = _derived(base=manifest, manifest_path=manifest_path, action="local", starts=local_starts)
        local_manifest = load_manifest(local_path)
        basin_ok = _equivalent_to_retained(_records(local_manifest), manifest=local_manifest,
            retained=selected, retained_manifest=manifest)
        actions.append({"action": "local", "resolved": basin_ok, "manifest": str(local_path)})
    if not basin_ok:
        payload = _audit_payload(manifest=manifest, result=result, status="failed", actions=actions, reason="best basin unresolved")
        write_json_once(audit_path(result, output_root=Path(manifest["execution"]["output_root"])), payload); return payload
    direct_start = StartPoint("direct:best", None, np.asarray(selected["coordinates"], dtype=np.float64), "direct")
    direct_path, direct_result = _derived(base=manifest, manifest_path=manifest_path, action="direct", starts=(direct_start,))
    direct_record = direct_result.get("selected")
    resolved = bool(direct_record and direct_record.get("direct_equivalence", {}).get("resolved"))
    actions.append({"action": "direct", "resolved": resolved, "manifest": str(direct_path)})
    payload = _audit_payload(manifest=manifest, result=result, status="complete" if resolved else "failed", actions=actions,
        reason=None if resolved else "projected/direct equivalence unresolved")
    write_json_once(audit_path(result, output_root=Path(manifest["execution"]["output_root"])), payload)
    return payload
