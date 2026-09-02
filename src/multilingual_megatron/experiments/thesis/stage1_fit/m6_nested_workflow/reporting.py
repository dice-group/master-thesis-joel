"""Nested model selection, paired metrics, and final M6 reporting."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..data import sha256_file
from ..execution import (
    read_json,
    result_path,
    write_json_once,
    write_text_once,
)
from ..interaction import _seal, _sealed
from ..interaction_nested import (
    BOOTSTRAP_SEED,
    INNER_AXES,
    _paired_outer_comparison,
)
from ..m5_m6_workflow.analysis import _metric
from ..m6_composition import component_content_sha256
from ..selection import (
    PAIRED_BOOTSTRAP_REPLICATES,
    select_model_paired_one_standard_error,
)
from .contracts import (
    FINAL_REPORT_SCHEMA,
    INDEX_SCHEMA,
    INNER_REPORT_SCHEMA,
    LADDERS,
    METHOD_LABEL,
    MODEL,
    MODEL_ORDER,
    M6NestedError,
    _confirmation_receipt,
    _historical_result,
    load_profile,
)
from .state import _audit_map, _current_result, _index


def _component_frame(index: Mapping[str, Any]) -> Any:
    profile_binding = index.get("profile", {})
    profile_path = Path(str(profile_binding.get("path")))
    if not profile_path.is_file() or sha256_file(profile_path) != profile_binding.get("file_sha256"):
        raise M6NestedError("index profile binding changed before scoring")
    profile = load_profile(profile_path)
    receipt = _confirmation_receipt(
        Path(str(index["confirmation_receipt"]["path"])), profile)
    if receipt.get("receipt_sha256") != index["confirmation_receipt"]["receipt_sha256"]:
        raise M6NestedError("index and confirmation receipt differ")
    import pandas as pd

    frame = pd.read_parquet(Path(str(receipt["component_snapshot"]["path"])))
    if component_content_sha256(frame) != receipt["component_snapshot"]["component_content_sha256"]:
        raise M6NestedError("component frame content changed")
    return frame


def build_inner_report(index_path: Path, audit_path: Path) -> dict[str, Any]:
    index = _index(index_path, schemas=(INDEX_SCHEMA,))
    if index.get("stage") != "inner":
        raise M6NestedError("inner report requires the inner M6 index")
    _audit_map(audit_path, index)
    audit_payload = _sealed(read_json(audit_path), "audit_sha256")
    frame = _component_frame(index)
    reports = {}
    sources = []
    for outer in LADDERS:
        errors: dict[str, dict[str, dict[str, float]]] = {model: {} for model in MODEL_ORDER}
        metrics: dict[str, dict[str, Any]] = {model: {} for model in MODEL_ORDER}
        for axis in INNER_AXES:
            membership_id = f"outer_{outer}__{axis}"
            m2_result, m2_manifest = _historical_result(
                Path(str(index["comparator_manifests"][membership_id])))
            m6_result, m6_manifest = _current_result(
                Path(str(index["manifests"][MODEL][membership_id])), index)
            for model, result, manifest in (
                ("M2", m2_result, m2_manifest), (MODEL, m6_result, m6_manifest)):
                metric = _metric(frame, manifest["membership"], result["selected"], model)
                metrics[model][axis] = metric
                errors[model][axis] = metric["trajectory_mse"]
                sources.append({"outer_ladder": outer, "inner_axis": axis, "model": model,
                    "path": str(result_path(manifest)), "result_sha256": result["result_sha256"]})
        selection = select_model_paired_one_standard_error(errors,
            model_order=MODEL_ORDER, fold_order=INNER_AXES,
            replicates=PAIRED_BOOTSTRAP_REPLICATES)
        reports[outer] = {"selection": selection.to_dict(), "metrics": metrics,
            "outer_scores_accessed": False}
    payload = _seal({
        "schema_version": INNER_REPORT_SCHEMA, "status": "complete", "exploratory": True,
        "inner_index": {"path": str(index_path.resolve()), "file_sha256": sha256_file(index_path),
            "index_sha256": index["index_sha256"]},
        "anchor_index": index["anchor_index"],
        "profile": index["profile"], "confirmation_receipt": index["confirmation_receipt"],
        "fixed_candidate": index["fixed_candidate"],
        "method_label": METHOD_LABEL,
        "numerical_audit": {"path": str(audit_path.resolve()),
            "file_sha256": sha256_file(audit_path),
            "audit_sha256": audit_payload["audit_sha256"]},
        "outer_ladders": reports, "source_results": sources,
        "selection_protocol": (
            "fixed M6@lambda=0.01 versus M2; paired 10000-bootstrap whole-trajectory "
            "one-standard-error rule inside each outer training set"),
        "claim_boundary": "Same-data nested sensitivity; no outer score entered inner selection.",
    }, "report_sha256")
    root = Path(str(index["output_root"]))
    path = root / "reports" / f"inner_selection-{index['index_sha256'][:12]}.json"
    write_json_once(path, payload)
    return {"path": str(path), **payload}


def _k200_common_metric(frame: Any, membership: Mapping[str, Any], selected: Mapping[str, Any],
        model: str, *, common_languages: Sequence[str]) -> dict[str, Any]:
    narrowed = dict(membership)
    narrowed["test_trajectory_ids"] = sorted(item for item in membership["test_trajectory_ids"]
        if str(item).endswith(":K200"))
    narrowed["score_languages"] = sorted(set(str(item) for item in common_languages))
    return _metric(frame, narrowed, selected, model)


def _supports_paired_improvement(comparison: Mapping[str, Any], *, difference_key: str) -> bool:
    percentiles = comparison.get("difference_percentiles_2_5_10_50_90_97_5")
    if not isinstance(percentiles, list) or len(percentiles) != 5:
        return False
    try:
        difference = float(comparison[difference_key])
        percentile_90 = float(percentiles[3])
    except (KeyError, TypeError, ValueError):
        return False
    return math.isfinite(difference) and math.isfinite(percentile_90) \
        and difference < 0.0 and percentile_90 < 0.0


def _fixed_m6_vs_m2(comparison: Mapping[str, Any]) -> dict[str, Any]:
    """Rename the generic paired-helper fields for a fixed-form diagnostic."""
    return {
        "trajectories": comparison["trajectories"],
        "bootstrap_replicates": comparison["bootstrap_replicates"],
        "seed": comparison["seed"],
        "sampling": comparison["sampling"],
        "m2_rmse": comparison["m2_rmse"],
        "fixed_m6_rmse": comparison["nested_selected_procedure_rmse"],
        "difference_fixed_m6_minus_m2": comparison["difference_procedure_minus_m2"],
        "relative_difference": comparison["relative_difference"],
        "difference_percentiles_2_5_10_50_90_97_5":
            comparison["difference_percentiles_2_5_10_50_90_97_5"],
        "probability_fixed_m6_lower": comparison["probability_procedure_lower"],
    }


def _advance_gate(selection_counts: Mapping[str, int],
        m2_comparison: Mapping[str, Any], k200_m2_comparison: Mapping[str, Any],
        m1_comparison: Mapping[str, Any]) -> bool:
    """Apply the frozen observed-plus-paired-p90 advancement rule."""
    return int(selection_counts.get(MODEL, 0)) >= 3 \
        and _supports_paired_improvement(m2_comparison,
            difference_key="difference_procedure_minus_m2") \
        and _supports_paired_improvement(k200_m2_comparison,
            difference_key="difference_procedure_minus_m2") \
        and _supports_paired_improvement(m1_comparison,
            difference_key="difference_fixed_m6_minus_m1")


def build_final_report(index_path: Path, audit_path: Path, *,
        m1_index_path: Path, m1_audit_path: Path) -> dict[str, Any]:
    index = _index(index_path, schemas=(INDEX_SCHEMA,))
    if index.get("stage") != "outer":
        raise M6NestedError("final report requires the outer M6 index")
    _audit_map(audit_path, index)
    outer_audit = _sealed(read_json(audit_path), "audit_sha256")
    frame = _component_frame(index)
    membership_payload = _sealed(read_json(Path(str(
        _sealed(read_json(Path(str(index["confirmation_receipt"]["path"]))),
            "receipt_sha256")["sources"]["nested_memberships"]["path"]))), "manifest_sha256")
    common_sets = {
        tuple(membership_payload[f"outer_{outer}__K200_common_languages"]["score_languages"])
        for outer in LADDERS
    }
    if len(common_sets) != 1:
        raise M6NestedError("nested K200 common-language population changed")
    common_languages = next(iter(common_sets))
    m2_errors: dict[str, float] = {}
    procedure_errors: dict[str, float] = {}
    fixed_m6_errors: dict[str, float] = {}
    m2_k200_errors: dict[str, float] = {}
    procedure_k200_errors: dict[str, float] = {}
    fixed_m6_k200_errors: dict[str, float] = {}
    outer_metrics = {}
    sources = []
    for outer in LADDERS:
        selected_model = str(index["selected_models"][outer])
        m2_result, m2_manifest = _historical_result(
            Path(str(index["comparator_manifests"][outer])))
        m2_metric = _metric(frame, m2_manifest["membership"], m2_result["selected"], "M2")
        m2_k200 = _k200_common_metric(frame, m2_manifest["membership"],
            m2_result["selected"], "M2", common_languages=common_languages)
        m6_result, m6_manifest = _current_result(
            Path(str(index["manifests"][MODEL][outer])), index)
        m6_metric = _metric(frame, m6_manifest["membership"], m6_result["selected"], MODEL)
        m6_k200 = _k200_common_metric(frame, m6_manifest["membership"],
            m6_result["selected"], MODEL, common_languages=common_languages)
        if selected_model == "M2":
            selected_result, selected_manifest = m2_result, m2_manifest
            selected_metric, selected_k200 = m2_metric, m2_k200
        else:
            selected_result, selected_manifest = m6_result, m6_manifest
            selected_metric, selected_k200 = m6_metric, m6_k200
        if set(m2_errors) & set(m2_metric["trajectory_mse"]):
            raise M6NestedError("outer test trajectories overlap")
        m2_errors.update({str(key): float(value) for key, value in m2_metric["trajectory_mse"].items()})
        procedure_errors.update({str(key): float(value)
            for key, value in selected_metric["trajectory_mse"].items()})
        fixed_m6_errors.update({str(key): float(value) for key, value in m6_metric["trajectory_mse"].items()})
        m2_k200_errors.update({str(key): float(value) for key, value in m2_k200["trajectory_mse"].items()})
        procedure_k200_errors.update({str(key): float(value)
            for key, value in selected_k200["trajectory_mse"].items()})
        fixed_m6_k200_errors.update({str(key): float(value)
            for key, value in m6_k200["trajectory_mse"].items()})
        outer_metrics[outer] = {"selected_model": selected_model, "M2": m2_metric,
            "fixed_M6": m6_metric, "selected": selected_metric,
            "M2_K200_common": m2_k200, "fixed_M6_K200_common": m6_k200,
            "selected_K200_common": selected_k200,
            "selected_minus_m2_rmse": float(selected_metric["trajectory_balanced_rmse"]
                - m2_metric["trajectory_balanced_rmse"])}
        sources.extend([
            {"outer_ladder": outer, "role": "M2", "model": "M2",
                "path": str(result_path(m2_manifest)), "result_sha256": m2_result["result_sha256"]},
            {"outer_ladder": outer, "role": "inner_selected", "model": selected_model,
                "path": str(result_path(selected_manifest)),
                "result_sha256": selected_result["result_sha256"]},
            {"outer_ladder": outer, "role": "fixed_M6", "model": MODEL,
                "path": str(result_path(m6_manifest)), "result_sha256": m6_result["result_sha256"]},
        ])
    if any(len(value) != 64 for value in (m2_errors, procedure_errors, fixed_m6_errors)) \
            or any(len(value) != 16 for value in (
                m2_k200_errors, procedure_k200_errors, fixed_m6_k200_errors)):
        raise M6NestedError("final comparison does not cover 64 outer and 16 K200 trajectories")
    comparison = _paired_outer_comparison(m2_errors, procedure_errors,
        replicates=PAIRED_BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED)
    k200_comparison = _paired_outer_comparison(m2_k200_errors, procedure_k200_errors,
        replicates=PAIRED_BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED + 1)
    fixed_m6_comparison = _fixed_m6_vs_m2(_paired_outer_comparison(
        m2_errors, fixed_m6_errors,
        replicates=PAIRED_BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED + 2))
    fixed_m6_k200_comparison = _fixed_m6_vs_m2(_paired_outer_comparison(
        m2_k200_errors, fixed_m6_k200_errors,
        replicates=PAIRED_BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED + 3))
    counts = Counter(str(value) for value in index["selected_models"].values())
    m1_index = _index(m1_index_path, schemas=(INDEX_SCHEMA,))
    if m1_index.get("stage") != "m1-outer" \
            or m1_index.get("confirmation_receipt", {}).get("receipt_sha256") \
                != index.get("confirmation_receipt", {}).get("receipt_sha256"):
        raise M6NestedError("required M1 index belongs to another campaign")
    _audit_map(m1_audit_path, m1_index)
    m1_audit = _sealed(read_json(m1_audit_path), "audit_sha256")
    m1_errors: dict[str, float] = {}
    for outer in LADDERS:
        result, manifest = _current_result(
            Path(str(m1_index["manifests"]["M1"][outer])), m1_index)
        metric = _k200_common_metric(frame, manifest["membership"], result["selected"],
            "M1", common_languages=common_languages)
        m1_errors.update({str(key): float(value) for key, value in metric["trajectory_mse"].items()})
        sources.append({"outer_ladder": outer, "role": "required_M1_K200", "model": "M1",
            "path": str(result_path(manifest)), "result_sha256": result["result_sha256"]})
    m1_comparison = _paired_outer_comparison(m1_errors, fixed_m6_k200_errors,
        replicates=PAIRED_BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED + 4)
    exact_m1 = {
        "trajectories": m1_comparison["trajectories"],
        "bootstrap_replicates": m1_comparison["bootstrap_replicates"],
        "seed": m1_comparison["seed"],
        "sampling": m1_comparison["sampling"],
        "m1_rmse": m1_comparison["m2_rmse"],
        "fixed_m6_rmse": m1_comparison["nested_selected_procedure_rmse"],
        "difference_fixed_m6_minus_m1": m1_comparison["difference_procedure_minus_m2"],
        "relative_difference": m1_comparison["relative_difference"],
        "difference_percentiles_2_5_10_50_90_97_5":
            m1_comparison["difference_percentiles_2_5_10_50_90_97_5"],
        "probability_fixed_m6_lower": m1_comparison["probability_procedure_lower"],
        "supports_outer_k200_below_m1": False,
    }
    exact_m1["supports_outer_k200_below_m1"] = _supports_paired_improvement(
        exact_m1, difference_key="difference_fixed_m6_minus_m1")
    advance = _advance_gate(counts, comparison, k200_comparison, exact_m1)
    decision = "candidate_for_prospective_confirmation" if advance else "retain_registered_m2"
    payload = _seal({
        "schema_version": FINAL_REPORT_SCHEMA, "status": "complete", "exploratory": True,
        "outer_index_sha256": index["index_sha256"],
        "outer_numerical_audit": {"path": str(audit_path.resolve()),
            "file_sha256": sha256_file(audit_path),
            "audit_sha256": outer_audit["audit_sha256"]},
        "m1_outer_index": {"path": str(m1_index_path.resolve()),
            "file_sha256": sha256_file(m1_index_path),
            "index_sha256": m1_index["index_sha256"]},
        "m1_numerical_audit": {"path": str(m1_audit_path.resolve()),
            "file_sha256": sha256_file(m1_audit_path),
            "audit_sha256": m1_audit["audit_sha256"]},
        "fixed_candidate": index["fixed_candidate"],
        "method_label": METHOD_LABEL,
        "inner_selection_counts": dict(sorted(counts.items())),
        "outer_metrics": outer_metrics, "paired_comparison": comparison,
        "outer_k200_common_comparison": k200_comparison,
        "fixed_m6_outer_comparison": fixed_m6_comparison,
        "fixed_m6_outer_k200_common_comparison": fixed_m6_k200_comparison,
        "exact_membership_m1_k200": exact_m1,
        "decision": decision,
        "decision_rule": (
            "M6 selected in at least 3/4 inner loops; overall and K200-common outer "
            "procedure RMSE below exact-membership M2 with paired 90th-percentile differences below zero; "
            "fixed M6 outer K200-common RMSE below exact-membership M1 with paired 90th-percentile difference below zero."),
        "source_results": sources,
        "claim_boundary": (
            "Post-selection same-data nested internal sensitivity only. Registered M2 remains "
            "authoritative until a fresh prospective trajectory panel."),
    }, "report_sha256")
    root = Path(str(index["output_root"]))
    json_path = root / "reports" / f"nested_final-{index['index_sha256'][:12]}.json"
    write_json_once(json_path, payload)
    lines = ["# M6 lambda 0.01 nested internal validation", "", f"Decision: **{decision}**", "",
        f"M2 outer RMSE: `{comparison['m2_rmse']:.8f}`",
        f"Nested procedure outer RMSE: `{comparison['nested_selected_procedure_rmse']:.8f}`",
        f"M2 outer K200-common RMSE: `{k200_comparison['m2_rmse']:.8f}`",
        f"Nested procedure outer K200-common RMSE: `{k200_comparison['nested_selected_procedure_rmse']:.8f}`",
        f"Exact-fold M1 outer K200-common RMSE: `{exact_m1['m1_rmse']:.8f}`",
        f"Fixed M6 outer K200-common RMSE: `{exact_m1['fixed_m6_rmse']:.8f}`",
        f"Fixed M6 - M1 K200 RMSE: `{exact_m1['difference_fixed_m6_minus_m1']:.8f}`",
        f"Paired p90 fixed M6 - M1: `{exact_m1['difference_percentiles_2_5_10_50_90_97_5'][3]:.8f}`",
        f"Exact-fold M1 K200 gate: `{'pass' if exact_m1['supports_outer_k200_below_m1'] else 'fail'}`",
        "", "| Outer ladder | Inner-selected model | Selected RMSE - M2 RMSE |",
        "|---|---|---:|"]
    for outer in LADDERS:
        lines.append(f"| {outer} | {outer_metrics[outer]['selected_model']} | "
            f"{outer_metrics[outer]['selected_minus_m2_rmse']:.8f} |")
    lines.extend(["", payload["claim_boundary"], ""])
    markdown_path = root / "reports" / f"nested_final-{index['index_sha256'][:12]}.md"
    write_text_once(markdown_path, "\n".join(lines))
    return {"path": str(json_path), "markdown_path": str(markdown_path), **payload}
