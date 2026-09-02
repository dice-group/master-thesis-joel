"""Outer-manifest planning after an accepted M6 numerical amendment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..execution import (
    build_manifest,
    load_manifest,
    result_path,
    write_manifest,
)
from ..fit import initial_bounds
from ..m5_m6_workflow.contracts import _regularization, composition_starts
from . import contracts as nested_contracts
from . import state as nested_state
from .amended_reporting import (
    DISPOSITION,
    M6NestedAmendedError,
    _bind_outer_amendment,
    _file_binding,
    _inner_report,
    _source_binding,
)


def plan_outer(profile_path: Path, anchor_index_path: Path, inner_report_path: Path,
        *, dry_run: bool = False) -> dict[str, Any]:
    profile = nested_contracts.load_profile(profile_path)
    anchors = nested_state._index(anchor_index_path, schemas=(nested_contracts.INDEX_SCHEMA,))
    inner = _inner_report(inner_report_path, profile)
    if inner.get("confirmation_receipt") != anchors.get("confirmation_receipt") \
            or inner.get("anchor_index", {}).get("index_sha256") \
                != anchors.get("index_sha256"):
        raise M6NestedAmendedError("amended selection and anchors belong to different campaigns")
    receipt_path = Path(str(anchors["confirmation_receipt"]["path"]))
    receipt = nested_contracts._confirmation_receipt(receipt_path, profile)
    root = Path(str(profile["output_root"]))
    snapshot = Path(str(receipt["component_snapshot"]["path"]))
    manifests: dict[str, dict[str, str]] = {nested_contracts.MODEL: {}}
    comparators: dict[str, str] = {}
    selected_models: dict[str, str] = {}
    starts_total = 0
    tasks_total = 0
    for outer in nested_contracts.LADDERS:
        selected = str(inner["outer_ladders"][outer]["selection"]["selected_model"])
        if selected not in nested_contracts.MODEL_ORDER:
            raise M6NestedAmendedError(f"inner selection for outer {outer} is unknown")
        selected_models[outer] = selected
        membership_id = f"outer_{outer}"
        bundle = nested_contracts._historical_bundle(profile, membership_id)
        comparators[outer] = str(bundle["comparator_path"])
        anchor = nested_state._anchor_result(anchors, membership_id)
        starts = composition_starts(
            nested_contracts.MODEL, anchor, namespace=f"m6-nested:outer:{outer}")
        manifest = build_manifest(
            output_root=root,
            fit_rows_path=snapshot,
            fit_rows_content_sha256=str(receipt["source_input_sha256"]),
            phase=f"m6-nested-outer-{outer}",
            model=nested_contracts.MODEL,
            fold_id=membership_id,
            objective=bundle["objective"],
            delta=bundle["delta"],
            bounds=initial_bounds(nested_contracts.MODEL),
            parent_results={
                "anchor_m2_kn": result_path(load_manifest(Path(str(
                    anchors["manifests"]["M2-KN"][membership_id])))),
                "historical_m2_comparator": bundle["comparator_result_path"],
                "scale_m0_ols": bundle["scale_result_path"],
            },
            selection_report=inner_report_path,
            membership=bundle["membership"],
            explicit_starts=starts,
            regularization=_regularization(
                nested_contracts.FIXED_LAMBDA,
                m2_reference_objective=bundle["m2_reference_objective"],
            ),
            review_only=True,
            action="m6_nested_outer_amended",
            **nested_contracts._manifest_kwargs(profile),
        )
        manifest = nested_contracts._bind_campaign(manifest, receipt_path=receipt_path,
            receipt=receipt, role="outer_amended")
        manifest = _bind_outer_amendment(manifest, report_path=inner_report_path,
            report=inner)
        starts_total += len(starts)
        tasks_total += len(manifest["tasks"])
        if not dry_run:
            manifests[nested_contracts.MODEL][outer] = str(write_manifest(manifest))
    expected = {"manifests": 4, "starts": 864, "tasks": 432}
    if {"manifests": 4, "starts": starts_total, "tasks": tasks_total} != expected:
        raise M6NestedAmendedError("amended M6 outer workload changed")
    result = {
        **expected,
        "written": not dry_run,
        "submitted": False,
        "validation_disposition": DISPOSITION,
        "selected_models": selected_models,
        "manifests": manifests,
    }
    if not dry_run:
        index_path = nested_state._write_index(root, "outer", {
            "output_root": str(root),
            "profile": receipt["profile"],
            "confirmation_receipt": anchors["confirmation_receipt"],
            "anchor_index": _file_binding(anchor_index_path,
                embedded_field="index_sha256"),
            "inner_report": _file_binding(inner_report_path,
                embedded_field="report_sha256"),
            "validation_disposition": DISPOSITION,
            "consumer_source": _source_binding(),
            "original_failed_numerical_audit":
                inner["original_failed_numerical_audit"],
            "numerical_amendment_acceptance":
                inner["numerical_amendment_acceptance"],
            "fixed_candidate": {"model": nested_contracts.MODEL,
                "lambda": nested_contracts.FIXED_LAMBDA},
            "selected_models": selected_models,
            "manifests": manifests,
            "comparator_manifests": comparators,
            "expected": expected,
        })
        result["index_path"] = str(index_path)
    return result
