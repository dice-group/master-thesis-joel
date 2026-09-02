"""Anchor, inner, outer, and exact-M1 manifest planning for nested M6."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..data import sha256_file
from ..execution import (
    build_manifest,
    load_manifest,
    result_path,
    write_manifest,
)
from ..fit import initial_bounds, start_count
from ..interaction_nested import _anchored_starts
from ..m5_m6_workflow.contracts import _regularization, composition_starts
from .contracts import (
    ALL_MEMBERSHIPS,
    FIXED_LAMBDA,
    INDEX_SCHEMA,
    INNER_MEMBERSHIPS,
    LADDERS,
    M1_CHUNK_SIZE,
    MODEL,
    MODEL_ORDER,
    OUTER_MEMBERSHIPS,
    M6NestedError,
    _bind_campaign,
    _confirmation_receipt,
    _historical_bundle,
    _manifest_kwargs,
    load_profile,
)
from .state import (
    _anchor_result,
    _index,
    _inner_report,
    _write_index,
)


def plan_anchors(profile_path: Path, *, receipt_path: Path | None = None,
        dry_run: bool = False) -> dict[str, Any]:
    """Fit exact-membership 24-start M2-KN anchors for all 16 memberships."""
    profile = load_profile(profile_path)
    path = receipt_path or Path(str(profile["output_root"])) / "input" / "confirmation_receipt.json"
    receipt = _confirmation_receipt(path, profile)
    root = Path(str(profile["output_root"]))
    snapshot = Path(str(receipt["component_snapshot"]["path"]))
    manifests: dict[str, dict[str, str]] = {"M2-KN": {}}
    starts_total = 0
    tasks_total = 0
    for membership_id in ALL_MEMBERSHIPS:
        bundle = _historical_bundle(profile, membership_id)
        starts = _anchored_starts("M2-KN", bundle["comparator_result"],
            namespace=f"m6-nested:anchor:{membership_id}")
        manifest = build_manifest(
            output_root=root, fit_rows_path=snapshot,
            fit_rows_content_sha256=str(receipt["source_input_sha256"]),
            phase=f"m6-nested-anchor-{membership_id}", model="M2-KN", fold_id=membership_id,
            objective=bundle["objective"], delta=bundle["delta"], bounds=initial_bounds("M2-KN"),
            parent_results={"historical_m2_comparator": bundle["comparator_result_path"],
                "scale_m0_ols": bundle["scale_result_path"]},
            selection_report=Path(str(profile["inputs"]["screen_report"]["path"])),
            membership=bundle["membership"], explicit_starts=starts, review_only=True,
            action="m6_nested_anchor", **_manifest_kwargs(profile),
        )
        manifest = _bind_campaign(manifest, receipt_path=path, receipt=receipt, role="m2_kn_anchor")
        starts_total += len(starts)
        tasks_total += len(manifest["tasks"])
        if not dry_run:
            manifests["M2-KN"][membership_id] = str(write_manifest(manifest))
    expected = {"manifests": 16, "starts": 384, "tasks": 192}
    if {"manifests": 16, "starts": starts_total, "tasks": tasks_total} != expected:
        raise M6NestedError("M2-KN anchor workload changed")
    result = {**expected, "written": not dry_run, "submitted": False, "manifests": manifests}
    if not dry_run:
        index_path = _write_index(root, "anchors", {
            "output_root": str(root), "profile": receipt["profile"],
            "confirmation_receipt": {"path": str(path.resolve()),
                "file_sha256": sha256_file(path), "receipt_sha256": receipt["receipt_sha256"]},
            "manifests": manifests, "expected": expected,
        })
        result["index_path"] = str(index_path)
    return result


def plan_inner(profile_path: Path, anchor_index_path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    profile = load_profile(profile_path)
    anchors = _index(anchor_index_path, schemas=(INDEX_SCHEMA,))
    receipt_path = Path(str(anchors["confirmation_receipt"]["path"]))
    receipt = _confirmation_receipt(receipt_path, profile)
    root = Path(str(profile["output_root"]))
    snapshot = Path(str(receipt["component_snapshot"]["path"]))
    manifests: dict[str, dict[str, str]] = {MODEL: {}}
    comparators: dict[str, str] = {}
    starts_total = 0
    tasks_total = 0
    for membership_id in INNER_MEMBERSHIPS:
        bundle = _historical_bundle(profile, membership_id)
        anchor = _anchor_result(anchors, membership_id)
        starts = composition_starts(MODEL, anchor,
            namespace=f"m6-nested:inner:{membership_id}")
        manifest = build_manifest(
            output_root=root, fit_rows_path=snapshot,
            fit_rows_content_sha256=str(receipt["source_input_sha256"]),
            phase=f"m6-nested-inner-{membership_id}", model=MODEL, fold_id=membership_id,
            objective=bundle["objective"], delta=bundle["delta"], bounds=initial_bounds(MODEL),
            parent_results={"anchor_m2_kn": result_path(load_manifest(
                    Path(str(anchors["manifests"]["M2-KN"][membership_id])))),
                "historical_m2_comparator": bundle["comparator_result_path"],
                "scale_m0_ols": bundle["scale_result_path"]},
            selection_report=Path(str(profile["inputs"]["screen_report"]["path"])),
            membership=bundle["membership"], explicit_starts=starts,
            regularization=_regularization(FIXED_LAMBDA,
                m2_reference_objective=bundle["m2_reference_objective"]),
            review_only=True, action="m6_nested_inner", **_manifest_kwargs(profile),
        )
        manifest = _bind_campaign(manifest, receipt_path=receipt_path, receipt=receipt, role="inner")
        comparators[membership_id] = str(bundle["comparator_path"])
        starts_total += len(starts)
        tasks_total += len(manifest["tasks"])
        if not dry_run:
            manifests[MODEL][membership_id] = str(write_manifest(manifest))
    expected = {"manifests": 12, "starts": 2592, "tasks": 1296}
    if {"manifests": 12, "starts": starts_total, "tasks": tasks_total} != expected:
        raise M6NestedError("M6 inner workload changed")
    result = {**expected, "written": not dry_run, "submitted": False, "manifests": manifests}
    if not dry_run:
        index_path = _write_index(root, "inner", {
            "output_root": str(root), "profile": receipt["profile"],
            "confirmation_receipt": anchors["confirmation_receipt"],
            "anchor_index": {"path": str(anchor_index_path.resolve()),
                "file_sha256": sha256_file(anchor_index_path),
                "index_sha256": anchors["index_sha256"]},
            "fixed_candidate": {"model": MODEL, "lambda": FIXED_LAMBDA},
            "model_order": list(MODEL_ORDER), "manifests": manifests,
            "comparator_manifests": comparators, "expected": expected,
            "outer_score_access": False,
        })
        result["index_path"] = str(index_path)
    return result


def plan_m1_outer(profile_path: Path, *, receipt_path: Path | None = None,
        dry_run: bool = False) -> dict[str, Any]:
    """Plan four exact-membership full-grid M1 K200 comparators."""
    profile = load_profile(profile_path)
    path = receipt_path or Path(str(profile["output_root"])) / "input" / "confirmation_receipt.json"
    receipt = _confirmation_receipt(path, profile)
    root = Path(str(profile["output_root"]))
    snapshot = Path(str(receipt["component_snapshot"]["path"]))
    manifests: dict[str, dict[str, str]] = {"M1": {}}
    starts_total = 0
    tasks_total = 0
    for membership_id in OUTER_MEMBERSHIPS:
        bundle = _historical_bundle(profile, membership_id)
        outer = membership_id.removeprefix("outer_")
        manifest = build_manifest(
            output_root=root, fit_rows_path=snapshot,
            fit_rows_content_sha256=str(receipt["source_input_sha256"]),
            phase=f"m6-nested-m1-outer-{outer}", model="M1", fold_id=membership_id,
            objective=bundle["objective"], delta=bundle["delta"], bounds=initial_bounds("M1"),
            parent_results={"historical_m2_comparator": bundle["comparator_result_path"],
                "scale_m0_ols": bundle["scale_result_path"]},
            selection_report=Path(str(profile["inputs"]["screen_report"]["path"])),
            membership=bundle["membership"], review_only=True, action="m6_nested_m1_outer",
            **_manifest_kwargs(profile, chunk_size=int(profile["m1_chunk_size"])),
        )
        manifest = _bind_campaign(manifest, receipt_path=path, receipt=receipt,
            role="required_m1_outer")
        starts_total += int(manifest["fit"]["start_count"])
        tasks_total += len(manifest["tasks"])
        if not dry_run:
            manifests["M1"][outer] = str(write_manifest(manifest))
    expected = {"manifests": 4, "starts": 4 * start_count("M1"),
        "tasks": 4 * math.ceil(start_count("M1") / M1_CHUNK_SIZE)}
    if {"manifests": 4, "starts": starts_total, "tasks": tasks_total} != expected:
        raise M6NestedError("required M1 outer workload changed")
    result = {**expected, "written": not dry_run, "submitted": False,
        "required_for_final_k200_m1": True, "manifests": manifests}
    if not dry_run:
        index_path = _write_index(root, "m1-outer", {
            "output_root": str(root), "profile": receipt["profile"],
            "confirmation_receipt": {"path": str(path.resolve()),
                "file_sha256": sha256_file(path), "receipt_sha256": receipt["receipt_sha256"]},
            "required_for_final_k200_m1": True, "manifests": manifests, "expected": expected,
        })
        result["index_path"] = str(index_path)
    return result


def plan_outer(profile_path: Path, anchor_index_path: Path, inner_report_path: Path,
        *, dry_run: bool = False) -> dict[str, Any]:
    profile = load_profile(profile_path)
    anchors = _index(anchor_index_path, schemas=(INDEX_SCHEMA,))
    inner = _inner_report(inner_report_path, profile)
    if inner.get("confirmation_receipt") != anchors.get("confirmation_receipt") \
            or inner.get("anchor_index", {}).get("index_sha256") != anchors.get("index_sha256"):
        raise M6NestedError("inner selection and outer anchors belong to different campaigns")
    receipt_path = Path(str(anchors["confirmation_receipt"]["path"]))
    receipt = _confirmation_receipt(receipt_path, profile)
    root = Path(str(profile["output_root"]))
    snapshot = Path(str(receipt["component_snapshot"]["path"]))
    manifests: dict[str, dict[str, str]] = {MODEL: {}}
    comparators: dict[str, str] = {}
    selected_models: dict[str, str] = {}
    starts_total = 0
    tasks_total = 0
    for outer in LADDERS:
        selected = str(inner["outer_ladders"][outer]["selection"]["selected_model"])
        if selected not in MODEL_ORDER:
            raise M6NestedError(f"inner selection for outer {outer} is unknown")
        selected_models[outer] = selected
        membership_id = f"outer_{outer}"
        bundle = _historical_bundle(profile, membership_id)
        comparators[outer] = str(bundle["comparator_path"])
        anchor = _anchor_result(anchors, membership_id)
        starts = composition_starts(MODEL, anchor,
            namespace=f"m6-nested:outer:{outer}")
        manifest = build_manifest(
            output_root=root, fit_rows_path=snapshot,
            fit_rows_content_sha256=str(receipt["source_input_sha256"]),
            phase=f"m6-nested-outer-{outer}", model=MODEL, fold_id=membership_id,
            objective=bundle["objective"], delta=bundle["delta"], bounds=initial_bounds(MODEL),
            parent_results={"anchor_m2_kn": result_path(load_manifest(
                    Path(str(anchors["manifests"]["M2-KN"][membership_id])))),
                "historical_m2_comparator": bundle["comparator_result_path"],
                "scale_m0_ols": bundle["scale_result_path"]},
            selection_report=inner_report_path, membership=bundle["membership"],
            explicit_starts=starts,
            regularization=_regularization(FIXED_LAMBDA,
                m2_reference_objective=bundle["m2_reference_objective"]),
            review_only=True, action="m6_nested_outer", **_manifest_kwargs(profile),
        )
        manifest = _bind_campaign(manifest, receipt_path=receipt_path, receipt=receipt, role="outer")
        starts_total += len(starts)
        tasks_total += len(manifest["tasks"])
        if not dry_run:
            manifests[MODEL][outer] = str(write_manifest(manifest))
    expected = {"manifests": 4, "starts": 864, "tasks": 432}
    if {"manifests": 4, "starts": starts_total, "tasks": tasks_total} != expected:
        raise M6NestedError("M6 outer workload changed")
    result = {**expected, "written": not dry_run, "submitted": False,
        "selected_models": selected_models, "manifests": manifests}
    if not dry_run:
        index_path = _write_index(root, "outer", {
            "output_root": str(root), "profile": receipt["profile"],
            "confirmation_receipt": anchors["confirmation_receipt"],
            "anchor_index": {"path": str(anchor_index_path.resolve()),
                "file_sha256": sha256_file(anchor_index_path),
                "index_sha256": anchors["index_sha256"]},
            "inner_report": {"path": str(inner_report_path.resolve()),
                "file_sha256": sha256_file(inner_report_path), "report_sha256": inner["report_sha256"]},
            "fixed_candidate": {"model": MODEL, "lambda": FIXED_LAMBDA},
            "selected_models": selected_models, "manifests": manifests,
            "comparator_manifests": comparators, "expected": expected,
        })
        result["index_path"] = str(index_path)
    return result
