"""Winner-only nested internal validation for frozen M6 at ridge lambda 0.01.

The M5/M6 screen was designed after the three primary folds had been
inspected.  This facade therefore remains permanently review-only.  It reuses
the established whole-ladder memberships, M0 scale decisions, and M2
comparators, but refits exact-membership M2-KN anchors before fitting M6.  No
outer score is read until the corresponding inner selection and outer refit
have been sealed.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import m5_m6 as m5_m6_module
from .campaign import _records
from .data import load_fit_rows_snapshot, sha256_file
from .execution import (
    bind_membership,
    build_manifest,
    load_manifest,
    read_json,
    reduce,
    render_slurm,
    result_path,
    write_json_once,
    write_manifest,
    write_text_once,
)
from .fit import (
    OBJECTIVE_RELATIVE_TOLERANCE,
    PREDICTION_ABSOLUTE_TOLERANCE,
    OuterBound,
    SharedParameters,
    StartPoint,
    effective_exponents,
    equivalence_check,
    initial_bounds,
    start_count,
)
from .interaction import (
    RECEIPT_SCHEMA,
    RESULT_SCHEMA,
    _reduced_exploratory,
    _seal,
    _sealed,
)
from .interaction_nested import (
    BOOTSTRAP_SEED,
    INNER_AXES,
    INNER_REPORT_SCHEMA as HISTORICAL_INNER_REPORT_SCHEMA,
    LADDERS,
    OUTER_AUDIT_SCHEMA as HISTORICAL_OUTER_AUDIT_SCHEMA,
    _anchored_starts,
    _paired_outer_comparison,
    _scale_objective,
)
from .m5_m6 import (
    AUDIT_SCHEMA as SCREEN_AUDIT_SCHEMA,
    COMPONENT_SCHEMA,
    INDEX_SCHEMA as SCREEN_INDEX_SCHEMA,
    REPORT_SCHEMA as SCREEN_REPORT_SCHEMA,
    M6_SEEDS,
    _metric,
    _record_prediction,
    _regularization,
    _shared_prediction_jacobian_rank,
    composition_starts,
)
from .m6_composition import (
    component_content_sha256,
    composition_exposure_components,
    composition_sets_sha256,
    language_metadata_sha256,
    load_language_metadata,
)
from .selection import PAIRED_BOOTSTRAP_REPLICATES, select_model_paired_one_standard_error

PROFILE_SCHEMA = "stage1_m6_nested_profile/v1"
CONFIRMATION_RECEIPT_SCHEMA = "stage1_m6_nested_receipt/v1"
INDEX_SCHEMA = "stage1_m6_nested_index/v1"
AUDIT_INDEX_SCHEMA = "stage1_m6_nested_audit_index/v1"
AUDIT_SCHEMA = "stage1_m6_nested_audit/v1"
INNER_REPORT_SCHEMA = "stage1_m6_nested_inner_report/v1"
FINAL_REPORT_SCHEMA = "stage1_m6_nested_report/v1"

MODEL = "M6"
FIXED_LAMBDA = 0.01
MODEL_ORDER = ("M2", MODEL)
ANCHOR_COUNT = 8
CHUNK_SIZE = 2
M1_CHUNK_SIZE = 12
MINIMUM_EQUIVALENT_BASIN_STARTS = 3
METHOD_LABEL = (
    "post-selection, winner-only nested internal validation on the same 64 trajectories, "
    "with outer-ladder scores isolated from inner M2-versus-M6 selection"
)

INNER_MEMBERSHIPS = tuple(
    f"outer_{outer}__{axis}" for outer in LADDERS for axis in INNER_AXES
)
OUTER_MEMBERSHIPS = tuple(f"outer_{outer}" for outer in LADDERS)
ALL_MEMBERSHIPS = (*INNER_MEMBERSHIPS, *OUTER_MEMBERSHIPS)


class M6NestedError(RuntimeError):
    """Raised when the frozen M6 nested campaign loses identity."""


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[5]


def _resolve_path(value: object) -> Path:
    path = Path(str(value))
    return path.resolve() if path.is_absolute() else (_repository_root() / path).resolve()


def _binding(value: object, *, name: str) -> dict[str, str]:
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256"}:
        raise M6NestedError(f"profile input {name} must contain path and sha256")
    path = _resolve_path(value["path"])
    expected = str(value["sha256"])
    if not path.is_file() or sha256_file(path) != expected:
        raise M6NestedError(f"profile input {name} is missing or changed: {path}")
    return {"path": str(path), "file_sha256": expected}


def load_profile(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise M6NestedError(f"cannot read profile {path}: {error}") from error
    required = {
        "schema_version", "output_root", "mode", "chunk_size", "m1_chunk_size",
        "blas_threads", "memory", "time_limit", "array_concurrency", "partition",
        "account", "reservation", "anchor_count", "fixed_model", "fixed_lambda",
        "m6_seeds", "inputs",
    }
    if not isinstance(value, dict) or set(value) != required \
            or value.get("schema_version") != PROFILE_SCHEMA:
        raise M6NestedError("M6 nested profile keys or schema changed")
    if value.get("mode") != "slurm_array" or int(value["chunk_size"]) != CHUNK_SIZE \
            or int(value["m1_chunk_size"]) != M1_CHUNK_SIZE \
            or int(value["blas_threads"]) != 1 or int(value["array_concurrency"]) < 1:
        raise M6NestedError("M6 nested execution contract changed")
    if int(value["anchor_count"]) != ANCHOR_COUNT or value["fixed_model"] != MODEL \
            or float(value["fixed_lambda"]) != FIXED_LAMBDA \
            or tuple(float(item) for item in value["m6_seeds"]) != M6_SEEDS:
        raise M6NestedError("M6 nested scientific contract changed")
    expected_inputs = {
        "component_receipt", "screen_index", "screen_audit", "screen_report",
        "nested_memberships", "nested_scale_index", "nested_inner_index",
        "nested_inner_report", "nested_outer_index", "nested_outer_audit",
    }
    inputs = value.get("inputs")
    if not isinstance(inputs, Mapping) or set(inputs) != expected_inputs:
        raise M6NestedError("M6 nested source inventory changed")
    return {
        **value,
        "output_root": str(_resolve_path(value["output_root"])),
        "inputs": {name: _binding(item, name=name) for name, item in inputs.items()},
        "profile_path": str(path.resolve()),
        "profile_file_sha256": sha256_file(path),
    }


def _screen_contract(profile: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    screen = _sealed(read_json(Path(str(profile["inputs"]["screen_index"]["path"]))),
        "index_sha256")
    audit = _sealed(read_json(Path(str(profile["inputs"]["screen_audit"]["path"]))),
        "audit_sha256")
    report = _sealed(read_json(Path(str(profile["inputs"]["screen_report"]["path"]))),
        "report_sha256")
    if screen.get("schema_version") != SCREEN_INDEX_SCHEMA or screen.get("stage") != "screen" \
            or screen.get("exploratory") is not True:
        raise M6NestedError("source M5/M6 screen index changed")
    if audit.get("schema_version") != SCREEN_AUDIT_SCHEMA or audit.get("status") != "complete" \
            or audit.get("screen_index_sha256") != screen["index_sha256"]:
        raise M6NestedError("source M5/M6 screen audit is incomplete or mismatched")
    if report.get("schema_version") != SCREEN_REPORT_SCHEMA or report.get("status") != "complete" \
            or report.get("screen_index_sha256") != screen["index_sha256"] \
            or report.get("audit_sha256") != audit["audit_sha256"] \
            or report.get("selected_candidate") != "M6@lambda=0.01" \
            or report.get("advance_nested_confirmation") is not True \
            or not report.get("candidate_gates", {}).get("M6@lambda=0.01", {}).get("passes"):
        raise M6NestedError("nested work requires the locked passing M6@lambda=0.01 report")
    items = [item for item in audit.get("items", [])
        if item.get("model") == MODEL and item.get("lambda_key") == "0.01"]
    if {str(item.get("fold")) for item in items} != {
            "largest_N_act", "E32", "K200_common_languages"} \
            or any(item.get("status") != "healthy" for item in items):
        raise M6NestedError("the selected M6 candidate lacks three healthy screen audits")
    return screen, audit, report


def _historical_index(profile: Mapping[str, Any], name: str, schema: str) -> Mapping[str, Any]:
    value = _sealed(read_json(Path(str(profile["inputs"][name]["path"]))), "index_sha256")
    if value.get("schema_version") != schema or value.get("exploratory") is not True:
        raise M6NestedError(f"historical {name} schema changed")
    return value


def _historical_health(profile: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Require healthy exact-fold M2 evidence before any comparator is reused."""
    inner_index = _historical_index(profile, "nested_inner_index",
        "stage1_m2_k_interaction_nested_inner_index/v1")
    outer_index = _historical_index(profile, "nested_outer_index",
        "stage1_m2_k_interaction_nested_outer_index/v1")
    inner = _sealed(read_json(Path(str(profile["inputs"]["nested_inner_report"]["path"]))),
        "report_sha256")
    outer = _sealed(read_json(Path(str(profile["inputs"]["nested_outer_audit"]["path"]))),
        "audit_sha256")
    if inner.get("schema_version") != HISTORICAL_INNER_REPORT_SCHEMA \
            or inner.get("status") != "complete" \
            or inner.get("inner_index_sha256") != inner_index["index_sha256"] \
            or set(inner.get("outer_ladders", {})) != set(LADDERS):
        raise M6NestedError("historical nested M2 inner health report is incomplete or mismatched")
    for ladder in LADDERS:
        report = inner["outer_ladders"][ladder]
        numerical = report.get("numerical", {}).get("M2", {})
        if report.get("outer_scores_accessed") is not False \
                or set(numerical) != set(INNER_AXES) \
                or any(numerical[axis].get("status") != "complete" for axis in INNER_AXES):
            raise M6NestedError(f"historical inner M2 health failed for outer ladder {ladder}")
    if outer.get("schema_version") != HISTORICAL_OUTER_AUDIT_SCHEMA \
            or outer.get("status") != "complete" \
            or outer.get("outer_index_sha256") != outer_index["index_sha256"]:
        raise M6NestedError("historical nested M2 outer audit is incomplete or mismatched")
    m2_items = {str(item.get("outer_ladder")): item for item in outer.get("items", [])
        if item.get("model") == "M2"}
    if set(m2_items) != set(LADDERS) \
            or any(item.get("status") != "complete" for item in m2_items.values()):
        raise M6NestedError("historical nested M2 outer audit lacks four healthy exact folds")
    return inner, outer


def _historical_input_sha(profile: Mapping[str, Any]) -> str:
    memberships = _sealed(read_json(Path(str(profile["inputs"]["nested_memberships"]["path"]))),
        "manifest_sha256")
    component = _sealed(read_json(Path(str(profile["inputs"]["component_receipt"]["path"]))),
        "receipt_sha256")
    membership_sha = memberships.get("input_sha256")
    if not isinstance(membership_sha, str) or not membership_sha \
            or component.get("source_input_sha256") != membership_sha:
        raise M6NestedError("historical memberships and composition snapshot use different fit rows")
    return membership_sha


def _component_parent(profile: Mapping[str, Any], *, rederive: bool) -> tuple[Mapping[str, Any], Any]:
    import pandas as pd

    receipt_path = Path(str(profile["inputs"]["component_receipt"]["path"]))
    receipt = _sealed(read_json(receipt_path), "receipt_sha256")
    if receipt.get("schema_version") != COMPONENT_SCHEMA or receipt.get("exploratory") is not True:
        raise M6NestedError("unknown historical M5/M6 component receipt")
    snapshot = receipt.get("snapshot", {})
    snapshot_path = Path(str(snapshot.get("path")))
    if not snapshot_path.is_file() or sha256_file(snapshot_path) != snapshot.get("file_sha256"):
        raise M6NestedError("historical M6 component snapshot is missing or changed")
    frozen = pd.read_parquet(snapshot_path)
    if component_content_sha256(frozen) != snapshot.get("component_content_sha256"):
        raise M6NestedError("historical M6 component content changed")
    if not rederive:
        return receipt, frozen

    sources = receipt.get("sources", {})
    source_receipt_path = Path(str(sources.get("input_receipt", {}).get("path")))
    metadata_path = Path(str(sources.get("language_metadata", {}).get("path")))
    for name, source_path in (("input receipt", source_receipt_path), ("language metadata", metadata_path)):
        expected = sources.get("input_receipt" if name == "input receipt" else "language_metadata", {}).get("file_sha256")
        if not source_path.is_file() or sha256_file(source_path) != expected:
            raise M6NestedError(f"historical component {name} changed")
    source_receipt = read_json(source_receipt_path)
    frame = load_fit_rows_snapshot(source_receipt)
    metadata = load_language_metadata(metadata_path, tuple(sorted(set(frame["language"].astype(str)))))
    components, sets = composition_exposure_components(frame, metadata)
    derived = frame.copy()
    for name in ("D_family", "D_script", "D_other"):
        derived[name] = components[name].to_numpy(dtype=np.float64)
    if component_content_sha256(derived) != snapshot.get("component_content_sha256") \
            or language_metadata_sha256(metadata) != receipt.get("language_metadata_sha256") \
            or composition_sets_sha256(sets) != receipt.get("composition_sets_sha256"):
        raise M6NestedError("current loss-blind derivation does not reproduce the sealed component snapshot")
    return receipt, frozen


def prepare(profile_path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Re-verify all parents and seal a non-mutating component-reuse receipt."""
    profile = load_profile(profile_path)
    screen, audit, report = _screen_contract(profile)
    component, frame = _component_parent(profile, rederive=True)
    memberships = _sealed(read_json(Path(str(profile["inputs"]["nested_memberships"]["path"]))),
        "manifest_sha256")
    scale = _historical_index(profile, "nested_scale_index",
        "stage1_m2_k_interaction_nested_scale_index/v1")
    inner = _historical_index(profile, "nested_inner_index",
        "stage1_m2_k_interaction_nested_inner_index/v1")
    outer = _historical_index(profile, "nested_outer_index",
        "stage1_m2_k_interaction_nested_outer_index/v1")
    historical_inner_report, historical_outer_audit = _historical_health(profile)
    historical_input_sha = _historical_input_sha(profile)
    if set(scale.get("manifests", {}).get("M0", {})) != set(ALL_MEMBERSHIPS) \
            or set(inner.get("manifests", {}).get("M2", {})) != set(INNER_MEMBERSHIPS) \
            or set(outer.get("manifests", {}).get("M2", {})) != set(LADDERS):
        raise M6NestedError("historical nested scale or M2 inventory is incomplete")
    if component.get("source_input_sha256") != memberships.get("input_sha256") \
            or historical_input_sha != memberships.get("input_sha256"):
        raise M6NestedError("composition and nested memberships use different fit rows")
    for membership_id in ALL_MEMBERSHIPS:
        _historical_bundle(profile, membership_id)
    result = {
        "written": not dry_run,
        "rows": int(len(frame)),
        "trajectories": int(frame["trajectory_id"].nunique()),
        "candidate": "M6@lambda=0.01",
        "nested_memberships": len(ALL_MEMBERSHIPS),
        "component_content_sha256": component["snapshot"]["component_content_sha256"],
    }
    if dry_run:
        return result
    runner = Path(__file__).resolve()
    helper = Path(m5_m6_module.__file__).resolve()
    builder = Path(composition_exposure_components.__code__.co_filename).resolve()
    payload = _seal({
        "schema_version": CONFIRMATION_RECEIPT_SCHEMA,
        "exploratory": True,
        "profile": {"path": profile["profile_path"], "file_sha256": profile["profile_file_sha256"]},
        "runner": {"path": str(runner), "file_sha256": sha256_file(runner)},
        "campaign_helper": {"path": str(helper), "file_sha256": sha256_file(helper)},
        "component_builder": {"path": str(builder), "file_sha256": sha256_file(builder)},
        "sources": profile["inputs"],
        "screen": {"index_sha256": screen["index_sha256"], "audit_sha256": audit["audit_sha256"],
            "report_sha256": report["report_sha256"], "selected_candidate": "M6@lambda=0.01"},
        "historical_component_receipt_sha256": component["receipt_sha256"],
        "component_snapshot": dict(component["snapshot"]),
        "source_input_sha256": component["source_input_sha256"],
        "nested_membership_manifest_sha256": memberships["manifest_sha256"],
        "historical_nested_indices": {"scale": scale["index_sha256"],
            "inner": inner["index_sha256"], "outer": outer["index_sha256"]},
        "historical_nested_health": {
            "inner_report_sha256": historical_inner_report["report_sha256"],
            "outer_audit_sha256": historical_outer_audit["audit_sha256"],
        },
        "fixed_candidate": {"model": MODEL, "lambda": FIXED_LAMBDA,
            "m6_seeds": list(M6_SEEDS), "outer_parameters": 14},
        "method_label": METHOD_LABEL,
        "claim_boundary": (
            "Post-selection same-data nested internal sensitivity only; no result from this "
            "campaign is prospective confirmation."),
    }, "receipt_sha256")
    path = Path(str(profile["output_root"])) / "input" / "confirmation_receipt.json"
    write_json_once(path, payload)
    return {**result, "receipt_path": str(path), "receipt_sha256": payload["receipt_sha256"]}


def _confirmation_receipt(path: Path, profile: Mapping[str, Any]) -> Mapping[str, Any]:
    receipt = _sealed(read_json(path), "receipt_sha256")
    historical_inner_report, historical_outer_audit = _historical_health(profile)
    historical_input_sha = _historical_input_sha(profile)
    if receipt.get("schema_version") != CONFIRMATION_RECEIPT_SCHEMA \
            or receipt.get("exploratory") is not True \
            or receipt.get("profile") != {"path": profile["profile_path"],
                "file_sha256": profile["profile_file_sha256"]} \
            or receipt.get("sources") != profile["inputs"] \
            or receipt.get("source_input_sha256") != historical_input_sha \
            or receipt.get("method_label") != METHOD_LABEL \
            or receipt.get("historical_nested_health") != {
                "inner_report_sha256": historical_inner_report["report_sha256"],
                "outer_audit_sha256": historical_outer_audit["audit_sha256"],
            } \
            or receipt.get("fixed_candidate") != {"model": MODEL, "lambda": FIXED_LAMBDA,
                "m6_seeds": list(M6_SEEDS), "outer_parameters": 14}:
        raise M6NestedError("M6 nested receipt belongs to another contract")
    expected_sources = {
        "runner": Path(__file__).resolve(),
        "campaign_helper": Path(m5_m6_module.__file__).resolve(),
        "component_builder": Path(composition_exposure_components.__code__.co_filename).resolve(),
    }
    for name, expected_path in expected_sources.items():
        binding = receipt.get(name, {})
        if Path(str(binding.get("path"))) != expected_path \
                or not expected_path.is_file() \
                or sha256_file(expected_path) != binding.get("file_sha256"):
            raise M6NestedError(f"M6 nested {name} source changed")
    snapshot = receipt.get("component_snapshot", {})
    path_value = Path(str(snapshot.get("path")))
    if not path_value.is_file() or sha256_file(path_value) != snapshot.get("file_sha256"):
        raise M6NestedError("M6 nested component snapshot changed")
    return receipt


def _manifest_kwargs(profile: Mapping[str, Any], *, chunk_size: int | None = None) -> dict[str, Any]:
    return {
        "chunk_size": int(profile["chunk_size"] if chunk_size is None else chunk_size),
        "blas_threads": int(profile["blas_threads"]),
        "partition": profile.get("partition"), "account": profile.get("account"),
        "reservation": profile.get("reservation"), "memory": str(profile["memory"]),
        "time_limit": str(profile["time_limit"]), "concurrency": int(profile["array_concurrency"]),
    }


def _bind_campaign(manifest: Mapping[str, Any], *, receipt_path: Path,
        receipt: Mapping[str, Any], role: str) -> dict[str, Any]:
    unsigned = dict(manifest)
    unsigned.pop("manifest_sha256", None)
    unsigned["m6_nested"] = {
        "schema_version": CONFIRMATION_RECEIPT_SCHEMA,
        "receipt_path": str(receipt_path.resolve()),
        "receipt_file_sha256": sha256_file(receipt_path),
        "receipt_sha256": receipt["receipt_sha256"],
        "fixed_model": MODEL, "fixed_lambda": FIXED_LAMBDA,
        "role": role, "review_only": True,
    }
    return _seal(unsigned, "manifest_sha256")


def _write_index(root: Path, stage: str, payload: Mapping[str, Any], *,
        schema: str = INDEX_SCHEMA) -> Path:
    value = _seal({"schema_version": schema, "stage": stage, "exploratory": True,
        **dict(payload)}, "index_sha256")
    path = root / "m6_nested" / f"{stage}-{value['index_sha256'][:12]}.json"
    write_json_once(path, value)
    return path


def _index(path: Path, *, schemas: Sequence[str] = (INDEX_SCHEMA, AUDIT_INDEX_SCHEMA)) -> Mapping[str, Any]:
    value = _sealed(read_json(path), "index_sha256")
    if value.get("schema_version") not in set(schemas) or value.get("exploratory") is not True:
        raise M6NestedError("unknown M6 nested index")
    return value


def _iter_manifests(index: Mapping[str, Any]) -> Iterable[tuple[str, str, Path]]:
    manifests = index.get("manifests", {})
    if not isinstance(manifests, Mapping):
        raise M6NestedError("index manifest inventory is malformed")
    for model, cells in manifests.items():
        if not isinstance(cells, Mapping):
            raise M6NestedError("index model inventory is malformed")
        for cell, path in cells.items():
            yield str(model), str(cell), Path(str(path))


def _historical_result(path: Path) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    manifest = load_manifest(path, require_current_provenance=False)
    return _reduced_exploratory(result_path(manifest))


def _historical_bundle(profile: Mapping[str, Any], membership_id: str) -> dict[str, Any]:
    if membership_id not in ALL_MEMBERSHIPS:
        raise M6NestedError(f"unknown nested membership: {membership_id}")
    membership_path = Path(str(profile["inputs"]["nested_memberships"]["path"]))
    membership = bind_membership(membership_path, kind="compute", membership_id=membership_id)
    scale_index = _historical_index(profile, "nested_scale_index",
        "stage1_m2_k_interaction_nested_scale_index/v1")
    comparator_index_name = "nested_inner_index" if "__" in membership_id else "nested_outer_index"
    comparator_schema = ("stage1_m2_k_interaction_nested_inner_index/v1"
        if "__" in membership_id else "stage1_m2_k_interaction_nested_outer_index/v1")
    comparator_index = _historical_index(profile, comparator_index_name, comparator_schema)
    scale_path = Path(str(scale_index["manifests"]["M0"][membership_id]))
    comparator_key = membership_id if "__" in membership_id else membership_id.removeprefix("outer_")
    comparator_path = Path(str(comparator_index["manifests"]["M2"][comparator_key]))
    scale_result, scale_manifest = _historical_result(scale_path)
    comparator_result, comparator_manifest = _historical_result(comparator_path)
    expected_input_sha = _historical_input_sha(profile)
    objective, delta = _scale_objective(scale_result, membership=membership, fold_id=membership_id)
    fit = comparator_manifest.get("fit", {})
    reference = float(comparator_result.get("selected", {}).get("objective", math.nan))
    if comparator_result.get("membership", {}).get("membership_sha256") != membership["membership_sha256"] \
            or fit.get("model") != "M2" or fit.get("fold_id") != membership_id \
            or fit.get("objective") != objective or fit.get("delta") != delta \
            or comparator_manifest.get("input", {}).get("fit_rows_content_sha256") \
                != scale_manifest.get("input", {}).get("fit_rows_content_sha256") \
            or scale_manifest.get("input", {}).get("fit_rows_content_sha256") \
                != expected_input_sha \
            or not math.isfinite(reference) or reference <= 0.0:
        raise M6NestedError(f"historical scale/M2 contract differs for {membership_id}")
    return {
        "membership": membership, "objective": objective, "delta": delta,
        "m2_reference_objective": reference,
        "scale_path": scale_path, "scale_result_path": result_path(scale_manifest),
        "comparator_path": comparator_path, "comparator_result_path": result_path(comparator_manifest),
        "comparator_result": comparator_result, "comparator_manifest": comparator_manifest,
    }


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


def _current_result(path: Path, index: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    manifest = load_manifest(path)
    result = _sealed(read_json(result_path(manifest)), "result_sha256")
    if result.get("schema_version") != RESULT_SCHEMA or result.get("review_only") is not True \
            or result.get("status") != "reduced" or not isinstance(result.get("selected"), Mapping):
        raise M6NestedError("campaign result is not a reduced exploratory fit")
    completion = _sealed(read_json(Path(str(result["receipt_path"]))), "receipt_sha256")
    if completion.get("schema_version") != RECEIPT_SCHEMA \
            or completion.get("manifest_sha256") != manifest["manifest_sha256"] \
            or result.get("receipt_sha256") != completion["receipt_sha256"] \
            or result.get("manifest_sha256") != manifest["manifest_sha256"] \
            or Path(str(result.get("manifest_path"))).resolve() != path.resolve() \
            or result.get("membership") != manifest.get("membership"):
        raise M6NestedError("campaign result, completion receipt, or manifest differs")
    binding = manifest.get("m6_nested", {})
    campaign = index.get("confirmation_receipt", {})
    receipt_path = Path(str(campaign.get("path")))
    if binding.get("review_only") is not True \
            or binding.get("receipt_sha256") != campaign.get("receipt_sha256") \
            or Path(str(binding.get("receipt_path"))) != receipt_path \
            or binding.get("receipt_file_sha256") != campaign.get("file_sha256") \
            or not receipt_path.is_file() \
            or sha256_file(receipt_path) != campaign.get("file_sha256"):
        raise M6NestedError("campaign result lost its M6 nested receipt binding")
    return result, manifest


def _anchor_result(index: Mapping[str, Any], membership_id: str) -> Mapping[str, Any]:
    if index.get("stage") != "anchors" or set(index.get("manifests", {}).get("M2-KN", {})) \
            != set(ALL_MEMBERSHIPS):
        raise M6NestedError("M6 fits require the complete exact-membership anchor index")
    result, manifest = _current_result(Path(str(index["manifests"]["M2-KN"][membership_id])), index)
    usable = [item for item in result.get("attempts", [])
        if item.get("success") and isinstance(item.get("coordinates"), list)]
    if manifest.get("fit", {}).get("model") != "M2-KN" or len(usable) < ANCHOR_COUNT:
        raise M6NestedError(f"{membership_id} lacks eight usable exact-membership M2-KN anchors")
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


def emit_slurm(index_path: Path) -> dict[str, Any]:
    index = _index(index_path)
    scripts: dict[str, str] = {}
    root = Path(str(index["output_root"]))
    for model, cell, manifest_path in _iter_manifests(index):
        manifest = load_manifest(manifest_path)
        script, _ = render_slurm(manifest_path, manifest)
        safe = cell.replace(":", "-").replace("__", "-")
        output = root / "slurm" / (
            f"m6-nested-{index['stage']}-{model}-{safe}-{manifest['manifest_sha256'][:12]}.sbatch")
        write_text_once(output, script)
        scripts[f"{model}/{cell}"] = str(output)
    return {"index_sha256": index["index_sha256"], "count": len(scripts),
        "scripts": scripts, "submitted": False}


def status(index_path: Path) -> dict[str, Any]:
    index = _index(index_path)
    rows = []
    for model, cell, manifest_path in _iter_manifests(index):
        manifest = load_manifest(manifest_path)
        stem = manifest["manifest_sha256"][:20]
        chunk_root = Path(str(index["output_root"])) / "chunks" / stem
        present = sum((chunk_root / f"task-{task['task_index']:06d}.json").exists()
            for task in manifest["tasks"])
        rows.append({"key": f"{model}/{cell}", "tasks": len(manifest["tasks"]),
            "chunks": present, "result": result_path(manifest).exists()})
    return {"stage": index["stage"], "complete": all(
        item["tasks"] == item["chunks"] for item in rows), "rows": rows}


def reduce_index(index_path: Path) -> dict[str, Any]:
    index = _index(index_path)
    paths: dict[str, dict[str, str]] = {}
    for model, cell, manifest_path in _iter_manifests(index):
        manifest = load_manifest(manifest_path)
        result = reduce(manifest)
        if result.get("status") != "reduced" or not isinstance(result.get("selected"), Mapping):
            raise M6NestedError(f"{model}/{cell} produced no selected fit")
        paths.setdefault(model, {})[cell] = str(result_path(manifest))
    return {"stage": index["stage"], "count": sum(len(value) for value in paths.values()),
        "results": paths}


def plan_audits(index_path: Path) -> dict[str, Any]:
    base_index = _index(index_path, schemas=(INDEX_SCHEMA,))
    if base_index.get("stage") not in {"inner", "outer", "m1-outer"}:
        raise M6NestedError("numerical audits apply only to M6/M1 candidate stages")
    root = Path(str(base_index["output_root"]))
    planned: dict[str, dict[str, str]] = {}
    starts_total = 0
    tasks_total = 0
    for model, cell, manifest_path in _iter_manifests(base_index):
        result, base = _current_result(manifest_path, base_index)
        usable = [item for item in result.get("attempts", [])
            if item.get("success") and isinstance(item.get("coordinates"), list)]
        usable.sort(key=lambda item: (float(item["objective"]), str(item["start_id"])))
        if len(usable) < MINIMUM_EQUIVALENT_BASIN_STARTS:
            raise M6NestedError(f"{model}/{cell} lacks three successful starts")
        parents = {str(item["kind"]): Path(str(item["path"])) for item in base.get("parents", [])}
        parents["grid"] = result_path(base)
        selection = base.get("selection_report")
        selection_path = None if not isinstance(selection, Mapping) else Path(str(selection["path"]))
        for action, starts in (
            ("basin", tuple(StartPoint(f"m6-nested:{cell}:basin:{number}", None,
                np.asarray(item["coordinates"], dtype=np.float64), "basin")
                for number, item in enumerate(usable[:MINIMUM_EQUIVALENT_BASIN_STARTS]))),
            ("direct", (StartPoint(f"m6-nested:{cell}:direct", None,
                np.asarray(result["selected"]["coordinates"], dtype=np.float64), "direct"),)),
        ):
            manifest = build_manifest(
                output_root=root, fit_rows_path=Path(str(base["input"]["fit_rows_path"])),
                fit_rows_content_sha256=str(base["input"]["fit_rows_content_sha256"]),
                phase=f"{base['phase']}-{action}", model=model,
                fold_id=str(base["fit"]["fold_id"]), objective=str(base["fit"]["objective"]),
                delta=base["fit"]["delta"],
                bounds=tuple(OuterBound(**item) for item in base["fit"]["bounds"]),
                parent_results=parents, selection_report=selection_path,
                membership=base["membership"], explicit_starts=starts,
                regularization=base["fit"].get("regularization"), review_only=True,
                action=action, chunk_size=CHUNK_SIZE,
                blas_threads=int(base["execution"]["blas_threads"]),
                partition=base["execution"].get("partition"), account=base["execution"].get("account"),
                reservation=base["execution"].get("reservation"), memory=str(base["execution"]["memory"]),
                time_limit=str(base["execution"]["time_limit"]),
                concurrency=int(base["execution"]["concurrency"]),
            )
            unsigned = dict(manifest)
            unsigned.pop("manifest_sha256", None)
            unsigned["m6_nested"] = dict(base["m6_nested"])
            manifest = _seal(unsigned, "manifest_sha256")
            planned.setdefault(model, {})[f"{cell}:{action}"] = str(write_manifest(manifest))
            starts_total += len(starts)
            tasks_total += len(manifest["tasks"])
    cells = sum(len(value) for value in base_index.get("manifests", {}).values())
    expected = {"manifests": cells * 2, "starts": cells * 4, "tasks": cells * 3}
    if {"manifests": cells * 2, "starts": starts_total, "tasks": tasks_total} != expected:
        raise M6NestedError("M6 nested audit workload changed")
    path = _write_index(root, f"{base_index['stage']}-audit", {
        "output_root": str(root), "profile": base_index["profile"],
        "confirmation_receipt": base_index["confirmation_receipt"],
        "base_index": {"path": str(index_path.resolve()), "index_sha256": base_index["index_sha256"]},
        "manifests": planned, "expected": expected,
    }, schema=AUDIT_INDEX_SCHEMA)
    return {"index_path": str(path), **expected, "manifests": planned, "submitted": False}


def _audit_map(path: Path, base_index: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
    payload = _sealed(read_json(path), "audit_sha256")
    if payload.get("schema_version") != AUDIT_SCHEMA or payload.get("status") != "complete" \
            or payload.get("base_index_sha256") != base_index["index_sha256"]:
        raise M6NestedError("complete bound numerical audit is required")
    expected = {(model, cell) for model, cells in base_index["manifests"].items() for cell in cells}
    result = {(str(item["model"]), str(item["cell"])): item for item in payload.get("items", [])}
    if set(result) != expected or any(item.get("status") != "healthy" for item in result.values()):
        raise M6NestedError("numerical audit does not cover every candidate cell healthily")
    return result


def audit(index_path: Path, audit_index_path: Path) -> dict[str, Any]:
    base_index = _index(index_path, schemas=(INDEX_SCHEMA,))
    audits = _index(audit_index_path, schemas=(AUDIT_INDEX_SCHEMA,))
    if audits.get("base_index", {}).get("index_sha256") != base_index["index_sha256"]:
        raise M6NestedError("audit index belongs to another candidate stage")
    items = []
    for model, cell, manifest_path in _iter_manifests(base_index):
        result, base = _current_result(manifest_path, base_index)
        basin_path = Path(str(audits["manifests"][model][f"{cell}:basin"]))
        direct_path = Path(str(audits["manifests"][model][f"{cell}:direct"]))
        basin_result, basin_manifest = _current_result(basin_path, audits)
        direct_result, _ = _current_result(direct_path, audits)
        retained = result["selected"]
        retained_prediction = _record_prediction(retained, manifest=base)
        equivalent = 0
        for record in _records(basin_manifest):
            if not record.get("success") or not isinstance(record.get("objective"), (int, float)):
                continue
            check = equivalence_check(float(retained["objective"]), float(record["objective"]),
                retained_prediction, _record_prediction(record, manifest=basin_manifest),
                objective_tolerance=OBJECTIVE_RELATIVE_TOLERANCE,
                prediction_tolerance=PREDICTION_ABSOLUTE_TOLERANCE)
            equivalent += int(check.equivalent)
        direct = direct_result.get("selected", {}).get("direct_equivalence", {})
        contacts = list(retained.get("boundary_contacts", []))
        allowed = [item for item in contacts if model == MODEL
            and item.get("name") in {"eta_family", "eta_script", "gamma_other"}
            and item.get("side") == "lower"]
        rejected = [item for item in contacts if item not in allowed]
        parameters = SharedParameters(**retained["shared_parameters"])
        alpha, beta, _, _ = effective_exponents(parameters,
            np.asarray([1.0, 4.0, 16.0, 32.0])[:, None],
            np.asarray([1.0, 12.0, 50.0, 200.0])[None, :], model=model)
        rank = _shared_prediction_jacobian_rank(retained, manifest=base)
        healthy = equivalent >= MINIMUM_EQUIVALENT_BASIN_STARTS \
            and bool(direct.get("resolved")) and not rejected \
            and float(np.min(alpha)) > 0.0 and float(np.min(beta)) > 0.0 \
            and bool(rank["full_rank"])
        items.append({
            "model": model, "cell": cell, "status": "healthy" if healthy else "failed",
            "equivalent_basin_starts": equivalent, "direct_equivalence": direct,
            "allowed_nested_null_contacts": allowed, "rejected_boundary_contacts": rejected,
            "minimum_alpha": float(np.min(alpha)), "minimum_beta": float(np.min(beta)),
            "bound_scaled_shared_prediction_jacobian": rank,
            "base_result_sha256": result["result_sha256"],
            "basin_result_sha256": basin_result["result_sha256"],
            "direct_result_sha256": direct_result["result_sha256"],
        })
    status_value = "complete" if all(item["status"] == "healthy" for item in items) else "failed"
    payload = _seal({
        "schema_version": AUDIT_SCHEMA, "status": status_value, "exploratory": True,
        "base_index_sha256": base_index["index_sha256"],
        "audit_index_sha256": audits["index_sha256"], "items": items,
    }, "audit_sha256")
    path = Path(str(base_index["output_root"])) / "reports" / (
        f"{base_index['stage']}_numerical_audit-{base_index['index_sha256'][:12]}.json")
    write_json_once(path, payload)
    return {"path": str(path), **payload}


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


def _inner_report(path: Path, profile: Mapping[str, Any]) -> Mapping[str, Any]:
    value = _sealed(read_json(path), "report_sha256")
    if value.get("schema_version") != INNER_REPORT_SCHEMA or value.get("status") != "complete" \
            or value.get("profile") != {"path": profile["profile_path"],
                "file_sha256": profile["profile_file_sha256"]} \
            or value.get("fixed_candidate") != {"model": MODEL, "lambda": FIXED_LAMBDA}:
        raise M6NestedError("outer planning requires the bound complete inner report")
    binding = value.get("inner_index", {})
    index_path = Path(str(binding.get("path")))
    if not index_path.is_file() or sha256_file(index_path) != binding.get("file_sha256"):
        raise M6NestedError("inner report index binding changed")
    inner_index = _index(index_path, schemas=(INDEX_SCHEMA,))
    anchor_binding = value.get("anchor_index", {})
    anchor_path = Path(str(anchor_binding.get("path")))
    if inner_index.get("stage") != "inner" \
            or inner_index.get("index_sha256") != binding.get("index_sha256") \
            or value.get("confirmation_receipt") != inner_index.get("confirmation_receipt") \
            or anchor_binding != inner_index.get("anchor_index") \
            or not anchor_path.is_file() \
            or sha256_file(anchor_path) != anchor_binding.get("file_sha256"):
        raise M6NestedError("inner report index or receipt identity changed")
    anchors = _index(anchor_path, schemas=(INDEX_SCHEMA,))
    if anchors.get("stage") != "anchors" \
            or anchors.get("index_sha256") != anchor_binding.get("index_sha256") \
            or anchors.get("confirmation_receipt") != inner_index.get("confirmation_receipt"):
        raise M6NestedError("inner report anchor identity changed")
    audit_binding = value.get("numerical_audit", {})
    audit_path = Path(str(audit_binding.get("path")))
    if not audit_path.is_file() or sha256_file(audit_path) != audit_binding.get("file_sha256"):
        raise M6NestedError("inner report numerical-audit binding changed")
    audit_payload = _sealed(read_json(audit_path), "audit_sha256")
    if audit_payload.get("audit_sha256") != audit_binding.get("audit_sha256"):
        raise M6NestedError("inner report numerical-audit seal changed")
    _audit_map(audit_path, inner_index)
    return value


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


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("inspect", "prepare"):
        command = commands.add_parser(name)
        command.add_argument("--profile", type=Path, required=True)
        if name == "prepare":
            command.add_argument("--dry-run", action="store_true")
    anchors = commands.add_parser("plan-anchors")
    anchors.add_argument("--profile", type=Path, required=True)
    anchors.add_argument("--receipt", type=Path)
    anchors.add_argument("--dry-run", action="store_true")
    inner = commands.add_parser("plan-inner")
    inner.add_argument("--profile", type=Path, required=True)
    inner.add_argument("--anchor-index", type=Path, required=True)
    inner.add_argument("--dry-run", action="store_true")
    m1 = commands.add_parser("plan-m1-outer")
    m1.add_argument("--profile", type=Path, required=True)
    m1.add_argument("--receipt", type=Path)
    m1.add_argument("--dry-run", action="store_true")
    for name in ("emit-slurm", "status", "reduce-index"):
        command = commands.add_parser(name)
        command.add_argument("--index", type=Path, required=True)
    audits = commands.add_parser("plan-audits")
    audits.add_argument("--index", type=Path, required=True)
    audit_command = commands.add_parser("audit")
    audit_command.add_argument("--index", type=Path, required=True)
    audit_command.add_argument("--audit-index", type=Path, required=True)
    report = commands.add_parser("inner-report")
    report.add_argument("--index", type=Path, required=True)
    report.add_argument("--audit", type=Path, required=True)
    outer = commands.add_parser("plan-outer")
    outer.add_argument("--profile", type=Path, required=True)
    outer.add_argument("--anchor-index", type=Path, required=True)
    outer.add_argument("--inner-report", type=Path, required=True)
    outer.add_argument("--dry-run", action="store_true")
    final = commands.add_parser("final-report")
    final.add_argument("--index", type=Path, required=True)
    final.add_argument("--audit", type=Path, required=True)
    final.add_argument("--m1-index", type=Path, required=True)
    final.add_argument("--m1-audit", type=Path, required=True)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "inspect":
        result = prepare(args.profile, dry_run=True)
    elif args.command == "prepare":
        result = prepare(args.profile, dry_run=args.dry_run)
    elif args.command == "plan-anchors":
        result = plan_anchors(args.profile, receipt_path=args.receipt, dry_run=args.dry_run)
    elif args.command == "plan-inner":
        result = plan_inner(args.profile, args.anchor_index, dry_run=args.dry_run)
    elif args.command == "plan-m1-outer":
        result = plan_m1_outer(args.profile, receipt_path=args.receipt, dry_run=args.dry_run)
    elif args.command == "emit-slurm":
        result = emit_slurm(args.index)
    elif args.command == "status":
        result = status(args.index)
    elif args.command == "reduce-index":
        result = reduce_index(args.index)
    elif args.command == "plan-audits":
        result = plan_audits(args.index)
    elif args.command == "audit":
        result = audit(args.index, args.audit_index)
    elif args.command == "inner-report":
        result = build_inner_report(args.index, args.audit)
    elif args.command == "plan-outer":
        result = plan_outer(args.profile, args.anchor_index, args.inner_report,
            dry_run=args.dry_run)
    else:
        result = build_final_report(args.index, args.audit,
            m1_index_path=args.m1_index, m1_audit_path=args.m1_audit)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
