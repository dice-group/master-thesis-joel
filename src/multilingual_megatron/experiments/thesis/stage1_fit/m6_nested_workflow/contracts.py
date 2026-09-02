"""Scientific contracts, historical lineage, and immutable inputs for nested M6."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..data import load_fit_rows_snapshot, sha256_file
from ..execution import (
    bind_membership,
    load_manifest,
    read_json,
    result_path,
    write_json_once,
)
from ..interaction import _reduced_exploratory, _seal, _sealed
from ..interaction_nested import (
    INNER_AXES,
    INNER_REPORT_SCHEMA as HISTORICAL_INNER_REPORT_SCHEMA,
    LADDERS,
    OUTER_AUDIT_SCHEMA as HISTORICAL_OUTER_AUDIT_SCHEMA,
    _scale_objective,
)
from ..m5_m6_workflow.contracts import (
    AUDIT_SCHEMA as SCREEN_AUDIT_SCHEMA,
    COMPONENT_SCHEMA,
    INDEX_SCHEMA as SCREEN_INDEX_SCHEMA,
    REPORT_SCHEMA as SCREEN_REPORT_SCHEMA,
    M6_SEEDS,
    _runner_source_binding as m5_m6_source_binding,
)
from ..m6_composition import (
    component_content_sha256,
    composition_exposure_components,
    composition_sets_sha256,
    language_metadata_sha256,
    load_language_metadata,
)
from ..workflow_source import bind_source_bundle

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
    return Path(__file__).resolve().parents[6]


def _runner_source_binding() -> dict[str, str]:
    from .. import m6_nested as facade

    entrypoint = Path(str(facade.__file__)).resolve()
    return bind_source_bundle(
        entrypoint=entrypoint,
        source_root=entrypoint.parent,
        expected_sources=facade.SOURCE_BUNDLE,
        error_type=M6NestedError,
    )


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
    builder = Path(composition_exposure_components.__code__.co_filename).resolve()
    payload = _seal({
        "schema_version": CONFIRMATION_RECEIPT_SCHEMA,
        "exploratory": True,
        "profile": {"path": profile["profile_path"], "file_sha256": profile["profile_file_sha256"]},
        "runner": _runner_source_binding(),
        "campaign_helper": m5_m6_source_binding(),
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
    builder_path = Path(composition_exposure_components.__code__.co_filename).resolve()
    expected_sources = {
        "runner": _runner_source_binding(),
        "campaign_helper": m5_m6_source_binding(),
        "component_builder": {
            "path": str(builder_path), "file_sha256": sha256_file(builder_path)},
    }
    for name, expected_binding in expected_sources.items():
        if receipt.get(name) != expected_binding:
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
