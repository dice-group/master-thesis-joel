"""Sealed index, result, audit, and inner-report state for nested M6."""

from __future__ import annotations

from pathlib import Path
from typing import (
    Any,
    Iterable,
    Mapping,
    Sequence,
)
from ..data import sha256_file
from ..execution import (
    load_manifest,
    read_json,
    result_path,
    write_json_once,
)
from ..interaction import (
    RECEIPT_SCHEMA,
    RESULT_SCHEMA,
    _seal,
    _sealed,
)
from .contracts import (
    ALL_MEMBERSHIPS,
    ANCHOR_COUNT,
    AUDIT_INDEX_SCHEMA,
    AUDIT_SCHEMA,
    FIXED_LAMBDA,
    INDEX_SCHEMA,
    INNER_REPORT_SCHEMA,
    MODEL,
    M6NestedError,
)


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
