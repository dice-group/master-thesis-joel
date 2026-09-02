"""Execution-state reduction and numerical audits for nested M6."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..campaign import _records
from ..execution import (
    build_manifest,
    load_manifest,
    reduce,
    render_slurm,
    result_path,
    write_json_once,
    write_manifest,
    write_text_once,
)
from ..fit import (
    OBJECTIVE_RELATIVE_TOLERANCE,
    PREDICTION_ABSOLUTE_TOLERANCE,
    OuterBound,
    SharedParameters,
    StartPoint,
    effective_exponents,
    equivalence_check,
)
from ..interaction import _seal
from ..m5_m6_workflow.analysis import (
    _record_prediction,
    _shared_prediction_jacobian_rank,
)
from .contracts import (
    AUDIT_INDEX_SCHEMA,
    AUDIT_SCHEMA,
    CHUNK_SIZE,
    INDEX_SCHEMA,
    MINIMUM_EQUIVALENT_BASIN_STARTS,
    MODEL,
    M6NestedError,
)
from .state import (
    _current_result,
    _index,
    _iter_manifests,
    _write_index,
)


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
