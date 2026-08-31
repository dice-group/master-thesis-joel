"""Continuous CPU fits and nested internal validation for exploratory M3/M4.

M3 and M4 extend the registered M2 law only through a loss-blind effective
exposure coordinate.  This runner freezes the exposure components, starts all
new fits from audited M2 basins, and reuses the established whole-trajectory
primary and nested memberships.  All outputs are permanently review-only and
the CLI can emit, but never submit, Slurm scripts.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .atlas_exposure import exposure_components
from .campaign import _record_prediction, _records, scientific_result
from .data import (
    FIT_ROW_COLUMNS,
    FitRow,
    canonical_json_sha256,
    fit_rows_content_sha256,
    load_fit_rows_snapshot,
    sha256_file,
)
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
    ATLAS_TRANSFER_TAU_EXPANDED_MAXIMUM,
    ATLAS_TRANSFER_TAU_SCALE,
    EXPLORATORY_EXPOSURE_MODELS,
    OBJECTIVE_RELATIVE_TOLERANCE,
    PREDICTION_ABSOLUTE_TOLERANCE,
    BoundaryContact,
    OuterBound,
    SharedParameters,
    StartPoint,
    d16_adaptive_starts,
    effective_exponents,
    effective_exposure_data,
    equivalence_check,
    expand_contacted_bounds,
    initial_bounds,
    outer_parameter_names,
    predict,
)
from .interaction import (
    PRIMARY_FOLDS,
    _official_m2_paths,
    _official_report,
    _reduced_exploratory,
    _retained_m2_anchors,
    _seal,
    _sealed,
)
from .interaction_nested import (
    AXIS_TO_PRIMARY,
    BOOTSTRAP_SEED,
    INNER_AXES,
    LADDERS,
    _paired_outer_comparison,
    _scale_objective,
)
from .selection import (
    PAIRED_BOOTSTRAP_REPLICATES,
    select_model_paired_one_standard_error,
    trajectory_balanced_r2,
    trajectory_balanced_rmse,
    trajectory_mean_squared_errors,
)

PROFILE_SCHEMA = "stage1_m3_m4_continuous_profile/v1"
COMPONENT_SCHEMA = "stage1_m3_m4_continuous_components/v1"
INDEX_SCHEMA = "stage1_m3_m4_continuous_index/v1"
AUDIT_INDEX_SCHEMA = "stage1_m3_m4_continuous_audit_index/v1"
AUDIT_SCHEMA = "stage1_m3_m4_continuous_audit/v1"
PRIMARY_REPORT_SCHEMA = "stage1_m3_m4_continuous_primary_report/v1"
INNER_REPORT_SCHEMA = "stage1_m3_m4_continuous_inner_report/v1"
FINAL_REPORT_SCHEMA = "stage1_m3_m4_continuous_nested_report/v1"

MODELS = EXPLORATORY_EXPOSURE_MODELS
MODEL_ORDER = ("M2", "M3", "M4")
ANCHOR_COUNT = 8
TAU_SEEDS = (0.0, 0.003, 0.03)
ADAPTIVE_TARGETS = (128, 512)
MINIMUM_EQUIVALENT_BASIN_STARTS = 3


class ContinuousTransferError(RuntimeError):
    """Raised when a continuous exposure campaign loses identity or validity."""


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[5]


def _resolve_path(value: object) -> Path:
    path = Path(str(value))
    return path.resolve() if path.is_absolute() else (_repository_root() / path).resolve()


def _binding(value: object, *, name: str) -> dict[str, str]:
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256"}:
        raise ContinuousTransferError(f"profile input {name} must contain path and sha256")
    path = _resolve_path(value["path"])
    expected = str(value["sha256"])
    if not path.is_file() or sha256_file(path) != expected:
        raise ContinuousTransferError(f"profile input {name} is missing or changed: {path}")
    return {"path": str(path), "file_sha256": expected}


def load_profile(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContinuousTransferError(f"cannot read profile {path}: {error}") from error
    required = {
        "schema_version", "output_root", "mode", "chunk_size", "blas_threads",
        "memory", "time_limit", "array_concurrency", "partition", "account",
        "reservation", "anchor_count", "tau_seeds", "adaptive_start_targets", "inputs",
    }
    if not isinstance(value, dict) or set(value) != required or value.get("schema_version") != PROFILE_SCHEMA:
        raise ContinuousTransferError("continuous profile keys or schema changed")
    if value.get("mode") != "slurm_array" or int(value["chunk_size"]) < 1 \
            or int(value["blas_threads"]) != 1 or int(value["array_concurrency"]) < 1:
        raise ContinuousTransferError("continuous profile requires CPU Slurm arrays and one BLAS thread")
    if int(value["anchor_count"]) != ANCHOR_COUNT \
            or tuple(float(item) for item in value["tau_seeds"]) != TAU_SEEDS \
            or tuple(int(item) for item in value["adaptive_start_targets"]) != ADAPTIVE_TARGETS:
        raise ContinuousTransferError("continuous start protocol changed")
    expected_inputs = {
        "input_receipt", "holdouts", "candidate_report", "interaction_screen",
        "interaction_nested", "nested_memberships", "nested_scale_index",
        "nested_inner_index", "nested_outer_index",
    }
    inputs = value.get("inputs")
    if not isinstance(inputs, Mapping) or set(inputs) != expected_inputs:
        raise ContinuousTransferError("continuous source inventory changed")
    return {
        **value,
        "output_root": str(_resolve_path(value["output_root"])),
        "inputs": {name: _binding(item, name=name) for name, item in inputs.items()},
        "profile_path": str(path.resolve()),
        "profile_file_sha256": sha256_file(path),
    }


def _fit_rows(frame: Any) -> tuple[FitRow, ...]:
    return tuple(FitRow(
        trajectory_id=str(item.trajectory_id), readout_id=str(item.readout_id),
        language=str(item.language), N_act=float(item.N_act),
        N_act_nonembedding=float(item.N_act_nonembedding), E=int(item.E), K=int(item.K),
        D_total=float(item.D_total), D_t=float(item.D_t), adjusted_loss=float(item.adjusted_loss),
        raw_nll=float(item.raw_nll), validation_token_count=int(item.validation_token_count),
        unigram_nll=float(item.unigram_nll), ladder=str(item.ladder), model_seed=int(item.model_seed),
    ) for item in frame[list(FIT_ROW_COLUMNS)].itertuples(index=False))


def _component_content_sha256(frame: Any) -> str:
    columns = ("trajectory_id", "readout_id", "language", "D_t", "D_transfer", "D_other", "D_total")
    records = [[str(row[0]), str(row[1]), str(row[2]), *(float(value) for value in row[3:])]
        for row in frame[list(columns)].itertuples(index=False, name=None)]
    return canonical_json_sha256({"columns": list(columns), "rows": records})


def _write_component_parquet(path: Path, frame: Any, *, component_sha256: str) -> str:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = pd.read_parquet(path)
        if _component_content_sha256(existing) != component_sha256:
            raise ContinuousTransferError(f"refusing to replace a different component snapshot: {path}")
        return sha256_file(path)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(descriptor)
    temporary = Path(name)
    try:
        frame.to_parquet(temporary, index=False, engine="pyarrow", compression="zstd")
        try:
            os.link(temporary, path)
        except FileExistsError:
            existing = pd.read_parquet(path)
            if _component_content_sha256(existing) != component_sha256:
                raise ContinuousTransferError(f"immutable component snapshot collision: {path}")
        return sha256_file(path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_sources(profile: Mapping[str, Any]) -> tuple[Mapping[str, Any], Any]:
    receipt = read_json(Path(str(profile["inputs"]["input_receipt"]["path"])))
    frame = load_fit_rows_snapshot(receipt)
    input_sha256 = str(receipt.get("fit_rows_content_sha256"))
    if fit_rows_content_sha256(_fit_rows(frame)) != input_sha256:
        raise ContinuousTransferError("source fit rows differ from their receipt")
    holdouts = _sealed(read_json(Path(str(profile["inputs"]["holdouts"]["path"]))), "manifest_sha256")
    official = _official_report(Path(str(profile["inputs"]["candidate_report"]["path"])))
    if holdouts.get("input_sha256") != input_sha256 or official.get("input_sha256") != input_sha256:
        raise ContinuousTransferError("receipt, holdouts, and official report disagree")
    nested = _sealed(read_json(Path(str(profile["inputs"]["interaction_nested"]["path"]))), "report_sha256")
    if nested.get("schema_version") != "stage1_m2_k_interaction_nested_report/v1" \
            or nested.get("decision") != "retain_registered_m2":
        raise ContinuousTransferError("M3/M4 requires the completed nested interaction decision")
    return {"receipt": receipt, "holdouts": holdouts, "official": official}, frame


def prepare(profile_path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Freeze one loss-blind component table without altering registered D_t."""
    profile = load_profile(profile_path)
    sources, frame = _validate_sources(profile)
    components, transfer_sets = exposure_components(frame)
    derived = frame.copy()
    derived["D_transfer"] = components["D_transfer"].to_numpy(dtype=np.float64)
    derived["D_other"] = components["D_other"].to_numpy(dtype=np.float64)
    reconstructed = derived["D_t"].to_numpy(dtype=np.float64) \
        + derived["D_transfer"].to_numpy(dtype=np.float64) \
        + derived["D_other"].to_numpy(dtype=np.float64)
    if not np.allclose(reconstructed, derived["D_total"].to_numpy(dtype=np.float64), rtol=1e-12, atol=1e-6):
        raise ContinuousTransferError("component snapshot does not reconstruct D_total")
    component_sha256 = _component_content_sha256(derived)
    output_root = Path(str(profile["output_root"]))
    snapshot_path = output_root / "input" / "atlas_transfer_components.parquet"
    result = {
        "written": not dry_run, "rows": int(len(derived)),
        "trajectories": int(derived["trajectory_id"].nunique()),
        "readouts": int(derived["readout_id"].nunique()),
        "languages": int(derived["language"].nunique()),
        "component_content_sha256": component_sha256,
        "source_input_sha256": sources["receipt"]["fit_rows_content_sha256"],
    }
    if dry_run:
        return result
    file_sha256 = _write_component_parquet(snapshot_path, derived, component_sha256=component_sha256)
    transfer_payload = {key: list(value) for key, value in sorted(transfer_sets.items())}
    component_builder_path = Path(exposure_components.__code__.co_filename).resolve()
    receipt = _seal({
        "schema_version": COMPONENT_SCHEMA,
        "exploratory": True,
        "profile": {"path": profile["profile_path"], "file_sha256": profile["profile_file_sha256"]},
        "runner": {"path": str(Path(__file__).resolve()), "file_sha256": sha256_file(Path(__file__))},
        "component_builder": {"path": str(component_builder_path),
            "file_sha256": sha256_file(component_builder_path)},
        "sources": profile["inputs"],
        "source_input_sha256": sources["receipt"]["fit_rows_content_sha256"],
        "snapshot": {"path": str(snapshot_path.resolve()), "file_sha256": file_sha256,
            "component_content_sha256": component_sha256},
        "definition": {
            "M3": "D_eff=D_t+tau_other*(D_transfer+D_other)",
            "M4": "D_eff=D_t+tau_transfer*D_transfer+tau_other*D_other",
            "transfer_count": 3,
            "transfer_ranking": "loss-blind mean normalized source exposure over target-observed K levels",
            "tau_scale": ATLAS_TRANSFER_TAU_SCALE,
            "tau_initial_interval": [0.0, ATLAS_TRANSFER_TAU_SCALE],
            "tau_single_expanded_maximum": ATLAS_TRANSFER_TAU_EXPANDED_MAXIMUM,
        },
        "transfer_sets": transfer_payload,
        "transfer_sets_sha256": canonical_json_sha256(transfer_payload),
        "counts": {key: result[key] for key in ("rows", "trajectories", "readouts", "languages")},
        "claim_boundary": "Same-data model development and leakage-controlled internal validation only.",
    }, "receipt_sha256")
    receipt_path = output_root / "continuous" / "component_receipt.json"
    write_json_once(receipt_path, receipt)
    return {**result, "receipt_path": str(receipt_path), "receipt_sha256": receipt["receipt_sha256"]}


def _component_receipt(path: Path, profile: Mapping[str, Any]) -> Mapping[str, Any]:
    receipt = _sealed(read_json(path), "receipt_sha256")
    if receipt.get("schema_version") != COMPONENT_SCHEMA or receipt.get("exploratory") is not True:
        raise ContinuousTransferError("unknown continuous component receipt")
    if receipt.get("profile") != {"path": profile["profile_path"], "file_sha256": profile["profile_file_sha256"]} \
            or receipt.get("sources") != profile["inputs"]:
        raise ContinuousTransferError("component receipt belongs to a different profile")
    expected_sources = {
        "runner": Path(__file__).resolve(),
        "component_builder": Path(exposure_components.__code__.co_filename).resolve(),
    }
    for name, expected_path in expected_sources.items():
        source = receipt.get(name, {})
        source_path = Path(str(source.get("path")))
        if source_path != expected_path or not source_path.is_file() \
                or sha256_file(source_path) != source.get("file_sha256"):
            raise ContinuousTransferError(f"component receipt {name} source changed")
    snapshot = receipt.get("snapshot", {})
    path_value = Path(str(snapshot.get("path")))
    if not path_value.is_file() or sha256_file(path_value) != snapshot.get("file_sha256"):
        raise ContinuousTransferError("component snapshot is missing or changed")
    return receipt


def exposure_starts(model: str, anchor_result: Mapping[str, Any], *, namespace: str) -> tuple[StartPoint, ...]:
    """Build the frozen 24/72-start M2-basin design."""
    if model not in MODELS:
        raise ContinuousTransferError(f"unknown continuous exposure model: {model}")
    anchors = _retained_m2_anchors(anchor_result, count=ANCHOR_COUNT)
    tau_u = tuple(value / ATLAS_TRANSFER_TAU_SCALE for value in TAU_SEEDS)
    starts: list[StartPoint] = []
    for anchor_index, anchor in enumerate(anchors):
        if model == "M3":
            for other_index, other in enumerate(tau_u):
                starts.append(StartPoint(f"{namespace}:a{anchor_index}:o{other_index}", None,
                    np.r_[anchor, other].astype(np.float64), "atlas_transfer_continuous"))
        else:
            for transfer_index, transfer in enumerate(tau_u):
                for other_index, other in enumerate(tau_u):
                    starts.append(StartPoint(
                        f"{namespace}:a{anchor_index}:t{transfer_index}-o{other_index}", None,
                        np.r_[anchor, transfer, other].astype(np.float64), "atlas_transfer_continuous"))
    expected = 24 if model == "M3" else 72
    if len(starts) != expected or len({item.start_id for item in starts}) != expected:
        raise ContinuousTransferError("continuous start construction changed")
    return tuple(starts)


def _bind_continuous(manifest: Mapping[str, Any], *, receipt_path: Path,
        receipt: Mapping[str, Any]) -> dict[str, Any]:
    unsigned = dict(manifest)
    unsigned.pop("manifest_sha256", None)
    unsigned["atlas_transfer_continuous"] = {
        "schema_version": COMPONENT_SCHEMA,
        "receipt_path": str(receipt_path.resolve()),
        "receipt_file_sha256": sha256_file(receipt_path),
        "receipt_sha256": receipt["receipt_sha256"],
        "component_content_sha256": receipt["snapshot"]["component_content_sha256"],
        "transfer_sets_sha256": receipt["transfer_sets_sha256"],
        "review_only": True,
    }
    return _seal(unsigned, "manifest_sha256")


def _manifest_kwargs(profile: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "blas_threads": int(profile["blas_threads"]), "partition": profile.get("partition"),
        "account": profile.get("account"), "reservation": profile.get("reservation"),
        "memory": str(profile["memory"]), "time_limit": str(profile["time_limit"]),
        "concurrency": int(profile["array_concurrency"]),
    }


def _write_index(output_root: Path, stage: str, payload: Mapping[str, Any], *, schema: str = INDEX_SCHEMA) -> Path:
    value = _seal({"schema_version": schema, "stage": stage, "exploratory": True, **dict(payload)}, "index_sha256")
    path = output_root / "continuous" / f"{stage}-{value['index_sha256'][:12]}.json"
    write_json_once(path, value)
    return path


def _index(path: Path, *, schema: str = INDEX_SCHEMA) -> Mapping[str, Any]:
    value = _sealed(read_json(path), "index_sha256")
    if value.get("schema_version") != schema or value.get("exploratory") is not True:
        raise ContinuousTransferError("unknown continuous campaign index")
    return value


def _any_index(path: Path) -> Mapping[str, Any]:
    value = _sealed(read_json(path), "index_sha256")
    if value.get("schema_version") not in {INDEX_SCHEMA, AUDIT_INDEX_SCHEMA} \
            or value.get("exploratory") is not True:
        raise ContinuousTransferError("unknown continuous campaign or audit index")
    return value


def _result_parent(result: Mapping[str, Any], kind: str) -> Path:
    paths = [Path(str(item["path"])) for item in result.get("parents", []) if item.get("kind") == kind]
    if len(paths) != 1:
        raise ContinuousTransferError(f"M2 anchor does not bind exactly one {kind} result")
    return paths[0]


def plan_primary(profile_path: Path, *, component_receipt_path: Path | None = None,
        dry_run: bool = False) -> dict[str, Any]:
    """Plan continuous M3/M4 fits on the three already-inspected primary folds."""
    profile = load_profile(profile_path)
    sources, _ = _validate_sources(profile)
    output_root = Path(str(profile["output_root"]))
    receipt_path = component_receipt_path or output_root / "continuous" / "component_receipt.json"
    receipt = _component_receipt(receipt_path, profile)
    holdouts_path = Path(str(profile["inputs"]["holdouts"]["path"]))
    candidate_path = Path(str(profile["inputs"]["candidate_report"]["path"]))
    anchor_paths = _official_m2_paths(sources["official"])
    manifests: dict[str, dict[str, str]] = {model: {} for model in MODELS}
    starts_total = 0
    tasks_total = 0
    for model in MODELS:
        for fold in PRIMARY_FOLDS:
            anchor_path = anchor_paths[fold]
            anchor = scientific_result(anchor_path)
            identity = anchor.get("fit_identity", {})
            membership = bind_membership(holdouts_path, kind="primary", membership_id=fold)
            starts = exposure_starts(model, anchor, namespace=f"atlas-continuous:primary:{fold}:{model}")
            manifest = build_manifest(
                output_root=output_root,
                fit_rows_path=Path(str(receipt["snapshot"]["path"])),
                fit_rows_content_sha256=str(receipt["source_input_sha256"]),
                phase=f"atlas-continuous-primary-{fold}-{model.lower()}", model=model, fold_id=fold,
                objective=str(identity["objective"]), delta=anchor.get("frozen_delta"),
                chunk_size=int(profile["chunk_size"]), bounds=initial_bounds(model),
                parent_results={"anchor_m2": anchor_path,
                    "scale_m0_ols": _result_parent(anchor, "scale_m0_ols")},
                selection_report=candidate_path, membership=membership, explicit_starts=starts,
                review_only=True, action="atlas_transfer_continuous_primary", **_manifest_kwargs(profile),
            )
            manifest = _bind_continuous(manifest, receipt_path=receipt_path, receipt=receipt)
            starts_total += len(starts)
            tasks_total += len(manifest["tasks"])
            if not dry_run:
                manifests[model][fold] = str(write_manifest(manifest))
    expected = {"starts": 3 * (24 + 72),
        "tasks": 3 * (math.ceil(24 / int(profile["chunk_size"])) + math.ceil(72 / int(profile["chunk_size"]))) }
    if {"starts": starts_total, "tasks": tasks_total} != expected:
        raise ContinuousTransferError("primary continuous workload changed")
    result = {**expected, "written": not dry_run, "submitted": False, "manifests": manifests}
    if not dry_run:
        path = _write_index(output_root, "primary", {
            "output_root": str(output_root),
            "profile": {"path": profile["profile_path"], "file_sha256": profile["profile_file_sha256"]},
            "component_receipt": {"path": str(receipt_path.resolve()),
                "file_sha256": sha256_file(receipt_path), "receipt_sha256": receipt["receipt_sha256"]},
            "official_candidate_report": profile["inputs"]["candidate_report"],
            "holdouts": profile["inputs"]["holdouts"],
            "model_order": list(MODEL_ORDER), "manifests": manifests, "expected": expected,
            "claim_boundary": "Retrospective development screen on already-inspected primary folds.",
        })
        result["index_path"] = str(path)
    return result


def _iter_manifest_items(index: Mapping[str, Any]) -> Iterable[tuple[str, str, Path]]:
    manifests = index.get("manifests", {})
    if not isinstance(manifests, Mapping):
        raise ContinuousTransferError("index manifest inventory is malformed")
    for model, items in manifests.items():
        if not isinstance(items, Mapping):
            raise ContinuousTransferError("index model inventory is malformed")
        for key, value in items.items():
            yield str(model), str(key), Path(str(value))


def emit_slurm(index_path: Path) -> dict[str, Any]:
    index = _any_index(index_path)
    scripts: dict[str, str] = {}
    root = Path(str(index["output_root"]))
    for model, key, manifest_path in _iter_manifest_items(index):
        manifest = load_manifest(manifest_path)
        script, _ = render_slurm(manifest_path, manifest)
        path = root / "slurm" / f"atlas-continuous-{index['stage']}-{model}-{key}-{manifest['manifest_sha256'][:12]}.sbatch"
        write_text_once(path, script)
        scripts[f"{model}/{key}"] = str(path)
    return {"index_sha256": index["index_sha256"], "count": len(scripts),
        "scripts": scripts, "submitted": False}


def status(index_path: Path) -> dict[str, Any]:
    index = _any_index(index_path)
    rows = []
    for model, key, manifest_path in _iter_manifest_items(index):
        manifest = load_manifest(manifest_path)
        stem = manifest["manifest_sha256"][:20]
        chunk_root = Path(str(index["output_root"])) / "chunks" / stem
        present = sum((chunk_root / f"task-{item['task_index']:06d}.json").exists()
            for item in manifest["tasks"])
        rows.append({"key": f"{model}/{key}", "tasks": len(manifest["tasks"]),
            "chunks": present, "result": result_path(manifest).exists()})
    return {"stage": index["stage"], "complete": all(item["chunks"] == item["tasks"] for item in rows),
        "rows": rows}


def reduce_index(index_path: Path) -> dict[str, Any]:
    index = _any_index(index_path)
    paths: dict[str, dict[str, str]] = {}
    failures = []
    for model, key, manifest_path in _iter_manifest_items(index):
        manifest = load_manifest(manifest_path)
        result = reduce(manifest)
        if result.get("status") != "reduced" or not isinstance(result.get("selected"), Mapping):
            if index.get("schema_version") != AUDIT_INDEX_SCHEMA:
                raise ContinuousTransferError(f"{model}/{key} produced no selected continuous fit")
            failures.append(f"{model}/{key}")
        paths.setdefault(model, {})[key] = str(result_path(manifest))
    return {"stage": index["stage"], "count": sum(len(items) for items in paths.values()),
        "failed_audit_manifests": failures, "results": paths}


def _continuous_result(manifest_path: Path, index: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    manifest = load_manifest(manifest_path)
    result, bound_manifest = _reduced_exploratory(result_path(manifest))
    binding = bound_manifest.get("atlas_transfer_continuous", {})
    receipt_binding = index.get("component_receipt", {})
    if binding.get("review_only") is not True \
            or binding.get("receipt_sha256") != receipt_binding.get("receipt_sha256"):
        raise ContinuousTransferError("continuous result lost its component binding")
    return result, bound_manifest


def _audit_result(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    """Load a reduced or failed audit result while preserving its seal."""
    result = _sealed(read_json(result_path(manifest)), "result_sha256")
    if result.get("schema_version") != "stage1_fit_reduced/v2" \
            or result.get("manifest_sha256") != manifest.get("manifest_sha256") \
            or result.get("review_only") is not True:
        raise ContinuousTransferError("audit result differs from its manifest")
    receipt = _sealed(read_json(Path(str(result.get("receipt_path")))), "receipt_sha256")
    if receipt.get("schema_version") != "stage1_fit_complete/v2" \
            or receipt.get("manifest_sha256") != manifest.get("manifest_sha256"):
        raise ContinuousTransferError("audit completion receipt differs")
    return result


def plan_audits(index_path: Path) -> dict[str, Any]:
    """Plan three-start basin and one-start direct checks for every active fit."""
    index = _index(index_path)
    root = Path(str(index["output_root"]))
    planned: dict[str, dict[str, str]] = {}
    starts_total = 0
    tasks_total = 0
    for model, key, manifest_path in _iter_manifest_items(index):
        base_result, base = _continuous_result(manifest_path, index)
        selected = base_result["selected"]
        usable = [item for item in base_result.get("attempts", [])
            if item.get("success") and isinstance(item.get("coordinates"), list)]
        usable.sort(key=lambda item: (float(item["objective"]), str(item["start_id"])))
        coordinates = [np.asarray(item["coordinates"], dtype=np.float64) for item in usable[:3]]
        while len(coordinates) < 3:
            coordinates.append(np.asarray(selected["coordinates"], dtype=np.float64).copy())
        parents = {str(item["kind"]): Path(str(item["path"])) for item in base.get("parents", [])}
        parents["grid"] = result_path(base)
        selection = base.get("selection_report")
        selection_path = None if not isinstance(selection, Mapping) else Path(str(selection["path"]))
        planned.setdefault(model, {})
        for action, starts in (
            ("basin", tuple(StartPoint(f"atlas-continuous-audit:{key}:{model}:basin:{number}", None,
                value, "basin") for number, value in enumerate(coordinates))),
            ("direct", (StartPoint(f"atlas-continuous-audit:{key}:{model}:direct", None,
                np.asarray(selected["coordinates"], dtype=np.float64), "direct"),)),
        ):
            manifest = build_manifest(
                output_root=root, fit_rows_path=Path(str(base["input"]["fit_rows_path"])),
                fit_rows_content_sha256=str(base["input"]["fit_rows_content_sha256"]),
                phase=f"{base['phase']}-{action}", model=model, fold_id=str(base["fit"]["fold_id"]),
                objective=str(base["fit"]["objective"]), delta=base["fit"]["delta"],
                chunk_size=int(base["execution"]["chunk_size"]),
                bounds=tuple(OuterBound(**item) for item in base["fit"]["bounds"]),
                parent_results=parents, selection_report=selection_path, membership=base["membership"],
                explicit_starts=starts, review_only=True, action=action,
                blas_threads=int(base["execution"]["blas_threads"]),
                partition=base["execution"].get("partition"), account=base["execution"].get("account"),
                reservation=base["execution"].get("reservation"), memory=str(base["execution"]["memory"]),
                time_limit=str(base["execution"]["time_limit"]),
                concurrency=int(base["execution"]["concurrency"]),
            )
            unsigned = dict(manifest)
            unsigned.pop("manifest_sha256", None)
            unsigned["atlas_transfer_continuous"] = dict(base["atlas_transfer_continuous"])
            manifest = _seal(unsigned, "manifest_sha256")
            planned[model][f"{key}:{action}"] = str(write_manifest(manifest))
            starts_total += len(starts)
            tasks_total += len(manifest["tasks"])
    path = _write_index(root, f"{index['stage']}-audit", {
        "output_root": str(root), "profile": index["profile"],
        "component_receipt": index["component_receipt"],
        "base_index": {"path": str(index_path.resolve()), "index_sha256": index["index_sha256"]},
        "manifests": planned, "expected": {"starts": starts_total, "tasks": tasks_total},
    }, schema=AUDIT_INDEX_SCHEMA)
    return {"index_path": str(path), "starts": starts_total, "tasks": tasks_total,
        "manifests": planned, "submitted": False}


def _allowed_boundary_contacts(selected: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    contacts = list(selected.get("boundary_contacts", []))
    allowed = [item for item in contacts
        if str(item.get("name", "")).startswith("tau_") and item.get("side") == "lower"]
    rejected = [item for item in contacts if item not in allowed]
    return allowed, rejected


def audit(index_path: Path, audit_index_path: Path) -> dict[str, Any]:
    index = _index(index_path)
    audits = _index(audit_index_path, schema=AUDIT_INDEX_SCHEMA)
    if audits.get("base_index", {}).get("index_sha256") != index["index_sha256"]:
        raise ContinuousTransferError("audit index belongs to a different fit index")
    items = []
    for model, key, manifest_path in _iter_manifest_items(index):
        base_result, base = _continuous_result(manifest_path, index)
        basin_path = Path(str(audits["manifests"][model][f"{key}:basin"]))
        direct_path = Path(str(audits["manifests"][model][f"{key}:direct"]))
        basin = load_manifest(basin_path)
        direct = load_manifest(direct_path)
        basin_result = _audit_result(basin)
        direct_result = _audit_result(direct)
        retained = base_result["selected"]
        retained_prediction = _record_prediction(retained, manifest=base)
        equivalent = 0
        for record in _records(basin):
            if not record.get("success") or not isinstance(record.get("objective"), (int, float)):
                continue
            comparison = equivalence_check(float(retained["objective"]), float(record["objective"]),
                retained_prediction, _record_prediction(record, manifest=basin),
                objective_tolerance=OBJECTIVE_RELATIVE_TOLERANCE,
                prediction_tolerance=PREDICTION_ABSOLUTE_TOLERANCE)
            equivalent += int(comparison.equivalent)
        direct_selected = direct_result.get("selected")
        direct_check = direct_selected.get("direct_equivalence", {}) \
            if isinstance(direct_selected, Mapping) else {"resolved": False, "reason": "no_selected_direct_fit"}
        successes = sum(bool(item.get("success")) for item in base_result.get("attempts", []))
        allowed, rejected = _allowed_boundary_contacts(retained)
        parameters = SharedParameters(**retained["shared_parameters"])
        alpha, beta, _, _ = effective_exponents(parameters,
            np.asarray([1.0, 4.0, 16.0, 32.0])[:, None],
            np.asarray([1.0, 12.0, 50.0, 200.0])[None, :], model=model)
        positive = float(np.min(alpha)) > 0.0 and float(np.min(beta)) > 0.0
        complete = successes >= MINIMUM_EQUIVALENT_BASIN_STARTS \
            and equivalent >= MINIMUM_EQUIVALENT_BASIN_STARTS \
            and bool(direct_check.get("resolved")) and not rejected and positive
        if complete:
            state = "complete"
        elif any(item.get("side") in {"lower", "upper"} for item in rejected):
            state = "needs_bound_expansion"
        else:
            state = "needs_more_starts"
        items.append({
            "model": model, "key": key, "status": state,
            "requested_starts": int(base["fit"]["start_count"]), "successful_starts": successes,
            "equivalent_basin_starts": equivalent, "direct_equivalence": direct_check,
            "allowed_nested_null_contacts": allowed, "rejected_boundary_contacts": rejected,
            "minimum_alpha": float(np.min(alpha)), "minimum_beta": float(np.min(beta)),
            "base_result_sha256": base_result["result_sha256"],
            "basin_result_sha256": basin_result["result_sha256"],
            "direct_result_sha256": direct_result["result_sha256"],
        })
    payload = _seal({
        "schema_version": AUDIT_SCHEMA,
        "status": "complete" if all(item["status"] == "complete" for item in items) else "needs_escalation",
        "base_index_sha256": index["index_sha256"], "audit_index_sha256": audits["index_sha256"],
        "items": items,
        "tolerances": {"relative_objective": OBJECTIVE_RELATIVE_TOLERANCE,
            "absolute_prediction": PREDICTION_ABSOLUTE_TOLERANCE,
            "minimum_equivalent_basin_starts": MINIMUM_EQUIVALENT_BASIN_STARTS},
    }, "audit_sha256")
    root = Path(str(index["output_root"]))
    path = root / "reports" / f"{index['stage']}_numerical_audit-{index['index_sha256'][:12]}.json"
    write_json_once(path, payload)
    return {"path": str(path), **payload}


def plan_adaptive(index_path: Path, audit_path: Path) -> dict[str, Any]:
    """Replace only failed fits with the predeclared 128/512-start tier."""
    index = _index(index_path)
    audit_value = _sealed(read_json(audit_path), "audit_sha256")
    if audit_value.get("schema_version") != AUDIT_SCHEMA \
            or audit_value.get("base_index_sha256") != index["index_sha256"]:
        raise ContinuousTransferError("adaptive planning requires the bound numerical audit")
    by_key = {(str(item["model"]), str(item["key"])): item for item in audit_value["items"]}
    root = Path(str(index["output_root"]))
    manifests: dict[str, dict[str, str]] = {}
    escalated = []
    starts_total = 0
    tasks_total = 0
    for model, key, manifest_path in _iter_manifest_items(index):
        item = by_key[(model, key)]
        manifests.setdefault(model, {})
        if item["status"] == "complete":
            manifests[model][key] = str(manifest_path)
            retained = load_manifest(manifest_path)
            starts_total += int(retained["fit"]["start_count"])
            tasks_total += len(retained["tasks"])
            continue
        base_result, base = _continuous_result(manifest_path, index)
        current = int(base["fit"]["start_count"])
        targets = [target for target in ADAPTIVE_TARGETS if target > current]
        if not targets:
            raise ContinuousTransferError(f"{model}/{key} exhausted the frozen 512-start protocol")
        target = targets[0]
        bounds = tuple(OuterBound(**value) for value in base["fit"]["bounds"])
        rejected = [BoundaryContact(**value) for value in item["rejected_boundary_contacts"]]
        if rejected:
            expansion = expand_contacted_bounds(bounds, rejected)
            if expansion.nonidentified:
                raise ContinuousTransferError(f"{model}/{key} has nonidentified bounds: {expansion.nonidentified}")
            bounds = expansion.bounds
        selected = np.asarray(base_result["selected"]["coordinates"], dtype=np.float64)
        usable = [value for value in base_result.get("attempts", [])
            if value.get("success") and isinstance(value.get("coordinates"), list)]
        usable.sort(key=lambda value: (float(value["objective"]), str(value["start_id"])))
        basin = [np.asarray(value["coordinates"], dtype=np.float64) for value in usable[:3]]
        starts = d16_adaptive_starts(model, selected, basin, bounds, target=target)
        parents = {str(value["kind"]): Path(str(value["path"])) for value in base.get("parents", [])}
        parents["adaptive_parent"] = result_path(base)
        selection = base.get("selection_report")
        selection_path = None if not isinstance(selection, Mapping) else Path(str(selection["path"]))
        manifest = build_manifest(
            output_root=root, fit_rows_path=Path(str(base["input"]["fit_rows_path"])),
            fit_rows_content_sha256=str(base["input"]["fit_rows_content_sha256"]),
            phase=f"{base['phase']}-adaptive-{target}", model=model, fold_id=str(base["fit"]["fold_id"]),
            objective=str(base["fit"]["objective"]), delta=base["fit"]["delta"],
            chunk_size=int(base["execution"]["chunk_size"]), bounds=bounds,
            parent_results=parents, selection_report=selection_path, membership=base["membership"],
            explicit_starts=starts, review_only=True, action="atlas_transfer_adaptive",
            blas_threads=int(base["execution"]["blas_threads"]), partition=base["execution"].get("partition"),
            account=base["execution"].get("account"), reservation=base["execution"].get("reservation"),
            memory=str(base["execution"]["memory"]), time_limit=str(base["execution"]["time_limit"]),
            concurrency=int(base["execution"]["concurrency"]),
        )
        unsigned = dict(manifest)
        unsigned.pop("manifest_sha256", None)
        unsigned["atlas_transfer_continuous"] = dict(base["atlas_transfer_continuous"])
        manifest = _seal(unsigned, "manifest_sha256")
        manifests[model][key] = str(write_manifest(manifest))
        starts_total += int(manifest["fit"]["start_count"])
        tasks_total += len(manifest["tasks"])
        escalated.append({"model": model, "key": key, "from": current, "to": target})
    payload = {key: value for key, value in index.items()
        if key not in {"schema_version", "stage", "exploratory", "index_sha256", "manifests", "expected"}}
    payload.update({"parent_index": {"path": str(index_path.resolve()), "index_sha256": index["index_sha256"]},
        "parent_audit": {"path": str(audit_path.resolve()), "audit_sha256": audit_value["audit_sha256"]},
        "manifests": manifests, "adaptive_escalations": escalated,
        "expected": {"starts": starts_total, "tasks": tasks_total}})
    path = _write_index(root, str(index["stage"]), payload)
    return {"index_path": str(path), "escalated": escalated,
        "starts": starts_total, "tasks": tasks_total, "submitted": False}


def _component_frame(index: Mapping[str, Any]) -> Any:
    import pandas as pd

    receipt = _sealed(read_json(Path(str(index["component_receipt"]["path"]))), "receipt_sha256")
    if receipt.get("receipt_sha256") != index["component_receipt"]["receipt_sha256"]:
        raise ContinuousTransferError("index and component receipt differ")
    return pd.read_parquet(receipt["snapshot"]["path"])


def _metric(frame: Any, membership: Mapping[str, Any], selected: Mapping[str, Any], model: str) -> dict[str, Any]:
    rows = frame[frame["trajectory_id"].isin(membership["test_trajectory_ids"])].copy()
    if membership["test_readout_ids"]:
        rows = rows[rows["readout_id"].isin(membership["test_readout_ids"])]
    if membership["score_languages"]:
        rows = rows[rows["language"].isin(membership["score_languages"])]
    coefficients = {str(item["language"]): item for item in selected["language_coefficients"]}
    if rows.empty or not set(rows["language"].astype(str)) <= set(coefficients):
        raise ContinuousTransferError("held-out rows are empty or lack fitted nuisance coefficients")
    nuisance = [coefficients[str(language)] for language in rows["language"]]
    parameters = SharedParameters(**selected["shared_parameters"])
    effective_d = effective_exposure_data(model, parameters, rows["D_t"],
        rows.get("D_transfer"), rows.get("D_other"))
    prediction = predict(model, parameters, rows["N_act"], effective_d, rows["E"], rows["K"],
        [item["L_inf"] for item in nuisance], [item["A"] for item in nuisance],
        [item["B"] for item in nuisance])
    errors = trajectory_mean_squared_errors(rows["adjusted_loss"], prediction, rows["trajectory_id"])
    return {
        "trajectory_mse": errors,
        "trajectory_balanced_rmse": trajectory_balanced_rmse(rows["adjusted_loss"], prediction, rows["trajectory_id"]),
        "trajectory_balanced_r2": trajectory_balanced_r2(rows["adjusted_loss"], prediction, rows["trajectory_id"]),
        "rows": int(len(rows)), "trajectories": int(rows["trajectory_id"].nunique()),
    }


def _audit_map(path: Path, index: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
    value = _sealed(read_json(path), "audit_sha256")
    if value.get("schema_version") != AUDIT_SCHEMA or value.get("status") != "complete" \
            or value.get("base_index_sha256") != index["index_sha256"]:
        raise ContinuousTransferError("report requires a complete audit bound to its fit index")
    return {(str(item["model"]), str(item["key"])): item for item in value["items"]}


def build_primary_report(index_path: Path, audit_path: Path) -> dict[str, Any]:
    index = _index(index_path)
    if index.get("stage") != "primary":
        raise ContinuousTransferError("primary report requires a primary index")
    audit_payload = _sealed(read_json(audit_path), "audit_sha256")
    if audit_payload.get("status") == "needs_escalation":
        # The canonical CLI owns both terminal outcomes. Keep the specialized
        # second-cap classifier in the report-owned module to avoid duplicating
        # the normal identified-model path below.
        from .atlas_transfer_continuous_result import finalize_primary

        return finalize_primary(index_path, audit_path)
    health = _audit_map(audit_path, index)
    profile = load_profile(Path(str(index["profile"]["path"])))
    official = _official_report(Path(str(index["official_candidate_report"]["path"])))
    frame = _component_frame(index)
    metrics: dict[str, dict[str, Any]] = {"M1": {}, "M2": {}, "M3": {}, "M4": {}}
    errors: dict[str, dict[str, dict[str, float]]] = {model: {} for model in MODEL_ORDER}
    sources = []
    parameters: dict[str, dict[str, Any]] = {model: {} for model in MODELS}
    for model in ("M1", "M2"):
        for fold in PRIMARY_FOLDS:
            metric = official["primary_metrics"][model][fold]
            metrics[model][fold] = metric
            if model == "M2":
                errors[model][fold] = {str(key): float(value) for key, value in metric["trajectory_mse"].items()}
    for model in MODELS:
        for fold, manifest_value in index["manifests"][model].items():
            result, manifest = _continuous_result(Path(str(manifest_value)), index)
            metric = _metric(frame, manifest["membership"], result["selected"], model)
            metrics[model][fold] = metric
            errors[model][fold] = metric["trajectory_mse"]
            parameters[model][fold] = result["selected"]["shared_parameters"]
            sources.append({"model": model, "fold": fold, "path": str(result_path(manifest)),
                "result_sha256": result["result_sha256"]})
    selection = select_model_paired_one_standard_error(errors, model_order=MODEL_ORDER,
        fold_order=PRIMARY_FOLDS, replicates=PAIRED_BOOTSTRAP_REPLICATES)
    aggregate = dict(selection.observed_aggregate_rmse)
    interaction = _sealed(read_json(Path(str(profile["inputs"]["interaction_screen"]["path"]))), "report_sha256")
    m2_kn = float(interaction["selection"]["observed_aggregate_rmse"]["M2-KN"])
    selected = str(selection.selected_model)
    candidate = selected if selected in MODELS else min(MODELS, key=lambda item: (aggregate[item], MODEL_ORDER.index(item)))
    candidate_health = all(health[(candidate, fold)]["status"] == "complete" for fold in PRIMARY_FOLDS)
    gate = {
        "candidate": candidate,
        "numerically_healthy": candidate_health,
        "paired_one_se_selected": selected == candidate,
        "beats_M1_on_all_three_folds": all(
            float(metrics[candidate][fold]["trajectory_balanced_rmse"])
            < float(metrics["M1"][fold]["trajectory_balanced_rmse"]) for fold in PRIMARY_FOLDS),
        "beats_registered_M2_aggregate": aggregate[candidate] < aggregate["M2"],
        "beats_M2_KN_development_aggregate": aggregate[candidate] < m2_kn,
        "beats_M1_and_M2_on_K200": all(
            float(metrics[candidate]["K200_common_languages"]["trajectory_balanced_rmse"])
            < float(metrics[baseline]["K200_common_languages"]["trajectory_balanced_rmse"])
            for baseline in ("M1", "M2")),
    }
    gate["advance_to_nested_internal_validation"] = all(value for key, value in gate.items()
        if key not in {"candidate"})
    payload = _seal({
        "schema_version": PRIMARY_REPORT_SCHEMA, "status": "complete", "exploratory": True,
        "primary_index": {"path": str(index_path.resolve()), "file_sha256": sha256_file(index_path),
            "index_sha256": index["index_sha256"]},
        "profile": index["profile"], "component_receipt": index["component_receipt"],
        "audit_sha256": _sealed(read_json(audit_path), "audit_sha256")["audit_sha256"],
        "model_order": list(MODEL_ORDER),
        "parameter_counts": {"M2": 10, "M3": 11, "M4": 12},
        "primary_metrics": metrics, "selection": selection.to_dict(),
        "equal_fold_rmse": aggregate,
        "equal_fold_mean_r2": {model: float(np.mean([
            float(metrics[model][fold]["trajectory_balanced_r2"]) for fold in PRIMARY_FOLDS]))
            for model in ("M1", *MODEL_ORDER)},
        "fitted_shared_parameters": parameters,
        "development_benchmarks": {"M2-KN_aggregate_rmse": m2_kn},
        "gate": gate, "source_results": sources,
        "claim_boundary": "Already-inspected folds: model-development evidence only; registered M2 remains authoritative.",
    }, "report_sha256")
    root = Path(str(index["output_root"]))
    json_path = root / "reports" / f"continuous_primary-{index['index_sha256'][:12]}.json"
    write_json_once(json_path, payload)
    lines = ["# Continuous M3/M4 primary development screen", "",
        f"Paired one-SE choice: **{selected}**", "",
        f"Nested advance: **{str(gate['advance_to_nested_internal_validation']).lower()}**", "",
        "| Model | Shared p | Equal-fold RMSE | Mean held-out R2 | K200 RMSE |", "|---|---:|---:|---:|---:|"]
    for model in ("M1", *MODEL_ORDER):
        count = {"M1": 8, "M2": 10, "M3": 11, "M4": 12}[model]
        lines.append(f"| {model} | {count} | {aggregate.get(model, float(np.mean([metrics[model][fold]['trajectory_balanced_rmse'] for fold in PRIMARY_FOLDS]))):.8f} | {payload['equal_fold_mean_r2'][model]:.5f} | {metrics[model]['K200_common_languages']['trajectory_balanced_rmse']:.8f} |")
    lines.extend(["", payload["claim_boundary"], ""])
    markdown_path = root / "reports" / f"continuous_primary-{index['index_sha256'][:12]}.md"
    write_text_once(markdown_path, "\n".join(lines))
    return {"path": str(json_path), "markdown_path": str(markdown_path), **payload}


def _historical_index(profile: Mapping[str, Any], name: str, schema: str) -> Mapping[str, Any]:
    value = _sealed(read_json(Path(str(profile["inputs"][name]["path"]))), "index_sha256")
    if value.get("schema_version") != schema or value.get("exploratory") is not True:
        raise ContinuousTransferError(f"historical {name} schema changed")
    return value


def _historical_manifest_result(path: Path) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    manifest = load_manifest(path, require_current_provenance=False)
    return _reduced_exploratory(result_path(manifest))


def _primary_report(path: Path, profile: Mapping[str, Any]) -> Mapping[str, Any]:
    value = _sealed(read_json(path), "report_sha256")
    if value.get("schema_version") != PRIMARY_REPORT_SCHEMA or value.get("status") != "complete" \
            or not value.get("gate", {}).get("advance_to_nested_internal_validation"):
        raise ContinuousTransferError("nested planning requires a passing continuous primary report")
    if value.get("selection", {}).get("selected_model") not in MODELS:
        raise ContinuousTransferError("primary report did not select M3 or M4")
    if value.get("profile") != {"path": profile["profile_path"],
            "file_sha256": profile["profile_file_sha256"]}:
        raise ContinuousTransferError("primary report belongs to a different profile")
    receipt_path = Path(str(value.get("component_receipt", {}).get("path")))
    receipt = _component_receipt(receipt_path, profile)
    if value.get("component_receipt", {}).get("receipt_sha256") != receipt.get("receipt_sha256"):
        raise ContinuousTransferError("primary report component receipt changed")
    index_binding = value.get("primary_index", {})
    index_path = Path(str(index_binding.get("path")))
    if not index_path.is_file() or sha256_file(index_path) != index_binding.get("file_sha256"):
        raise ContinuousTransferError("primary report index file changed")
    index = _index(index_path)
    if index.get("stage") != "primary" or index.get("index_sha256") != index_binding.get("index_sha256") \
            or index.get("component_receipt", {}).get("receipt_sha256") != receipt.get("receipt_sha256"):
        raise ContinuousTransferError("primary report and index bindings disagree")
    return value


def plan_inner(profile_path: Path, primary_report_path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Fit only the frozen primary winner inside all twelve nested inner folds."""
    profile = load_profile(profile_path)
    primary = _primary_report(primary_report_path, profile)
    winner = str(primary["selection"]["selected_model"])
    root = Path(str(profile["output_root"]))
    receipt_path = root / "continuous" / "component_receipt.json"
    receipt = _component_receipt(receipt_path, profile)
    scale_index = _historical_index(profile, "nested_scale_index",
        "stage1_m2_k_interaction_nested_scale_index/v1")
    historical_inner = _historical_index(profile, "nested_inner_index",
        "stage1_m2_k_interaction_nested_inner_index/v1")
    membership_path = Path(str(profile["inputs"]["nested_memberships"]["path"]))
    official = _official_report(Path(str(profile["inputs"]["candidate_report"]["path"])))
    anchor_paths = _official_m2_paths(official)
    manifests: dict[str, dict[str, str]] = {winner: {}}
    comparators: dict[str, str] = {}
    starts_total = 0
    tasks_total = 0
    for outer in LADDERS:
        for axis in INNER_AXES:
            membership_id = f"outer_{outer}__{axis}"
            membership = bind_membership(membership_path, kind="compute", membership_id=membership_id)
            scale_manifest_path = Path(str(scale_index["manifests"]["M0"][membership_id]))
            scale_result, _ = _historical_manifest_result(scale_manifest_path)
            objective, delta = _scale_objective(scale_result, membership=membership, fold_id=membership_id)
            anchor_path = anchor_paths[AXIS_TO_PRIMARY[axis]]
            anchor = scientific_result(anchor_path)
            starts = exposure_starts(winner, anchor,
                namespace=f"atlas-continuous:inner:{outer}:{axis}:{winner}")
            comparator_path = Path(str(historical_inner["manifests"]["M2"][membership_id]))
            comparator_result, comparator_manifest = _historical_manifest_result(comparator_path)
            comparators[membership_id] = str(comparator_path)
            manifest = build_manifest(
                output_root=root, fit_rows_path=Path(str(receipt["snapshot"]["path"])),
                fit_rows_content_sha256=str(receipt["source_input_sha256"]),
                phase=f"atlas-continuous-inner-{outer}-{axis}-{winner.lower()}",
                model=winner, fold_id=membership_id, objective=objective, delta=delta,
                chunk_size=int(profile["chunk_size"]), bounds=initial_bounds(winner),
                parent_results={"anchor_m2": anchor_path, "scale_m0_ols": result_path(load_manifest(
                    scale_manifest_path, require_current_provenance=False)),
                    "historical_m2_comparator": result_path(load_manifest(
                        comparator_path, require_current_provenance=False))},
                selection_report=primary_report_path, membership=membership, explicit_starts=starts,
                review_only=True, action="atlas_transfer_continuous_inner", **_manifest_kwargs(profile),
            )
            comparator_fit = comparator_manifest.get("fit", {})
            if comparator_result.get("membership", {}).get("membership_sha256") != membership["membership_sha256"] \
                    or comparator_fit.get("model") != "M2" \
                    or comparator_fit.get("objective") != objective \
                    or comparator_fit.get("delta") != delta:
                raise ContinuousTransferError("historical inner M2 comparator contract differs")
            manifest = _bind_continuous(manifest, receipt_path=receipt_path, receipt=receipt)
            starts_total += len(starts)
            tasks_total += len(manifest["tasks"])
            if not dry_run:
                manifests[winner][membership_id] = str(write_manifest(manifest))
    expected_starts = 12 * (24 if winner == "M3" else 72)
    expected_tasks = 12 * math.ceil((24 if winner == "M3" else 72) / int(profile["chunk_size"]))
    if (starts_total, tasks_total) != (expected_starts, expected_tasks):
        raise ContinuousTransferError("nested inner workload changed")
    result = {"winner": winner, "starts": starts_total, "tasks": tasks_total,
        "written": not dry_run, "manifests": manifests, "submitted": False}
    if not dry_run:
        path = _write_index(root, "inner", {
            "output_root": str(root),
            "profile": {"path": profile["profile_path"], "file_sha256": profile["profile_file_sha256"]},
            "component_receipt": {"path": str(receipt_path), "file_sha256": sha256_file(receipt_path),
                "receipt_sha256": receipt["receipt_sha256"]},
            "primary_report": {"path": str(primary_report_path.resolve()),
                "file_sha256": sha256_file(primary_report_path), "report_sha256": primary["report_sha256"]},
            "winner": winner, "model_order": ["M2", winner], "manifests": manifests,
            "comparator_manifests": comparators,
            "memberships": profile["inputs"]["nested_memberships"],
            "expected": {"starts": starts_total, "tasks": tasks_total},
            "claim_boundary": "Inner selection has no access to its outer ladder scores.",
        })
        result["index_path"] = str(path)
    return result


def build_inner_report(index_path: Path, audit_path: Path) -> dict[str, Any]:
    index = _index(index_path)
    if index.get("stage") != "inner":
        raise ContinuousTransferError("inner report requires an inner index")
    _audit_map(audit_path, index)
    frame = _component_frame(index)
    winner = str(index["winner"])
    outer_reports = {}
    sources = []
    for outer in LADDERS:
        errors: dict[str, dict[str, dict[str, float]]] = {"M2": {}, winner: {}}
        metrics: dict[str, dict[str, Any]] = {"M2": {}, winner: {}}
        for axis in INNER_AXES:
            membership_id = f"outer_{outer}__{axis}"
            m2_result, m2_manifest = _historical_manifest_result(
                Path(str(index["comparator_manifests"][membership_id])))
            candidate_result, candidate_manifest = _continuous_result(
                Path(str(index["manifests"][winner][membership_id])), index)
            for model, result, manifest in (
                ("M2", m2_result, m2_manifest), (winner, candidate_result, candidate_manifest)):
                metric = _metric(frame, manifest["membership"], result["selected"], model)
                metrics[model][axis] = metric
                errors[model][axis] = metric["trajectory_mse"]
                sources.append({"outer_ladder": outer, "inner_axis": axis, "model": model,
                    "path": str(result_path(manifest)), "result_sha256": result["result_sha256"]})
        selection = select_model_paired_one_standard_error(errors, model_order=("M2", winner),
            fold_order=INNER_AXES, replicates=PAIRED_BOOTSTRAP_REPLICATES)
        outer_reports[outer] = {"selection": selection.to_dict(), "metrics": metrics,
            "outer_scores_accessed": False}
    payload = _seal({
        "schema_version": INNER_REPORT_SCHEMA, "status": "complete", "exploratory": True,
        "inner_index": {"path": str(index_path.resolve()), "file_sha256": sha256_file(index_path),
            "index_sha256": index["index_sha256"]},
        "profile": index["profile"], "component_receipt": index["component_receipt"],
        "primary_report": index["primary_report"], "winner": winner,
        "audit_sha256": _sealed(read_json(audit_path), "audit_sha256")["audit_sha256"],
        "outer_ladders": outer_reports, "source_results": sources,
        "selection_protocol": "paired 10000-bootstrap whole-trajectory one-standard-error rule",
        "claim_boundary": "Same-data nested sensitivity; no outer score entered inner selection.",
    }, "report_sha256")
    root = Path(str(index["output_root"]))
    path = root / "reports" / f"continuous_inner-{index['index_sha256'][:12]}.json"
    write_json_once(path, payload)
    return {"path": str(path), **payload}


def _inner_report(path: Path, profile: Mapping[str, Any]) -> Mapping[str, Any]:
    value = _sealed(read_json(path), "report_sha256")
    if value.get("schema_version") != INNER_REPORT_SCHEMA or value.get("status") != "complete":
        raise ContinuousTransferError("outer planning requires a complete inner report")
    if value.get("profile") != {"path": profile["profile_path"],
            "file_sha256": profile["profile_file_sha256"]}:
        raise ContinuousTransferError("inner report belongs to a different profile")
    receipt_path = Path(str(value.get("component_receipt", {}).get("path")))
    receipt = _component_receipt(receipt_path, profile)
    if value.get("component_receipt", {}).get("receipt_sha256") != receipt.get("receipt_sha256"):
        raise ContinuousTransferError("inner report component receipt changed")
    binding = value.get("inner_index", {})
    index_path = Path(str(binding.get("path")))
    if not index_path.is_file() or sha256_file(index_path) != binding.get("file_sha256"):
        raise ContinuousTransferError("inner report index file changed")
    index = _index(index_path)
    if index.get("stage") != "inner" or index.get("index_sha256") != binding.get("index_sha256") \
            or index.get("primary_report") != value.get("primary_report") \
            or index.get("winner") != value.get("winner"):
        raise ContinuousTransferError("inner report and index bindings disagree")
    return value


def plan_outer(profile_path: Path, inner_report_path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Refit the winner only where inner selection chose it; reuse sealed M2 comparators."""
    profile = load_profile(profile_path)
    inner = _inner_report(inner_report_path, profile)
    winner = str(inner["winner"])
    root = Path(str(profile["output_root"]))
    receipt_path = root / "continuous" / "component_receipt.json"
    receipt = _component_receipt(receipt_path, profile)
    scale_index = _historical_index(profile, "nested_scale_index",
        "stage1_m2_k_interaction_nested_scale_index/v1")
    historical_outer = _historical_index(profile, "nested_outer_index",
        "stage1_m2_k_interaction_nested_outer_index/v1")
    membership_path = Path(str(profile["inputs"]["nested_memberships"]["path"]))
    official = _official_report(Path(str(profile["inputs"]["candidate_report"]["path"])))
    anchor_path = _official_m2_paths(official)["largest_N_act"]
    anchor = scientific_result(anchor_path)
    manifests: dict[str, dict[str, str]] = {winner: {}}
    comparators: dict[str, str] = {}
    selected_models: dict[str, str] = {}
    starts_total = 0
    tasks_total = 0
    for outer in LADDERS:
        membership_id = f"outer_{outer}"
        selected = str(inner["outer_ladders"][outer]["selection"]["selected_model"])
        if selected not in {"M2", winner}:
            raise ContinuousTransferError(f"inner selection for {outer} is unknown")
        selected_models[outer] = selected
        comparator_path = Path(str(historical_outer["manifests"]["M2"][outer]))
        comparator_result, comparator_manifest = _historical_manifest_result(comparator_path)
        comparators[outer] = str(comparator_path)
        membership = bind_membership(membership_path, kind="compute", membership_id=membership_id)
        if comparator_result.get("membership", {}).get("membership_sha256") != membership["membership_sha256"] \
                or comparator_manifest.get("fit", {}).get("model") != "M2":
            raise ContinuousTransferError("historical outer M2 comparator contract differs")
        if selected == "M2":
            continue
        scale_manifest_path = Path(str(scale_index["manifests"]["M0"][membership_id]))
        scale_result, scale_manifest = _historical_manifest_result(scale_manifest_path)
        objective, delta = _scale_objective(scale_result, membership=membership, fold_id=membership_id)
        comparator_fit = comparator_manifest.get("fit", {})
        if comparator_fit.get("objective") != objective or comparator_fit.get("delta") != delta:
            raise ContinuousTransferError("historical outer M2 comparator scale differs")
        starts = exposure_starts(winner, anchor, namespace=f"atlas-continuous:outer:{outer}:{winner}")
        manifest = build_manifest(
            output_root=root, fit_rows_path=Path(str(receipt["snapshot"]["path"])),
            fit_rows_content_sha256=str(receipt["source_input_sha256"]),
            phase=f"atlas-continuous-outer-{outer}-{winner.lower()}", model=winner,
            fold_id=membership_id, objective=objective, delta=delta,
            chunk_size=int(profile["chunk_size"]), bounds=initial_bounds(winner),
            parent_results={"anchor_m2": anchor_path, "scale_m0_ols": result_path(scale_manifest),
                "historical_m2_comparator": result_path(load_manifest(
                    comparator_path, require_current_provenance=False))},
            selection_report=inner_report_path, membership=membership, explicit_starts=starts,
            review_only=True, action="atlas_transfer_continuous_outer", **_manifest_kwargs(profile),
        )
        manifest = _bind_continuous(manifest, receipt_path=receipt_path, receipt=receipt)
        starts_total += len(starts)
        tasks_total += len(manifest["tasks"])
        if not dry_run:
            manifests[winner][outer] = str(write_manifest(manifest))
    result = {"winner": winner, "selected_models": selected_models,
        "starts": starts_total, "tasks": tasks_total, "written": not dry_run,
        "manifests": manifests, "submitted": False}
    if not dry_run:
        path = _write_index(root, "outer", {
            "output_root": str(root),
            "profile": {"path": profile["profile_path"], "file_sha256": profile["profile_file_sha256"]},
            "component_receipt": {"path": str(receipt_path), "file_sha256": sha256_file(receipt_path),
                "receipt_sha256": receipt["receipt_sha256"]},
            "inner_report": {"path": str(inner_report_path.resolve()),
                "file_sha256": sha256_file(inner_report_path), "report_sha256": inner["report_sha256"]},
            "winner": winner, "selected_models": selected_models, "manifests": manifests,
            "comparator_manifests": comparators, "memberships": profile["inputs"]["nested_memberships"],
            "expected": {"starts": starts_total, "tasks": tasks_total},
        })
        result["index_path"] = str(path)
    return result


def build_final_report(index_path: Path, audit_path: Path) -> dict[str, Any]:
    index = _index(index_path)
    if index.get("stage") != "outer":
        raise ContinuousTransferError("final report requires an outer index")
    _audit_map(audit_path, index)
    frame = _component_frame(index)
    winner = str(index["winner"])
    baseline_errors: dict[str, float] = {}
    procedure_errors: dict[str, float] = {}
    outer_metrics = {}
    sources = []
    for outer in LADDERS:
        selected = str(index["selected_models"][outer])
        m2_result, m2_manifest = _historical_manifest_result(
            Path(str(index["comparator_manifests"][outer])))
        m2_metric = _metric(frame, m2_manifest["membership"], m2_result["selected"], "M2")
        if selected == "M2":
            selected_result, selected_manifest, selected_metric = m2_result, m2_manifest, m2_metric
        else:
            selected_result, selected_manifest = _continuous_result(
                Path(str(index["manifests"][winner][outer])), index)
            selected_metric = _metric(frame, selected_manifest["membership"], selected_result["selected"], winner)
        if set(baseline_errors) & set(m2_metric["trajectory_mse"]):
            raise ContinuousTransferError("outer held-out trajectories overlap")
        baseline_errors.update({str(key): float(value) for key, value in m2_metric["trajectory_mse"].items()})
        procedure_errors.update({str(key): float(value) for key, value in selected_metric["trajectory_mse"].items()})
        outer_metrics[outer] = {"selected_model": selected, "M2": m2_metric, "selected": selected_metric,
            "selected_minus_m2_rmse": float(selected_metric["trajectory_balanced_rmse"]
                - m2_metric["trajectory_balanced_rmse"])}
        sources.extend([
            {"outer_ladder": outer, "role": "M2", "model": "M2",
                "path": str(result_path(m2_manifest)), "result_sha256": m2_result["result_sha256"]},
            {"outer_ladder": outer, "role": "inner_selected", "model": selected,
                "path": str(result_path(selected_manifest)), "result_sha256": selected_result["result_sha256"]},
        ])
    if len(baseline_errors) != 64 or len(procedure_errors) != 64:
        raise ContinuousTransferError("nested comparison must cover all 64 trajectories exactly once")
    comparison = _paired_outer_comparison(baseline_errors, procedure_errors,
        replicates=PAIRED_BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED)
    counts = Counter(str(value) for value in index["selected_models"].values())
    interval = comparison["difference_percentiles_2_5_10_50_90_97_5"]
    advance = counts.get(winner, 0) >= 3 \
        and comparison["difference_procedure_minus_m2"] < 0.0 and float(interval[3]) < 0.0
    decision = "candidate_for_prospective_confirmation" if advance else "retain_registered_m2"
    payload = _seal({
        "schema_version": FINAL_REPORT_SCHEMA, "status": "complete", "exploratory": True,
        "outer_index_sha256": index["index_sha256"],
        "audit_sha256": _sealed(read_json(audit_path), "audit_sha256")["audit_sha256"],
        "primary_selected_model": winner, "inner_selection_counts": dict(sorted(counts.items())),
        "outer_metrics": outer_metrics, "paired_comparison": comparison,
        "decision": decision,
        "decision_rule": "Winner selected in at least 3/4 outer loops, lower observed aggregate RMSE, and paired 90th-percentile difference below zero.",
        "source_results": sources,
        "claim_boundary": "Leakage-controlled same-data internal validation only; registered M2 remains authoritative until a fresh prospective panel.",
    }, "report_sha256")
    root = Path(str(index["output_root"]))
    json_path = root / "reports" / f"continuous_nested_final-{index['index_sha256'][:12]}.json"
    write_json_once(json_path, payload)
    lines = ["# Continuous M3/M4 nested internal validation", "", f"Decision: **{decision}**", "",
        f"Frozen primary winner: **{winner}**", "",
        f"M2 outer RMSE: `{comparison['m2_rmse']:.8f}`",
        f"Nested procedure RMSE: `{comparison['nested_selected_procedure_rmse']:.8f}`", "",
        "| Outer ladder | Inner-selected model | Selected RMSE - M2 RMSE | Selected R2 |", "|---|---|---:|---:|"]
    for outer in LADDERS:
        item = outer_metrics[outer]
        lines.append(f"| {outer} | {item['selected_model']} | {item['selected_minus_m2_rmse']:.8f} | {item['selected']['trajectory_balanced_r2']:.5f} |")
    lines.extend(["", payload["claim_boundary"], ""])
    markdown_path = root / "reports" / f"continuous_nested_final-{index['index_sha256'][:12]}.md"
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
    primary = commands.add_parser("plan-primary")
    primary.add_argument("--profile", type=Path, required=True)
    primary.add_argument("--component-receipt", type=Path)
    primary.add_argument("--dry-run", action="store_true")
    for name in ("emit-slurm", "status", "reduce-index"):
        command = commands.add_parser(name)
        command.add_argument("--index", type=Path, required=True)
    audits = commands.add_parser("plan-audits")
    audits.add_argument("--index", type=Path, required=True)
    audit_command = commands.add_parser("audit")
    audit_command.add_argument("--index", type=Path, required=True)
    audit_command.add_argument("--audit-index", type=Path, required=True)
    adaptive = commands.add_parser("plan-adaptive")
    adaptive.add_argument("--index", type=Path, required=True)
    adaptive.add_argument("--audit", type=Path, required=True)
    primary_report = commands.add_parser("primary-report")
    primary_report.add_argument("--index", type=Path, required=True)
    primary_report.add_argument("--audit", type=Path, required=True)
    inner = commands.add_parser("plan-inner")
    inner.add_argument("--profile", type=Path, required=True)
    inner.add_argument("--primary-report", type=Path, required=True)
    inner.add_argument("--dry-run", action="store_true")
    inner_report = commands.add_parser("inner-report")
    inner_report.add_argument("--index", type=Path, required=True)
    inner_report.add_argument("--audit", type=Path, required=True)
    outer = commands.add_parser("plan-outer")
    outer.add_argument("--profile", type=Path, required=True)
    outer.add_argument("--inner-report", type=Path, required=True)
    outer.add_argument("--dry-run", action="store_true")
    final = commands.add_parser("final-report")
    final.add_argument("--index", type=Path, required=True)
    final.add_argument("--audit", type=Path, required=True)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "inspect":
        result = prepare(args.profile, dry_run=True)
    elif args.command == "prepare":
        result = prepare(args.profile, dry_run=args.dry_run)
    elif args.command == "plan-primary":
        result = plan_primary(args.profile, component_receipt_path=args.component_receipt, dry_run=args.dry_run)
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
    elif args.command == "plan-adaptive":
        result = plan_adaptive(args.index, args.audit)
    elif args.command == "primary-report":
        result = build_primary_report(args.index, args.audit)
    elif args.command == "plan-inner":
        result = plan_inner(args.profile, args.primary_report, dry_run=args.dry_run)
    elif args.command == "inner-report":
        result = build_inner_report(args.index, args.audit)
    elif args.command == "plan-outer":
        result = plan_outer(args.profile, args.inner_report, dry_run=args.dry_run)
    else:
        result = build_final_report(args.index, args.audit)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
