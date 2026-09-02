"""Exploratory composition-aware M5/M6 screen on the frozen Stage 1 folds.

M5 is the exact M2-KN law under a manifest-bound ridge penalty.  M6 adds
three loss-blind exposure-composition coordinates.  This facade freezes the
derived component table, starts every fit from an audited exact-fold M2-KN
basin, and emits Slurm scripts without ever submitting them.

The three primary folds have already been inspected.  Consequently every
artifact produced here is permanently exploratory and cannot replace the
registered M2 result.  Passing the screen only authorizes a separately frozen
nested or prospective confirmation design.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .campaign import _records, scientific_result
from .data import (
    FIT_ROW_COLUMNS,
    FitRow,
    fit_rows_content_sha256,
    load_fit_rows_snapshot,
    sha256_file,
)
from .execution import (
    bind_membership,
    build_manifest,
    load_problem,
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
    EXPLORATORY_COMPOSITION_MODELS,
    M5_M6_GAMMA_N_SCALE,
    M5_M6_PHI_ENDPOINT_SCALE,
    M5_M6_PSI_ENDPOINT_SCALE,
    M5_M6_REGULARIZATION_SCHEMA,
    OBJECTIVE_RELATIVE_TOLERANCE,
    PREDICTION_ABSOLUTE_TOLERANCE,
    OuterBound,
    SharedParameters,
    StartPoint,
    effective_exponents,
    equivalence_check,
    initial_bounds,
    outer_parameter_names,
    predict,
    predictor_terms_and_jacobian,
)
from .interaction import (
    PRIMARY_FOLDS,
    RECEIPT_SCHEMA,
    RESULT_SCHEMA,
    _official_m2_paths,
    _official_report,
    _reduced_exploratory,
    _seal,
    _sealed,
    _wave_index,
)
from .m6_composition import (
    component_content_sha256,
    composition_exposure_components,
    composition_sets_payload,
    composition_sets_sha256,
    language_metadata_payload,
    language_metadata_sha256,
    load_language_metadata,
)
from .selection import (
    PAIRED_BOOTSTRAP_REPLICATES,
    select_model_paired_one_standard_error,
    trajectory_balanced_r2,
    trajectory_balanced_rmse,
    trajectory_mean_squared_errors,
)

PROFILE_SCHEMA = "stage1_m5_m6_profile/v1"
COMPONENT_SCHEMA = "stage1_m5_m6_composition_components/v1"
INDEX_SCHEMA = "stage1_m5_m6_screen_index/v1"
AUDIT_INDEX_SCHEMA = "stage1_m5_m6_screen_audit_index/v1"
AUDIT_SCHEMA = "stage1_m5_m6_screen_audit/v1"
REPORT_SCHEMA = "stage1_m5_m6_screen_report/v1"

MODELS = EXPLORATORY_COMPOSITION_MODELS
MODEL_ORDER = ("M2", "M5", "M6")
COMPONENT_COLUMNS = ("D_family", "D_script", "D_other")
ANCHOR_COUNT = 8
RIDGE_LAMBDAS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
M6_SEEDS = (0.0, 0.03, 0.1)
CHUNK_SIZE = 2
EQUAL_FOLD_M2_GATE = 0.05066808
K200_M1_GATE = 0.05441795
MINIMUM_EQUIVALENT_BASIN_STARTS = 3


class M5M6Error(RuntimeError):
    """Raised when the exploratory M5/M6 campaign loses identity."""


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[5]


def _resolve_path(value: object) -> Path:
    path = Path(str(value))
    return path.resolve() if path.is_absolute() else (_repository_root() / path).resolve()


def _binding(value: object, *, name: str) -> dict[str, str]:
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256"}:
        raise M5M6Error(f"profile input {name} must contain path and sha256")
    path = _resolve_path(value["path"])
    expected = str(value["sha256"])
    if not path.is_file() or sha256_file(path) != expected:
        raise M5M6Error(f"profile input {name} is missing or changed: {path}")
    return {"path": str(path), "file_sha256": expected}


def load_profile(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise M5M6Error(f"cannot read profile {path}: {error}") from error
    required = {
        "schema_version", "output_root", "mode", "chunk_size", "blas_threads",
        "memory", "time_limit", "array_concurrency", "partition", "account",
        "reservation", "anchor_count", "ridge_lambdas", "m6_seeds",
        "regularization_scales", "screen_gates", "inputs",
    }
    if not isinstance(value, dict) or set(value) != required \
            or value.get("schema_version") != PROFILE_SCHEMA:
        raise M5M6Error("M5/M6 profile keys or schema changed")
    if value.get("mode") != "slurm_array" or int(value["chunk_size"]) != CHUNK_SIZE \
            or int(value["blas_threads"]) != 1 or int(value["array_concurrency"]) < 1:
        raise M5M6Error("M5/M6 requires chunk-size-two CPU arrays and one BLAS thread")
    if int(value["anchor_count"]) != ANCHOR_COUNT \
            or tuple(float(item) for item in value["ridge_lambdas"]) != RIDGE_LAMBDAS \
            or tuple(float(item) for item in value["m6_seeds"]) != M6_SEEDS:
        raise M5M6Error("M5/M6 screen grid changed")
    scales = value.get("regularization_scales")
    expected_scales = {
        "phi_endpoint_scale": M5_M6_PHI_ENDPOINT_SCALE,
        "psi_endpoint_scale": M5_M6_PSI_ENDPOINT_SCALE,
        "gamma_n_scale": M5_M6_GAMMA_N_SCALE,
    }
    if scales != expected_scales:
        raise M5M6Error("M5/M6 regularization scales changed")
    gates = value.get("screen_gates")
    if gates != {
        "equal_fold_rmse_below_m2": EQUAL_FOLD_M2_GATE,
        "k200_rmse_below_m1": K200_M1_GATE,
    }:
        raise M5M6Error("M5/M6 screen gates changed")
    expected_inputs = {
        "input_receipt", "holdouts", "candidate_report",
        "interaction_screen_index", "interaction_screen_audit", "language_metadata",
    }
    inputs = value.get("inputs")
    if not isinstance(inputs, Mapping) or set(inputs) != expected_inputs:
        raise M5M6Error("M5/M6 source inventory changed")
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


def _validate_sources(profile: Mapping[str, Any]) -> tuple[Mapping[str, Any], Any]:
    receipt = read_json(Path(str(profile["inputs"]["input_receipt"]["path"])))
    frame = load_fit_rows_snapshot(receipt)
    input_sha256 = str(receipt.get("fit_rows_content_sha256"))
    if fit_rows_content_sha256(_fit_rows(frame)) != input_sha256:
        raise M5M6Error("source fit rows differ from their receipt")
    holdouts = _sealed(read_json(Path(str(profile["inputs"]["holdouts"]["path"]))),
        "manifest_sha256")
    official = _official_report(Path(str(profile["inputs"]["candidate_report"]["path"])))
    if holdouts.get("input_sha256") != input_sha256 or official.get("input_sha256") != input_sha256:
        raise M5M6Error("receipt, holdouts, and official report disagree")
    screen_path = Path(str(profile["inputs"]["interaction_screen_index"]["path"]))
    screen = _wave_index(screen_path)
    if screen.get("wave") != "screen" or set(screen.get("manifests", {}).get("M2-KN", {})) != set(PRIMARY_FOLDS):
        raise M5M6Error("M5/M6 requires the complete exact-fold M2-KN screen")
    if screen.get("input_receipt", {}).get("file_sha256") != profile["inputs"]["input_receipt"]["file_sha256"] \
            or screen.get("holdouts", {}).get("file_sha256") != profile["inputs"]["holdouts"]["file_sha256"]:
        raise M5M6Error("M2-KN screen belongs to different fit rows or memberships")
    screen_audit = _sealed(read_json(Path(str(profile["inputs"]["interaction_screen_audit"]["path"]))),
        "audit_sha256")
    m2_kn_audits = [item for item in screen_audit.get("items", []) if item.get("model") == "M2-KN"]
    if screen_audit.get("schema_version") != "stage1_m2_k_interaction_audit/v1" \
            or screen_audit.get("status") != "complete" \
            or screen_audit.get("screen_index_sha256") != screen["index_sha256"] \
            or {str(item.get("fold")) for item in m2_kn_audits} != set(PRIMARY_FOLDS) \
            or any(item.get("status") != "complete" for item in m2_kn_audits):
        raise M5M6Error("exact-fold M2-KN anchors lack the completed numerical audit")
    return {"receipt": receipt, "holdouts": holdouts, "official": official,
        "screen": screen, "screen_audit": screen_audit}, frame


def _write_component_parquet(path: Path, frame: Any, *, content_sha256: str) -> str:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if component_content_sha256(pd.read_parquet(path)) != content_sha256:
            raise M5M6Error(f"refusing to replace a different component snapshot: {path}")
        return sha256_file(path)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(descriptor)
    temporary = Path(name)
    try:
        frame.to_parquet(temporary, index=False, engine="pyarrow", compression="zstd")
        try:
            os.link(temporary, path)
        except FileExistsError:
            if component_content_sha256(pd.read_parquet(path)) != content_sha256:
                raise M5M6Error(f"immutable component snapshot collision: {path}")
        return sha256_file(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(profile_path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Freeze loss-blind family/script/remainder exposure before fitting."""
    profile = load_profile(profile_path)
    sources, frame = _validate_sources(profile)
    languages = tuple(sorted(set(frame["language"].astype(str))))
    metadata_path = Path(str(profile["inputs"]["language_metadata"]["path"]))
    metadata = load_language_metadata(metadata_path, languages)
    components, sets = composition_exposure_components(frame, metadata)
    expected_component_columns = ("D_target", *COMPONENT_COLUMNS)
    if tuple(components.columns) != expected_component_columns or not components.index.equals(frame.index):
        raise M5M6Error("composition builder returned a misaligned component table")
    if not np.array_equal(components["D_target"].to_numpy(dtype=np.float64),
            frame["D_t"].to_numpy(dtype=np.float64)):
        raise M5M6Error("composition builder changed target exposure")
    derived = frame.copy()
    for name in COMPONENT_COLUMNS:
        derived[name] = components[name].to_numpy(dtype=np.float64)
    reconstructed = derived["D_t"].to_numpy(dtype=np.float64) \
        + sum(derived[name].to_numpy(dtype=np.float64) for name in COMPONENT_COLUMNS)
    if not np.allclose(reconstructed, derived["D_total"].to_numpy(dtype=np.float64),
            rtol=1e-12, atol=1e-6):
        raise M5M6Error("composition snapshot does not reconstruct D_total")
    content_sha256 = component_content_sha256(derived)
    metadata_payload = language_metadata_payload(metadata)
    metadata_sha256 = language_metadata_sha256(metadata)
    sets_payload = composition_sets_payload(sets)
    sets_sha256 = composition_sets_sha256(sets)
    output_root = Path(str(profile["output_root"]))
    snapshot_path = output_root / "input" / "m5_m6_components.parquet"
    result = {
        "written": not dry_run, "rows": int(len(derived)),
        "trajectories": int(derived["trajectory_id"].nunique()),
        "readouts": int(derived["readout_id"].nunique()),
        "languages": int(derived["language"].nunique()),
        "component_content_sha256": content_sha256,
        "language_metadata_sha256": metadata_sha256,
        "composition_sets_sha256": sets_sha256,
        "source_input_sha256": sources["receipt"]["fit_rows_content_sha256"],
    }
    if dry_run:
        return result
    file_sha256 = _write_component_parquet(snapshot_path, derived, content_sha256=content_sha256)
    builder_path = Path(composition_exposure_components.__code__.co_filename).resolve()
    receipt = _seal({
        "schema_version": COMPONENT_SCHEMA, "exploratory": True,
        "profile": {"path": profile["profile_path"], "file_sha256": profile["profile_file_sha256"]},
        "runner": {"path": str(Path(__file__).resolve()), "file_sha256": sha256_file(Path(__file__))},
        "component_builder": {"path": str(builder_path), "file_sha256": sha256_file(builder_path)},
        "sources": profile["inputs"],
        "source_input_sha256": sources["receipt"]["fit_rows_content_sha256"],
        "snapshot": {"path": str(snapshot_path.resolve()), "file_sha256": file_sha256,
            "component_content_sha256": content_sha256, "columns": list(COMPONENT_COLUMNS)},
        "language_metadata": metadata_payload,
        "language_metadata_sha256": metadata_sha256,
        "composition_sets": sets_payload,
        "composition_sets_sha256": sets_sha256,
        "claim_boundary": "Loss-blind immutable exposure derivation; no held-out loss enters component construction.",
    }, "receipt_sha256")
    receipt_path = output_root / "input" / "component_receipt.json"
    write_json_once(receipt_path, receipt)
    return {**result, "receipt_path": str(receipt_path), "receipt_sha256": receipt["receipt_sha256"]}


def _component_receipt(path: Path, profile: Mapping[str, Any]) -> Mapping[str, Any]:
    receipt = _sealed(read_json(path), "receipt_sha256")
    if receipt.get("schema_version") != COMPONENT_SCHEMA or receipt.get("exploratory") is not True:
        raise M5M6Error("unknown M5/M6 component receipt")
    if receipt.get("profile") != {"path": profile["profile_path"],
            "file_sha256": profile["profile_file_sha256"]} or receipt.get("sources") != profile["inputs"]:
        raise M5M6Error("component receipt belongs to a different profile")
    expected_sources = {
        "runner": Path(__file__).resolve(),
        "component_builder": Path(composition_exposure_components.__code__.co_filename).resolve(),
    }
    for name, expected_path in expected_sources.items():
        source = receipt.get(name, {})
        path_value = Path(str(source.get("path")))
        if path_value != expected_path or not path_value.is_file() \
                or sha256_file(path_value) != source.get("file_sha256"):
            raise M5M6Error(f"component receipt {name} source changed")
    snapshot = receipt.get("snapshot", {})
    snapshot_path = Path(str(snapshot.get("path")))
    if not snapshot_path.is_file() or sha256_file(snapshot_path) != snapshot.get("file_sha256"):
        raise M5M6Error("component snapshot is missing or changed")
    return receipt


def _lambda_key(value: float) -> str:
    if value not in RIDGE_LAMBDAS:
        raise M5M6Error(f"unregistered ridge lambda: {value}")
    return format(value, ".12g")


def _historical_m2kn_result(screen: Mapping[str, Any], fold: str) -> tuple[Mapping[str, Any], Mapping[str, Any], Path]:
    path = Path(str(screen["manifests"]["M2-KN"][fold]))
    manifest = load_manifest(path, require_current_provenance=False)
    result, bound_manifest = _reduced_exploratory(result_path(manifest))
    if bound_manifest.get("fit", {}).get("model") != "M2-KN" \
            or bound_manifest.get("fit", {}).get("fold_id") != fold:
        raise M5M6Error("historical M2-KN anchor has the wrong identity")
    return result, bound_manifest, path


def _retained_m2kn_anchors(result: Mapping[str, Any]) -> tuple[np.ndarray, ...]:
    usable = [item for item in result.get("attempts", [])
        if item.get("success") and isinstance(item.get("coordinates"), list)
        and isinstance(item.get("objective"), (int, float))]
    usable.sort(key=lambda item: (float(item["objective"]), str(item["start_id"])))
    anchors = tuple(np.asarray(item["coordinates"], dtype=np.float64) for item in usable[:ANCHOR_COUNT])
    if len(anchors) != ANCHOR_COUNT or any(item.shape != (len(outer_parameter_names("M5")),)
            or not np.isfinite(item).all() for item in anchors):
        raise M5M6Error("M2-KN screen does not provide eight usable exact-fold anchors")
    return anchors


def composition_starts(model: str, anchor_result: Mapping[str, Any], *, namespace: str) -> tuple[StartPoint, ...]:
    """Build the locked 8-start M5 or 216-start M6 design."""
    if model not in MODELS:
        raise M5M6Error(f"unknown composition model: {model}")
    anchors = _retained_m2kn_anchors(anchor_result)
    starts: list[StartPoint] = []
    if model == "M5":
        for anchor_index, anchor in enumerate(anchors):
            starts.append(StartPoint(f"{namespace}:a{anchor_index}:zero-extension", None,
                anchor.copy(), "m2_kn_anchor"))
    else:
        for anchor_index, anchor in enumerate(anchors):
            for family_index, script_index, other_index in itertools.product(range(3), repeat=3):
                extension = np.asarray((M6_SEEDS[family_index], M6_SEEDS[script_index],
                    M6_SEEDS[other_index]), dtype=np.float64)
                starts.append(StartPoint(
                    f"{namespace}:a{anchor_index}:f{family_index}-s{script_index}-o{other_index}",
                    None, np.r_[anchor, extension].astype(np.float64), "m2_kn_composition_seed"))
    expected = ANCHOR_COUNT if model == "M5" else ANCHOR_COUNT * 27
    if len(starts) != expected or len({item.start_id for item in starts}) != expected:
        raise M5M6Error("composition start construction changed")
    return tuple(starts)


def _regularization(strength: float, *, m2_reference_objective: float) -> dict[str, float | str]:
    if strength not in RIDGE_LAMBDAS or not math.isfinite(m2_reference_objective) \
            or m2_reference_objective <= 0.0:
        raise M5M6Error("invalid ridge strength or M2 reference objective")
    return {
        "schema_version": M5_M6_REGULARIZATION_SCHEMA,
        "lambda": float(strength),
        "m2_reference_objective": float(m2_reference_objective),
        "phi_endpoint_scale": M5_M6_PHI_ENDPOINT_SCALE,
        "psi_endpoint_scale": M5_M6_PSI_ENDPOINT_SCALE,
        "gamma_n_scale": M5_M6_GAMMA_N_SCALE,
    }


def _bind_composition(manifest: Mapping[str, Any], *, receipt_path: Path,
        receipt: Mapping[str, Any]) -> dict[str, Any]:
    unsigned = dict(manifest)
    unsigned.pop("manifest_sha256", None)
    unsigned["m5_m6_composition"] = {
        "schema_version": COMPONENT_SCHEMA,
        "receipt_path": str(receipt_path.resolve()),
        "receipt_file_sha256": sha256_file(receipt_path),
        "receipt_sha256": receipt["receipt_sha256"],
        "component_content_sha256": receipt["snapshot"]["component_content_sha256"],
        "composition_sets_sha256": receipt["composition_sets_sha256"],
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


def _write_index(output_root: Path, stage: str, payload: Mapping[str, Any], *,
        schema: str = INDEX_SCHEMA) -> Path:
    value = _seal({"schema_version": schema, "stage": stage, "exploratory": True,
        **dict(payload)}, "index_sha256")
    path = output_root / "m5_m6" / f"{stage}-{value['index_sha256'][:12]}.json"
    write_json_once(path, value)
    return path


def _index(path: Path, *, schemas: Sequence[str] = (INDEX_SCHEMA, AUDIT_INDEX_SCHEMA)) -> Mapping[str, Any]:
    value = _sealed(read_json(path), "index_sha256")
    if value.get("schema_version") not in set(schemas) or value.get("exploratory") is not True:
        raise M5M6Error("unknown M5/M6 campaign index")
    return value


def plan_screen(profile_path: Path, *, component_receipt_path: Path | None = None,
        dry_run: bool = False) -> dict[str, Any]:
    """Plan all 42 independent model/fold/lambda manifests in one wave."""
    profile = load_profile(profile_path)
    sources, _ = _validate_sources(profile)
    output_root = Path(str(profile["output_root"]))
    receipt_path = component_receipt_path or output_root / "input" / "component_receipt.json"
    receipt = _component_receipt(receipt_path, profile)
    holdouts_path = Path(str(profile["inputs"]["holdouts"]["path"]))
    candidate_path = Path(str(profile["inputs"]["candidate_report"]["path"]))
    official_paths = _official_m2_paths(sources["official"])
    manifests: dict[str, dict[str, dict[str, str]]] = {
        model: {_lambda_key(value): {} for value in RIDGE_LAMBDAS} for model in MODELS}
    starts_total = 0
    tasks_total = 0
    for fold in PRIMARY_FOLDS:
        membership = bind_membership(holdouts_path, kind="primary", membership_id=fold)
        official_path = official_paths[fold]
        official = scientific_result(official_path)
        identity = official.get("fit_identity", {})
        objective = float(official.get("selected", {}).get("objective", math.nan))
        if identity.get("model") != "M2" or identity.get("fold_id") != fold \
                or not math.isfinite(objective) or objective <= 0.0:
            raise M5M6Error("official M2 ridge reference has the wrong identity or objective")
        anchor_result, anchor_manifest, anchor_manifest_path = _historical_m2kn_result(sources["screen"], fold)
        if anchor_manifest.get("membership", {}).get("membership_sha256") != membership["membership_sha256"]:
            raise M5M6Error("M2-KN anchor and official fold membership differ")
        scale_parent = [Path(str(item["path"])) for item in official.get("parents", [])
            if item.get("kind") == "scale_m0_ols"]
        if len(scale_parent) != 1:
            raise M5M6Error("official M2 reference lacks exactly one M0 scale parent")
        for model in MODELS:
            starts = composition_starts(model, anchor_result,
                namespace=f"m5-m6:screen:{fold}:{model}")
            for strength in RIDGE_LAMBDAS:
                key = _lambda_key(strength)
                regularization = _regularization(strength, m2_reference_objective=objective)
                safe_key = key.replace(".", "p")
                manifest = build_manifest(
                    output_root=output_root,
                    fit_rows_path=Path(str(receipt["snapshot"]["path"])),
                    fit_rows_content_sha256=str(receipt["source_input_sha256"]),
                    phase=f"m5-m6-screen-{fold}-{model.lower()}-lambda-{safe_key}",
                    model=model, fold_id=fold,
                    objective=str(identity["objective"]), delta=official.get("frozen_delta"),
                    chunk_size=int(profile["chunk_size"]), bounds=initial_bounds(model),
                    parent_results={"anchor_m2_kn": result_path(anchor_manifest),
                        "official_m2_reference": official_path, "scale_m0_ols": scale_parent[0]},
                    selection_report=candidate_path, membership=membership,
                    explicit_starts=starts, regularization=regularization,
                    review_only=True, action="m5_m6_screen", **_manifest_kwargs(profile),
                )
                manifest = _bind_composition(manifest, receipt_path=receipt_path, receipt=receipt)
                starts_total += len(starts)
                tasks_total += len(manifest["tasks"])
                if not dry_run:
                    manifests[model][key][fold] = str(write_manifest(manifest))
    expected = {"manifests": 2 * 3 * 7, "starts": 4704, "tasks": 2352}
    if {"manifests": 42, "starts": starts_total, "tasks": tasks_total} != expected:
        raise M5M6Error("M5/M6 screen workload changed")
    result = {**expected, "written": not dry_run, "submitted": False, "manifests_by_model": {
        "M5": 21, "M6": 21}, "manifests": manifests}
    if not dry_run:
        path = _write_index(output_root, "screen", {
            "output_root": str(output_root),
            "profile": {"path": profile["profile_path"], "file_sha256": profile["profile_file_sha256"]},
            "component_receipt": {"path": str(receipt_path.resolve()),
                "file_sha256": sha256_file(receipt_path), "receipt_sha256": receipt["receipt_sha256"]},
            "official_candidate_report": profile["inputs"]["candidate_report"],
            "holdouts": profile["inputs"]["holdouts"],
            "interaction_screen_index": profile["inputs"]["interaction_screen_index"],
            "model_order": list(MODEL_ORDER), "ridge_lambdas": list(RIDGE_LAMBDAS),
            "m6_seeds": list(M6_SEEDS), "manifests": manifests, "expected": expected,
            "screen_gates": profile["screen_gates"],
            "claim_boundary": "Retrospective development screen on already-inspected primary folds.",
        })
        result["index_path"] = str(path)
    return result


def _iter_manifest_items(index: Mapping[str, Any]) -> Iterable[tuple[str, str, str, Path]]:
    manifests = index.get("manifests", {})
    if not isinstance(manifests, Mapping):
        raise M5M6Error("index manifest inventory is malformed")
    for model, lambda_items in manifests.items():
        if not isinstance(lambda_items, Mapping):
            raise M5M6Error("index model inventory is malformed")
        for lambda_key, fold_items in lambda_items.items():
            if not isinstance(fold_items, Mapping):
                raise M5M6Error("index lambda inventory is malformed")
            for fold, value in fold_items.items():
                yield str(model), str(lambda_key), str(fold), Path(str(value))


def emit_slurm(index_path: Path) -> dict[str, Any]:
    index = _index(index_path)
    scripts: dict[str, str] = {}
    root = Path(str(index["output_root"]))
    for model, lambda_key, fold, manifest_path in _iter_manifest_items(index):
        manifest = load_manifest(manifest_path)
        script, _ = render_slurm(manifest_path, manifest)
        safe_lambda = lambda_key.replace(".", "p")
        path = root / "slurm" / (
            f"m5-m6-{index['stage']}-{model}-{fold}-lambda-{safe_lambda}-"
            f"{manifest['manifest_sha256'][:12]}.sbatch")
        write_text_once(path, script)
        scripts[f"{model}/lambda={lambda_key}/{fold}"] = str(path)
    return {"index_sha256": index["index_sha256"], "count": len(scripts),
        "scripts": scripts, "submitted": False}


def status(index_path: Path) -> dict[str, Any]:
    index = _index(index_path)
    rows = []
    for model, lambda_key, fold, manifest_path in _iter_manifest_items(index):
        manifest = load_manifest(manifest_path)
        stem = manifest["manifest_sha256"][:20]
        chunk_root = Path(str(index["output_root"])) / "chunks" / stem
        present = sum((chunk_root / f"task-{item['task_index']:06d}.json").exists()
            for item in manifest["tasks"])
        rows.append({"key": f"{model}/lambda={lambda_key}/{fold}",
            "tasks": len(manifest["tasks"]), "chunks": present,
            "result": result_path(manifest).exists()})
    return {"stage": index["stage"],
        "complete": all(item["chunks"] == item["tasks"] for item in rows), "rows": rows}


def reduce_index(index_path: Path) -> dict[str, Any]:
    index = _index(index_path)
    paths: dict[str, dict[str, dict[str, str]]] = {}
    for model, lambda_key, fold, manifest_path in _iter_manifest_items(index):
        manifest = load_manifest(manifest_path)
        result = reduce(manifest)
        if result.get("status") != "reduced" or not isinstance(result.get("selected"), Mapping):
            raise M5M6Error(f"{model}/lambda={lambda_key}/{fold} produced no selected fit")
        paths.setdefault(model, {}).setdefault(lambda_key, {})[fold] = str(result_path(manifest))
    return {"stage": index["stage"], "count": sum(
        len(folds) for lambdas in paths.values() for folds in lambdas.values()), "results": paths}


def _reduced_current_exploratory(path: Path) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Load a reduced campaign result against its exact current source bytes."""
    result = _sealed(read_json(path), "result_sha256")
    if result.get("schema_version") != RESULT_SCHEMA or not result.get("review_only"):
        raise M5M6Error("result is not an exploratory reduced fit")
    receipt = _sealed(read_json(Path(str(result["receipt_path"]))), "receipt_sha256")
    if receipt.get("schema_version") != RECEIPT_SCHEMA \
            or receipt.get("manifest_sha256") != result.get("manifest_sha256"):
        raise M5M6Error("exploratory completion receipt differs")
    manifest = load_manifest(Path(str(result["manifest_path"])))
    if manifest.get("review_only") is not True \
            or manifest["manifest_sha256"] != result["manifest_sha256"] \
            or manifest.get("membership") != result.get("membership") \
            or result.get("status") != "reduced" \
            or not isinstance(result.get("selected"), Mapping):
        raise M5M6Error("exploratory result does not match its manifest")
    return result, manifest


def _campaign_result(manifest_path: Path, index: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    manifest = load_manifest(manifest_path)
    result, bound_manifest = _reduced_current_exploratory(result_path(manifest))
    binding = bound_manifest.get("m5_m6_composition", {})
    if binding.get("review_only") is not True \
            or binding.get("receipt_sha256") != index.get("component_receipt", {}).get("receipt_sha256"):
        raise M5M6Error("M5/M6 result lost its composition binding")
    return result, bound_manifest


def plan_audits(screen_index_path: Path) -> dict[str, Any]:
    """Plan three-start basin and one-start direct checks for all 42 cells."""
    screen = _index(screen_index_path, schemas=(INDEX_SCHEMA,))
    if screen.get("stage") != "screen":
        raise M5M6Error("audit planning requires the screen index")
    root = Path(str(screen["output_root"]))
    planned: dict[str, dict[str, dict[str, str]]] = {}
    starts_total = 0
    tasks_total = 0
    for model, lambda_key, fold, manifest_path in _iter_manifest_items(screen):
        result, base = _campaign_result(manifest_path, screen)
        usable = [item for item in result.get("attempts", [])
            if item.get("success") and isinstance(item.get("coordinates"), list)]
        usable.sort(key=lambda item: (float(item["objective"]), str(item["start_id"])))
        if len(usable) < MINIMUM_EQUIVALENT_BASIN_STARTS:
            raise M5M6Error(f"{model}/lambda={lambda_key}/{fold} lacks three successful starts")
        coordinates = tuple(np.asarray(item["coordinates"], dtype=np.float64)
            for item in usable[:MINIMUM_EQUIVALENT_BASIN_STARTS])
        parents = {str(item["kind"]): Path(str(item["path"])) for item in base.get("parents", [])}
        parents["grid"] = result_path(base)
        selection = base.get("selection_report")
        selection_path = None if not isinstance(selection, Mapping) else Path(str(selection["path"]))
        planned.setdefault(model, {}).setdefault(lambda_key, {})
        for action, starts in (
            ("basin", tuple(StartPoint(f"m5-m6-audit:{model}:{lambda_key}:{fold}:basin:{number}",
                None, value, "basin") for number, value in enumerate(coordinates))),
            ("direct", (StartPoint(f"m5-m6-audit:{model}:{lambda_key}:{fold}:direct", None,
                np.asarray(result["selected"]["coordinates"], dtype=np.float64), "direct"),)),
        ):
            manifest = build_manifest(
                output_root=root, fit_rows_path=Path(str(base["input"]["fit_rows_path"])),
                fit_rows_content_sha256=str(base["input"]["fit_rows_content_sha256"]),
                phase=f"{base['phase']}-{action}", model=model, fold_id=fold,
                objective=str(base["fit"]["objective"]), delta=base["fit"]["delta"],
                chunk_size=int(base["execution"]["chunk_size"]),
                bounds=tuple(OuterBound(**item) for item in base["fit"]["bounds"]),
                parent_results=parents, selection_report=selection_path,
                membership=base["membership"], explicit_starts=starts,
                regularization=base["fit"]["regularization"], review_only=True, action=action,
                blas_threads=int(base["execution"]["blas_threads"]),
                partition=base["execution"].get("partition"), account=base["execution"].get("account"),
                reservation=base["execution"].get("reservation"), memory=str(base["execution"]["memory"]),
                time_limit=str(base["execution"]["time_limit"]),
                concurrency=int(base["execution"]["concurrency"]),
            )
            unsigned = dict(manifest)
            unsigned.pop("manifest_sha256", None)
            unsigned["m5_m6_composition"] = dict(base["m5_m6_composition"])
            manifest = _seal(unsigned, "manifest_sha256")
            planned[model][lambda_key][f"{fold}:{action}"] = str(write_manifest(manifest))
            starts_total += len(starts)
            tasks_total += len(manifest["tasks"])
    expected = {"manifests": 84, "starts": 168, "tasks": 126}
    if {"manifests": 84, "starts": starts_total, "tasks": tasks_total} != expected:
        raise M5M6Error("M5/M6 audit workload changed")
    path = _write_index(root, "screen-audit", {
        "output_root": str(root), "profile": screen["profile"],
        "component_receipt": screen["component_receipt"],
        "screen_index": {"path": str(screen_index_path.resolve()),
            "index_sha256": screen["index_sha256"]},
        "manifests": planned, "expected": expected,
    }, schema=AUDIT_INDEX_SCHEMA)
    return {"index_path": str(path), **expected, "manifests": planned, "submitted": False}


def _audit_manifest_path(audits: Mapping[str, Any], model: str, lambda_key: str,
        fold: str, action: str) -> Path:
    return Path(str(audits["manifests"][model][lambda_key][f"{fold}:{action}"]))


def _record_prediction(record: Mapping[str, Any], *, manifest: Mapping[str, Any]) -> np.ndarray:
    """Evaluate one training-membership record, including M6 components."""
    if not {"shared_parameters", "language_coefficients"} <= set(record):
        raise M5M6Error("derived start lacks complete coefficients")
    problem = load_problem(manifest)
    shared = SharedParameters(**record["shared_parameters"])
    by_language = {str(item["language"]): item for item in record["language_coefficients"]}
    if not set(problem.language_ids) <= set(by_language):
        raise M5M6Error("derived start lacks a fitted language coefficient")
    nuisance = [by_language[str(language)] for language in problem.language_ids]
    kwargs: dict[str, Any] = {}
    if manifest["fit"]["model"] == "M6":
        kwargs = {"D_family": problem.D_family, "D_script": problem.D_script,
            "D_other": problem.D_other}
    return predict(manifest["fit"]["model"], shared, problem.N, problem.D,
        problem.E, problem.K, [item["L_inf"] for item in nuisance],
        [item["A"] for item in nuisance], [item["B"] for item in nuisance], **kwargs)


def _bound_scaled_rank(prediction_jacobian: Any, bounds: Sequence[OuterBound], *,
        relative_threshold: float = 1e-8) -> dict[str, Any]:
    """Return the numerical rank after scaling columns by bound width."""
    jacobian = np.asarray(prediction_jacobian, dtype=np.float64)
    if jacobian.ndim != 2 or jacobian.shape[1] != len(bounds) or jacobian.shape[0] < 1 \
            or not np.isfinite(jacobian).all():
        raise M5M6Error("prediction Jacobian must be a finite row-by-bound matrix")
    if not math.isfinite(relative_threshold) or not 0.0 < relative_threshold < 1.0:
        raise M5M6Error("relative SVD threshold must lie strictly between zero and one")
    widths = np.asarray([item.upper - item.lower for item in bounds], dtype=np.float64)
    if not np.isfinite(widths).all() or np.any(widths <= 0.0):
        raise M5M6Error("outer bound widths must be finite and positive")
    try:
        singular_values = np.linalg.svd(jacobian * widths[None, :],
            compute_uv=False, full_matrices=False)
    except np.linalg.LinAlgError as error:
        raise M5M6Error("prediction Jacobian SVD did not converge") from error
    leading = float(singular_values[0]) if singular_values.size else 0.0
    absolute_threshold = float(relative_threshold * leading)
    rank = int(np.sum(singular_values > absolute_threshold)) if leading > 0.0 else 0
    return {
        "rows": int(jacobian.shape[0]), "columns": int(jacobian.shape[1]),
        "bound_widths": widths.tolist(), "singular_values": singular_values.tolist(),
        "relative_svd_threshold": float(relative_threshold),
        "absolute_svd_threshold": absolute_threshold, "rank": rank,
        "full_rank": rank == jacobian.shape[1],
    }


def _shared_prediction_jacobian_rank(record: Mapping[str, Any], *,
        manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Audit local shared-coordinate identifiability at the selected fit."""
    problem = load_problem(manifest)
    coordinates = np.asarray(record.get("coordinates"), dtype=np.float64)
    model = str(manifest["fit"]["model"])
    kwargs: dict[str, Any] = {}
    if model == "M6":
        kwargs = {"D_family": problem.D_family, "D_script": problem.D_script,
            "D_other": problem.D_other}
    _, _, capacity_jacobian, data_jacobian = predictor_terms_and_jacobian(
        model, coordinates, problem.N, problem.D, problem.E, problem.K, **kwargs)
    by_language = {str(item["language"]): item for item in record["language_coefficients"]}
    if not set(problem.language_ids) <= set(by_language):
        raise M5M6Error("rank audit lacks a fitted language coefficient")
    coefficient_a = np.asarray([by_language[language]["A"]
        for language in problem.language_ids], dtype=np.float64)
    coefficient_b = np.asarray([by_language[language]["B"]
        for language in problem.language_ids], dtype=np.float64)
    prediction_jacobian = (coefficient_a[:, None] * np.asarray(capacity_jacobian, dtype=np.float64)
        + coefficient_b[:, None] * np.asarray(data_jacobian, dtype=np.float64))
    bounds = tuple(OuterBound(**item) for item in manifest["fit"]["bounds"])
    result = _bound_scaled_rank(prediction_jacobian, bounds)
    result["required_rank"] = len(outer_parameter_names(model))
    result["full_rank"] = result["rank"] == result["required_rank"]
    return result


def audit(screen_index_path: Path, audit_index_path: Path) -> dict[str, Any]:
    screen = _index(screen_index_path, schemas=(INDEX_SCHEMA,))
    audits = _index(audit_index_path, schemas=(AUDIT_INDEX_SCHEMA,))
    if audits.get("screen_index", {}).get("index_sha256") != screen["index_sha256"]:
        raise M5M6Error("audit index belongs to a different screen")
    historical_screen = _wave_index(Path(str(screen["interaction_screen_index"]["path"])))
    items = []
    for model, lambda_key, fold, manifest_path in _iter_manifest_items(screen):
        base_result, base = _campaign_result(manifest_path, screen)
        basin_manifest = load_manifest(_audit_manifest_path(audits, model, lambda_key, fold, "basin"))
        direct_manifest = load_manifest(_audit_manifest_path(audits, model, lambda_key, fold, "direct"))
        basin_result, _ = _reduced_current_exploratory(result_path(basin_manifest))
        direct_result, _ = _reduced_current_exploratory(result_path(direct_manifest))
        retained = base_result["selected"]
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
        allowed = [item for item in contacts if model == "M6"
            and item.get("name") in {"eta_family", "eta_script", "gamma_other"}
            and item.get("side") == "lower"]
        rejected = [item for item in contacts if item not in allowed]
        parameters = SharedParameters(**retained["shared_parameters"])
        alpha, beta, _, _ = effective_exponents(parameters,
            np.asarray([1.0, 4.0, 16.0, 32.0])[:, None],
            np.asarray([1.0, 12.0, 50.0, 200.0])[None, :], model=model)
        jacobian_rank = _shared_prediction_jacobian_rank(retained, manifest=base)
        zero_lambda_equivalence = None
        if model == "M5" and lambda_key == "0":
            predecessor, predecessor_manifest, _ = _historical_m2kn_result(historical_screen, fold)
            if predecessor_manifest.get("membership", {}).get("membership_sha256") \
                    != base.get("membership", {}).get("membership_sha256"):
                raise M5M6Error("zero-lambda M5 and M2-KN memberships differ")
            zero_check = equivalence_check(
                float(predecessor["selected"]["objective"]), float(retained["objective"]),
                _record_prediction(predecessor["selected"], manifest=predecessor_manifest),
                retained_prediction, objective_tolerance=OBJECTIVE_RELATIVE_TOLERANCE,
                prediction_tolerance=PREDICTION_ABSOLUTE_TOLERANCE)
            zero_lambda_equivalence = {
                "equivalent": zero_check.equivalent,
                "relative_objective_difference": zero_check.relative_objective_difference,
                "maximum_absolute_prediction_difference": zero_check.maximum_absolute_prediction_difference,
                "m2_kn_result_sha256": predecessor["result_sha256"],
            }
        healthy = equivalent >= MINIMUM_EQUIVALENT_BASIN_STARTS \
            and bool(direct.get("resolved")) and not rejected \
            and float(np.min(alpha)) > 0.0 and float(np.min(beta)) > 0.0 \
            and bool(jacobian_rank["full_rank"]) \
            and (zero_lambda_equivalence is None or bool(zero_lambda_equivalence["equivalent"]))
        items.append({
            "model": model, "lambda": float(lambda_key), "lambda_key": lambda_key,
            "fold": fold, "status": "healthy" if healthy else "failed",
            "equivalent_basin_starts": equivalent, "direct_equivalence": direct,
            "allowed_nested_null_contacts": allowed, "rejected_boundary_contacts": rejected,
            "minimum_alpha": float(np.min(alpha)), "minimum_beta": float(np.min(beta)),
            "bound_scaled_shared_prediction_jacobian": jacobian_rank,
            "zero_lambda_m2_kn_equivalence": zero_lambda_equivalence,
            "base_result_sha256": base_result["result_sha256"],
            "basin_result_sha256": basin_result["result_sha256"],
            "direct_result_sha256": direct_result["result_sha256"],
        })
    payload = _seal({
        "schema_version": AUDIT_SCHEMA, "status": "complete", "exploratory": True,
        "screen_index_sha256": screen["index_sha256"],
        "audit_index_sha256": audits["index_sha256"],
        "all_candidates_healthy": all(item["status"] == "healthy" for item in items),
        "items": items,
    }, "audit_sha256")
    path = Path(str(screen["output_root"])) / "reports" / "screen_numerical_audit.json"
    write_json_once(path, payload)
    return {"path": str(path), **payload}


def _component_frame(index: Mapping[str, Any]) -> Any:
    receipt_value = index.get("component_receipt", {})
    receipt = _sealed(read_json(Path(str(receipt_value.get("path")))), "receipt_sha256")
    if receipt.get("receipt_sha256") != receipt_value.get("receipt_sha256"):
        raise M5M6Error("index component receipt binding changed")
    import pandas as pd

    frame = pd.read_parquet(Path(str(receipt["snapshot"]["path"])))
    if component_content_sha256(frame) != receipt["snapshot"]["component_content_sha256"]:
        raise M5M6Error("component frame content changed")
    return frame


def _metric(frame: Any, membership: Mapping[str, Any], selected: Mapping[str, Any],
        model: str) -> dict[str, Any]:
    rows = frame[frame["trajectory_id"].isin(membership["test_trajectory_ids"])].copy()
    if membership["test_readout_ids"]:
        rows = rows[rows["readout_id"].isin(membership["test_readout_ids"])]
    if membership["score_languages"]:
        rows = rows[rows["language"].isin(membership["score_languages"])]
    coefficients = {str(item["language"]): item for item in selected["language_coefficients"]}
    if rows.empty or not set(rows["language"].astype(str)) <= set(coefficients):
        raise M5M6Error("held-out rows are empty or lack nuisance coefficients")
    nuisance = [coefficients[str(language)] for language in rows["language"]]
    kwargs: dict[str, Any] = {}
    if model == "M6":
        kwargs = {name: rows[name] for name in COMPONENT_COLUMNS}
    prediction = predict(model, SharedParameters(**selected["shared_parameters"]),
        rows["N_act"], rows["D_t"], rows["E"], rows["K"],
        [item["L_inf"] for item in nuisance], [item["A"] for item in nuisance],
        [item["B"] for item in nuisance], **kwargs)
    errors = trajectory_mean_squared_errors(rows["adjusted_loss"], prediction, rows["trajectory_id"])
    return {
        "trajectory_mse": errors,
        "trajectory_balanced_rmse": trajectory_balanced_rmse(
            rows["adjusted_loss"], prediction, rows["trajectory_id"]),
        "trajectory_balanced_r2": trajectory_balanced_r2(
            rows["adjusted_loss"], prediction, rows["trajectory_id"]),
        "rows": int(len(rows)), "trajectories": int(rows["trajectory_id"].nunique()),
    }


def build_report(screen_index_path: Path, audit_path: Path) -> dict[str, Any]:
    screen = _index(screen_index_path, schemas=(INDEX_SCHEMA,))
    audit_payload = _sealed(read_json(audit_path), "audit_sha256")
    if audit_payload.get("schema_version") != AUDIT_SCHEMA \
            or audit_payload.get("status") != "complete" \
            or audit_payload.get("screen_index_sha256") != screen["index_sha256"]:
        raise M5M6Error("numerical audit is incomplete or mismatched")
    frame = _component_frame(screen)
    official = _official_report(Path(str(screen["official_candidate_report"]["path"])))
    errors: dict[str, dict[str, dict[str, float]]] = {"M2": {}}
    metrics: dict[str, dict[str, Any]] = {"M1": {}, "M2": {}}
    for baseline in ("M1", "M2"):
        for fold in PRIMARY_FOLDS:
            metric = official["primary_metrics"][baseline][fold]
            metrics[baseline][fold] = metric
            if baseline == "M2":
                errors["M2"][fold] = {str(key): float(value)
                    for key, value in metric["trajectory_mse"].items()}
    candidate_order = []
    candidate_metrics: dict[str, dict[str, Any]] = {}
    source_results = []
    for model in MODELS:
        for strength in RIDGE_LAMBDAS:
            lambda_key = _lambda_key(strength)
            candidate = f"{model}@lambda={lambda_key}"
            candidate_order.append(candidate)
            errors[candidate] = {}
            candidate_metrics[candidate] = {}
            for fold in PRIMARY_FOLDS:
                manifest_path = Path(str(screen["manifests"][model][lambda_key][fold]))
                result, manifest = _campaign_result(manifest_path, screen)
                metric = _metric(frame, manifest["membership"], result["selected"], model)
                candidate_metrics[candidate][fold] = metric
                errors[candidate][fold] = metric["trajectory_mse"]
                source_results.append({
                    "candidate": candidate, "model": model, "lambda": strength, "fold": fold,
                    "result_path": str(result_path(manifest)), "result_sha256": result["result_sha256"],
                    "selected_coordinates": result["selected"]["coordinates"],
                    "shared_parameters": result["selected"]["shared_parameters"],
                    "objective_components": result["selected"].get("objective_components"),
                })
    selection = select_model_paired_one_standard_error(errors,
        model_order=("M2", *candidate_order), fold_order=PRIMARY_FOLDS,
        replicates=PAIRED_BOOTSTRAP_REPLICATES)
    health = {(str(item["model"]), str(item["lambda_key"]), str(item["fold"])):
        item["status"] == "healthy" for item in audit_payload["items"]}
    expected_health = {(model, _lambda_key(strength), fold)
        for model in MODELS for strength in RIDGE_LAMBDAS for fold in PRIMARY_FOLDS}
    if set(health) != expected_health or len(audit_payload["items"]) != len(expected_health):
        raise M5M6Error("numerical audit does not cover every model/lambda/fold cell exactly once")
    gates = {}
    passing = []
    for candidate in candidate_order:
        model, lambda_key = candidate.split("@lambda=", maxsplit=1)
        aggregate = float(selection.observed_aggregate_rmse[candidate])
        k200 = float(candidate_metrics[candidate]["K200_common_languages"]["trajectory_balanced_rmse"])
        healthy = all(health.get((model, lambda_key, fold), False) for fold in PRIMARY_FOLDS)
        item = {
            "observed_equal_fold_rmse": aggregate,
            "equal_fold_rmse_below_m2": aggregate < EQUAL_FOLD_M2_GATE,
            "k200_rmse": k200, "k200_rmse_below_m1": k200 < K200_M1_GATE,
            "all_three_folds_numerically_healthy": healthy,
        }
        item["passes"] = all((item["equal_fold_rmse_below_m2"],
            item["k200_rmse_below_m1"], healthy))
        gates[candidate] = item
        if item["passes"]:
            passing.append(candidate)
    winner = None if not passing else min(passing,
        key=lambda name: (selection.observed_aggregate_rmse[name], candidate_order.index(name)))
    advance = winner is not None
    decision = "advance_one_candidate_to_separately_frozen_confirmation" if advance \
        else "retain_registered_m2_and_stop"
    payload = _seal({
        "schema_version": REPORT_SCHEMA, "status": "complete", "exploratory": True,
        "screen_index_sha256": screen["index_sha256"],
        "audit_sha256": audit_payload["audit_sha256"],
        "parameter_counts": {"M2": 10, "M5": 11, "M6": 14},
        "locked_gates": {"equal_fold_rmse_below_m2": EQUAL_FOLD_M2_GATE,
            "k200_rmse_below_m1": K200_M1_GATE, "comparison": "strict"},
        "baseline_metrics": metrics, "candidate_metrics": candidate_metrics,
        "paired_one_standard_error_selection": selection.to_dict(),
        "candidate_gates": gates, "passing_candidates": passing,
        "selected_candidate": winner, "advance_nested_confirmation": advance,
        "decision": decision, "source_results": source_results,
        "remaining_confirmation_work": (
            "No nested manifests are emitted by this screen facade. A pass authorizes, but does not "
            "constitute, a separately frozen leakage-controlled inner/outer or prospective campaign."),
        "claim_boundary": (
            "Retrospective same-grid model development on already-inspected folds; registered M2 "
            "remains authoritative regardless of this screen outcome."),
    }, "report_sha256")
    root = Path(str(screen["output_root"]))
    json_path = root / "reports" / "screen_report.json"
    write_json_once(json_path, payload)
    lines = ["# Exploratory M5/M6 composition screen", "", f"Decision: **{decision}**", "",
        f"Selected gate-passing candidate: **{winner or 'none'}**", "",
        "| Candidate | Parameters | Equal-fold RMSE | K200 RMSE | Healthy | Pass |",
        "|---|---:|---:|---:|---|---|"]
    for candidate in candidate_order:
        model = candidate.split("@", maxsplit=1)[0]
        item = gates[candidate]
        lines.append(f"| {candidate} | {payload['parameter_counts'][model]} | "
            f"{item['observed_equal_fold_rmse']:.8f} | {item['k200_rmse']:.8f} | "
            f"{item['all_three_folds_numerically_healthy']} | {item['passes']} |")
    lines.extend(["", payload["claim_boundary"], "", payload["remaining_confirmation_work"], ""])
    markdown_path = root / "reports" / "screen_report.md"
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
    plan = commands.add_parser("plan-screen")
    plan.add_argument("--profile", type=Path, required=True)
    plan.add_argument("--component-receipt", type=Path)
    plan.add_argument("--dry-run", action="store_true")
    for name in ("emit-slurm", "status", "reduce-index"):
        command = commands.add_parser(name)
        command.add_argument("--index", type=Path, required=True)
    audits = commands.add_parser("plan-audits")
    audits.add_argument("--screen-index", type=Path, required=True)
    audit_command = commands.add_parser("audit")
    audit_command.add_argument("--screen-index", type=Path, required=True)
    audit_command.add_argument("--audit-index", type=Path, required=True)
    report = commands.add_parser("report")
    report.add_argument("--screen-index", type=Path, required=True)
    report.add_argument("--audit", type=Path, required=True)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "inspect":
        result = prepare(args.profile, dry_run=True)
    elif args.command == "prepare":
        result = prepare(args.profile, dry_run=args.dry_run)
    elif args.command == "plan-screen":
        result = plan_screen(args.profile, component_receipt_path=args.component_receipt,
            dry_run=args.dry_run)
    elif args.command == "emit-slurm":
        result = emit_slurm(args.index)
    elif args.command == "status":
        result = status(args.index)
    elif args.command == "reduce-index":
        result = reduce_index(args.index)
    elif args.command == "plan-audits":
        result = plan_audits(args.screen_index)
    elif args.command == "audit":
        result = audit(args.screen_index, args.audit_index)
    else:
        result = build_report(args.screen_index, args.audit)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
