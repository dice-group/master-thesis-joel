"""Fit preliminary Stage-1 per-language laws from completed A/B-v2 artifacts.

Realized per-language exposure is counted from retained Megatron blend indices;
planned mixture shares are never substituted. The default CLI fits A/B only;
real C/D is admitted later by the ordered readiness workflow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


SCHEMA_VERSION = 2
N_SCALE = 100_000_000.0
D_SCALE = 1_000_000_000.0
MODEL_ORDER = (
    "nd_baseline",
    "moe_language_count",
    "expert_language_interaction",
)


class Stage1FitError(ValueError):
    """Raised when an input or result violates the analysis contract."""


@dataclass(frozen=True)
class FitRow:
    trajectory_id: str
    checkpoint_id: str
    ladder: str
    experts: int
    language_count: int
    active_parameters: float
    total_tokens: float
    language: str
    adjusted_loss: float
    raw_nll: float
    self_exposure_tokens: float
    active_parameters_nonembed: float | None = None
    exact_unique_tokens: float | None = None
    unique_tokens_lower_bound: float | None = None


@dataclass(frozen=True)
class FitDataset:
    rows: tuple[FitRow, ...]
    source_paths: dict[str, str]
    source_sha256: dict[str, str]
    cache_sha256: dict[str, str]


PARAMETERS: dict[str, tuple[str, ...]] = {
    "nd_baseline": ("log_A", "alpha", "log_B", "beta"),
    "moe_language_count": (
        "log_A", "alpha", "delta", "phi_0", "log_B", "beta", "omega"
    ),
    "expert_language_interaction": (
        "log_A", "alpha", "delta", "phi_0", "phi_1", "log_B", "beta", "omega"
    ),
}

BOUNDS: dict[str, tuple[float, float]] = {
    "log_A": (-10.0, 5.0),
    "alpha": (0.01, 1.5),
    "delta": (-1.0, 1.0),
    "phi_0": (-1.0, 1.0),
    "phi_1": (-0.5, 0.5),
    "log_B": (-10.0, 5.0),
    "beta": (0.01, 1.5),
    "omega": (-1.0, 1.0),
}

DEFAULTS: dict[str, float] = {
    "log_A": math.log(0.5),
    "alpha": 0.2,
    "delta": 0.1,
    "phi_0": 0.05,
    "phi_1": -0.01,
    "log_B": math.log(0.5),
    "beta": 0.2,
    "omega": 0.1,
}


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise Stage1FitError(f"Expected JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _language_by_prefix(manifest: dict[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for language, prefixes in manifest["prefixes_by_language"].items():
        for prefix in prefixes:
            resolved = str(Path(prefix).resolve())
            if resolved in mapping:
                raise Stage1FitError(f"Duplicate tier-manifest prefix: {resolved}")
            mapping[resolved] = str(language)
    return mapping


def _resolve_training_inputs(
    evaluation_manifest_path: Path,
) -> tuple[Path, Path | None, Path | None, dict[str, Any]]:
    evaluation = _load_json(evaluation_manifest_path)
    checkpoint_root = Path(evaluation["checkpoint"]["root"]).resolve()
    run_root = checkpoint_root.parents[2]
    training_manifest_path = run_root / "training_run_manifest.json"
    training = _load_json(training_manifest_path)
    if training.get("status") != "complete":
        raise Stage1FitError(f"Incomplete training run: {training_manifest_path}")
    cache_root = checkpoint_root.parent / "dataset_cache"
    indices = sorted(cache_root.glob("*-BlendedDataset-train-dataset_index.npy"))
    descriptions = sorted(cache_root.glob("*-BlendedDataset-train-description.txt"))
    if not indices and not descriptions:
        return training_manifest_path, None, None, training
    if len(indices) != 1 or len(descriptions) != 1:
        raise Stage1FitError(f"Expected one blend index/description under {cache_root}")
    return training_manifest_path, indices[0], descriptions[0], training


def _exact_exposures(
    *,
    index_path: Path,
    description_path: Path,
    tier_manifest_path: Path,
    end_samples: int,
    sequence_length: int,
) -> dict[str, float]:
    import numpy as np

    description = _load_json(description_path)
    prefix_to_language = _language_by_prefix(_load_json(tier_manifest_path))
    dataset_paths = [
        str(Path(item["dataset_path"]).resolve()) for item in description["datasets"]
    ]
    if set(dataset_paths) != set(prefix_to_language):
        missing = sorted(set(prefix_to_language) - set(dataset_paths))
        extra = sorted(set(dataset_paths) - set(prefix_to_language))
        raise Stage1FitError(
            f"Blend/tier mismatch; missing={missing[:3]}, extra={extra[:3]}"
        )
    dataset_index = np.load(index_path, mmap_mode="r")
    if dataset_index.ndim != 1 or not 0 < end_samples <= dataset_index.size:
        raise Stage1FitError(
            f"Invalid cutoff {end_samples} for blend shape {dataset_index.shape}: {index_path}"
        )
    selected = np.asarray(dataset_index[:end_samples], dtype=np.int64)
    if selected.size and (int(selected.min()) < 0 or int(selected.max()) >= len(dataset_paths)):
        raise Stage1FitError(f"Invalid dataset ordinal in {index_path}")
    counts = np.bincount(selected, minlength=len(dataset_paths))
    exposures = {
        prefix_to_language[prefix]: float(counts[index] * sequence_length)
        for index, prefix in enumerate(dataset_paths)
    }
    if int(sum(exposures.values())) != end_samples * sequence_length:
        raise Stage1FitError(f"Exposure sum mismatch for {index_path}")
    return exposures


def build_result_dataset(
    *,
    result_root: Path,
    corpus_root: Path,
    spec_path: Path,
    expected_ladders: Sequence[str],
    expected_checkpoints: int,
    expected_trajectories: int,
    expected_rows: int,
) -> FitDataset:
    """Join one completed ladder family to exact exposure and provenance."""

    summary_path = result_root / "control" / "final_summary.json"
    corpus_manifest_path = corpus_root / "corpus" / "release_32b" / "corpus_manifest.json"
    required = (summary_path, corpus_manifest_path, spec_path)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise Stage1FitError("Missing fit inputs:\n" + "\n".join(missing))
    summary = _load_json(summary_path)
    corpus_manifest = _load_json(corpus_manifest_path)
    spec = _load_json(spec_path)
    if (
        summary.get("status") != "complete"
        or summary.get("errors")
        or summary.get("observed_results") != expected_checkpoints
    ):
        raise Stage1FitError("Stage-1 summary is incomplete or contains errors")
    if summary.get("observed_results") != summary.get("expected_results"):
        raise Stage1FitError("A/B-v2 observed/expected count mismatch")

    ladder_parameters = {
        str(item["id"]): (
            float(item["N_act"]),
            None if item.get("N_act_nonembed") is None else float(item["N_act_nonembed"]),
        )
        for item in spec["axes"]["ladders"]
    }
    if set(ladder_parameters) != set(expected_ladders):
        raise Stage1FitError(
            f"Expected ladders {sorted(expected_ladders)}, got {sorted(ladder_parameters)}"
        )
    experts_axis = tuple(int(value) for value in spec["axes"]["experts"])
    language_axis = tuple(int(value) for value in spec["axes"]["language_counts"])
    horizons = spec["training_policy"]["checkpoint_horizons_tokens"]
    expected_cells = {
        (ladder, experts, language_count, int(tokens))
        for ladder in expected_ladders
        for experts in experts_axis
        for language_count in language_axis
        for tokens in horizons[ladder]
    }
    observed_cells = [
        (
            str(item["ladder"]),
            int(item["experts"]),
            int(item["K"]),
            int(item["nominal_D_tokens"]),
        )
        for item in summary["results"]
    ]
    if len(observed_cells) != len(set(observed_cells)):
        raise Stage1FitError("Duplicate ladder/E/K/D cells in final summary")
    if set(observed_cells) != expected_cells:
        missing_cells = sorted(expected_cells - set(observed_cells))
        extra_cells = sorted(set(observed_cells) - expected_cells)
        raise Stage1FitError(
            f"Final-summary axes are incomplete or wrong; "
            f"missing={missing_cells[:3]}, extra={extra_cells[:3]}"
        )
    inventories = corpus_manifest["languages"]
    rows: list[FitRow] = []
    exposure_cache: dict[tuple[str, int], dict[str, float]] = {}
    cache_paths: set[Path] = set()
    lineage_paths: set[Path] = set()

    for result in summary["results"]:
        ladder = str(result["ladder"])
        experts = int(result["experts"])
        language_count = int(result["K"])
        actual_tokens = int(result["actual_end_tokens"])
        if int(result.get("D", -1)) != int(result["nominal_D_tokens"]):
            raise Stage1FitError(f"Nominal D mismatch in {result.get('job_id')}")
        job_id = str(result["job_id"])
        if "synthetic" in job_id.lower() or "simulat" in job_id.lower():
            raise Stage1FitError(f"Synthetic result is forbidden: {job_id}")
        if str(result.get("purpose")) != "production":
            raise Stage1FitError(f"Non-production result in final summary: {job_id}")
        if ladder not in ladder_parameters:
            raise Stage1FitError(f"Unexpected ladder {ladder!r} in {job_id}")
        job_root = result_root / "jobs" / job_id
        evaluation_manifest_path = job_root / "evaluation_manifest.json"
        report_path = job_root / "validation_report.json"
        training_manifest_path, index_path, description_path, training = (
            _resolve_training_inputs(evaluation_manifest_path)
        )
        sequence_length = int(training["metadata"]["seq_length"])
        if actual_tokens % sequence_length:
            raise Stage1FitError(f"Unaligned token count for {job_id}")
        end_samples = actual_tokens // sequence_length
        final_segment = training["metadata"]["segments"][-1]
        if (end_samples, actual_tokens) != (
            int(final_segment["actual_end_samples"]),
            int(final_segment["actual_end_tokens"]),
        ):
            raise Stage1FitError(f"Evaluation/training cutoff mismatch for {job_id}")
        tier_manifest_path = Path(training["run_cfg"]["data_manifest"]).resolve()

        if index_path is None or description_path is None:
            tier_languages = [
                str(language) for language in _load_json(tier_manifest_path)["languages"]
            ]
            if language_count != 1 or len(tier_languages) != 1:
                raise Stage1FitError(f"Missing blend index for multilingual job {job_id}")
            exposures = {tier_languages[0]: float(actual_tokens)}
        else:
            exposure_key = (str(index_path.resolve()), end_samples)
            if exposure_key not in exposure_cache:
                exposure_cache[exposure_key] = _exact_exposures(
                    index_path=index_path,
                    description_path=description_path,
                    tier_manifest_path=tier_manifest_path,
                    end_samples=end_samples,
                    sequence_length=sequence_length,
                )
            exposures = exposure_cache[exposure_key]
            cache_paths.update((index_path.resolve(), description_path.resolve()))
        if len(exposures) != language_count:
            raise Stage1FitError(
                f"Expected K={language_count}, got {len(exposures)} exposures for {job_id}"
            )

        lineage_paths.update(
            (
                training_manifest_path.resolve(),
                tier_manifest_path,
                evaluation_manifest_path.resolve(),
                report_path.resolve(),
            )
        )
        report = _load_json(report_path)
        trained = [item for item in report["languages"] if item.get("role") == "trained"]
        trained_languages = {str(item["language"]) for item in trained}
        if trained_languages != set(exposures):
            raise Stage1FitError(f"Loss/exposure language mismatch for {job_id}")
        trajectory_id = f"{ladder}:E{experts}:K{language_count}"
        for item in trained:
            language = str(item["language"])
            inventory = inventories[language]
            exact = inventory.get("exact_unique_language_tokens_including_eod")
            lower = inventory.get("observed_unique_language_tokens_lower_bound_including_eod")
            rows.append(
                FitRow(
                    trajectory_id=trajectory_id,
                    checkpoint_id=job_id,
                    ladder=ladder,
                    experts=experts,
                    language_count=language_count,
                    active_parameters=ladder_parameters[ladder][0],
                    active_parameters_nonembed=ladder_parameters[ladder][1],
                    total_tokens=float(actual_tokens),
                    language=language,
                    adjusted_loss=float(item["atlas_tao_unigram_adjusted_loss"]),
                    raw_nll=float(item["raw_nll"]),
                    self_exposure_tokens=exposures[language],
                    exact_unique_tokens=None if exact is None else float(exact),
                    unique_tokens_lower_bound=None if lower is None else float(lower),
                )
            )

    if (
        len({row.checkpoint_id for row in rows}) != expected_checkpoints
        or len({row.trajectory_id for row in rows}) != expected_trajectories
        or len(rows) != expected_rows
    ):
        raise Stage1FitError(
            f"Expected {expected_checkpoints} checkpoints/{expected_trajectories} "
            f"trajectories/{expected_rows} rows; got "
            f"{len({row.checkpoint_id for row in rows})}/"
            f"{len({row.trajectory_id for row in rows})}/{len(rows)}"
        )
    source_paths = {
        "final_summary": str(summary_path.resolve()),
        "corpus_manifest": str(corpus_manifest_path.resolve()),
        "study_spec": str(spec_path.resolve()),
    }
    source_sha256 = {key: _sha256(Path(path)) for key, path in source_paths.items()}
    lineage_digest = hashlib.sha256()
    for path in sorted(lineage_paths):
        lineage_digest.update(str(path).encode())
        lineage_digest.update(_sha256(path).encode())
    source_sha256["joined_lineage_manifest_set"] = lineage_digest.hexdigest()
    return FitDataset(
        rows=tuple(rows),
        source_paths=source_paths,
        source_sha256=source_sha256,
        cache_sha256={str(path): _sha256(path) for path in sorted(cache_paths)},
    )


def build_ab_v2_dataset(
    *, result_root: Path, corpus_root: Path, spec_path: Path
) -> FitDataset:
    """Build the completed 176-checkpoint A/B-v2 analysis dataset."""

    return build_result_dataset(
        result_root=result_root,
        corpus_root=corpus_root,
        spec_path=spec_path,
        expected_ladders=("A", "B"),
        expected_checkpoints=176,
        expected_trajectories=32,
        expected_rows=11_572,
    )


def saturation(exposure: Any, pool: Any, rate: float):
    """ATLAS repetition curve; rate=0 is the exact no-repetition limit."""

    import numpy as np

    exposure_array = np.asarray(exposure, dtype=float)
    pool_array = np.asarray(pool, dtype=float)
    if rate < 0 or np.any(pool_array <= 0) or np.any(exposure_array < 0):
        raise Stage1FitError("Saturation requires rate>=0, pool>0, exposure>=0")
    if rate == 0:
        return exposure_array.copy()
    repeated = pool_array * (
        1 + (1 - np.exp(-rate * (exposure_array / pool_array - 1))) / rate
    )
    return np.where(exposure_array <= pool_array, exposure_array, repeated)


def _row_arrays(rows: Sequence[FitRow], *, parameter_basis: str = "full"):
    import numpy as np

    if parameter_basis not in {"full", "nonembed"}:
        raise Stage1FitError(f"Unknown active-parameter basis {parameter_basis!r}")
    if parameter_basis == "nonembed" and any(
        row.active_parameters_nonembed is None for row in rows
    ):
        raise Stage1FitError("Non-embedding active parameters are missing")
    active = [
        row.active_parameters
        if parameter_basis == "full"
        else float(row.active_parameters_nonembed)
        for row in rows
    ]
    return {
        "y": np.asarray([row.adjusted_loss for row in rows]),
        "n": np.asarray(active) / N_SCALE,
        "e": np.asarray([row.experts for row in rows]),
        "k": np.asarray([row.language_count for row in rows]),
        "d": np.asarray([row.self_exposure_tokens / D_SCALE for row in rows]),
    }


def _balanced_weights(rows: Sequence[FitRow]):
    import numpy as np

    counts: dict[str, int] = {}
    for row in rows:
        counts[row.trajectory_id] = counts.get(row.trajectory_id, 0) + 1
    weights = np.asarray(
        [1 / (len(counts) * counts[row.trajectory_id]) for row in rows]
    )
    return weights / float(weights.mean())


def _params(names: Sequence[str], values: Sequence[float]) -> dict[str, float]:
    return {name: float(value) for name, value in zip(names, values)}


def _base_prediction(
    model: str,
    values: Sequence[float],
    rows: Sequence[FitRow],
    *,
    parameter_basis: str = "full",
):
    import numpy as np

    if model not in PARAMETERS:
        raise Stage1FitError(f"Unknown model {model!r}")
    data = _row_arrays(rows, parameter_basis=parameter_basis)
    p = _params(PARAMETERS[model], values)
    k_exponent = p.get("phi_0", 0) + p.get("phi_1", 0) * np.log(data["e"])
    capacity = (
        math.exp(p["log_A"])
        * data["e"] ** -p.get("delta", 0)
        * data["k"] ** k_exponent
        * data["n"] ** -p["alpha"]
    )
    data_term = (
        math.exp(p["log_B"])
        * data["e"] ** -p.get("omega", 0)
        * data["d"] ** -p["beta"]
    )
    return capacity + data_term


def _profile_intercepts(
    rows: Sequence[FitRow],
    base: Any,
    weights: Any,
    *,
    objective: str = "ols",
    huber_scale: float = 0.05,
) -> dict[str, float]:
    import numpy as np

    if objective not in {"ols", "huber"}:
        raise Stage1FitError(f"Unknown fit objective {objective!r}")
    if huber_scale <= 0:
        raise Stage1FitError("Huber scale must be positive")
    values: dict[str, list[tuple[float, float]]] = {}
    for row, prediction, weight in zip(rows, base, weights):
        values.setdefault(row.language, []).append(
            (row.adjusted_loss - float(prediction), float(weight))
        )
    intercepts: dict[str, float] = {}
    for language, observations in values.items():
        residuals = np.asarray([item[0] for item in observations])
        base_weights = np.asarray([item[1] for item in observations])
        location = float(np.average(residuals, weights=base_weights))
        if objective == "huber":
            for _ in range(12):
                distance = np.abs(residuals - location)
                robust = np.minimum(1.0, huber_scale / np.maximum(distance, 1e-12))
                updated = float(np.average(residuals, weights=base_weights * robust))
                if abs(updated - location) < 1e-10:
                    break
                location = updated
        intercepts[language] = location
    return intercepts


def predict_with_intercepts(
    model: str,
    values: Sequence[float],
    rows: Sequence[FitRow],
    intercepts: dict[str, float],
    *,
    parameter_basis: str = "full",
):
    import numpy as np

    missing = sorted({row.language for row in rows if row.language not in intercepts})
    if missing:
        raise Stage1FitError(f"Missing {len(missing)} fitted language floors: {missing[:5]}")
    return _base_prediction(
        model, values, rows, parameter_basis=parameter_basis
    ) + np.asarray(
        [intercepts[row.language] for row in rows]
    )


def _initial_points(model: str, starts: int, seed: int):
    import numpy as np

    names = PARAMETERS[model]
    lower = np.asarray([BOUNDS[name][0] for name in names])
    upper = np.asarray([BOUNDS[name][1] for name in names])
    points = [np.asarray([DEFAULTS[name] for name in names])]
    generator = np.random.default_rng(seed)
    points.extend(generator.uniform(lower, upper) for _ in range(max(0, starts - 1)))
    return lower, upper, points


def fit_candidate(
    model: str,
    rows: Sequence[FitRow],
    *,
    starts: int = 16,
    seed: int = 20260721,
    max_nfev: int = 4_000,
    parameter_basis: str = "full",
    objective: str = "ols",
    huber_scale: float = 0.05,
) -> dict[str, Any]:
    import numpy as np
    from scipy.optimize import least_squares

    if not rows:
        raise Stage1FitError("Cannot fit empty rows")
    weights = _balanced_weights(rows)
    y = np.asarray([row.adjusted_loss for row in rows])
    lower, upper, points = _initial_points(model, starts, seed)
    attempts: list[dict[str, Any]] = []
    best: tuple[tuple[int, float], float, Any, dict[str, float]] | None = None

    def residual(values):
        base = _base_prediction(model, values, rows, parameter_basis=parameter_basis)
        intercepts = _profile_intercepts(
            rows, base, weights, objective=objective, huber_scale=huber_scale
        )
        prediction = base + np.asarray([intercepts[row.language] for row in rows])
        return np.sqrt(weights) * (prediction - y)

    for index, initial in enumerate(points):
        result = least_squares(
            residual,
            initial,
            bounds=(lower, upper),
            max_nfev=max_nfev,
            x_scale="jac",
            loss="linear" if objective == "ols" else "huber",
            f_scale=huber_scale,
        )
        base = _base_prediction(model, result.x, rows, parameter_basis=parameter_basis)
        intercepts = _profile_intercepts(
            rows, base, weights, objective=objective, huber_scale=huber_scale
        )
        prediction = base + np.asarray([intercepts[row.language] for row in rows])
        rmse = float(np.sqrt(np.average((prediction - y) ** 2, weights=weights)))
        objective_cost = float(result.cost)
        attempts.append(
            {
                "index": index,
                "success": bool(result.success),
                "nfev": int(result.nfev),
                "weighted_rmse": rmse,
                "objective_cost": objective_cost,
                "parameters": _params(PARAMETERS[model], result.x),
            }
        )
        rank = (0 if result.success else 1, objective_cost)
        if best is None or rank < best[0]:
            best = (rank, rmse, result, intercepts)
    assert best is not None
    rank, rmse, result, intercepts = best
    objective_cost = rank[1]
    singular = np.linalg.svd(result.jac, compute_uv=False)
    condition = float("inf") if not singular.size or singular[-1] <= 0 else float(singular[0] / singular[-1])
    boundary = [
        name
        for name, value, low, high in zip(PARAMETERS[model], result.x, lower, upper)
        if min(value - low, high - value) <= 1e-4 * max(1, high - low)
    ]
    return {
        "model": model,
        "parameter_basis": parameter_basis,
        "objective": objective,
        "huber_scale": huber_scale if objective == "huber" else None,
        "parameter_names": list(PARAMETERS[model]),
        "parameters": _params(PARAMETERS[model], result.x),
        "language_intercepts": intercepts,
        "weighted_rmse": rmse,
        "objective_cost": objective_cost,
        "rows": len(rows),
        "trajectories": len({row.trajectory_id for row in rows}),
        "languages": len(intercepts),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "jacobian_condition": condition,
        "boundary_parameters": boundary,
        "attempts": attempts,
    }


def evaluate_fit(
    fit: dict[str, Any],
    rows: Sequence[FitRow],
    *,
    parameter_basis: str | None = None,
) -> dict[str, Any]:
    import numpy as np

    known = [row for row in rows if row.language in fit["language_intercepts"]]
    if not known:
        raise Stage1FitError("No known languages in holdout")
    weights = _balanced_weights(known)
    prediction = predict_with_intercepts(
        fit["model"],
        [fit["parameters"][name] for name in fit["parameter_names"]],
        known,
        fit["language_intercepts"],
        parameter_basis=parameter_basis or fit.get("parameter_basis", "full"),
    )
    y = np.asarray([row.adjusted_loss for row in known])
    return {
        "rows": len(known),
        "excluded_unseen_language_rows": len(rows) - len(known),
        "trajectories": len({row.trajectory_id for row in known}),
        "languages": len({row.language for row in known}),
        "weighted_rmse": float(np.sqrt(np.average((prediction - y) ** 2, weights=weights))),
        "mean_error": float(np.average(prediction - y, weights=weights)),
    }


def structured_splits(rows: Sequence[FitRow]) -> dict[str, tuple[list[FitRow], list[FitRow]]]:
    max_tokens: dict[str, float] = {}
    for row in rows:
        max_tokens[row.trajectory_id] = max(max_tokens.get(row.trajectory_id, 0), row.total_tokens)
    terminal = [row for row in rows if row.total_tokens == max_tokens[row.trajectory_id]]
    terminal_ids = {id(row) for row in terminal}
    splits: dict[str, tuple[list[FitRow], list[FitRow]]] = {
        "terminal_D": ([row for row in rows if id(row) not in terminal_ids], terminal)
    }
    for experts in (4, 16, 32):
        test = [row for row in rows if row.experts == experts]
        test_ids = {id(row) for row in test}
        splits[f"E{experts}"] = ([row for row in rows if id(row) not in test_ids], test)
    common = {row.language for row in rows if row.language_count == 50}
    splits["K200_common_K50_languages"] = (
        [row for row in rows if row.language_count != 200],
        [row for row in rows if row.language_count == 200 and row.language in common],
    )
    return splits


def fit_candidate_ladder(
    dataset: FitDataset,
    *,
    starts: int,
    seed: int,
    max_nfev: int,
    parameter_basis: str = "full",
    objective: str = "ols",
    huber_scale: float = 0.05,
) -> dict[str, Any]:
    splits = structured_splits(dataset.rows)
    candidates: dict[str, Any] = {}
    for model_index, model in enumerate(MODEL_ORDER):
        full = fit_candidate(
            model,
            dataset.rows,
            starts=starts,
            seed=seed + 1000 * model_index,
            max_nfev=max_nfev,
            parameter_basis=parameter_basis,
            objective=objective,
            huber_scale=huber_scale,
        )
        holdouts: dict[str, Any] = {}
        for split_index, (name, (train, test)) in enumerate(splits.items()):
            split_fit = fit_candidate(
                model,
                train,
                starts=starts,
                seed=seed + 1000 * model_index + 100 * (split_index + 1),
                max_nfev=max_nfev,
                parameter_basis=parameter_basis,
                objective=objective,
                huber_scale=huber_scale,
            )
            holdouts[name] = {
                "train": {"rows": len(train), "weighted_rmse": split_fit["weighted_rmse"]},
                "fit_diagnostics": {
                    "optimizer_success": split_fit["optimizer_success"],
                    "jacobian_condition": split_fit["jacobian_condition"],
                    "boundary_parameters": split_fit["boundary_parameters"],
                },
                "test": evaluate_fit(split_fit, test),
            }
        score = sum(value["test"]["weighted_rmse"] for value in holdouts.values()) / len(holdouts)
        candidates[model] = {
            "full_fit": full,
            "holdouts": holdouts,
            "mean_holdout_rmse": score,
        }
    best = min(value["mean_holdout_rmse"] for value in candidates.values())
    eligible = [
        model for model in MODEL_ORDER if candidates[model]["mean_holdout_rmse"] <= 1.05 * best
    ]
    return {
        "selection_rule": (
            "Choose the simplest model within 5% of the lowest mean trajectory-balanced "
            "RMSE over terminal-D, E4, E16, E32, and K200-common-language holdouts; "
            "selection remains preliminary until the frozen simulation-recovery gate passes."
        ),
        "fit_settings": {
            "starts": starts,
            "seed": seed,
            "max_nfev": max_nfev,
            "parameter_basis": parameter_basis,
            "objective": objective,
            "huber_scale": huber_scale if objective == "huber" else None,
        },
        "selected_preliminary_model": eligible[0],
        "best_mean_holdout_rmse": best,
        "candidates": candidates,
    }


def dataset_summary(dataset: FitDataset) -> dict[str, Any]:
    exact = {row.language for row in dataset.rows if row.exact_unique_tokens is not None}
    censored = {row.language for row in dataset.rows if row.exact_unique_tokens is None}
    crossings = sum(
        row.exact_unique_tokens is None
        and row.unique_tokens_lower_bound is not None
        and row.self_exposure_tokens > row.unique_tokens_lower_bound
        for row in dataset.rows
    )
    return {
        "rows": len(dataset.rows),
        "trajectories": len({row.trajectory_id for row in dataset.rows}),
        "checkpoints": len({row.checkpoint_id for row in dataset.rows}),
        "languages": len({row.language for row in dataset.rows}),
        "loss_range": [min(row.adjusted_loss for row in dataset.rows), max(row.adjusted_loss for row in dataset.rows)],
        "exposure_semantics": (
            "exact realized sequence counts from retained Megatron BlendedDataset train "
            "dataset_index prefixes, multiplied by sequence length; K1 equals total tokens"
        ),
        "exact_unique_inventory_languages": len(exact),
        "censored_unique_inventory_languages": len(censored),
        "censored_inventory_row_crossings": int(crossings),
        "atlas_repetition_status": "deferred because censored U is crossed in observed rows",
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def fit_contract(*, starts: int, seed: int, max_nfev: int) -> dict[str, Any]:
    """Return the machine-readable primary analysis contract."""

    return {
        "candidate_order": list(MODEL_ORDER),
        "selection_tolerance_fraction": 0.05,
        "parameter_basis": "full_active_parameters_including_embeddings",
        "expert_basis": "raw_expert_count",
        "response": "per_language_atlas_tao_unigram_adjusted_validation_loss",
        "weighting": "equal_total_weight_per_training_trajectory",
        "objective": "bounded_trajectory_balanced_ols",
        "language_effects": "profiled_unconstrained_fixed_intercepts",
        "optimizer": "scipy.optimize.least_squares",
        "starts": starts,
        "seed": seed,
        "max_nfev": max_nfev,
        "scales": {"active_parameters": N_SCALE, "language_exposure_tokens": D_SCALE},
        "bounds": {name: list(bounds) for name, bounds in BOUNDS.items()},
        "code_sha256": _sha256(Path(__file__).resolve()),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument(
        "--spec", type=Path,
        default=Path("configs/scaling_law/multilingual_moe_ab_v2/study_spec.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--starts", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--max-nfev", type=int, default=4_000)
    args = parser.parse_args(argv)
    if args.starts < 2:
        raise SystemExit("--starts must be at least 2")
    dataset = build_ab_v2_dataset(
        result_root=args.result_root, corpus_root=args.corpus_root, spec_path=args.spec
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "method_id": "stage1_per_language_candidate_ladder_v2",
        "scope": "A/B-v2 only; C/D remains untouched out-of-sample evidence",
        "dataset": dataset_summary(dataset),
        "source_paths": dataset.source_paths,
        "source_sha256": dataset.source_sha256,
        "cache_sha256": dataset.cache_sha256,
        "fit_contract": fit_contract(
            starts=args.starts, seed=args.seed, max_nfev=args.max_nfev
        ),
        "fit": fit_candidate_ladder(
            dataset, starts=args.starts, seed=args.seed, max_nfev=args.max_nfev
        ),
    }
    write_json(args.output, payload)
    print(f"Wrote Stage-1 candidate ladder to {args.output}")
    print(f"Selected preliminary model: {payload['fit']['selected_preliminary_model']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
