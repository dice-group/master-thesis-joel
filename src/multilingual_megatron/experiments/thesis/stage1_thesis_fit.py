"""Fit the current Stage-1 thesis scaling law to the A--D data release.

This module is intentionally separate from :mod:`stage1_scaling_fit`, whose
code hash is part of the frozen A/B model-selection receipt.  The model here
matches the equation in ``thesis/chapters/40_approach.tex``:

    L_t = L_inf,t
          + A_t E^delta K^phi(E) / N_act^alpha(E)
          + B_t E^omega K^psi(E) / D_t^beta(E).

The language-specific ``L_inf,t``, ``A_t``, and ``B_t`` coefficients are
profiled exactly for every trial set of global exponents.  ``A_t`` and ``B_t``
are constrained to be non-negative.  Results from this post-outcome model are
exploratory unless a separate protocol explicitly promotes them.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from multilingual_megatron.experiments.thesis.stage1_scaling_fit import (
    D_SCALE,
    N_SCALE,
    FitDataset,
    FitRow,
    Stage1FitError,
)


MODEL_ORDER = ("thesis_main_effects", "thesis_full_interactions")
E_MAX = 32.0
LOG_E_MAX = math.log(E_MAX)

OPTIMIZATION_PARAMETERS: dict[str, tuple[str, ...]] = {
    "thesis_main_effects": (
        "delta",
        "alpha_0",
        "alpha_E32",
        "phi_0",
        "omega",
        "beta_0",
        "beta_E32",
        "psi_0",
    ),
    "thesis_full_interactions": (
        "delta",
        "alpha_0",
        "alpha_E32",
        "phi_0",
        "phi_1",
        "omega",
        "beta_0",
        "beta_E32",
        "psi_0",
        "psi_1",
    ),
}

BOUNDS: dict[str, tuple[float, float]] = {
    "delta": (-1.0, 1.0),
    "alpha_0": (0.01, 1.5),
    "alpha_E32": (0.01, 1.5),
    "phi_0": (-1.0, 1.0),
    "phi_1": (-0.5, 0.5),
    "omega": (-1.0, 1.0),
    "beta_0": (0.01, 1.5),
    "beta_E32": (0.01, 1.5),
    "psi_0": (-1.0, 1.0),
    "psi_1": (-0.5, 0.5),
}

DEFAULTS: dict[str, float] = {
    "delta": -0.1,
    "alpha_0": 0.25,
    "alpha_E32": 0.25,
    "phi_0": 0.05,
    "phi_1": 0.0,
    "omega": -0.05,
    "beta_0": 0.1,
    "beta_E32": 0.1,
    "psi_0": 0.0,
    "psi_1": 0.0,
}


@dataclass(frozen=True)
class _FitArrays:
    y: Any
    log_n: Any
    log_e: Any
    log_k: Any
    log_d: Any
    weights: Any
    language_indices: dict[str, Any]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_release_dataset(
    release_root: Path,
    *,
    ladders: Sequence[str] = ("A", "B", "C", "D"),
) -> FitDataset:
    """Load fit rows from the validated central A--D Parquet release."""

    import numpy as np
    import pandas as pd

    tables = release_root / "tables"
    paths = {
        name: tables / f"{name}.parquet"
        for name in ("readouts", "validation_language", "data_exposure", "model_configs")
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise Stage1FitError("Missing release tables:\n" + "\n".join(missing))

    requested = tuple(str(value) for value in ladders)
    if not requested or len(requested) != len(set(requested)):
        raise Stage1FitError("Requested ladders must be unique and non-empty")

    readouts = pd.read_parquet(
        paths["readouts"],
        columns=[
            "readout_id",
            "trajectory_id",
            "ladder",
            "experts",
            "language_count",
            "actual_tokens",
            "trained_language_count",
            "primary_metric_name",
            "provenance_class",
        ],
    )
    readouts = readouts.loc[readouts["ladder"].isin(requested)].copy()
    if set(readouts["ladder"]) != set(requested):
        raise Stage1FitError(
            f"Requested ladders {sorted(requested)}, found {sorted(set(readouts['ladder']))}"
        )
    if not readouts["readout_id"].is_unique:
        raise Stage1FitError("Release readout IDs are not unique")
    if not readouts["primary_metric_name"].eq(
        "trained_equal_language_atlas_tao_unigram_adjusted_loss"
    ).all():
        raise Stage1FitError("Release primary validation metric changed")
    if not readouts["provenance_class"].eq("observed").all():
        raise Stage1FitError("Non-observed readout entered the fit release")

    readout_ids = set(readouts["readout_id"])
    validation = pd.read_parquet(
        paths["validation_language"],
        columns=[
            "readout_id",
            "trajectory_id",
            "ladder",
            "experts",
            "language_count",
            "actual_tokens",
            "language",
            "metric_role",
            "raw_nll",
            "atlas_tao_unigram_adjusted_loss",
            "provenance_class",
        ],
    )
    validation = validation.loc[
        validation["readout_id"].isin(readout_ids)
        & validation["metric_role"].eq("trained")
    ].copy()
    exposure = pd.read_parquet(
        paths["data_exposure"],
        columns=[
            "readout_id",
            "language",
            "metric_role",
            "realized_self_exposure_tokens",
            "exact_unique_language_tokens_including_eod",
            "unique_language_tokens_lower_bound_including_eod",
            "provenance_class",
        ],
    )
    exposure = exposure.loc[
        exposure["readout_id"].isin(readout_ids)
        & exposure["metric_role"].eq("trained")
    ].copy()
    key = ["readout_id", "language"]
    if validation.duplicated(key).any() or exposure.duplicated(key).any():
        raise Stage1FitError("Duplicate trained-language rows in the release")
    if set(validation["readout_id"]) != readout_ids or set(exposure["readout_id"]) != readout_ids:
        raise Stage1FitError("Validation/exposure tables do not cover every readout")
    if not validation["provenance_class"].eq("observed").all():
        raise Stage1FitError("Non-observed language validation entered the fit")
    if not exposure["provenance_class"].eq("observed").all():
        raise Stage1FitError("Non-observed language exposure entered the fit")

    counts = validation.groupby("readout_id", observed=True).size()
    expected_counts = readouts.set_index("readout_id")["trained_language_count"]
    if not counts.reindex(expected_counts.index).eq(expected_counts).all():
        raise Stage1FitError("Trained-language row counts disagree with readout metadata")

    joined = validation.merge(
        exposure.drop(columns=["metric_role", "provenance_class"]),
        on=key,
        how="inner",
        validate="one_to_one",
    )
    models = pd.read_parquet(
        paths["model_configs"],
        columns=[
            "ladder",
            "experts",
            "declared_active_parameters",
            "declared_active_nonembedding_parameters",
        ],
    )
    models = models.loc[models["ladder"].isin(requested)].copy()
    if models.duplicated(["ladder", "experts"]).any():
        raise Stage1FitError("Model configuration keys are not unique")
    joined = joined.merge(
        models,
        on=["ladder", "experts"],
        how="left",
        validate="many_to_one",
    )
    numeric = [
        "actual_tokens",
        "raw_nll",
        "atlas_tao_unigram_adjusted_loss",
        "realized_self_exposure_tokens",
        "declared_active_parameters",
        "declared_active_nonembedding_parameters",
    ]
    if joined[numeric].isna().any().any() or not np.isfinite(
        joined[numeric].to_numpy(dtype=float)
    ).all():
        raise Stage1FitError("Release fit inputs contain missing or non-finite values")
    if (joined["realized_self_exposure_tokens"] <= 0).any():
        raise Stage1FitError("Release contains non-positive realized language exposure")

    joined = joined.sort_values(
        ["ladder", "experts", "language_count", "actual_tokens", "language"]
    )

    def optional_float(value: Any) -> float | None:
        return None if pd.isna(value) else float(value)

    rows = tuple(
        FitRow(
            trajectory_id=str(item.trajectory_id),
            checkpoint_id=str(item.readout_id),
            ladder=str(item.ladder),
            experts=int(item.experts),
            language_count=int(item.language_count),
            active_parameters=float(item.declared_active_parameters),
            active_parameters_nonembed=float(item.declared_active_nonembedding_parameters),
            total_tokens=float(item.actual_tokens),
            language=str(item.language),
            adjusted_loss=float(item.atlas_tao_unigram_adjusted_loss),
            raw_nll=float(item.raw_nll),
            self_exposure_tokens=float(item.realized_self_exposure_tokens),
            exact_unique_tokens=optional_float(
                item.exact_unique_language_tokens_including_eod
            ),
            unique_tokens_lower_bound=optional_float(
                item.unique_language_tokens_lower_bound_including_eod
            ),
        )
        for item in joined.itertuples(index=False)
    )
    return FitDataset(
        rows=rows,
        source_paths={name: str(path.resolve()) for name, path in paths.items()},
        source_sha256={name: _sha256(path) for name, path in paths.items()},
        cache_sha256={},
    )


def _balanced_weights(rows: Sequence[FitRow]):
    import numpy as np

    counts: dict[str, int] = {}
    for row in rows:
        counts[row.trajectory_id] = counts.get(row.trajectory_id, 0) + 1
    weights = np.asarray(
        [1.0 / (len(counts) * counts[row.trajectory_id]) for row in rows]
    )
    return weights / float(weights.mean())


def _prepare_arrays(
    rows: Sequence[FitRow], *, parameter_basis: str = "full"
) -> _FitArrays:
    import numpy as np

    if parameter_basis not in {"full", "nonembed"}:
        raise Stage1FitError(f"Unknown active-parameter basis {parameter_basis!r}")
    if parameter_basis == "nonembed" and any(
        row.active_parameters_nonembed is None for row in rows
    ):
        raise Stage1FitError("Non-embedding active parameters are missing")
    active = np.asarray(
        [
            row.active_parameters
            if parameter_basis == "full"
            else float(row.active_parameters_nonembed)
            for row in rows
        ],
        dtype=float,
    )
    experts = np.asarray([row.experts for row in rows], dtype=float)
    languages = np.asarray([row.language_count for row in rows], dtype=float)
    exposure = np.asarray([row.self_exposure_tokens for row in rows], dtype=float)
    if np.any(active <= 0) or np.any(experts <= 0) or np.any(languages <= 0):
        raise Stage1FitError("N, E, and K must be positive")
    if np.any(exposure <= 0):
        raise Stage1FitError("D_t must be positive")
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(row.language, []).append(index)
    return _FitArrays(
        y=np.asarray([row.adjusted_loss for row in rows], dtype=float),
        log_n=np.log(active / N_SCALE),
        log_e=np.log(experts),
        log_k=np.log(languages),
        log_d=np.log(exposure / D_SCALE),
        weights=_balanced_weights(rows),
        language_indices={
            language: np.asarray(indices, dtype=int)
            for language, indices in groups.items()
        },
    )


def _reported_parameters(
    model: str, names: Sequence[str], values: Sequence[float]
) -> dict[str, float]:
    internal = {name: float(value) for name, value in zip(names, values)}
    return {
        "alpha_0": internal["alpha_0"],
        "alpha_1": (internal["alpha_E32"] - internal["alpha_0"]) / LOG_E_MAX,
        "beta_0": internal["beta_0"],
        "beta_1": (internal["beta_E32"] - internal["beta_0"]) / LOG_E_MAX,
        "delta": internal["delta"],
        "omega": internal["omega"],
        "phi_0": internal["phi_0"],
        "phi_1": internal.get("phi_1", 0.0),
        "psi_0": internal["psi_0"],
        "psi_1": internal.get("psi_1", 0.0),
    }


def _basis_from_parameters(parameters: dict[str, float], arrays: _FitArrays):
    import numpy as np

    alpha = parameters["alpha_0"] + parameters["alpha_1"] * arrays.log_e
    beta = parameters["beta_0"] + parameters["beta_1"] * arrays.log_e
    phi = parameters["phi_0"] + parameters["phi_1"] * arrays.log_e
    psi = parameters["psi_0"] + parameters["psi_1"] * arrays.log_e
    capacity = np.exp(
        parameters["delta"] * arrays.log_e
        + phi * arrays.log_k
        - alpha * arrays.log_n
    )
    data = np.exp(
        parameters["omega"] * arrays.log_e
        + psi * arrays.log_k
        - beta * arrays.log_d
    )
    return capacity, data


def _profile_language_coefficients(
    arrays: _FitArrays,
    capacity: Any,
    data: Any,
    *,
    objective: str = "ols",
    huber_scale: float = 0.05,
    robust_iterations: int = 12,
    robust_tolerance: float = 1e-10,
) -> tuple[Any, dict[str, dict[str, float]], dict[str, int]]:
    """Profile intercept and two non-negative slopes by active-set enumeration.

    The Huber sensitivity uses iteratively reweighted least squares inside the
    variable-projection step. The primary OLS path is unchanged.
    """

    import numpy as np

    if objective not in {"ols", "huber"}:
        raise Stage1FitError(f"Unknown fit objective {objective!r}")
    if huber_scale <= 0:
        raise Stage1FitError("Huber scale must be positive")
    if robust_iterations < 1:
        raise Stage1FitError("At least one robust profiling iteration is required")

    def solve_active_set(y: Any, x: Any, z: Any, weights: Any):
        weight_sum = float(weights.sum())
        y_mean = float(np.dot(weights, y) / weight_sum)
        x_mean = float(np.dot(weights, x) / weight_sum)
        z_mean = float(np.dot(weights, z) / weight_sum)
        y_centered = y - y_mean
        x_centered = x - x_mean
        z_centered = z - z_mean
        g_xx = float(np.dot(weights, x_centered * x_centered))
        g_zz = float(np.dot(weights, z_centered * z_centered))
        g_xz = float(np.dot(weights, x_centered * z_centered))
        r_x = float(np.dot(weights, x_centered * y_centered))
        r_z = float(np.dot(weights, z_centered * y_centered))
        candidates: list[tuple[float, float, str]] = []
        determinant = g_xx * g_zz - g_xz * g_xz
        if determinant > 1e-14 * max(1.0, g_xx * g_zz):
            a_value = (r_x * g_zz - r_z * g_xz) / determinant
            b_value = (r_z * g_xx - r_x * g_xz) / determinant
            if a_value >= 0 and b_value >= 0:
                candidates.append((a_value, b_value, "A_and_B"))
        candidates.extend(
            [
                (max(0.0, r_x / g_xx) if g_xx > 0 else 0.0, 0.0, "A_only"),
                (0.0, max(0.0, r_z / g_zz) if g_zz > 0 else 0.0, "B_only"),
                (0.0, 0.0, "intercept_only"),
            ]
        )
        best: tuple[float, float, float, float, str, Any] | None = None
        for a_value, b_value, pattern in candidates:
            intercept = y_mean - a_value * x_mean - b_value * z_mean
            fitted = intercept + a_value * x + b_value * z
            sse = float(np.dot(weights, (fitted - y) ** 2))
            candidate = (sse, intercept, a_value, b_value, pattern, fitted)
            if best is None or candidate[0] < best[0]:
                best = candidate
        assert best is not None
        return best

    prediction = np.empty_like(arrays.y)
    coefficients: dict[str, dict[str, float]] = {}
    patterns = {"A_and_B": 0, "A_only": 0, "B_only": 0, "intercept_only": 0}
    for language, indices in arrays.language_indices.items():
        y = arrays.y[indices]
        x = capacity[indices]
        z = data[indices]
        base_weights = arrays.weights[indices]
        robust_weights = np.ones_like(base_weights)
        best = solve_active_set(y, x, z, base_weights)
        if objective == "huber":
            previous = np.asarray(best[1:4], dtype=float)
            for _ in range(robust_iterations):
                residual = best[5] - y
                robust_weights = np.minimum(
                    1.0,
                    huber_scale / np.maximum(np.abs(residual), 1e-12),
                )
                best = solve_active_set(y, x, z, base_weights * robust_weights)
                current = np.asarray(best[1:4], dtype=float)
                if float(np.max(np.abs(current - previous))) < robust_tolerance:
                    break
                previous = current
        _, intercept, a_value, b_value, pattern, fitted = best
        prediction[indices] = fitted
        coefficients[language] = {
            "L_inf": float(intercept),
            "A": float(a_value),
            "B": float(b_value),
        }
        patterns[pattern] += 1
    return prediction, coefficients, patterns


def _metrics(
    rows: Sequence[FitRow], y: Any, prediction: Any, weights: Any
) -> dict[str, float]:
    import numpy as np

    residual = prediction - y
    mean_y = float(np.average(y, weights=weights))
    total = float(np.dot(weights, (y - mean_y) ** 2))
    within = np.empty_like(y)
    by_language: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_language.setdefault(row.language, []).append(index)
    for indices in by_language.values():
        group = np.asarray(indices, dtype=int)
        within[group] = y[group] - np.average(y[group], weights=weights[group])
    within_total = float(np.dot(weights, within**2))
    error = float(np.dot(weights, residual**2))
    return {
        "weighted_rmse": float(np.sqrt(np.average(residual**2, weights=weights))),
        "weighted_mae": float(np.average(np.abs(residual), weights=weights)),
        "weighted_mean_error": float(np.average(residual, weights=weights)),
        "weighted_r2": 1.0 - error / total if total > 0 else float("nan"),
        "weighted_within_language_r2": (
            1.0 - error / within_total if within_total > 0 else float("nan")
        ),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
    }


def effective_exponents(parameters: dict[str, float]) -> dict[str, dict[str, float]]:
    return {
        f"E{experts}": {
            "alpha": parameters["alpha_0"] + parameters["alpha_1"] * math.log(experts),
            "beta": parameters["beta_0"] + parameters["beta_1"] * math.log(experts),
            "phi": parameters["phi_0"] + parameters["phi_1"] * math.log(experts),
            "psi": parameters["psi_0"] + parameters["psi_1"] * math.log(experts),
        }
        for experts in (1, 4, 16, 32)
    }


def _initial_points(model: str, starts: int, seed: int):
    import numpy as np

    if model not in OPTIMIZATION_PARAMETERS:
        raise Stage1FitError(f"Unknown thesis model {model!r}")
    names = OPTIMIZATION_PARAMETERS[model]
    lower = np.asarray([BOUNDS[name][0] for name in names], dtype=float)
    upper = np.asarray([BOUNDS[name][1] for name in names], dtype=float)
    points = [np.asarray([DEFAULTS[name] for name in names], dtype=float)]
    generator = np.random.default_rng(seed)
    points.extend(generator.uniform(lower, upper) for _ in range(max(0, starts - 1)))
    return names, lower, upper, points


def fit_candidate(
    model: str,
    rows: Sequence[FitRow],
    *,
    starts: int = 8,
    seed: int = 20260730,
    max_nfev: int = 2_000,
    parameter_basis: str = "full",
    objective: str = "ols",
    huber_scale: float = 0.05,
) -> dict[str, Any]:
    """Fit one nested thesis-law candidate by variable projection."""

    import numpy as np
    from scipy.optimize import least_squares

    if not rows:
        raise Stage1FitError("Cannot fit empty rows")
    if starts < 1:
        raise Stage1FitError("At least one optimizer start is required")
    if objective not in {"ols", "huber"}:
        raise Stage1FitError(f"Unknown fit objective {objective!r}")
    if huber_scale <= 0:
        raise Stage1FitError("Huber scale must be positive")
    arrays = _prepare_arrays(rows, parameter_basis=parameter_basis)
    names, lower, upper, points = _initial_points(model, starts, seed)
    attempts: list[dict[str, Any]] = []
    best: tuple[tuple[int, float], Any, dict[str, float], Any, dict[str, Any]] | None = None

    def residual(values: Any):
        parameters = _reported_parameters(model, names, values)
        capacity, data = _basis_from_parameters(parameters, arrays)
        prediction, _, _ = _profile_language_coefficients(
            arrays,
            capacity,
            data,
            objective=objective,
            huber_scale=huber_scale,
        )
        return np.sqrt(arrays.weights) * (prediction - arrays.y)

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
        parameters = _reported_parameters(model, names, result.x)
        capacity, data = _basis_from_parameters(parameters, arrays)
        prediction, coefficients, patterns = _profile_language_coefficients(
            arrays,
            capacity,
            data,
            objective=objective,
            huber_scale=huber_scale,
        )
        metrics = _metrics(rows, arrays.y, prediction, arrays.weights)
        attempts.append(
            {
                "index": index,
                "success": bool(result.success),
                "nfev": int(result.nfev),
                "objective_cost": float(result.cost),
                "weighted_rmse": metrics["weighted_rmse"],
                "parameters": parameters,
            }
        )
        rank = (0 if result.success else 1, float(result.cost))
        if best is None or rank < best[0]:
            best = (rank, result, coefficients, prediction, patterns)
    assert best is not None
    _, result, coefficients, prediction, patterns = best
    parameters = _reported_parameters(model, names, result.x)
    singular = np.linalg.svd(result.jac, compute_uv=False)
    condition = (
        float("inf")
        if not singular.size or singular[-1] <= 0
        else float(singular[0] / singular[-1])
    )
    boundary = [
        name
        for name, value, low, high in zip(names, result.x, lower, upper)
        if min(value - low, high - value) <= 1e-4 * max(1.0, high - low)
    ]
    coefficient_values = {
        name: np.asarray([value[name] for value in coefficients.values()], dtype=float)
        for name in ("L_inf", "A", "B")
    }
    return {
        "model": model,
        "equation": (
            "L_t=L_inf,t+A_t*E^delta*K^(phi_0+phi_1*lnE)"
            "/N_act^(alpha_0+alpha_1*lnE)+B_t*E^omega"
            "*K^(psi_0+psi_1*lnE)/D_t^(beta_0+beta_1*lnE)"
        ),
        "parameter_basis": parameter_basis,
        "objective": objective,
        "huber_scale": huber_scale if objective == "huber" else None,
        "parameters": parameters,
        "optimization_parameters": {
            name: float(value) for name, value in zip(names, result.x)
        },
        "effective_exponents": effective_exponents(parameters),
        "language_coefficients": coefficients,
        "coefficient_ranges": {
            name: {
                "minimum": float(values.min()),
                "median": float(np.median(values)),
                "maximum": float(values.max()),
            }
            for name, values in coefficient_values.items()
        },
        "coefficient_active_sets": patterns,
        "metrics": _metrics(rows, arrays.y, prediction, arrays.weights),
        "rows": len(rows),
        "trajectories": len({row.trajectory_id for row in rows}),
        "languages": len(coefficients),
        "effective_parameter_count": len(names) + 3 * len(coefficients),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "objective_cost": float(result.cost),
        "jacobian_condition": condition,
        "boundary_parameters": boundary,
        "attempts": attempts,
    }


def predict(
    fit: dict[str, Any],
    rows: Sequence[FitRow],
    *,
    parameter_basis: str | None = None,
):
    import numpy as np

    arrays = _prepare_arrays(
        rows, parameter_basis=parameter_basis or fit.get("parameter_basis", "full")
    )
    coefficients = fit["language_coefficients"]
    missing = sorted({row.language for row in rows if row.language not in coefficients})
    if missing:
        raise Stage1FitError(
            f"Missing {len(missing)} profiled language coefficients: {missing[:5]}"
        )
    capacity, data = _basis_from_parameters(fit["parameters"], arrays)
    return np.asarray(
        [
            coefficients[row.language]["L_inf"]
            + coefficients[row.language]["A"] * capacity[index]
            + coefficients[row.language]["B"] * data[index]
            for index, row in enumerate(rows)
        ],
        dtype=float,
    )


def evaluate_fit(fit: dict[str, Any], rows: Sequence[FitRow]) -> dict[str, Any]:
    known = [row for row in rows if row.language in fit["language_coefficients"]]
    if not known:
        raise Stage1FitError("No fitted languages in evaluation rows")
    arrays = _prepare_arrays(known, parameter_basis=fit.get("parameter_basis", "full"))
    prediction = predict(fit, known)
    return {
        "rows": len(known),
        "excluded_unseen_language_rows": len(rows) - len(known),
        "trajectories": len({row.trajectory_id for row in known}),
        "languages": len({row.language for row in known}),
        **_metrics(known, arrays.y, prediction, arrays.weights),
    }


def structured_splits(
    rows: Sequence[FitRow],
) -> dict[str, tuple[list[FitRow], list[FitRow]]]:
    max_tokens: dict[str, float] = {}
    for row in rows:
        max_tokens[row.trajectory_id] = max(
            max_tokens.get(row.trajectory_id, 0.0), row.total_tokens
        )
    splits: dict[str, tuple[list[FitRow], list[FitRow]]] = {}

    def add(name: str, predicate: Any) -> None:
        test = [row for row in rows if predicate(row)]
        test_ids = {id(row) for row in test}
        train = [row for row in rows if id(row) not in test_ids]
        if not train or not test:
            raise Stage1FitError(f"Empty structured split {name}")
        splits[name] = (train, test)

    add(
        "terminal_tokens",
        lambda row: row.total_tokens == max_tokens[row.trajectory_id],
    )
    add("largest_ladder_D", lambda row: row.ladder == "D")
    for experts in (4, 16, 32):
        add(f"E{experts}", lambda row, value=experts: row.experts == value)
    common = {row.language for row in rows if row.language_count == 50}
    add(
        "K200_common_K50_languages",
        lambda row: row.language_count == 200 and row.language in common,
    )
    train, test = splits["K200_common_K50_languages"]
    splits["K200_common_K50_languages"] = (
        [row for row in train if row.language_count != 200],
        test,
    )
    return splits


def fit_candidate_ladder(
    dataset: FitDataset,
    *,
    starts: int = 8,
    seed: int = 20260730,
    max_nfev: int = 2_000,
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
            seed=seed + 1_000 * model_index,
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
                seed=seed + 1_000 * model_index + 100 * (split_index + 1),
                max_nfev=max_nfev,
                parameter_basis=parameter_basis,
                objective=objective,
                huber_scale=huber_scale,
            )
            holdouts[name] = {
                "train": {
                    "rows": len(train),
                    "weighted_rmse": split_fit["metrics"]["weighted_rmse"],
                },
                "fit_diagnostics": {
                    "optimizer_success": split_fit["optimizer_success"],
                    "jacobian_condition": split_fit["jacobian_condition"],
                    "boundary_parameters": split_fit["boundary_parameters"],
                },
                "test": evaluate_fit(split_fit, test),
            }
        mean_holdout = sum(
            value["test"]["weighted_rmse"] for value in holdouts.values()
        ) / len(holdouts)
        candidates[model] = {
            "full_fit": full,
            "holdouts": holdouts,
            "mean_holdout_rmse": mean_holdout,
        }
    best = min(value["mean_holdout_rmse"] for value in candidates.values())
    eligible = [
        model
        for model in MODEL_ORDER
        if candidates[model]["mean_holdout_rmse"] <= 1.05 * best
    ]
    return {
        "status": "exploratory_post_outcome_thesis_form",
        "selection_rule": (
            "Choose the simpler nested model when its mean trajectory-balanced "
            "structured-holdout RMSE is within 5% of the best candidate."
        ),
        "selected_model": eligible[0],
        "best_mean_holdout_rmse": best,
        "fit_settings": {
            "starts": starts,
            "seed": seed,
            "max_nfev": max_nfev,
            "parameter_basis": parameter_basis,
            "objective": objective,
            "huber_scale": huber_scale if objective == "huber" else None,
            "weighting": "equal_total_weight_per_training_trajectory",
            "language_coefficients": (
                "profiled L_inf,t with non-negative profiled A_t and B_t"
            ),
            "active_parameter_scale": N_SCALE,
            "language_exposure_scale": D_SCALE,
        },
        "candidates": candidates,
    }


def prediction_frame(fit: dict[str, Any], rows: Sequence[FitRow]):
    import pandas as pd

    predicted = predict(fit, rows)
    return pd.DataFrame(
        {
            "checkpoint_id": [row.checkpoint_id for row in rows],
            "trajectory_id": [row.trajectory_id for row in rows],
            "ladder": [row.ladder for row in rows],
            "experts": [row.experts for row in rows],
            "language_count": [row.language_count for row in rows],
            "actual_tokens": [row.total_tokens for row in rows],
            "language": [row.language for row in rows],
            "self_exposure_tokens": [row.self_exposure_tokens for row in rows],
            "observed_loss": [row.adjusted_loss for row in rows],
            "predicted_loss": predicted,
            "residual": predicted
            - [row.adjusted_loss for row in rows],
        }
    )
