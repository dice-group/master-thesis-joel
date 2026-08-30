"""Observed-support contrasts, capacity views, and language effects."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from multilingual_megatron.experiments.thesis.stage1_analysis.common import (
    DeepAnalysisError,
    _read_table,
)
from multilingual_megatron.experiments.thesis.stage1_analysis.constants import (
    LANGUAGE_COUNT_CONTRASTS,
    OUTCOME_EQUIVALENCE_TOLERANCE,
)


def _interpolate_observed(
    reference: Any,
    target_exposure: float,
    *,
    exposure_column: str = "realized_self_exposure_tokens",
    loss_column: str = "atlas_tao_unigram_adjusted_loss",
) -> dict[str, Any] | None:
    """Interpolate loss in log exposure, returning ``None`` outside support."""

    import numpy as np

    if not math.isfinite(target_exposure) or target_exposure <= 0:
        raise DeepAnalysisError("Target exposure must be finite and positive")
    ordered = reference.sort_values(exposure_column).drop_duplicates(
        exposure_column, keep="first"
    )
    x = ordered[exposure_column].to_numpy(dtype=float)
    y = ordered[loss_column].to_numpy(dtype=float)
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
        return None
    tolerance = max(1e-8, 1e-12 * target_exposure)
    exact = np.flatnonzero(np.abs(x - target_exposure) <= tolerance)
    if exact.size:
        index = int(exact[0])
        row = ordered.iloc[index]
        return {
            "interpolated_loss": float(y[index]),
            "lower_exposure": float(x[index]),
            "upper_exposure": float(x[index]),
            "interpolation_weight": 0.0,
            "lower_readout_id": str(row.get("readout_id", "")),
            "upper_readout_id": str(row.get("readout_id", "")),
            "match_kind": "exact",
        }
    if target_exposure < x[0] or target_exposure > x[-1]:
        return None
    upper = int(np.searchsorted(x, target_exposure, side="right"))
    lower = upper - 1
    if lower < 0 or upper >= len(x):
        return None
    log_target = math.log(target_exposure)
    log_lower = math.log(float(x[lower]))
    log_upper = math.log(float(x[upper]))
    weight = (log_target - log_lower) / (log_upper - log_lower)
    if not 0.0 <= weight <= 1.0:
        raise DeepAnalysisError("Exposure interpolation escaped its bracket")
    lower_row = ordered.iloc[lower]
    upper_row = ordered.iloc[upper]
    return {
        "interpolated_loss": float(y[lower] + weight * (y[upper] - y[lower])),
        "lower_exposure": float(x[lower]),
        "upper_exposure": float(x[upper]),
        "interpolation_weight": float(weight),
        "lower_readout_id": str(lower_row.get("readout_id", "")),
        "upper_readout_id": str(upper_row.get("readout_id", "")),
        "match_kind": "interpolated",
    }


def _fixed_budget_expert_contrasts(rows: Any):
    """Compare E>1 with E1 at the target's observed actual token count."""

    import pandas as pd

    reference_groups = {
        key: group
        for key, group in rows.loc[rows["experts"].eq(1)].groupby(
            ["ladder", "language_count", "language"], observed=True
        )
    }
    output: list[dict[str, Any]] = []
    for item in rows.loc[rows["experts"].ne(1)].itertuples(index=False):
        reference = reference_groups.get(
            (item.ladder, item.language_count, item.language)
        )
        if reference is None:
            continue
        match = _interpolate_observed(
            reference,
            float(item.actual_tokens),
            exposure_column="actual_tokens",
        )
        if match is None:
            continue
        target_loss = float(item.atlas_tao_unigram_adjusted_loss)
        output.append(
            {
                "readout_id": item.readout_id,
                "trajectory_id": item.trajectory_id,
                "ladder": item.ladder,
                "experts": int(item.experts),
                "language_count": int(item.language_count),
                "nominal_tokens_label": int(item.nominal_tokens),
                "actual_tokens": int(item.actual_tokens),
                "language": item.language,
                "target_loss": target_loss,
                "dense_interpolated_loss": match["interpolated_loss"],
                "loss_delta_target_minus_dense": target_loss
                - match["interpolated_loss"],
                "gain_dense_minus_target": match["interpolated_loss"]
                - target_loss,
                **match,
                "estimand": "matched_actual_global_tokens",
                "evidence_label": "exploratory_association",
            }
        )
    return pd.DataFrame(output).sort_values(
        ["ladder", "experts", "language_count", "actual_tokens", "language"]
    ).reset_index(drop=True)

def _exposure_matched_expert_contrasts(rows: Any):
    import pandas as pd

    reference_groups = {
        key: group
        for key, group in rows.loc[rows["experts"].eq(1)].groupby(
            ["ladder", "language_count", "language"], observed=True
        )
    }
    output: list[dict[str, Any]] = []
    targets = rows.loc[rows["experts"].ne(1)]
    for item in targets.itertuples(index=False):
        key = (item.ladder, item.language_count, item.language)
        reference = reference_groups.get(key)
        if reference is None:
            continue
        match = _interpolate_observed(
            reference, float(item.realized_self_exposure_tokens)
        )
        if match is None:
            continue
        target_loss = float(item.atlas_tao_unigram_adjusted_loss)
        output.append(
            {
                "readout_id": item.readout_id,
                "trajectory_id": item.trajectory_id,
                "ladder": item.ladder,
                "experts": int(item.experts),
                "language_count": int(item.language_count),
                "actual_tokens": int(item.actual_tokens),
                "language": item.language,
                "target_exposure": float(item.realized_self_exposure_tokens),
                "target_loss": target_loss,
                "dense_interpolated_loss": match["interpolated_loss"],
                "loss_delta_target_minus_dense": (
                    target_loss - match["interpolated_loss"]
                ),
                "gain_dense_minus_target": (
                    match["interpolated_loss"] - target_loss
                ),
                **match,
                "estimand": "matched_realized_language_exposure_D_t",
                "evidence_label": "exploratory_association",
            }
        )
    return pd.DataFrame(output).sort_values(
        ["ladder", "experts", "language_count", "actual_tokens", "language"]
    ).reset_index(drop=True)


def _fixed_budget_language_count_contrasts(rows: Any):
    """Compare configured K-tier pairs at the target's actual token count.

    The configured pairs include the direct K12->K200 contrast required by the
    study in addition to the three adjacent-tier contrasts.
    """

    import pandas as pd

    output: list[dict[str, Any]] = []
    for reference_k, target_k in LANGUAGE_COUNT_CONTRASTS:
        reference_groups = {
            key: group
            for key, group in rows.loc[rows["language_count"].eq(reference_k)].groupby(
                ["ladder", "experts", "language"], observed=True
            )
        }
        for item in rows.loc[rows["language_count"].eq(target_k)].itertuples(
            index=False
        ):
            reference = reference_groups.get(
                (item.ladder, item.experts, item.language)
            )
            if reference is None:
                continue
            match = _interpolate_observed(
                reference,
                float(item.actual_tokens),
                exposure_column="actual_tokens",
            )
            if match is None:
                continue
            target_loss = float(item.atlas_tao_unigram_adjusted_loss)
            output.append(
                {
                    "readout_id": item.readout_id,
                    "trajectory_id": item.trajectory_id,
                    "ladder": item.ladder,
                    "experts": int(item.experts),
                    "reference_language_count": reference_k,
                    "target_language_count": target_k,
                    "common_subset": f"common_K{reference_k}",
                    "nominal_tokens_label": int(item.nominal_tokens),
                    "actual_tokens": int(item.actual_tokens),
                    "language": item.language,
                    "target_loss": target_loss,
                    "reference_interpolated_loss": match["interpolated_loss"],
                    "loss_delta_target_minus_reference": target_loss
                    - match["interpolated_loss"],
                    **match,
                    "estimand": "matched_actual_global_tokens",
                    "evidence_label": "exploratory_association",
                }
            )
    return pd.DataFrame(output).sort_values(
        [
            "reference_language_count",
            "ladder",
            "experts",
            "actual_tokens",
            "language",
        ]
    ).reset_index(drop=True)

def _exposure_matched_language_count_contrasts(rows: Any):
    """Compare configured K-tier pairs at matched per-language exposure.

    Matching is restricted to observed support and includes the direct
    K12->K200 study contrast as well as the adjacent-tier contrasts.
    """

    import pandas as pd

    output: list[dict[str, Any]] = []
    for reference_k, target_k in LANGUAGE_COUNT_CONTRASTS:
        reference_groups = {
            key: group
            for key, group in rows.loc[rows["language_count"].eq(reference_k)].groupby(
                ["ladder", "experts", "language"], observed=True
            )
        }
        for item in rows.loc[rows["language_count"].eq(target_k)].itertuples(
            index=False
        ):
            reference = reference_groups.get(
                (item.ladder, item.experts, item.language)
            )
            if reference is None:
                continue
            match = _interpolate_observed(
                reference, float(item.realized_self_exposure_tokens)
            )
            if match is None:
                continue
            target_loss = float(item.atlas_tao_unigram_adjusted_loss)
            output.append(
                {
                    "readout_id": item.readout_id,
                    "trajectory_id": item.trajectory_id,
                    "ladder": item.ladder,
                    "experts": int(item.experts),
                    "reference_language_count": reference_k,
                    "target_language_count": target_k,
                    "common_subset": f"common_K{reference_k}",
                    "actual_tokens": int(item.actual_tokens),
                    "language": item.language,
                    "target_exposure": float(item.realized_self_exposure_tokens),
                    "target_loss": target_loss,
                    "reference_interpolated_loss": match["interpolated_loss"],
                    "loss_delta_target_minus_reference": (
                        target_loss - match["interpolated_loss"]
                    ),
                    **match,
                    "estimand": "matched_realized_language_exposure_D_t",
                    "evidence_label": "exploratory_association",
                }
            )
    return pd.DataFrame(output).sort_values(
        [
            "reference_language_count",
            "ladder",
            "experts",
            "actual_tokens",
            "language",
        ]
    ).reset_index(drop=True)


def _conditional_stability(expert_matched: Any, language_count_matched: Any):
    """Summarize delete-one-ladder sensitivity, not sampling uncertainty."""

    import pandas as pd

    ladder_order = ("A", "B", "C", "D")
    output: list[dict[str, Any]] = []

    def add(
        subset: Any,
        *,
        family: str,
        contrast_id: str,
        value_column: str,
        estimand: str,
        reference_experts: int | None,
        target_experts: int | None,
        reference_k: int | None,
        target_k: int | None,
    ) -> None:
        ladder_values = (
            subset.groupby("ladder", observed=True)[value_column]
            .mean()
            .reindex(ladder_order)
        )
        available = ladder_values.dropna()
        if len(available) < 2:
            raise DeepAnalysisError(
                f"Insufficient ladder support for stability contrast {contrast_id}"
            )
        full = float(available.mean())
        omitted: dict[str, float | None] = {}
        for ladder in ladder_order:
            remaining = available.drop(index=ladder, errors="ignore")
            omitted[ladder] = (
                float(remaining.mean())
                if ladder in available.index and len(remaining)
                else None
            )
        observed_omissions = [
            value for value in omitted.values() if value is not None
        ]

        def sign(value: float) -> int:
            if abs(value) <= OUTCOME_EQUIVALENCE_TOLERANCE:
                return 0
            return 1 if value > 0 else -1

        full_sign = sign(full)
        output.append(
            {
                "contrast_family": family,
                "contrast_id": contrast_id,
                "estimand": estimand,
                "reference_experts": reference_experts,
                "target_experts": target_experts,
                "reference_language_count": reference_k,
                "target_language_count": target_k,
                "available_ladders": ",".join(available.index),
                "full_grid_equal_ladder_mean": full,
                "omit_A_estimate": omitted["A"],
                "omit_B_estimate": omitted["B"],
                "omit_C_estimate": omitted["C"],
                "omit_D_estimate": omitted["D"],
                "delete_one_ladder_minimum": float(min(observed_omissions)),
                "delete_one_ladder_maximum": float(max(observed_omissions)),
                "delete_one_ladder_range": float(
                    max(observed_omissions) - min(observed_omissions)
                ),
                "full_grid_sign": full_sign,
                "sign_consistent_across_delete_one_ladder": bool(
                    all(sign(value) == full_sign for value in observed_omissions)
                ),
                "aggregation": (
                    "mean_within_ladder_then_equal_mean_across_observed_ladders"
                ),
                "stability_scope": (
                    "conditional_observed_grid_sensitivity_not_seed_confidence_interval"
                ),
                "replication_caveat": "one_configured_seed_per_design_cell",
                "evidence_label": "exploratory_association",
            }
        )

    for (experts, count), subset in expert_matched.groupby(
        ["experts", "language_count"], observed=True, sort=True
    ):
        add(
            subset,
            family="expert_gain",
            contrast_id=f"E1->E{int(experts)}:K{int(count)}",
            value_column="gain_dense_minus_target",
            estimand="dense_minus_sparse_loss_at_matched_D_t",
            reference_experts=1,
            target_experts=int(experts),
            reference_k=int(count),
            target_k=int(count),
        )
    for (reference_k, target_k, experts), subset in language_count_matched.groupby(
        [
            "reference_language_count",
            "target_language_count",
            "experts",
        ],
        observed=True,
        sort=True,
    ):
        add(
            subset,
            family="language_count_tax",
            contrast_id=f"K{int(reference_k)}->K{int(target_k)}:E{int(experts)}",
            value_column="loss_delta_target_minus_reference",
            estimand="higher_K_minus_lower_K_loss_at_matched_D_t",
            reference_experts=int(experts),
            target_experts=int(experts),
            reference_k=int(reference_k),
            target_k=int(target_k),
        )
    result = pd.DataFrame(output)
    result["contrast_family"] = pd.Categorical(
        result["contrast_family"],
        categories=["expert_gain", "language_count_tax"],
        ordered=True,
    )
    return result.sort_values(
        ["contrast_family", "contrast_id"]
    ).reset_index(drop=True)


def _dense_equivalent_capacity(rows: Any):
    """Invert the observed exposure-matched E1 ladder without extrapolation."""

    import numpy as np
    import pandas as pd

    dense_groups = {
        key: group
        for key, group in rows.loc[rows["experts"].eq(1)].groupby(
            ["ladder", "language_count", "language"], observed=True
        )
    }
    dense_parameters = (
        rows.loc[rows["experts"].eq(1), ["ladder", "declared_active_parameters"]]
        .drop_duplicates()
        .set_index("ladder")["declared_active_parameters"]
        .to_dict()
    )
    output: list[dict[str, Any]] = []
    for item in rows.loc[rows["experts"].ne(1)].itertuples(index=False):
        points: list[tuple[float, float, str]] = []
        for ladder, active_parameters in dense_parameters.items():
            reference = dense_groups.get(
                (ladder, item.language_count, item.language)
            )
            if reference is None:
                continue
            match = _interpolate_observed(
                reference, float(item.realized_self_exposure_tokens)
            )
            if match is not None:
                points.append(
                    (
                        float(active_parameters),
                        float(match["interpolated_loss"]),
                        str(ladder),
                    )
                )
        points.sort()
        target_loss = float(item.atlas_tao_unigram_adjusted_loss)
        estimates: list[tuple[float, str, str]] = []
        for left, right in zip(points, points[1:]):
            n_left, loss_left, ladder_left = left
            n_right, loss_right, ladder_right = right
            if loss_left == loss_right:
                continue
            fraction = (target_loss - loss_left) / (loss_right - loss_left)
            if 0.0 <= fraction <= 1.0:
                estimate = math.exp(
                    math.log(n_left)
                    + fraction * (math.log(n_right) - math.log(n_left))
                )
                estimates.append((estimate, ladder_left, ladder_right))
        if len(estimates) == 1:
            estimate, lower_ladder, upper_ladder = estimates[0]
            status = "estimated_within_observed_dense_support"
        elif len(estimates) > 1:
            estimate = np.nan
            lower_ladder = upper_ladder = ""
            status = "ambiguous_nonmonotone_dense_surface"
        elif not points:
            estimate = np.nan
            lower_ladder = upper_ladder = ""
            status = "no_common_dense_exposure_support"
        else:
            estimate = np.nan
            lower_ladder = upper_ladder = ""
            dense_losses = [point[1] for point in points]
            status = (
                "better_than_observed_dense_support"
                if target_loss < min(dense_losses)
                else "worse_than_observed_dense_support"
            )
        target_active = float(item.declared_active_parameters)
        target_configured_total = float(item.configured_design_total_parameters)
        output.append(
            {
                "readout_id": item.readout_id,
                "trajectory_id": item.trajectory_id,
                "ladder": item.ladder,
                "experts": int(item.experts),
                "language_count": int(item.language_count),
                "actual_tokens": int(item.actual_tokens),
                "language": item.language,
                "target_exposure": float(item.realized_self_exposure_tokens),
                "target_loss": target_loss,
                "target_active_parameters": target_active,
                "target_configured_design_total_parameters": (
                    target_configured_total
                ),
                "configured_total_over_active": (
                    target_configured_total / target_active
                ),
                "dense_equivalent_active_parameters": estimate,
                "dense_equivalent_multiplier": (
                    estimate / target_active if math.isfinite(estimate) else np.nan
                ),
                "dense_equivalent_active_over_configured_total": (
                    estimate / target_configured_total
                    if math.isfinite(estimate)
                    else np.nan
                ),
                "configured_total_basis": "configured_design_total_parameters",
                "runtime_total_parameters_available": False,
                "runtime_total_parameter_boundary": (
                    "runtime_total_parameters_unavailable_not_used_or_implied"
                ),
                "lower_dense_ladder": lower_ladder,
                "upper_dense_ladder": upper_ladder,
                "dense_support_points": len(points),
                "support_status": status,
                "estimand": "exposure_matched_observed_dense_equivalent_capacity",
                "evidence_label": "exploratory_association",
            }
        )
    return pd.DataFrame(output).sort_values(
        ["ladder", "experts", "language_count", "actual_tokens", "language"]
    ).reset_index(drop=True)


def _language_effects(release_dir: Path, expert_contrasts: Any):
    import pandas as pd

    languages = _read_table(
        release_dir,
        "languages",
        [
            "language",
            "production_script",
            "family",
            "resource_availability",
            "provenance_class",
        ],
    )
    if not languages["provenance_class"].eq("observed").all():
        raise DeepAnalysisError("Non-observed language metadata entered analysis")
    joined = expert_contrasts.merge(
        languages.drop(columns="provenance_class"),
        on="language",
        how="left",
        validate="many_to_one",
    )
    output: list[dict[str, Any]] = []
    dimensions = {
        "resource": "resource_availability",
        "script": "production_script",
        "family": "family",
    }
    base = ["ladder", "experts", "language_count"]
    for dimension, column in dimensions.items():
        for key, group in joined.groupby(base + [column], observed=True, dropna=False):
            ladder, experts, language_count, value = key
            gains = group["gain_dense_minus_target"]
            output.append(
                {
                    "metadata_dimension": dimension,
                    "metadata_value": "unknown" if pd.isna(value) else str(value),
                    "ladder": ladder,
                    "experts": int(experts),
                    "language_count": int(language_count),
                    "rows": len(group),
                    "languages": group["language"].nunique(),
                    "trajectories": group["trajectory_id"].nunique(),
                    "median_gain": float(gains.median()),
                    "mean_gain": float(gains.mean()),
                    "q25_gain": float(gains.quantile(0.25)),
                    "q75_gain": float(gains.quantile(0.75)),
                    "worst_gain": float(gains.min()),
                    "best_gain": float(gains.max()),
                    "evidence_label": "exploratory_association",
                }
            )
    return pd.DataFrame(output).sort_values(
        [
            "metadata_dimension",
            "metadata_value",
            "ladder",
            "experts",
            "language_count",
        ]
    ).reset_index(drop=True)


def _k1_zero_shot(release_dir: Path):
    """Compare K1 zero-shot outcomes at matched observed actual tokens."""

    import pandas as pd

    validation = _read_table(
        release_dir,
        "validation_language",
        [
            "readout_id",
            "ladder",
            "experts",
            "language_count",
            "nominal_tokens",
            "actual_tokens",
            "language",
            "metric_role",
            "atlas_tao_unigram_adjusted_loss",
            "provenance_class",
        ],
    )
    zero = validation.loc[
        validation["language_count"].eq(1)
        & validation["metric_role"].eq("zero_shot")
    ].copy()
    if not zero["provenance_class"].eq("observed").all():
        raise DeepAnalysisError("Non-observed K1 zero-shot rows entered analysis")
    reference_groups = {
        key: group
        for key, group in zero.loc[zero["experts"].eq(1)].groupby(
            ["ladder", "language"], observed=True
        )
    }
    output: list[dict[str, Any]] = []
    for item in zero.loc[zero["experts"].ne(1)].itertuples(index=False):
        reference = reference_groups.get((item.ladder, item.language))
        if reference is None:
            continue
        match = _interpolate_observed(
            reference,
            float(item.actual_tokens),
            exposure_column="actual_tokens",
        )
        if match is None:
            continue
        target_loss = float(item.atlas_tao_unigram_adjusted_loss)
        output.append(
            {
                "readout_id": item.readout_id,
                "ladder": item.ladder,
                "experts": int(item.experts),
                "nominal_tokens_label": int(item.nominal_tokens),
                "actual_tokens": int(item.actual_tokens),
                "language": item.language,
                "target_loss": target_loss,
                "dense_interpolated_loss": match["interpolated_loss"],
                "gain_dense_minus_target": match["interpolated_loss"]
                - target_loss,
                **match,
                "estimand": "K1_zero_shot_matched_actual_global_tokens",
                "scope_warning": "K1 zero-shot languages are not comparable to trained-language K12/K50/K200",
                "evidence_label": "exploratory_association",
            }
        )
    return pd.DataFrame(output).sort_values(
        ["ladder", "experts", "actual_tokens", "language"]
    ).reset_index(drop=True)
