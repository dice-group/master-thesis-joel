"""Deterministic, mechanism-led analysis of the validated Stage-1 A--D release.

The central release is immutable input.  This module writes a separate analysis
bundle whose tables make the important scientific boundaries explicit:

* actual consumed tokens and realized per-language exposure are authoritative;
* fixed-budget and exposure-matched contrasts are different estimands;
* exposure matching interpolates only inside observed support;
* training trajectories, not checkpoints or languages, are the independent
  experimental units;
* routing summaries are invariant to an arbitrary permutation of expert IDs;
* repetition analyses require an exact unique-token denominator; and
* logical readout compute is never summed as physical study compute.

All post-outcome A--D comparisons emitted here are exploratory unless a table
explicitly carries another evidence label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

from multilingual_megatron.experiments.thesis.stage1_scaling_fit import (
    MODEL_ORDER as SCALING_MODEL_ORDER,
    Stage1FitError,
    fit_candidate_ladder as fit_scaling_candidate_ladder,
)
from multilingual_megatron.experiments.thesis.stage1_thesis_fit import (
    build_release_dataset,
    prediction_frame,
)


SCHEMA_VERSION = "stage1-ad-deep-analysis-v2"
DEFAULT_SEED = 20260730
PRIMARY_METRIC = "trained_equal_language_atlas_tao_unigram_adjusted_loss"
OUTCOME_EQUIVALENCE_TOLERANCE = 1e-12
PARAMETER_SENSITIVITY_STARTS = 4
PARAMETER_SENSITIVITY_MAX_NFEV = 2_000
OFFICIAL_VALIDATION_LANGUAGE_ROWS = 46_200
OFFICIAL_RELEASE_COUNTS = {
    "trajectories": 64,
    "readouts": 400,
    "trained_language_rows": 26_300,
    "routing_rows": 504_504,
    "exact_inventory_languages": 74,
}
TIER_ORDER = (1, 12, 50, 200)
LANGUAGE_COUNT_CONTRASTS = (
    (1, 12),
    (12, 50),
    (50, 200),
    (12, 200),
)
EXPERT_ORDER = (1, 4, 16, 32)


class DeepAnalysisError(Stage1FitError):
    """Raised when the release cannot support a defensible analysis."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    """Convert numpy/pandas scalar values into stable JSON values."""

    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if hasattr(value, "item"):
        return _jsonable(value.item())
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


def _table_path(release_dir: Path, name: str) -> Path:
    path = release_dir / "tables" / f"{name}.parquet"
    if not path.is_file():
        raise DeepAnalysisError(f"Missing release table: {path}")
    return path


def _read_table(
    release_dir: Path, name: str, columns: Sequence[str] | None = None
):
    import pandas as pd

    return pd.read_parquet(_table_path(release_dir, name), columns=columns)


def _analysis_rows(release_dir: Path):
    """Return one observed row per trained-language readout."""

    import numpy as np

    readouts = _read_table(
        release_dir,
        "readouts",
        [
            "readout_id",
            "trajectory_id",
            "ladder",
            "experts",
            "language_count",
            "nominal_tokens",
            "actual_tokens",
            "primary_metric_name",
            "provenance_class",
        ],
    )
    validation = _read_table(
        release_dir,
        "validation_language",
        [
            "readout_id",
            "trajectory_id",
            "language",
            "metric_role",
            "raw_nll",
            "atlas_tao_unigram_adjusted_loss",
            "provenance_class",
        ],
    )
    exposure = _read_table(
        release_dir,
        "data_exposure",
        [
            "readout_id",
            "language",
            "metric_role",
            "realized_self_exposure_tokens",
            "exact_unique_language_tokens_including_eod",
            "unique_language_tokens_lower_bound_including_eod",
            "effective_exposure_passes",
            "unique_exposure_denominator_status",
            "provenance_class",
        ],
    )
    models = _read_table(
        release_dir,
        "model_configs",
        [
            "ladder",
            "experts",
            "declared_active_parameters",
            "declared_active_nonembedding_parameters",
            "runtime_total_parameters",
            "configured_design_total_parameters",
        ],
    )
    if not readouts["primary_metric_name"].eq(PRIMARY_METRIC).all():
        raise DeepAnalysisError("The release primary metric changed")
    if not readouts["readout_id"].is_unique:
        raise DeepAnalysisError("Readout IDs are not unique")
    if readouts["trajectory_id"].nunique() != OFFICIAL_RELEASE_COUNTS["trajectories"]:
        raise DeepAnalysisError("Unexpected number of independent trajectories")
    if len(readouts) != OFFICIAL_RELEASE_COUNTS["readouts"]:
        raise DeepAnalysisError("Unexpected readout count")
    for name, frame in (
        ("readouts", readouts),
        ("validation", validation),
        ("exposure", exposure),
    ):
        if not frame["provenance_class"].eq("observed").all():
            raise DeepAnalysisError(f"Non-observed rows entered {name}")
    validation = validation.loc[validation["metric_role"].eq("trained")].copy()
    exposure = exposure.loc[exposure["metric_role"].eq("trained")].copy()
    key = ["readout_id", "language"]
    if validation.duplicated(key).any() or exposure.duplicated(key).any():
        raise DeepAnalysisError("Duplicate trained-language readout rows")
    rows = readouts.merge(
        validation.drop(
            columns=["trajectory_id", "metric_role", "provenance_class"]
        ),
        on="readout_id",
        how="inner",
        validate="one_to_many",
    )
    rows = rows.merge(
        exposure.drop(columns=["metric_role", "provenance_class"]),
        on=key,
        how="inner",
        validate="one_to_one",
    )
    rows = rows.merge(
        models,
        on=["ladder", "experts"],
        how="left",
        validate="many_to_one",
    )
    if len(rows) != OFFICIAL_RELEASE_COUNTS["trained_language_rows"]:
        raise DeepAnalysisError("Unexpected trained-language analysis grain")
    required = [
        "actual_tokens",
        "realized_self_exposure_tokens",
        "atlas_tao_unigram_adjusted_loss",
        "declared_active_parameters",
    ]
    values = rows[required].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (rows["actual_tokens"] <= 0).any():
        raise DeepAnalysisError("Analysis inputs contain invalid numeric values")
    if (rows["realized_self_exposure_tokens"] <= 0).any():
        raise DeepAnalysisError("Realized D_t must be positive")
    return rows.sort_values(
        [
            "ladder",
            "experts",
            "language_count",
            "actual_tokens",
            "language",
        ]
    ).reset_index(drop=True)


def _outcome_basis_equivalence_from_frame(validation: Any):
    """Audit raw-NLL versus adjusted-loss contrasts at floating precision."""

    import numpy as np
    import pandas as pd

    required = {
        "readout_id",
        "language",
        "metric_role",
        "raw_nll",
        "atlas_tao_unigram_adjusted_loss",
    }
    missing = sorted(required.difference(validation.columns))
    if missing:
        raise DeepAnalysisError(f"Outcome-equivalence columns missing: {missing}")
    numeric = validation[["raw_nll", "atlas_tao_unigram_adjusted_loss"]]
    if numeric.isna().any().any() or not np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all():
        raise DeepAnalysisError("Outcome-equivalence inputs are not finite")
    if validation.duplicated(["readout_id", "language"]).any():
        raise DeepAnalysisError("Duplicate validation rows entered outcome audit")

    output: list[dict[str, Any]] = []
    for (role, language), group in validation.groupby(
        ["metric_role", "language"], observed=True, sort=True
    ):
        ordered = group.sort_values("readout_id")
        raw = ordered["raw_nll"].to_numpy(dtype=float)
        adjusted = ordered["atlas_tao_unigram_adjusted_loss"].to_numpy(
            dtype=float
        )
        offsets = raw - adjusted
        raw_contrasts = raw - raw[0]
        adjusted_contrasts = adjusted - adjusted[0]
        output.append(
            {
                "metric_role": str(role),
                "language": str(language),
                "rows": len(ordered),
                "raw_minus_adjusted_offset": float(np.median(offsets)),
                "offset_drift_max_minus_min": float(offsets.max() - offsets.min()),
                "max_absolute_offset_drift_from_first": float(
                    np.max(np.abs(offsets - offsets[0]))
                ),
                "max_absolute_contrast_difference_vs_first": float(
                    np.max(np.abs(raw_contrasts - adjusted_contrasts))
                ),
            }
        )
    result = pd.DataFrame(output).sort_values(
        ["metric_role", "language"]
    ).reset_index(drop=True)
    global_offset_drift = float(result["offset_drift_max_minus_min"].max())
    global_contrast_difference = float(
        result["max_absolute_contrast_difference_vs_first"].max()
    )
    if max(global_offset_drift, global_contrast_difference) > (
        OUTCOME_EQUIVALENCE_TOLERANCE
    ):
        raise DeepAnalysisError(
            "Raw-NLL and adjusted-loss within-language contrasts changed beyond "
            f"tolerance: offset={global_offset_drift}, "
            f"contrast={global_contrast_difference}"
        )
    result["global_max_offset_drift"] = global_offset_drift
    result["global_max_contrast_difference"] = global_contrast_difference
    result["equivalence_tolerance"] = OUTCOME_EQUIVALENCE_TOLERANCE
    result["within_language_contrasts_invariant"] = True
    result["audit_scope"] = (
        "all_observed_validation_rows_grouped_by_metric_role_and_language"
    )
    result["evidence_label"] = "descriptive_release_audit"
    return result


def _outcome_basis_equivalence(release_dir: Path):
    validation = _read_table(
        release_dir,
        "validation_language",
        [
            "readout_id",
            "language",
            "metric_role",
            "raw_nll",
            "atlas_tao_unigram_adjusted_loss",
            "provenance_class",
        ],
    )
    if len(validation) != OFFICIAL_VALIDATION_LANGUAGE_ROWS:
        raise DeepAnalysisError("Unexpected all-role validation row count")
    if not validation["provenance_class"].eq("observed").all():
        raise DeepAnalysisError("Non-observed validation entered outcome audit")
    return _outcome_basis_equivalence_from_frame(
        validation.drop(columns="provenance_class")
    )


def _common_language_sets(release_dir: Path, rows: Any):
    membership = _read_table(
        release_dir,
        "language_tier_membership",
        [
            "tier",
            "language_count",
            "tier_rank",
            "language",
            "provenance_class",
        ],
    )
    if not membership["provenance_class"].eq("observed").all():
        raise DeepAnalysisError("Non-observed tier membership entered analysis")
    sets: dict[int, set[str]] = {}
    for count in TIER_ORDER:
        tier = membership.loc[membership["language_count"].eq(count)]
        if len(tier) != count or tier["language"].nunique() != count:
            raise DeepAnalysisError(f"Invalid K{count} membership")
        sets[count] = set(tier["language"])
        observed = set(rows.loc[rows["language_count"].eq(count), "language"])
        if observed != sets[count]:
            raise DeepAnalysisError(f"K{count} validation membership drifted")
    for smaller, larger in zip(TIER_ORDER, TIER_ORDER[1:]):
        if not sets[smaller].issubset(sets[larger]):
            raise DeepAnalysisError(
                f"Language tiers are not nested: K{smaller} -> K{larger}"
            )
    result = membership.drop(columns="provenance_class").copy()
    result["subset_id"] = "common_" + result["tier"].astype(str)
    result["evidence_label"] = "descriptive_release_fact"
    return result.sort_values(["language_count", "tier_rank"]).reset_index(drop=True)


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

def _routing_counts(item: Any):
    import numpy as np

    try:
        counts = np.asarray(json.loads(item.expert_token_counts_json), dtype=float)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise DeepAnalysisError("Invalid expert-token count JSON") from error
    if len(counts) != int(item.experts) or (counts < 0).any():
        raise DeepAnalysisError("Routing vector violates expert-count contract")
    if not math.isclose(
        float(counts.sum()),
        float(item.kept_assignments),
        rel_tol=1e-9,
        abs_tol=1.0,
    ):
        raise DeepAnalysisError(
            "Expert-token counts disagree with kept assignments"
        )
    return counts


def _routing_layer_metrics(routing: Any):
    """Aggregate language routing into expert-permutation-invariant metrics."""

    import numpy as np
    import pandas as pd

    trained = routing.loc[routing["metric_role"].eq("trained")].copy()
    output: list[dict[str, Any]] = []
    group_columns = [
        "readout_id",
        "trajectory_id",
        "ladder",
        "experts",
        "language_count",
        "nominal_tokens",
        "actual_tokens",
        "layer_index",
    ]
    for key, group in trained.groupby(group_columns, observed=True, sort=True):
        vectors = [_routing_counts(item) for item in group.itertuples(index=False)]
        matrix = np.vstack(vectors)
        totals = matrix.sum(axis=1)
        valid = totals > 0
        matrix = matrix[valid]
        totals = totals[valid]
        if not len(matrix):
            continue
        probabilities = matrix / totals[:, None]
        probability_logs = np.zeros_like(probabilities)
        np.log(probabilities, out=probability_logs, where=probabilities > 0)
        conditional_entropy = -np.sum(probabilities * probability_logs, axis=1)
        pooled_counts = matrix.sum(axis=0)
        pooled = pooled_counts / pooled_counts.sum()
        pooled_logs = np.zeros_like(pooled)
        np.log(pooled, out=pooled_logs, where=pooled > 0)
        pooled_entropy = float(-np.sum(pooled * pooled_logs))
        weights = totals / totals.sum()
        mean_conditional_entropy = float(np.dot(weights, conditional_entropy))
        mutual_information = max(0.0, pooled_entropy - mean_conditional_entropy)
        experts = int(key[3])
        log_experts = math.log(experts)
        pooled_mean = float(pooled_counts.mean())
        output.append(
            {
                **dict(zip(group_columns, key)),
                "trained_languages": int(len(matrix)),
                "total_expected_assignments": float(group["expected_assignments"].sum()),
                "total_kept_assignments": float(group["kept_assignments"].sum()),
                "total_dropped_assignments": float(group["dropped_assignments"].sum()),
                "dropped_assignment_rate": float(
                    group["dropped_assignments"].sum()
                    / max(1.0, group["expected_assignments"].sum())
                ),
                "pooled_coefficient_of_variation": float(
                    pooled_counts.std(ddof=0) / pooled_mean
                ),
                "pooled_max_to_mean": float(pooled_counts.max() / pooled_mean),
                "pooled_min_to_mean": float(pooled_counts.min() / pooled_mean),
                "mean_language_coefficient_of_variation": float(
                    np.average(group.loc[valid, "coefficient_of_variation"], weights=totals)
                ),
                "maximum_language_max_to_mean": float(group["max_to_mean"].max()),
                "minimum_language_min_to_mean": float(group["min_to_mean"].min()),
                "pooled_normalized_entropy": pooled_entropy / log_experts,
                "mean_language_normalized_entropy": mean_conditional_entropy / log_experts,
                "effective_expert_count": math.exp(pooled_entropy),
                "effective_expert_fraction": math.exp(pooled_entropy) / experts,
                "dead_expert_fraction": float(np.mean(pooled_counts == 0)),
                "language_expert_mutual_information_nats": mutual_information,
                "normalized_language_expert_mutual_information": mutual_information / log_experts,
                "mean_js_to_pooled_nats": mutual_information,
                "metric_invariance": "expert_permutation_invariant",
                "evidence_label": "exploratory_association",
            }
        )
    return pd.DataFrame(output).sort_values(
        ["ladder", "experts", "language_count", "actual_tokens", "layer_index"]
    ).reset_index(drop=True)


def _js_divergence(left: Any, right: Any) -> float:
    import numpy as np

    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    left = left / left.sum()
    right = right / right.sum()
    midpoint = 0.5 * (left + right)

    def kl(values: Any) -> float:
        positive = values > 0
        return float(np.sum(values[positive] * np.log(values[positive] / midpoint[positive])))

    return 0.5 * (kl(left) + kl(right))


def _routing_temporal_stability(routing: Any):
    """Successive-checkpoint JS divergence with IDs aligned only within trajectory."""

    import pandas as pd

    trained = routing.loc[routing["metric_role"].eq("trained")]
    output: list[dict[str, Any]] = []
    group_columns = [
        "trajectory_id",
        "ladder",
        "experts",
        "language_count",
        "language",
        "layer_index",
    ]
    for key, group in trained.groupby(group_columns, observed=True, sort=True):
        ordered = group.sort_values("actual_tokens")
        previous: tuple[Any, Any] | None = None
        for item in ordered.itertuples(index=False):
            counts = _routing_counts(item)
            if previous is not None:
                previous_item, previous_counts = previous
                output.append(
                    {
                        **dict(zip(group_columns, key)),
                        "from_readout_id": previous_item.readout_id,
                        "to_readout_id": item.readout_id,
                        "from_actual_tokens": int(previous_item.actual_tokens),
                        "to_actual_tokens": int(item.actual_tokens),
                        "successive_js_divergence_nats": _js_divergence(previous_counts, counts),
                        "alignment_scope": "expert_ids_within_same_trajectory_only",
                        "evidence_label": "exploratory_association",
                    }
                )
            previous = (item, counts)
    return pd.DataFrame(output).sort_values(
        ["trajectory_id", "language", "layer_index", "to_actual_tokens"]
    ).reset_index(drop=True)


def _routing_language_associations(routing: Any, release_dir: Path, expert_contrasts: Any):
    validation = _read_table(
        release_dir,
        "validation_language",
        [
            "readout_id",
            "language",
            "metric_role",
            "atlas_tao_unigram_adjusted_loss",
            "provenance_class",
        ],
    )
    validation = validation.loc[validation["metric_role"].eq("trained")]
    summary = (
        routing.loc[routing["metric_role"].eq("trained")]
        .groupby(
            [
                "readout_id",
                "trajectory_id",
                "ladder",
                "experts",
                "language_count",
                "actual_tokens",
                "language",
            ],
            observed=True,
        )
        .agg(
            layers=("layer_index", "nunique"),
            mean_normalized_entropy=("normalized_entropy", "mean"),
            mean_coefficient_of_variation=("coefficient_of_variation", "mean"),
            maximum_max_to_mean=("max_to_mean", "max"),
            mean_dropped_assignment_rate=("dropped_assignment_rate", "mean"),
        )
        .reset_index()
    )
    summary = summary.merge(
        validation[["readout_id", "language", "atlas_tao_unigram_adjusted_loss"]],
        on=["readout_id", "language"],
        how="left",
        validate="one_to_one",
    )
    gains = expert_contrasts[["readout_id", "language", "gain_dense_minus_target"]]
    summary = summary.merge(
        gains,
        on=["readout_id", "language"],
        how="left",
        validate="one_to_one",
    )
    summary["association_scope"] = "descriptive_within_readout_language_level"
    summary["evidence_label"] = "exploratory_association"
    return summary.sort_values(
        ["ladder", "experts", "language_count", "actual_tokens", "language"]
    ).reset_index(drop=True)


def _routing_tables(release_dir: Path, expert_contrasts: Any):
    routing = _read_table(
        release_dir,
        "routing_layers",
        [
            "readout_id",
            "trajectory_id",
            "ladder",
            "experts",
            "language_count",
            "nominal_tokens",
            "language",
            "metric_role",
            "layer_index",
            "expected_assignments",
            "kept_assignments",
            "dropped_assignments",
            "dropped_assignment_rate",
            "coefficient_of_variation",
            "max_to_mean",
            "min_to_mean",
            "normalized_entropy",
            "expert_token_counts_json",
            "provenance_class",
        ],
    )
    if len(routing) != OFFICIAL_RELEASE_COUNTS["routing_rows"]:
        raise DeepAnalysisError("Unexpected routing row count")
    if not routing["provenance_class"].eq("observed").all():
        raise DeepAnalysisError("Non-observed routing rows entered analysis")
    readouts = _read_table(release_dir, "readouts", ["readout_id", "actual_tokens"])
    routing = routing.drop(columns="provenance_class").merge(
        readouts,
        on="readout_id",
        how="left",
        validate="many_to_one",
    )
    layers = _routing_layer_metrics(routing)
    summary = (
        layers.groupby(["ladder", "experts", "language_count"], observed=True)
        .agg(
            readouts=("readout_id", "nunique"),
            trajectories=("trajectory_id", "nunique"),
            layer_readouts=("readout_id", "size"),
            median_effective_expert_fraction=("effective_expert_fraction", "median"),
            median_normalized_entropy=("pooled_normalized_entropy", "median"),
            median_normalized_language_expert_mi=("normalized_language_expert_mutual_information", "median"),
            median_pooled_coefficient_of_variation=("pooled_coefficient_of_variation", "median"),
            maximum_dropped_assignment_rate=("dropped_assignment_rate", "max"),
            maximum_dead_expert_fraction=("dead_expert_fraction", "max"),
        )
        .reset_index()
    )
    summary["evidence_label"] = "exploratory_association"
    return (
        layers,
        summary.sort_values(["ladder", "experts", "language_count"]).reset_index(drop=True),
        _routing_temporal_stability(routing),
        _routing_language_associations(routing, release_dir, expert_contrasts),
    )


def _repetition_tables(
    rows: Any,
    *,
    expected_exact_languages: int = OFFICIAL_RELEASE_COUNTS[
        "exact_inventory_languages"
    ],
):
    import numpy as np
    import pandas as pd

    exact_status = rows["unique_exposure_denominator_status"].eq("exact")
    exact_value = rows["exact_unique_language_tokens_including_eod"].notna()
    if not exact_status.equals(exact_value):
        raise DeepAnalysisError(
            "Exact unique-token values and denominator status disagree"
        )
    exact = rows.loc[exact_status].copy()
    if not exact["unique_exposure_denominator_status"].eq("exact").all():
        raise DeepAnalysisError("Non-exact denominator entered repetition analysis")
    if exact["language"].nunique() != expected_exact_languages:
        raise DeepAnalysisError("Unexpected exact unique-token language coverage")
    exact["effective_exposure_passes_recomputed"] = (
        exact["realized_self_exposure_tokens"]
        / exact["exact_unique_language_tokens_including_eod"]
    )
    reported = exact["effective_exposure_passes"]
    if reported.notna().any() and not np.allclose(
        exact.loc[reported.notna(), "effective_exposure_passes_recomputed"],
        reported.loc[reported.notna()],
        rtol=1e-9,
        atol=1e-9,
    ):
        raise DeepAnalysisError("Reported exact exposure passes do not recompute")
    exact["denominator_scope"] = "exact_unique_language_tokens_only"
    exact["evidence_label"] = "exploratory_association"
    keep = [
        "readout_id",
        "trajectory_id",
        "ladder",
        "experts",
        "language_count",
        "actual_tokens",
        "language",
        "realized_self_exposure_tokens",
        "exact_unique_language_tokens_including_eod",
        "effective_exposure_passes_recomputed",
        "atlas_tao_unigram_adjusted_loss",
        "denominator_scope",
        "evidence_label",
    ]
    observations = exact[keep].sort_values(
        ["trajectory_id", "language", "actual_tokens"]
    ).reset_index(drop=True)
    slopes: list[dict[str, Any]] = []
    group_columns = [
        "trajectory_id",
        "ladder",
        "experts",
        "language_count",
        "language",
    ]
    for key, group in observations.groupby(group_columns, observed=True):
        phases = {
            "up_to_one_exact_pass": group.loc[
                group["effective_exposure_passes_recomputed"].le(1.0)
            ],
            "from_one_exact_pass": group.loc[
                group["effective_exposure_passes_recomputed"].ge(1.0)
            ],
        }
        for phase, phase_rows in phases.items():
            if (
                len(phase_rows) < 2
                or phase_rows["realized_self_exposure_tokens"].nunique() < 2
            ):
                continue
            x = np.log(
                phase_rows["realized_self_exposure_tokens"].to_numpy(dtype=float)
            )
            y = phase_rows[
                "atlas_tao_unigram_adjusted_loss"
            ].to_numpy(dtype=float)
            slope, intercept = np.polyfit(x, y, 1)
            slopes.append(
                {
                    **dict(zip(group_columns, key)),
                    "phase": phase,
                    "readouts": len(phase_rows),
                    "minimum_passes": float(
                        phase_rows["effective_exposure_passes_recomputed"].min()
                    ),
                    "maximum_passes": float(
                        phase_rows["effective_exposure_passes_recomputed"].max()
                    ),
                    "loss_slope_per_log_exposure": float(slope),
                    "intercept": float(intercept),
                    "denominator_scope": "exact_unique_language_tokens_only",
                    "evidence_label": "exploratory_association",
                }
            )
    slopes_frame = pd.DataFrame(slopes)
    if not slopes_frame.empty:
        slopes_frame = slopes_frame.sort_values(
            ["trajectory_id", "language", "phase"]
        ).reset_index(drop=True)
    return observations, slopes_frame


def _pareto_flags(frame: Any, cost: str, loss: str):
    import numpy as np

    values = frame[[cost, loss]].to_numpy(dtype=float)
    result = np.ones(len(values), dtype=bool)
    for index, (point_cost, point_loss) in enumerate(values):
        dominated = (
            (values[:, 0] <= point_cost)
            & (values[:, 1] <= point_loss)
            & (
                (values[:, 0] < point_cost)
                | (values[:, 1] < point_loss)
            )
        )
        result[index] = not bool(dominated.any())
    return result


def _systems_tables(release_dir: Path):

    readouts = _read_table(
        release_dir,
        "readouts",
        [
            "readout_id",
            "trajectory_id",
            "ladder",
            "experts",
            "language_count",
            "nominal_tokens",
            "actual_tokens",
            "primary_metric_value",
            "provenance_class",
        ],
    )
    attribution = _read_table(release_dir, "readout_compute_attribution")
    if attribution["physical_aggregation_allowed"].any():
        raise DeepAnalysisError(
            "Logical readout attribution incorrectly permits physical aggregation"
        )
    training = _read_table(
        release_dir,
        "training_summary",
        [
            "training_job_id",
            "mean_tokens_per_second",
            "mean_mfu_pct_of_configured_peak",
            "max_training_allocated_gib",
            "max_training_reserved_gib",
            "mean_gpu_utilization_pct",
            "board_energy_estimate_kwh",
            "board_energy_coverage_fraction",
            "provenance_class",
        ],
    )
    systems = readouts.merge(
        attribution[
            [
                "readout_id",
                "branch_training_job_id",
                "logical_readout_attributed_productive_gpu_hours",
                "physical_aggregation_allowed",
                "aggregation_warning",
            ]
        ],
        on="readout_id",
        validate="one_to_one",
    )
    systems = systems.merge(
        training,
        left_on="branch_training_job_id",
        right_on="training_job_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_training"),
    )
    systems["pareto_within_language_count"] = False
    for _, indices in systems.groupby("language_count", observed=True).groups.items():
        systems.loc[indices, "pareto_within_language_count"] = _pareto_flags(
            systems.loc[indices],
            "logical_readout_attributed_productive_gpu_hours",
            "primary_metric_value",
        )
    systems["compute_scope"] = "logical_readout_nonadditive"
    systems["energy_scope"] = (
        "branch_job_gpu_board_energy_excludes_shared_parent_trunk_and_is_not_"
        "readout_total_or_facility_energy"
    )
    systems["energy_attribution_scope"] = "branch_job_total_repeated_nonadditive"
    systems["energy_aggregation_allowed"] = False
    systems["evidence_label"] = "descriptive_systems_result"
    physical = _read_table(release_dir, "unique_physical_study_compute")
    if len(physical) != 1:
        raise DeepAnalysisError("Physical study total must have exactly one row")
    if not physical["logical_attribution_sum_status"].eq(
        "intentionally_not_computed_because_shared_trunks_would_be_double_counted"
    ).all():
        raise DeepAnalysisError("Physical/logical compute boundary changed")
    physical = physical.copy()
    physical["compute_scope"] = "unique_physical_jobs_only"
    physical["energy_scope"] = "gpu_board_energy_not_facility_energy"
    physical["evidence_label"] = "descriptive_systems_result"
    return (
        systems.sort_values(
            ["language_count", "ladder", "experts", "actual_tokens"]
        ).reset_index(drop=True),
        physical,
    )


def _parameter_basis_table(
    fits: dict[str, dict[str, Any]],
    models: Any,
    *,
    seed: int,
    starts: int,
    max_nfev: int,
):
    """Flatten two identically held-out fits and model parameter accounting."""

    import numpy as np
    import pandas as pd

    if set(fits) != {"full", "nonembed"}:
        raise DeepAnalysisError("Parameter sensitivity requires full/nonembed fits")
    if len(models) != 16 or models.duplicated(["ladder", "experts"]).any():
        raise DeepAnalysisError("Expected 16 unique Stage-1 model configurations")
    runtime_nonnull = int(models["runtime_total_parameters"].notna().sum())
    if runtime_nonnull != 0:
        raise DeepAnalysisError(
            "Runtime total-parameter availability changed from the sealed release"
        )
    runtime_status = f"{runtime_nonnull}/{len(models)}_model_configs_nonnull"
    base: dict[str, Any] = {
        "fit_seed": seed,
        "optimizer_starts": starts,
        "max_nfev": max_nfev,
        "runtime_total_parameters_nonnull": runtime_nonnull,
        "model_config_rows": len(models),
        "runtime_total_parameter_status": runtime_status,
        "exact_runtime_total_exponent_claim_supported": False,
    }
    output: list[dict[str, Any]] = []
    for basis in ("full", "nonembed"):
        fit = fits[basis]
        settings = fit["fit_settings"]
        if (
            settings.get("seed") != seed
            or settings.get("starts") != starts
            or settings.get("max_nfev") != max_nfev
            or settings.get("parameter_basis") != basis
        ):
            raise DeepAnalysisError(
                f"Parameter-basis fit settings are not aligned for {basis}"
            )
        selected = fit["selected_preliminary_model"]
        for model in SCALING_MODEL_ORDER:
            candidate = fit["candidates"][model]
            common = {
                **base,
                "record_type": "candidate_metric",
                "parameter_basis": basis,
                "candidate_model": model,
                "selected_model": selected,
                "is_selected_model": model == selected,
                "best_mean_holdout_rmse": fit["best_mean_holdout_rmse"],
                "structured_holdout_count": len(candidate["holdouts"]),
                "fitter_family": "stage1_scaling_fit",
                "equation_family": "preliminary_per_language_nested_law",
                "ladder": None,
                "experts": None,
                "declared_active_parameters": None,
                "declared_active_nonembedding_parameters": None,
                "configured_design_total_parameters": None,
                "configured_total_to_active_ratio": None,
                "configured_total_to_nonembedding_active_ratio": None,
                "runtime_total_parameters": None,
                "claim_boundary": (
                    "post_outcome_parameter_basis_sensitivity_with_identical_"
                    "structured_holdouts_not_a_runtime_total_parameter_fit"
                ),
                "evidence_label": "exploratory_association",
            }
            output.append(
                {
                    **common,
                    "evaluation": "full_A_D_fit",
                    "weighted_rmse": candidate["full_fit"]["weighted_rmse"],
                    "parameters_json": json.dumps(
                        candidate["full_fit"]["parameters"],
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "boundary_parameters_json": json.dumps(
                        candidate["full_fit"]["boundary_parameters"],
                        separators=(",", ":"),
                    ),
                    "jacobian_condition": candidate["full_fit"][
                        "jacobian_condition"
                    ],
                    "optimizer_success": candidate["full_fit"][
                        "optimizer_success"
                    ],
                    "mean_error": None,
                    "evaluation_rows": candidate["full_fit"]["rows"],
                    "evaluation_trajectories": candidate["full_fit"][
                        "trajectories"
                    ],
                    "evaluation_languages": candidate["full_fit"]["languages"],
                }
            )
            for holdout, value in sorted(candidate["holdouts"].items()):
                test = value["test"]
                output.append(
                    {
                        **common,
                        "evaluation": f"holdout:{holdout}",
                        "weighted_rmse": test["weighted_rmse"],
                        "parameters_json": None,
                        "boundary_parameters_json": json.dumps(
                            value["fit_diagnostics"]["boundary_parameters"],
                            separators=(",", ":"),
                        ),
                        "jacobian_condition": value["fit_diagnostics"][
                            "jacobian_condition"
                        ],
                        "optimizer_success": value["fit_diagnostics"][
                            "optimizer_success"
                        ],
                        "mean_error": test["mean_error"],
                        "evaluation_rows": test["rows"],
                        "evaluation_trajectories": test["trajectories"],
                        "evaluation_languages": test["languages"],
                    }
                )
            output.append(
                {
                    **common,
                    "evaluation": "mean_structured_holdout",
                    "weighted_rmse": candidate["mean_holdout_rmse"],
                    "parameters_json": None,
                    "boundary_parameters_json": None,
                    "jacobian_condition": None,
                    "optimizer_success": None,
                    "mean_error": None,
                    "evaluation_rows": None,
                    "evaluation_trajectories": None,
                    "evaluation_languages": None,
                }
            )
    parameter_columns = [
        "ladder",
        "experts",
        "declared_active_parameters",
        "declared_active_nonembedding_parameters",
        "configured_design_total_parameters",
        "runtime_total_parameters",
    ]
    if models[parameter_columns[2:5]].isna().any().any():
        raise DeepAnalysisError("Configured model parameter accounting is incomplete")
    values = models[parameter_columns[2:5]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise DeepAnalysisError("Configured model parameter values are invalid")
    for item in models.sort_values(["ladder", "experts"]).itertuples(index=False):
        output.append(
            {
                **base,
                "record_type": "model_parameter_accounting",
                "parameter_basis": None,
                "candidate_model": None,
                "evaluation": "configured_parameter_ratios",
                "weighted_rmse": None,
                "parameters_json": None,
                "boundary_parameters_json": None,
                "jacobian_condition": None,
                "optimizer_success": None,
                "fitter_family": "not_applicable_parameter_accounting",
                "equation_family": "not_applicable_parameter_accounting",
                "mean_error": None,
                "evaluation_rows": None,
                "evaluation_trajectories": None,
                "evaluation_languages": None,
                "selected_model": None,
                "is_selected_model": False,
                "best_mean_holdout_rmse": None,
                "structured_holdout_count": None,
                "ladder": str(item.ladder),
                "experts": int(item.experts),
                "declared_active_parameters": float(
                    item.declared_active_parameters
                ),
                "declared_active_nonembedding_parameters": float(
                    item.declared_active_nonembedding_parameters
                ),
                "configured_design_total_parameters": float(
                    item.configured_design_total_parameters
                ),
                "configured_total_to_active_ratio": float(
                    item.configured_design_total_parameters
                    / item.declared_active_parameters
                ),
                "configured_total_to_nonembedding_active_ratio": float(
                    item.configured_design_total_parameters
                    / item.declared_active_nonembedding_parameters
                ),
                "runtime_total_parameters": None,
                "claim_boundary": (
                    "configured_design_total_only;runtime_total_parameters_"
                    "unavailable_0_of_16;no_exact_runtime_total_exponent_claim"
                ),
                "evidence_label": "descriptive_release_audit",
            }
        )
    return pd.DataFrame(output).reset_index(drop=True)


def _parameter_basis_sensitivity(
    release_dir: Path,
    fit_dataset: Any,
    *,
    seed: int,
):
    fits = {
        basis: fit_scaling_candidate_ladder(
            fit_dataset,
            starts=PARAMETER_SENSITIVITY_STARTS,
            seed=seed,
            max_nfev=PARAMETER_SENSITIVITY_MAX_NFEV,
            parameter_basis=basis,
        )
        for basis in ("full", "nonembed")
    }
    models = _read_table(
        release_dir,
        "model_configs",
        [
            "ladder",
            "experts",
            "declared_active_parameters",
            "declared_active_nonembedding_parameters",
            "configured_design_total_parameters",
            "runtime_total_parameters",
        ],
    )
    return (
        _parameter_basis_table(
            fits,
            models,
            seed=seed,
            starts=PARAMETER_SENSITIVITY_STARTS,
            max_nfev=PARAMETER_SENSITIVITY_MAX_NFEV,
        ),
        fits,
    )


def _nested_model_comparison(full_basis_fit: dict[str, Any]):
    """Expose the fitted candidate ladder and the intentionally missing stage."""

    import pandas as pd

    selected = full_basis_fit["selected_preliminary_model"]
    fitted_order = list(SCALING_MODEL_ORDER)
    output: list[dict[str, Any]] = []
    previous_fitted_rmse: float | None = None
    stages = (
        (0, "nd_baseline", "fitted"),
        (1, "moe_only", "unsupported_not_fitted"),
        (2, "moe_language_count", "fitted"),
        (3, "expert_language_interaction", "fitted"),
    )
    for stage_order, model, status in stages:
        if status == "fitted":
            candidate = full_basis_fit["candidates"][model]
            mean_holdout = float(candidate["mean_holdout_rmse"])
            output.append(
                {
                    "stage_order": stage_order,
                    "candidate_model": model,
                    "implementation_status": status,
                    "parameter_basis": "full",
                    "fitter_family": "stage1_scaling_fit",
                    "equation_family": "preliminary_per_language_nested_law",
                    "full_fit_weighted_rmse": candidate["full_fit"][
                        "weighted_rmse"
                    ],
                    "parameters_json": json.dumps(
                        candidate["full_fit"]["parameters"],
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "boundary_parameters_json": json.dumps(
                        candidate["full_fit"]["boundary_parameters"],
                        separators=(",", ":"),
                    ),
                    "jacobian_condition": candidate["full_fit"][
                        "jacobian_condition"
                    ],
                    "mean_structured_holdout_rmse": mean_holdout,
                    "delta_holdout_rmse_vs_previous_fitted_stage": (
                        None
                        if previous_fitted_rmse is None
                        else mean_holdout - previous_fitted_rmse
                    ),
                    "structured_holdout_count": len(candidate["holdouts"]),
                    "selected_model": selected,
                    "is_selected_model": model == selected,
                    "unsupported_reason": None,
                    "candidate_order_contract": "->".join(fitted_order),
                    "evidence_label": "exploratory_association",
                }
            )
            previous_fitted_rmse = mean_holdout
        else:
            output.append(
                {
                    "stage_order": stage_order,
                    "candidate_model": model,
                    "implementation_status": status,
                    "parameter_basis": "full",
                    "fitter_family": "stage1_scaling_fit",
                    "equation_family": "preliminary_per_language_nested_law",
                    "full_fit_weighted_rmse": None,
                    "parameters_json": None,
                    "boundary_parameters_json": None,
                    "jacobian_condition": None,
                    "mean_structured_holdout_rmse": None,
                    "delta_holdout_rmse_vs_previous_fitted_stage": None,
                    "structured_holdout_count": 0,
                    "selected_model": selected,
                    "is_selected_model": False,
                    "unsupported_reason": (
                        "separate_moe_only_model_is_not_defined_in_"
                        "stage1_scaling_fit;not_fitted_without_changing_frozen_fitter"
                    ),
                    "candidate_order_contract": "->".join(fitted_order),
                    "evidence_label": "descriptive_method_audit",
                }
            )
    return pd.DataFrame(output).sort_values("stage_order").reset_index(drop=True)


def _fit_diagnostics(release_dir: Path, source_hashes: dict[str, str]):
    import pandas as pd

    receipt_path = (
        release_dir.parent
        / "stage1_abcd_analysis_outputs"
        / "scaling_fit"
        / "exploratory_ad_thesis_fit.json"
    )
    columns = [
        "model",
        "evaluation",
        "weighted_rmse",
        "weighted_mae",
        "weighted_within_language_r2",
        "selected_model",
        "receipt_status",
        "evidence_label",
    ]
    if not receipt_path.is_file():
        return pd.DataFrame(
            [
                {
                    "model": "",
                    "evaluation": "receipt",
                    "weighted_rmse": None,
                    "weighted_mae": None,
                    "weighted_within_language_r2": None,
                    "selected_model": "",
                    "receipt_status": "not_available_not_recomputed",
                    "evidence_label": "exploratory_association",
                }
            ],
            columns=columns,
        )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    expected = receipt.get("source_sha256", {})
    for name in ("readouts", "validation_language", "data_exposure", "model_configs"):
        if expected.get(name) != source_hashes.get(name):
            raise DeepAnalysisError(
                f"Fit receipt source hash does not match release: {name}"
            )
    fit = receipt["fit"]
    output: list[dict[str, Any]] = []
    for model, candidate in sorted(fit["candidates"].items()):
        metrics = candidate["full_fit"]["metrics"]
        output.append(
            {
                "model": model,
                "evaluation": "full_A_D_fit",
                "weighted_rmse": metrics["weighted_rmse"],
                "weighted_mae": metrics["weighted_mae"],
                "weighted_within_language_r2": metrics[
                    "weighted_within_language_r2"
                ],
                "selected_model": fit["selected_model"],
                "receipt_status": "validated_release_hashes",
                "evidence_label": "exploratory_association",
            }
        )
        for holdout, value in sorted(candidate["holdouts"].items()):
            output.append(
                {
                    "model": model,
                    "evaluation": f"holdout:{holdout}",
                    "weighted_rmse": value["test"]["weighted_rmse"],
                    "weighted_mae": value["test"]["weighted_mae"],
                    "weighted_within_language_r2": value["test"][
                        "weighted_within_language_r2"
                    ],
                    "selected_model": fit["selected_model"],
                    "receipt_status": "validated_release_hashes",
                    "evidence_label": "exploratory_association",
                }
            )
        output.append(
            {
                "model": model,
                "evaluation": "mean_structured_holdout",
                "weighted_rmse": candidate["mean_holdout_rmse"],
                "weighted_mae": None,
                "weighted_within_language_r2": None,
                "selected_model": fit["selected_model"],
                "receipt_status": "validated_release_hashes",
                "evidence_label": "exploratory_association",
            }
        )
    return pd.DataFrame(output, columns=columns)


def _fit_residual_tables(
    release_dir: Path,
    rows: Any,
    source_hashes: dict[str, str],
    fit_dataset: Any,
):
    """Recompute receipt-bound predictions and derive balanced calibration."""

    import numpy as np
    import pandas as pd

    diagnostics = _fit_diagnostics(release_dir, source_hashes)
    receipt_path = (
        release_dir.parent
        / "stage1_abcd_analysis_outputs"
        / "scaling_fit"
        / "exploratory_ad_thesis_fit.json"
    )
    if not receipt_path.is_file():
        return diagnostics, pd.DataFrame(), pd.DataFrame()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    fit = receipt["fit"]
    selected = fit["selected_model"]
    selected_fit = fit["candidates"][selected]["full_fit"]
    predictions = prediction_frame(selected_fit, fit_dataset.rows)
    cache_path = (
        release_dir.parent
        / "stage1_abcd_analysis_outputs"
        / "scaling_fit"
        / "exploratory_ad_thesis_fit_predictions.parquet"
    )
    if cache_path.is_file():
        cached = pd.read_parquet(cache_path)
        keys = ["checkpoint_id", "language"]
        compared = predictions.merge(
            cached[keys + ["predicted_loss", "residual"]],
            on=keys,
            suffixes=("_recomputed", "_cached"),
            how="outer",
            indicator=True,
            validate="one_to_one",
        )
        if not compared["_merge"].eq("both").all():
            raise DeepAnalysisError("Cached fit predictions changed their row keys")
        for column in ("predicted_loss", "residual"):
            if not np.allclose(
                compared[f"{column}_recomputed"],
                compared[f"{column}_cached"],
                rtol=1e-10,
                atol=1e-10,
            ):
                raise DeepAnalysisError(
                    f"Cached {column} is not bound to the fit receipt"
                )
    expected = rows[
        [
            "readout_id",
            "language",
            "actual_tokens",
            "realized_self_exposure_tokens",
            "atlas_tao_unigram_adjusted_loss",
        ]
    ].rename(columns={"readout_id": "checkpoint_id"})
    checked = predictions.merge(
        expected,
        on=["checkpoint_id", "language"],
        how="outer",
        suffixes=("", "_release"),
        indicator=True,
        validate="one_to_one",
    )
    if not checked["_merge"].eq("both").all():
        raise DeepAnalysisError("Recomputed predictions do not cover the release")
    numeric_pairs = (
        ("actual_tokens", "actual_tokens_release"),
        ("self_exposure_tokens", "realized_self_exposure_tokens"),
        ("observed_loss", "atlas_tao_unigram_adjusted_loss"),
    )
    for left, right in numeric_pairs:
        if not np.allclose(checked[left], checked[right], rtol=1e-10, atol=1e-10):
            raise DeepAnalysisError(f"Fit prediction release field changed: {left}")
    predictions = predictions.copy()
    predictions["absolute_residual"] = predictions["residual"].abs()
    predictions["squared_residual"] = predictions["residual"] ** 2
    counts = predictions.groupby("trajectory_id", observed=True).size()
    predictions["analysis_weight"] = predictions["trajectory_id"].map(
        1.0 / counts
    )
    predictions["evaluation_scope"] = "in_sample_full_A_D_fit"
    predictions["evidence_label"] = "exploratory_association"
    predictions = predictions.sort_values(
        ["ladder", "experts", "language_count", "actual_tokens", "language"]
    ).reset_index(drop=True)
    predictions["calibration_bin"] = pd.qcut(
        predictions["predicted_loss"], q=10, duplicates="drop"
    ).astype(str)
    calibration_rows: list[dict[str, Any]] = []
    for calibration_bin, group in predictions.groupby(
        "calibration_bin", observed=True
    ):
        weights = group["analysis_weight"].to_numpy(dtype=float)
        weights = weights / weights.sum()
        calibration_rows.append(
            {
                "calibration_bin": calibration_bin,
                "rows": len(group),
                "trajectories": group["trajectory_id"].nunique(),
                "weighted_mean_predicted_loss": float(
                    np.dot(weights, group["predicted_loss"])
                ),
                "weighted_mean_observed_loss": float(
                    np.dot(weights, group["observed_loss"])
                ),
                "weighted_mean_residual": float(
                    np.dot(weights, group["residual"])
                ),
                "weighted_rmse": float(
                    np.sqrt(np.dot(weights, group["squared_residual"]))
                ),
                "weighting": "equal_total_weight_per_trajectory_within_bin",
                "evaluation_scope": "in_sample_full_A_D_fit",
                "evidence_label": "exploratory_association",
            }
        )
    calibration = pd.DataFrame(calibration_rows).sort_values(
        "weighted_mean_predicted_loss"
    ).reset_index(drop=True)
    return diagnostics, predictions, calibration


def _claim_ledger(release_dir: Path, source_hashes: dict[str, str]):
    import pandas as pd

    frozen_path = (
        release_dir.parent
        / "stage1_abcd_analysis_outputs"
        / "scaling_fit"
        / "frozen_cd_m1_score.json"
    )
    frozen_value: float | None = None
    frozen_status = "receipt_missing"
    if frozen_path.is_file():
        receipt = json.loads(frozen_path.read_text(encoding="utf-8"))
        if receipt.get("status") != "real_C_and_D_scored_with_frozen_A_B_model":
            raise DeepAnalysisError("Frozen C/D score receipt status changed")
        expected = receipt.get("source_sha256", {})
        for name in (
            "readouts",
            "validation_language",
            "data_exposure",
            "model_configs",
        ):
            if expected.get(name) != source_hashes.get(name):
                raise DeepAnalysisError(
                    f"Frozen C/D receipt source hash does not match release: {name}"
                )
        try:
            frozen_value = float(receipt["scores"]["combined"]["weighted_rmse"])
        except (KeyError, TypeError, ValueError) as error:
            raise DeepAnalysisError("Frozen C/D weighted RMSE is missing") from error
        frozen_status = "validated_status_and_release_hashes"
    rows = [
        {
            "claim_id": "frozen_cd_m1_score",
            "claim": "Sealed A/B-selected M1 prediction error on untouched C/D",
            "status": frozen_status,
            "value": frozen_value,
            "evidence_label": "frozen_evidence",
            "claim_boundary": "Do not replace with the post-outcome A-D refit",
        },
        {
            "claim_id": "expert_gain",
            "claim": "Sparse expert capacity changes validation loss at matched D_t",
            "status": "estimated_in_analysis",
            "value": None,
            "evidence_label": "exploratory_association",
            "claim_boundary": "One configured seed per cell; not seed-general",
        },
        {
            "claim_id": "language_count_tax",
            "claim": "Increasing K changes common-language loss",
            "status": "estimated_at_matched_actual_tokens_and_matched_D_t",
            "value": None,
            "evidence_label": "exploratory_association",
            "claim_boundary": "Dilution and conditional capacity pressure are separate",
        },
        {
            "claim_id": "routing_specialization",
            "claim": "Within-run language routing becomes specialized or imbalanced",
            "status": "estimated_with_permutation_invariant_metrics",
            "value": None,
            "evidence_label": "exploratory_association",
            "claim_boundary": "Expert identities are aligned only within trajectories",
        },
        {
            "claim_id": "physical_compute",
            "claim": "Unique physical study compute and GPU-board energy",
            "status": "described_without_logical_readout_sums",
            "value": None,
            "evidence_label": "descriptive_systems_result",
            "claim_boundary": "Board energy is not facility energy",
        },
    ]
    return pd.DataFrame(rows)


def _extension_priorities():
    import pandas as pd

    rows = [
        (
            1,
            "seed_replication",
            "Quantify run-to-run uncertainty for the most consequential E x K contrasts",
            "Independent seed replicates are currently one per cell",
            "Replicate a small set selected from the strongest and weakest observed gains",
        ),
        (
            2,
            "expert_learning_rate_sensitivity",
            "Separate expert-capacity effects from optimization sensitivity",
            "A shared optimization recipe may not be equally optimal across E",
            "Local LR sweep at fixed ladder, K, tokens, and data order",
        ),
        (
            3,
            "mixture_intervention",
            "Distinguish token dilution from multilingual interference",
            "Observational K tiers change both composition and per-language exposure",
            "Hold K fixed and intervene on mixture weights for selected common languages",
        ),
        (
            4,
            "intermediate_expert_counts",
            "Resolve curvature between E1, E4, E16, and E32",
            "Four expert levels weakly identify saturation shape",
            "Add E2 and E8 at analysis-selected high-information cells",
        ),
        (
            5,
            "router_ablation",
            "Test whether routing specialization mediates language-level gains",
            "Current routing-loss associations are non-causal",
            "Compare router regularization or balancing at matched architecture and data",
        ),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "priority",
            "experiment_family",
            "question",
            "evidence_gap",
            "minimum_design",
        ],
    ).assign(evidence_label="proposed_confirmation")


def _analysis_support(
    rows: Any,
    expert_matched: Any,
    language_count_matched: Any,
    routing_temporal: Any,
):
    """Expose support for every configured contrast and its censoring rate."""

    import pandas as pd

    output: list[dict[str, Any]] = []
    targets = rows.loc[rows["experts"].ne(1)]
    for (experts, count), eligible in targets.groupby(
        ["experts", "language_count"], observed=True
    ):
        matched = expert_matched.loc[
            expert_matched["experts"].eq(experts)
            & expert_matched["language_count"].eq(count)
        ]
        output.append(
            {
                "analysis": "expert_exposure_matched",
                "stratum": f"E{experts}:K{count}",
                "ladder": "all",
                "experts": int(experts),
                "language_count": int(count),
                "eligible_rows": len(eligible),
                "matched_rows": len(matched),
                "match_coverage_fraction": len(matched) / len(eligible),
                "excluded_outside_support_rows": len(eligible) - len(matched),
                "languages": matched["language"].nunique(),
                "trajectories": matched["trajectory_id"].nunique(),
                "support_scope": "within_observed_D_t_only",
            }
        )
    for reference_k, target_k in LANGUAGE_COUNT_CONTRASTS:
        common = set(rows.loc[rows["language_count"].eq(reference_k), "language"])
        eligible_base = rows.loc[
            rows["language_count"].eq(target_k) & rows["language"].isin(common)
        ]
        for (ladder, experts), eligible in eligible_base.groupby(
            ["ladder", "experts"], observed=True
        ):
            matched = language_count_matched.loc[
                language_count_matched["reference_language_count"].eq(reference_k)
                & language_count_matched["target_language_count"].eq(target_k)
                & language_count_matched["ladder"].eq(ladder)
                & language_count_matched["experts"].eq(experts)
            ]
            output.append(
                {
                    "analysis": "language_count_exposure_matched",
                    "stratum": f"K{reference_k}->K{target_k}:{ladder}:E{experts}",
                    "ladder": ladder,
                    "experts": int(experts),
                    "language_count": int(target_k),
                    "eligible_rows": len(eligible),
                    "matched_rows": len(matched),
                    "match_coverage_fraction": len(matched) / len(eligible),
                    "excluded_outside_support_rows": len(eligible) - len(matched),
                    "languages": matched["language"].nunique(),
                    "trajectories": matched["trajectory_id"].nunique(),
                    "support_scope": "common_languages_within_observed_D_t_only",
                }
            )
    exact = rows.loc[rows["unique_exposure_denominator_status"].eq("exact")]
    for count in TIER_ORDER:
        eligible = rows.loc[rows["language_count"].eq(count)]
        matched = exact.loc[exact["language_count"].eq(count)]
        output.append(
            {
                "analysis": "exact_repetition_inventory",
                "stratum": f"K{count}",
                "ladder": "all",
                "experts": None,
                "language_count": count,
                "eligible_rows": len(eligible),
                "matched_rows": len(matched),
                "match_coverage_fraction": (
                    len(matched) / len(eligible) if len(eligible) else 0.0
                ),
                "excluded_outside_support_rows": len(eligible) - len(matched),
                "eligible_languages": eligible["language"].nunique(),
                "matched_languages": matched["language"].nunique(),
                "languages": matched["language"].nunique(),
                "trajectories": matched["trajectory_id"].nunique(),
                "support_scope": "exact_unique_token_denominator_only",
            }
        )
    output.append(
        {
            "analysis": "routing_temporal_stability",
            "stratum": "all_sparse_trajectories",
            "ladder": "all",
            "experts": None,
            "language_count": None,
            "eligible_rows": len(routing_temporal),
            "matched_rows": len(routing_temporal),
            "match_coverage_fraction": 1.0,
            "excluded_outside_support_rows": 0,
            "languages": routing_temporal["language"].nunique(),
            "trajectories": routing_temporal["trajectory_id"].nunique(),
            "support_scope": "successive_checkpoints_within_same_trajectory",
        }
    )
    result = pd.DataFrame(output)
    result["evidence_label"] = "descriptive_release_fact"
    return result


def _release_audit(
    rows: Any, common_sets: Any, routing_layers: Any, physical: Any
):
    import pandas as pd

    observed = {
        "trajectories": rows["trajectory_id"].nunique(),
        "readouts": rows["readout_id"].nunique(),
        "trained_language_rows": len(rows),
        "routing_rows": OFFICIAL_RELEASE_COUNTS["routing_rows"],
        "exact_inventory_languages": rows.loc[
            rows["exact_unique_language_tokens_including_eod"].notna(), "language"
        ].nunique(),
    }
    output = []
    for check, expected in OFFICIAL_RELEASE_COUNTS.items():
        output.append(
            {
                "check": check,
                "expected": expected,
                "observed": int(observed[check]),
                "passed": int(observed[check]) == expected,
                "evidence_label": "descriptive_release_fact",
            }
        )
    output.extend(
        [
            {
                "check": "language_tiers",
                "expected": 4,
                "observed": common_sets["language_count"].nunique(),
                "passed": common_sets["language_count"].nunique() == 4,
                "evidence_label": "descriptive_release_fact",
            },
            {
                "check": "routing_layer_groups_nonempty",
                "expected": 1,
                "observed": int(not routing_layers.empty),
                "passed": not routing_layers.empty,
                "evidence_label": "descriptive_release_fact",
            },
            {
                "check": "unique_physical_study_rows",
                "expected": 1,
                "observed": len(physical),
                "passed": len(physical) == 1,
                "evidence_label": "descriptive_release_fact",
            },
        ]
    )
    result = pd.DataFrame(output)
    if not result["passed"].all():
        raise DeepAnalysisError("Release audit failed")
    return result


def _write_table(frame: Any, path: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, compression="zstd")
    return {"sha256": _sha256(path), "rows": len(frame)}


def validate_analysis_cache(
    release_dir: Path | str,
    output_dir: Path | str,
) -> dict[str, Any]:
    """Validate that an existing bundle matches its source and implementation."""

    release_dir = Path(release_dir)
    output_dir = Path(output_dir)
    manifest_path = output_dir / "analysis_manifest.json"
    errors: list[str] = []
    if not manifest_path.is_file():
        return {"valid": False, "errors": ["analysis_manifest.json is missing"]}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {"valid": False, "errors": [f"manifest is unreadable: {error}"]}
    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version changed")
    if manifest.get("implementation_sha256") != _sha256(Path(__file__)):
        errors.append("analysis implementation changed")
    for name, expected in manifest.get("source_sha256", {}).items():
        try:
            observed = _sha256(_table_path(release_dir, name))
        except (DeepAnalysisError, OSError) as error:
            errors.append(f"source {name} is unavailable: {error}")
            continue
        if observed != expected:
            errors.append(f"source {name} hash changed")
    receipt_candidates = {
        "exploratory_fit": release_dir.parent
        / "stage1_abcd_analysis_outputs"
        / "scaling_fit"
        / "exploratory_ad_thesis_fit.json",
        "exploratory_predictions": release_dir.parent
        / "stage1_abcd_analysis_outputs"
        / "scaling_fit"
        / "exploratory_ad_thesis_fit_predictions.parquet",
        "frozen_cd_score": release_dir.parent
        / "stage1_abcd_analysis_outputs"
        / "scaling_fit"
        / "frozen_cd_m1_score.json",
    }
    for name, expected in manifest.get("receipt_sha256", {}).items():
        path = receipt_candidates.get(name)
        if path is None or not path.is_file():
            errors.append(f"receipt is missing: {name}")
        elif _sha256(path) != expected:
            errors.append(f"receipt hash changed: {name}")
    for relative, metadata in manifest.get("artifacts", {}).items():
        path = output_dir / relative
        if not path.is_file():
            errors.append(f"artifact is missing: {relative}")
        elif _sha256(path) != metadata.get("sha256"):
            errors.append(f"artifact hash changed: {relative}")
    return {
        "valid": not errors,
        "errors": errors,
        "schema_version": manifest.get("schema_version"),
        "seed": manifest.get("seed"),
    }


def _language_count_plot_summary(language_count: Any):
    """Keep every configured reference-to-target contrast as its own series."""

    observed = set(
        zip(
            language_count["reference_language_count"].astype(int),
            language_count["target_language_count"].astype(int),
        )
    )
    unexpected = observed.difference(LANGUAGE_COUNT_CONTRASTS)
    if unexpected:
        raise DeepAnalysisError(
            f"Unexpected language-count plot contrasts: {sorted(unexpected)}"
        )
    return (
        language_count.groupby(
            [
                "experts",
                "reference_language_count",
                "target_language_count",
            ],
            observed=True,
        )["loss_delta_target_minus_reference"]
        .median()
        .unstack(["reference_language_count", "target_language_count"])
    )


def _plot_outputs(tables: dict[str, Any], figure_dir: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 220,
        }
    )
    definitions: dict[str, tuple[Any, str, str]] = {}

    expert = tables["expert_exposure_matched"]
    expert_summary = (
        expert.groupby(["experts", "language_count"], observed=True)[
            "gain_dense_minus_target"
        ]
        .median()
        .unstack()
    )

    def plot_expert(ax: Any) -> None:
        for count in expert_summary.columns:
            ax.plot(
                expert_summary.index,
                expert_summary[count],
                marker="o",
                label=f"K={count}",
            )
        ax.axhline(0, color="0.35", linewidth=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Experts E")
        ax.set_ylabel("Dense minus sparse loss at matched $D_t$")
        ax.legend(frameon=False, ncol=2)

    definitions["expert_gain"] = (
        plot_expert,
        "Exposure-matched sparse-expert gain",
        "expert_gain",
    )

    language_count = tables["language_count_exposure_matched"]
    language_summary = _language_count_plot_summary(language_count)

    def plot_language_count(ax: Any) -> None:
        for reference_k, target_k in language_summary.columns:
            ax.plot(
                language_summary.index,
                language_summary[(reference_k, target_k)],
                marker="o",
                label=f"K{reference_k} to K{target_k}",
            )
        ax.axhline(0, color="0.35", linewidth=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Experts E")
        ax.set_ylabel("Higher-K minus lower-K loss at matched $D_t$")
        ax.legend(frameon=False)

    definitions["language_count_tax"] = (
        plot_language_count,
        "Conditional multilingual capacity pressure",
        "language_count_tax",
    )

    routing = tables["routing_layers"].copy()
    routing["relative_depth"] = routing.groupby("readout_id", observed=True)[
        "layer_index"
    ].transform(lambda values: values / max(1, values.max()))
    routing_summary = (
        routing.assign(depth_bin=lambda value: np.round(value["relative_depth"], 1))
        .groupby(["experts", "depth_bin"], observed=True)[
            "normalized_language_expert_mutual_information"
        ]
        .median()
        .unstack(0)
    )

    def plot_routing(ax: Any) -> None:
        for experts in routing_summary.columns:
            ax.plot(
                routing_summary.index,
                routing_summary[experts],
                label=f"E={experts}",
            )
        ax.set_xlabel("Relative layer depth")
        ax.set_ylabel("Normalized language-expert MI")
        ax.legend(frameon=False)

    definitions["routing_specialization"] = (
        plot_routing,
        "Routing specialization across depth",
        "routing_specialization",
    )

    systems = tables["systems_readouts"]

    def plot_systems(ax: Any) -> None:
        for experts, group in systems.groupby("experts", observed=True):
            ax.scatter(
                group["logical_readout_attributed_productive_gpu_hours"],
                group["primary_metric_value"],
                s=12,
                alpha=0.55,
                label=f"E={experts}",
            )
        ax.set_xscale("log")
        ax.set_xlabel("Logical attributed GPU-hours (non-additive)")
        ax.set_ylabel("Primary validation loss")
        ax.legend(frameon=False, ncol=2)

    definitions["loss_compute_frontier"] = (
        plot_systems,
        "Observed loss-compute support",
        "loss_compute_frontier",
    )

    dense = tables["dense_equivalent_capacity"]
    dense_supported = dense.loc[
        dense["support_status"].eq("estimated_within_observed_dense_support")
    ]
    dense_summary = (
        dense_supported.groupby(["experts", "language_count"], observed=True)[
            "dense_equivalent_multiplier"
        ]
        .median()
        .unstack()
    )

    def plot_dense_equivalent(ax: Any) -> None:
        for count in dense_summary.columns:
            ax.plot(
                dense_summary.index,
                dense_summary[count],
                marker="o",
                label=f"K={count}",
            )
        ax.axhline(1, color="0.35", linewidth=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Experts E")
        ax.set_ylabel("Dense-equivalent / target active parameters")
        ax.legend(frameon=False, ncol=2)

    definitions["dense_equivalent_capacity"] = (
        plot_dense_equivalent,
        "Observed-support dense-equivalent capacity",
        "dense_equivalent_capacity",
    )

    effects = tables["language_effects"]
    resource_effects = effects.loc[effects["metadata_dimension"].eq("resource")]

    def plot_language_effects(ax: Any) -> None:
        for value, group in resource_effects.groupby("metadata_value", observed=True):
            summary = group.groupby("experts", observed=True)["median_gain"].median()
            ax.plot(summary.index, summary, marker="o", label=str(value))
        zero = tables["k1_zero_shot"].groupby("experts", observed=True)[
            "gain_dense_minus_target"
        ].median()
        ax.plot(
            zero.index,
            zero,
            marker="s",
            linestyle="--",
            color="black",
            label="K1 zero-shot median",
        )
        ax.axhline(0, color="0.35", linewidth=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Experts E")
        ax.set_ylabel("Dense minus sparse loss")
        ax.legend(frameon=False, fontsize=7)

    definitions["language_heterogeneity_zero_shot"] = (
        plot_language_effects,
        "Language heterogeneity and K1 zero-shot",
        "language_heterogeneity_zero_shot",
    )

    repetition = tables["repetition_slopes"]
    repetition_summary = (
        repetition.groupby(["experts", "phase"], observed=True)[
            "loss_slope_per_log_exposure"
        ]
        .median()
        .unstack()
    )

    def plot_repetition(ax: Any) -> None:
        for phase in repetition_summary.columns:
            ax.plot(
                repetition_summary.index,
                repetition_summary[phase],
                marker="o",
                label=phase.replace("_", " "),
            )
        ax.axhline(0, color="0.35", linewidth=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Experts E")
        ax.set_ylabel("Loss slope per log exact exposure")
        ax.legend(frameon=False)

    definitions["repetition_frontier"] = (
        plot_repetition,
        "Learning before and after one exact corpus pass",
        "repetition_frontier",
    )

    calibration = tables["fit_calibration"]

    def plot_fit_diagnostics(ax: Any) -> None:
        if not calibration.empty:
            low = min(
                calibration["weighted_mean_predicted_loss"].min(),
                calibration["weighted_mean_observed_loss"].min(),
            )
            high = max(
                calibration["weighted_mean_predicted_loss"].max(),
                calibration["weighted_mean_observed_loss"].max(),
            )
            ax.plot([low, high], [low, high], color="0.35", linewidth=0.8)
            ax.scatter(
                calibration["weighted_mean_predicted_loss"],
                calibration["weighted_mean_observed_loss"],
                s=24,
            )
        ax.set_xlabel("Mean predicted loss")
        ax.set_ylabel("Mean observed loss")

    definitions["fit_calibration"] = (
        plot_fit_diagnostics,
        "Exploratory A-D fit calibration",
        "fit_calibration",
    )

    mapping: dict[str, dict[str, str]] = {}
    metadata = {
        "Title": "Stage 1 A-D deep analysis",
        "Author": "multilingual-megatron-study",
        "CreationDate": None,
        "ModDate": None,
    }
    for key, (plot, title, stem) in definitions.items():
        fig, ax = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
        plot(ax)
        ax.set_title(title)
        png = figure_dir / f"{stem}.png"
        pdf = figure_dir / f"{stem}.pdf"
        fig.savefig(png, bbox_inches="tight")
        fig.savefig(pdf, bbox_inches="tight", metadata=metadata)
        plt.close(fig)
        mapping[key] = {
            "png": str(Path("figures") / png.name),
            "pdf": str(Path("figures") / pdf.name),
        }
    return mapping


def run_deep_analysis(
    release_dir: Path | str,
    output_dir: Path | str,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Build the deterministic deep-analysis bundle and return its manifest."""

    import pandas as pd

    release_dir = Path(release_dir)
    output_dir = Path(output_dir)
    if not isinstance(seed, int):
        raise DeepAnalysisError("Seed must be an integer")
    # Reuse the thesis fit loader for its strict primary-metric, D_t, provenance,
    # model-parameter, and trajectory-balanced dataset checks.
    fit_dataset = build_release_dataset(release_dir)
    if len(fit_dataset.rows) != OFFICIAL_RELEASE_COUNTS["trained_language_rows"]:
        raise DeepAnalysisError("Thesis-fit dataset row count changed")
    rows = _analysis_rows(release_dir)
    outcome_basis_equivalence = _outcome_basis_equivalence(release_dir)
    common_sets = _common_language_sets(release_dir, rows)
    expert_fixed = _fixed_budget_expert_contrasts(rows)
    expert_matched = _exposure_matched_expert_contrasts(rows)
    k_fixed = _fixed_budget_language_count_contrasts(rows)
    k_matched = _exposure_matched_language_count_contrasts(rows)
    dense_equivalent = _dense_equivalent_capacity(rows)
    conditional_stability = _conditional_stability(
        expert_matched, k_matched
    )
    (
        routing_layers,
        routing_summary,
        routing_temporal_stability,
        routing_language_associations,
    ) = _routing_tables(release_dir, expert_matched)
    repetition_observations, repetition_slopes = _repetition_tables(rows)
    systems, physical = _systems_tables(release_dir)

    source_names = (
        "readouts",
        "validation_language",
        "data_exposure",
        "model_configs",
        "trajectories",
        "language_tier_membership",
        "languages",
        "routing_layers",
        "training_summary",
        "readout_compute_attribution",
        "unique_physical_study_compute",
    )
    source_hashes = {
        name: _sha256(_table_path(release_dir, name)) for name in source_names
    }
    parameter_basis_sensitivity, basis_fits = _parameter_basis_sensitivity(
        release_dir, fit_dataset, seed=seed
    )
    fit_diagnostics, fit_residuals, fit_calibration = _fit_residual_tables(
        release_dir, rows, source_hashes, fit_dataset
    )
    tables: dict[str, Any] = {
        "outcome_basis_equivalence": outcome_basis_equivalence,
        "common_language_sets": common_sets,
        "expert_fixed_budget": expert_fixed,
        "expert_exposure_matched": expert_matched,
        "language_count_fixed_budget": k_fixed,
        "language_count_exposure_matched": k_matched,
        "conditional_stability": conditional_stability,
        "parameter_basis_sensitivity": parameter_basis_sensitivity,
        "nested_model_comparison": _nested_model_comparison(basis_fits["full"]),
        "dense_equivalent_capacity": dense_equivalent,
        "language_effects": _language_effects(release_dir, expert_matched),
        "k1_zero_shot": _k1_zero_shot(release_dir),
        "routing_layers": routing_layers,
        "routing_summary": routing_summary,
        "routing_temporal_stability": routing_temporal_stability,
        "routing_language_associations": routing_language_associations,
        "repetition_observations": repetition_observations,
        "repetition_slopes": repetition_slopes,
        "systems_readouts": systems,
        "physical_compute": physical,
        "fit_diagnostics": fit_diagnostics,
        "fit_residuals": fit_residuals,
        "fit_calibration": fit_calibration,
        "claim_ledger": _claim_ledger(release_dir, source_hashes),
        "extension_priorities": _extension_priorities(),
        "analysis_support": _analysis_support(
            rows,
            expert_matched,
            k_matched,
            routing_temporal_stability,
        ),
    }
    tables["release_audit"] = _release_audit(
        rows, common_sets, routing_layers, physical
    )

    output_dir / "tables"
    figure_dir = output_dir / "figures"
    table_mapping: dict[str, str] = {}
    artifact_metadata: dict[str, Any] = {}
    for key, frame in tables.items():
        if not isinstance(frame, pd.DataFrame):
            raise DeepAnalysisError(f"Analysis table {key} is not a DataFrame")
        relative = Path("tables") / f"{key}.parquet"
        table_mapping[key] = str(relative)
        artifact_metadata[str(relative)] = _write_table(
            frame, output_dir / relative
        )
    figure_mapping = _plot_outputs(tables, figure_dir)
    for variants in figure_mapping.values():
        for relative in variants.values():
            path = output_dir / relative
            artifact_metadata[relative] = {
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
    receipt_candidates = {
        "exploratory_fit": release_dir.parent
        / "stage1_abcd_analysis_outputs"
        / "scaling_fit"
        / "exploratory_ad_thesis_fit.json",
        "exploratory_predictions": release_dir.parent
        / "stage1_abcd_analysis_outputs"
        / "scaling_fit"
        / "exploratory_ad_thesis_fit_predictions.parquet",
        "frozen_cd_score": release_dir.parent
        / "stage1_abcd_analysis_outputs"
        / "scaling_fit"
        / "frozen_cd_m1_score.json",
    }
    receipt_sha256 = {
        name: _sha256(path)
        for name, path in receipt_candidates.items()
        if path.is_file()
    }
    manifest = {
        "schema": SCHEMA_VERSION,
        "schema_version": SCHEMA_VERSION,
        "implementation_sha256": _sha256(Path(__file__)),
        "status": "exploratory_post_outcome_deep_analysis",
        "seed": seed,
        "release": release_dir.name,
        "independent_unit": "trajectory_id",
        "weighting_disclosure": (
            "Tables preserve trajectory IDs; checkpoints and languages are nested "
            "repeated measures, not independent replicates."
        ),
        "primary_metric": PRIMARY_METRIC,
        "safeguards": {
            "token_basis": "actual_tokens",
            "language_exposure_basis": "realized_self_exposure_tokens_D_t",
            "exposure_matching": "log_linear_interpolation_within_observed_support_only",
            "exposure_match_coverage": (
                "analysis_support_reports_eligible_matched_and_censored_rows; "
                "matched_estimates_must_be_read_with_these_denominators"
            ),
            "common_language_comparisons": "nested_observed_tier_membership",
            "routing": (
                "permutation_invariant_within_readout; temporal expert IDs aligned "
                "only within the same trajectory"
            ),
            "repetition": "exact_unique_token_denominators_only",
            "logical_compute": "nonadditive_readout_attribution",
            "physical_compute": "unique_physical_jobs_only",
            "energy": "gpu_board_energy_not_facility_energy",
            "replication": "one_configured_seed_per_cell",
            "outcome_basis_equivalence": (
                "raw_nll_minus_adjusted_loss_is_constant_within_metric_role_"
                "and_language_to_floating_precision"
            ),
            "parameter_basis_sensitivity": (
                "full_and_nonembedding_active_parameter_fits_use_identical_"
                "seed_and_structured_holdouts"
            ),
            "runtime_total_parameters": (
                "unavailable_0_of_16_model_configs;configured_design_totals_"
                "only;no_exact_runtime_total_exponent_claim"
            ),
            "conditional_stability": (
                "delete_one_ladder_observed_grid_sensitivity_not_seed_"
                "confidence_interval"
            ),
            "nested_model_comparison": (
                "moe_only_stage_explicitly_unsupported_and_not_fitted_without_"
                "changing_stage1_scaling_fit"
            ),
        },
        "source_sha256": source_hashes,
        "receipt_sha256": receipt_sha256,
        "tables": table_mapping,
        "figures": figure_mapping,
        "artifacts": artifact_metadata,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "analysis_manifest.json"
    manifest_path.write_text(
        json.dumps(_jsonable(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return _jsonable(manifest)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    manifest = run_deep_analysis(args.release, args.output, seed=args.seed)
    print(
        json.dumps(
            {
                "manifest": str(args.output / "analysis_manifest.json"),
                "tables": len(manifest["tables"]),
                "figures": len(manifest["figures"]),
                "seed": args.seed,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
