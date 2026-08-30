"""Canonical analysis frame and outcome-basis validation for Stage 1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from multilingual_megatron.experiments.thesis.stage1_analysis.common import (
    DeepAnalysisError,
    _read_table,
)
from multilingual_megatron.experiments.thesis.stage1_analysis.constants import (
    OFFICIAL_RELEASE_COUNTS,
    OFFICIAL_VALIDATION_LANGUAGE_ROWS,
    OUTCOME_EQUIVALENCE_TOLERANCE,
    PRIMARY_METRIC,
    TIER_ORDER,
)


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
