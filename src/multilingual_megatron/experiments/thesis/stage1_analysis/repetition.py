"""Exact-denominator repetition diagnostics for Stage 1."""

from __future__ import annotations

from typing import Any

from multilingual_megatron.experiments.thesis.stage1_analysis.common import DeepAnalysisError
from multilingual_megatron.experiments.thesis.stage1_analysis.constants import (
    OFFICIAL_RELEASE_COUNTS,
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
