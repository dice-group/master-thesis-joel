"""Stage 1 systems-cost accounting and Pareto summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from multilingual_megatron.experiments.thesis.stage1_analysis.common import (
    DeepAnalysisError,
    _read_table,
)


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
