"""Expert-permutation-invariant Stage 1 routing diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from multilingual_megatron.experiments.thesis.stage1_analysis.common import (
    DeepAnalysisError,
    _read_table,
)
from multilingual_megatron.experiments.thesis.stage1_analysis.constants import (
    OFFICIAL_RELEASE_COUNTS,
)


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
