"""Stage 1 artifact validation, table writes, and figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from multilingual_megatron.experiments.thesis.stage1_analysis.common import (
    DeepAnalysisError,
    IMPLEMENTATION_DIGEST_ALGORITHM,
    _implementation_file_sha256,
    _implementation_sha256,
    _sha256,
    _table_path,
)
from multilingual_megatron.experiments.thesis.stage1_analysis.constants import (
    LANGUAGE_COUNT_CONTRASTS,
    SCHEMA_VERSION,
)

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
    if manifest.get("implementation_sha256") != _implementation_sha256():
        errors.append("analysis implementation changed")
    if manifest.get("implementation_digest_algorithm") not in (
        None,
        IMPLEMENTATION_DIGEST_ALGORITHM,
    ):
        errors.append("analysis implementation digest algorithm changed")
    expected_implementation_files = manifest.get("implementation_files_sha256")
    if (
        expected_implementation_files is not None
        and expected_implementation_files != _implementation_file_sha256()
    ):
        errors.append("analysis implementation file inventory changed")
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
