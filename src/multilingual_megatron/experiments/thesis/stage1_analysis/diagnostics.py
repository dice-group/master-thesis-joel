"""Parameter-basis sensitivity, nested fits, and residual diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from multilingual_megatron.experiments.thesis.stage1_analysis.common import (
    DeepAnalysisError,
    _read_table,
)
from multilingual_megatron.experiments.thesis.stage1_analysis.constants import (
    PARAMETER_SENSITIVITY_MAX_NFEV,
    PARAMETER_SENSITIVITY_STARTS,
)
from multilingual_megatron.experiments.thesis.stage1_scaling_fit import (
    MODEL_ORDER as SCALING_MODEL_ORDER,
    fit_candidate_ladder as fit_scaling_candidate_ladder,
)
from multilingual_megatron.experiments.thesis.stage1_thesis_fit import prediction_frame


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
