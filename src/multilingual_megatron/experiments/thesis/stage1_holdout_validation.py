"""Harden the exploratory Stage-1 A--D structured-holdout analysis.

The sealed A--D release and the predecessor fit receipt are read-only inputs.
This module reproduces the six primary OLS holdouts, computes paired
trajectory-cluster bootstrap intervals conditional on the fitted split models,
and runs non-embedding-parameter and Huber sensitivities. It does not provide
training-seed uncertainty or prospective confirmation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.experiments.thesis import stage1_thesis_fit as thesis_fit
from multilingual_megatron.experiments.thesis.stage1_scaling_fit import (
    FitDataset,
    FitRow,
    Stage1FitError,
)
from multilingual_megatron.experiments.thesis.stage1_thesis_fit import (
    MODEL_ORDER,
    build_release_dataset,
    fit_candidate,
    fit_candidate_ladder,
    predict,
    structured_splits,
)


SCHEMA = "stage1_structured_holdout_validation/v1"
EVIDENCE_LABEL = "exploratory_association"
PRIMARY_VARIANT = "full_active_ols"
SENSITIVITY_VARIANTS = {
    "nonembedding_active_ols": {
        "parameter_basis": "nonembed",
        "objective": "ols",
    },
    "full_active_huber": {
        "parameter_basis": "full",
        "objective": "huber",
    },
}
WHOLE_TRAJECTORY_HOLDOUTS = {
    "largest_ladder_D",
    "E4",
    "E16",
    "E32",
    "K200_common_K50_languages",
}
DEPENDENT_HORIZON_HOLDOUT = "terminal_tokens"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Stage1FitError(f"Cannot read JSON receipt {path}: {error}") from error
    if not isinstance(value, dict):
        raise Stage1FitError(f"Expected an object in JSON receipt {path}")
    return value


def _validate_predecessor_receipt(
    dataset: FitDataset,
    receipt: Mapping[str, Any],
) -> dict[str, Any]:
    if receipt.get("schema") != "stage1_ad_thesis_form_fit/v1":
        raise Stage1FitError("Unexpected predecessor A--D fit receipt schema")
    if receipt.get("status") != "exploratory_post_outcome_thesis_form":
        raise Stage1FitError("Unexpected predecessor A--D fit status")
    if receipt.get("source_sha256") != dataset.source_sha256:
        raise Stage1FitError("Predecessor A--D fit source hashes changed")
    fit = receipt.get("fit")
    if not isinstance(fit, dict):
        raise Stage1FitError("Predecessor A--D fit payload is missing")
    if set(fit.get("candidates", {})) != set(MODEL_ORDER):
        raise Stage1FitError("Predecessor A--D candidate family changed")
    settings = fit.get("fit_settings", {})
    required = ("starts", "seed", "max_nfev", "parameter_basis")
    if any(name not in settings for name in required):
        raise Stage1FitError("Predecessor A--D fit settings are incomplete")
    return fit


def audit_structured_splits(
    rows: Sequence[FitRow],
) -> dict[str, dict[str, Any]]:
    """Verify independent holdouts and label the dependent horizon diagnostic."""

    audit: dict[str, dict[str, Any]] = {}
    splits = structured_splits(rows)
    expected = WHOLE_TRAJECTORY_HOLDOUTS | {DEPENDENT_HORIZON_HOLDOUT}
    if set(splits) != expected:
        raise Stage1FitError(
            f"Structured holdouts changed: expected {sorted(expected)}, "
            f"found {sorted(splits)}"
        )
    for name, (train, test) in splits.items():
        train_ids = {row.trajectory_id for row in train}
        test_ids = {row.trajectory_id for row in test}
        overlap = train_ids & test_ids
        if name in WHOLE_TRAJECTORY_HOLDOUTS:
            if overlap:
                raise Stage1FitError(
                    f"Whole-trajectory holdout {name} has {len(overlap)} overlaps"
                )
            role = "independent_axis_holdout"
        else:
            if overlap != test_ids:
                raise Stage1FitError(
                    "Terminal-token diagnostic must retain earlier checkpoints "
                    "from every evaluated trajectory"
                )
            maximum = {}
            for row in rows:
                maximum[row.trajectory_id] = max(
                    maximum.get(row.trajectory_id, 0.0), row.total_tokens
                )
            if any(row.total_tokens != maximum[row.trajectory_id] for row in test):
                raise Stage1FitError("Terminal-token test contains a non-terminal row")
            role = "dependent_within_trajectory_horizon_diagnostic"
        audit[name] = {
            "role": role,
            "train_rows": len(train),
            "test_rows": len(test),
            "train_trajectories": len(train_ids),
            "test_trajectories": len(test_ids),
            "trajectory_overlap": len(overlap),
        }
    return audit


def _trajectory_mse(rows: Sequence[FitRow], prediction: Any) -> dict[str, float]:
    values: dict[str, list[float]] = {}
    for row, predicted in zip(rows, prediction):
        values.setdefault(row.trajectory_id, []).append(
            (float(predicted) - row.adjusted_loss) ** 2
        )
    return {
        trajectory: float(sum(errors) / len(errors))
        for trajectory, errors in values.items()
    }


def reproduce_primary_holdouts(
    dataset: FitDataset,
    predecessor_fit: Mapping[str, Any],
    *,
    tolerance: float = 1e-7,
) -> dict[str, dict[str, dict[str, float]]]:
    """Recompute split fits and return trajectory-level squared errors."""

    settings = predecessor_fit["fit_settings"]
    starts = int(settings["starts"])
    seed = int(settings["seed"])
    max_nfev = int(settings["max_nfev"])
    parameter_basis = str(settings["parameter_basis"])
    splits = structured_splits(dataset.rows)
    output: dict[str, dict[str, dict[str, float]]] = {}
    for model_index, model in enumerate(MODEL_ORDER):
        model_output: dict[str, dict[str, float]] = {}
        for split_index, (name, (train, test)) in enumerate(splits.items()):
            split_fit = fit_candidate(
                model,
                train,
                starts=starts,
                seed=seed + 1_000 * model_index + 100 * (split_index + 1),
                max_nfev=max_nfev,
                parameter_basis=parameter_basis,
            )
            if not split_fit["optimizer_success"]:
                raise Stage1FitError(
                    f"Primary holdout optimizer failed for {model}/{name}"
                )
            prediction = predict(split_fit, test)
            trajectory_mse = _trajectory_mse(test, prediction)
            reproduced = math.sqrt(sum(trajectory_mse.values()) / len(trajectory_mse))
            expected = float(
                predecessor_fit["candidates"][model]["holdouts"][name]["test"][
                    "weighted_rmse"
                ]
            )
            if not math.isclose(reproduced, expected, rel_tol=0.0, abs_tol=tolerance):
                raise Stage1FitError(
                    f"Primary holdout {model}/{name} changed: "
                    f"{reproduced:.12g} != {expected:.12g}"
                )
            model_output[name] = trajectory_mse
        output[model] = model_output
    return output


def trajectory_cluster_bootstrap(
    trajectory_mse: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    replicates: int = 2_000,
    seed: int = 20260731,
) -> dict[str, Any]:
    """Bootstrap trajectories jointly across holdouts with paired model draws."""

    import numpy as np

    if replicates < 100:
        raise Stage1FitError("At least 100 bootstrap replicates are required")
    models = tuple(MODEL_ORDER)
    holdouts = tuple(trajectory_mse[models[0]])
    for model in models[1:]:
        if tuple(trajectory_mse[model]) != holdouts:
            raise Stage1FitError("Model holdout order changed")
        for holdout in holdouts:
            if set(trajectory_mse[model][holdout]) != set(
                trajectory_mse[models[0]][holdout]
            ):
                raise Stage1FitError("Paired model holdout trajectories changed")
    trajectories = sorted(
        {
            trajectory
            for holdout in holdouts
            for trajectory in trajectory_mse[models[0]][holdout]
        }
    )
    index = {trajectory: position for position, trajectory in enumerate(trajectories)}
    holdout_indices = {
        holdout: np.asarray(
            [index[trajectory] for trajectory in trajectory_mse[models[0]][holdout]],
            dtype=int,
        )
        for holdout in holdouts
    }
    ordered_holdout_trajectories = {
        holdout: list(trajectory_mse[models[0]][holdout]) for holdout in holdouts
    }
    mse_arrays = {
        model: {
            holdout: np.asarray(
                [
                    trajectory_mse[model][holdout][trajectory]
                    for trajectory in ordered_holdout_trajectories[holdout]
                ],
                dtype=float,
            )
            for holdout in holdouts
        }
        for model in models
    }
    draws = {
        model: {holdout: [] for holdout in holdouts} | {"mean": []}
        for model in models
    }
    deltas = {holdout: [] for holdout in holdouts} | {"mean": []}
    generator = np.random.default_rng(seed)
    completed = 0
    while completed < replicates:
        sampled = generator.integers(0, len(trajectories), size=len(trajectories))
        counts = np.bincount(sampled, minlength=len(trajectories)).astype(float)
        if any(float(counts[indices].sum()) == 0.0 for indices in holdout_indices.values()):
            continue
        per_model: dict[str, list[float]] = {}
        for model in models:
            per_model[model] = []
            for holdout in holdouts:
                weights = counts[holdout_indices[holdout]]
                rmse = float(
                    np.sqrt(
                        np.average(
                            mse_arrays[model][holdout],
                            weights=weights,
                        )
                    )
                )
                draws[model][holdout].append(rmse)
                per_model[model].append(rmse)
            draws[model]["mean"].append(float(np.mean(per_model[model])))
        for holdout in holdouts:
            deltas[holdout].append(
                draws["thesis_full_interactions"][holdout][-1]
                - draws["thesis_main_effects"][holdout][-1]
            )
        deltas["mean"].append(
            draws["thesis_full_interactions"]["mean"][-1]
            - draws["thesis_main_effects"]["mean"][-1]
        )
        completed += 1

    def interval(values: Sequence[float]) -> dict[str, float]:
        return {
            "lower_95": float(np.quantile(values, 0.025)),
            "median": float(np.quantile(values, 0.5)),
            "upper_95": float(np.quantile(values, 0.975)),
        }

    return {
        "method": (
            "paired multinomial bootstrap of the 64 trajectory IDs; split-fit "
            "predictions remain fixed"
        ),
        "scope": (
            "conditional held-out design-support uncertainty; excludes "
            "training-fit and seed-to-seed variability"
        ),
        "replicates": replicates,
        "seed": seed,
        "model_intervals": {
            model: {
                evaluation: interval(values)
                for evaluation, values in model_draws.items()
            }
            for model, model_draws in draws.items()
        },
        "paired_full_minus_main_intervals": {
            evaluation: interval(values) for evaluation, values in deltas.items()
        },
    }


def _summarize_ladder(fit: Mapping[str, Any]) -> dict[str, Any]:
    for model, candidate in fit["candidates"].items():
        if not candidate["full_fit"]["optimizer_success"]:
            raise Stage1FitError(f"Sensitivity full-fit optimizer failed for {model}")
        failed = [
            name
            for name, value in candidate["holdouts"].items()
            if not value["fit_diagnostics"]["optimizer_success"]
        ]
        if failed:
            raise Stage1FitError(
                f"Sensitivity holdout optimizers failed for {model}: {failed}"
            )
    return {
        "selected_model": fit["selected_model"],
        "best_mean_holdout_rmse": fit["best_mean_holdout_rmse"],
        "selection_rule": fit["selection_rule"],
        "fit_settings": fit["fit_settings"],
        "candidates": {
            model: {
                "full_fit_weighted_rmse": candidate["full_fit"]["metrics"][
                    "weighted_rmse"
                ],
                "full_fit_diagnostics": {
                    "optimizer_success": candidate["full_fit"]["optimizer_success"],
                    "jacobian_condition": candidate["full_fit"]["jacobian_condition"],
                    "boundary_parameters": candidate["full_fit"][
                        "boundary_parameters"
                    ],
                },
                "mean_holdout_rmse": candidate["mean_holdout_rmse"],
                "holdouts": {
                    name: value["test"]["weighted_rmse"]
                    for name, value in candidate["holdouts"].items()
                },
                "holdout_fit_diagnostics": {
                    name: value["fit_diagnostics"]
                    for name, value in candidate["holdouts"].items()
                },
            }
            for model, candidate in fit["candidates"].items()
        },
    }


def _primary_summary(predecessor_fit: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "selected_model": predecessor_fit["selected_model"],
        "best_mean_holdout_rmse": predecessor_fit["best_mean_holdout_rmse"],
        "selection_rule": predecessor_fit["selection_rule"],
        "fit_settings": predecessor_fit["fit_settings"] | {
            "objective": "ols",
            "huber_scale": None,
        },
        "candidates": {
            model: {
                "full_fit_weighted_rmse": candidate["full_fit"]["metrics"][
                    "weighted_rmse"
                ],
                "full_fit_diagnostics": {
                    "optimizer_success": candidate["full_fit"]["optimizer_success"],
                    "jacobian_condition": candidate["full_fit"]["jacobian_condition"],
                    "boundary_parameters": candidate["full_fit"][
                        "boundary_parameters"
                    ],
                },
                "mean_holdout_rmse": candidate["mean_holdout_rmse"],
                "holdouts": {
                    name: value["test"]["weighted_rmse"]
                    for name, value in candidate["holdouts"].items()
                },
                "holdout_fit_diagnostics": {
                    name: value["fit_diagnostics"]
                    for name, value in candidate["holdouts"].items()
                },
            }
            for model, candidate in predecessor_fit["candidates"].items()
        },
    }


def _long_table(
    variants: Mapping[str, Mapping[str, Any]],
    bootstrap: Mapping[str, Any],
):
    import pandas as pd

    records: list[dict[str, Any]] = []
    for variant, result in variants.items():
        for model, candidate in result["candidates"].items():
            values = candidate["holdouts"] | {
                "mean": candidate["mean_holdout_rmse"],
            }
            for evaluation, rmse in values.items():
                interval = (
                    bootstrap["model_intervals"][model][evaluation]
                    if variant == PRIMARY_VARIANT
                    else {}
                )
                records.append(
                    {
                        "record_type": "candidate_metric",
                        "variant": variant,
                        "model": model,
                        "evaluation": evaluation,
                        "weighted_rmse": rmse,
                        "lower_95": interval.get("lower_95"),
                        "upper_95": interval.get("upper_95"),
                        "selected_model": result["selected_model"],
                        "evidence_label": EVIDENCE_LABEL,
                        "uncertainty_scope": (
                            bootstrap["scope"]
                            if variant == PRIMARY_VARIANT
                            else "point_estimate_sensitivity_only"
                        ),
                    }
                )
    primary = variants[PRIMARY_VARIANT]["candidates"]
    delta_values = {
        holdout: (
            primary["thesis_full_interactions"]["holdouts"][holdout]
            - primary["thesis_main_effects"]["holdouts"][holdout]
        )
        for holdout in primary["thesis_main_effects"]["holdouts"]
    }
    delta_values["mean"] = (
        primary["thesis_full_interactions"]["mean_holdout_rmse"]
        - primary["thesis_main_effects"]["mean_holdout_rmse"]
    )
    for evaluation, delta in delta_values.items():
        interval = bootstrap["paired_full_minus_main_intervals"][evaluation]
        records.append(
            {
                "record_type": "paired_model_delta",
                "variant": PRIMARY_VARIANT,
                "model": "thesis_full_interactions_minus_thesis_main_effects",
                "evaluation": evaluation,
                "weighted_rmse": delta,
                "lower_95": interval["lower_95"],
                "upper_95": interval["upper_95"],
                "selected_model": variants[PRIMARY_VARIANT]["selected_model"],
                "evidence_label": EVIDENCE_LABEL,
                "uncertainty_scope": bootstrap["scope"],
            }
        )
    return pd.DataFrame.from_records(records)


def _conclusion(
    variants: Mapping[str, Mapping[str, Any]],
    bootstrap: Mapping[str, Any],
) -> dict[str, Any]:
    primary = variants[PRIMARY_VARIANT]
    selected = primary["selected_model"]
    sensitivity_selected = {
        name: value["selected_model"]
        for name, value in variants.items()
        if name != PRIMARY_VARIANT
    }
    holdouts = primary["candidates"][selected]["holdouts"]
    hardest = max(holdouts, key=holdouts.get)
    easiest = min(holdouts, key=holdouts.get)
    delta = (
        primary["candidates"]["thesis_full_interactions"]["mean_holdout_rmse"]
        - primary["candidates"]["thesis_main_effects"]["mean_holdout_rmse"]
    )
    delta_interval = bootstrap["paired_full_minus_main_intervals"]["mean"]
    stable = all(value == selected for value in sensitivity_selected.values())
    return {
        "primary_selected_model": selected,
        "sensitivity_selected_models": sensitivity_selected,
        "selection_stable_across_sensitivities": stable,
        "hardest_holdout": hardest,
        "hardest_holdout_rmse": holdouts[hardest],
        "easiest_holdout": easiest,
        "easiest_holdout_rmse": holdouts[easiest],
        "mean_full_minus_main_rmse": delta,
        "mean_full_minus_main_lower_95": delta_interval["lower_95"],
        "mean_full_minus_main_upper_95": delta_interval["upper_95"],
        "paper_safe_interpretation": (
            "Retain the simpler main-effects law under the frozen 5% rule; "
            "the candidates are practically tied and the result does not show "
            "that interactions are absent."
            if stable and selected == "thesis_main_effects"
            else "Form selection is sensitivity-dependent; do not freeze an "
            "A--D predictor without a separate review."
        ),
        "claim_boundary": (
            "Exploratory internal validation only. The intervals are not "
            "training-seed uncertainty and no beyond-D model was trained from "
            "a frozen A--D prediction."
        ),
    }


def _write_report(
    path: Path,
    variants: Mapping[str, Mapping[str, Any]],
    bootstrap: Mapping[str, Any],
    conclusion: Mapping[str, Any],
) -> None:
    primary = variants[PRIMARY_VARIANT]
    lines = [
        "# Stage 1 structured-holdout validation",
        "",
        "**Evidence label:** Exploratory association.",
        "",
        "## Primary axis-specific results",
        "",
        "| Holdout | Main effects RMSE | Full interactions RMSE | Full - main | 95% conditional interval for delta |",
        "|---|---:|---:|---:|---:|",
    ]
    main = primary["candidates"]["thesis_main_effects"]
    full = primary["candidates"]["thesis_full_interactions"]
    for holdout in main["holdouts"]:
        delta = full["holdouts"][holdout] - main["holdouts"][holdout]
        interval = bootstrap["paired_full_minus_main_intervals"][holdout]
        lines.append(
            f"| `{holdout}` | {main['holdouts'][holdout]:.6f} | "
            f"{full['holdouts'][holdout]:.6f} | {delta:+.6f} | "
            f"[{interval['lower_95']:+.6f}, {interval['upper_95']:+.6f}] |"
        )
    mean_delta = full["mean_holdout_rmse"] - main["mean_holdout_rmse"]
    mean_interval = bootstrap["paired_full_minus_main_intervals"]["mean"]
    lines.extend(
        [
            f"| **Mean** | **{main['mean_holdout_rmse']:.6f}** | "
            f"**{full['mean_holdout_rmse']:.6f}** | **{mean_delta:+.6f}** | "
            f"**[{mean_interval['lower_95']:+.6f}, "
            f"{mean_interval['upper_95']:+.6f}]** |",
            "",
            "The expert, language-count, and largest-model splits hold out whole "
            "trajectories. `terminal_tokens` is a dependent within-trajectory "
            "horizon diagnostic.",
            "",
            "## Sensitivity selections",
            "",
            "| Variant | Selected model | Main-effects mean RMSE | Full-interaction mean RMSE |",
            "|---|---|---:|---:|",
        ]
    )
    for name, result in variants.items():
        lines.append(
            f"| `{name}` | `{result['selected_model']}` | "
            f"{result['candidates']['thesis_main_effects']['mean_holdout_rmse']:.6f} | "
            f"{result['candidates']['thesis_full_interactions']['mean_holdout_rmse']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- {conclusion['paper_safe_interpretation']}",
            f"- Hardest axis: `{conclusion['hardest_holdout']}` "
            f"(RMSE {conclusion['hardest_holdout_rmse']:.6f}).",
            f"- Easiest axis: `{conclusion['easiest_holdout']}` "
            f"(RMSE {conclusion['easiest_holdout_rmse']:.6f}).",
            f"- {conclusion['claim_boundary']}",
            "",
            f"Bootstrap scope: {bootstrap['scope']}.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_holdout_validation(
    release_dir: Path | str,
    predecessor_receipt_path: Path | str,
    output_dir: Path | str,
    *,
    bootstrap_replicates: int = 2_000,
    bootstrap_seed: int = 20260731,
    huber_scale: float = 0.05,
) -> dict[str, Any]:
    release_dir = Path(release_dir)
    predecessor_receipt_path = Path(predecessor_receipt_path)
    output_dir = Path(output_dir)
    dataset = build_release_dataset(release_dir)
    if len({row.trajectory_id for row in dataset.rows}) != 64:
        raise Stage1FitError("Expected exactly 64 A--D trajectories")
    predecessor_receipt = _load_json(predecessor_receipt_path)
    predecessor_fit = _validate_predecessor_receipt(dataset, predecessor_receipt)
    split_audit = audit_structured_splits(dataset.rows)
    trajectory_mse = reproduce_primary_holdouts(dataset, predecessor_fit)
    bootstrap = trajectory_cluster_bootstrap(
        trajectory_mse,
        replicates=bootstrap_replicates,
        seed=bootstrap_seed,
    )
    settings = predecessor_fit["fit_settings"]
    variants: dict[str, Any] = {
        PRIMARY_VARIANT: _primary_summary(predecessor_fit),
    }
    for offset, (name, variant) in enumerate(SENSITIVITY_VARIANTS.items(), start=1):
        fit = fit_candidate_ladder(
            dataset,
            starts=int(settings["starts"]),
            seed=int(settings["seed"]) + 10_000 * offset,
            max_nfev=int(settings["max_nfev"]),
            parameter_basis=variant["parameter_basis"],
            objective=variant["objective"],
            huber_scale=huber_scale,
        )
        variants[name] = _summarize_ladder(fit)
    conclusion = _conclusion(variants, bootstrap)
    table = _long_table(variants, bootstrap)

    output_dir.mkdir(parents=True, exist_ok=True)
    table_path = output_dir / "structured_holdout_validation.parquet"
    report_path = output_dir / "structured_holdout_validation.md"
    receipt_path = output_dir / "structured_holdout_validation.json"
    table.to_parquet(table_path, index=False, compression="zstd")
    _write_report(report_path, variants, bootstrap, conclusion)
    payload = {
        "schema": SCHEMA,
        "status": "exploratory_internal_validation_hardened",
        "evidence_label": EVIDENCE_LABEL,
        "source_paths": dataset.source_paths,
        "source_sha256": dataset.source_sha256,
        "predecessor_receipt": {
            "path": str(predecessor_receipt_path.resolve()),
            "sha256": _sha256(predecessor_receipt_path),
            "schema": predecessor_receipt["schema"],
        },
        "implementation": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256(Path(__file__)),
        },
        "fitter_implementation": {
            "path": str(Path(thesis_fit.__file__).resolve()),
            "sha256": _sha256(Path(thesis_fit.__file__)),
        },
        "split_audit": split_audit,
        "primary_reproduction": {
            "tolerance": 1e-7,
            "status": "reproduced_within_absolute_tolerance",
        },
        "bootstrap": bootstrap,
        "variants": variants,
        "conclusion": conclusion,
        "artifacts": {
            "table": {
                "path": str(table_path.resolve()),
                "sha256": _sha256(table_path),
                "rows": len(table),
            },
            "report": {
                "path": str(report_path.resolve()),
                "sha256": _sha256(report_path),
            },
        },
    }
    receipt_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--predecessor-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=2_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260731)
    parser.add_argument("--huber-scale", type=float, default=0.05)
    args = parser.parse_args(argv)
    result = run_holdout_validation(
        args.release,
        args.predecessor_receipt,
        args.output,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed,
        huber_scale=args.huber_scale,
    )
    print(json.dumps(result["conclusion"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
