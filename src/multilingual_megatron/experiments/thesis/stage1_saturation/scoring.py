"""Health-gated heldout, pressure and policy scores for the fixed ablations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import ablation
from .common import context, load_export_module, read_json, write_json
from .frozen import balanced_metrics, load_seed_rows


def rmse_changes(frame, keys):
    """Pair each restricted law with its parent on identical diagnostic cells."""
    wide = frame.pivot(index=keys, columns="model", values="rmse")
    comparisons = []
    for model in ablation.MODELS:
        tied = model + "-tied"
        if model not in wide or tied not in wide:
            continue
        pair = wide[[model, tied]].dropna().rename(columns={model: "rmse_free", tied: "rmse_tied"})
        pair["parent_model"] = model
        pair["delta_rmse"] = pair.rmse_tied - pair.rmse_free
        comparisons.append(pair.reset_index())
    if not comparisons:
        raise ValueError("No matched free/tied diagnostic cells")
    return pd.concat(comparisons, ignore_index=True)


def paired_pressure(rows, selected, predict, reference_k):
    """Observed target endpoints, reference interpolation in log realized D_t."""
    records = []
    groups = {key: group.sort_values("D_t") for key, group in rows[rows.K.eq(reference_k)].groupby(["ladder", "E", "language"])}
    for key, target in rows[rows.K.eq(200)].groupby(["ladder", "E", "language"]):
        reference = groups.get(key)
        if reference is None:
            continue
        target = target[target.D_t.between(reference.D_t.min(), reference.D_t.max())].copy()
        if target.empty:
            continue
        if reference.D_t.duplicated().any():
            raise ValueError("Non-unique target-exposure curve")
        feature = target.copy()
        feature["K"] = reference_k
        for column in ("D_total", "D_family", "D_script", "D_other"):
            feature[column] = np.interp(target.D_t, reference.D_t, reference[column])
        np.testing.assert_allclose(feature[["D_t", "D_family", "D_script", "D_other"]].sum(axis=1),
                                   feature.D_total, rtol=1e-12, atol=1e-6)
        observed = target.adjusted_loss.to_numpy()-np.interp(np.log(target.D_t), np.log(reference.D_t), reference.adjusted_loss)
        predicted = predict("restricted", selected, target)-predict("restricted", selected, feature)
        for (_, row), obs, pred in zip(target.iterrows(), observed, predicted):
            records.append({"trajectory_id": row.trajectory_id, "readout_id": row.readout_id,
                "ladder": row.ladder, "E": int(row.E), "language": row.language,
                "D_total": float(row.D_total), "D_t": float(row.D_t), "reference_K": reference_k,
                "observed_pressure": float(obs), "predicted_pressure": float(pred),
                "pressure_error": float(pred-obs)})
    return pd.DataFrame(records)


def run(repo: Path, output: Path):
    ablation.verify_numerics(repo, output)
    c = context(repo)
    root = c["supp"] / "evidence/fits"
    fit_rows = pd.read_parquet(root / "fit_rows.parquet")
    folds = read_json(root / "folds.json")
    selected = read_json(root / "selected.json")
    predict = load_export_module(c["supp"] / "scripts/regenerate.py", "regenerate").model_prediction
    seeds, seed_receipt = load_seed_rows(repo)
    packet = read_json(output / "ablation/plan.json")
    cell_reports, predictions, seed_predictions, pressure = [], [], [], []
    for task in packet["tasks"]:
        path = output / f"ablation/cell-{task['task_id']}.json"
        if not path.exists():
            cell_reports.append({"model": task["model"], "fold": task["fold"], "status": "not_finished"})
            continue
        cell = ablation.validate_cell(output, task)
        profile = ablation.load_profile(repo, task)
        health = profile.health(cell["selected"]) if cell["selected"] else {"healthy": False}
        eligible = cell["status"] == "healthy" and health["healthy"]
        cell_reports.append({"model": task["model"], "fold": task["fold"], "status": "healthy" if eligible else "unresolved",
            "attempts": cell["attempts"], "successful_attempts": cell["successful_attempts"],
            "selected_health": health, "restricted_better_than_frozen_free": cell["restricted_better_than_frozen_free"],
            "objective": cell["selected"]["objective"] if cell["selected"] else None,
            "frozen_free_objective": cell["frozen_free_training_objective"],
            "heldout_scores_computed": bool(eligible)})
        if not eligible:
            continue
        model, fold = task["model"], task["fold"]
        selected[fold][model] = ablation.portable(cell["selected"])
        member = folds[fold]["membership"]
        for name in (task["parent_model"], model):
            coefficients = selected[fold][name]
            known = {v["language"] for v in coefficients["language_coefficients"]}
            test = fit_rows[fit_rows.trajectory_id.isin(member["test_trajectory_ids"])
                            & fit_rows.language.isin(member["score_languages"])].copy()
            if member["test_readout_ids"]:
                test = test[test.readout_id.isin(member["test_readout_ids"])]
            test["prediction"] = predict(name, coefficients, test)
            test["model"], test["fold"] = name, fold
            predictions.append(test)
            if fold in ("E32", "K200_common_languages"):
                match = seeds[seeds.primary_trajectory_id.isin(member["test_trajectory_ids"])
                              & seeds.language.isin(member["score_languages"])].copy()
                match["prediction"] = predict(name, coefficients, match)
                match["model"], match["fold"] = name, fold
                seed_predictions.append(match)
            available = fit_rows[fit_rows.language.isin(known)]
            for reference_k in (12, 50):
                p = paired_pressure(available, coefficients, predict, reference_k)
                p = p[p.trajectory_id.isin(member["test_trajectory_ids"])]
                pressure.append(p.assign(model=name, fold=fold))
    destination = output / "ablation"
    write_json(destination / "selected_portable.json", selected)
    if not predictions:
        report = {"status": "no_healthy_cells", "cells": cell_reports}
        write_json(destination / "report.json", report)
        return report
    primary = pd.concat(predictions, ignore_index=True)
    primary.to_parquet(destination / "test_predictions.parquet", index=False)
    metrics, horizons, tails = [], [], []
    for (fold, model), rows in primary.groupby(["fold", "model"]):
        for weighting in ("trajectory", "language_macro"):
            metrics.append(dict(fold=fold, model=model, weighting=weighting, **balanced_metrics(rows, weighting)))
        for (ladder, total), group in rows.groupby(["ladder", "D_total"]):
            horizons.append(dict(fold=fold, model=model, ladder=ladder, D_total=total, **balanced_metrics(group)))
        for (ladder, e, k), group in rows.groupby(["ladder", "E", "K"]):
            # Endpoint-specific failure table: all recipes, no best-result filtering.
            last = group[group.D_total.eq(group.D_total.max())]
            tails.append(dict(fold=fold, model=model, ladder=ladder, E=e, K=k,
                              D_total=last.D_total.iloc[0], **balanced_metrics(last)))
    pd.DataFrame(metrics).to_csv(destination / "metrics.csv", index=False)
    pd.DataFrame(horizons).to_csv(destination / "horizon_metrics.csv", index=False)
    pd.DataFrame(tails).to_csv(destination / "tail_metrics.csv", index=False)
    rmse_changes(pd.DataFrame(horizons), ["fold", "ladder", "D_total"]).to_csv(
        destination / "horizon_rmse_changes.csv", index=False)
    rmse_changes(pd.DataFrame(tails), ["fold", "ladder", "E", "K", "D_total"]).to_csv(
        destination / "tail_rmse_changes.csv", index=False)
    if seed_predictions:
        seed_frame = pd.concat(seed_predictions, ignore_index=True)
        seed_frame.to_parquet(destination / "seed_predictions.parquet", index=False)
        records, seed_horizons = [], []
        for (fold, model, seed), rows in seed_frame.groupby(["fold", "model", "model_seed"]):
            records.append(dict(fold=fold, model=model, model_seed=seed, **balanced_metrics(rows)))
            for tokens, group in rows.groupby("nominal_tokens"):
                seed_horizons.append(dict(fold=fold, model=model, model_seed=seed,
                                         nominal_tokens=tokens, **balanced_metrics(group)))
        pd.DataFrame(records).to_csv(destination / "seed_metrics.csv", index=False)
        pd.DataFrame(seed_horizons).to_csv(destination / "seed_horizon_metrics.csv", index=False)
        rmse_changes(pd.DataFrame(seed_horizons), ["fold", "model_seed", "nominal_tokens"]).to_csv(
            destination / "seed_horizon_rmse_changes.csv", index=False)
    pressure_rows = pd.concat(pressure, ignore_index=True)
    pressure_rows.to_csv(destination / "pressure_rows.csv", index=False)
    groups = ["fold", "model", "reference_K", "ladder", "E"]
    # Each target language receives equal weight within a recipe, independent of
    # its number of supported matched-exposure endpoints.
    avg = pressure_rows.groupby(groups+["language"])[["observed_pressure", "predicted_pressure"]].mean()
    average = avg.groupby(groups).mean().reset_index()
    average.to_csv(destination / "pressure_by_recipe.csv", index=False)
    pressure_scores = pressure_rows.groupby(["fold", "model", "reference_K", "trajectory_id"]).pressure_error.apply(lambda x: float(np.mean(x*x)))
    pressure_scores.groupby(["fold", "model", "reference_K"]).mean().pow(.5).rename("rmse").reset_index().to_csv(destination / "pressure_metrics.csv", index=False)
    # Existing fixed-cohort policy problem and three existing interpolators.
    load_export_module(c["supp"] / "scripts/smoothing.py", "smoothing")
    port = load_export_module(c["supp"] / "scripts/portable_analysis.py", "stage1_policy_replay")
    policy_context = read_json(root / "policy_context.json")
    policy_models = {name: value for name, value in selected["K200_common_languages"].items()
                     if name in ("M5-ND", "M6-ND", "M5-ND-tied", "M6-ND-tied")}
    policy_metrics, decisions = port.decision_analysis(pd.read_parquet(root / "policy_rows.parquet"),
        policy_models, policy_context["cohorts"], policy_context["penalty"])
    policy_metrics.to_csv(destination / "policy_metrics.csv", index=False)
    decisions.to_csv(destination / "policy_decisions.csv", index=False)
    report = {"status": "complete" if all(v["status"] == "healthy" for v in cell_reports) else "numerically_incomplete",
              "cells": cell_reports, "seed_input_verification": seed_receipt["status"],
              "selection": "training objective only; no selection on original or added-seed scores",
              "pressure_scope": "K200 minus K12/common12 or K50/common50; reference loss interpolated in log realized exposure; predicted features within reference support",
              "pressure_fold_note": "Only target trajectories are held out; K200-fold reference K12/K50 curves are training evidence.",
              "comparability_rule": "A restricted objective better than archived free flags optimization comparability; no nested superiority inference.",
              "uncertainty": "No seed-population CI; interpolation variants are sensitivity, not sampling uncertainty"}
    write_json(destination / "report.json", report)
    return report
