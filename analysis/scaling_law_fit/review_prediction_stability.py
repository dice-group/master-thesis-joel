"""Paired configuration-block sensitivity of frozen held-out predictions.

Resample whole trajectories, preserving their language/checkpoint rows and
sharing draw weights when a trajectory appears in more than one holdout.
This conditions on the fitted models and observed grid; it does not estimate
new-seed, refitting, or model-selection uncertainty.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def run(parent, control, output):
    paths = [parent / "recovery/v2/report/predictions.parquet", control / "report/predictions.parquet"]
    models = ["ATLAS-full-total-positive-T100-L10", "RN14-stored-reuse", "RN12-stored-common-K"]
    folds = ["largest_N_act", "E32", "K200_common_languages"]
    rows = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    rows = rows[rows.model.isin(models) & rows.fold.isin(folds) & rows.arm.eq("lbfgsb_box") & rows.case.eq("grid")].copy()
    keys = ["fold", "trajectory_id", "readout_id", "language"]
    for name in models[1:]:
        a = rows[rows.model.eq(models[0])].set_index(keys).sort_index()
        b = rows[rows.model.eq(name)].set_index(keys).sort_index()
        pd.testing.assert_index_equal(a.index, b.index)
        np.testing.assert_allclose(a.adjusted_loss, b.adjusted_loss, atol=1e-12, rtol=0)
    rows["se"] = (rows.prediction-rows.adjusted_loss)**2
    blocks = rows.groupby(["fold", "trajectory_id", "model"]).se.mean().unstack("model")
    counts = blocks.groupby("fold").size()
    assert (counts == 16).all()
    ids = sorted(blocks.index.get_level_values("trajectory_id").unique())
    rng = np.random.default_rng(20261011)
    weights = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=10000)
    positions = {t: i for i, t in enumerate(ids)}
    boot, point, wins = {}, {}, []
    for fold in folds:
        b = blocks.loc[fold]
        w = weights[:, [positions[t] for t in b.index]]
        assert np.all(w.sum(axis=1) > 0)
        for name in models:
            boot[name, fold] = np.sqrt((w @ b[name].to_numpy())/w.sum(axis=1))
            point[name, fold] = float(np.sqrt(b[name].mean()))
        for name, reference in [(models[1], models[0]), (models[2], models[0]), (models[2], models[1])]:
            wins.append(dict(fold=fold, model=name, reference=reference,
                lower_error_configurations=int((b[name] < b[reference]).sum()), configurations=len(b)))
    summaries = []
    for name, reference in [(models[1], models[0]), (models[2], models[0]), (models[2], models[1])]:
        mean = np.mean([boot[name, f] for f in folds], axis=0)
        ref = np.mean([boot[reference, f] for f in folds], axis=0)
        estimate = np.mean([point[name, f] for f in folds])
        ref_estimate = np.mean([point[reference, f] for f in folds])
        low, high = np.quantile(1-mean/ref, [.025, .975])
        dlow, dhigh = np.quantile(mean-ref, [.025, .975])
        summaries.append(dict(model=name, reference=reference, mean_rmse=estimate,
            relative_reduction=1-estimate/ref_estimate, relative_low=low, relative_high=high,
            rmse_difference=estimate-ref_estimate, difference_low=dlow, difference_high=dhigh))
    output.mkdir(parents=True, exist_ok=False)
    blocks.to_csv(output / "configuration_mse.csv")
    pd.DataFrame(wins).to_csv(output / "wins.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "summary.csv", index=False)
    receipt = dict(inputs={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[Path(__file__)]},
        bootstrap_seed=20261011, draws=10000, unique_trajectory_blocks=len(ids), paired=True,
        weighting="equal configuration MSE within fold; arithmetic mean of fold RMSEs",
        scope="conditional on fixed fits and observed configurations; excludes training-seed, refitting and model-selection uncertainty")
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(pd.DataFrame(wins).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    for name in ("parent", "control", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.parent, args.control, args.output)
