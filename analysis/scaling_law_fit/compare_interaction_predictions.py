"""Compare saved laws on identical held-out expert--coverage contrasts.

No fitting, model selection, extrapolation, or manuscript writes. The historical
five-point diagnostic is reproduced before extending it to every supported knot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from multilingual_megatron.experiments.studies.stage1_fit.coverage_laws.diagnostics import (
    FIELDS, expert_coverage,
)

KEYS = ["trajectory_id", "readout_id", "language"]
MODELS = (
    "Chinchilla-target-local", "JointMoE-JH-local",
    "ATLAS-full-active-positive-T100-L10", "ATLAS-full-total-positive-T100-L10",
    "M2", "M5-ND", "RN14-stored-reuse",
    "J0", "M1", "M6-ND", "RN13-psi-tied", "RN14-no-ridge",
)
CORNERS = {(200, 1): 1, (200, 32): -1, (12, 1): -1, (12, 32): 1}
SIGN_TOLERANCE = 1e-10


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contrasts(rows, regime, sampling):
    """Interpolate each corner in log D_t on their intersection, within regime."""
    rows = rows[rows.ladder.eq("D") & rows.K.isin([12, 200]) & rows.E.isin([1, 32])]
    result = []
    for language, group in rows.groupby("language", sort=True):
        if regime == "pre_repeat":
            group = group[group.D_t <= group.U_t]
        elif regime == "repeated":
            group = group[group.D_t > group.U_t]
        elif regime != "all_support":
            raise ValueError(regime)
        curves = {key: c.sort_values("D_t") for key, c in group.groupby(["K", "E"])}
        if set(curves) != set(CORNERS) or any(len(c) < 2 for c in curves.values()):
            continue
        assert group.U_t.nunique() == 1
        assert all(not c.D_t.duplicated().any() for c in curves.values())
        low = max(c.D_t.min() for c in curves.values())
        high = min(c.D_t.max() for c in curves.values())
        if low >= high:
            continue
        if sampling == "log5":
            fractions = np.linspace(0, 1, 5)
            logs = (1 - fractions) * np.log(low) + fractions * np.log(high)
        elif sampling == "all_knots":
            knots = np.unique(np.concatenate([c.D_t.to_numpy() for c in curves.values()]))
            logs = np.log(knots[(knots >= low) & (knots <= high)])
        else:
            raise ValueError(sampling)
        for logd in logs:
            values = {}
            for field in ("adjusted_loss", "prediction"):
                values[field] = sum(sign * np.interp(logd, np.log(curves[key].D_t), curves[key][field])
                                    for key, sign in CORNERS.items())
            result.append(dict(language=language, D_t=np.exp(logd), U_t=group.U_t.iloc[0],
                               fraction=(logd - np.log(low)) / (np.log(high) - np.log(low)),
                               support_low=low, support_high=high, **values))
    return pd.DataFrame(result)


def summarize(points):
    rows = []
    for (sampling, regime, model), g in points.groupby(["sampling", "regime", "model"]):
        # Each language has equal weight even when supported knot counts differ.
        error = g.prediction - g.adjusted_loss
        predicted_sign = np.where(g.prediction.abs() <= SIGN_TOLERANCE, 0, np.sign(g.prediction))
        observed_sign = np.where(g.adjusted_loss.abs() <= SIGN_TOLERANCE, 0, np.sign(g.adjusted_loss))
        stats = g.assign(squared_error=error**2, error=error, absolute_error=error.abs(),
                         correct_sign=predicted_sign == observed_sign)
        means = stats.groupby("language")[["adjusted_loss", "prediction", "squared_error",
                                            "error", "absolute_error", "correct_sign"]].mean().mean()
        rows.append(dict(sampling=sampling, regime=regime, model=model, points=len(g),
                         languages=g.language.nunique(), observed=means.adjusted_loss,
                         predicted=means.prediction, rmse=np.sqrt(means.squared_error),
                         bias=means.error, mae=means.absolute_error, sign_accuracy=means.correct_sign))
    return pd.DataFrame(rows)


def self_check():
    rows = []
    # A known bilinear E x K signal, linear in log D: interpolation is exact.
    for k, e in CORNERS:
        for dt in (1., 2., 4., 8.):
            loss = 3. + np.log(dt) + (k == 200) * (e == 1) * .2 * np.log(dt)
            rows.append(dict(ladder="D", K=k, E=e, language="test", D_t=dt, U_t=4.,
                             adjusted_loss=loss, prediction=loss))
    frame = pd.DataFrame(rows)
    for regime in ("pre_repeat", "repeated", "all_support"):
        for sampling in ("log5", "all_knots"):
            r = contrasts(frame, regime, sampling)
            if regime == "repeated":
                assert r.empty  # Only one repeated endpoint, so no curve is inferred.
                continue
            np.testing.assert_allclose(r.adjusted_loss, .2 * np.log(r.D_t), atol=1e-14)
            np.testing.assert_allclose(r.prediction, r.adjusted_loss, atol=1e-14)
            if regime == "pre_repeat":
                assert r.D_t.max() <= 4. + 1e-14
    frame = frame[~((frame.K == 200) & (frame.E == 32))]
    assert contrasts(frame, "all_support", "log5").empty


def run(root, historical_root, destination):
    if destination.exists():
        raise ValueError("Output is create-only; choose a new destination")
    self_check()
    manifest_path = root / "inputs/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    grid_binding = manifest["scoring"]["grid.parquet"]
    grid_path = root / "inputs" / grid_binding["path"]
    assert digest(grid_path) == grid_binding["sha256"]
    report_path = root / "recovery/v2/report/report.json"
    report = json.loads(report_path.read_text())
    pred_path = root / "recovery/v2/report/predictions.parquet"
    expected = next(b for b in report["outputs"] if b["path"].endswith("predictions.parquet"))
    assert digest(pred_path) == expected["sha256"]
    grid = pd.read_parquet(grid_path)
    all_predictions = pd.read_parquet(pred_path)
    predictions = all_predictions.query("fold == 'largest_N_act' and case == 'grid' and arm == 'lbfgsb_box'")
    membership = manifest["memberships"]["largest_N_act"]
    assert not set(membership["train_trajectory_ids"]) & set(membership["test_trajectory_ids"])
    diagnostics_path = root / "recovery/v2/report/fit_diagnostics.json"
    certified = json.loads(diagnostics_path.read_text())["fits"]
    historical_path = historical_root / "diagnostics/contrast_points.csv"
    historical = pd.read_csv(historical_path)
    output, replay_checks = [], []
    for model in MODELS:
        fit = [x for x in certified if x["model"] == model and x["fold"] == "largest_N_act"
               and x["arm"] == "lbfgsb_box"]
        assert len(fit) == 1 and fit[0]["certified"]
        pred = predictions[predictions.model.eq(model)]
        assert len(pred) == 7364 and not pred.duplicated(KEYS).any(), model
        assert set(pred.trajectory_id) == set(membership["test_trajectory_ids"])
        merged = grid.merge(pred[KEYS + ["prediction", "adjusted_loss"]], on=KEYS,
                            validate="one_to_one", suffixes=("", "_saved"))
        assert len(merged) == len(pred)
        assert merged.N_act.eq(589824000.).all()
        assert np.isfinite(merged[["D_t", "U_t", "adjusted_loss", "prediction"]].to_numpy()).all()
        np.testing.assert_allclose(merged.adjusted_loss, merged.adjusted_loss_saved, rtol=0, atol=1e-12)
        for regime in ("pre_repeat", "repeated", "all_support"):
            for sampling in ("log5", "all_knots"):
                c = contrasts(merged, regime, sampling)
                if c.empty:
                    raise ValueError(f"Empty population: {model}/{regime}/{sampling}")
                if sampling == "log5" and regime == "pre_repeat":
                    assert len(c) == 60 and c.language.nunique() == 12
                output.append(c.assign(model=model, regime=regime, sampling=sampling))
                if sampling == "log5":
                    # Independently reuse the original published diagnostic implementation.
                    legacy_rows = merged.copy()
                    for field in FIELDS:
                        if field not in legacy_rows:
                            legacy_rows[field] = 0.  # Unused component bookkeeping only.
                    check = pd.DataFrame(expert_coverage(legacy_rows, regime))
                    np.testing.assert_allclose(c[["D_t", "adjusted_loss", "prediction"]],
                                               check[["D_t", "adjusted_loss", "prediction"]], atol=1e-12, rtol=0)
                    old = historical[(historical.model == model) & (historical.fit_fold == "largest_N_act")
                                     & (historical.regime == regime)]
                    if len(old):
                        assert c.language.tolist() == old.language.tolist()
                        np.testing.assert_allclose(c.D_t, old.D_t, atol=1e-6, rtol=1e-14)
                        np.testing.assert_allclose(c.adjusted_loss, old.adjusted_loss, atol=1e-12, rtol=0)
                        replay_checks.append(dict(model=model, regime=regime, points=len(c),
                            historical_rmse=float(np.sqrt(np.mean((old.prediction-old.adjusted_loss)**2))),
                            current_rmse=float(np.sqrt(np.mean((c.prediction-c.adjusted_loss)**2))),
                            max_prediction_change=float(np.max(np.abs(c.prediction.to_numpy()-old.prediction.to_numpy())))))
    points = pd.concat(output, ignore_index=True)
    # Fail rather than silently score models on different language/exposure populations.
    for _, g in points.groupby(["sampling", "regime"]):
        ref = g[g.model == MODELS[0]][["language", "D_t", "adjusted_loss"]].reset_index(drop=True)
        for _, part in g.groupby("model"):
            pd.testing.assert_frame_equal(ref, part[["language", "D_t", "adjusted_loss"]].reset_index(drop=True))
    zero = points[points.model.eq(MODELS[0])].copy().assign(model="Zero interaction", prediction=0.)
    points = pd.concat([points, zero], ignore_index=True)
    scores = summarize(points)
    # Earliest and latest supported knot in each language: duration sensitivity.
    edge = []
    for (regime, model), g in points[points.sampling.eq("all_knots")].groupby(["regime", "model"]):
        for label, last in (("earliest", False), ("latest", True)):
            selected = g.sort_values("D_t").groupby("language").tail(1) if last else g.sort_values("D_t").groupby("language").head(1)
            edge.append(selected.assign(sampling=label))
    horizon = summarize(pd.concat(edge, ignore_index=True))
    # Bind current table provenance too; this audit does not assume all numbers were adopted.
    destination.mkdir(parents=True)
    shutil.copy2(__file__, destination / "analysis_source.py")
    points.to_csv(destination / "interaction_points.csv", index=False)
    scores.to_csv(destination / "interaction_scores.csv", index=False)
    horizon.to_csv(destination / "horizon_scores.csv", index=False)
    pd.DataFrame(replay_checks).to_csv(destination / "historical_replay.csv", index=False)
    tracked = [manifest_path, grid_path, report_path, pred_path, diagnostics_path, historical_path, Path(__file__)]
    receipt = dict(models=list(MODELS), fold="largest_N_act", arm="lbfgsb_box",
        inputs=[dict(path=str(p.resolve()), sha256=digest(p)) for p in tracked],
        outputs=[dict(path=f.name, sha256=digest(f)) for f in sorted(destination.glob("*.csv"))],
        training=False, fitting=False, selection=False, manuscript_changed=False,
        tests="analytic log-linear contrast; absent-corner rejection; single-node regime rejection; original implementation parity; observed/predicted population parity; saved response parity; held-out membership; source hashes",
        weighting="equal language weights; equal points within language; no seed-level uncertainty implied",
        sign_tolerance=SIGN_TOLERANCE,
        scope="single-seed largest-N holdout; four corners N=589.824M,E=1/32,K=12/200; pre/repeated interpolation never crosses U_t; all_support additionally spans the boundary",
        sampling="log5 reproduces original; all_knots uses union of measured D_t knots within shared support, separately by regime; horizon scores use each language's first/last supported knot")
    (destination / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(scores.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--historical-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.run_root, args.historical_root, args.output)
