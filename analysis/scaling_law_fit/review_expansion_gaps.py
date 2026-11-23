"""Score frozen paper fits on the appendix's registered expansion-gap brackets."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from multilingual_megatron.experiments.studies.stage1_fit import fit
from multilingual_megatron.experiments.studies.stage1_fit.coverage_laws import replay
from multilingual_megatron.experiments.studies.stage1_fit.law_search.replay import shared_equation


def run(root, brackets, output, report_subdir="recovery/v2/report", models=None):
    report = root / report_subdir
    paths = [report / name for name in ("coefficients.json", "predictions.parquet", "report.json")]
    paths += [root / "inputs/scoring/grid.parquet", brackets, Path(__file__)]
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    receipt = json.loads(paths[2].read_text())
    assert receipt["all_cells_certified"] and receipt["all_scoring_complete"]
    for entry in receipt["outputs"]:
        if entry["path"].endswith("predictions.parquet"):
            assert hashes[str(paths[1].resolve())] == entry["sha256"]
    records = {(r["model"], r["fold"]): r["result"]["selected"]
               for r in json.loads(paths[0].read_text())["fits"]
               if r["arm"] == "lbfgsb_box" and "selected" in r["result"]}
    saved = pd.read_parquet(paths[1]).query("arm == 'lbfgsb_box' and case == 'grid'")
    grid = pd.read_parquet(paths[3])
    original = pd.read_csv(brackets)
    results, checks = [], []
    keys = ["trajectory_id", "readout_id", "language"]
    for model in models or ("M1", "M2", "M5-ND", "M6-ND", "RN14-stored-reuse"):
        for fold, base in original[original.model.eq("M1")].groupby("fold"):
            record = records[model, fold]
            langs = {c["language"] for c in record["language_coefficients"]}
            rows = grid[grid.language.isin(langs)].copy()
            if model in ("RN14-stored-reuse", "RN12-stored-common-K"):
                rows["prediction"] = replay.predict(model, record, rows)
            else:
                x = record["coordinates"]
                nd = model.endswith("-ND")
                spec = dict(record, shared_parameters=asdict(fit.shared_from_outer(
                    "M6" if nd else model, x[:14] if nd else x)), zeta=x[14] if nd else 0.)
                rows["prediction"] = shared_equation(spec, rows)
            check = saved[saved.model.eq(model) & saved.fold.eq(fold)].merge(
                rows[keys+["prediction"]], on=keys, validate="one_to_one", suffixes=("", "_new"))
            assert len(check) == len(saved[saved.model.eq(model) & saved.fold.eq(fold)])
            delta = float(abs(check.prediction-check.prediction_new).max())
            assert delta < 1e-10
            indexed = rows.set_index(["readout_id", "language"])
            def values(field, column):
                idx = pd.MultiIndex.from_arrays([base[field], base.language], names=indexed.index.names)
                return indexed[column].loc[idx].to_numpy()
            w = base.reference_upper_log_weight.to_numpy()
            def gap(column):
                return values("target_readout_id", column) - (1-w)*values("reference_lower_readout_id", column) - w*values("reference_upper_readout_id", column)
            np.testing.assert_allclose(gap("adjusted_loss"), base.observed, atol=1e-12, rtol=0)
            points = base.copy()
            points["model"], points["predicted"] = model, gap("prediction")
            if fold == "E32":
                points = points[points.E.eq(32)]
            if fold in ("E32", "largest_N_act"):
                assert points.target_split.eq("test").all() and points.reference_split.eq("test").all()
            results.append(points)
            checks.append(dict(model=model, fold=fold, saved_prediction_max_error=delta))
    points = pd.concat(results, ignore_index=True)
    macro = points.groupby(["model", "fold", "ladder", "E", "D_total"], as_index=False)[["observed", "predicted"]].mean()
    macro["squared_error"] = (macro.predicted-macro.observed)**2
    scores = macro.groupby(["model", "fold", "ladder"]).squared_error.mean().groupby(["model", "fold"]).mean().pow(.5).unstack("fold")
    output.mkdir(parents=True, exist_ok=False)
    points.to_csv(output / "points.csv", index=False)
    macro.to_csv(output / "macro.csv", index=False)
    scores.to_csv(output / "scores.csv")
    (output / "receipt.json").write_text(json.dumps(dict(inputs=hashes, checks=checks,
        fitting=False, weighting="equal languages within each comparison, equal sizes within each fold",
        coverage_fold="K200 targets held out; K12 references fitted"), indent=2)+"\n")
    print(scores.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    for name in ("root", "brackets", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--report-subdir", default="recovery/v2/report")
    parser.add_argument("--models", nargs="+")
    args = parser.parse_args()
    run(args.root, args.brackets, args.output, args.report_subdir, args.models)
