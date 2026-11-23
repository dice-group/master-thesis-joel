"""How often a scaling law picks the configuration that is actually best at K=200.

Candidates are the trained configurations within a 0.4B total-parameter budget. At 81 compute
budgets inside their shared range, the measured loss (smoothed learning curves, mean over the
12 languages of every set) defines the best configuration. Each law, fitted without the K=200
runs, predicts the losses from the same token mix; its accuracy is the share of budgets at
which its choice is the measured best.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.capacity_allocation.decision_accuracy
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from multilingual_megatron.experiments.thesis.stage1_fit.m6_size_duration_workflow import model
from result_analysis.multilingual_moe import laws
from result_analysis.multilingual_moe.capacity_allocation.fitted_allocation import COMPONENTS, coefficients
from result_analysis.multilingual_moe.data import language_set, trained_losses
from result_analysis.multilingual_moe.reporting import Numbers
from result_analysis.multilingual_moe.smoothed_curves import RunCurves

BUDGET, FOLD = 0.4e9, "K200_common_languages"


def candidates(rows):
    configs = rows.groupby(["ladder", "E"]).agg(N_act=("N_act", "first"), N_total=("N_total", "first"),
                                                first=("D_total", "min"), last=("D_total", "max")).reset_index()
    return configs[configs.N_total <= BUDGET]


def features(rows, config, tokens, languages):
    """Law inputs of one configuration at the queried total tokens (token components interpolated)."""
    frames = []
    for language in languages:
        run = rows[(rows.ladder == config.ladder) & (rows.E == config.E) & (rows.language == language)].sort_values("D_total")
        frame = pd.DataFrame({c: np.interp(tokens, run.D_total, run[c]) for c in COMPONENTS})
        frames.append(frame.assign(N_act=config.N_act, N_total=config.N_total, E=config.E, K=200, D_total=tokens,
                                   language=language, U_t=run.U_t.iloc[0]))
    return pd.concat(frames, ignore_index=True)


def composition_law(frame, record):
    problem = SimpleNamespace(N=frame.N_act.values, E=frame.E.values, K=frame.K.values, language_ids=tuple(frame.language),
                              D=frame.D_t.values, **{c: frame[c].values for c in COMPONENTS[1:]})
    return model.predict(problem, record)


def main():
    numbers = Numbers("decision_accuracy")
    rows, languages = trained_losses().query("K == 200"), language_set(12)
    configs = candidates(rows)
    compute = np.geomspace((6 * configs.N_act * configs["first"]).max(), (6 * configs.N_act * configs["last"]).min(), 81)
    measured, predicted = [], {"composition-aware": [], "repetition-aware": []}
    record = coefficients(FOLD)
    for config in configs.itertuples():
        tokens = compute / (6 * config.N_act)
        measured.append(RunCurves(config.ladder, config.E, 200, languages).mean(tokens))
        frame = features(rows, config, tokens, languages)
        predicted["composition-aware"].append(composition_law(frame, record).reshape(len(languages), -1).mean(axis=0))
        predicted["repetition-aware"].append(laws.predict(frame, FOLD).reshape(len(languages), -1).mean(axis=0))
    best = np.argmin(measured, axis=0)
    numbers.add("Candidates within 0.4B total parameters", len(configs), "6")
    for name, reported in (("composition-aware", "89"), ("repetition-aware", "79")):
        numbers.add(f"{name} law: budgets with the measured best choice (%)",
                    100 * np.mean(np.argmin(predicted[name], axis=0) == best), reported)
    numbers.save()


if __name__ == "__main__":
    main()
