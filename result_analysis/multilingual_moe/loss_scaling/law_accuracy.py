"""Prediction accuracy of the scaling laws on held-out configurations and a larger model.

RMSE weights every training run equally: squared errors are averaged per run, then over
runs (as in the fitting code). Baselines and joint-law ablations come from the adopted
refits in ``fit_predictions``; JointMoE with D_t from its refit package; the selected law
is replayed from its coefficients.

Outputs: the validation table, ablation and variant rows, the comparisons between laws, and
the selected law on the compact and diverse 12-language sets.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.loss_scaling.law_accuracy
"""
import numpy as np
import pandas as pd

from result_analysis.multilingual_moe import laws
from result_analysis.multilingual_moe.data import JOINTMOE_DT, SUPPLEMENT, stage1
from result_analysis.multilingual_moe.reporting import Numbers, save_table

REFIT = dict(fit_revision="lbfgsb_20260926", fit_campaign="paper_refit", arm="lbfgsb_box")
HOLDOUTS = laws.HOLDOUTS
COLUMNS = list(HOLDOUTS) + ["mean", "larger"]

BASELINES = {   # displayed name -> fitted model
    "Chinchilla ($D$)": "Chinchilla-total-local",
    "JointMoE ($D$)": "JointMoE-JH-local",
    "Adaptive ATLAS ($N$)": "ATLAS-full-active-positive-T100-L10",
    "Chinchilla ($D_t$)": "Chinchilla-target-local",
    "JointMoE ($D_t$)": "JointMoE-Dt",
    "Adaptive ATLAS ($P$)": "ATLAS-full-total-positive-T100-L10",
}
JOINT = {
    "Core joint law": "M2",
    r"\makecell[l]{+ parameter--data coupling\\+ language-coverage-dependent scaling}": "M5-ND",
    r"\textbf{Repetition-aware joint law (ours)}": laws.NAME,
}
ABLATION = {
    "Size and target-language tokens": "C0", "+ Expert-dependent scaling": "J0",
    "+ Size--data coupling": "J0-ND", "+ Language coverage": "M5-ND", "+ Language composition": "M6-ND",
    "Core joint law (without size--data coupling)": "M2", "Composition-aware, without size--data coupling": "M6",
}
CORE_VARIANTS = {"Independent of expert count": "M1", "$E$-dependent, model-limited term": "M1-PhiE",
                 "$E$-dependent, data-limited term": "M1-PsiE", "Both $E$-dependent": "M2"}
REPETITION_VARIANTS = {
    r"12 coef.\ (selected)": laws.NAME, r"14 coef., coverage in $\alpha$": "RN14-stored-reuse",
    r"14 coef., coverage in $\beta$": "RN14-stored-data-exponent",
    r"14 coef., both, shared $\gamma$": "RN14-stored-shared-exponent",
    r"14 coef., both, separate $\gamma_N,\gamma_D$": "RN15-stored-separate-exponents",
    r"14 coef., transformed $\hat{E}$": "RN16-stored-reuse-ehat",
}


# ----------------------------------------------------------------------------- scores

def rmse(rows):
    """Square root of the mean over runs of each run's mean squared error."""
    error = (rows.prediction - rows.adjusted_loss) ** 2
    return float(np.sqrt(error.groupby(rows.trajectory_id).mean().mean()))


def test_rows(predictions, fold):
    """Predictions for the test runs and scored languages of one holdout."""
    membership = stage1("fit_membership").query("fit_revision == @REFIT['fit_revision'] and fold == @fold")
    runs = set(membership.query("membership_kind == 'test_trajectory_ids'").member)
    scored = set(membership.query("membership_kind == 'score_languages'").member)
    rows = predictions[(predictions.fold == fold) & (predictions.case == "grid")]
    return rows[rows.trajectory_id.isin(runs) & rows.language.isin(scored)]


def refit_predictions():
    rows = stage1("fit_predictions").query(
        "fit_revision == @REFIT['fit_revision'] and fit_campaign == @REFIT['fit_campaign'] and arm == @REFIT['arm']")
    jointmoe = pd.read_parquet(JOINTMOE_DT / "predictions.parquet").query("token == 'Dt'")   # test rows only
    jointmoe = jointmoe.assign(model="JointMoE-Dt", case=np.where(jointmoe.fold == "all_grid", "L26", "grid"))
    return rows, jointmoe


def selected_law_scores():
    holdouts = pd.read_csv(SUPPLEMENT / "selected_validation_predictions.csv")
    scores = {fold: rmse(holdouts[holdouts.fold == fold]) for fold in HOLDOUTS}
    large = stage1("large_model").copy()
    large["prediction"] = laws.predict(large)
    scores["larger"] = rmse(large)
    return scores


def score_table():
    """RMSE of every law on the three holdouts, their mean, the larger model and the E=16 interpolation."""
    refits, jointmoe = refit_predictions()
    scores = {}
    for model, rows in refits.groupby("model"):
        scores[model] = {fold: rmse(test_rows(rows, fold)) for fold in HOLDOUTS}
        scores[model]["larger"] = rmse(rows[(rows.fold == "all_grid") & (rows.case == "L26")])
        scores[model]["inner_E16"] = rmse(rows[rows.fold == "inner_E16"])
    scores["JointMoE-Dt"] = {fold: rmse(jointmoe[jointmoe.fold == fold]) for fold in HOLDOUTS}
    scores["JointMoE-Dt"]["larger"] = rmse(jointmoe[jointmoe.case == "L26"])
    scores[laws.NAME] = selected_law_scores()
    table = pd.DataFrame(scores).T
    table["mean"] = table[list(HOLDOUTS)].mean(axis=1)
    return table


# ----------------------------------------------------------------------------- tables

def latex_rows(table, names, columns, bold=False):
    lines = []
    for name, model in names.items():
        values = [f"{table.loc[model, c]:.5f}" if np.isfinite(table.loc[model, c]) else "--" for c in columns]
        values = [rf"\textbf{{{v}}}" for v in values] if bold else values
        lines.append(f"{name} & " + " & ".join(values) + r"\\")
    return lines


def validation_table(table):
    group = r"\addlinespace[2pt]" + "\n" + r"\rowcolor{black!5}[0pt][0pt]\multicolumn{6}{@{}l@{}}{\strut\hspace{3pt}\textit{%s}} \\"
    baselines, joint = list(BASELINES.items()), list(JOINT.items())
    lines = [r"\begin{table}[H]", r"\centering\small", r"\renewcommand{\arraystretch}{1.08}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}>{\raggedright\arraybackslash}p{0.40\textwidth}rrrrr@{}}\toprule",
             r"& \multicolumn{3}{c}{\tabhead{Held-out configurations}} & \tabhead{Mean} & \tabhead{Larger} \\",
             r"\cmidrule(lr){2-4}",
             r"\tabhead{Scaling law} & \tabhead{$N\approx590$M} & \tabhead{$E=32$} & \tabhead{$K=200$} & \tabhead{RMSE} & \tabhead{model} \\",
             r"\midrule", group % "Baselines with original inputs"]
    lines += latex_rows(table, dict(baselines[:3]), COLUMNS) + [group % "Baselines with alternative inputs"]
    lines += latex_rows(table, dict(baselines[3:]), COLUMNS) + [group % "Our joint laws"]
    lines += latex_rows(table, dict(joint[:2]), COLUMNS) + latex_rows(table, dict(joint[2:]), COLUMNS, bold=True)
    lines += [r"\bottomrule\end{tabular*}",
              r"\caption{Prediction RMSE across held-out configurations and the larger-model evaluation.}",
              r"\label{tab:joint-story-validation}", r"\end{table}", ""]
    save_table("\n".join(lines), "table_validation.tex")


def appendix_rows(table):
    ablation = latex_rows(table, ABLATION, COLUMNS[:4])
    save_table("\n".join(ablation[:5] + [r"\midrule"] + ablation[5:]) + "\n", "appendix_ablation_rows.tex")
    core = [f"{name} & -- & -- & -- & {table.loc[model, 'mean']:.5f} & -- \\\\" for name, model in CORE_VARIANTS.items()]
    save_table("\n".join(core + [r"\midrule"] + latex_rows(table, REPETITION_VARIANTS, COLUMNS)) + "\n",
               "appendix_variant_rows.tex")


# ----------------------------------------------------------------------------- comparisons

def reduction(new, old):
    return 100 * (1 - new / old)


def comparisons(table, numbers):
    names = {**BASELINES, "core": "M2", "coupled": "M5-ND", "ours": laws.NAME}
    t = table.loc[list(names.values())].set_axis(list(names), axis=0)
    ours, mean, larger = t.loc["ours"], t["mean"], t["larger"]
    others = t.drop(index="ours")[COLUMNS]
    numbers.add("Selected law: mean RMSE / best in every column", f"{ours['mean']:.5f} / {(ours[COLUMNS] <= others.min()).all()}", "0.03319 / True")
    numbers.add("Selected law vs JointMoE (D_t), mean (%)", reduction(ours["mean"], mean["JointMoE ($D_t$)"]), "28.1")
    numbers.add("Selected law vs Adaptive ATLAS (N), mean (%)", reduction(ours["mean"], mean["Adaptive ATLAS ($N$)"]), "65.1")
    numbers.add("Chinchilla (D): mean RMSE / highest", f"{mean['Chinchilla ($D$)']:.5f} / {mean.idxmax() == 'Chinchilla ($D$)'}", "0.15499 / True")
    numbers.add("Chinchilla: D -> D_t (%)", reduction(mean["Chinchilla ($D_t$)"], mean["Chinchilla ($D$)"]), "38.4")
    numbers.add("Chinchilla (D_t) -> JointMoE (D_t) (%)", reduction(mean["JointMoE ($D_t$)"], mean["Chinchilla ($D_t$)"]), "51.6")
    numbers.add("Core joint law vs JointMoE (D_t) on K=200 (%)",
                reduction(t.loc["core", "K200_common_languages"], t.loc["JointMoE ($D_t$)", "K200_common_languages"]), "12.1")
    numbers.add("Mean RMSE: core / coupled", f"{mean['core']:.5f} / {mean['coupled']:.5f}", "0.05067 / 0.03696")
    numbers.add("Largest-N holdout: core -> coupled", f"{t.loc['core', 'largest_N_act']:.5f} -> {t.loc['coupled', 'largest_N_act']:.5f}", "0.05859 -> 0.03533")
    numbers.add("Larger model: core RMSE / worse than all baselines",
                f"{larger['core']:.5f} / {min(larger['core'], larger['coupled']) > larger[list(BASELINES)].max()}", "0.27880 / True")
    d_to_dt = max(reduction(larger[f"{law} ($D_t$)"], larger[f"{law} ($D$)"]) for law in ("Chinchilla", "JointMoE"))
    numbers.add("Larger model: D -> D_t, at most (%)", d_to_dt, "2.1")
    best = larger[list(BASELINES)].idxmin()
    numbers.add("Larger model: strongest baseline", best, "Adaptive ATLAS ($N$)")
    numbers.add("Larger model: selected law vs strongest baseline (%)", reduction(ours["larger"], larger[best]), "25.9")
    numbers.add("Larger model RMSE / mean holdout RMSE", ours["larger"] / ours["mean"], "about 5")
    numbers.add("Composition lowers the mean RMSE by", table.loc["M5-ND", "mean"] - table.loc["M6-ND", "mean"], "0.00065")
    numbers.add("Interpolation to E=16: transformed E / 14 coef.",
                f"{table.loc['RN16-stored-reuse-ehat', 'inner_E16']:.5f} / {table.loc['RN14-stored-reuse', 'inner_E16']:.5f}",
                "0.07197 / 0.03455")


def alternative_sets(numbers):
    """Selected law on the compact and diverse 12-language sets at 16B tokens, without refitting.

    RMSE over the seven shared languages, three expert counts and both sets, per holdout fit and
    seed, then averaged. The baselines need archived refit outputs that are not in the packages."""
    rows = stage1("language_composition").query(
        "metric_role == 'trained' and arm in ('compact', 'diverse') and nominal_tokens == 16e9").copy()
    shared = set(rows[rows.arm == "compact"].language) & set(rows[rows.arm == "diverse"].language)
    rows = rows[rows.language.isin(shared)]
    rows["U_t"] = rows.language.map(stage1("main_grid", ("language", "U_t")).dropna().groupby("language").U_t.first())
    scores = []
    for fold in HOLDOUTS:
        rows["prediction"] = laws.predict(rows, fold)
        scores += [np.sqrt(((g.prediction - g.adjusted_loss) ** 2).mean()) for _, g in rows.groupby("model_seed")]
    numbers.add("Alternative sets: selected law RMSE", float(np.mean(scores)), "0.031 (paper: 0.02649)")


def main():
    numbers = Numbers("law_accuracy")
    table = score_table()
    validation_table(table)
    appendix_rows(table)
    comparisons(table, numbers)
    alternative_sets(numbers)
    numbers.save()


if __name__ == "__main__":
    main()
