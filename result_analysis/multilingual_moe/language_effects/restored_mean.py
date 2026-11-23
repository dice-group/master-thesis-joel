"""What happens to each original language when the mean loss is restored after adding languages.

A comparison is one configuration (size, E), one expansion (12->50, 12->200, 50->200) and one
endpoint on the smaller set as the reference. The same configuration on the larger set is
followed along its smoothed learning curve until (a) the mean loss of the original languages
and (b) the loss of every original language is back at its reference. Points before the first
endpoint count as reached at the first endpoint; points beyond the last are not reached.

Outputs: per-language loss changes at the restored mean (main and appendix figures), how many
languages remain worse, the extra compute to restore every language, and which languages lose.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.language_effects.restored_mean
"""
from functools import cache

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

from result_analysis.learning_curves import invert_monotone
from result_analysis.multilingual_moe.data import language_names, language_set, languages, sampling_shares, stage1
from result_analysis.multilingual_moe.plotting import STYLE, save_figure
from result_analysis.multilingual_moe.reporting import Numbers, save_csv
from result_analysis.multilingual_moe.smoothed_curves import RunCurves

EXPANSIONS = ((12, 50), (12, 200), (50, 200))
SHORT_NAMES = {"cmn_Hani": "Chinese", "ckb_Arab": "Central Kurdish", "pbt_Arab": "Pashto", "zsm_Latn": "Malay",
               "gaz_Latn": "Oromo", "gug_Latn": "Guarani", "swh_Latn": "Swahili", "arb_Arab": "Arabic",
               "fas_Arab": "Persian", "nob_Latn": "Norwegian", "fil_Latn": "Filipino", "bam_Latn": "Bambara",
               "hau_Latn": "Hausa", "ell_Grek": "Greek"}
SCRIPT_GROUPS = {"Latn": "Latin", "Cyrl": "Cyrillic", "Arab": "Arabic", "Deva": "Devanagari"}
SCRIPT_COLORS = {"Latin": "#2a78d6", "Cyrillic": "#eb6834", "Arabic": "#1baf7a", "Devanagari": "#eda100", "Other": "#9c9a90"}


@cache
def curves(ladder, e, k, ka):
    return RunCurves(ladder, e, k, language_set(ka))


def restore(ladder, e, ka, kb, tokens):
    """Compute (relative to the reference) that restores the mean and every language, and the
    per-language loss changes at the restored mean."""
    base, target = curves(ladder, e, ka, ka), curves(ladder, e, kb, ka)
    reference = base.losses(tokens)[0]
    reference_compute = 6 * base.N_act * tokens
    low, high = target.compute_range()
    result = dict(ladder=ladder, E=e, base=ka, target=kb, tokens=tokens)
    for objective, reduce in (("mean", np.mean), ("all", np.max)):
        compute, _ = invert_monotone(lambda f: reduce(target.losses(f / (6 * target.N_act))[0] - reference), 0., low, high)
        result[objective] = None if compute is None else compute / reference_compute
    changes = None
    if result["mean"] is not None:
        changes = target.losses(result["mean"] * reference_compute / (6 * target.N_act))[0] - reference
    return result, changes


def comparisons():
    """All comparisons (one row each) and the language changes at the restored mean (one row per language)."""
    configs = stage1("model_configs")[["ladder", "experts"]].itertuples(index=False)
    grid = stage1("main_grid")
    rows, changes = [], []
    for ladder, e in configs:
        for ka, kb in EXPANSIONS:
            for tokens in sorted(grid.query("ladder == @ladder and E == @e and K == @ka").D_total.unique()):
                result, delta = restore(ladder, e, ka, kb, tokens)
                rows.append(result)
                if delta is not None:
                    changes.append(pd.DataFrame(dict(result, language=language_set(ka), delta=delta)))
    return pd.DataFrame(rows), pd.concat(changes, ignore_index=True)


def script_group(codes):
    return languages().loc[list(codes), "production_script"].map(SCRIPT_GROUPS).fillna("Other")


def summary(changes, ka, kb):
    """Per language: mean over configurations of the mean change, 10th and 90th percentiles."""
    group = changes[(changes.base == ka) & (changes.target == kb)]
    table = group.groupby(["language", "ladder", "E"]).delta.mean().groupby("language").mean().to_frame("mean")
    table["low"] = group.groupby("language").delta.quantile(.1)
    table["high"] = group.groupby("language").delta.quantile(.9)
    table["losing"] = group.groupby("language").delta.apply(lambda d: (d > 0).mean())
    return table.sort_values("mean", ascending=False)


def figure(changes, expansions, name, figsize):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(expansions), figsize=figsize, squeeze=False)
        for i, (ax, (ka, kb)) in enumerate(zip(axes[0], expansions)):
            table = summary(changes, ka, kb)
            colors = script_group(table.index).map(SCRIPT_COLORS).to_numpy()
            y = np.arange(len(table))
            ax.hlines(y, table.low, table.high, color=colors, lw=1.1, alpha=.45)
            ax.scatter(table["mean"], y, c=colors, s=16, zorder=3, edgecolors="white", linewidths=.4)
            ax.axvline(0, color=".3", lw=.7)
            labels = [SHORT_NAMES.get(code, name.split(" (")[0]) for code, name in language_names(table.index).items()]
            ax.set_yticks(y, labels, fontsize=7 if len(table) > 20 else 8)
            ax.set_ylim(len(table) - .3, -.7)
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="x", alpha=.25, lw=.4)
            prefix = f"({'abc'[i]}) " if len(expansions) > 1 else ""
            ax.set_title(rf"{prefix}{ka} $\rightarrow$ {kb} languages", fontsize=9)
            ax.set_xlabel("Loss change at restored mean")
        present = set(script_group(changes[changes.base.isin([a for a, _ in expansions])].language.unique()))
        handles = [Line2D([], [], color=c, marker="o", lw=1.1, label=s) for s, c in SCRIPT_COLORS.items() if s in present]
        fig.legend(handles=handles, ncol=len(handles), loc="lower center", frameon=False, bbox_to_anchor=(.5, -.01))
        fig.tight_layout(rect=(0, .07 if len(expansions) > 1 else .035, 1, 1), w_pad=2)
        save_figure(fig, name)


def recovery(results, changes, numbers):
    reached = results.dropna(subset=["mean"])
    numbers.add("Comparisons with a restored mean / all", f"{len(reached)} / {len(results)}", "192")
    per_comparison = changes.groupby(["base", "target", "ladder", "E", "tokens"]).delta
    worse = per_comparison.apply(lambda d: (d > 0).mean()).groupby(["base", "target"]).median()
    numbers.add("Median share of languages left worse: 12->50 / 12->200 / 50->200",
                " / ".join(f"{100 * worse[k]:.0f}%" for k in EXPANSIONS), "about half / half / two thirds")
    increase = changes[changes.delta > 0].groupby(["base", "target"]).delta.median()
    numbers.add("Median increase of the languages left worse", f"{increase.min():.3f} to {increase.max():.3f}", "0.01 to 0.02")
    both = results.dropna(subset=["mean", "all"])
    extra = 100 * (both["all"] / both["mean"] - 1)
    numbers.add("Extra compute to restore every language: median (%)", extra.median(), "19")
    numbers.add("Extra compute: middle half (%)", f"{extra.quantile(.25):.0f} to {extra.quantile(.75):.0f}", "about 15 to 25")


def consistency(changes, numbers):
    tables = {key: summary(changes, *key) for key in EXPANSIONS}
    for language, direction in (("cmn_Hani", "loses"), ("hin_Deva", "improves")):
        shares = [tables[key].losing[language] for key in EXPANSIONS]
        share = min(shares) if direction == "loses" else 1 - max(shares)
        numbers.add(f"{language_names([language]).iloc[0]} {direction}: lowest share over expansions (%)", 100 * share, ">= 90")
    shares = pd.concat([t.losing for t in tables.values()], axis=1).dropna()
    consistent = shares.index[(shares >= .9).all(axis=1) | (shares <= .1).all(axis=1)]
    numbers.add("K=12 languages consistent (>= 90%) in all three expansions", ", ".join(language_names(consistent)), "Chinese, Hindi")
    wide = tables[(50, 200)]
    losing, improving = wide[wide.losing >= .9], wide[wide.losing <= .1]
    numbers.add("50->200: languages losing / improving in >= 90% of comparisons", f"{len(losing)} / {len(improving)}", "23 / 8")
    numbers.add("50->200: largest losses", ", ".join(language_names(losing.index[:3])), "Japanese, Vietnamese")
    numbers.add("50->200: largest gains", ", ".join(language_names(improving.index[::-1][:2])), "Croatian, Central Kurdish")


def what_explains_losses(changes, numbers):
    """50->200: training data and rare scripts against the mean change of each language."""
    table = summary(changes, 50, 200)
    data = sampling_shares().loc[200].reindex(table.index)
    rho, p = stats.spearmanr(data, table["mean"])
    numbers.add("Training data vs loss change: Spearman rho / p", f"{rho:.2f} / {p:.3f}", "0.45 / 0.001")
    added = languages()[languages().in_k200 & ~languages().in_k50]
    counts = added.production_script.value_counts()
    rare = languages().loc[table.index, "production_script"].map(counts).fillna(0).le(2)
    _, p = stats.mannwhitneyu(table["mean"][rare], table["mean"][~rare], alternative="two-sided")
    numbers.add("Rare-script languages / Mann-Whitney p", f"{rare.sum()} / {p:.3f}", "10 / 0.013")


def main():
    numbers = Numbers("restored_mean")
    results, changes = comparisons()
    save_csv(results, "restored_mean_comparisons.csv")
    figure(changes, EXPANSIONS[:2], "ch6_stage1_preservation_language_changes.pdf", (6.3, 2.6))
    figure(changes, EXPANSIONS[2:], "ch6_stage1_preservation_language_changes_k50.pdf", (4.2, 7.2))
    recovery(results, changes, numbers)
    consistency(changes, numbers)
    what_explains_losses(changes, numbers)
    numbers.save()


if __name__ == "__main__":
    main()
