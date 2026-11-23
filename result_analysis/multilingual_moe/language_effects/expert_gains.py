"""Which languages gain most from experts: loss reduction from E=1 to E=32 by family, script and resource level.

The expert gain of a language is its loss at E=1 minus its loss at E=32 at the same size,
language set and endpoint, averaged over endpoints within each size and then over the sizes.

Outputs: gains by family and script at K=200 (figure), the script difference and its tests,
its change with model size, and gains by resource level.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.language_effects.expert_gains
"""
from itertools import combinations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats

from result_analysis.multilingual_moe.data import languages, trained_losses
from result_analysis.multilingual_moe.data_design.language_sets import FAMILY_FILL
from result_analysis.multilingual_moe.plotting import STYLE, TEXT_WIDTH, save_figure
from result_analysis.multilingual_moe.reporting import Numbers

SCRIPTS = {"Latn": "Latin", "Cyrl": "Cyrillic", "Deva": "Devanagari", "Arab": "Arabic"}
POINT, MEAN = "#f39a4a", "#2b1b5a"


def gains_by_endpoint(k):
    """E=1 minus E=32 loss per size, endpoint and language."""
    rows = trained_losses().query("K == @k and E in (1, 32)")
    loss = rows.groupby(["ladder", "nominal_tokens", "language", "E"]).adjusted_loss.mean().unstack("E")
    return (loss[1] - loss[32]).rename("gain").reset_index()


def language_gains(k):
    """One expert gain per language: mean over endpoints within each size, then over sizes."""
    gains = gains_by_endpoint(k).groupby(["ladder", "language"]).gain.mean().groupby("language").mean()
    table = languages().loc[gains.index, ["production_script", "family", "resource_availability"]].assign(gain=gains)
    table["family"] = table.family.fillna(table.index.to_series().map(FAMILY_FILL))
    table["script_group"] = table.production_script.map(SCRIPTS).fillna("Other")
    counts = table.family.value_counts()
    table["family_group"] = table.family.where(table.family.map(counts) >= 5, "Other")
    return table


def group_panel(ax, table, column, title, overall):
    order = table.groupby(column).gain.mean().drop("Other", errors="ignore").sort_values(ascending=False).index.tolist() + ["Other"]
    rng = np.random.default_rng(0)
    for y, name in enumerate(order):
        values = table[table[column] == name].gain
        ax.scatter(values, y + rng.uniform(-.25, .25, len(values)), s=8, color=POINT, alpha=.7, lw=0)
        half = stats.t.ppf(.975, len(values) - 1) * values.std() / np.sqrt(len(values))
        ax.errorbar(values.mean(), y, xerr=half, fmt="o", color=MEAN, ms=4, lw=1.8, capsize=0, zorder=3)
        ax.text(1.0, y, f"{values.mean():.2f}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5)
    ax.axvline(overall, color="#777777", ls="--", lw=.8)
    ax.set_yticks(range(len(order)), [f"{n} ($n={(table[column] == n).sum()}$)" for n in order])
    ax.set_ylim(len(order) - .5, -.5)
    ax.set_xlim(0, .47)
    ax.set_xlabel(r"Expert gain ($E=1$ minus $E=32$ loss)")
    ax.set_title(title, fontsize=9)
    ax.grid(axis="x", alpha=.2)


def figure(table):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.0))
        group_panel(axes[0], table, "family_group", "(a) Language family", table.gain.mean())
        group_panel(axes[1], table, "script_group", "(b) Script", table.gain.mean())
        handles = [Line2D([], [], ls="none", marker="o", color=POINT, ms=4, label="individual language"),
                   Line2D([], [], marker="o", color=MEAN, lw=1.8, ms=4, label="group mean with 95% interval"),
                   Line2D([], [], ls="--", color="#777777", label="mean over all 200 languages")]
        fig.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.06), frameon=False, fontsize=7.5)
        fig.tight_layout()
        save_figure(fig, "ch6_stage1_family_script_expert_gains.pdf")


def script_effect(table, numbers):
    latin = table.script_group == "Latin"
    numbers.add("All languages gain / mean gain", f"{(table.gain > 0).all()} / {table.gain.mean():.3f}", "True / 0.213")
    numbers.add("Latin / other scripts", f"{table.gain[latin].mean():.3f} / {table.gain[~latin].mean():.3f}", "0.239 / 0.176")
    _, p = stats.ttest_ind(table.gain[latin], table.gain[~latin], equal_var=False)
    numbers.add("Difference / Welch p", f"{table.gain[latin].mean() - table.gain[~latin].mean():.3f} / {p:.1e}", "0.063 / < 0.001")
    by_family = table.groupby("family_group").gain.mean().drop("Other")
    numbers.add("Family range (highest / lowest)", f"{by_family.idxmax()} {by_family.max():.3f} / {by_family.idxmin()} {by_family.min():.3f}",
                "Uralic 0.252 / Sino-Tibetan 0.172")
    numbers.add("Script group 'Other' gain", table.gain[table.script_group == "Other"].mean(), "0.15")
    latin_families = table[latin].groupby("family").gain.agg(["mean", "size"]).query("size >= 5")
    _, p = stats.kruskal(*[table[latin & (table.family == f)].gain for f in latin_families.index])
    numbers.add("Latin-script families (>= 5): gain range / Kruskal-Wallis p",
                f"{latin_families['mean'].min():.3f} to {latin_families['mean'].max():.3f} / {p:.2f}", "0.237 to 0.248 / 0.83")
    data = np.log(trained_losses().query("K == 200").groupby("language").D_t.mean()).reindex(table.index)
    fit = np.linalg.lstsq(np.column_stack([np.ones(len(table)), latin, data]), table.gain, rcond=None)[0]
    numbers.add("Script difference after controlling for log training tokens", fit[1], "almost unchanged")
    within = table.groupby(["resource_availability", latin]).gain.mean().unstack()
    numbers.add("Latin > other within every resource group", bool((within[True] > within[False]).all()), "True")


def script_effect_by_size(numbers):
    gains = gains_by_endpoint(200)
    shared = set.intersection(*(set(g.nominal_tokens) for _, g in gains.groupby("ladder")))
    gains = gains[gains.nominal_tokens.isin(shared)]
    latin = gains.language.map(languages().production_script).eq("Latn")
    difference = gains[latin].groupby("ladder").gain.mean() - gains[~latin].groupby("ladder").gain.mean()
    numbers.add("Latin minus other at shared endpoints, 93M / 590M", f"{difference['A']:.2f} / {difference['D']:.2f}", "0.10 / 0.04")
    k12 = language_gains(12)
    latin12 = k12.script_group == "Latin"
    numbers.add("K=12: Latin gain larger than other scripts", bool(k12.gain[latin12].mean() > k12.gain[~latin12].mean()), "False")


def resource_levels(numbers):
    for k in (200, 50):
        table = language_gains(k).dropna(subset=["resource_availability"]).query("resource_availability != 'UNKNOWN'")
        groups = {name: g.gain for name, g in table.groupby("resource_availability")}
        pairs = list(combinations(sorted(groups), 2))
        p = [stats.ttest_ind(groups[a], groups[b], equal_var=False).pvalue for a, b in pairs]
        holm = dict(zip(pairs, np.minimum(1, np.maximum.accumulate(np.sort(p) * (len(p) - np.arange(len(p)))))[np.argsort(np.argsort(p))]))
        numbers.add(f"K={k}: low / high resource gain, Holm p",
                    f"{groups['LOW'].mean():.3f} / {groups['HIGH'].mean():.3f}, {holm[('HIGH', 'LOW')]:.3f}",
                    "0.218 / 0.196, 0.006" if k == 200 else "not significant")


def main():
    numbers = Numbers("expert_gains")
    table = language_gains(200)
    figure(table)
    script_effect(table, numbers)
    script_effect_by_size(numbers)
    resource_levels(numbers)
    numbers.save()


if __name__ == "__main__":
    main()
