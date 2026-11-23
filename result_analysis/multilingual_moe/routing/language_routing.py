"""Does routing depend on the language, and does that explain the expert effect?

Mutual information (MI) between a token's language and its expert, per MoE layer, with every
language weighted equally: MI = H(mean_l p(e|l)) - mean_l H(p(e|l)), summarized by the median
over layers. Routing distance between two languages: Jensen-Shannon divergence of their expert
distributions, averaged over layers. Padding tokens are excluded.

Sources: MI at the common 8B-token horizon (``stage1_routing_8b_checkpoints``; 12- and
50-language cohorts) and expert counts at the final endpoints (``routing_counts``).

Outputs: the MI figure, the MI decline with model size, routing distances by family and script,
and the seed check of routing against the expert effect.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.routing.language_routing
"""
from itertools import combinations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from result_analysis.multilingual_moe.data import stage1, summaries
from result_analysis.multilingual_moe.data_design.language_sets import grouped_languages
from result_analysis.multilingual_moe.plotting import STYLE, TEXT_WIDTH, save_figure
from result_analysis.multilingual_moe.reporting import Numbers

E_STYLE = {4: ("#2b1b5a", "o"), 16: ("#c0395a", "s"), 32: ("#f6a01a", "D")}
SIZE_LABELS = {"A": "93M", "B": "190M", "C": "349M", "D": "590M"}


def entropy(p):
    p = np.asarray(p, float)
    return float(-np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0)))


def js(p, q):
    return entropy((p + q) / 2) - (entropy(p) + entropy(q)) / 2


def layer_distributions(ladder, experts, k, seed=1234):
    """p(expert | language) per layer, from the final-endpoint counts: {layer: DataFrame(language x expert)}."""
    rows = stage1("routing_counts").query("ladder == @ladder and experts == @experts and languages == @k and seed == @seed")
    out = {}
    for layer, group in rows.groupby("layer_index"):
        counts = np.vstack(group.expert_token_counts.to_numpy()).astype(float)
        out[layer] = pd.DataFrame(counts / counts.sum(axis=1, keepdims=True), index=group.language.values)
    return out


def mutual_information(distributions):
    """Median over layers of the equal-weight MI between language and expert."""
    values = [entropy(p.mean(axis=0)) - np.mean([entropy(row) for row in p.to_numpy()]) for p in distributions.values()]
    return float(np.median(values))


def mi_at_8b():
    """MI after 8B tokens. K=12 and K=50 use all their languages; K=200 uses the 50 languages it shares
    with K=50, because the 8B counts of all 200 languages are not in the tracked packages."""
    table = summaries("stage1_routing_8b_checkpoints").query("seed == 1234")
    table = table[((table.languages == 12) & (table.cohort == "common12")) | ((table.languages > 12) & (table.cohort == "common50"))]
    return table.set_index(["languages", "experts", "ladder"]).mi_nats.sort_index()


def figure(mi):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.4), sharey=True)
        for ax, k in zip(axes, (12, 50, 200)):
            for e, (color, marker) in E_STYLE.items():
                values = mi.loc[(k, e)].reindex(list(SIZE_LABELS))
                ax.plot(list(SIZE_LABELS.values()), values.values, color=color, marker=marker, ms=4, lw=1.6)
            ax.set_title(f"$K={k}$" + (" (50 shared languages)" if k == 200 else ""), fontsize=9)
            ax.set_xlabel("Active parameters")
            ax.grid(axis="y", alpha=.2)
        axes[0].set_ylabel("MI(language; expert)")
        axes[0].set_ylim(0, 1)
        fig.legend(handles=[Line2D([], [], color=c, marker=m, ms=4, lw=1.6, label=f"$E={e}$") for e, (c, m) in E_STYLE.items()],
                   ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.08), frameon=False, fontsize=8)
        fig.tight_layout()
        save_figure(fig, "ch6_stage1_routing_mi_all_languages.pdf")


def size_decline(mi, numbers):
    large = mi[mi.index.get_level_values("experts").isin((16, 32))]
    small_values, large_values = large.xs("A", level="ladder"), large.xs("D", level="ladder")
    numbers.add("MI with 16/32 experts at 93M -> 590M",
                f"{small_values.min():.2f}-{small_values.max():.2f} -> {large_values.min():.2f}-{large_values.max():.2f}",
                "0.54-0.92 -> 0.08-0.15 (with K=200)")
    wide = mi.unstack("ladder")
    numbers.add("E x K settings with lower MI at 590M than at 93M", f"{int((wide.D < wide.A).sum())} / {len(wide)}", "9 / 9")
    all200 = {e: mutual_information(layer_distributions("A", e, 200)) for e in (16, 32)}
    numbers.add("93M, K=200, all 200 languages at 8B: MI for E=16 / 32", f"{all200[16]:.2f} / {all200[32]:.2f}", "figure K=200 panel")


def family_script_distances(ladder, numbers, reported):
    """Mean routing distance between pairs of K=200 languages by shared family and script (E=32, final endpoint)."""
    distributions = layer_distributions(ladder, 32, 200)
    meta = grouped_languages().set_index("language")
    codes = list(next(iter(distributions.values())).index)
    pairs = {"both": [], "script only": [], "family only": [], "neither": []}
    for a, b in combinations(codes, 2):
        distance = np.mean([js(p.loc[a].to_numpy(), p.loc[b].to_numpy()) for p in distributions.values()])
        family, script = meta.family[a] == meta.family[b], meta.production_script[a] == meta.production_script[b]
        pairs["both" if family and script else "script only" if script else "family only" if family else "neither"].append(distance)
    means = {k: np.mean(v) for k, v in pairs.items()}
    numbers.add(f"{SIZE_LABELS[ladder]}, K=200, E=32: distance both / script / family / neither",
                " / ".join(f"{v:.2f}" for v in means.values()), reported)


def routing_closeness_and_gain(numbers):
    """93M, K=200, E=32: do low-resource languages that route close to high-resource languages of the
    same family and script gain more from experts? (Mean distance to those languages vs expert gain.)"""
    from scipy import stats
    from result_analysis.multilingual_moe.language_effects.expert_gains import language_gains
    distributions, meta, gains = layer_distributions("A", 32, 200), grouped_languages().set_index("language"), language_gains(200).gain
    level = meta.resource_availability
    distance, gain = [], []
    for low in meta.index[level == "LOW"]:
        related = meta.index[(level == "HIGH") & (meta.family == meta.family[low]) & (meta.production_script == meta.production_script[low])]
        if len(related):
            distance.append(np.mean([np.mean([js(p.loc[low].to_numpy(), p.loc[h].to_numpy()) for p in distributions.values()]) for h in related]))
            gain.append(gains[low])
    rho, p = stats.spearmanr(distance, gain)
    numbers.add("Routing distance to related high-resource languages vs gain: rho / p", f"{rho:.2f} / {p:.2f}", "0.17 / 0.19")


def seed_check(numbers):
    """E=16 -> 32 at 190M on the K=12 languages: extra loss benefit at K=200 vs K=12 and the MI change."""
    rows = summaries("stage1_routing_8b_interactions").query("cohort == 'common12' and ladder == 'B' and E_from == 16")
    numbers.add("Extra loss benefit at K=200 (three seeds)", f"{rows.extra_expert_benefit_K200_minus_K12.min():.3f}-"
                f"{rows.extra_expert_benefit_K200_minus_K12.max():.3f}", "0.016-0.023")
    numbers.add("Corresponding MI change (three seeds)", ", ".join(f"{v:+.2f}" for v in rows.sort_values("seed").mi_nats), "-0.11, -0.08, +0.04")


def main():
    numbers = Numbers("language_routing")
    mi = mi_at_8b()
    figure(mi)
    size_decline(mi, numbers)
    family_script_distances("A", numbers, "0.20 / 0.24 / 0.27 / 0.27")
    family_script_distances("D", numbers, "all 0.04-0.05")
    routing_closeness_and_gain(numbers)
    seed_check(numbers)
    numbers.save()


if __name__ == "__main__":
    main()
