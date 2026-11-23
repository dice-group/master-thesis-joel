"""How experts and active parameters change the cost of adding languages during training.

Outputs: the cost curves of dense and 32-expert models for three expansions, the change of
the cost during training, the average reduction with 32 experts, and the expert gain by size.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.coverage_cost.expert_effect
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from result_analysis.multilingual_moe.coverage_cost.matched_tokens import (EXPANSIONS, average_cost, compute_ratio,
                                                                           endpoint_curves, matched_gaps)
from result_analysis.multilingual_moe.data import language_set, stage1, trained_losses
from result_analysis.multilingual_moe.plotting import SIZE_COLORS, SIZE_MARKERS, STYLE, TEXT_WIDTH, save_figure
from result_analysis.multilingual_moe.reporting import Numbers


def figure(curves):
    sizes = stage1("model_configs").groupby("ladder").declared_active_parameters.first()
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.5), sharey=True)
        for i, (ax, (ka, kb)) in enumerate(zip(axes, EXPANSIONS)):
            for ladder, color in SIZE_COLORS.items():
                rows = curves[(ka, kb)][curves[(ka, kb)].ladder == ladder].sort_values("F")
                dense, moe = rows[rows.E == 1], rows[rows.E == 32]
                ax.plot(dense.F, dense.gap, ls="--", color=color, lw=1, marker=SIZE_MARKERS[ladder], ms=2.5)
                ax.plot(moe.F, moe.gap, ls="-", color=color, lw=1.6, marker=SIZE_MARKERS[ladder], ms=2.5)
                shared = np.intersect1d(dense.nominal_tokens, moe.nominal_tokens)
                d, m = (c.set_index("nominal_tokens").loc[shared] for c in (dense, moe))
                ax.fill_between(d.F, d.gap, m.gap, color=color, alpha=.12, lw=0)
            ax.axhline(0, color="#333333", lw=.6)
            ax.set_xscale("log")
            ax.set_title(rf"({chr(97 + i)}) ${ka}\rightarrow{kb}$ languages", fontsize=9)
            ax.set_xlabel(f"$K={kb}$ training FLOPs")
            ax.text(.97, .05, rf"$F_{{{kb}}}\approx{compute_ratio(ka, kb):.2f}\,F_{{{ka}}}$", transform=ax.transAxes,
                    ha="right", fontsize=7.5)
        axes[0].set_ylabel(r"Coverage cost $\Delta L_t$")
        axes[0].text(.97, .75, r"$\uparrow$ cost", transform=axes[0].transAxes, ha="right", fontsize=7.5, color="#555555")
        axes[0].text(.97, .3, r"$\downarrow$ benefit", transform=axes[0].transAxes, ha="right", fontsize=7.5, color="#555555")
        handles = [Line2D([], [], color=SIZE_COLORS[l], marker=SIZE_MARKERS[l], ms=3, label=f"{sizes[l] / 1e6:.1f}M")
                   for l in SIZE_COLORS]
        handles += [Line2D([], [], color="#333333", ls="--", label="$E=1$"), Line2D([], [], color="#333333", lw=1.6, label="$E=32$")]
        fig.legend(handles=handles, ncol=6, loc="upper center", bbox_to_anchor=(.5, 1.06), frameon=False, fontsize=7.5)
        fig.tight_layout()
        save_figure(fig, "ch6_stage1_coverage_expansions.pdf")


def zero_crossing(curve):
    """Compute at which the mean cost first turns positive (linear interpolation between endpoints)."""
    curve = curve.sort_values("F")
    i = np.flatnonzero((curve.gap.values[:-1] <= 0) & (curve.gap.values[1:] > 0))
    if not len(i):
        return np.nan
    f, g = curve.F.values[i[0]:i[0] + 2], curve.gap.values[i[0]:i[0] + 2]
    return float(f[0] - g[0] * (f[1] - f[0]) / (g[1] - g[0]))


def onset_tokens(curve):
    """Training tokens at which the mean cost first turns positive (log-linear interpolation)."""
    curve = curve.sort_values("F")
    tokens = curve.F.values / (6 * curve.N_act.values)
    i = np.flatnonzero((curve.gap.values[:-1] <= 0) & (curve.gap.values[1:] > 0))[0]
    x, g = np.log(tokens[i:i + 2]), curve.gap.values[i:i + 2]
    return float(np.exp(x[0] - g[0] * (x[1] - x[0]) / (g[1] - g[0])))


def training_dynamics(points, curves, numbers):
    first = [c.sort_values("F").gap.iloc[0] for key in EXPANSIONS for _, c in curves[key].groupby(["ladder", "E"])]
    numbers.add("First endpoint: cases with a benefit / all", f"{sum(g < 0 for g in first)} / {len(first)}", "35 / 48")
    dense = curves[(12, 200)].query("ladder == 'D' and E == 1").set_index("nominal_tokens").gap
    numbers.add("590M dense, 12->200: cost at 2B / 32B tokens", f"{dense[2e9]:.3f} / {dense[32e9]:.3f}", "-0.057 / 0.040")
    largest = curves[(12, 200)].query("ladder == 'D'")
    numbers.add("590M, 12->200: compute until the cost appears, E=32 / E=1",
                zero_crossing(largest[largest.E == 32]) / zero_crossing(largest[largest.E == 1]), "2.7")
    moe = curves[(50, 200)].query("ladder == 'D' and E == 32")
    numbers.add("590M, 50->200, E=32: benefit at every endpoint", bool((moe.gap < 0).all()), "True")
    numbers.add("590M, 12->200: onset in tokens, E=1 / E=32 (log-linear, B)",
                " / ".join(f"{onset_tokens(largest[largest.E == e]) / 1e9:.1f}" for e in (1, 32)), "3.7 / 9.8 (Discussion)")
    by_size = points[(12, 200)].groupby(["E", "ladder"]).gap.mean()
    numbers.add("Dense 12->200 average cost, 93M / 590M", f"{by_size[1]['A']:.3f} / {by_size[1]['D']:.3f}", "0.140 / 0.011")
    # Endpoints shared by all sizes (0.5B to 8B tokens); dense cost interpolated in log size.
    shared = set.intersection(*(set(g.nominal_tokens) for _, g in points[(12, 200)].groupby("ladder")))
    cost = points[(12, 200)][points[(12, 200)].nominal_tokens.isin(shared)].groupby(["E", "ladder"]).gap.mean()
    sizes = points[(12, 200)].groupby("ladder").N_act.first()
    equivalent = np.exp(np.interp(-cost[32]["A"], -cost[1].values, np.log(sizes[cost[1].index].values)))
    numbers.add("93M with 32 experts: cost of a dense model with x times the size", equivalent / sizes["A"], "about 3.5 (Discussion)")


def expert_reduction(points, curves, numbers):
    expected = {(12, 50): "0.023 / -0.003", (50, 200): "0.036 / -0.005", (12, 200): "0.080 / 0.014"}
    for key in EXPANSIONS:
        cost = average_cost(points[key])
        numbers.add(f"{key[0]}->{key[1]}: average cost E=1 / E=32", f"{cost[1]:.3f} / {cost[32]:.3f}", expected[key])
    cost = average_cost(points[(12, 200)])
    numbers.add("12->200: reduction with 32 experts (%)", 100 * (1 - cost[32] / cost[1]), "83")
    for key, reported in zip(EXPANSIONS, ("52", "77", "56")):
        final = curves[key].sort_values("F").groupby(["ladder", "E"]).gap.last().groupby("E").mean()
        numbers.add(f"{key[0]}->{key[1]}: reduction at the final endpoint (%)", 100 * (1 - final[32] / final[1]), reported)
    final = curves[(12, 200)].sort_values("F").groupby(["ladder", "E"]).gap.last().unstack("E")
    lowered = final[1] - final[32]
    numbers.add("Final 12->200 cost lowered by 32 experts, 93M / 590M", f"{lowered['A']:.3f} / {lowered['D']:.3f}", "0.097 / 0.023")


def expert_gain_by_size(numbers):
    """Loss reduction from E=1 to E=32 on the K=12 languages, over endpoints shared by all sizes and K=12, 50, 200."""
    rows = trained_losses()
    rows = rows[rows.language.isin(language_set(12)) & rows.K.isin((12, 50, 200)) & rows.E.isin((1, 32))]
    rows = rows[rows.nominal_tokens.isin(set.intersection(*(set(g.nominal_tokens) for _, g in rows.groupby("ladder"))))]
    loss = rows.groupby(["ladder", "K", "nominal_tokens", "language", "E"]).adjusted_loss.mean().unstack("E")
    gain = (loss[1] - loss[32]).groupby(["ladder", "K"]).mean().unstack("K")
    numbers.add("K=12 languages: loss reduction with 32 experts, 93M / 590M",
                f"{gain.loc['A'].mean():.3f} / {gain.loc['D'].mean():.3f}", "0.209 / 0.133")
    numbers.add("Gain smaller at 590M than at 93M for every K", bool((gain.loc["A"] > gain.loc["D"]).all()), "True")


def repetition_share(numbers):
    rows = trained_losses().query("K == 200")
    repeated = (rows.D_t - rows.U_t).clip(lower=0).groupby(rows.readout_id).sum() / rows.groupby("readout_id").D_t.sum()
    share = repeated.groupby(rows.groupby("readout_id").nominal_tokens.first()).mean()
    numbers.add("K=200: share of repeated tokens at 4B / 32B (%)", f"{100 * share[4e9]:.1f} / {100 * share[32e9]:.0f}", "almost 0 / 48")


def main():
    numbers = Numbers("coverage_cost")
    rows = trained_losses()
    points = {key: matched_gaps(rows, *key) for key in EXPANSIONS}
    curves = {key: endpoint_curves(p) for key, p in points.items()}
    figure(curves)
    numbers.add("Compute ratio at equal D_t: 12->50 / 50->200 / 12->200",
                " / ".join(f"{compute_ratio(*key):.2f}" for key in EXPANSIONS), "1.95 / 1.75 / 3.41")
    training_dynamics(points, curves, numbers)
    expert_reduction(points, curves, numbers)
    expert_gain_by_size(numbers)
    repetition_share(numbers)
    numbers.save()


if __name__ == "__main__":
    main()
