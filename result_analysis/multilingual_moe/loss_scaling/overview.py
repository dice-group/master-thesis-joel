"""How validation loss changes with compute, active parameters, experts and languages.

Outputs: loss of all 400 endpoints against training compute, monotonicity counts for each
variable, and two model pairs whose ranking changes with compute.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.loss_scaling.overview
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogFormatterSciNotation, MultipleLocator, NullFormatter
import numpy as np

from result_analysis.multilingual_moe.data import E_VALUES, K_VALUES, LADDERS, endpoint_means
from result_analysis.multilingual_moe.plotting import E_MARKERS, STYLE, TEXT_WIDTH, k_colors, save_figure, sci_label
from result_analysis.multilingual_moe.reporting import Numbers

Y_LABEL = "Mean unigram-normalized loss"
LEVELS = {"ladder": LADDERS, "E": E_VALUES, "K": K_VALUES}
PAIRS = [  # (K, first, second): the first configuration is better at low compute
    (50, ("A", 4, r"93M, $E=4$"), ("B", 1, "Dense 190M")),
    (12, ("B", 32, r"190M, $E=32$"), ("C", 16, r"349M, $E=16$")),
]


def adjacent_changes(means, factor):
    """Loss change between endpoints one level apart in ``factor`` and equal in everything else."""
    keys = [k for k in ("ladder", "E", "K", "nominal_tokens") if k != factor]
    levels = LEVELS[factor]
    changes = [(means[means[factor] == large].set_index(keys).loss - means[means[factor] == small].set_index(keys).loss)
               .dropna() for small, large in zip(levels[:-1], levels[1:])]
    return changes


def monotonicity(means, numbers):
    by_run = means.sort_values("F").groupby("trajectory_id").loss.diff().dropna()
    numbers.add("Compute: comparisons / loss falls", f"{len(by_run)} / {(by_run < 0).sum()}", "336 / 336")
    for factor, name, sign, expected in (("ladder", "Active parameters", -1, "288 / 288"),
                                         ("E", "Experts", -1, "300 / 293"), ("K", "Languages", 1, "300 / 300")):
        changes = adjacent_changes(means, factor)
        agree = sum(int((sign * c > 0).sum()) for c in changes)     # loss falls with N and E, rises with K
        numbers.add(f"{name}: comparisons / expected direction", f"{sum(map(len, changes))} / {agree}", expected)
    exceptions = adjacent_changes(means, "E")[-1]
    exceptions = exceptions[exceptions > 0].reset_index()
    numbers.add("Expert exceptions: sizes / at 0.5B or 1B tokens",
                f"{','.join(sorted(set(exceptions.ladder)))} / {exceptions.nominal_tokens.le(1e9).sum()}", "C,D / 5")


def compute_figure(means):
    colors = k_colors()
    style = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42,
             "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 4, figsize=(445.5 / 72, 170 / 72), sharex=True, sharey=True)
        bottom, top = means.loss.min(), means.loss.max()
        for i, (ax, (_, rows)) in enumerate(zip(axes, means.groupby("ladder"))):
            for _, run in rows.groupby("trajectory_id"):
                run = run.sort_values("F")
                k, e = run.K.iloc[0], run.E.iloc[0]
                ax.plot(run.F, run.loss, color=colors[k], lw=.6, zorder=1)
                ax.scatter(run.F, run.loss, color=colors[k], marker=E_MARKERS[e], s=8, edgecolors="white",
                           linewidths=.2, zorder=2)
            ax.set_title(f"({chr(97 + i)}) {rows.N_act.iloc[0] / 1e6:.0f}M", fontsize=8.5, pad=5)
            ax.set_xscale("log")
            ax.set_xlim(means.F.min() / 1.12, means.F.max() * 1.12)
            ax.set_ylim(bottom - .055 * (top - bottom), top + .055 * (top - bottom))
            ax.xaxis.set_major_locator(FixedLocator([1e18, 1e19, 1e20]))
            ax.xaxis.set_major_formatter(LogFormatterSciNotation(base=10))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_locator(MultipleLocator(.5))
            ax.grid(which="major", alpha=.15, lw=.6)
            ax.tick_params(which="major", labelsize=7.5, length=2.5, width=.5, pad=2)
            ax.tick_params(which="minor", length=1.3, width=.4)
            for spine in ax.spines.values():
                spine.set_linewidth(.5)
        handles = [Line2D([], [], color=c, lw=1.2, label=f"$K={k}$") for k, c in colors.items()]
        handles += [Line2D([], [], color="#333333", ls="none", marker=m, ms=3.2, label=f"$E={e}$") for e, m in E_MARKERS.items()]
        fig.legend(handles=handles, ncol=8, loc="upper center", bbox_to_anchor=(.52, .995), frameon=False,
                   fontsize=7.5, handlelength=1.2, handletextpad=.35, columnspacing=.8)
        fig.supxlabel(r"Total training compute $F \approx 6ND$ (FLOPs)", y=.035, fontsize=8.5)
        axes[0].set_ylabel(Y_LABEL, fontsize=8.5, labelpad=4)
        fig.subplots_adjust(left=.09, right=.99, top=.79, bottom=.205, wspace=.13)
        save_figure(fig, "ch6_stage1_overview_compute.pdf")


def configuration(means, k, ladder, e):
    return means.query("K == @k and ladder == @ladder and E == @e").sort_values("F")


def crossover(first, second):
    """First compute at which ``second`` becomes better than ``first`` (log-linear interpolation)."""
    grid = np.geomspace(max(first.F.min(), second.F.min()), min(first.F.max(), second.F.max()), 4000)
    a, b = (np.interp(np.log(grid), np.log(c.F), c.loss) for c in (first, second))
    change = np.flatnonzero(np.diff(np.sign(a - b)) > 0)
    return float(grid[change[0] + 1]) if len(change) else None


def switch_figure(means, numbers):
    colors = k_colors()
    ticks = {50: [1e18, 2e18, 4e18], 12: [1e18, 1e19]}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 209.8 / 72))
        for i, (ax, (k, first, second)) in enumerate(zip(axes, PAIRS)):
            pair = [configuration(means, k, ladder, e) for ladder, e, _ in (first, second)]
            low, high = max(r.F.min() for r in pair) / 1.1, min(r.F.max() for r in pair) * 1.1
            pair = [r[r.F.between(low, high)] for r in pair]           # shared compute range
            for rows, (_, e, label), ls in zip(pair, (first, second), ("-", "--")):
                ax.plot(rows.F, rows.loss, ls=ls, color=colors[k], lw=1.2, marker=E_MARKERS[e], ms=3.5, label=label)
            switch = crossover(*pair)
            numbers.add(f"K={k}: compute where the better model changes", switch, "1.7e18" if k == 50 else "1.4e19")
            ax.axvline(switch, color="#777777", ls=":", lw=.9)
            top = ax.get_ylim()[1]
            ax.text(switch / 1.08, top, f"{first[2]} better", ha="right", va="top", fontsize=7.5, color="#555555")
            ax.text(switch * 1.08, top, f"{second[2]} better", ha="left", va="top", fontsize=7.5, color="#555555")
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator(ticks[k]))
            ax.xaxis.set_major_formatter(FuncFormatter(sci_label))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_title(f"({chr(97 + i)}) $K={k}$", fontsize=9)
            ax.set_xlabel("Training compute (FLOPs)")
            ax.legend(loc="lower left", frameon=True, fontsize=7.5)
            ax.tick_params(labelsize=8)
        axes[0].set_ylabel(Y_LABEL)
        fig.tight_layout()
        save_figure(fig, "ch6_stage1_overview_switch.pdf")


def first_pair_across_k(means, numbers):
    """93M E=4 versus dense 190M at K=1 and K=200, endpoint by endpoint.

    The 93M model at 2D tokens uses almost the same compute as the 190M model at D tokens."""
    (_, first, second) = PAIRS[0]
    for k in (1, 200):
        moe = configuration(means, k, *first[:2]).set_index("nominal_tokens").loss
        dense = configuration(means, k, *second[:2]).set_index("nominal_tokens").loss
        advantage = (dense - moe.rename(lambda tokens: tokens / 2)).dropna()   # positive: MoE better
        if k == 1:
            numbers.add("K=1: matched endpoints where the MoE model is better", int((advantage > 0).sum()), "0 (never)")
        else:
            numbers.add("K=200: MoE advantage at the lowest matched compute", advantage.iloc[0], "0.124")


def main():
    numbers = Numbers("loss_overview")
    means = endpoint_means()
    monotonicity(means, numbers)
    compute_figure(means)
    switch_figure(means, numbers)
    first_pair_across_k(means, numbers)
    numbers.save()


if __name__ == "__main__":
    main()
