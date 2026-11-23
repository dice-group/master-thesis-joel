"""Measured allocation trade-off at a fixed total-parameter budget.

Two configurations with about 0.38B total parameters: 93M active parameters with 16 experts
and 190M active parameters with 4 experts. Their smoothed mean loss on the 12 languages
shared by all language sets is compared at equal training compute F = 6 N D.

Outputs: the loss-difference figure, the crossover compute per language set and its delay,
and the split of the effect into an active-parameter advantage and a token gain.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.capacity_allocation.measured_crossover
"""
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np
from scipy.optimize import brentq

from result_analysis.multilingual_moe.data import language_set, stage1
from result_analysis.multilingual_moe.language_effects.law_preservation import core_losses, trained_shares
from result_analysis.multilingual_moe.plotting import STYLE, k_colors, save_figure, sci_label
from result_analysis.multilingual_moe.reporting import Numbers
from result_analysis.multilingual_moe.smoothed_curves import RunCurves

MORE_EXPERTS, MORE_ACTIVE = ("A", 16), ("B", 4)
COVERAGES = (12, 50, 200)
REFERENCE_COMPUTE = 1.7e18
PLOT_START = 1.05e18                 # the figure shows the range around the crossovers


def pair(k, small=MORE_EXPERTS, large=MORE_ACTIVE):
    languages = language_set(12)
    return RunCurves(*small, k, languages), RunCurves(*large, k, languages)


def difference(a, b, compute):
    """Mean loss of ``a`` minus ``b`` at equal compute; positive means ``b`` is better."""
    return a.mean(compute / (6 * a.N_act)) - b.mean(compute / (6 * b.N_act))


def shared_compute(a, b):
    (a0, a1), (b0, b1) = a.compute_range(), b.compute_range()
    return max(a0, b0), min(a1, b1)


def crossover(a, b):
    low, high = shared_compute(a, b)
    grid = np.geomspace(low, high, 400)
    values = difference(a, b, grid)
    i = np.flatnonzero((values[:-1] < 0) & (values[1:] >= 0))
    if not len(i):
        return None
    return brentq(lambda f: difference(a, b, np.array([f]))[0], grid[i[0]], grid[i[0] + 1])


def figure(pairs, crossovers):
    colors = k_colors()
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.3, 2.6))
        for k, (a, b) in pairs.items():
            low, high = shared_compute(a, b)
            grid = np.geomspace(max(low, PLOT_START), high, 200)
            ax.plot(grid, difference(a, b, grid), color=colors[k], lw=1.6, label=f"$K={k}$")
            ax.plot(crossovers[k], 0, "o", color=colors[k], ms=4, mec="white", mew=.6)
        ax.axhline(0, color="#555555", lw=.6)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([1e18, 2e18, 4e18]))
        ax.xaxis.set_major_formatter(FuncFormatter(sci_label))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Training compute (FLOPs)")
        ax.set_ylabel(r"$L_{93\mathrm{M}/E16} - L_{190\mathrm{M}/E4}$")
        ax.text(.02, .97, "190M / 4 experts preferred", transform=ax.transAxes, va="top", fontsize=7.5, color="#777777")
        ax.text(.98, .03, "93M / 16 experts preferred", transform=ax.transAxes, ha="right", fontsize=7.5, color="#777777")
        ax.legend(frameon=False, fontsize=8, loc="center right")
        save_figure(fig, "ch6_stage1_allocation_measured_crossover.pdf")


def decomposition(pairs, numbers):
    """At equal compute the 93M model sees more tokens. Split its loss difference into
    the advantage of the 190M model at equal tokens and the gain from the extra tokens."""
    a, b = pairs[12]
    numbers.add("Token ratio at equal compute", b.N_act / a.N_act, "2.05")
    advantages, gains = [], []
    for a, b in pairs.values():
        tokens = np.geomspace(max(a.tokens[0], b.tokens[0]), min(a.tokens[-1], b.tokens[-1]), 50)
        advantages.append(a.mean(tokens) - b.mean(tokens))
        gains.append((a.mean(REFERENCE_COMPUTE / (6 * b.N_act)) - a.mean(REFERENCE_COMPUTE / (6 * a.N_act))).item())
    numbers.add("190M advantage at equal tokens, all K", f"{np.min(advantages):.2f} to {np.max(advantages):.2f}", "0.10 to 0.14")
    numbers.add("Gain from the extra tokens at 1.7e18, K=12 / K=200", f"{gains[0]:.3f} / {gains[-1]:.3f}", "0.130 / 0.165")


def law_decomposition(pairs, numbers):
    """Why the extra tokens are worth more at K=200, according to the selected law.

    Gain of the 93M/E16 model from the 190M model's tokens to its own at 1.7e18 FLOPs. Changing only
    the shares to K=200 (fewer tokens per language) isolates dilution; changing only the K terms of
    the law (transfer and capacity cost) isolates transfer."""
    a, b = pairs[12]
    stored = stage1("model_configs").set_index(["ladder", "experts"]).configured_design_total_parameters[MORE_EXPERTS]
    def gain(k_terms, k_shares):
        share = trained_shares(k_shares)
        loss = lambda tokens: core_losses(a.N_act, tokens, 16, k_terms, share, n_total=stored)[0].mean()
        return loss(REFERENCE_COMPUTE / (6 * b.N_act)) - loss(REFERENCE_COMPUTE / (6 * a.N_act))
    base = gain(12, 12)
    dilution, transfer = gain(12, 200) / base, gain(200, 12) / base
    numbers.add("Law: dilution x transfer = total / measured",
                f"{dilution:.2f} x {transfer:.2f} = {gain(200, 200) / base:.2f}", "1.47 x 0.82 = 1.21 / 1.27")


def fixed_expert_delays(numbers):
    """Same comparison with equal experts (93M vs 190M): delay of the crossover from K=12 to K=200."""
    delays = []
    for e in (1, 4, 16, 32):
        x12, x200 = (crossover(*pair(k, ("A", e), ("B", e))) for k in (12, 200))
        if x12 and x200:
            delays.append(x200 / x12)
    numbers.add("Equal experts: delay range", f"{min(delays):.2f} to {max(delays):.2f}", "1.09 to 1.47")


def main():
    numbers = Numbers("measured_crossover")
    totals = stage1("model_configs").set_index(["ladder", "experts"]).configured_design_total_parameters
    numbers.add("Total parameters: 93M/E16, 190M/E4 (M)",
                f"{totals[MORE_EXPERTS] / 1e6:.0f}, {totals[MORE_ACTIVE] / 1e6:.0f}", "about 375-380")
    pairs = {k: pair(k) for k in COVERAGES}
    crossovers = {k: crossover(*pairs[k]) for k in COVERAGES}
    numbers.add("Crossover compute, K=12 / 50 / 200 (1e18 FLOPs)",
                " / ".join(f"{crossovers[k] / 1e18:.2f}" for k in COVERAGES), "1.70 / 2.56 / 2.75")
    numbers.add("Delay 12 -> 200 languages", crossovers[200] / crossovers[12], "1.62")
    figure(pairs, crossovers)
    decomposition(pairs, numbers)
    law_decomposition(pairs, numbers)
    fixed_expert_delays(numbers)
    numbers.save()


if __name__ == "__main__":
    main()
