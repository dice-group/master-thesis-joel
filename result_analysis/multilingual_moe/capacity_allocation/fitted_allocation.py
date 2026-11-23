"""Predicted optimal allocation between active parameters and experts at fixed total parameters.

Uses the composition-aware law (``M6-ND``, coefficients of the E=32 holdout fit). For a fixed
language set and number of experts, the mean predicted loss over the trained languages reduces to

    L(n, F) = base + C n^-alpha + B n^zeta (F / 6 n)^-beta     (n = active parameters / 1e8),

whose optimum in n is analytic. Total parameters follow the trained geometry of each E.
For every total-parameter budget and compute, the number of experts with the lowest loss wins.

Outputs: the optimal-allocation figure and the compute at which the preferred number of
experts switches, per language set.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.capacity_allocation.fitted_allocation
"""
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from multilingual_megatron.experiments.thesis.stage1_fit.m6_size_duration_workflow import model
from result_analysis.multilingual_moe.data import E_VALUES, K_VALUES, stage1, trained_losses
from result_analysis.multilingual_moe.plotting import STYLE, TEXT_WIDTH, save_figure
from result_analysis.multilingual_moe.reporting import Numbers, save_csv

LAW, FOLD = "M6-ND", "E32"
BUDGETS = (0.4e9, 1.2e9, 5.1e9)                    # total parameters
COMPUTE = np.geomspace(7e17, 1.6e20, 300)
MIN_TOKENS = 0.5e9
COMPONENTS = ["D_t", "D_family", "D_script", "D_other"]
E_COLORS = {1: "#1b1340", 4: "#7a2a6e", 16: "#e0503a", 32: "#f6a01a"}


def coefficients(fold=FOLD):
    rows = stage1("fit_parameters").query(
        "model == @LAW and fold == @fold and fit_revision == 'lbfgsb_20260926' and arm == 'lbfgsb_box'")
    shared = rows[rows.scope == "shared"].sort_values("coordinate_index").value.to_numpy()
    languages = rows[rows.scope == "language"].pivot(index="language", columns="parameter", values="value")
    return dict(coordinates=shared, language_coefficients=languages.reset_index().to_dict("records"))


def exposure_shares():
    """Mean share of D_total of each token component, per language set and language."""
    rows = trained_losses()
    shares = rows[COMPONENTS].div(rows.D_total, axis=0).assign(K=rows.K, language=rows.language)
    return shares.groupby(["K", "language"]).mean().join(rows.groupby(["K", "language"]).unigram_nll.mean())


def problem(shares, k, e, n, tokens):
    """Law inputs for every language of set k at n active parameters and ``tokens`` total tokens."""
    s = shares.loc[k]
    return SimpleNamespace(N=np.full(len(s), n), E=np.full(len(s), e), K=np.full(len(s), k), language_ids=tuple(s.index),
                           D=s.D_t.to_numpy() * tokens, **{c: s[c].to_numpy() * tokens for c in COMPONENTS[1:]})


def mean_loss(record, shares, k, e, n, tokens):
    """Mean predicted loss over the languages of set k (unigram term added back, nats per token)."""
    return float(np.mean(model.predict(problem(shares, k, e, n, tokens), record) + shares.loc[k].unigram_nll.to_numpy()))


def reduced_law(record, shares, k, e):
    """base, C, alpha, B, beta, zeta of the mean loss for one language set and number of experts.

    For fixed shares the law is base + C n^-alpha + B n^zeta d^-beta (n in 1e8, d in 1e9 tokens),
    so its terms follow from evaluations at n = 1, 2 and d = 1, 2."""
    coefficients = pd.DataFrame(record["language_coefficients"]).set_index("language").loc[shares.loc[k].index]
    cap1, data1, *_ = model.terms(record["coordinates"], problem(shares, k, e, 1e8, 1e9))
    cap2, data2, *_ = model.terms(record["coordinates"], problem(shares, k, e, 2e8, 1e9))
    _, data3, *_ = model.terms(record["coordinates"], problem(shares, k, e, 1e8, 2e9))
    law = dict(base=float(np.mean(coefficients.L_inf + shares.loc[k].unigram_nll)),
               C=float(np.mean(coefficients.A.to_numpy() * cap1)), B=float(np.mean(coefficients.B.to_numpy() * data1)),
               alpha=-np.log2(cap2[0] / cap1[0]), beta=-np.log2(data3[0] / data1[0]), zeta=np.log2(data2[0] / data1[0]))
    check = law["base"] + law["C"] * 1.35 ** -law["alpha"] + law["B"] * 1.35 ** law["zeta"] * 3 ** -law["beta"]
    assert np.isclose(check, mean_loss(record, shares, k, e, 1.35e8, 3e9), atol=1e-10)
    return law


def geometry():
    configs = stage1("model_configs").rename(columns={"experts": "E", "declared_active_parameters": "N_act",
                                                      "configured_design_total_parameters": "N_total"})
    return configs[["ladder", "E", "N_act", "N_total"]].sort_values(["E", "N_act"])


def optimum(law, sizes, budget, compute):
    """Best active size and loss for one E at the given compute (vectorized), within the trained
    active-size range, the total-parameter budget and at least 0.5B training tokens."""
    compute = np.asarray(compute, float)
    lower = sizes.N_act.min() / 1e8
    upper = np.minimum(np.interp(budget, sizes.N_total, sizes.N_act), compute / (6 * MIN_TOKENS)) / 1e8
    q = law["B"] * (compute / .6e18) ** -law["beta"]
    power = law["beta"] + law["zeta"]
    n = np.clip((law["alpha"] * law["C"] / (power * q)) ** (1 / (law["alpha"] + power)), lower, upper)
    loss = law["base"] + law["C"] * n ** -law["alpha"] + q * n ** power
    return n * 1e8, np.where(upper >= lower, loss, np.inf)


class Allocation:
    def __init__(self, fold=FOLD):
        record, shares, self.sizes = coefficients(fold), exposure_shares(), geometry()
        self.laws = {(k, e): reduced_law(record, shares, k, e) for k in K_VALUES for e in E_VALUES}

    def config_loss(self, k, e, n, compute):
        """Predicted mean loss of one fixed configuration at the given compute."""
        law = self.laws[(k, e)]
        x, d = n / 1e8, compute / (6 * n) / 1e9
        return law["base"] + law["C"] * x ** -law["alpha"] + law["B"] * x ** law["zeta"] * d ** -law["beta"]

    def loss(self, k, e, budget, compute):
        sizes = self.sizes[self.sizes.E == e]
        if sizes.N_total.min() > budget:
            return np.full(np.shape(compute), np.inf)
        return optimum(self.laws[(k, e)], sizes, budget, compute)[1]

    def size(self, k, e, budget, compute):
        return optimum(self.laws[(k, e)], self.sizes[self.sizes.E == e], budget, compute)[0]

    def winners(self, k, budget):
        losses = np.stack([self.loss(k, e, budget, COMPUTE) for e in E_VALUES])
        return np.array(E_VALUES)[losses.argmin(axis=0)], losses.min(axis=0)

    def beyond_horizon(self, k, budget):
        """True where the optimal model trains longer than the trained runs of its size."""
        best, _ = self.winners(k, budget)
        n = np.array([self.size(k, e, budget, f) for e, f in zip(best, COMPUTE)], float)
        runs = stage1("main_grid").groupby("ladder").agg(N=("N_act", "first"), tokens=("nominal_tokens", "max")).sort_values("N")
        horizon = np.exp(np.interp(np.log(n), np.log(runs.N.values), np.log(runs.tokens.values)))   # longest trained run
        return COMPUTE / (6 * n) > horizon

    def switches(self, k, budget):
        """(before, after, compute) for every change of the preferred number of experts."""
        best, _ = self.winners(k, budget)
        result = []
        for i in np.flatnonzero(best[1:] != best[:-1]):
            a, b = int(best[i]), int(best[i + 1])
            gap = lambda logf: self.loss(k, a, budget, np.exp(logf)) - self.loss(k, b, budget, np.exp(logf))
            result.append((a, b, float(np.exp(brentq(gap, np.log(COMPUTE[i]), np.log(COMPUTE[i + 1]))))))
        return result


def pair_delay(allocation):
    """Crossover of the two measured configurations under the law, K=200 relative to K=12."""
    sizes = geometry().set_index(["ladder", "E"]).N_act
    crossover = {}
    for k in (12, 200):
        def gap(logf, k=k):
            f = np.exp(logf)
            small, large = (allocation.config_loss(k, e, sizes[(ladder, e)], f) for ladder, e in (("A", 16), ("B", 4)))
            return small - large
        crossover[k] = np.exp(brentq(gap, np.log(1e17), np.log(1e21)))
    return crossover[200] / crossover[12]


def figure(allocation):
    reference_markers = {1: "^", 12: "s"}            # switches of the smaller language sets, for comparison
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH, 2.4), sharey=True)
        for ax, k in zip(axes, K_VALUES):
            for budget in BUDGETS:
                best, loss = allocation.winners(k, budget)
                beyond = allocation.beyond_horizon(k, budget)
                for e in E_VALUES:
                    for part, style in ((~beyond, "-"), (beyond, "--")):
                        mask = (best == e) & (part | np.r_[part[1:], False])     # connect the segments
                        ax.plot(np.where(mask, COMPUTE, np.nan), loss, color=E_COLORS[e], lw=1.6 if style == "-" else 1.2, ls=style)
                for _, _, f in allocation.switches(k, budget):
                    ax.plot(f, np.interp(f, COMPUTE, loss), "o", color="#555555", ms=2.5, zorder=4)
                for other, marker in reference_markers.items():
                    if other < k:
                        for _, _, f in allocation.switches(other, budget):
                            ax.plot(f, np.interp(f, COMPUTE, loss), marker, mfc="white", mec="#333333", ms=4, mew=.8, zorder=5)
                ax.text(COMPUTE[-1] * 1.08, loss[-1], f"{budget / 1e9:.1f}B", fontsize=7, va="center")
            ax.set_xscale("log")
            ax.set_title(f"$K={k}$", fontsize=9)
            ax.set_xlabel("Training FLOPs")
            ax.grid(alpha=.15)
        axes[0].set_ylabel("Predicted mean loss")
        handles = [Line2D([], [], color=c, lw=1.6, label=f"$E={e}$") for e, c in E_COLORS.items()]
        handles += [Line2D([], [], color="#333333", lw=1.2, ls="--", label="beyond horizon"),
                    Line2D([], [], color="#555555", ls="none", marker="o", ms=2.5, label="switch"),
                    Line2D([], [], color="#333333", ls="none", marker="^", mfc="white", ms=4, label="at $K=1$"),
                    Line2D([], [], color="#333333", ls="none", marker="s", mfc="white", ms=4, label="at $K=12$")]
        fig.legend(handles=handles, ncol=8, loc="lower center", bbox_to_anchor=(.5, -.1), frameon=False, fontsize=7,
                   handlelength=1.6, columnspacing=.9)
        fig.tight_layout()
        save_figure(fig, "ch6_stage1_allocation_fitted_switches.pdf")


def main():
    numbers = Numbers("fitted_allocation")
    allocation = Allocation()
    table = pd.DataFrame([dict(K=k, budget=b, before=x, after=y, F=f) for k in K_VALUES for b in BUDGETS
                          for x, y, f in allocation.switches(k, b)])
    save_csv(table, "fitted_allocation_switches.csv")
    wide = table.pivot_table(index=["budget", "before", "after"], columns="K", values="F")
    delays = (wide[200] / wide[12]).dropna().loc[:, [32, 16], :]       # switches between 32, 16 and 4 experts
    numbers.add("Switch delay 12 -> 200 languages (32/16/4 experts)", f"{delays.min():.2f} to {delays.max():.2f}", "1.25 to 1.32")
    numbers.add("Measured pair (93M/E16 vs 190M/E4): predicted delay", pair_delay(allocation), "1.32")
    main_switch = wide.loc[(5.1e9, 32, 16)]
    numbers.add("5.1B budget, 32 -> 16 experts: K=12 / K=200 (FLOPs)",
                f"{main_switch[12]:.2g} / {main_switch[200]:.2g}", "9.7e19 / 1.2e20")
    numbers.add("5.1B budget, 32 -> 16 experts: K=200 / K=1", main_switch[200] / main_switch[1], "2.70")
    numbers.add("Delay 12 -> 50 / 50 -> 200 (32 -> 16, 5.1B)",
                f"{main_switch[50] / main_switch[12]:.2f} / {main_switch[200] / main_switch[50]:.2f}", "most at 50")
    figure(allocation)
    numbers.save()


if __name__ == "__main__":
    main()
