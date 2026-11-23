"""Compute needed to preserve every original language when expanding K=12 to rK languages (law-based).

Follows ATLAS with the selected law (all-grid fit): (1) at budget C0 the reference is the
active size with the lowest predicted mean loss of the 12 languages at K=12; (2) after expanding
to rK languages (r = 2, 4, 8, 16; the 12 languages plus the rK-12 largest corpora), find for
every active size the fewest tokens at which each of the 12 languages reaches its reference loss;
(3) the compute multiplier is the least such compute over C0. Sampling shares are exact:
p_l is proportional to n_l^0.3, so p_l(S) = w_l / sum_{j in S} w_j with w_l from the K=200 shares.

Outputs: the multiplier table (smoothed and uniform sampling), the iso-loss figure, the
exponents, the model and token multipliers, and the decomposition used in the discussion.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.language_effects.law_preservation
"""
from contextlib import contextmanager

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from multilingual_megatron.experiments.thesis.stage1_fit.law_search.replay import saturate
from result_analysis.learning_curves import invert_monotone
from result_analysis.multilingual_moe import laws
from result_analysis.multilingual_moe.data import language_set, sampling_shares, stage1, trained_losses
from result_analysis.multilingual_moe.plotting import STYLE, save_figure
from result_analysis.multilingual_moe.reporting import Numbers, save_table
from result_analysis.multilingual_moe.smoothed_curves import RunCurves

TAU = 0.3
TARGETS = (24, 48, 96, 192)                         # r = 2, 4, 8, 16
BUDGETS = (1e18, 2e18, 4e18, 8e18, 1.6e19)          # reference optimum inside the trained sizes
FIGURE_BUDGET = 2e18
SIZES = np.exp(np.linspace(np.log(2e7), np.log(1e10), 260))
COLORS = {24: (0.342, 0.062, 0.429), 48: (0.658, 0.179, 0.373), 96: (0.916, 0.387, 0.165), 192: (0.988, 0.683, 0.072)}
CORE = language_set(12)
WEIGHT = sampling_shares().loc[200]                  # proportional to n_l^tau
CORPUS = WEIGHT ** (1 / TAU)                         # proportional to n_l
UNIQUE = trained_losses().groupby("language").U_t.first().reindex(CORE).to_numpy(float)
GEOMETRY = stage1("model_configs").query("experts == 32").sort_values("declared_active_parameters")
VARIANT = dict(interactions=True, repetition=True)


# ----------------------------------------------------------------------------- law on the 12 languages

def trained_shares(k):
    """Exact share of each original language in the trained set with k languages."""
    return (WEIGHT[CORE] / WEIGHT[language_set(k)].sum()).to_numpy()


def expanded_set(k):
    """The 12 original languages plus the k - 12 largest corpora (nested)."""
    ranked = sorted((l for l in WEIGHT.index if l not in CORE), key=lambda l: -CORPUS[l])
    return CORE + ranked[:k - 12]


def shares(k, uniform=False):
    """Sampling share of each original language in the expanded set of size k."""
    if uniform:
        return np.full(len(CORE), 1 / k)
    return (WEIGHT[CORE] / WEIGHT[expanded_set(k)].sum()).to_numpy()


def total_parameters(n, experts):
    """Dense: equal to n. 32 experts: log-log interpolation of the trained geometry (linear beyond)."""
    n = np.asarray(n, float)
    if experts == 1:
        return n
    x = np.log(GEOMETRY.declared_active_parameters.to_numpy(float))
    y = np.log(GEOMETRY.configured_design_total_parameters.to_numpy(float))
    ln = np.log(n)
    inside = np.interp(ln, x, y)
    below = y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (ln - x[0])
    above = y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (ln - x[-1])
    return np.exp(np.where(ln < x[0], below, np.where(ln > x[-1], above, inside)))


@contextmanager
def law_variant(interactions=True, repetition=True):
    """Temporarily drop the size interactions (gamma_N, zeta) or the repetition term, without refitting."""
    previous = dict(VARIANT)
    VARIANT.update(interactions=interactions, repetition=repetition)
    try:
        yield
    finally:
        VARIANT.update(previous)


def core_losses(n, d_total, experts, k, share, n_total=None):
    """Predicted loss of the 12 languages, shape (len(n), 12); vectorized selected law.

    ``n_total`` overrides the total parameters (default: the trained 32-expert geometry)."""
    fit = laws.fit()
    x = np.asarray(fit["coordinates"], float).copy()
    if not VARIANT["interactions"]:
        x[10] = x[14] = 0.
    coefficient = pd.DataFrame(fit["language_coefficients"]).set_index("language").loc[CORE]
    n = np.atleast_1d(np.asarray(n, float))[:, None]
    d_total = np.broadcast_to(np.atleast_1d(np.asarray(d_total, float)), (n.shape[0],))[:, None]
    nn, h = n / 1e8, np.log(experts) / np.log(32.)
    alpha, beta = x[0] * (1 - h) + x[1] * h, x[2] * (1 - h) + x[3] * h
    phi, psi = x[6] * (1 - h) + x[7] * h, x[8] * (1 - h) + x[9] * h
    hinge = max(np.log(k / 12.), 0.) / np.log(200. / 12.)
    capacity = experts ** x[4] * k ** phi * nn ** (-alpha - x[10] * hinge)
    tokens = share[None, :] * d_total
    stored = total_parameters(n, experts) if n_total is None else np.full(n.shape, float(n_total))
    rate = x[15] * (stored / 1e8) ** x[16]
    effective = (saturate(tokens, UNIQUE[None, :], rate) if VARIANT["repetition"] else tokens) / 1e9
    data = experts ** x[5] * k ** psi * nn ** x[14] * effective ** (-beta)
    return coefficient.L_inf.to_numpy() + coefficient.A.to_numpy() * capacity + coefficient.B.to_numpy() * data


def reference(c0, experts, uniform=False):
    """Compute-optimal K=12 size at budget c0, its tokens and per-language losses."""
    mean = core_losses(SIZES, c0 / (6 * SIZES), experts, 12, shares(12, uniform)).mean(axis=1)
    n = SIZES[int(np.argmin(mean))]
    return n, c0 / (6 * n), core_losses(n, c0 / (6 * n), experts, 12, shares(12, uniform))[0]


def min_tokens(n, experts, k, share, target, lo=1e7, hi=1e16, steps=60):
    """Fewest total tokens per active size at which every language reaches its target (inf if never)."""
    n = np.atleast_1d(np.asarray(n, float))
    gap = lambda d: np.max(core_losses(n, d, experts, k, share) - target, axis=1)
    reachable, done = gap(np.full(n.shape, hi)) <= 0, gap(np.full(n.shape, lo)) <= 0
    a, b = np.full(n.shape, np.log(lo)), np.full(n.shape, np.log(hi))
    for _ in range(steps):                               # bisection in log tokens
        m = .5 * (a + b)
        above = gap(np.exp(m)) > 0
        a, b = np.where(above, m, a), np.where(above, b, m)
    return np.where(~reachable, np.inf, np.where(done, lo, np.exp(b)))


def preserve(c0, experts, k, uniform=False):
    n0, d0, target = reference(c0, experts, uniform)
    d = min_tokens(SIZES, experts, k, shares(k, uniform), target)
    i = int(np.argmin(6 * SIZES * d))
    return dict(C0=c0, E=experts, K=k, r=k / 12, uniform=uniform, multiplier=6 * SIZES[i] * d[i] / c0,
                N_ratio=SIZES[i] / n0, D_ratio=d[i] / d0, D_target=d[i], N_target=SIZES[i])


def iso_curve(c0, experts, k):
    n0, d0, target = reference(c0, experts)
    m = np.exp(np.linspace(np.log(.4), np.log(4.2), 90))
    d = min_tokens(n0 * m, experts, k, shares(k), target)
    ok = np.isfinite(d)
    return pd.DataFrame(dict(E=experts, K=k, model_multiplier=m[ok], token_multiplier=d[ok] / d0))


# ----------------------------------------------------------------------------- outputs

def validate():
    """The vectorized law equals the oracle, and the exact shares reproduce the measured K=12 and K=50 shares."""
    rng, error = np.random.default_rng(0), 0.
    for _ in range(50):
        n, d = float(np.exp(rng.uniform(*np.log((3e7, 5e9))))), float(np.exp(rng.uniform(*np.log((1e8, 1e13)))))
        e, k = int(rng.choice([1, 32])), int(rng.choice([12, *TARGETS]))
        rows = pd.DataFrame(dict(language=CORE, N_act=n, N_total=float(total_parameters(n, e)), E=float(e), K=float(k),
                                 D_t=shares(k) * d, U_t=UNIQUE))
        error = max(error, float(np.max(np.abs(laws.predict(rows) - core_losses(n, d, e, k, shares(k))[0]))))
    assert error < 1e-9, error
    for k in (12, 50):                                   # the trained sets
        exact = WEIGHT[CORE] / WEIGHT[language_set(k)].sum()
        assert np.max(np.abs(exact / sampling_shares().loc[k].reindex(CORE) - 1)) < 1e-3


def exponent(table, uniform, e):
    """Mean over budgets of the slope of log multiplier on log r."""
    rows = table[(table.uniform == uniform) & (table.E == e)]
    return np.mean([np.polyfit(np.log(g.r), np.log(g.multiplier), 1)[0] for _, g in rows.groupby("C0")])


def multiplier_table(table):
    def row(name, uniform, e):
        g = table[(table.uniform == uniform) & (table.E == e)].groupby("K").multiplier
        cells = [f"{g.min()[k]:.2f}--{g.max()[k]:.2f}" for k in TARGETS]
        return f"{name} & " + " & ".join(cells) + f" & {exponent(table, uniform, e):.2f} \\\\"
    atlas = "ATLAS rule (dense) & " + " & ".join(f"{(k / 12) ** .97:.2f}" for k in TARGETS) + r" & 0.97 \\"
    lines = [atlas, row(r"Ours, dense ($E=1$)", False, 1), row(r"Ours, MoE ($E=32$)", False, 32), r"\midrule",
             row("Ours, dense, uniform", True, 1), row("Ours, MoE, uniform", True, 32)]
    save_table("\n".join(lines) + "\n", "atlas_comparison_rows.tex")


def figure(table, curves):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.85), sharey=True)
        for ax, experts in zip(axes, (1, 32)):
            for k, color in COLORS.items():
                c = curves[(curves.E == experts) & (curves.K == k)]
                ax.plot(c.token_multiplier, c.model_multiplier, color=color, lw=1.6)
            best = table[(table.E == experts) & ~table.uniform & (table.C0 == FIGURE_BUDGET)].sort_values("K")
            ax.plot(best.D_ratio, best.N_ratio, ls="--", color="k", lw=1.2, zorder=4)
            ax.scatter(best.D_ratio, best.N_ratio, marker="X", s=60, color="k", zorder=5, edgecolors="white", linewidths=.5)
            for row in best.itertuples():
                ax.annotate(rf"($\times${row.D_ratio:.2f}, $\times${row.N_ratio:.2f})", (row.D_ratio, row.N_ratio),
                            xytext=(5, -11), textcoords="offset points", fontsize=6.5, zorder=6,
                            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=.85))
            ax.set(xlim=(1, 3.2), ylim=(.8, 2.2), title=rf"$E={experts}$",
                   xlabel=r"Token multiplier ($D'_{\mathrm{tot}}/D_{\mathrm{tot}}$)")
            ax.xaxis.set_major_locator(MultipleLocator(.5))
            ax.yaxis.set_major_locator(MultipleLocator(.5))
            ax.grid(alpha=.3, lw=.4, ls="--")
        axes[0].set_ylabel(r"Model multiplier ($N'/N$)")
        handles = [Line2D([], [], color=c, lw=1.6, label=rf"$K \rightarrow {k // 12} \cdot K$") for k, c in COLORS.items()]
        handles += [Line2D([], [], color="k", ls="--", label="compute-optimal frontier")]
        fig.legend(handles=handles, ncol=5, loc="lower center", frameon=False, fontsize=7.5, bbox_to_anchor=(.5, -.02))
        fig.tight_layout(rect=(0, .08, 1, 1))
        save_figure(fig, "ch6_stage1_preservation_isoloss.pdf")


def text_numbers(table, numbers):
    smooth = table[~table.uniform]
    r16 = smooth[smooth.K == 192].groupby("E").multiplier
    numbers.add("r=16: dense / 32 experts", f"{r16.min()[1]:.2f}-{r16.max()[1]:.2f} / {r16.min()[32]:.2f}-{r16.max()[32]:.2f}",
                "4.48-4.95 / 3.49-3.72")
    four = smooth[(smooth.K == 48) & (smooth.E == 1)]
    numbers.add("r=4 dense: token / model multiplier", f"{four.D_ratio.min():.2f}-{four.D_ratio.max():.2f} / "
                f"{four.N_ratio.min():.2f}-{four.N_ratio.max():.2f}", "1.93-1.98 / 1.33-1.37")
    wide = smooth.pivot_table(index=["C0", "K"], columns="E", values=["multiplier", "N_ratio"])
    numbers.add("32 experts need less compute and smaller models at every r",
                bool(((wide["multiplier"][32] < wide["multiplier"][1]) & (wide["N_ratio"][32] < wide["N_ratio"][1])).all()), "True")


def discussion_numbers(numbers):
    """Sixteenfold expansion: sampling factor, remaining factor and law variants."""
    k = TARGETS[-1]
    sampling = {False: 1 / shares(k).sum(), True: k / 12}
    numbers.add("Sampling factor: smoothed / uniform", f"{sampling[False]:.2f} / {sampling[True]:.0f}", "3.39 / 16")
    for name, variant in (("full law", {}), ("without size interactions", dict(interactions=False))):
        with law_variant(**variant):
            for e in (1, 32):
                factor = [preserve(c0, e, k)["multiplier"] / sampling[False] for c0 in BUDGETS]
                numbers.add(f"Remaining factor, {name}, E={e}", f"{min(factor):.2f}-{max(factor):.2f}",
                            {("full law", 1): "1.3-1.5", ("full law", 32): "1.03-1.10",
                             ("without size interactions", 1): "0.92 (ATLAS)", ("without size interactions", 32): "0.81"}[(name, e)])
            if name == "without size interactions":
                exponent = np.mean([np.polyfit(np.log(np.array(TARGETS) / 12),
                                               np.log([preserve(c0, 1, t, True)["multiplier"] for t in TARGETS]), 1)[0] for c0 in BUDGETS])
                numbers.add("Uniform, dense, without size interactions: exponent", exponent, "0.97")
    with law_variant(repetition=False):
        no_repetition = [preserve(c0, e, k)["multiplier"] for c0 in BUDGETS for e in (1, 32)]
    full = [preserve(c0, e, k)["multiplier"] for c0 in BUDGETS for e in (1, 32)]
    numbers.add("Without repetition: max. relative change of the multiplier", float(np.max(np.abs(np.array(no_repetition) / full - 1))), "< 0.1%")


def repetition_under_sampling(numbers):
    """Share of repeated tokens in the 192-language mixture at the dense token budgets."""
    unique = trained_losses().groupby("language").U_t.first()
    members = expanded_set(192)
    smoothed = WEIGHT[members] / WEIGHT[members].sum()
    for uniform in (True, False):
        p = pd.Series(1 / 192, index=members) if uniform else smoothed
        repeated = [float((p * preserve(c0, 1, 192, uniform)["D_target"] - unique[members]).clip(lower=0).sum()
                          / preserve(c0, 1, 192, uniform)["D_target"]) for c0 in BUDGETS]
        numbers.add(f"Repeated tokens, {'uniform' if uniform else 'smoothed'} sampling (%)",
                    f"{100 * min(repeated):.0f} to {100 * max(repeated):.0f}", "43 to 80" if uniform else "0 to 20")


def law_vs_measured(numbers):
    """The 190M model trained longer from each K=12 endpoint: tokens needed to restore every
    language, measured (smoothed curves) and predicted by the law with the trained sets' shares."""
    too_low = {50: [], 200: []}
    for e in (1, 32):
        base = RunCurves("B", e, 12, CORE)
        for tokens in base.tokens:
            reference = base.losses(tokens)[0]
            for k in too_low:
                target = RunCurves("B", e, k, CORE)
                needed, _ = invert_monotone(lambda d: np.max(target.losses(d)[0] - reference), 0., *target.tokens[[0, -1]])
                if needed is None:
                    continue
                law_target = core_losses(base.N_act, tokens, e, 12, shares(12))[0]
                law = min_tokens([base.N_act], e, k, trained_shares(k), law_target)[0]
                too_low[k].append(100 * (1 - law / needed))
    for k, values in too_low.items():
        numbers.add(f"Law vs measured, 12->{k}: compute too low (%)", f"{min(values):.0f} to {max(values):.0f}",
                    "-3 to 21" if k == 50 else "10 to 29 (up to 29)")


def main():
    numbers = Numbers("law_preservation")
    validate()
    table = pd.DataFrame([preserve(c0, e, k, u) for u in (False, True) for e in (1, 32) for c0 in BUDGETS for k in TARGETS])
    curves = pd.concat([iso_curve(FIGURE_BUDGET, e, k) for e in (1, 32) for k in TARGETS])
    multiplier_table(table)
    figure(table, curves)
    text_numbers(table, numbers)
    discussion_numbers(numbers)
    repetition_under_sampling(numbers)
    law_vs_measured(numbers)
    numbers.save()


if __name__ == "__main__":
    main()
