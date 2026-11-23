"""Stage 1 benchmark figures: category means against compute (capacity at K=200, language coverage
on the K=12 languages) and one panel per benchmark for each. Blue lines mark random guessing.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.downstream.figures
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from result_analysis.multilingual_moe.data import stage1
from result_analysis.multilingual_moe.downstream.scores import CATEGORIES, NAMES, TEXT, benchmark_means, validation_means
from result_analysis.multilingual_moe.plotting import save_figure

STYLE = {"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
         "axes.unicode_minus": False, "font.size": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
SIZE_STYLE = {"A": ("93M / 8B tok.", (0.117, 0.048, 0.272), "o"), "B": ("190M / 16B tok.", (0.547, 0.137, 0.414), "s"),
              "C": ("349M / 32B tok.", (0.886, 0.343, 0.203), "^"), "D": ("590M / 32B tok.", (0.988, 0.683, 0.072), "D")}
K_STYLE = {12: ((0.17, 0.042, 0.341), "o"), 50: ((0.764, 0.233, 0.311), "s"), 200: ((0.985, 0.608, 0.024), "D")}
GRAY, GRID, GUESS = (.45, .45, .45), (.69, .69, .69), (0.122, 0.467, 0.706)
DASH = (0, (2.5, 1.5))                 # short dashes so E=1 reads as dashed next to its marker
MARGIN = .025


def final_compute():
    grid = stage1("main_grid").groupby("ladder").agg(N=("N_act", "first"), D=("nominal_tokens", "max"))
    return (6 * grid.N * grid.D).to_dict()


COMPUTE = final_compute()


def random_guessing(ax, part):
    ax.axhline(part.groupby("benchmark").guess.mean().mean(), color=GUESS, lw=1, alpha=.8, zorder=0)


def finish(ax, title, margin=None):
    ax.set_title(title, loc="left", fontsize=8.3)
    ax.set_xscale("log")
    ax.grid(axis="y", color=GRID, alpha=.35, lw=.4)
    if margin is not None:
        ax.margins(y=margin)


def capacity_panel(ax, part, large=True):
    """Dense (open) and 32-expert (filled) models of each size at K=200."""
    values = part[part.K == 200].groupby(["ladder", "E"]).value.mean().unstack("E")
    x = [COMPUTE[l] for l in values.index]
    ax.plot(x, values[1], color=GRAY, lw=1.2 if large else 1, ls="--", zorder=1)
    ax.plot(x, values[32], color=GRAY, lw=1.2 if large else 1, zorder=1)
    for ladder in values.index:
        _, color, marker = SIZE_STYLE[ladder]
        ax.vlines(COMPUTE[ladder], *sorted(values.loc[ladder, [1, 32]]), color=color, lw=5 if large else 4, alpha=.22, zorder=0)
        ax.plot(COMPUTE[ladder], values.loc[ladder, 1], marker=marker, ms=6 if large else 4.5, mfc="white", mec=color, mew=1.2, zorder=3)
        ax.plot(COMPUTE[ladder], values.loc[ladder, 32], marker=marker, ms=4 if large else 3.5, color=color, zorder=3)


def coverage_panel(ax, part, large=True):
    """Dense (dashed) and 32-expert (solid) models for K=12, 50 and 200."""
    values = part[part.K.isin(list(K_STYLE))].groupby(["K", "E", "ladder"]).value.mean()
    lw = 1.6 if large else 1.1
    for k, (color, marker) in K_STYLE.items():
        for experts in (1, 32):
            series = values.loc[(k, experts)]
            x = [COMPUTE[l] for l in series.index]
            if experts == 1:
                ax.plot(x, series.values, color=color, lw=lw, ls="--", marker=marker, ms=6 if large else 4.5,
                        mfc="white", mec=color, mew=1.2, zorder=2)
            else:
                ax.plot(x, series.values, color=color, lw=lw, marker=marker, ms=4 if large else 3.5, zorder=3)


def legend_handles(kind, size=4):
    if kind == "capacity":
        handles = [Line2D([], [], color=c, marker=m, lw=0, ms=size + 1, label=l) for l, c, m in SIZE_STYLE.values()]
    else:
        handles = [Line2D([], [], color=c, marker=m, ms=size, lw=1.6, label=rf"$K={k}$") for k, (c, m) in K_STYLE.items()]
    return handles + [Line2D([], [], color=GRAY, ls=DASH, marker="o", ms=size, mfc="white", label=r"$E=1$"),
                      Line2D([], [], color=GRAY, marker="o", ms=size, label=r"$E=32$"),
                      Line2D([], [], color=GUESS, lw=1, label="random guessing")]


def category_figure(kind, panels, name, ylabel):
    means = benchmark_means(kind == "coverage")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.85))
        for ax, (title, key) in zip(axes.flat, panels):
            part = validation_means() if key is None else means[means.benchmark.isin(CATEGORIES[key])]
            (capacity_panel if kind == "capacity" else coverage_panel)(ax, part)
            if key not in (None, "text"):
                random_guessing(ax, part)
            finish(ax, title, MARGIN)
        fig.legend(handles=legend_handles(kind), ncol=7, loc="upper center", frameon=False, fontsize=6.6 if kind == "capacity" else 7,
                   bbox_to_anchor=(.5, 1.0), handlelength=2.6, handletextpad=.4, columnspacing=.9)
        fig.supxlabel(r"Training compute $F \approx 6ND$ (FLOPs)", fontsize=8.5, y=.01)
        fig.supylabel(ylabel, fontsize=8.5, x=.005)
        fig.tight_layout(rect=(.01, .02, 1, .95), h_pad=1.2, w_pad=1)
        save_figure(fig, name)


def benchmark_page(kind, name, k_count):
    """One panel per benchmark (number of evaluated languages in brackets) plus a legend cell."""
    means = benchmark_means(kind == "coverage")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(5, 3, figsize=(5.69, 7.39))
        for ax, benchmark in zip(axes.flat, NAMES):
            part = means[means.benchmark == benchmark]
            (capacity_panel if kind == "capacity" else coverage_panel)(ax, part, large=False)
            if benchmark not in TEXT:
                random_guessing(ax, part)
            finish(ax, f"{NAMES[benchmark]} ({int(part[part.K == k_count].languages.max())})")
        axes.flat[-1].axis("off")
        axes.flat[-1].legend(handles=legend_handles(kind, 3.5), loc="center", frameon=False, fontsize=7, handlelength=2.8)
        fig.supxlabel(r"Training compute $F \approx 6ND$ (FLOPs)", fontsize=8.5, y=.005)
        fig.supylabel("Accuracy (%); text modeling: bits per byte (lower is better)", fontsize=8.5, x=.005)
        fig.tight_layout(rect=(.01, .01, 1, 1), h_pad=.9, w_pad=.8)
        save_figure(fig, name)


def main():
    category_figure("capacity", [("Reading comprehension (%)", "reading"), ("Knowledge and science QA (%)", "knowledge"),
                                 ("Commonsense reasoning (%)", "commonsense"), ("Grammar and semantics (%)", "grammar"),
                                 ("Text classification (%)", "classification"), ("Text modeling (BPB)", "text")],
                    "ch6_stage1_benchmark_compute_K200.pdf", "Accuracy (%); text modeling: bits per byte")
    category_figure("coverage", [("Validation loss", None), ("Text modeling (BPB)", "text"), ("Grammar and semantics (%)", "grammar"),
                                 ("Knowledge and science QA (%)", "knowledge"), ("Commonsense reasoning (%)", "commonsense"),
                                 ("Reading comprehension (%)", "reading")],
                    "ch6_stage1_benchmark_coverage_compute.pdf", r"Score on the $K=12$ languages")
    benchmark_page("capacity", "appendix_stage1_benchmark_compute_per_benchmark_page.pdf", 200)
    benchmark_page("coverage", "appendix_stage1_benchmark_coverage_per_benchmark_page.pdf", 12)


if __name__ == "__main__":
    main()
