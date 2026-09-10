"""Three contribution figures and a bounded, fully sourced diagnostic atlas."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .common import primary_endpoint, read_json, sha256, write_json

BLUE, ORANGE, GRAY, INK = "#087E8B", "#D96C06", "#80868B", "#20252A"
MODEL_COLORS = {"M6-ND": BLUE, "M5-ND": "#6253A3", "J0-ND": GRAY, "M6": ORANGE,
                "M5-ND-tied": ORANGE, "M6-ND-tied": ORANGE}
TASK_LABELS = {"belebele_cloze": "Belebele", "global_mmlu_cloze": "Global MMLU",
               "okapi_hellaswag": "HellaSwag", "uhura_arc_easy": "ARC",
               "xcopa": "XCOPA", "xstorycloze": "XStoryCloze"}
TASK_COLORS = dict(zip(TASK_LABELS, [BLUE, "#6253A3", ORANGE, "#427A39", "#B04162", "#6B6B6B"]))
PRACTICAL_MARGIN = .001


def _expert_endpoint(frame):
    rows = primary_endpoint(frame)
    rows = rows[rows.E_low.eq(1) & rows.E_high.eq(32)].copy()
    if rows.empty or rows.duplicated(["K", "task", "language"]).any():
        raise ValueError("Missing or duplicate E1/E32 endpoint task-language pairs")
    return rows


def _expansion_endpoint(frame):
    rows = primary_endpoint(frame)
    rows = rows[rows.K_low.eq(50) & rows.K_high.eq(200)].copy()
    if rows.empty or rows.duplicated(["E", "task", "language"]).any():
        raise ValueError("Missing or duplicate K50/K200 endpoint task-language pairs")
    return rows


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#979797", "axes.linewidth": .6, "grid.color": "#E6E6E6",
        "grid.linewidth": .5, "axes.axisbelow": True, "pdf.fonttype": 42,
        "ps.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white"})


def _save(fig, directory, name):
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(directory / f"{name}.svg", bbox_inches="tight")
    fig.savefig(directory / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def figure_ablation(output, destination):
    table = pd.read_csv(output / "ablation/pressure_by_recipe.csv")
    table = table[table.fold.eq("K200_common_languages") & table.reference_K.eq(12)]
    # Equal ladder means; each recipe already equally weights its languages.
    points = table.groupby(["model", "E"])[["observed_pressure", "predicted_pressure"]].mean().reset_index()
    points.to_csv(destination / "fig1_pressure.csv", index=False)
    seed = pd.read_csv(output / "ablation/seed_metrics.csv")
    changes = []
    for fold in ("E32", "K200_common_languages"):
        for model in ("M5-ND", "M6-ND"):
            a = seed[seed.fold.eq(fold) & seed.model.eq(model+"-tied")].set_index("model_seed")
            b = seed[seed.fold.eq(fold) & seed.model.eq(model)].set_index("model_seed")
            for number in a.index:
                changes.append(dict(fold=fold, parent=model, seed=number, delta_rmse=float(a.loc[number, "rmse"]-b.loc[number, "rmse"])))
    delta = pd.DataFrame(changes)
    delta.to_csv(destination / "fig1_seed_changes.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.5), gridspec_kw={"width_ratios": [1, 1, 1.12]}, layout="constrained")
    for ax, model, label in zip(axes[:2], ("M5-ND", "M6-ND"),
                                ("a  No composition terms", "b  With composition terms")):
        base = points[points.model.eq(model)].sort_values("E")
        ax.plot(base.E, base.observed_pressure, "o-", c=INK, ms=3.5, lw=1.3, label="Observed")
        for name, color, marker, text in ((model, BLUE, "s", "Free coverage slopes"),
                                         (model+"-tied", ORANGE, "^", "Tied coverage slopes")):
            rows = points[points.model.eq(name)].sort_values("E")
            ax.plot(rows.E, rows.predicted_pressure, marker=marker, c=color, ms=3.3, lw=1.2, label=text)
        ax.set(xscale="log", xticks=[1, 4, 16, 32], xticklabels=[1, 4, 16, 32], xlabel="Experts E", title=label)
        ax.grid(axis="y")
    low = min(ax.get_ylim()[0] for ax in axes[:2]); high = max(ax.get_ylim()[1] for ax in axes[:2])
    for ax in axes[:2]:
        ax.set_ylim(low, high)
    axes[0].set_ylabel("K12 → K200 pressure (nats)")
    axes[1].legend(loc="best", frameon=False, fontsize=6.3)
    ax = axes[2]
    ax.axvspan(-1, 1, color="#ECEFF1", zorder=0)
    ax.axvline(0, c=GRAY, lw=.7)
    names = [(f, m) for f in ("E32", "K200_common_languages") for m in ("M5-ND", "M6-ND")]
    for i, (fold, model) in enumerate(names):
        subset = delta[delta.fold.eq(fold) & delta.parent.eq(model)]
        for row in subset.itertuples():
            ax.scatter(row.delta_rmse*1000, i + (-.09 if row.seed == 5678 else .09),
                       marker="o" if row.seed == 5678 else "^", s=26, c=BLUE)
    ax.set(yticks=range(4), yticklabels=["E32 · M5", "E32 · M6", "K200 · M5", "K200 · M6"],
           xlabel="Tied − free RMSE (millinats)", title="c  Two added training seeds")
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.legend(handles=[Line2D([], [], ls="none", marker=marker, c=BLUE, label=str(seed), markersize=4)
                       for marker, seed in (("o", 5678), ("^", 91011))], loc="lower right", frameon=False, fontsize=6)
    fig.suptitle("Does expert-dependent coverage add predictive value?", fontsize=10, y=1.04)
    _save(fig, destination, "fig1_coverage_ablation")


def figure_cost(output, destination):
    frame = pd.read_csv(output / "costs/comparable_cost_decisions.csv")
    rows = frame[frame.cohort.eq("common12") & frame.K.eq(200) & frame.cap.eq(4e8)
                 & frame.logical_budget.between(1, 6)].copy()
    rows.to_csv(destination / "fig2_comparable_cost.csv", index=False)
    endpoints = pd.read_csv(output / "costs/endpoint_costs.csv")
    marker = endpoints[endpoints.ladder.eq("A") & endpoints.E.eq(16) & endpoints.K.eq(200)]
    marker = marker[marker.D_total.eq(marker.D_total.max())].copy()
    if len(marker) != 1 or not np.isfinite(marker.logical_eflops.iloc[0]):
        raise ValueError("A/E16/K200 must have one finite terminal FLOP-cost marker")
    marker["label"] = "A/E16 horizon ends"
    marker.to_csv(destination / "fig2_horizon_marker.csv", index=False)
    horizon_end = float(marker.logical_eflops.iloc[0])
    fig, (ax, regret) = plt.subplots(1, 2, figsize=(7.25, 2.35), gridspec_kw={"width_ratios": [1, 1.4]}, layout="constrained")
    colors = {"A/E16": ORANGE, "B/E4": BLUE}
    lane = 0
    for method in ("linear_log", "pchip_log"):
        sub = rows[rows.method.eq(method)].sort_values("logical_budget")
        for column, near_column in (("flop_selected_recipe", "flop_near_tie_count"), ("gpu_selected_recipe", "gpu_near_tie_count")):
            for row in sub.itertuples():
                recipe = getattr(row, column)
                near = getattr(row, near_column, 1) > 1
                ax.scatter(row.logical_budget, lane, marker="o", s=38,
                           facecolor="white" if near else colors.get(recipe, GRAY),
                           edgecolor=colors.get(recipe, GRAY), linewidth=.9)
            lane += 1
        for _, group in sub.groupby(sub.flop_selected_recipe.ne(sub.flop_selected_recipe.shift()).cumsum()):
            regret.plot(group.logical_budget, group.gpu_cost_regret*1000,
                        c=BLUE if method == "linear_log" else GRAY, ls="-" if method == "linear_log" else "--",
                        lw=1.4, label="Linear-log" if method == "linear_log" else "PCHIP")
        good = sub.flop_support_complete & sub.gpu_support_complete
        regret.scatter(sub.logical_budget, sub.gpu_cost_regret*1000, s=13,
                       facecolor=np.where(good, BLUE if method == "linear_log" else GRAY, "white"),
                       edgecolor=BLUE if method == "linear_log" else GRAY, linewidth=.7)
    ax.set(yticks=range(4), yticklabels=["FLOPs · linear", "GPUh · linear", "FLOPs · PCHIP", "GPUh · PCHIP"],
           ylim=(3.5, -.7), title="a  Recipe choices", xlabel="FLOP-budget scenario (EFLOPs)")
    ax.set_xlim(1, 6)
    ax.legend(handles=[Line2D([], [], marker="o", c="none", markerfacecolor=color, markeredgecolor=color,
                              label=name, markersize=5) for name, color in colors.items()],
              loc="lower center", bbox_to_anchor=(.5, -.48), ncol=2, frameon=False)
    regret.axhspan(0, 10, color="#EEF1F3", zorder=0)
    regret.axhline(10, c=GRAY, lw=.65, ls=":")
    regret.set(xlim=(1, 6), ylim=(-1, 36), xlabel="FLOP-budget scenario (EFLOPs)",
               ylabel="Additional loss at equal GPU cost\n(millinats)", title="b  A FLOP choice can be cost-inefficient")
    regret.text(5.85, 5, "0.01-nat practical margin", ha="right", va="center", fontsize=6.7, c=GRAY)
    regret.axvline(horizon_end, c=GRAY, lw=.8, ls=":")
    regret.annotate("A/E16 horizon ends", xy=(horizon_end, .96), xycoords=("data", "axes fraction"),
                    xytext=(3, 0), textcoords="offset points", rotation=90, va="top", fontsize=6.5, c=GRAY)
    handles, labels = regret.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    regret.legend(unique.values(), unique.keys(), frameon=False, loc="upper right")
    fig.suptitle("Measured cost changes the allocation decision · K200, common 12, ≤0.4B stored", fontsize=9.5, y=1.08)
    _save(fig, destination, "fig2_measured_cost")


def figure_benchmark(output, destination):
    all_pairs = _expert_endpoint(pd.read_csv(output / "benchmarks/expert_contrasts.csv"))
    rows = all_pairs[all_pairs.K.eq(200) & all_pairs.nll_pair_valid].copy()
    rows[["ladder", "seed", "nominal_tokens", "K", "E_low", "E_high", "task", "language",
          "delta_nll", "delta_acc_norm_pp", "documents_low"]].to_csv(destination / "fig3_matched_task_languages.csv", index=False)
    centroids = rows.groupby("task").agg(delta_nll=("delta_nll", "mean"), delta_acc_norm_pp=("delta_acc_norm_pp", "mean"), n=("language", "size")).reset_index()
    centroids.to_csv(destination / "fig3_task_centroids.csv", index=False)
    expansion = primary_endpoint(pd.read_csv(output / "benchmarks/expansion_common_five_tasks.csv"))
    expansion = expansion[expansion.cohort.isin(("incumbent", "newcomer"))].copy()
    if expansion.duplicated(["E", "cohort"]).any():
        raise ValueError("Duplicate endpoint expansion composites")
    expansion.to_csv(destination / "fig3_expansion.csv", index=False)
    support = _expansion_endpoint(pd.read_csv(output / "benchmarks/expansion_contrasts.csv"))
    cohort_counts = support.groupby("cohort").corpus_language_low.nunique()
    cohort_counts.rename("corpus_languages").to_csv(destination / "fig3_expansion_support.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.8), gridspec_kw={"width_ratios": [1.2, 1]}, layout="constrained")
    ax = axes[0]
    for task, part in rows.groupby("task"):
        ax.scatter(-part.delta_nll, part.delta_acc_norm_pp, s=9, c=TASK_COLORS[task], alpha=.22, linewidths=0)
        center = centroids[centroids.task.eq(task)].iloc[0]
        ax.scatter(-center.delta_nll, center.delta_acc_norm_pp, s=38, c=TASK_COLORS[task], marker="D",
                   edgecolor="white", lw=.55, label=f"{TASK_LABELS[task]} (n={center.n})", zorder=3)
    ax.axhline(0, c=GRAY, lw=.7); ax.axvline(0, c=GRAY, lw=.7)
    ax.set(xlabel="NLL improvement: E1 − E32 (nats)", ylabel="Accuracy change: E32 − E1 (pp)",
           title="a  Loss improvement is not uniform task improvement")
    ax.legend(loc="upper left", fontsize=6.3, frameon=False, ncol=2, handletextpad=.3, columnspacing=.7)
    ax.text(.98, .03, f"{rows.delta_nll.lt(0).sum()}/{len(rows)} loss gains; "
            f"{rows.delta_acc_norm_pp.gt(0).sum()}/{len(rows)} accuracy gains", transform=ax.transAxes,
            ha="right", fontsize=6.7, bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8})
    ax = axes[1]
    for cohort, color, label in (("newcomer", BLUE, "Newcomers"), ("incumbent", ORANGE, "Incumbents")):
        group = expansion[expansion.cohort.eq(cohort)].sort_values("E")
        ax.plot(group.E, group.mean_delta_acc_norm_pp, "o-", c=color, ms=4, lw=1.4,
                label=f"{label} · {cohort_counts.loc[cohort]} languages")
    ax.axhline(0, c=GRAY, lw=.7)
    ax.set(xscale="log", xticks=[1, 4, 16, 32], xticklabels=[1, 4, 16, 32], xlabel="Experts E",
           ylabel="Accuracy change: K200 − K50 (pp)", title="b  Breadth gains have incumbent costs")
    ax.legend(loc="center left", bbox_to_anchor=(.02, .50), frameon=False, fontsize=6.7)
    ax.grid(axis="y")
    fig.suptitle("Endpoint task evidence · ladder D, nominal 32B tokens, seed 1234", fontsize=10, y=1.06)
    _save(fig, destination, "fig3_task_tradeoffs")


def _ablation_resolution_pages(output, destination, save):
    """Show local resolution of aggregate parity, without selecting new fits."""
    seed = pd.read_csv(output / "ablation/seed_horizon_rmse_changes.csv")
    seed["outside_aggregate_margin"] = seed.delta_rmse.abs().gt(PRACTICAL_MARGIN)
    seed.to_csv(destination / "atlas_tied_seed_horizon_changes.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.2), sharex=True, sharey=True, layout="constrained")
    for row, fold in enumerate(("E32", "K200_common_languages")):
        for ax, parent in zip(axes[row], ("M5-ND", "M6-ND")):
            panel = seed[seed.fold.eq(fold) & seed.parent_model.eq(parent)]
            ax.axhspan(-1, 1, color="#ECEFF1", zorder=0)
            ax.axhline(0, c=GRAY, lw=.7)
            for number, group in panel.groupby("model_seed"):
                group = group.sort_values("nominal_tokens")
                ax.plot(group.nominal_tokens/1e9, group.delta_rmse*1000,
                        marker="o" if number == 5678 else "^", ls="-" if number == 5678 else "--",
                        c=MODEL_COLORS[parent], ms=3.5, lw=1.1, label=f"Seed {number}")
            ax.set(xscale="log", title=f"{'E32' if fold == 'E32' else 'K200'} · {parent}",
                   xlabel="Nominal training tokens (B)", ylabel="Tied − free RMSE (millinats)",
                   ylim=(min(-1.1, seed.delta_rmse.min()*1000-.1), max(1.1, seed.delta_rmse.max()*1000+.1)))
            ax.grid(axis="x")
    axes[0, -1].legend(frameon=False, fontsize=6.5)
    save(fig, f"Added-seed horizon resolution: ladder B; all {len(seed)} comparisons, shaded ±1 millinat")

    horizon = pd.read_csv(output / "ablation/horizon_rmse_changes.csv")
    terminal = pd.read_csv(output / "ablation/tail_rmse_changes.csv")
    for name, table in (("horizon", horizon), ("terminal", terminal)):
        table["outside_aggregate_margin"] = table.delta_rmse.abs().gt(PRACTICAL_MARGIN)
        table.to_csv(destination / f"atlas_primary_{name}_changes.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 7), gridspec_kw={"width_ratios": [.9, 1.15]}, layout="constrained")
    exception_panels = []
    for ax, table, name, keys in (
        (axes[0], horizon, "Horizon", ["fold", "ladder", "D_total"]),
        (axes[1], terminal, "Terminal recipe", ["fold", "ladder", "E", "K", "D_total"]),
    ):
        contexts = table.loc[table.outside_aggregate_margin, keys].drop_duplicates().sort_values(keys)
        contexts = contexts.assign(position=np.arange(len(contexts)))
        shown = table.merge(contexts, on=keys, how="inner", validate="many_to_one")
        exception_panels.append(shown.assign(granularity=name))
        ax.axvspan(-1, 1, color="#ECEFF1", zorder=0)
        ax.axvline(0, c=GRAY, lw=.7)
        for parent, group in shown.groupby("parent_model"):
            ax.scatter(group.delta_rmse*1000, group.position + (-.12 if parent == "M5-ND" else .12),
                       c=MODEL_COLORS[parent], marker="s" if parent == "M5-ND" else "o", s=23, label=parent)
        labels = []
        fold_names = {"E32": "E32", "K200_common_languages": "K200", "largest_N_act": "Size"}
        for row in contexts.itertuples():
            recipe = row.ladder if name == "Horizon" else f"{row.ladder}/E{row.E}/K{row.K}"
            labels.append(f"{fold_names[row.fold]} · {recipe} · {row.D_total/1e9:.2g}B")
        ax.set(yticks=range(len(contexts)), yticklabels=labels, ylim=(max(len(contexts)-.5, .5), -.7),
               xlabel="Tied − free RMSE (millinats)",
               title=f"{name}: {table.outside_aggregate_margin.sum()}/{len(table)} beyond ±1")
        ax.grid(axis="x")
        if contexts.empty:
            ax.text(.5, .5, "No local exceptions", transform=ax.transAxes, ha="center")
    axes[-1].legend(frameon=False, loc="lower right", fontsize=6.5)
    pd.concat(exception_panels, ignore_index=True).to_csv(destination / "atlas_local_parity_exceptions.csv", index=False)
    save(fig, "Aggregate parity is not pointwise parity: all exception contexts; negative = tied improves")

    tails = pd.read_csv(output / "ablation/tail_metrics.csv")
    tails = tails[tails.fold.eq("largest_N_act") & tails.ladder.eq("D")].copy()
    if tails.D_total.nunique() != 1:
        raise ValueError("Largest-size terminal heatmaps must share one realized-token endpoint")
    tails.to_csv(destination / "atlas_largest_size_terminal_errors.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.2), layout="constrained")
    maximum = float(tails.rmse.max())
    models = ("M5-ND", "M5-ND-tied", "M6-ND", "M6-ND-tied")
    for ax, model in zip(axes.flat, models):
        rows = tails[tails.model.eq(model)]
        grid = rows.pivot(index="E", columns="K", values="rmse").reindex(index=[1, 4, 16, 32], columns=[1, 12, 50, 200])
        if len(rows) != 16 or grid.isna().any().any():
            raise ValueError(f"{model} must retain all 16 terminal E×K recipes")
        picture = ax.imshow(grid, vmin=0, vmax=maximum, cmap="YlOrRd", aspect="auto")
        for (i, j), value in np.ndenumerate(grid.to_numpy()):
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8,
                    c="white" if value > maximum*.6 else INK)
        ax.set(xticks=range(4), xticklabels=grid.columns, yticks=range(4), yticklabels=grid.index,
               xlabel="Training breadth K", ylabel="Experts E", title=model)
    fig.colorbar(picture, ax=axes, label="Terminal heldout RMSE (nats)", shrink=.87, pad=.025)
    save(fig, f"All 16 largest-size terminal recipes per law: D, {tails.D_total.iloc[0]/1e9:.4f}B realized tokens")


def atlas(output, destination):
    """Every fixed fold/cohort and every exclusion family gets a diagnostic page."""
    pages = []
    pdf = PdfPages(destination / "diagnostic_atlas.pdf")
    def save(fig, title):
        fig.suptitle(title, fontsize=11)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        pages.append(title)
    # No checkpoint-level independence or fabricated uncertainty bars.
    frozen = pd.read_csv(output / "frozen/seed_horizon_metrics.csv")
    for fold in ("E32", "K200_common_languages"):
        fig, axes = plt.subplots(1, 3, figsize=(9.5, 3), sharey=True, layout="constrained")
        for ax, seed in zip(axes, (1234, 5678, 91011)):
            sub = frozen[frozen.fold.eq(fold) & frozen.model_seed.eq(seed) & frozen.weighting.eq("trajectory")]
            for model, group in sub.groupby("model"):
                group = group.sort_values("nominal_tokens")
                ax.plot(group.nominal_tokens/1e9, group.rmse, "o-", ms=3, lw=1, c=MODEL_COLORS[model], label=model)
            ax.set(xscale="log", xlabel="Nominal training tokens (B)", title=f"Seed {seed}", ylabel="RMSE (nats)")
            ax.grid(axis="y")
        axes[-1].legend(frameon=False)
        save(fig, f"Frozen models: {fold}; same B-ladder support in each seed")
    baseline = pd.read_csv(output / "frozen/baseline_cohort_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), layout="constrained")
    for ax, cohort in zip(axes, ("common12", "added38")):
        group = baseline[baseline.cohort.eq(cohort)].sort_values("rmse")
        ax.barh(group.model, group.rmse, color=[BLUE if n == "M6-ND" else GRAY for n in group.model])
        ax.set(xlabel="Heldout K200 RMSE (nats)", title=cohort)
    save(fig, "Baseline fairness: K slopes are amplitude-confounded for the additional 38 languages")
    if (output / "ablation/metrics.csv").exists():
        metrics = pd.read_csv(output / "ablation/metrics.csv")
        fig, axes = plt.subplots(1, 3, figsize=(9.5, 3), layout="constrained")
        for ax, fold in zip(axes, ("largest_N_act", "E32", "K200_common_languages")):
            group = metrics[metrics.fold.eq(fold) & metrics.weighting.eq("trajectory")].sort_values("model")
            ax.barh(group.model, group.rmse, color=[ORANGE if n.endswith("tied") else BLUE for n in group.model])
            ax.set(title=fold, xlabel="RMSE (nats)")
        save(fig, "Exact 2×2 coverage-slope ablation: all original heldout folds")
        horizon = pd.read_csv(output / "ablation/horizon_metrics.csv")
        for fold in ("largest_N_act", "E32", "K200_common_languages"):
            available = sorted(horizon.loc[horizon.fold.eq(fold), "ladder"].unique())
            fig, axes = plt.subplots(1, len(available), figsize=(9.5, 3), squeeze=False, layout="constrained")
            for ax, ladder in zip(axes.flat, available):
                for model, group in horizon[horizon.fold.eq(fold) & horizon.ladder.eq(ladder)].groupby("model"):
                    group = group.sort_values("D_total")
                    ax.plot(group.D_total/1e9, group.rmse, marker="o", ms=2.5, lw=1,
                            c=BLUE if model.startswith("M6") else "#6253A3", ls="--" if model.endswith("tied") else "-", label=model)
                ax.set(xscale="log", title=ladder, xlabel="Realized tokens (B)", ylabel="RMSE (nats)")
            axes.flat[-1].legend(frameon=False, fontsize=6)
            save(fig, f"Ablation duration failures: {fold}; dashed=tied, solid=free")
        _ablation_resolution_pages(output, destination, save)
        table = pd.read_csv(output / "ablation/pressure_by_recipe.csv")
        fig, axes = plt.subplots(2, 3, figsize=(9.5, 5), layout="constrained")
        for i, reference in enumerate((12, 50)):
            for ax, fold in zip(axes[i], ("largest_N_act", "E32", "K200_common_languages")):
                sub = table[table.reference_K.eq(reference) & table.fold.eq(fold)]
                for model, group in sub.groupby("model"):
                    group = group.groupby("E")[["observed_pressure", "predicted_pressure"]].mean()
                    ax.plot(group.index, group.predicted_pressure, marker="o", ms=3,
                            c=BLUE if model.startswith("M6") else "#6253A3", ls="--" if model.endswith("tied") else "-", label=model)
                truth = sub.groupby("E").observed_pressure.mean()
                ax.plot(truth.index, truth, "o-", ms=3, c=INK, label="Observed")
                ax.set(xscale="log", xticks=[1, 4, 16, 32], xticklabels=[1, 4, 16, 32],
                       title=f"{fold}\nK{reference} → 200", ylabel="Matched-exposure pressure")
        axes[0, -1].legend(frameon=False, fontsize=6)
        save(fig, "Common-language pressure in every fold; equal ladder means")
        policies = pd.read_csv(output / "ablation/policy_metrics.csv")
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3), layout="constrained")
        for ax, cohort in zip(axes, ("common12", "incumbent50")):
            for model, group in policies[policies.cohort.eq(cohort)].groupby("model"):
                group = group[group.reference.eq("linear_log")].sort_values("cap")
                ax.plot(group.cap/1e9, group.mean_regret*1000, marker="o", ms=3,
                        c=BLUE if model.startswith("M6") else "#6253A3", ls="--" if model.endswith("tied") else "-", label=model)
            ax.set(title=cohort, xlabel="Stored parameter cap (B)", ylabel="Mean regret (millinats)")
        axes[-1].legend(frameon=False, fontsize=6)
        save(fig, "Ablation policy risk on the original exact-budget policy domain")
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 4.8), layout="constrained")
    for task, ax in enumerate(axes.flat):
        attempts = [read_json(path)["result"] for path in sorted((output / "ablation/attempts").glob(f"{task}-*.json"))]
        good = [(i, a["objective"]) for i, a in enumerate(attempts) if a["success"]]
        if good:
            x, y = np.asarray(good).T
            ax.scatter(x+1, (y-min(y))*1e9, s=10, c=BLUE)
        failed = [i+1 for i, a in enumerate(attempts) if not a["success"]]
        ax.scatter(failed, np.zeros(len(failed)), marker="x", s=10, c=ORANGE)
        ax.set(title=f"Cell {task}: {len(good)} success / {len(attempts)} starts", xlabel="Fixed start order", ylabel="Objective above best × 1e9")
    save(fig, "Optimizer transparency: failures retained, no outcome-driven retries")
    cost = pd.read_csv(output / "costs/comparable_cost_decisions.csv")
    for cohort in ("common12", "incumbent50"):
        levels = sorted(cost.loc[cost.cohort.eq(cohort), "K"].unique())
        for k in levels:
            fig, axes = plt.subplots(1, 3, figsize=(9.5, 3), sharey=True, layout="constrained")
            for ax, cap in zip(axes, (.4e9, .7e9, 2.2e9)):
                sub = cost[cost.cohort.eq(cohort) & cost.K.eq(k) & cost.cap.eq(cap)]
                for method, group in sub.groupby("method"):
                    for _, block in group.groupby(group.flop_selected_recipe.ne(group.flop_selected_recipe.shift()).cumsum()):
                        ax.plot(block.logical_budget, block.gpu_cost_regret*1000, c=BLUE if method == "linear_log" else GRAY,
                                ls="-" if method == "linear_log" else "--", lw=1)
                    full = group.flop_support_complete & group.gpu_support_complete
                    ax.scatter(group.logical_budget, group.gpu_cost_regret*1000, s=7,
                               facecolor=np.where(full, BLUE if method == "linear_log" else GRAY, "white"), edgecolor=GRAY, lw=.3)
                ax.axhline(10, c=GRAY, ls=":", lw=.6)
                ax.set(xscale="log", title=f"≤{cap/1e9:g}B stored", xlabel="FLOP scenario (EFLOPs)", ylabel="Equal-GPU-cost regret (millinats)")
            save(fig, f"Full cost support: {cohort}, K{k}; open points = incomplete support, not extrapolation")
    protection = pd.read_csv(output / "costs/protection_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
    for method, group in protection.groupby("method"):
        color = BLUE if method == "linear_log" else GRAY
        axes[0].plot(group.productive_gpu_hour_ratio, group.protected_count, c=color, label=method)
        axes[1].plot(group.productive_gpu_hour_ratio, group.mean_loss_change, c=color, label=f"Mean · {method}")
        axes[1].plot(group.productive_gpu_hour_ratio, group.worst_loss_change, c=color, ls="--", label=f"Worst · {method}")
    axes[0].set(ylabel="Protected incumbents / 50", xlabel="Attributed GPU-hour multiplier")
    axes[1].set(ylabel="K200 − K50 loss (nats)", xlabel="Attributed GPU-hour multiplier")
    axes[1].axhline(0, c=INK, lw=.6); axes[1].legend(frameon=False, fontsize=6)
    save(fig, "Fixed B/E32 incumbent protection; feasible examples, not global optima")
    benchmark = _expert_endpoint(pd.read_csv(output / "benchmarks/expert_contrasts.csv"))
    benchmark[benchmark.K.isin((12, 50, 200)) & benchmark.nll_pair_valid][
        ["ladder", "seed", "nominal_tokens", "K", "E_low", "E_high", "task", "language",
         "delta_nll", "delta_acc_norm_pp", "documents_low"]
    ].to_csv(destination / "atlas_matched_endpoint_task_languages.csv", index=False)
    for k in (12, 50, 200):
        fig, axes = plt.subplots(2, 3, figsize=(9.5, 5), layout="constrained")
        for ax, task in zip(axes.flat, TASK_LABELS):
            rows = benchmark[benchmark.K.eq(k) & benchmark.task.eq(task) & benchmark.nll_pair_valid]
            ax.scatter(-rows.delta_nll, rows.delta_acc_norm_pp, s=12, c=TASK_COLORS[task], alpha=.65)
            ax.axhline(0, c=GRAY, lw=.6); ax.axvline(0, c=GRAY, lw=.6)
            ax.set(title=f"{TASK_LABELS[task]} · n={len(rows)}", xlabel="NLL improvement (nats)", ylabel="Accuracy change (pp)")
        save(fig, f"D / nominal 32B / seed 1234: E32−E1 task contrasts, K{k}; matched NLL only")
    expansion_all = primary_endpoint(pd.read_csv(output / "benchmarks/expansion_task_summary.csv"))
    if expansion_all.duplicated(["E", "task", "cohort"]).any():
        raise ValueError("Duplicate endpoint expansion task summaries")
    expansion = expansion_all[expansion_all.cohort.isin(("incumbent", "newcomer"))].copy()
    expansion.to_csv(destination / "atlas_expansion_task_summary.csv", index=False)
    expansion_all[expansion_all.cohort.eq("excluded")].to_csv(destination / "atlas_expansion_excluded_summary.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5), layout="constrained")
    for ax, task in zip(axes.flat, TASK_LABELS):
        for cohort, group in expansion[expansion.task.eq(task)].groupby("cohort"):
            group = group.sort_values("E")
            ax.plot(group.E, group.mean_delta_acc_norm_pp, "o-", ms=3, label=cohort,
                    c=BLUE if cohort == "newcomer" else ORANGE)
        ax.axhline(0, c=GRAY, lw=.6)
        ax.set(xscale="log", xticks=[1, 4, 16, 32], xticklabels=[1, 4, 16, 32],
               title=TASK_LABELS[task], xlabel="Experts E", ylabel="K200 − K50 accuracy (pp)")
    axes[0, -1].legend(frameon=False, fontsize=6)
    save(fig, "D / nominal 32B / seed 1234: expansion by task; excluded populations are not plotted")
    expansion_pairs = _expansion_endpoint(pd.read_csv(output / "benchmarks/expansion_contrasts.csv"))
    support = expansion_pairs[["task", "language", "corpus_language_low", "cohort"]].drop_duplicates()
    if support.duplicated(["task", "language"]).any():
        raise ValueError("Expansion cohort membership changes across endpoint expert levels")
    support.to_csv(destination / "atlas_expansion_language_support.csv", index=False)
    counts = support.groupby(["task", "cohort"]).size().unstack(fill_value=0).reindex(
        index=list(TASK_LABELS), columns=["incumbent", "newcomer", "excluded"], fill_value=0)
    unmapped = support[support.cohort.eq("excluded") & support.corpus_language_low.isna()].groupby("task").size()
    counts["unmapped_excluded"] = unmapped.reindex(counts.index, fill_value=0)
    counts.to_csv(destination / "atlas_expansion_support_counts.csv")
    fig, ax = plt.subplots(figsize=(8.5, 3.9), layout="constrained")
    ax.axis("off")
    labels = [[TASK_LABELS[task], *[str(int(value)) for value in row]] for task, row in counts.iterrows()]
    table = ax.table(cellText=labels, colLabels=["Task", "Incumbent", "Newcomer", "Excluded", "Unmapped*"],
                     cellLoc="center", colWidths=[.32, .17, .17, .17, .17], bbox=[0, .35, 1, .6])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#DDDDDD")
        cell.set_linewidth(.5)
        if row == 0:
            cell.set_facecolor("#ECEFF1")
        if column == 0:
            cell.set_text_props(ha="left")
    ax.text(0, .27, "Counts are unique task-language populations, not independent model replications.\n"
            "Excluded languages do not enter the expansion curves or the five-task composite.\n"
            "Global MMLU has no newcomer population and is outside that composite.\n"
            "* Unmapped is part of excluded; exact language identities are retained in the exported support table.",
            va="top", fontsize=8, linespacing=1.5)
    save(fig, "Expansion support and exclusions: D / nominal 32B / seed 1234")
    support = pd.read_csv(output / "secondary/repetition_support.csv")
    slopes = pd.read_csv(output / "secondary/repetition_slopes.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), layout="constrained")
    counts = support.groupby(["K", "ladder"]).eligible.sum().unstack(fill_value=0)
    counts.to_csv(destination / "atlas_repetition_eligibility.csv")
    counts.plot.bar(ax=axes[0], color=["#C6C9CE", BLUE, ORANGE, "#6253A3"])
    axes[0].set(ylabel="Eligible language-trajectories", xlabel="Training K")
    for e, rows in slopes.groupby("E"):
        axes[1].scatter(rows.pre_slope_nats_per_doubling, rows.post_slope_nats_per_doubling, s=13, label=f"E{e}", alpha=.6)
    axes[1].axline((0, 0), slope=1, c=GRAY, lw=.7, ls=":")
    axes[1].set(xlabel="Pre-pass loss slope", ylabel="Post-pass loss slope")
    axes[1].legend(frameon=False, fontsize=6)
    save(fig, "Repetition support is narrow: ≥2 readouts each side of one exact-supply pass; descriptive only")
    transfer = pd.read_csv(output / "secondary/english_only_transfer_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3), layout="constrained")
    for role, ax in zip(("trained", "zero_shot"), axes):
        for ladder, rows in transfer[transfer.metric_role.eq(role)].groupby("ladder"):
            ax.plot(rows.actual_tokens/1e9, rows.mean_delta, "o-", ms=3, lw=1, label=ladder)
        ax.axhline(0, c=GRAY, lw=.7)
        ax.set(xscale="log", xlabel="Realized training tokens (B)", ylabel="E32 − E1 adjusted loss (nats)", title=role)
        ax.legend(frameon=False, fontsize=6)
    save(fig, "English-only training: English and 199 zero-shot languages remain separate populations")
    fig, ax = plt.subplots(figsize=(9.5, 5.5), layout="constrained")
    ax.axis("off")
    notes = [
        "INDEPENDENCE: 64 primary trajectories; 400 dependent readouts. Added seeds: 18 trajectories / two seeds.",
        "FROZEN SEEDS: only ladder B, E1/16/32, K1/12/200, through 16B. No largest-size or 32B seed test.",
        "NUMERICS: six fixed restricted cells, 49 starts each, three projected and one joint audit; failed starts retained.",
        "BASELINES: constant within-language K confounds local breadth exponents with language-specific amplitudes.",
        "COST: attributed productive H100 GPU-hours, not independently timed standalone training or inference cost.",
        "HORIZONS: supported endpoints can underspend; unmeasured continuations are not extrapolated or ranked.",
        "BENCHMARKS: only D/32B endpoint bundle recovered; no longitudinal/seed task confirmation or paired gold labels.",
        "POPULATIONS: 43 incumbent / 58 newcomer benchmark languages; no K50 newcomer NLL; MMLU separate.",
        "REPETITION: 74 languages have exact supply; 126 are censored. Before/after learning is confounded with time.",
        "ROUTING: defective padding telemetry is excluded; no causal expert-specialization claim.",
        "LITERATURE REPLAY: previous strict receipt differs at roundoff; do not relabel it as byte-exact verification.",
        "CLAIMS: post-inspection development and descriptive comparisons; no population CIs or equivalence claims.",
    ]
    ax.text(0, .95, "\n\n".join(notes), va="top", fontsize=8)
    save(fig, "Exclusions, failures and evidence boundaries")
    pdf.close()
    write_json(destination / "atlas_index.json", {"pages": [{"page": i+1, "title": title} for i, title in enumerate(pages)]})
    return len(pages)


def run(repo: Path, output: Path):
    style()
    destination = output / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    figure_ablation(output, destination)
    figure_cost(output, destination)
    figure_benchmark(output, destination)
    pages = atlas(output, destination)
    receipt = {"main_figures": 3, "atlas_pages": pages, "format": "vector PDF and SVG; PNG previews",
               "plotted_data": [p.name for p in sorted(destination.glob("*.csv"))],
               "file_sha256": {p.name: sha256(p) for p in sorted(destination.iterdir()) if p.is_file() and p.name != "manifest.json"}}
    write_json(destination / "manifest.json", receipt)
    return receipt
