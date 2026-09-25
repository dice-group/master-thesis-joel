"""Post-hoc Result 1/3 review diagnostics; never changes manuscript evidence.

Run with PYTHONPATH=src:. python -m
result_analysis.language_preservation.coverage_cost.
All outputs go to the ignored outputs/breadth_cost_review_20260905 directory.
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from result_analysis.evidence import sha256 as sha256_file
from result_analysis.capacity_response.tables import (
    load_primary, matched_pressure,
    validate_primary_support,
)
from result_analysis.compute_allocation.matched_compute import (
    allocation_contrasts, interpolate_fixed_compute, select_allocation_pairs,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "outputs/breadth_cost_review_20260905"
COLORS = {1: "#39316b", 4: "#337e9c", 16: "#db8c25", 32: "#c34d53"}


def save_figure(fig, name):
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = load_primary(ROOT)
    points = matched_pressure(frame)
    validate_primary_support(points)
    refs = {
        key: group.sort_values("D_t")
        for key, group in frame.loc[frame.K.eq(12)].groupby(["ladder", "E", "language"])
    }
    records = []
    for row in points.itertuples(index=False):
        ref = refs[row.ladder, row.E, row.language]
        # Same-total-token comparator is observed, not interpolated.
        same_budget = ref.loc[ref.D_total.eq(row.D_total)]
        if len(same_budget) != 1:
            raise ValueError("missing exact same-budget comparator")
        baseline = float(same_budget.iloc[0].adjusted_loss)
        matched_total = float(np.exp(np.interp(
            np.log(row.D_t), np.log(ref.D_t), np.log(ref.D_total),
        )))
        record = row._asdict()
        record.update(
            fixed_budget=row.target_loss - baseline,
            reference_exposure_component=row.reference_loss - baseline,
            matched_reference_total=matched_total,
            total_token_ratio=row.D_total / matched_total,
        )
        records.append(record)
    decomposition = pd.DataFrame(records)
    if not np.allclose(decomposition.fixed_budget,
                       decomposition.pressure + decomposition.reference_exposure_component,
                       atol=2e-12, rtol=0):
        raise ValueError("decomposition does not close")
    measures = ["fixed_budget", "pressure", "reference_exposure_component"]
    by_ladder = decomposition.groupby(["ladder", "E"])[measures].mean()
    summary = by_ladder.groupby("E").mean()
    horizons = decomposition.groupby(["ladder", "E", "D_total"])[measures].mean().reset_index()
    common_horizons = set.intersection(*[
        set(group.D_total) for _, group in decomposition.groupby(["ladder", "E"])
    ])
    standard = decomposition.loc[decomposition.D_total.isin(common_horizons)]
    standard_summary = standard.groupby(["ladder", "E"])[measures].mean().groupby("E").mean()
    decomposition.to_csv(OUT / "decomposition_points.csv", index=False)
    summary.to_csv(OUT / "decomposition_summary.csv")
    standard_summary.to_csv(OUT / "standardized_horizon_summary.csv")
    horizons.to_csv(OUT / "pressure_by_horizon.csv", index=False)

    common_languages = set(frame.loc[frame.K.eq(12), "language"])
    curves = frame.loc[frame.language.isin(common_languages) & frame.K.isin([12, 50, 200])]
    curves = curves.groupby(["ladder", "E", "K", "D_total"], as_index=False).agg(
        loss=("adjusted_loss", "mean"), N_act=("N_act", "first"),
        language_count=("language", "nunique"),
    )
    assert curves.language_count.eq(12).all()
    pivot = curves.pivot(index=["ladder", "K", "D_total"], columns="E", values="loss")
    assert not pivot.isna().any().any()
    gains = pd.DataFrame({
        f"E{lo}_to_E{hi}": (pivot[lo] - pivot[hi]) / np.log2(hi / lo)
        for lo, hi in [(1, 4), (4, 16), (16, 32)]
    }).reset_index()
    gain_summary = gains.groupby(["ladder", "K"]).mean(numeric_only=True).groupby("K").mean()
    gain_summary = gain_summary.drop(columns="D_total")
    gains.to_csv(OUT / "expert_gain_per_doubling.csv", index=False)
    gain_summary.to_csv(OUT / "expert_gain_summary.csv")

    # Invert only strictly decreasing empirical common-cohort loss curves.
    # Targets are ALL observed K12/E1 horizons; none is selected by its outcome.
    restoration = []
    for anchor in curves.loc[curves.K.eq(12) & curves.E.eq(1)].itertuples(index=False):
        for expert in [1, 4, 16, 32]:
            curve = curves.loc[curves.ladder.eq(anchor.ladder) & curves.K.eq(200)
                               & curves.E.eq(expert)].sort_values("D_total")
            if not np.all(np.diff(curve.loss) < 0):
                raise ValueError("nonmonotone restoration curve requires explicit handling")
            if anchor.loss >= curve.loss.iloc[0]:
                status, tokens = "at_or_before_first_readout", float(curve.D_total.iloc[0])
            elif anchor.loss < curve.loss.iloc[-1]:
                status, tokens = "not_reached_within_support", float(curve.D_total.iloc[-1])
            else:
                status = "bracketed"
                tokens = float(np.exp(np.interp(anchor.loss, curve.loss.to_numpy()[::-1],
                                               np.log(curve.D_total.to_numpy()[::-1]))))
            restoration.append(dict(ladder=anchor.ladder, E=expert,
                                    reference_K=12, target_K=200, reference_E=1,
                                    reference_D_total=anchor.D_total, target_loss=anchor.loss,
                                    target_tokens_or_bound=tokens, status=status,
                                    logical_compute_ratio_or_bound=tokens / anchor.D_total))
    restoration = pd.DataFrame(restoration)
    restoration.to_csv(OUT / "iso_loss_restoration.csv", index=False)
    sensitivity = []
    for row in restoration.loc[restoration.status.eq("bracketed")].itertuples(index=False):
        curve = curves.loc[curves.ladder.eq(row.ladder) & curves.K.eq(200)
                           & curves.E.eq(row.E)].sort_values("D_total")
        # Independent forward check of the inverse at every bracketed target.
        recovered = np.interp(np.log(row.target_tokens_or_bound), np.log(curve.D_total), curve.loss)
        if not np.isclose(recovered, row.target_loss, atol=2e-12, rtol=0):
            raise ValueError("inverse/forward iso-loss mismatch")
        pchip = PchipInterpolator(np.log(curve.D_total), curve.loss)
        pchip_tokens = np.exp(brentq(lambda z: pchip(z) - row.target_loss,
                                    np.log(curve.D_total.min()), np.log(curve.D_total.max())))
        linear_tokens = np.interp(row.target_loss, curve.loss.to_numpy()[::-1],
                                  curve.D_total.to_numpy()[::-1])
        sensitivity.append(dict(ladder=row.ladder, E=row.E, reference_D_total=row.reference_D_total,
                                linear_log_ratio=row.logical_compute_ratio_or_bound,
                                pchip_log_ratio=pchip_tokens / row.reference_D_total,
                                linear_token_ratio=linear_tokens / row.reference_D_total))
    pd.DataFrame(sensitivity).to_csv(OUT / "restoration_interpolation_sensitivity.csv", index=False)

    pairs = select_allocation_pairs(frame)
    fixed = interpolate_fixed_compute(frame)
    contrasts = allocation_contrasts(fixed, pairs)
    contrasts.to_csv(OUT / "allocation_contrasts.csv", index=False)
    alternate_fixed = []
    for row in fixed.itertuples(index=False):
        ladder, expert = row.config.split("/E")
        curve = curves.loc[curves.ladder.eq(ladder) & curves.E.eq(int(expert))
                           & curves.K.eq(row.K)].sort_values("D_total")
        compute = 6 * curve.N_act.to_numpy(float) * curve.D_total.to_numpy(float) / 1e18
        alternate_fixed.append(dict(config=row.config, K=row.K, F_EFLOPs=row.F_EFLOPs,
                                    pchip_log=float(PchipInterpolator(np.log(compute), curve.loss)(np.log(row.F_EFLOPs))),
                                    linear_compute=float(np.interp(row.F_EFLOPs, compute, curve.loss))))
    alternate = pd.DataFrame(alternate_fixed).set_index(["config", "K", "F_EFLOPs"])
    allocation_sensitivity = []
    for pair in pairs.itertuples(index=False):
        for budget in [2., 4.]:
            for method in ["pchip_log", "linear_compute"]:
                values = {
                    f"K{k}": float(alternate.loc[(pair.lower_R, k, budget), method]
                                   - alternate.loc[(pair.higher_R, k, budget), method])
                    for k in [12, 50, 200]
                }
                allocation_sensitivity.append(dict(pair_id=pair.pair_id, F_EFLOPs=budget,
                                                   method=method, **values,
                                                   K200_minus_K12=values["K200"]-values["K12"]))
    pd.DataFrame(allocation_sensitivity).to_csv(OUT / "allocation_interpolation_sensitivity.csv", index=False)
    caps = sorted(fixed.N_total.unique())
    decisions = []
    for budget in [2., 4.]:
        for cap in caps:
            feasible = fixed.loc[fixed.F_EFLOPs.eq(budget) & fixed.N_total.le(cap)]
            k12 = feasible.loc[feasible.K.eq(12)].sort_values(["adjusted_loss", "N_total"]).iloc[0]
            k200 = feasible.loc[feasible.K.eq(200)].sort_values(["adjusted_loss", "N_total"]).iloc[0]
            transferred = feasible.loc[feasible.K.eq(200) & feasible.config.eq(k12.config)].iloc[0]
            decisions.append(dict(F_EFLOPs=budget, parameter_cap=cap,
                                  K12_choice=k12.config, K200_choice=k200.config,
                                  K200_regret=transferred.adjusted_loss-k200.adjusted_loss))
    decisions = pd.DataFrame(decisions)
    decisions.to_csv(OUT / "all_discrete_cap_decisions.csv", index=False)
    # P3 shares both endpoints through P2 + P4; these are algebraically dependent.
    for budget, group in contrasts.groupby("F_EFLOPs"):
        values = group.set_index("pair_id")[["K12", "K50", "K200", "K200_minus_K12"]]
        assert np.allclose(values.loc["P3"], values.loc["P2"] + values.loc["P4"], atol=2e-12)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    x = np.arange(4)
    for field, label, color, marker in [
        ("fixed_budget", "Fixed total tokens", "#39316b", "o"),
        ("reference_exposure_component", "K12 exposure-curve component", "#888888", "s"),
        ("pressure", "Matched target exposure", "#c34d53", "D"),
    ]:
        axes[0].plot(x, summary[field], color=color, marker=marker, label=label)
    axes[0].set(xticks=x, xticklabels=[1, 4, 16, 32], xlabel="Experts E",
                ylabel="K200 minus K12 loss (nats/token)", title="(a) Exposure matching changes the question")
    axes[0].axhline(0, color="black", linewidth=.6)
    axes[0].legend(fontsize=8, loc="center right")
    axes[0].set_ylim(0, .335)
    axes[0].text(.05, .97, "9.3% fixed-budget vs 83.0% matched-exposure attenuation",
                 transform=axes[0].transAxes, fontsize=8, va="top")
    for k, color in [(12, "#39316b"), (50, "#337e9c"), (200, "#c34d53")]:
        axes[1].plot(range(3), gain_summary.loc[k], "o-", color=color, label=f"K{k}")
    axes[1].set(xticks=range(3), xticklabels=["1 to 4", "4 to 16", "16 to 32"],
                xlabel="Expert expansion", ylabel="Loss reduction per expert doubling",
                title="(b) Later expert increments retain value at K200")
    axes[1].legend(fontsize=8)
    axes[1].set_ylim(0, .049)
    save_figure(fig, "fig_breadth_cost_and_expert_returns")

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), sharex=True, sharey=True, layout="constrained")
    for ax, ladder in zip(axes, "ABCD"):
        for expert, color in COLORS.items():
            group = horizons.loc[horizons.ladder.eq(ladder) & horizons.E.eq(expert)]
            ax.plot(group.D_total / 1e9, group.pressure, "o-", color=color, label=f"E{expert}")
        ax.axhline(0, color="black", linewidth=.7, linestyle="--")
        ax.set(xscale="log", title=f"Ladder {ladder}", xlabel="K200 training tokens (B)")
        ax.set_xticks([2, 4, 8, 16, 32], labels=[2, 4, 8, 16, 32])
        ax.xaxis.set_minor_locator(NullLocator())
    axes[0].set_ylabel("Matched-exposure residual (nats/token)")
    axes[-1].legend(fontsize=8)
    save_figure(fig, "fig_pressure_horizon")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for budget, marker, offset in [(2., "o", -.08), (4., "s", .08)]:
        group = contrasts.loc[contrasts.pair_id.eq("P2") & contrasts.F_EFLOPs.eq(budget)].iloc[0]
        axes[0].plot(np.arange(3) + offset, [group.K12, group.K50, group.K200],
                     marker=marker, label=f"{budget:g} logical EFLOPs")
    axes[0].axhline(0, color="black", linewidth=.7)
    axes[0].set(xticks=range(3), xticklabels=[12, 50, 200], xlabel="Training languages K",
                ylabel="Loss advantage of A/E16 over B/E4", title="(a) A near-capacity pair can reverse preference")
    axes[0].legend(fontsize=8)
    anchor = restoration.loc[np.isclose(restoration.reference_D_total / 1e9, 2, atol=.001)]
    for index, (ladder, group) in enumerate(anchor.groupby("ladder")):
        group = group.set_index("E").loc[[1, 4, 16, 32]].reset_index()
        bracketed = group.status.eq("bracketed")
        artist, = axes[1].plot(x, group.logical_compute_ratio_or_bound.where(bracketed),
                               "o-", label=f"Ladder {ladder}")
        for position, row in group.loc[~bracketed].iterrows():
            right = row.status == "not_reached_within_support"
            axes[1].scatter(position, row.logical_compute_ratio_or_bound,
                            marker="^" if right else "v", facecolors="none",
                            edgecolors=artist.get_color(), s=60)
            axes[1].annotate("not reached" if right else "already reached",
                             (position, row.logical_compute_ratio_or_bound),
                             xytext=(5, 4), textcoords="offset points", fontsize=7)
    axes[1].axhline(1, color="black", linewidth=.7, linestyle="--")
    axes[1].set(xticks=x, xticklabels=[1, 4, 16, 32], xlabel="K200 experts E",
                ylabel="Logical compute / K12 dense reference", title="(b) Compute to recover the 2B K12 dense loss")
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].set_xlim(-.15, 3.2)
    save_figure(fig, "fig_allocation_and_restoration")

    info = dict(
        status="post-hoc review diagnostics; not promoted manuscript evidence",
        release_manifest_sha256=sha256_file(ROOT / "result_analysis/stage1_abcd_jointmoe_x1_v1/release_manifest.json"),
        source_code_sha256=sha256_file(Path(__file__)),
        imported_source_sha256={name: sha256_file(ROOT/"result_analysis"/name)
                               for name in ("capacity_response/tables.py", "compute_allocation/matched_compute.py")},
        primary_rows=len(points), common_languages=len(common_languages),
        common_horizons_tokens=sorted(common_horizons),
        primary_total_token_ratio_range=[decomposition.total_token_ratio.min(), decomposition.total_token_ratio.max()],
        fixed_budget_attenuation=float(1-summary.loc[32, "fixed_budget"]/summary.loc[1, "fixed_budget"]),
        matched_exposure_attenuation=float(1-summary.loc[32, "pressure"]/summary.loc[1, "pressure"]),
        cap_decisions=len(decisions), changed_cap_decisions=int(decisions.K12_choice.ne(decisions.K200_choice).sum()),
        restoration_status_counts=restoration.status.value_counts().to_dict(),
        figure_anchor="All four ladders, K12/E1 at observed 2B readout; K200 values unbracketed in 3/16 cells are open triangles, never extrapolated",
        allocation_dependence="P3 = P2 + P4 at each compute slice; slices share trajectories",
        output_sha256={p.name: sha256_file(p) for p in sorted(OUT.iterdir()) if p.suffix in (".csv", ".pdf", ".png")},
    )
    (OUT / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(summary.to_string())
    print(gain_summary.to_string())
    print(anchor.to_string(index=False))
    print(decisions.loc[decisions.K12_choice.ne(decisions.K200_choice)].to_string(index=False))
    print(json.dumps({k:v for k,v in info.items() if k != "output_sha256"}, indent=2))


if __name__ == "__main__":
    main()
