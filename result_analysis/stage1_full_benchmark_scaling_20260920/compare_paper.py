"""Compare the paper's sampled D endpoints with complete benchmark results.

Keep original-language and expanded-language comparisons separate. This does
not isolate sample-count effects: Global MMLU and English ARC use expanded
question populations. No manuscript or existing evidence files are modified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from result_analysis.stage1_full_benchmark_scaling_20260920.analyze import (
    BENCHMARKS, referenced, sealed,
)
from result_analysis.stage1_multilingual_pressure.derive import sha256_file

KEYS = ["E", "K", "benchmark", "language"]
METRICS = ["acc_norm", "acc"]
SERIES = {
    "paper_100": "Paper: 100 questions / language",
    "full_original_languages": "Full evaluation: original languages",
    "full_expanded_languages": "Full evaluation: expanded languages",
}


def load(paper, analysis):
    manifest_path = paper / "tables/benchmark_artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    inputs = [manifest_path, analysis / "verification.json", Path(__file__)]
    old_paths = {}
    for name in ["benchmark_language_metrics_snapshot.csv", "benchmark_training_membership_map.json"]:
        ref = next(x for x in manifest["outputs"] if x["path"] == f"tables/{name}")
        path = paper / ref["path"]
        assert sha256_file(path) == ref["sha256"], f"Paper artifact changed: {path}"
        old_paths[name] = path
        inputs.append(path)
    mapping = json.loads(old_paths["benchmark_training_membership_map.json"].read_text())
    plan_path = referenced(mapping["sampling_plan"])
    plan = json.loads(plan_path.read_text())
    inputs.append(plan_path)
    sets = {int(k[1:]): set(v["languages"]) for k, v in plan["tiers"].items()}
    old = pd.read_csv(old_paths["benchmark_language_metrics_snapshot.csv"]).rename(columns={
        "task": "benchmark", "normalized_accuracy": "acc_norm", "raw_accuracy": "acc",
        "documents": "samples",
    })
    assert len(old) == 2376 and old.samples.eq(100).all()
    assert not old.duplicated(KEYS).any()
    old.benchmark = old.benchmark.replace({"global_mmlu_cloze": "global_mmlu_full"})
    old["corpus_language"] = [
        {"zho_Hans": "cmn_Hani", "zho_Hant": None}.get(l, l)
        if b == "belebele_cloze" else mapping["short_code_to_corpus"][l]
        for b, l in zip(old.benchmark, old.language)
    ]
    old["trained"] = [l in sets[k] for k, l in zip(old.K, old.corpus_language)]

    verification = json.loads((analysis / "verification.json").read_text())
    assert verification["status"] == "verified"
    frames = {}
    for name in ["language_loss_accuracy", "model_bindings", "cohort_metrics"]:
        path = analysis / f"{name}.csv"
        assert sha256_file(path) == verification["outputs"][name]["sha256"]
        frames[name] = pd.read_csv(path)
        inputs.append(path)
    metrics_path = referenced(verification["inputs"]["metrics"])
    inputs.append(metrics_path)
    metrics = sealed(metrics_path)
    assert metrics["status"] == "complete" and not metrics["incomplete_jobs"]
    new = frames["language_loss_accuracy"].query('ladder == "D" and seed == 1234').copy()
    assert len(new) == 16 * 226 and not new.duplicated(KEYS).any()
    direct = pd.DataFrame(metrics["metrics"]).query('ladder == "D" and seed == 1234')
    direct = direct.set_index(KEYS).sort_index()
    pd.testing.assert_frame_equal(
        new.set_index(KEYS).sort_index()[METRICS + ["samples"]],
        direct[METRICS + ["samples"]], check_exact=False, rtol=0, atol=1e-14,
    )
    # The paper model IDs predate the current campaign IDs. Bind by exact
    # checkpoint path and observed training tokens, not just E/K labels.
    receipt_ref = next(x for x in manifest["inputs"] if x["path"].endswith("/preparation_receipt.json"))
    receipt_path = referenced(receipt_ref)
    receipt = sealed(receipt_path, "receipt_sha256")
    inputs.append(receipt_path)
    bindings = frames["model_bindings"].query('ladder == "D" and seed == 1234').set_index(["E", "K"])
    assert len(receipt["models"]) == len(bindings) == 16
    for model in receipt["models"]:
        bound = bindings.loc[(model["experts"], model["languages"])]
        assert bound.checkpoint_path == model["checkpoint"]["path"]
        assert bound.D_total == model["checkpoint"]["tokens_seen"]

    old = old.loc[old.K.gt(1)].copy()
    new = new.loc[new.K.gt(1)].copy()
    for frame in [old, new]:
        frame["common12"] = frame.corpus_language.isin(sets[12])
        frame["added"] = frame.corpus_language.isin(sets[200] - sets[12])
    flags = ["trained", "common12", "added"]
    matched = new.drop(columns=flags).merge(old[KEYS + flags], on=KEYS, validate="one_to_one")
    assert len(matched) == len(old) == 2352, "Missing original task-language cells"
    assert old.loc[old.trained].groupby("K").size().div(4).to_dict() == {12: 38, 50: 99, 200: 172}
    assert new.loc[new.trained].groupby("K").size().div(4).to_dict() == {12: 44, 50: 117, 200: 203}
    return {"paper_100": old, "full_original_languages": matched, "full_expanded_languages": new}, frames, inputs


def summarize(series):
    task_tables = []
    for source, frame in series.items():
        for scope in ["trained", "common12", "added"]:
            selected = frame.loc[frame[scope]]
            groups = selected.groupby(["E", "K", "benchmark"])
            table = groups[METRICS].mean()
            table["languages"] = groups.size()
            table["samples"] = groups.samples.sum()
            if "raw_nll" in frame:
                # Only the incumbent cohort is trained at every compared K.
                table["raw_nll"] = groups.raw_nll.mean() if scope != "added" else np.nan
            table = table.reset_index()
            table["source"], table["scope"] = source, scope
            task_tables.append(table)
    tasks = pd.concat(task_tables, ignore_index=True)
    assert tasks.groupby(["source", "scope", "E", "K"]).size().eq(6).all()
    aggregates = tasks.groupby(["source", "scope", "E", "K"])[METRICS + ["raw_nll"]].mean().reset_index()
    by_task = tasks.set_index(["source", "scope", "K", "benchmark", "E"])[METRICS]
    expert_task = ((by_task.xs(32, level="E") - by_task.xs(1, level="E")) * 100).reset_index()
    by_average = aggregates.set_index(["source", "scope", "K", "E"])[METRICS]
    expert_average = ((by_average.xs(32, level="E") - by_average.xs(1, level="E")) * 100).reset_index()
    expert_task = expert_task.rename(columns={m: f"{m}_gain_pp" for m in METRICS})
    expert_average = expert_average.rename(columns={m: f"{m}_gain_pp" for m in METRICS})
    coverage = aggregates.loc[aggregates.scope.ne("trained")].set_index(["source", "scope", "E", "K"])
    coverage = (coverage.xs(200, level="K") - coverage.xs(12, level="K")).reset_index()
    for m in METRICS:
        coverage[f"{m}_change_pp"] = 100 * coverage.pop(m)
    coverage = coverage.rename(columns={"raw_nll": "raw_nll_change_nats"})
    by_coverage = coverage.set_index(["source", "scope", "E"])
    interaction = (by_coverage.xs(32, level="E") - by_coverage.xs(1, level="E")).reset_index()
    interaction = interaction.rename(columns={f"{m}_change_pp": f"{m}_interaction_pp" for m in METRICS})
    interaction = interaction.rename(columns={"raw_nll_change_nats": "loss_interaction_nats"})
    # Align signs: positive loss interaction means a smaller E32 loss increase.
    interaction.loss_interaction_nats *= -1
    loo = []
    trained = tasks.loc[tasks.scope.eq("trained")]
    for omitted in BENCHMARKS:
        table = trained.loc[trained.benchmark.ne(omitted)].groupby(["source", "K", "E"])[METRICS].mean()
        delta = ((table.xs(32, level="E") - table.xs(1, level="E")) * 100).reset_index()
        delta["omitted"] = omitted
        loo.append(delta.rename(columns={m: f"{m}_gain_pp" for m in METRICS}))
    return {"task_means": tasks, "equal_task_means": aggregates,
            "expert_gains_by_task": expert_task, "expert_gains_equal_task": expert_average,
            "fixed_cohort_coverage_changes": coverage, "fixed_cohort_interactions": interaction,
            "leave_one_task_out": pd.concat(loo, ignore_index=True)}


def plot_comparison(gains, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from result_analysis.stage1_full_benchmark_scaling_20260920.plot import save, style
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharey=True)
    colors = ["#777777", "#237c98", "#be4160"]
    for ax, (benchmark, label) in zip(axes.flat, BENCHMARKS.items()):
        panel = gains.loc[gains.scope.eq("trained") & gains.benchmark.eq(benchmark)]
        for offset, ((source, caption), color) in enumerate(zip(SERIES.items(), colors)):
            values = panel.loc[panel.source.eq(source)].set_index("K").loc[[12, 50, 200]]
            ax.bar(np.arange(3) + (offset - 1) * .24, values.acc_norm_gain_pp,
                   width=.22, color=color, label=caption)
        ax.axhline(0, linewidth=.8, color=".25")
        ax.set_xticks([0, 1, 2], ["K12", "K50", "K200"])
        ax.set_title(label, loc="left")
        ax.set_ylabel("E32 − E1 gain (percentage points)")
        style(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .96), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Paper versus complete benchmarks: similar aggregate gains, changed task effects", y=1.01, fontsize=14)
    fig.text(.5, .01, "Same 590M-active / 32B-token checkpoints; normalized accuracy; one seed.\n"
             "Languages trained at each K; full MMLU replaces Lite and English ARC expands its question set.\n"
             "Observed differences are descriptive; they do not isolate sampling effects or establish significance.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .09, 1, .9))
    save(fig, output, "paper_vs_full_expert_gains")


def main(paper, analysis, output):
    series, frames, inputs = load(paper, analysis)
    tables = summarize(series)
    gains = tables["expert_gains_equal_task"]
    old_gains = gains.query('source == "paper_100" and scope == "trained"').set_index("K")
    np.testing.assert_allclose(old_gains.loc[[12, 50, 200], "acc_norm_gain_pp"],
                               [1.6379629629629688, .6873108157991858, .6839898989899007], rtol=0, atol=1e-12)
    old_coverage = tables["fixed_cohort_coverage_changes"].query('source == "paper_100" and scope == "common12"').set_index("E")
    np.testing.assert_allclose(old_coverage.loc[[1, 32], "acc_norm_change_pp"],
                               [-1.763425925925926, -3.467129629629631], rtol=0, atol=1e-12)
    # Independently match the new trained-language summary to the prior full
    # analysis, which did not load the historical paper snapshot.
    expected = frames["cohort_metrics"].query('ladder == "D" and seed == 1234 and K > 1 and scope == "trained"')
    expected = expected.groupby(["K", "E"])[METRICS].mean().sort_index()
    actual = tables["equal_task_means"].query('source == "full_expanded_languages" and scope == "trained"').set_index(["K", "E"])[METRICS].sort_index()
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=0, atol=1e-14)
    assert tables["leave_one_task_out"][[f"{m}_gain_pp" for m in METRICS]].gt(0).all().all()
    output.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    plot_comparison(tables["expert_gains_by_task"], output)
    receipt = {
        "status": "verified", "checkpoints": 16, "multilingual_checkpoints": 12,
        "checks": ["paper snapshot and membership hashes", "sampling plan hash",
                   "new source payload and table hashes", "exact checkpoint path and training-token identity",
                   "all 2352 historical multilingual rows matched", "paper's three headline gains reproduced",
                   "paper's two incumbent coverage declines reproduced", "independent new aggregate reproduced",
                   "raw and normalized trained gains positive after omitting any one task"],
        "inputs": [{"path": str(p.resolve()), "sha256": sha256_file(p)} for p in inputs],
        "scope": "Same D endpoints, 590M active, 32B tokens, seed1234; equal language then equal task weights.",
        "comparability": "Original-language restriction preserves the old membership policy, including no Estonian alias. Full MMLU and English ARC change question populations; this is not a pure sample-size intervention.",
        "uncertainty": "Descriptive point estimates; no new significance or training-seed claims.",
        "outputs": {p.name: {"sha256": sha256_file(p)} for p in sorted(output.iterdir())},
    }
    (output / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(gains.loc[gains.scope.eq("trained")].to_string(index=False))
    print(tables["fixed_cohort_interactions"].to_string(index=False))
    print(f"Verified comparison saved to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.paper.resolve(), args.analysis.resolve(), args.output.resolve())
