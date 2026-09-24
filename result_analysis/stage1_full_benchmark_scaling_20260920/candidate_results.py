"""Freeze a read-only partial candidate-results analysis during the A40 run.

Reuses the sealed, complete pilot reduction; validates and reduces newly
completed receipts. Never writes to the campaign or its scoring snapshot.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from multilingual_megatron.experiments.thesis.stage1_benchmarking.candidate_campaign import load, result_for
from multilingual_megatron.experiments.thesis.stage1_benchmarking.candidate_data import aggregate
from multilingual_megatron.experiments.thesis.stage1_benchmarking.contracts import _verify_payload_hash
from multilingual_megatron.experiments.thesis.stage1_benchmarking.full_suite_campaign import checked, read, ref, save
from result_analysis.stage1_multilingual_pressure.derive import load_primary, load_release_table

IDENTITY = ["model_id", "ladder", "E", "K", "seed"]
METRICS = ["primary_accuracy", "primary_margin", "acc", "acc_token", "acc_byte", "acc_pmi", "tie", "acc_with_identical_pairs"]


def main(root, campaign_path, output):
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    campaign = load(campaign_path)
    training_path = root / campaign["profile_payload"]["coverage_audit"] / "training_languages.json"
    training = read(training_path)
    jobs = [j for j in campaign["jobs"] if j["phase"] == campaign["evaluation_phase"]]
    specs = {j["id"]: read(checked(j["spec"])) for j in jobs}
    completed = [j for j in jobs if (Path(specs[j["id"]]["output_dir"]) / "scores.json").is_file()]
    save(output / "snapshot_inventory.json", dict(timestamp_utc=started, campaign=ref(campaign_path),
         training_languages=ref(training_path), jobs=[dict(id=j["id"], reused=bool(j.get("reused")), spec=j["spec"]) for j in completed]), "manifest_sha256")
    pilot_path = checked(campaign["reuse_campaign"]).parent / "metrics.json"
    pilot = read(pilot_path)
    _verify_payload_hash(pilot, field="manifest_sha256", label="complete pilot metrics")
    assert pilot["status"] == "complete" and not pilot["incomplete_jobs"]
    assert pilot["campaign"] == campaign["reuse_campaign"]
    by_pilot = {}
    for row in pilot["metrics"]:
        by_pilot.setdefault((row["model_id"], row["benchmark"]), []).append(row)
    rows, receipts = [], []
    current, manifest = None, None
    for index, job in enumerate(sorted(completed, key=lambda j: (j["benchmark"], j["id"])), 1):
        if job.get("reused"):
            assert job["origin_campaign"] == campaign["reuse_campaign"]
            values = by_pilot[job["model_id"], job["benchmark"]]
            receipts.append(dict(id=job["id"], reduction=ref(pilot_path)))
        else:
            result = result_for(job)
            assert result is not None
            if current != job["benchmark"]:
                current = job["benchmark"]
                manifest = read(checked(campaign["inputs"][current]["request_manifest"]))
            values = aggregate(manifest, result["scores"])
            receipts.append(dict(id=job["id"], result_sha256=result["result_sha256"], score_spec=job["spec"]))
            del result
        for value in values:
            row = dict(value, **{k: job[k] for k in IDENTITY}, in_pilot=bool(job.get("reused")))
            row["in_common12"] = row["corpus_language"] in training["12"]
            row["trained_at_K"] = row["corpus_language"] in training[str(job["K"])]
            row["primary_accuracy"] = row[row["primary_metric"]]
            row["primary_margin"] = row["margin_pmi" if row["benchmark"] == "x_csqa" else "margin"]
            rows.append(row)
        print(f"reduced {index}/{len(completed)}: {job['id']}", flush=True)
    frame = pd.DataFrame(rows)
    langs = frame[frame.group.eq("all")].copy()
    assert not langs.duplicated(["model_id", "benchmark", "corpus_language"]).any()
    assert langs.groupby(["benchmark", "corpus_language"]).samples.nunique().eq(1).all()
    for (model, benchmark), group in langs.groupby(["model_id", "benchmark"]):
        assert len(group) == campaign["inputs"][benchmark]["languages"]
        assert group.samples.sum() == campaign["inputs"][benchmark]["documents"]

    # Sealed main-study losses, with exact checkpoint binding. Seed repeats are
    # retained in benchmark tables but not joined to seed-1234 validation losses.
    primary = load_primary(root)
    endpoint = primary.sort_values("D_total").groupby(["ladder", "E", "K", "language"]).tail(1).copy()
    endpoint["seed"] = 1234
    readouts = load_release_table(root, "readouts", ["readout_id", "checkpoint_iteration_path"])
    checkpoint = readouts.set_index("readout_id").checkpoint_iteration_path.to_dict()
    for job in completed:
        if job["seed"] != 1234:
            continue
        points = endpoint[(endpoint.ladder == job["ladder"]) & (endpoint.E == job["E"]) & (endpoint.K == job["K"])]
        assert points.readout_id.nunique() == 1
        assert checkpoint[points.readout_id.iloc[0]] == specs[job["id"]]["checkpoint"]["iteration_path"]
    loss = endpoint.rename(columns={"language": "corpus_language"})
    langs = langs.merge(loss[["ladder", "E", "K", "seed", "corpus_language", "raw_nll", "adjusted_loss", "D_t", "N_act", "D_total"]],
                        on=["ladder", "E", "K", "seed", "corpus_language"], how="left", validate="many_to_one")
    langs.to_csv(output / "language_metrics_with_loss.csv", index=False)
    frame[~frame.group.eq("all")].to_csv(output / "category_metrics.csv", index=False)

    summaries = []
    for key, group in langs.groupby(IDENTITY + ["benchmark", "in_pilot"]):
        for cohort, mask in {"all_supported": np.ones(len(group), dtype=bool), "common12": group.in_common12,
                             "outside12": ~group.in_common12, "trained_at_K": group.trained_at_K}.items():
            selected = group[mask]
            values = dict(zip(IDENTITY + ["benchmark", "in_pilot"], key))
            values.update(cohort=cohort, languages=len(selected), samples=int(selected.samples.sum()),
                          loss_languages=int(selected.raw_nll.notna().sum()))
            values.update({m: selected[m].mean() for m in METRICS if m in selected})
            for m in ("raw_nll", "adjusted_loss"):
                values[m] = selected[m].mean() if len(selected) and selected[m].notna().all() else np.nan
            summaries.append(values)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "cohort_metrics.csv", index=False)
    pilot_summary = summary[summary.in_pilot].copy()
    assert len(pilot_summary) == 24 * 4

    expert = []
    for key, group in pilot_summary.groupby(["benchmark", "ladder", "K", "cohort"]):
        a, b = group.set_index("E").loc[1], group.set_index("E").loc[32]
        row = dict(zip(["benchmark", "ladder", "K", "cohort"], key))
        for metric in METRICS:
            row[metric + "_gain"] = b[metric] - a[metric]
        row["raw_nll_reduction"] = a.raw_nll - b.raw_nll
        row["adjusted_loss_reduction"] = a.adjusted_loss - b.adjusted_loss
        subset = langs[(langs.benchmark == key[0]) & (langs.ladder == key[1]) & (langs.K == key[2]) & langs.in_pilot]
        if key[3] == "common12": subset = subset[subset.in_common12]
        if key[3] == "outside12": subset = subset[~subset.in_common12]
        if key[3] == "trained_at_K": subset = subset[subset.trained_at_K]
        wide = subset.pivot(index="corpus_language", columns="E", values="primary_accuracy")
        diff = wide[32] - wide[1]
        row.update(languages=len(diff), languages_improved=int((diff > 0).sum()), languages_worsened=int((diff < 0).sum()))
        expert.append(row)
    expert = pd.DataFrame(expert)
    expert.to_csv(output / "pilot_expert_contrasts.csv", index=False)

    coverage = []
    for key, group in pilot_summary.groupby(["benchmark", "ladder", "E", "cohort"]):
        a, b = group.set_index("K").loc[12], group.set_index("K").loc[200]
        # trained_at_K changes its membership; do not present it as a contrast.
        if key[-1] == "trained_at_K": continue
        row = dict(zip(["benchmark", "ladder", "E", "cohort"], key))
        row.update({m + "_change": b[m] - a[m] for m in METRICS})
        row["raw_nll_increase"] = b.raw_nll - a.raw_nll
        coverage.append(row)
    pd.DataFrame(coverage).to_csv(output / "pilot_coverage_contrasts.csv", index=False)
    interactions = []
    for key, group in expert.groupby(["benchmark", "ladder", "cohort"]):
        if key[-1] == "trained_at_K": continue
        a, b = group.set_index("K").loc[12], group.set_index("K").loc[200]
        row = dict(zip(["benchmark", "ladder", "cohort"], key))
        row.update({m + "_interaction": b[m + "_gain"] - a[m + "_gain"] for m in METRICS})
        row["raw_nll_attenuation"] = b.raw_nll_reduction - a.raw_nll_reduction
        interactions.append(row)
    pd.DataFrame(interactions).to_csv(output / "pilot_coverage_interactions.csv", index=False)

    correlations = []
    for benchmark, group in pilot_summary.query("cohort == 'common12'").groupby("benchmark"):
        assert len(group) == 8 and group.raw_nll.notna().all()
        correlations.append(dict(benchmark=benchmark, models=8,
            spearman_better_loss_vs_accuracy=(-group.raw_nll).corr(group.primary_accuracy, method="spearman")))
    pd.DataFrame(correlations).to_csv(output / "pilot_loss_accuracy_correlations.csv", index=False)
    categories = frame[frame.in_pilot & frame.in_common12 & ~frame.group.eq("all")]
    categories.groupby(["benchmark", "ladder", "E", "K", "group"]).agg(
        languages=("corpus_language", "nunique"), samples=("samples", "sum"), primary_accuracy=("primary_accuracy", "mean"),
        acc_token=("acc_token", "mean"), acc_byte=("acc_byte", "mean"), primary_margin=("primary_margin", "mean")
    ).reset_index().to_csv(output / "pilot_category_summary.csv", index=False)
    save(output / "analysis_receipt.json", dict(timestamp_utc=started, completed_at_utc=datetime.now(timezone.utc).isoformat(),
        campaign=ref(campaign_path), script=ref(Path(__file__)), sealed_pilot_metrics=ref(pilot_path),
        completed_jobs=len(completed), total_jobs=len(jobs), pilot_jobs=24, language_rows=len(langs),
        completed_by_benchmark=langs.groupby("benchmark").model_id.nunique().to_dict(), receipts=receipts,
        limitations=["Partial queue snapshot; pilot is the balanced eight-model comparison.",
                     "Pilot seed 1234 only; no independent training-seed uncertainty estimated.",
                     "K endpoint comparisons fix total training budget, not target-language exposure.",
                     "A to D changes both active model size and training budget; no pure size effect.",
                     "Correlations over eight models are descriptive, not scaling-law fits or independent replication.",
                     "Language means give equal weight despite unequal item counts."]), "manifest_sha256")
    print(json.dumps(dict(output=str(output), completed_jobs=len(completed), by_benchmark=langs.groupby("benchmark").model_id.nunique().to_dict())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(Path.cwd(), args.campaign.resolve(), args.output.resolve())
