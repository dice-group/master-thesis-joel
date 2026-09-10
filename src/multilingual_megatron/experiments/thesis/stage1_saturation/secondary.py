"""Descriptive support limits: repeated exposure and English-only transfer."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .common import bind, context, write_json


def support_and_slopes(rows):
    support, slopes = [], []
    for (trajectory, language), group in rows.groupby(["trajectory_id", "language"], sort=True):
        finite = group.effective_exposure_passes.notna()
        before = group.loc[finite & group.effective_exposure_passes.lt(1)]
        after = group.loc[finite & group.effective_exposure_passes.ge(1)]
        eligible = len(before) >= 2 and len(after) >= 2
        values = dict(trajectory_id=trajectory, language=language, ladder=group.ladder.iloc[0],
                      E=int(group.experts.iloc[0]), K=int(group.language_count.iloc[0]),
                      exact_readouts=int(finite.sum()), before_one_pass=len(before),
                      at_or_after_one_pass=len(after), eligible=eligible)
        support.append(values)
        if eligible:
            slope = lambda g: float(np.polyfit(np.log2(g.effective_exposure_passes), g.adjusted_loss, 1)[0])
            pre, post = slope(before), slope(after)
            slopes.append(values | {"pre_slope_nats_per_doubling": pre,
                                    "post_slope_nats_per_doubling": post,
                                    "post_minus_pre": post-pre})
    return pd.DataFrame(support), pd.DataFrame(slopes)


def run(repo: Path, output: Path):
    c = context(repo)
    destination = output / "secondary"
    destination.mkdir(parents=True, exist_ok=True)
    paths = [c["release"] / "tables" / f"{name}.parquet"
             for name in ("data_exposure", "validation_language", "languages")]
    exposure = pd.read_parquet(paths[0])
    columns = ["readout_id", "trajectory_id", "ladder", "experts", "language_count", "actual_tokens",
               "language", "metric_role", "atlas_tao_unigram_adjusted_loss", "raw_nll",
               "target_token_ids_sha256", "unigram_counts_sha256"]
    validation = pd.read_parquet(paths[1], columns=columns).rename(
        columns={"atlas_tao_unigram_adjusted_loss": "adjusted_loss"})
    for key in ("target_token_ids_sha256", "unigram_counts_sha256"):
        if validation.groupby("language")[key].nunique().max() != 1:
            raise ValueError(f"Unmatched validation identity: {key}")
    rows = exposure.merge(validation[["readout_id", "language", "adjusted_loss"]],
                          on=["readout_id", "language"], validate="one_to_one")
    support, slopes = support_and_slopes(rows)
    support.to_csv(destination / "repetition_support.csv", index=False)
    slopes.to_csv(destination / "repetition_slopes.csv", index=False)
    exact = rows[rows.effective_exposure_passes.notna()]
    exact[["readout_id", "trajectory_id", "ladder", "experts", "language_count", "actual_tokens", "language",
           "realized_self_exposure_tokens", "exact_unique_language_tokens_including_eod",
           "effective_exposure_passes", "adjusted_loss"]].to_csv(destination / "repetition_exact_rows.csv", index=False)
    metadata = pd.read_parquet(paths[2], columns=["language", "family", "production_script", "in_k12", "in_k50"])
    single = validation[validation.language_count.eq(1)]
    keys = ["ladder", "actual_tokens", "language", "metric_role"]
    dense = single[single.experts.eq(1)][keys+["adjusted_loss"]]
    sparse = single[single.experts.eq(32)][keys+["adjusted_loss"]]
    pairs = sparse.merge(dense, on=keys, suffixes=("_E32", "_E1"), validate="one_to_one")
    pairs["loss_delta_E32_minus_E1"] = pairs.adjusted_loss_E32-pairs.adjusted_loss_E1
    pairs = pairs.merge(metadata, on="language", validate="many_to_one")
    pairs.to_csv(destination / "english_only_transfer_pairs.csv", index=False)
    summary = pairs.groupby(["ladder", "actual_tokens", "metric_role"]).agg(
        languages=("language", "size"), mean_delta=("loss_delta_E32_minus_E1", "mean"),
        median_delta=("loss_delta_E32_minus_E1", "median"),
        fraction_improved=("loss_delta_E32_minus_E1", lambda x: float((x < 0).mean()))).reset_index()
    summary.to_csv(destination / "english_only_transfer_summary.csv", index=False)
    report = {
        "status": "descriptive_complete", "inputs": bind(paths, repo),
        "exact_exposure_rows": len(exact), "censored_exposure_rows": int(rows.effective_exposure_passes.isna().sum()),
        "exact_languages": int(exact.language.nunique()),
        "eligible_language_trajectories": int(support.eligible.sum()),
        "eligible_unique_languages": int(support.loc[support.eligible, "language"].nunique()),
        "zero_shot_pairs": int(pairs.metric_role.eq("zero_shot").sum()),
        "limitations": [
            "One-pass threshold uses the released exact unique-language supply denominator; not a learned saturation point.",
            "Before/after slopes are descriptive within dependent readouts; duration, finite supply and model learning are confounded.",
            "Censored lower bounds are not denominators. No universal saturation law or causal repetition effect is fitted.",
            "K1 zero-shot transfer is a recipe-level contrast with one primary seed, not evidence of language-specific expert routing.",
            "Routing telemetry has a known padding defect and is excluded from mechanism analysis.",
        ],
    }
    write_json(destination / "report.json", report)
    return report
