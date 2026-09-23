"""Routing metrics and fixed-cohort comparisons; no causal interpretation."""
from itertools import combinations

import numpy as np
import pandas as pd

from multilingual_megatron.experiments.thesis.stage1_routing_repair import reporting


def from_counts(counts):
    """Summarize [layer, language, expert] real-token counts with equal language weights.

    Supply one checkpoint and one fixed language cohort. Layers and languages
    are not independent training replicates; no confidence interval is inferred.
    """
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 3 or min(counts.shape) == 0 or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("finite nonnegative layer/language/expert counts required")
    totals = counts.sum(axis=-1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError("empty language/layer routing counts")
    layers = [reporting.routing_metrics(p) for p in counts / totals]
    summary, _ = reporting.summarize_layers(layers)
    return {"layers": pd.DataFrame(layers), "summary": summary}


def analyze(checkpoints, languages, *, cohorts=("common12", "common50")):
    """Recompute coverage deltas and within-checkpoint loss associations.

    Inputs are checkpoint and per-language routing summaries. Match coverage
    comparisons within size, expert count, seed, horizon, and identical cohort.
    Native/trained cohorts cannot support fixed-language coverage comparisons.
    """
    if not cohorts or "trained" in cohorts or len(set(cohorts)) != len(cohorts):
        raise ValueError("unique fixed cohorts required; trained cohorts change population")
    summary = checkpoints[checkpoints.cohort.isin(cohorts)].copy()
    language = languages[languages.cohort.isin(cohorts)].copy()
    group_keys = ["ladder", "experts", "seed", "tokens_seen", "cohort"]
    if summary.empty or set(summary.cohort) != set(cohorts):
        raise ValueError("missing requested checkpoint cohorts")
    if summary.duplicated(["id", "cohort"]).any() or summary.duplicated(group_keys+["languages"]).any():
        raise ValueError("duplicate checkpoint/cohort or coverage identity")
    if language.duplicated(["id", "cohort", "language"]).any():
        raise ValueError("duplicate language observations")
    groups = {(model, cohort): part for (model, cohort), part in language.groupby(["id", "cohort"])}
    if set(groups) != set(zip(summary.id, summary.cohort)):
        raise ValueError("checkpoint/language populations differ")
    memberships = {}
    associations = []
    for row in summary.to_dict("records"):
        part = groups[row["id"], row["cohort"]]
        members = frozenset(part.language)
        if len(members) != row["cohort_size"] or memberships.setdefault(row["cohort"], members) != members:
            raise ValueError("fixed language cohort differs across checkpoints")
        for field in (*reporting.ID_FIELDS, "cohort_size"):
            if not part[field].eq(row[field]).all():
                raise ValueError(f"inconsistent language metadata: {field}")
        for predictor in ("effective_expert_fraction", "mean_pair_js_nats"):
            rho, reason = reporting.spearman(part[predictor], part.moe_gain_nats)
            associations.append({**{k: row[k] for k in reporting.ID_FIELDS},
                "cohort": row["cohort"], "predictor": predictor, "n_languages": len(part),
                "spearman_rho": rho, "undefined_reason": reason})
    if not np.isfinite(summary[list(reporting.METRICS)]).all().all():
        raise ValueError("nonfinite fixed-cohort routing metrics")
    contrasts = []
    for key, group in summary.groupby(group_keys, sort=True):
        for left, right in combinations(group.sort_values("languages").to_dict("records"), 2):
            for metric in reporting.METRICS:
                contrasts.append({**dict(zip(group_keys, key)), "K_from": left["languages"],
                    "K_to": right["languages"], "metric": metric, "delta": right[metric]-left[metric]})
    return {"coverage_contrasts": pd.DataFrame(contrasts, columns=group_keys+["K_from", "K_to", "metric", "delta"]),
            "loss_associations": pd.DataFrame(associations)}
