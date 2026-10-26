"""Verified CPU comparisons of common-8B and corrected final routing panels."""
from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import entropy, js_matrix
from .campaign import identity, load_campaign, read, sha, verify, write
from .reporting import METRICS, compute_report, spearman


def prepare_cache(campaign_path, output):
    """Replay all raw evidence once, retaining paired checkpoint bootstrap draws."""
    output = Path(output)
    core = [Path(__file__).with_name(name) for name in ("reporting.py", "analysis.py")]
    if (output / "cache_manifest.json").exists():
        cached = read(output / "cache_manifest.json")
        if cached["campaign"]["sha256"] != sha(Path(campaign_path) / "campaign.json"):
            raise ValueError("routing cache belongs to a different campaign")
        return load_cache(output)
    output.mkdir(parents=True, exist_ok=False)
    campaign = load_campaign(campaign_path)
    tables, audit, inputs, draws = compute_report(campaign, return_draws=True)
    inventory = {}
    for name, frame in tables.items():
        path = output / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        inventory[name] = {**identity(path), "rows": len(frame)}
    arrays, index = {}, []
    for i, (key, metrics) in enumerate(sorted(draws.items())):
        names = {metric: f"draw_{i}_{metric}" for metric in METRICS}
        arrays.update({names[metric]: metrics[metric] for metric in METRICS})
        index.append({"key": list(key), "arrays": names})
    np.savez_compressed(output / "draws.npz", **arrays)
    write(output / "draws_index.json", index)
    inputs.check()
    manifest = {"schema": "matched_routing_cache/v1", "status": "complete",
                "campaign": identity(Path(campaign_path) / "campaign.json"),
                "core_code": [identity(p) for p in core], "audit": audit,
                "tables": inventory, "draws": identity(output / "draws.npz"),
                "draws_index": identity(output / "draws_index.json"),
                "inputs": sorted(inputs.entries.values(), key=lambda e: e["path"])}
    write(output / "cache_manifest.json", manifest)
    print(f"Verified base report cached: {output}", flush=True)
    return tables, audit, inputs.entries, draws


def load_cache(output):
    output = Path(output)
    manifest = read(output / "cache_manifest.json")
    if manifest["schema"] != "matched_routing_cache/v1" or manifest["status"] != "complete":
        raise ValueError("incomplete or unsupported routing cache")
    for entry in [manifest["campaign"], *manifest["core_code"], *manifest["inputs"],
                  manifest["draws"], manifest["draws_index"], *manifest["tables"].values()]:
        verify(entry)
    tables = {name: pd.read_parquet(entry["path"]) for name, entry in manifest["tables"].items()}
    for name, frame in tables.items():
        if len(frame) != manifest["tables"][name]["rows"]:
            raise ValueError("routing cache row count changed")
    with np.load(manifest["draws"]["path"]) as saved:
        draws = {tuple(row["key"]): {m: saved[name] for m, name in row["arrays"].items()}
                 for row in read(manifest["draws_index"]["path"])}
    return tables, manifest["audit"], {e["path"]: e for e in manifest["inputs"]}, draws


CELL = ("ladder", "experts", "languages", "seed", "cohort")
META = ("id", "ladder", "experts", "languages", "seed", "tokens_seen", "active_parameters", "num_layers")
COMPARISON_METRICS = (*METRICS, "mean_pair_js_nats", "sparse_raw_nll", "moe_gain_nats")
POLICY = {
    "schema": "matched_8b_routing_analysis/v1",
    "primary": "common12; seed1234; A/B/C/D x E4/16/32 x K12/50/200",
    "robustness": "common50 at K50/200; available three B seeds at E16/32,K12/200",
    "aggregation": "Equal language weights; checkpoint median across all MoE layers.",
    "depth": "Relative ordinal depth (layer_index+0.5)/number_of_layers; equal-width thirds.",
    "uncertainty": "1000 paired 128-sequence-block draws; conditional evaluation uncertainty, not training-seed intervals.",
    "interactions": "K200-minus-K12 response at E32 minus response at E4 or E16; positive loss benefit means a greater expert benefit at K200.",
    "association": "Within-cell paired K12-to-K200 language changes; Spearman coefficients, no significance tests.",
    "horizons": "8B versus each configuration's corrected final cooled endpoint; duration and schedule change together.",
    "claim_boundary": "Descriptive recipe comparisons. Equal total training tokens do not equalize per-language exposure, compute or LR. Languages, layers and checkpoints are dependent. No causal routing mechanism is identified.",
}


def checkpoint_draws(row, draws):
    key = (row["ladder"], int(row["experts"]), int(row["seed"]),
           int(row["tokens_seen"]), row["cohort"], int(row["languages"]))
    return draws[key]


def paired_difference(left, right, left_draws, right_draws, *, kind):
    """Subtract paired checkpoint summaries; never subtract marginal CI endpoints."""
    fixed = CELL if kind == "horizon" else ("experts", "languages", "seed", "cohort", "tokens_seen")
    if kind not in ("horizon", "size") or any(left[k] != right[k] for k in fixed):
        raise ValueError("comparison mixes unmatched cohorts, seeds, expert counts or horizons")
    if kind == "horizon" and any(left[k] != right[k] for k in (
            "num_layers", "eval_micro_batch_size", "expert_parallel_size", "allocated_gpus", "moe_dispatcher")):
        raise ValueError("horizon comparison changed evaluation execution")
    result = {m: float(right[m] - left[m]) for m in COMPARISON_METRICS}
    for metric in METRICS:
        a, b = np.asarray(left_draws[metric]), np.asarray(right_draws[metric])
        if a.shape != b.shape or a.ndim != 1:
            raise ValueError("paired draws differ in shape")
        low, high = np.quantile(b - a, [.025, .975])
        result[metric + "_ci_low"], result[metric + "_ci_high"] = float(low), float(high)
    return result


def enrich_panel(campaign, tables):
    """Independently replay released counts and reproduce the appendix's depth estimator."""
    entry = read(Path(campaign["root"]) / "analysis/release_manifest.json")["table_inventory"]["routing_languages"]
    verify(entry)
    raw = pd.read_parquet(entry["path"])
    summaries = tables["checkpoint_summary"].query("cohort != 'trained'").copy()
    layer_rows = []
    for cohort, summaries_cohort in summaries.groupby("cohort", sort=True):
        languages = campaign["cohorts"]["k" + cohort.removeprefix("common")]
        panel = raw[raw.id.isin(summaries_cohort.id) & raw.language.isin(languages)]
        metadata = summaries_cohort.set_index("id")
        for (model_id, layer_index), group in panel.groupby(["id", "layer_index"], sort=True):
            group = group.sort_values("language")
            if len(group) != len(languages) or set(group.language) != set(languages):
                raise ValueError("fixed cohort lost language coverage")
            counts = np.stack(group.expert_token_counts).astype(float)
            if not np.array_equal(counts.sum(1), group.valid_positions):
                raise ValueError("released valid-position counts differ")
            p = counts / counts.sum(1, keepdims=True)
            h = entropy(p)
            pooled_h = float(entropy(p.mean(0)))
            js = js_matrix(p)
            row = metadata.loc[model_id]
            experts = int(row.experts)
            layer_rows.append({**{k: row[k] for k in META if k != "id"}, "id": model_id, "cohort": cohort,
                "layer_index": int(layer_index),
                "relative_depth": (layer_index + .5) / row.num_layers,
                "mi_nats": pooled_h - float(h.mean()),
                "effective_expert_fraction": float(np.exp(h).mean() / experts),
                "pooled_expert_fraction": float(np.exp(pooled_h) / experts),
                "pooled_entropy": pooled_h, "conditional_entropy": float(h.mean()),
                "mean_pair_js_nats": float(js[np.triu_indices(len(languages), 1)].mean())})
    layers = pd.DataFrame(layer_rows)
    metrics = (*METRICS, "pooled_entropy", "conditional_entropy", "mean_pair_js_nats")
    replayed = layers.groupby(["id", "cohort"])[list(metrics)].median()
    original = summaries.set_index(["id", "cohort"])
    for metric in METRICS:
        if not np.allclose(replayed[metric], original.loc[replayed.index, metric], atol=1e-12, rtol=0):
            raise ValueError("raw-count replay disagrees with checkpoint summaries")
    extra = replayed[[m for m in metrics if m not in METRICS]].reset_index()
    summaries = summaries.merge(extra, on=["id", "cohort"], validate="one_to_one")
    language = tables["language_metrics"].merge(
        tables["loss_gains"][["id", "language", "sparse_raw_nll", "dense_raw_nll"]],
        on=["id", "language"], validate="many_to_one")
    losses = language.groupby(["id", "cohort"])[["sparse_raw_nll", "dense_raw_nll", "moe_gain_nats"]].mean().reset_index()
    summaries = summaries.merge(losses, on=["id", "cohort"], validate="one_to_one")
    layers["depth_group"] = pd.cut(layers.relative_depth, [0, 1/3, 2/3, 1], labels=["early", "middle", "late"])
    depth = layers.groupby([*META, "cohort", "depth_group"], observed=True).mean_pair_js_nats.mean().unstack("depth_group").reset_index()
    depth["middle_minus_edges"] = depth["middle"] - (depth.early + depth.late) / 2
    return summaries, language, layers, depth


def within_panel(points, language, paired_contrasts, draws):
    coverage, interactions, associations = [], [], []
    metrics = (*COMPARISON_METRICS, "pooled_entropy", "conditional_entropy")
    for key, group in points.groupby(["cohort", "ladder", "experts", "seed", "tokens_seen"], sort=True):
        cohort, ladder, experts, seed, tokens = key
        by_k = group.set_index("languages")
        for lo, hi in itertools.combinations(sorted(by_k.index), 2):
            a, b = by_k.loc[lo], by_k.loc[hi]
            row = dict(cohort=cohort, ladder=ladder, experts=experts, seed=seed, tokens_seen=tokens,
                       K_from=lo, K_to=hi, **{m: float(b[m]-a[m]) for m in metrics})
            ci = paired_contrasts.query("cohort==@cohort and ladder==@ladder and experts==@experts and seed==@seed and K_from==@lo and K_to==@hi")
            if len(ci) != len(METRICS):
                raise ValueError("missing paired checkpoint coverage intervals")
            for record in ci.itertuples():
                if not np.isclose(row[record.metric], record.delta, atol=1e-12, rtol=0):
                    raise ValueError("coverage replay disagrees with paired report")
                row[record.metric + "_ci_low"] = record.ci_low
                row[record.metric + "_ci_high"] = record.ci_high
            coverage.append(row)
            if (lo, hi) == (12, 200):
                left = language.query("id==@a.id and cohort==@cohort").set_index("language")
                right = language.query("id==@b.id and cohort==@cohort").set_index("language")
                if set(left.index) != set(right.index):
                    raise ValueError("paired language changes differ in coverage")
                delta = right.loc[left.index, list(COMPARISON_METRICS[3:])] - left[list(COMPARISON_METRICS[3:])]
                for predictor in ("effective_expert_fraction", "mean_pair_js_nats"):
                    x = right.loc[left.index, predictor] - left[predictor]
                    for outcome in ("moe_gain_nats", "sparse_raw_nll"):
                        rho, reason = spearman(x, delta[outcome])
                        associations.append(dict(cohort=cohort, ladder=ladder, experts=experts, seed=seed,
                            predictor="delta_"+predictor, outcome="delta_"+outcome,
                            n_languages=len(left), spearman_rho=rho, undefined_reason=reason))
    coverage = pd.DataFrame(coverage)
    for key, group in coverage.query("K_from==12 and K_to==200").groupby(["cohort", "ladder", "seed", "tokens_seen"], sort=True):
        cohort, ladder, seed, tokens = key
        for lo, hi in ((4, 32), (16, 32)):
            if not {lo, hi}.issubset(set(group.experts)):
                continue
            a, b = group.set_index("experts").loc[lo], group.set_index("experts").loc[hi]
            row = dict(cohort=cohort, ladder=ladder, seed=seed, tokens_seen=tokens, E_from=lo, E_to=hi,
                       **{m: float(b[m]-a[m]) for m in metrics},
                       extra_expert_benefit_K200_minus_K12=float(a.sparse_raw_nll-b.sparse_raw_nll))
            for metric in METRICS:
                def d(e, k):
                    return draws[(ladder, int(e), int(seed), int(tokens), cohort, int(k))][metric]
                low, high = np.quantile((d(hi, 200)-d(hi, 12))-(d(lo, 200)-d(lo, 12)), [.025, .975])
                row[metric+"_ci_low"], row[metric+"_ci_high"] = float(low), float(high)
            interactions.append(row)
    return coverage, pd.DataFrame(interactions), pd.DataFrame(associations)


def compare_panels(matched, final, matched_draws, final_draws):
    """Compare fixed cells across horizons and fixed E/K across model sizes."""
    horizons, sizes = [], []
    reference = final.set_index(list(CELL), drop=False)
    if reference.index.has_duplicates or matched.duplicated(list(CELL)).any():
        raise ValueError("duplicate checkpoint/cohort comparison cell")
    for _, left in matched.iterrows():
        right = reference.loc[tuple(left[k] for k in CELL)]
        change = paired_difference(left, right, checkpoint_draws(left, matched_draws),
                                   checkpoint_draws(right, final_draws), kind="horizon")
        horizons.append({**{k: left[k] for k in CELL}, "tokens_from": int(left.tokens_seen),
                         "tokens_to": int(right.tokens_seen), "id_from": left.id, "id_to": right.id, **change})
    for key, group in matched.query("seed==1234").groupby(["cohort", "experts", "languages", "seed", "tokens_seen"], sort=True):
        cohort, experts, languages, seed, tokens = key
        for lo, hi in itertools.combinations("ABCD", 2):
            left, right = group.set_index("ladder", drop=False).loc[lo], group.set_index("ladder", drop=False).loc[hi]
            change = paired_difference(left, right, checkpoint_draws(left, matched_draws),
                                       checkpoint_draws(right, matched_draws), kind="size")
            sizes.append(dict(cohort=cohort, experts=experts, languages=languages, seed=seed,
                              tokens_seen=tokens, ladder_from=lo, ladder_to=hi, **change))
    horizons, sizes = pd.DataFrame(horizons), pd.DataFrame(sizes)
    anchor = horizons[horizons.ladder == "A"]
    if not np.array_equal(anchor[list(COMPARISON_METRICS)], np.zeros((len(anchor), len(COMPARISON_METRICS)))):
        raise ValueError("identically reused A results changed across reports")
    return horizons, sizes


def reference_replay(tables, reference_report, previous_within, points, depth):
    """Check the old analysis numerically, independently of its historical wording."""
    manifest_path = Path(reference_report) / "release_manifest.json"
    manifest = read(manifest_path)
    inputs = [identity(manifest_path)]
    errors = {}
    for name, actual in tables.items():
        relative = f"tables/{name}.parquet"
        path = Path(reference_report) / relative
        entry = {"path": str(path), **manifest["outputs"][relative]}
        verify(entry)
        inputs.append(identity(path))
        expected = pd.read_parquet(path)
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-12, rtol=1e-12)
        numeric = actual.select_dtypes(include="number").columns
        differences = (actual[numeric] - expected[numeric]).abs().max()
        errors[name] = float(differences.max())
    old_path = Path(previous_within) / "checkpoint_metrics.csv"
    old = pd.read_csv(old_path).set_index("id")
    new = points.query("cohort=='common12'").set_index("id")
    for column in (*METRICS, "pooled_entropy", "conditional_entropy", "mean_pair_js_nats", "sparse_raw_nll", "moe_gain_nats"):
        if not np.allclose(new.loc[old.index, column], old[column], atol=1e-12, rtol=0):
            raise ValueError(f"previous appendix replay changed: {column}")
    inputs.append(identity(old_path))
    old_depth = pd.read_csv(Path(previous_within) / "depth_summary.csv").set_index("id")
    actual = depth.query("cohort=='common12'").set_index("id")
    if not np.allclose(actual.loc[old_depth.index, "middle_minus_edges"], old_depth.middle_minus_edges, atol=1e-12, rtol=0):
        raise ValueError("previous relative-depth analysis changed")
    inputs.append(identity(Path(previous_within) / "depth_summary.csv"))
    return {"status": "verified", "maximum_table_replay_errors": errors,
            "previous_common12_checkpoints": len(old),
            "previous_middle_lower_count": int((actual.query("seed==1234").middle_minus_edges < 0).sum())}, inputs


def verify_analysis(output):
    output = Path(output).resolve()
    manifest = read(output / "release_manifest.json")
    if manifest["schema"] != "matched_8b_routing_report/v1" or manifest["status"] != "complete":
        raise ValueError("matched routing report is incomplete")
    for entry in manifest["inputs"] + manifest["code"]:
        verify(entry)
    for relative, entry in manifest["outputs"].items():
        path = (output / relative).resolve()
        if not path.is_relative_to(output):
            raise ValueError("report output escapes its directory")
        verify({"path": str(path), **entry})
    if read(output / "analysis_spec.json") != POLICY:
        raise ValueError("analysis specification changed")
    return {"status": "verified", "output": str(output), "table_rows": manifest["table_rows"]}


def initialize_output(output):
    """Allow our own resumable preparation without overwriting unrelated directories."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        marker = output / "analysis_spec.json"
        names = {p.name for p in output.iterdir()}
        if not marker.exists():
            if not names.issubset({"base_8b", "base_final"}):
                raise ValueError("existing output is not a matched routing preparation")
        elif read(marker) != POLICY or not names.issubset({
                "base_8b", "base_final", "analysis_spec.json", "cache_locations.json",
                "tables", "figures", "verification.json", "findings.json", "README.md"}):
            raise ValueError("existing output differs from this matched routing preparation")
    output.mkdir(parents=True, exist_ok=True)
    write(output / "analysis_spec.json", POLICY)


def run(campaign_path, reference_path, reference_report, previous_within, output, *, cache_root=None):
    from . import matched_figures

    output = Path(output).resolve()
    campaigns = {"8b": load_campaign(campaign_path), "final": load_campaign(reference_path)}
    horizon = campaigns["8b"]["runtime"].get("matched_horizon", {})
    if horizon.get("actual_tokens") != 8000372736 or campaigns["final"]["runtime"].get("matched_horizon"):
        raise ValueError("expected the matched 8B campaign and the original final-endpoint reference")
    if any(output.is_relative_to(Path(c["root"]).resolve()) for c in campaigns.values()):
        raise ValueError("report must live outside sealed campaigns")
    if (output / "release_manifest.json").exists():
        previous = read(output / "release_manifest.json")
        for label, campaign in campaigns.items():
            if previous["campaigns"][label]["sha256"] != sha(Path(campaign["root"]) / "campaign.json"):
                raise ValueError("existing report belongs to different campaigns")
        return verify_analysis(output)
    initialize_output(output)
    cache_root = Path(cache_root).resolve() if cache_root else output
    write(output / "cache_locations.json", {label: str(cache_root / f"base_{label}") for label in campaigns})
    base, audits, draws = {}, {}, {}
    source_inputs = {}
    for label, path in (("8b", campaign_path), ("final", reference_path)):
        base[label], audits[label], inputs, draws[label] = prepare_cache(path, cache_root / f"base_{label}")
        source_inputs.update(inputs)
    enriched = {label: enrich_panel(campaigns[label], base[label]) for label in campaigns}
    replay, reference_inputs = reference_replay(base["final"], reference_report, previous_within,
                                               enriched["final"][0], enriched["final"][3])
    tables = {}
    for label, (points, language, layers, depth) in enriched.items():
        coverage, interactions, associations = within_panel(points, language, base[label]["coverage_contrasts"], draws[label])
        for name, frame in (("checkpoint_metrics", points), ("language_metrics", language),
                            ("layer_metrics", layers), ("depth_summary", depth),
                            ("coverage_contrasts", coverage), ("routing_interactions", interactions),
                            ("paired_change_associations", associations)):
            tables[f"{label}_{name}"] = frame
    horizons, sizes = compare_panels(enriched["8b"][0], enriched["final"][0], draws["8b"], draws["final"])
    tables.update(horizon_changes=horizons, matched_size_contrasts=sizes,
                  padding_impact=base["8b"]["padding_impact"],
                  checkpoint_loss_associations=base["8b"]["loss_associations"])
    for label in ("8b", "final"):
        if len(tables[f"{label}_checkpoint_metrics"]) != 72 or len(tables[f"{label}_coverage_contrasts"]) != 52:
            raise ValueError("incomplete fixed-cohort analysis panel")
        if len(tables[f"{label}_depth_summary"].query("seed==1234 and cohort=='common12'")) != 36:
            raise ValueError("incomplete primary depth panel")
    if len(horizons) != 72 or len(sizes) != 90:
        raise ValueError("incomplete horizon/size comparison grid")
    directory = output / "tables"
    directory.mkdir(exist_ok=True)
    for name, frame in tables.items():
        frame.to_parquet(directory / f"{name}.parquet", index=False)
        frame.to_csv(directory / f"{name}.csv", index=False, float_format="%.17g")
    write(output / "verification.json", {"status": "verified", "base_audits": audits,
          "reference_replay": replay, "reused_A_horizon_changes": "exactly zero",
          "size_contrasts": len(sizes), "horizon_contrasts": len(horizons)})
    matched_figures.render(tables, output)
    matched_figures.findings(tables, audits, replay, output)
    for label in ("8b", "final"):
        path = cache_root / f"base_{label}/cache_manifest.json"
        source_inputs[str(path)] = identity(path)
    source_inputs.update({e["path"]: e for e in reference_inputs})
    for entry in source_inputs.values():
        verify(entry)
    code_paths = [Path(__file__), Path(matched_figures.__file__),
                  Path(__file__).with_name("reporting.py"), Path(__file__).with_name("analysis.py"),
                  Path(__file__).with_name("campaign.py"), Path(__file__).with_name("matched.py"),
                  Path(__file__).with_name("report_figures.py")]
    import matplotlib
    import pyarrow
    import scipy
    manifest = {"schema": "matched_8b_routing_report/v1", "status": "complete",
        "campaigns": {k: identity(Path(v["root"]) / "campaign.json") for k, v in campaigns.items()},
        "inputs": sorted(source_inputs.values(), key=lambda e: e["path"]),
        "code": [identity(p) for p in code_paths],
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
                        "pyarrow": pyarrow.__version__, "scipy": scipy.__version__,
                        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}},
        "command": [sys.executable, *sys.argv],
        "table_rows": {k: len(v) for k, v in tables.items()},
        "outputs": {str(p.relative_to(output)): {"sha256": sha(p), "size_bytes": p.stat().st_size}
                    for p in sorted(output.rglob("*")) if p.is_file()}}
    write(output / "release_manifest.json", manifest)
    return verify_analysis(output)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reference-report", type=Path)
    parser.add_argument("--previous-within", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, help="Optional existing verified base-report cache directory")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        result = verify_analysis(args.output)
    else:
        if not all((args.campaign, args.reference, args.reference_report, args.previous_within)):
            parser.error("all campaign and reference paths are required for analysis")
        result = run(args.campaign, args.reference, args.reference_report, args.previous_within, args.output, cache_root=args.cache_root)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
