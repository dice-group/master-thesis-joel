"""Stage 3 evaluation: per-language bits per UTF-8 byte, tier aggregation and gates.

Scoring reuses :mod:`multilingual_megatron.pipeline.stages.final_loss.raw_byte_checkpoint_eval`
(each model under its own tokenizer, EOD/pad targets excluded, NLL divided by
the exact NFC UTF-8 bytes of the sealed selection). This module writes its
inputs from a :mod:`.pretokenize` data manifest and aggregates its results.

Aggregation: equal-language mean BPB per tier, script and cohort. Arm-vs-
baseline deltas are paired by language; CIs come from a bootstrap over the
languages of each group (languages are the sampled unit of the claim).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.pipeline.stages.final_loss.raw_byte_checkpoint_eval import (
    BYTE_EVALUATION_SPEC_SCHEMA,
)

TIERS = ("high", "mid", "low", "very_low")


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=False, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- scoring inputs


def write_eval_inputs(data_manifest_path: Path, eval_set: str, out_dir: Path) -> dict[str, Path]:
    """Tokenized and raw-byte manifests for one (arm, eval set), in the evaluator's format."""
    manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    split = manifest["evaluation_sets"][eval_set]
    languages = split["languages"]
    by_language: dict[str, list[str]] = {l: [] for l in languages}
    for prefix in split["prefixes"]:
        by_language[Path(prefix).name.split("_text_document")[0]].append(prefix)
    artifacts = _artifacts_by_prefix(data_manifest_path)
    tokenized = {
        "format": "megatron_gpt",
        "source_data_manifest": {"path": str(data_manifest_path), "sha256": _sha256_file(data_manifest_path)},
        "eval_set": eval_set,
        "splits": {
            "validation": {
                "prefixes_by_language": by_language,
                "prefix_artifacts_by_language": {l: [artifacts[p] for p in by_language[l]] for l in languages},
            }
        },
    }
    raw = {
        "eval_set": eval_set,
        "expected_language_count": len(languages),
        "languages": {l: {"normalized_utf8_bytes": split["utf8_bytes_per_language"][l]} for l in languages},
    }
    paths = {"tokenized": out_dir / f"{eval_set}_tokenized_manifest.json", "raw": out_dir / f"{eval_set}_raw_manifest.json"}
    _write_json(paths["tokenized"], tokenized)
    _write_json(paths["raw"], raw)
    return paths


def _artifacts_by_prefix(data_manifest_path: Path) -> dict[str, dict]:
    """Prefix identities recorded by the pretokenize ranks next to the data manifest."""
    out = {}
    for result in sorted((data_manifest_path.parent / "ranks").glob("rank_*/result.json")):
        for item in json.loads(result.read_text(encoding="utf-8"))["items"]:
            for artifact in item["prefix_artifacts"]:
                out[artifact["prefix"]] = artifact
    return out


def write_spec(
    *,
    path: Path,
    run_id: str,
    recipe_name: str,
    recipe_overrides: Sequence[str],
    model_contract: Mapping[str, Any],
    checkpoint_root: Path,
    checkpoint_step: int,
    data_manifest_path: Path,
    eval_inputs: Mapping[str, Path],
    output_dir: Path,
    sequence_length: int,
    eval_micro_batch_size: int,
    vocab_size: int,
    special_token_ids: Sequence[int],
    context_token_id: int,
    require_moe_routing_diagnostics: bool,
) -> Path:
    manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    spec: dict[str, Any] = {
        "schema": BYTE_EVALUATION_SPEC_SCHEMA,
        "run_id": run_id,
        "contract_sha256": _canonical_sha256({"recipe": recipe_name, "overrides": list(recipe_overrides), "model": dict(model_contract)}),
        "recipe_name": recipe_name,
        "recipe_overrides": list(recipe_overrides),
        "require_moe_routing_diagnostics": require_moe_routing_diagnostics,
        "model_contract": dict(model_contract),
        "output_dir": str(output_dir),
        "checkpoint": {"root": str(checkpoint_root), "step": int(checkpoint_step)},
        "sequence_length": int(sequence_length),
        "eval_micro_batch_size": int(eval_micro_batch_size),
        "tokenizer": {
            "type": manifest["tokenizer_type"],
            "model": manifest["tokenizer_model"],
            "model_sha256": manifest["tokenizer_sha256"],
            "vocab_size": int(vocab_size),
            "context_token_id": int(context_token_id),
            "special_token_ids": sorted(int(i) for i in special_token_ids),
        },
        "validation_data_manifest": {"path": str(eval_inputs["tokenized"]), "sha256": _sha256_file(eval_inputs["tokenized"])},
        "raw_validation_manifest": {"path": str(eval_inputs["raw"]), "sha256": _sha256_file(eval_inputs["raw"])},
    }
    spec["spec_payload_sha256"] = _canonical_sha256(spec)
    _write_json(path, spec)
    return path


def load_bpb(result_path: Path) -> dict[str, float]:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("status") != "complete":
        raise ValueError(f"{result_path}: evaluation is not complete")
    return {l: float(row["bits_per_utf8_byte"]) for l, row in result["languages"].items()}


# ---------------------------------------------------------------- aggregation


def _groups(languages: Sequence[str], inventory: Mapping[str, Mapping[str, str]]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {"all": list(languages)}
    for l in languages:
        row = inventory[l]
        for key in (f"tier={row['resource_tier']}", f"cohort={row['cohort']}", f"script={l.split('_', 1)[1]}"):
            groups.setdefault(key, []).append(l)
    groups["tier=low+very_low"] = groups.get("tier=low", []) + groups.get("tier=very_low", [])
    return {k: sorted(v) for k, v in groups.items()}


def paired_bootstrap(
    arm: Mapping[str, float], base: Mapping[str, float], languages: Sequence[str], *, reps: int = 10000, seed: int = 0
) -> dict[str, float]:
    """Relative change of the equal-language mean BPB (arm/base - 1), with a 95% CI over languages."""
    langs = list(languages)
    point = statistics.fmean(arm[l] for l in langs) / statistics.fmean(base[l] for l in langs) - 1.0
    rng = random.Random(seed)
    draws = []
    for _ in range(reps):
        sample = [langs[rng.randrange(len(langs))] for _ in langs]
        draws.append(statistics.fmean(arm[l] for l in sample) / statistics.fmean(base[l] for l in sample) - 1.0)
    draws.sort()
    return {"relative_change": point, "ci_low": draws[int(0.025 * reps)], "ci_high": draws[int(0.975 * reps) - 1], "languages": len(langs)}


def compare(
    results: Mapping[str, Mapping[str, float]],
    baseline: str,
    inventory: Mapping[str, Mapping[str, str]],
    *,
    seed_sigma: float | None = None,
    gain_threshold: float = 0.02,
    high_tier_tolerance: float = 0.005,
) -> dict[str, Any]:
    """Group means, paired deltas against ``baseline`` and the Stage 3 win criterion per arm.

    Negative relative change is better (fewer bits per byte). ``seed_sigma`` is the
    seed standard deviation of the low+very-low relative change, when measured.
    """
    languages = sorted(set.intersection(*(set(r) for r in results.values())))
    groups = _groups(languages, inventory)
    means = {arm: {g: statistics.fmean(r[l] for l in ls) for g, ls in groups.items()} for arm, r in results.items()}
    out: dict[str, Any] = {"baseline": baseline, "languages": len(languages), "group_means": means, "arms": {}}
    for arm, r in results.items():
        if arm == baseline:
            continue
        deltas = {g: paired_bootstrap(r, results[baseline], ls) for g, ls in groups.items() if len(ls) >= 2}
        tail = deltas["tier=low+very_low"]
        high = deltas.get("tier=high")
        gates = {
            "tail_gain_at_least_threshold": -tail["relative_change"] >= gain_threshold,
            "tail_ci_excludes_zero": tail["ci_high"] < 0,
            "tail_gain_exceeds_3_sigma_seed": None if seed_sigma is None else -tail["relative_change"] > 3 * seed_sigma,
            "high_tier_within_tolerance": high is None or high["relative_change"] <= high_tier_tolerance,
        }
        out["arms"][arm] = {
            "deltas": deltas,
            "gates": gates,
            "wins": all(v is not False for v in gates.values()) and gates["tail_gain_exceeds_3_sigma_seed"] is not None,
        }
    return out


def report_markdown(comparison: Mapping[str, Any]) -> str:
    arms = list(comparison["group_means"])
    rows = [g for g in ("all", *(f"tier={t}" for t in TIERS), "tier=low+very_low", "cohort=k200", "cohort=k500_addition")
            if g in comparison["group_means"][arms[0]]]
    lines = ["| Group | " + " | ".join(arms) + " |", "|---|" + "---:|" * len(arms)]
    for g in rows:
        cells = []
        for arm in arms:
            mean = comparison["group_means"][arm][g]
            delta = comparison["arms"].get(arm, {}).get("deltas", {}).get(g)
            cells.append(f"{mean:.4f}" + (f" ({100 * delta['relative_change']:+.2f}%)" if delta else ""))
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    lines.append("")
    for arm, row in comparison["arms"].items():
        lines.append(f"- `{arm}` vs `{comparison['baseline']}`: " + ", ".join(f"{k}={v}" for k, v in row["gates"].items()) + f"; wins={row['wins']}")
    return "\n".join(lines) + "\n"


def _inventory(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return {row["language"]: row for row in csv.DictReader(f)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    inputs = sub.add_parser("inputs", help="write evaluator manifests for an arm's data manifest")
    inputs.add_argument("--data-manifest", required=True, type=Path)
    inputs.add_argument("--eval-set", required=True, choices=("web", "flores"))
    inputs.add_argument("--out-dir", required=True, type=Path)
    comp = sub.add_parser("compare", help="aggregate byte_validation_result.json files")
    comp.add_argument("--result", action="append", required=True, help="ARM=path/to/byte_validation_result.json")
    comp.add_argument("--baseline", required=True)
    comp.add_argument("--inventory", required=True, type=Path)
    comp.add_argument("--seed-sigma", type=float, default=None)
    comp.add_argument("--gain-threshold", type=float, default=0.02)
    comp.add_argument("--high-tier-tolerance", type=float, default=0.005)
    comp.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "inputs":
        print(json.dumps({k: str(v) for k, v in write_eval_inputs(args.data_manifest, args.eval_set, args.out_dir).items()}))
    else:
        results = {item.split("=", 1)[0]: load_bpb(Path(item.split("=", 1)[1])) for item in args.result}
        comparison = compare(
            results,
            args.baseline,
            _inventory(args.inventory),
            seed_sigma=args.seed_sigma,
            gain_threshold=args.gain_threshold,
            high_tier_tolerance=args.high_tier_tolerance,
        )
        _write_json(args.out, comparison)
        args.out.with_suffix(".md").write_text(report_markdown(comparison), encoding="utf-8")
        print(report_markdown(comparison))


if __name__ == "__main__":
    main()
