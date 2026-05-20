#!/usr/bin/env python3
"""Generate fixed K12/K72/K200 language mixtures for the pilot study."""

from __future__ import annotations

import argparse
from pathlib import Path

from pilot_common import (
    DEFAULT_FINEWEB_DISTRIBUTION,
    DEFAULT_LANGUAGE_GROUPINGS,
    FULL_CHECKPOINTS,
    INITIAL_CHECKPOINTS,
    LANGUAGE_COUNTS,
    SMOKE_CHECKPOINTS,
    flatten_language_grouping,
    load_fineweb_unique_tokens,
    mkdir,
    relpath,
    write_csv,
    write_json,
)


def _budgets() -> list[int]:
    return sorted(set(SMOKE_CHECKPOINTS + INITIAL_CHECKPOINTS + FULL_CHECKPOINTS))


def build_mixture(*, k: int, grouping_path: Path, distribution_path: Path, smoothing: float) -> dict:
    languages = flatten_language_grouping(grouping_path)
    fineweb = load_fineweb_unique_tokens(distribution_path)
    weights = []
    for item in languages:
        stats = fineweb.get(item["language"], {})
        u_l = int(stats.get("U_l", 0) or 0)
        weights.append(u_l ** smoothing if u_l > 0 else 0.0)
    denom = sum(weights)
    if denom <= 0:
        raise SystemExit(f"No FineWeb train-token mass found for {grouping_path}")

    payload_languages = []
    budgets = _budgets()
    for item, weight in zip(languages, weights):
        stats = fineweb.get(item["language"], {})
        u_l = int(stats.get("U_l", 0) or 0)
        p_l = float(weight / denom)
        d_by_budget = {str(budget): p_l * budget for budget in budgets}
        r_by_budget = {str(budget): (d_by_budget[str(budget)] / u_l if u_l > 0 else None) for budget in budgets}
        payload_languages.append(
            {
                "language": item["language"],
                "group_id": item["group_id"],
                "name": item.get("name") or stats.get("name", ""),
                "family": item.get("family") or stats.get("family", ""),
                "resource_availability": item.get("resource_availability") or stats.get("resource_availability", ""),
                "subset": item.get("subset", item["language"]),
                "U_l_unique_token_proxy_words": u_l,
                "documents": int(stats.get("documents", 0) or 0),
                "utf8_bytes": int(stats.get("utf8_bytes", 0) or 0),
                "p_l": p_l,
                "D_l_by_budget": d_by_budget,
                "r_l_by_budget": r_by_budget,
                "missing_fineweb_train_mass": u_l <= 0,
                "high_repetition_at_16b": bool((r_by_budget[str(16_000_000_000)] or 0.0) > 1.0),
            }
        )
    return {
        "schema_version": 1,
        "mixture_id": f"K{k}_s{str(smoothing).replace('.', '')}",
        "K": k,
        "smoothing_exponent": smoothing,
        "language_grouping_path": relpath(grouping_path),
        "fineweb_distribution_path": relpath(distribution_path),
        "unique_token_proxy": "FineWeb2 train split words column",
        "budgets": budgets,
        "languages": payload_languages,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoothing", type=float, default=0.3)
    parser.add_argument("--distribution", type=Path, default=DEFAULT_FINEWEB_DISTRIBUTION)
    parser.add_argument("--output-dir", type=Path, default=Path("data/language_mixtures"))
    parser.add_argument("--summary", type=Path, default=Path("reports/language_mixture_summary.csv"))
    args = parser.parse_args()

    rows = []
    mkdir(args.output_dir)
    for k in LANGUAGE_COUNTS:
        payload = build_mixture(
            k=k,
            grouping_path=DEFAULT_LANGUAGE_GROUPINGS[k],
            distribution_path=args.distribution,
            smoothing=args.smoothing,
        )
        suffix = str(args.smoothing).replace(".", "")
        out_path = args.output_dir / f"K{k}_s{suffix}.json"
        write_json(out_path, payload)
        for lang in payload["languages"]:
            rows.append(
                {
                    "mixture_id": payload["mixture_id"],
                    "K": k,
                    "language": lang["language"],
                    "group_id": lang["group_id"],
                    "U_l_unique_token_proxy_words": lang["U_l_unique_token_proxy_words"],
                    "p_l": lang["p_l"],
                    "D_l_50M": lang["D_l_by_budget"]["50000000"],
                    "r_l_50M": lang["r_l_by_budget"]["50000000"],
                    "D_l_500M": lang["D_l_by_budget"]["500000000"],
                    "r_l_500M": lang["r_l_by_budget"]["500000000"],
                    "D_l_16B": lang["D_l_by_budget"]["16000000000"],
                    "r_l_16B": lang["r_l_by_budget"]["16000000000"],
                    "high_repetition_at_16b": lang["high_repetition_at_16b"],
                    "missing_fineweb_train_mass": lang["missing_fineweb_train_mass"],
                }
            )
        print(f"Wrote {out_path} ({len(payload['languages'])} languages)")
    write_csv(args.summary, rows)
    print(f"Wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
