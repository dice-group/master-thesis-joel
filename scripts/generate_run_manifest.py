#!/usr/bin/env python3
"""Generate the 60-row pilot manifest with selected full/initial/smoke flags."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pilot_common import (
    EXPANSION_RATES,
    FULL_CHECKPOINTS,
    FULL_TOKENS,
    INITIAL_CHECKPOINTS,
    INITIAL_TOKENS,
    LANGUAGE_COUNTS,
    N_ACT_TARGETS,
    SMOKE_CHECKPOINTS,
    SMOKE_TOKENS,
    TOKENIZER_ID,
    TOPKS,
    is_initial,
    is_selected_full,
    is_smoke,
    physical_experts,
    read_csv,
    run_id,
    target_label,
    write_csv,
)


def _selected_architectures(path: Path) -> dict[int, dict[str, str]]:
    rows = read_csv(path)
    selected: dict[int, dict[str, str]] = {}
    for row in rows:
        if str(row.get("selected_for_generation", "")).lower() != "true":
            continue
        selected[int(row["target_n_act_nonemb"])] = row
    return selected


def _phase_budget(smoke: bool, initial: bool) -> int:
    if smoke:
        return SMOKE_TOKENS
    if initial:
        return INITIAL_TOKENS
    return FULL_TOKENS


def _phase_checkpoints(smoke: bool, initial: bool) -> list[int]:
    if smoke:
        return SMOKE_CHECKPOINTS
    if initial:
        return INITIAL_CHECKPOINTS
    return FULL_CHECKPOINTS


def build_manifest(parameter_matching: Path) -> list[dict]:
    arches = _selected_architectures(parameter_matching)
    rows: list[dict] = []
    for n_act in N_ACT_TARGETS:
        if n_act not in arches:
            raise SystemExit(f"Missing selected architecture for target {n_act} in {parameter_matching}")
        arch = arches[n_act]
        for language_count in LANGUAGE_COUNTS:
            for expansion_rate in EXPANSION_RATES:
                topks = [1] if expansion_rate == 1 else TOPKS
                for topk in topks:
                    full = is_selected_full(n_act, language_count, expansion_rate, topk)
                    smoke = is_smoke(n_act, language_count, expansion_rate, topk)
                    initial = is_initial(n_act, language_count, expansion_rate, topk)
                    rid = run_id(n_act, language_count, expansion_rate, topk)
                    phase_budget = _phase_budget(smoke, initial)
                    rows.append(
                        {
                            "run_id": rid,
                            "N_act_target": n_act,
                            "target_label": target_label(n_act),
                            "K": language_count,
                            "R": expansion_rate,
                            "k": topk,
                            "E_phys": physical_experts(expansion_rate, topk),
                            "D_max": FULL_TOKENS,
                            "D_smoke": SMOKE_TOKENS,
                            "D_initial": INITIAL_TOKENS,
                            "phase_token_budget": phase_budget,
                            "checkpoints_full": json.dumps(FULL_CHECKPOINTS),
                            "checkpoints_initial": json.dumps(INITIAL_CHECKPOINTS),
                            "checkpoints_smoke": json.dumps(SMOKE_CHECKPOINTS),
                            "phase_checkpoints": json.dumps(_phase_checkpoints(smoke, initial)),
                            "launch": str(full).lower(),
                            "launch_full": str(full).lower(),
                            "launch_initial": str(initial).lower(),
                            "launch_smoke": str(smoke).lower(),
                            "representative_throughput": str(
                                (topk == 1 and expansion_rate in EXPANSION_RATES)
                                or (n_act == 150_000_000 and language_count == 200 and (expansion_rate, topk) in {(16, 2), (16, 4), (32, 2), (32, 4)})
                            ).lower(),
                            "real_dataloader_benchmark": str(n_act == 150_000_000 and language_count == 200 and expansion_rate == 32 and topk == 1).lower(),
                            "tokenizer_id": TOKENIZER_ID,
                            "mixture_id": f"K{language_count}_s03",
                            "mixture_path": f"data/language_mixtures/K{language_count}_s03.json",
                            "config_path": f"configs/generated/{rid}.json",
                            "profile": rid,
                            "num_layers": arch["num_layers"],
                            "hidden_size": arch["hidden_size"],
                            "ffn_hidden_size": arch["ffn_hidden_size"],
                            "num_attention_heads": arch["num_attention_heads"],
                            "head_dim": arch["head_dim"],
                            "n_act_nonemb_matched": arch["n_act_nonemb"],
                            "parameter_match_relative_error": arch["relative_error"],
                            "constant_active_topk": "true",
                        }
                    )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=int, nargs="+", default=N_ACT_TARGETS)
    parser.add_argument("--languages", type=int, nargs="+", default=LANGUAGE_COUNTS)
    parser.add_argument("--expansion-rates", type=int, nargs="+", default=EXPANSION_RATES)
    parser.add_argument("--main-topk", type=int, default=1)
    parser.add_argument("--ablate-topk", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--ablate-target-nact", type=int, default=150_000_000)
    parser.add_argument("--ablate-k", type=int, nargs="+", default=[72, 200])
    parser.add_argument("--ablate-expansion-rates", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--dmax", type=int, default=FULL_TOKENS)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=FULL_CHECKPOINTS)
    parser.add_argument("--parameter-matching", type=Path, default=Path("reports/parameter_matching.csv"))
    parser.add_argument("--output", type=Path, default=Path("configs/run_manifests/manifest_pilot.csv"))
    args = parser.parse_args()

    rows = build_manifest(args.parameter_matching)
    write_csv(args.output, rows)
    print(f"Wrote {args.output} with {len(rows)} rows")
    print(f"launch_full={sum(row['launch_full'] == 'true' for row in rows)}")
    print(f"launch_initial={sum(row['launch_initial'] == 'true' for row in rows)}")
    print(f"launch_smoke={sum(row['launch_smoke'] == 'true' for row in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
