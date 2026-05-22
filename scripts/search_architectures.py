#!/usr/bin/env python3
"""Search small decoder-only skeletons for active-parameter targets."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from pilot_common import ARCH_TARGETS, TOKENIZER_VOCAB_SIZE, write_csv


LAYERS = [8, 10, 12, 16, 20, 24, 28, 32]
HIDDEN_SIZES = [384, 512, 640, 768, 896, 1024, 1280, 1536]
FFN_RATIOS = [2.67, 3.0, 4.0]
HEAD_DIMS = [64, 80, 128]


def _round_to_multiple(value: float, multiple: int) -> int:
    return max(multiple, int(round(value / multiple) * multiple))


def swiglu_nonemb_active(num_layers: int, hidden_size: int, ffn_hidden_size: int) -> int:
    attention = 4 * hidden_size * hidden_size
    swiglu_ffn = 3 * hidden_size * ffn_hidden_size
    norms = 2 * hidden_size
    return int(num_layers * (attention + swiglu_ffn + norms))


def candidate_rows(targets: list[int], tolerance: float, relaxed_tolerance: float) -> list[dict]:
    rows: list[dict] = []
    for target in targets:
        target_rows: list[dict] = []
        for layers in LAYERS:
            for hidden in HIDDEN_SIZES:
                for head_dim in HEAD_DIMS:
                    if hidden % head_dim != 0:
                        continue
                    heads = hidden // head_dim
                    for ratio in FFN_RATIOS:
                        ffn = _round_to_multiple(hidden * ratio, 64)
                        n_active = swiglu_nonemb_active(layers, hidden, ffn)
                        rel_error = abs(n_active - target) / target
                        if rel_error > relaxed_tolerance:
                            continue
                        total_incl_shared = n_active + TOKENIZER_VOCAB_SIZE * hidden
                        total_incl_unshared = n_active + 2 * TOKENIZER_VOCAB_SIZE * hidden
                        target_rows.append(
                            {
                                "target_n_act_nonemb": target,
                                "status": "within_3pct" if rel_error <= tolerance else "within_5pct_relaxed",
                                "relative_error": rel_error,
                                "num_layers": layers,
                                "hidden_size": hidden,
                                "ffn_hidden_size": ffn,
                                "ffn_ratio": ratio,
                                "num_attention_heads": heads,
                                "head_dim": head_dim,
                                "num_query_groups": heads,
                                "n_act_nonemb": n_active,
                                "n_total_nonemb_dense": n_active,
                                "n_total_incl_emb_shared": total_incl_shared,
                                "n_total_incl_emb_unshared": total_incl_unshared,
                                "vocab_size": TOKENIZER_VOCAB_SIZE,
                                "activation": "SwiGLU",
                                "constant_active_topk": True,
                                "count_source": "analytic_swiglu_prefilter",
                                "implementation_count_required": True,
                            }
                        )
        target_rows.sort(key=lambda row: (row["relative_error"], row["num_layers"], row["hidden_size"]))
        for rank, row in enumerate(target_rows[:10], start=1):
            row = dict(row)
            row["rank_for_target"] = rank
            row["selected_for_generation"] = rank == 1
            rows.append(row)
        if not target_rows:
            rows.append(
                {
                    "target_n_act_nonemb": target,
                    "status": "no_candidate_within_relaxed_tolerance",
                    "relative_error": "",
                    "selected_for_generation": False,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=int, nargs="+", default=ARCH_TARGETS)
    parser.add_argument("--tolerance", type=float, default=0.03)
    parser.add_argument("--relaxed-tolerance", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=Path("reports/parameter_matching.csv"))
    args = parser.parse_args()

    rows = candidate_rows(args.targets, args.tolerance, max(args.relaxed_tolerance, args.tolerance))
    write_csv(args.output, rows)
    selected = [row for row in rows if str(row.get("selected_for_generation")) == "True" or row.get("selected_for_generation") is True]
    if len(selected) < len(args.targets):
        missing = sorted(set(args.targets) - {int(row["target_n_act_nonemb"]) for row in selected})
        raise SystemExit(f"Missing selected architecture(s) for targets: {missing}")
    print(f"Wrote {args.output} with {len(rows)} candidate rows; selected {len(selected)} skeletons")
    for row in selected:
        print(
            "selected",
            row["target_n_act_nonemb"],
            f"L={row['num_layers']}",
            f"d={row['hidden_size']}",
            f"dff={row['ffn_hidden_size']}",
            f"heads={row['num_attention_heads']}",
            f"err={float(row['relative_error']):.4f}",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
