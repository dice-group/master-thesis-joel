#!/usr/bin/env python3
"""Validate the thesis Switch/SwiGLU scaling-law grid.

This checks the proposal grid encoded in ``pipeline_tools.scaling_registry``:
four active-parameter ladders times expert counts ``E={1,4,16,32}``, using a
64k vocabulary, untied input/output embeddings, top-1 Switch routing, and
SwiGLU experts in every block.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline_tools.scaling_registry import THESIS_SWITCH_EXPERT_COUNTS, THESIS_SWITCH_LADDERS, scaling_recipe


def _params(*, layers: int, hidden: int, ffn: int, vocab: int, experts: int) -> tuple[int, int]:
    embedding = 2 * vocab * hidden
    attn = 4 * hidden * hidden
    norms = 2 * hidden
    expert = 3 * hidden * ffn
    active = embedding + layers * (attn + expert + norms)
    total = embedding + layers * (attn + experts * expert + norms)
    return total, active


def _rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ladder_key, spec in THESIS_SWITCH_LADDERS.items():
        for experts in THESIS_SWITCH_EXPERT_COUNTS:
            scale = f"thesis_{ladder_key}_e{experts}"
            recipe = scaling_recipe("thesis_switch_swiglu", scale)
            total, active = _params(
                layers=int(spec["num_layers"]),
                hidden=int(spec["hidden_size"]),
                ffn=int(spec["ffn_hidden_size"]),
                vocab=int(spec["vocab_size"]),
                experts=experts,
            )
            if total != recipe.estimated_total_params or active != recipe.estimated_active_params:
                raise SystemExit(
                    f"Parameter mismatch for {scale}: expected total/active {total}/{active}, "
                    f"registry has {recipe.estimated_total_params}/{recipe.estimated_active_params}"
                )
            rows.append(
                {
                    "scale_label": scale,
                    "ladder": spec["thesis_ladder"],
                    "experts": experts,
                    "layers": spec["num_layers"],
                    "hidden": spec["hidden_size"],
                    "heads": spec["num_attention_heads"],
                    "ffn_hidden": spec["ffn_hidden_size"],
                    "seq_length": spec["seq_length"],
                    "vocab_size": spec["vocab_size"],
                    "active_params": active,
                    "stored_params": total,
                    "stored_to_active": f"{total / active:.3f}",
                    "checkpoints": ",".join(str(x) for x in spec["checkpoint_token_budgets"]),
                    "max_token_budget": spec["max_token_budget"],
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Thesis Switch/SwiGLU Scaling Grid",
        "",
        "Encoded proposal grid for Stage 1 multilingual MoE scaling-law runs.",
        "",
        "| scale | ladder | E | layers | hidden | heads | ffn | active params | stored params | checkpoints |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| {scale_label} | {ladder} | {experts} | {layers} | {hidden} | {heads} | "
            "{ffn_hidden} | {active_params} | {stored_params} | {checkpoints} |".format(**row)
        )
    lines.append("")
    lines.append(f"Total trajectories with K={{1,16,50,200}}: {len(rows) * 4}")
    lines.append("Total checkpoint observations: 400")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args()

    rows = _rows()
    if args.csv:
        _write_csv(args.csv, rows)
    if args.markdown:
        _write_markdown(args.markdown, rows)
    if not args.csv and not args.markdown:
        for row in rows:
            print(
                f"{row['scale_label']}: active={row['active_params']} stored={row['stored_params']} "
                f"checkpoints={row['checkpoints']}"
            )


if __name__ == "__main__":
    main()
