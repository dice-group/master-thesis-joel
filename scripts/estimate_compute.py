#!/usr/bin/env python3
"""Estimate theoretical compute and wall-clock time for pilot manifest rows."""

from __future__ import annotations

import argparse
from pathlib import Path

from pilot_common import FULL_TOKENS, read_csv, theoretical_flops, write_csv


def _throughput_lookup(path: Path | None) -> dict[tuple[int, int, int], float]:
    if path is None or not path.exists():
        return {}
    out: dict[tuple[int, int, int], float] = {}
    for row in read_csv(path):
        raw = str(row.get("T_tok_s", row.get("global_tokens_per_sec", ""))).strip()
        if not raw:
            continue
        try:
            tok_s = float(raw)
        except ValueError:
            continue
        if tok_s <= 0:
            continue
        out[(int(row["N_act_target"]), int(row["R"]), int(row["k"]))] = tok_s
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("configs/run_manifests/manifest_pilot.csv"))
    parser.add_argument("--throughput", type=Path, default=Path("reports/throughput_benchmarks.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/compute_estimates.csv"))
    parser.add_argument("--num-gpus", type=int, default=1)
    args = parser.parse_args()

    throughput = _throughput_lookup(args.throughput)
    rows = []
    for row in read_csv(args.manifest):
        n_act = int(row["N_act_target"])
        r = int(row["R"])
        topk = int(row["k"])
        dmax = int(row.get("D_max") or FULL_TOKENS)
        tok_s = throughput.get((n_act, r, topk))
        wall = dmax / (tok_s * 3600.0) if tok_s else ""
        gpu_hours = wall * args.num_gpus if tok_s else ""
        rows.append(
            {
                "run_id": row["run_id"],
                "N_act_target": n_act,
                "K": row["K"],
                "R": r,
                "k": topk,
                "D_max": dmax,
                "N_total": row.get("n_total_nonemb", ""),
                "T_tok_s": tok_s if tok_s else "",
                "h_wall": wall,
                "h_GPU": gpu_hours,
                "C_theory": theoretical_flops(n_act, dmax),
                "throughput_status": "measured" if tok_s else "pending_benchmark",
                "launch_full": row.get("launch_full", ""),
                "launch_initial": row.get("launch_initial", ""),
                "launch_smoke": row.get("launch_smoke", ""),
                "config_path": row["config_path"],
            }
        )
    write_csv(args.output, rows)
    print(f"Wrote {args.output} with {len(rows)} rows")
    if not throughput:
        print("No measured throughput found yet; wall-clock fields are pending.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
