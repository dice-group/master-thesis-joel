#!/usr/bin/env python3
"""Summarize Megatron Bridge per-step throughput from run logs."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path


ITER_RE = re.compile(
    r"iteration\s+(?P<step>\d+)/\s*(?P<total>\d+).*?"
    r"elapsed time per iteration \(ms\): (?P<ms>[0-9.]+).*?"
    r"global batch size:\s+(?P<gbs>\d+)"
)
PARAM_RE = re.compile(r"Total number of parameters in billions: (?P<params>[0-9.]+)")
MEM_RE = re.compile(r"mem-max-reserved-gigabytes: (?P<mem>[0-9.]+)")


def _parse_log(path: Path) -> tuple[list[tuple[int, float, int]], float | None, float | None]:
    text = path.read_text(encoding="utf-8", errors="replace")
    steps = [
        (int(match.group("step")), float(match.group("ms")), int(match.group("gbs")))
        for match in ITER_RE.finditer(text)
    ]
    params = [float(match.group("params")) for match in PARAM_RE.finditer(text)]
    mems = [float(match.group("mem")) for match in MEM_RE.finditer(text)]
    return steps, (params[-1] if params else None), (max(mems) if mems else None)


def summarize(manifest_path: Path, output_csv: Path, *, stable_last_n: int) -> list[dict[str, object]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    for run in manifest.get("runs", []):
        run_id = str(run["run_id"])
        steps, params_b, max_reserved_gb = _parse_log(Path(run["log_path"]))
        if not steps:
            raise SystemExit(f"No iteration timings found for run: {run_id}")
        window = steps[-stable_last_n:]
        avg_ms = statistics.mean(ms for _, ms, _ in window)
        median_ms = statistics.median(ms for _, ms, _ in window)
        min_ms = min(ms for _, ms, _ in window)
        max_ms = max(ms for _, ms, _ in window)
        global_batch_size = int(window[-1][2])
        seq_length = int(run["seq_length"])
        tokens_per_step = global_batch_size * seq_length
        rows.append(
            {
                "run_id": run_id,
                "recipe": run["recipe"],
                "params_b": params_b if params_b is not None else "",
                "global_batch_size": global_batch_size,
                "seq_length": seq_length,
                "tokens_per_step": tokens_per_step,
                "steps_parsed": len(steps),
                "window_start_step": window[0][0],
                "window_end_step": window[-1][0],
                "avg_step_ms_last_window": round(avg_ms, 3),
                "median_step_ms_last_window": round(median_ms, 3),
                "min_step_ms_last_window": round(min_ms, 3),
                "max_step_ms_last_window": round(max_ms, 3),
                "tokens_per_sec_avg_last_window": round(tokens_per_step / (avg_ms / 1000.0), 2),
                "tokens_per_sec_median_last_window": round(tokens_per_step / (median_ms / 1000.0), 2),
                "max_reserved_gb": max_reserved_gb if max_reserved_gb is not None else "",
            }
        )
    rows.sort(key=lambda row: float(row["tokens_per_sec_avg_last_window"]), reverse=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["run_id"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--stable-last-n", type=int, default=10)
    args = parser.parse_args()
    rows = summarize(args.manifest, args.output_csv, stable_last_n=max(1, int(args.stable_last_n)))
    print(f"[OK] output_csv={args.output_csv}")
    for row in rows:
        print(
            f"{row['run_id']}: "
            f"{row['tokens_per_sec_avg_last_window']} tok/s, "
            f"{row['avg_step_ms_last_window']} ms/step"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
