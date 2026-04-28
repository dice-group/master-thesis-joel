#!/usr/bin/env python3
"""Summarize Megatron Bridge per-step throughput from pipeline train logs."""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from pathlib import Path


ITER_RE = re.compile(
    r"iteration\s+(?P<iter>\d+)/\s*(?P<total>\d+).*?"
    r"elapsed time per iteration \(ms\): (?P<ms>[0-9.]+).*?"
    r"global batch size:\s*(?P<gbs>\d+)"
)


def _latest_train_logs(logs_root: Path) -> dict[str, Path]:
    train_root = logs_root / "train_runs"
    logs: dict[str, Path] = {}
    if not train_root.exists():
        return logs
    for path in train_root.glob("*/*.train.log"):
        run_id = path.parent.name
        if run_id not in logs or path.stat().st_mtime > logs[run_id].stat().st_mtime:
            logs[run_id] = path
    return logs


def _rows(logs_root: Path, seq_length: int, warmup_iters: int) -> list[dict[str, str | float | int]]:
    rows: list[dict[str, str | float | int]] = []
    for run_id, path in sorted(_latest_train_logs(logs_root).items()):
        values: list[float] = []
        batch_sizes: list[int] = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            match = ITER_RE.search(line)
            if not match:
                continue
            iteration = int(match.group("iter"))
            if iteration <= warmup_iters:
                continue
            values.append(float(match.group("ms")))
            batch_sizes.append(int(match.group("gbs")))
        if not values:
            continue
        mean_ms = statistics.mean(values)
        median_ms = statistics.median(values)
        global_batch_size = batch_sizes[-1]
        mean_tokens_per_second = global_batch_size * seq_length / (mean_ms / 1000.0)
        median_tokens_per_second = global_batch_size * seq_length / (median_ms / 1000.0)
        rows.append(
            {
                "run_id": run_id,
                "steps_counted": len(values),
                "seq_length": seq_length,
                "global_batch_size": global_batch_size,
                "mean_step_ms": round(mean_ms, 3),
                "median_step_ms": round(median_ms, 3),
                "mean_tokens_per_second": round(mean_tokens_per_second, 2),
                "median_tokens_per_second": round(median_tokens_per_second, 2),
                "log_path": str(path),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-root", required=True, type=Path)
    parser.add_argument("--seq-length", required=True, type=int)
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args()

    rows = _rows(args.logs_root, args.seq_length, args.warmup_iters)
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["run_id"])
            writer.writeheader()
            writer.writerows(rows)

    for row in rows:
        print(
            f"{row['run_id']}: "
            f"{row['median_tokens_per_second']} tok/s "
            f"(median {row['median_step_ms']} ms/step, counted {row['steps_counted']} steps)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
