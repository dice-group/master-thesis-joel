#!/usr/bin/env python3
"""Summarize PyTorch Chrome traces into coarse compute/communication buckets."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

COMM_KEYS = (
    "nccl",
    "alltoall",
    "all_to_all",
    "allgather",
    "all_gather",
    "reduce_scatter",
    "allreduce",
    "all_reduce",
    "broadcast",
    "send",
    "recv",
)
ATTN_KEYS = ("attention", "flash", "fused_attn", "dot_product")
MOE_KEYS = ("moe", "expert", "router", "routing", "permute", "unpermute", "token_dispatch")
GEMM_KEYS = ("gemm", "matmul", "mm", "bmm", "linear", "wgrad", "dgrad")
OPT_KEYS = ("optimizer", "adam", "sgd", "distributedoptimizer")
DATA_KEYS = ("dataloader", "data_loader", "dataset", "get_batch")


def _read_trace(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        return json.load(handle)


def _bucket(name: str, category: str) -> str:
    text = f"{category} {name}".lower()
    if any(key in text for key in COMM_KEYS):
        return "communication"
    if any(key in text for key in ATTN_KEYS):
        return "attention_compute"
    if any(key in text for key in MOE_KEYS):
        return "moe_expert_router_compute"
    if any(key in text for key in GEMM_KEYS):
        return "gemm_compute"
    if any(key in text for key in OPT_KEYS):
        return "optimizer"
    if any(key in text for key in DATA_KEYS):
        return "data_input"
    return "other"


def summarize(path: Path) -> list[dict[str, object]]:
    payload = _read_trace(path)
    events = payload.get("traceEvents", []) if isinstance(payload, dict) else []
    buckets: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    total = 0.0
    for event in events:
        if not isinstance(event, dict) or event.get("ph") != "X":
            continue
        dur = float(event.get("dur") or 0.0)
        if dur <= 0:
            continue
        name = str(event.get("name") or "")
        category = str(event.get("cat") or "")
        bucket = _bucket(name, category)
        buckets[bucket] += dur
        counts[bucket] += 1
        total += dur
    rows = []
    for bucket, dur in sorted(buckets.items(), key=lambda item: item[1], reverse=True):
        rows.append(
            {
                "trace": str(path),
                "bucket": bucket,
                "events": counts[bucket],
                "duration_ms": round(dur / 1000.0, 3),
                "share_pct": round(100.0 * dur / total, 2) if total > 0 else 0.0,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    all_rows = []
    for raw in args.paths:
        paths = sorted(raw.glob("**/rank-*.json.gz")) if raw.is_dir() else [raw]
        for path in paths:
            if path.exists():
                all_rows.extend(summarize(path))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["trace", "bucket", "events", "duration_ms", "share_pct"]
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    for row in all_rows:
        print(
            f"{Path(str(row['trace'])).name}: {row['bucket']} "
            f"{row['duration_ms']} ms ({row['share_pct']}%, events={row['events']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
