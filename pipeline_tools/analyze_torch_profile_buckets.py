#!/usr/bin/env python3
"""Summarize PyTorch profiler CUDA kernel traces into coarse bottleneck buckets."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


BUCKETS = (
    "gemm",
    "attention",
    "elementwise_misc",
    "nccl",
    "router_permute",
    "ce_loss",
    "norm",
    "optimizer",
    "copy_memory",
    "other",
)


def _bucket_kernel(name: str) -> str:
    lower = name.lower()
    if "nccl" in lower:
        return "nccl"
    if "gemm" in lower or "cublas" in lower or "cutlass" in lower:
        return "gemm"
    if "flash" in lower or "attention" in lower or "fmha" in lower or "scaled_dot_product" in lower:
        return "attention"
    if "crossentropy" in lower or "cross_entropy" in lower or "softmax_xentropy" in lower:
        return "ce_loss"
    if (
        "permute" in lower
        or "router" in lower
        or "scatter" in lower
        or "gather" in lower
        or "sort" in lower
        or "histogram" in lower
    ):
        return "router_permute"
    if "norm" in lower or "layernorm" in lower or "rmsnorm" in lower:
        return "norm"
    if "adam" in lower or "optimizer" in lower:
        return "optimizer"
    if "memcpy" in lower or "memset" in lower or "copy" in lower:
        return "copy_memory"
    if (
        "elementwise" in lower
        or "pointwise" in lower
        or "activation" in lower
        or "swiglu" in lower
        or "silu" in lower
        or "gelu" in lower
        or "dropout" in lower
        or "cast" in lower
        or "transpose" in lower
        or "reduce" in lower
        or "unrolled_elementwise" in lower
        or "vectorized" in lower
        or "kernel" in lower
    ):
        return "elementwise_misc"
    return "other"


def _iter_trace_events(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    for event in payload.get("traceEvents", []):
        yield event


def _profile_name(trace_path: Path, root: Path) -> str:
    try:
        profile_dir = trace_path.parent
        return str(profile_dir.parent.relative_to(root))
    except ValueError:
        return str(trace_path.parent.parent)


def analyze(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    traces = sorted(root.glob("**/torch_profile/rank-*.json.gz"))
    profile_totals: dict[str, Counter[str]] = defaultdict(Counter)
    profile_top: dict[str, Counter[str]] = defaultdict(Counter)
    rank_totals: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

    for trace in traces:
        profile = _profile_name(trace, root)
        rank = trace.stem.replace(".json", "")
        for event in _iter_trace_events(trace):
            cat = str(event.get("cat", "")).lower()
            if not any(item in cat for item in ("kernel", "gpu_memcpy", "gpu_memset")):
                continue
            duration_us = float(event.get("dur") or 0.0)
            if duration_us <= 0:
                continue
            name = str(event.get("name") or "")
            bucket = _bucket_kernel(name)
            profile_totals[profile][bucket] += duration_us
            profile_top[profile][name] += duration_us
            rank_totals[(profile, rank)][bucket] += duration_us

    bucket_rows: list[dict[str, Any]] = []
    for profile, buckets in sorted(profile_totals.items()):
        total = sum(buckets.values())
        row: dict[str, Any] = {
            "profile": profile,
            "scope": "all_ranks",
            "rank": "",
            "total_cuda_kernel_s": round(total / 1_000_000.0, 6),
        }
        for bucket in BUCKETS:
            value = buckets.get(bucket, 0.0)
            row[f"{bucket}_s"] = round(value / 1_000_000.0, 6)
            row[f"{bucket}_pct"] = round(value * 100.0 / total, 2) if total else 0.0
        bucket_rows.append(row)

    for (profile, rank), buckets in sorted(rank_totals.items()):
        total = sum(buckets.values())
        row = {
            "profile": profile,
            "scope": "rank",
            "rank": rank,
            "total_cuda_kernel_s": round(total / 1_000_000.0, 6),
        }
        for bucket in BUCKETS:
            value = buckets.get(bucket, 0.0)
            row[f"{bucket}_s"] = round(value / 1_000_000.0, 6)
            row[f"{bucket}_pct"] = round(value * 100.0 / total, 2) if total else 0.0
        bucket_rows.append(row)

    top_rows: list[dict[str, Any]] = []
    for profile, kernels in sorted(profile_top.items()):
        total = sum(kernels.values())
        for idx, (name, duration_us) in enumerate(kernels.most_common(25), start=1):
            top_rows.append(
                {
                    "profile": profile,
                    "rank": idx,
                    "kernel": name,
                    "bucket": _bucket_kernel(name),
                    "duration_s": round(duration_us / 1_000_000.0, 6),
                    "pct": round(duration_us * 100.0 / total, 2) if total else 0.0,
                }
            )

    return bucket_rows, top_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Run output root to scan.")
    parser.add_argument("--output-prefix", required=True, type=Path, help="Output CSV path prefix.")
    args = parser.parse_args()

    bucket_rows, top_rows = analyze(args.root)
    _write_csv(args.output_prefix.with_name(args.output_prefix.name + "_kernel_buckets.csv"), bucket_rows)
    _write_csv(args.output_prefix.with_name(args.output_prefix.name + "_top_kernels.csv"), top_rows)
    print(f"[OK] profiles={len({row['profile'] for row in bucket_rows})} rows={len(bucket_rows)}")


if __name__ == "__main__":
    main()
