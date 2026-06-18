#!/usr/bin/env python3
"""Summarize PyTorch Chrome traces for single-GPU 600M Switch-MoE probes."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


CATEGORIES = {
    "attention": (
        "attention",
        "attn",
        "scaled_dot_product",
        "flash",
        "softmax",
        "qkv",
    ),
    "router": (
        "router",
        "gating",
        "topk",
        "top_k",
        "aux_loss",
        "load_balancing",
    ),
    "dispatch_permute": (
        "permute",
        "unpermute",
        "dispatch",
        "gather",
        "scatter",
        "index",
        "sort",
    ),
    "expert_gemm": (
        "groupedlinear",
        "grouped_linear",
        "_groupedlinear",
        "grouped_gemm",
        "groupedgemm",
        "moe",
        "expert",
    ),
    "dense_gemm": (
        "gemm",
        "matmul",
        "mm",
        "linear",
        "cublas",
        "te_gemm",
    ),
    "optimizer": (
        "optimizer",
        "adam",
        "multi_tensor",
        "grad",
        "clip",
    ),
    "normalization_activation": (
        "layernorm",
        "rmsnorm",
        "norm",
        "gelu",
        "silu",
        "swiglu",
        "activation",
    ),
    "communication": (
        "nccl",
        "allreduce",
        "all_reduce",
        "allgather",
        "reduce_scatter",
        "broadcast",
    ),
    "runtime_overhead": (
        "cudalaunchkernel",
        "cudastreamsynchronize",
        "cudadevicesynchronize",
        "cudamemcpy",
        "cudaevent",
    ),
}

SKIP_PREFIXES = ("ProfilerStep#", "PyTorch Profiler")


def _load_trace(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def _bucket(name: str) -> str:
    lower = name.lower()
    for bucket, needles in CATEGORIES.items():
        if any(needle in lower for needle in needles):
            return bucket
    return "other"


def summarize(trace_path: Path, output_csv: Path, output_md: Path, top_n: int) -> None:
    trace = _load_trace(trace_path)
    events = trace.get("traceEvents", [])
    bucket_us: dict[str, float] = defaultdict(float)
    bucket_count: dict[str, int] = defaultdict(int)
    op_us: dict[str, float] = defaultdict(float)

    for event in events:
        if not isinstance(event, dict):
            continue
        duration = event.get("dur")
        name = str(event.get("name", "")).strip()
        if not name or not isinstance(duration, (int, float)):
            continue
        if name.startswith(SKIP_PREFIXES):
            continue
        phase = str(event.get("ph", ""))
        if phase and phase != "X":
            continue
        bucket = _bucket(name)
        bucket_us[bucket] += float(duration)
        bucket_count[bucket] += 1
        op_us[name] += float(duration)

    total_us = sum(bucket_us.values()) or 1.0
    rows = sorted(bucket_us.items(), key=lambda item: item[1], reverse=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8") as handle:
        handle.write("bucket,self_time_ms,pct,count\n")
        for bucket, duration_us in rows:
            handle.write(
                f"{bucket},{duration_us / 1000.0:.3f},{duration_us / total_us * 100.0:.2f},{bucket_count[bucket]}\n"
            )

    top_ops = sorted(op_us.items(), key=lambda item: item[1], reverse=True)[:top_n]
    with output_md.open("w", encoding="utf-8") as handle:
        handle.write("# PyTorch MoE Profile Summary\n\n")
        handle.write(f"Trace: `{trace_path}`\n\n")
        handle.write("## Buckets\n\n")
        handle.write("| Bucket | Time ms | Share | Count |\n")
        handle.write("|---|---:|---:|---:|\n")
        for bucket, duration_us in rows:
            handle.write(
                f"| {bucket} | {duration_us / 1000.0:.3f} | {duration_us / total_us * 100.0:.2f}% | {bucket_count[bucket]} |\n"
            )
        handle.write("\n## Top Events\n\n")
        handle.write("| Event | Time ms |\n")
        handle.write("|---|---:|\n")
        for name, duration_us in top_ops:
            handle.write(f"| `{name[:120]}` | {duration_us / 1000.0:.3f} |\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=25)
    args = parser.parse_args()
    summarize(args.trace, args.output_csv, args.output_md, args.top_n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
