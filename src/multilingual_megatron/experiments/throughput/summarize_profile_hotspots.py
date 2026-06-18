#!/usr/bin/env python3
"""Export exact Nsight kernel and PyTorch operator hotspots for MoE profiles."""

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
    "reducescatter",
    "allreduce",
    "all_reduce",
    "broadcast",
    "send",
    "recv",
)
ATTN_KEYS = ("attention", "flash", "sdpa", "dot_product", "softmax", "fused_attn")
MLA_KEYS = ("mla", "latent", "q_lora", "kv_lora", "linear_q", "linear_kv")
MOE_KEYS = ("moe", "expert", "router", "routing", "permute", "unpermute", "token_dispatch")
GEMM_KEYS = ("gemm", "cutlass", "cublas", "matmul", "bmm", "mm", "linear", "wgrad", "dgrad")
COPY_KEYS = ("copy", "memcpy", "memset", "aten::to", "aten::copy_", "contiguous", "clone")
SHAPE_KEYS = ("view", "reshape", "transpose", "permute", "contiguous", "as_strided")
ELEMENTWISE_KEYS = (
    "elementwise",
    "vectorized",
    "unrolled",
    "masked_fill",
    "where",
    "mul",
    "add",
    "div",
    "exp",
    "silu",
    "cast",
)
NORM_KEYS = ("reduce", "sum", "layernorm", "rmsnorm", "norm")


def _float(row: dict[str, str], key: str) -> float:
    raw = str(row.get(key, "")).strip().replace(",", "")
    return float(raw) if raw else 0.0


def _category(name: str) -> str:
    text = name.lower()
    if any(key in text for key in COMM_KEYS):
        return "communication"
    if any(key in text for key in ATTN_KEYS):
        return "attention"
    if any(key in text for key in MLA_KEYS):
        return "mla_projection"
    if any(key in text for key in MOE_KEYS):
        return "moe_router_dispatch"
    if any(key in text for key in GEMM_KEYS):
        return "gemm"
    if any(key in text for key in COPY_KEYS):
        return "copy_memory"
    if any(key in text for key in SHAPE_KEYS):
        return "shape_layout"
    if any(key in text for key in ELEMENTWISE_KEYS):
        return "elementwise"
    if any(key in text for key in NORM_KEYS):
        return "reduction_norm"
    return "other"


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _matches(row_id: str, include: list[str]) -> bool:
    if not include:
        include = ["kimi", "deepseek", "glm"]
    text = row_id.lower()
    return any(item.lower() in text for item in include)


def _read_nsys_top(manifest_path: Path, include: list[str], top_k: int) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    top_rows: list[dict[str, object]] = []
    category_rows: list[dict[str, object]] = []
    for manifest in _read_csv(manifest_path):
        row_id = str(manifest.get("row_id", ""))
        if not _matches(row_id, include):
            continue
        prefix = Path(str(manifest.get("stats_prefix", "")))
        stats_csv = prefix.with_name(f"{prefix.name}_cuda_gpu_kern_sum.csv")
        kernels = []
        for row in _read_csv(stats_csv):
            name = str(row.get("Name", ""))
            total_ns = _float(row, "Total Time (ns)")
            kernels.append(
                {
                    "row_id": row_id,
                    "category": _category(name),
                    "kernel": name,
                    "time_pct": _float(row, "Time (%)"),
                    "total_time_ns": int(total_ns),
                    "instances": int(_float(row, "Instances")),
                    "avg_ns": int(_float(row, "Avg (ns)")),
                }
            )
        kernels.sort(key=lambda item: int(item["total_time_ns"]), reverse=True)
        for rank, row in enumerate(kernels[:top_k], start=1):
            top_rows.append({"rank": rank, **row})
        by_category: dict[str, dict[str, float]] = defaultdict(lambda: {"time_ns": 0.0, "instances": 0.0})
        total_ns = sum(int(row["total_time_ns"]) for row in kernels)
        for row in kernels:
            bucket = by_category[str(row["category"])]
            bucket["time_ns"] += int(row["total_time_ns"])
            bucket["instances"] += int(row["instances"])
        for category, values in sorted(by_category.items(), key=lambda item: item[1]["time_ns"], reverse=True):
            category_rows.append(
                {
                    "row_id": row_id,
                    "category": category,
                    "time_pct": round((100.0 * values["time_ns"] / total_ns) if total_ns else 0.0, 3),
                    "total_time_ns": int(values["time_ns"]),
                    "instances": int(values["instances"]),
                }
            )
    return top_rows, category_rows


def _read_trace(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        return json.load(handle)


def _trace_row_id(trace: Path, root: Path) -> str:
    try:
        rel = trace.relative_to(root)
    except ValueError:
        rel = trace
    parts = list(rel.parts)
    if "runs" in parts:
        parts = parts[: parts.index("runs")]
    return "/".join(parts)


def _read_torch_ops(root: Path, include: list[str], rank: int, top_k: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    traces = sorted(root.glob(f"**/rank-{rank}.json.gz"))
    focus_keys = {
        "copy_layout": COPY_KEYS + SHAPE_KEYS,
        "elementwise": ELEMENTWISE_KEYS + NORM_KEYS,
        "attention": ATTN_KEYS,
        "mla_projection": MLA_KEYS,
        "gemm": GEMM_KEYS,
        "moe_router_dispatch": MOE_KEYS,
    }
    for trace in traces:
        row_id = _trace_row_id(trace, root)
        if not _matches(row_id, include):
            continue
        payload = _read_trace(trace)
        events = payload.get("traceEvents", []) if isinstance(payload, dict) else []
        by_name: dict[str, dict[str, float]] = defaultdict(lambda: {"dur_us": 0.0, "count": 0.0})
        for event in events:
            if not isinstance(event, dict) or event.get("ph") != "X":
                continue
            name = str(event.get("name", ""))
            if not name.startswith("aten::") and "megatron" not in name.lower():
                continue
            dur = float(event.get("dur") or 0.0)
            if dur <= 0:
                continue
            entry = by_name[name]
            entry["dur_us"] += dur
            entry["count"] += 1
        for focus, keys in focus_keys.items():
            matching = [
                (name, values)
                for name, values in by_name.items()
                if any(key in name.lower() for key in keys)
            ]
            matching.sort(key=lambda item: item[1]["dur_us"], reverse=True)
            total_us = sum(values["dur_us"] for _, values in by_name.items())
            for op_rank, (name, values) in enumerate(matching[:top_k], start=1):
                rows.append(
                    {
                        "row_id": row_id,
                        "rank": op_rank,
                        "focus": focus,
                        "op": name,
                        "duration_ms": round(values["dur_us"] / 1000.0, 3),
                        "share_pct": round(100.0 * values["dur_us"] / total_us, 3) if total_us else 0.0,
                        "events": int(values["count"]),
                    }
                )
    return rows


def _md_table(rows: list[dict[str, object]], fields: list[str], limit: int) -> list[str]:
    visible = rows[:limit]
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    for row in visible:
        values = [str(row.get(field, "")).replace("\n", " ") for field in fields]
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _write_markdown(
    path: Path,
    nsys_top: list[dict[str, object]],
    nsys_categories: list[dict[str, object]],
    torch_ops: list[dict[str, object]],
    top_k: int,
) -> None:
    row_ids = sorted({str(row["row_id"]) for row in nsys_top} | {str(row["row_id"]) for row in torch_ops})
    lines = [
        "# A40 MLA/GLM Profile Hotspots - 2026-05-23",
        "",
        "This report exports exact kernel and operator names from the current EP=1 A40 MoE profiles.",
        f"The companion CSVs contain the top `{top_k}` Nsight kernels per row and focused PyTorch operator tables.",
        "",
        "Use this as the local-efficiency baseline before tuning expert-parallel communication.",
        "",
        "## Immediate Read",
        "",
        "- The MLA/GLM Nsight rows are led by `masked_fill`, BF16/direct copy kernels, multiply/divide/add elementwise kernels, and unfused CUDA softmax forward/backward.",
        "- The rank-0 PyTorch traces repeatedly put `aten::copy_`, `aten::to`, and `aten::_to_copy` at the top of the copy/layout table.",
        "- GEMM kernels exist, but they sit below the elementwise/copy/softmax kernels; this matches the low GEMM share and low MFU diagnosis.",
        "- Attention kernels are `cunn_SoftMax*` rather than FlashAttention/cuDNN fused-attention names, so the first implementation target is the MLA attention/layout path.",
        "",
    ]
    for row_id in row_ids:
        lines.extend(["## " + row_id, ""])
        cats = [row for row in nsys_categories if row["row_id"] == row_id]
        if cats:
            lines.extend(_md_table(cats, ["category", "time_pct", "instances"], limit=10))
            lines.append("")
        top = [row for row in nsys_top if row["row_id"] == row_id]
        if top:
            lines.append("Top Nsight kernels by GPU time:")
            lines.extend(_md_table(top, ["rank", "category", "time_pct", "instances", "kernel"], limit=15))
            lines.append("")
        for focus in ("copy_layout", "elementwise", "attention", "mla_projection", "gemm", "moe_router_dispatch"):
            ops = [row for row in torch_ops if row["row_id"] == row_id and row["focus"] == focus]
            if not ops:
                continue
            lines.append(f"Top PyTorch `{focus}` operators on rank 0:")
            lines.extend(_md_table(ops, ["rank", "duration_ms", "share_pct", "events", "op"], limit=10))
            lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nsys-manifest", type=Path, required=True)
    parser.add_argument("--torch-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--include-row", action="append", default=[])
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--torch-rank", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    nsys_top, nsys_categories = _read_nsys_top(args.nsys_manifest, args.include_row, args.top_k)
    torch_ops = _read_torch_ops(args.torch_root, args.include_row, args.torch_rank, args.top_k)

    _write_csv(
        args.output_dir / "nsys_hotspot_top_kernels.csv",
        nsys_top,
        ["rank", "row_id", "category", "kernel", "time_pct", "total_time_ns", "instances", "avg_ns"],
    )
    _write_csv(
        args.output_dir / "nsys_hotspot_categories.csv",
        nsys_categories,
        ["row_id", "category", "time_pct", "total_time_ns", "instances"],
    )
    _write_csv(
        args.output_dir / "torch_hotspot_ops_rank0.csv",
        torch_ops,
        ["row_id", "rank", "focus", "op", "duration_ms", "share_pct", "events"],
    )
    _write_markdown(args.output_md, nsys_top, nsys_categories, torch_ops, args.top_k)
    print(f"Wrote hotspot report to {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
