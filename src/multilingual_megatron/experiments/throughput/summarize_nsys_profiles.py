#!/usr/bin/env python3
"""Extract and bucket Nsight Systems stats from profile reports."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

REPORTS = (
    "cuda_gpu_kern_sum",
    "cuda_api_sum",
    "cuda_gpu_mem_time_sum",
    "nvtx_sum",
    "osrt_sum",
)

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
MOE_KEYS = ("moe", "expert", "router", "routing", "permute", "unpermute", "token_dispatch")
GEMM_KEYS = ("gemm", "cutlass", "cublas", "matmul", "wgrad", "dgrad")
COPY_KEYS = ("copy", "memcpy", "memset", "catarraybatchedcopy")
ELEMENTWISE_KEYS = ("elementwise", "vectorized", "unrolled", "cast", "mul", "add")
REDUCTION_KEYS = ("reduce", "sum", "triton_red", "layernorm", "norm")
OPT_KEYS = ("adam", "optimizer", "weight_decay")


def _find_nsys(explicit: str) -> str:
    if explicit:
        return explicit
    found = shutil.which("nsys")
    if found:
        return found
    fallback = Path("/opt/software/pc2/EB-SW/software/CUDA/13.0.0/bin/nsys")
    if fallback.exists():
        return str(fallback)
    raise SystemExit("Could not find nsys on PATH or at the CUDA 13.0 fallback path.")


def _run_stats(nsys: str, report: Path, output_prefix: Path, force: bool) -> None:
    expected = output_prefix.with_name(f"{output_prefix.name}_cuda_gpu_kern_sum.csv")
    if expected.exists() and not force:
        return
    cmd = [
        nsys,
        "stats",
        "--report",
        ",".join(REPORTS),
        "--format",
        "csv",
        "--output",
        str(output_prefix),
        "--force-overwrite",
        "true",
        str(report),
    ]
    subprocess.run(cmd, check=True)


def _category(name: str) -> str:
    text = name.lower()
    if any(key in text for key in COMM_KEYS):
        return "communication"
    if any(key in text for key in ATTN_KEYS):
        return "attention"
    if any(key in text for key in MOE_KEYS):
        return "moe_router_dispatch"
    if any(key in text for key in GEMM_KEYS):
        return "gemm_expert_dense"
    if any(key in text for key in COPY_KEYS):
        return "copy_memory"
    if any(key in text for key in ELEMENTWISE_KEYS):
        return "elementwise"
    if any(key in text for key in REDUCTION_KEYS):
        return "reduction_norm"
    if any(key in text for key in OPT_KEYS):
        return "optimizer"
    return "other"


def _float(row: dict[str, str], key: str) -> float:
    raw = str(row.get(key, "")).strip().replace(",", "")
    return float(raw) if raw else 0.0


def _kernel_rows(stats_csv: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if not stats_csv.exists():
        return rows
    with stats_csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            name = str(row.get("Name", ""))
            total_ns = _float(row, "Total Time (ns)")
            rows.append(
                {
                    "category": _category(name),
                    "kernel": name,
                    "time_pct": _float(row, "Time (%)"),
                    "total_time_ns": total_ns,
                    "instances": int(_float(row, "Instances")),
                }
            )
    return rows


def _row_id(report: Path, root: Path) -> str:
    try:
        rel = report.relative_to(root)
    except ValueError:
        rel = report
    parts = rel.parts
    return "/".join(parts[:-3]) if len(parts) > 3 else str(rel.parent)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path, help="Profile output roots to scan for .nsys-rep files.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--nsys", default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--top-k", type=int, default=25)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    nsys = _find_nsys(args.nsys)
    reports = sorted({path for root in args.roots for path in root.rglob("*.nsys-rep")})
    manifest_rows = []
    bucket_rows = []
    top_rows = []

    for index, report in enumerate(reports):
        prefix = args.output_dir / f"profile_{index:03d}_stats"
        _run_stats(nsys, report, prefix, args.force)
        kernels = _kernel_rows(prefix.with_name(f"{prefix.name}_cuda_gpu_kern_sum.csv"))
        totals: dict[str, dict[str, float]] = defaultdict(lambda: {"time_ns": 0.0, "instances": 0.0})
        total_ns = sum(float(row["total_time_ns"]) for row in kernels)
        row_id = _row_id(report, min(args.roots, key=lambda root: len(str(root))))
        manifest_rows.append({"row_id": row_id, "report": str(report), "stats_prefix": str(prefix)})
        for row in kernels:
            totals[str(row["category"])]["time_ns"] += float(row["total_time_ns"])
            totals[str(row["category"])]["instances"] += float(row["instances"])
        for category, values in sorted(totals.items(), key=lambda item: item[1]["time_ns"], reverse=True):
            bucket_rows.append(
                {
                    "row_id": row_id,
                    "report": str(report),
                    "category": category,
                    "time_pct": round(100.0 * values["time_ns"] / total_ns, 3) if total_ns else 0.0,
                    "total_time_ns": int(values["time_ns"]),
                    "instances": int(values["instances"]),
                }
            )
        for row in sorted(kernels, key=lambda item: float(item["total_time_ns"]), reverse=True)[: args.top_k]:
            top_rows.append({"row_id": row_id, "report": str(report), **row})

    def write_csv(name: str, rows: list[dict[str, object]]) -> None:
        if not rows:
            return
        path = args.output_dir / name
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv("nsys_profile_manifest.csv", manifest_rows)
    write_csv("nsys_kernel_bucket_summary.csv", bucket_rows)
    write_csv("nsys_top_kernels.csv", top_rows)
    (args.output_dir / "nsys_profile_manifest.json").write_text(
        json.dumps({"reports": manifest_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Processed {len(reports)} Nsight report(s) into {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
