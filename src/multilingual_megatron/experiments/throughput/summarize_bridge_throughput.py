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
MEM_RE = re.compile(
    r"mem-max-allocated-gigabytes:\s*(?P<allocated>[0-9.]+).*?"
    r"mem-max-reserved-gigabytes:\s*(?P<reserved>[0-9.]+)"
)
MFU_RE = re.compile(r"GPU utilization:\s*(?P<mfu>[0-9.]+)MODEL_TFLOP/s/GPU")
ITER_MFU_RE = re.compile(r"throughput per GPU \(TFLOP/s/GPU\):\s*(?P<mfu>[0-9.]+)")


def _latest_train_logs(logs_root: Path) -> dict[str, Path]:
    train_root = logs_root / "train_runs"
    logs: dict[str, Path] = {}
    def update(run_id: str, path: Path) -> None:
        current = logs.get(run_id)
        if current is None or current.name == "train.log" or path.stat().st_mtime > current.stat().st_mtime:
            logs[run_id] = path

    if train_root.exists():
        for pattern in ("*/*.train.log", "*/*.train.slurm.log"):
            for path in train_root.glob(pattern):
                run_id = path.parent.name
                update(run_id, path)
    attempts_root = logs_root / "attempts"
    if attempts_root.exists():
        for pattern in ("*/stages/train/*/train.log", "*/stages/train/*/train.slurm.log"):
            for path in attempts_root.glob(pattern):
                run_id = path.parent.name
                update(run_id, path)
        for path in attempts_root.glob("*/chain/slurm/chain_train.*.slurm.log"):
            stem = path.name.removeprefix("chain_train.").removesuffix(".slurm.log")
            run_id = stem.rsplit(".", 1)[0]
            update(run_id, path)
    slurm_root = logs_root / "chain" / "slurm"
    if slurm_root.exists():
        for path in slurm_root.glob("chain_train.*.slurm.log"):
            stem = path.name.removeprefix("chain_train.").removesuffix(".slurm.log")
            run_id = stem.rsplit(".", 1)[0]
            update(run_id, path)
    return logs


def _gpu_csv_for_log(path: Path) -> Path:
    if path.name.endswith(".train.slurm.log"):
        return path.with_name(path.name.removesuffix(".train.slurm.log") + ".train.gpu.csv")
    if path.name.endswith(".slurm.log"):
        return path.with_name(path.name.removesuffix(".slurm.log") + ".gpu.csv")
    return path.with_suffix(".gpu.csv")


def _gpu_metrics_for_log(path: Path) -> dict[str, float | str]:
    gpu_csv = _gpu_csv_for_log(path)
    if not gpu_csv.exists():
        return {}

    util_values: list[float] = []
    vram_values: list[float] = []
    power_values: list[float] = []
    with gpu_csv.open(newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                util = float(str(row.get("utilization_gpu_pct", "")).strip())
                memory_used = float(str(row.get("memory_used_mib", "")).strip())
                memory_total = float(str(row.get("memory_total_mib", "")).strip())
            except ValueError:
                continue
            util_values.append(util)
            if memory_total > 0:
                vram_values.append(100.0 * memory_used / memory_total)
            try:
                power_values.append(float(str(row.get("power_draw_w", "")).strip()))
            except ValueError:
                pass

    metrics: dict[str, float | str] = {"gpu_monitor_csv": str(gpu_csv)}
    if util_values:
        metrics["mean_gpu_util_pct"] = round(statistics.mean(util_values), 2)
        metrics["max_gpu_util_pct"] = round(max(util_values), 2)
    if vram_values:
        metrics["mean_vram_used_pct"] = round(statistics.mean(vram_values), 2)
        metrics["max_vram_used_pct"] = round(max(vram_values), 2)
    if power_values:
        metrics["mean_power_w"] = round(statistics.mean(power_values), 2)
        metrics["max_power_w"] = round(max(power_values), 2)
    return metrics

def _rows(
    logs_root: Path,
    seq_length: int,
    warmup_iters: int,
    peak_tflops_per_gpu: float,
) -> list[dict[str, str | float | int]]:
    rows: list[dict[str, str | float | int]] = []
    for run_id, path in sorted(_latest_train_logs(logs_root).items()):
        values: list[float] = []
        batch_sizes: list[int] = []
        max_allocated_gb: float | None = None
        max_reserved_gb: float | None = None
        mfu_values: list[float] = []
        iteration = 0
        pending_mfu: float | None = None
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            mfu_match = MFU_RE.search(line)
            if mfu_match:
                pending_mfu = float(mfu_match.group("mfu"))
            match = ITER_RE.search(line)
            if match:
                iteration = int(match.group("iter"))
                if iteration > warmup_iters:
                    values.append(float(match.group("ms")))
                    batch_sizes.append(int(match.group("gbs")))
                    iter_mfu_match = ITER_MFU_RE.search(line)
                    if iter_mfu_match:
                        mfu_values.append(float(iter_mfu_match.group("mfu")))
                    elif pending_mfu is not None:
                        mfu_values.append(pending_mfu)
                pending_mfu = None
            mem_match = MEM_RE.search(line)
            if mem_match:
                max_allocated_gb = max(
                    max_allocated_gb or 0.0,
                    float(mem_match.group("allocated")),
                )
                max_reserved_gb = max(
                    max_reserved_gb or 0.0,
                    float(mem_match.group("reserved")),
                )
        if not values:
            continue
        mean_ms = statistics.mean(values)
        median_ms = statistics.median(values)
        global_batch_size = batch_sizes[-1]
        mean_tokens_per_second = global_batch_size * seq_length / (mean_ms / 1000.0)
        median_tokens_per_second = global_batch_size * seq_length / (median_ms / 1000.0)
        mean_mfu = statistics.mean(mfu_values) if mfu_values else None
        mean_mfu_pct = (100.0 * mean_mfu / peak_tflops_per_gpu) if mean_mfu is not None and peak_tflops_per_gpu > 0 else None
        row: dict[str, str | float | int] = {
            "run_id": run_id,
            "steps_counted": len(values),
            "seq_length": seq_length,
            "global_batch_size": global_batch_size,
            "mean_step_ms": round(mean_ms, 3),
            "median_step_ms": round(median_ms, 3),
            "mean_tokens_per_second": round(mean_tokens_per_second, 2),
            "median_tokens_per_second": round(median_tokens_per_second, 2),
            "max_allocated_gb": round(max_allocated_gb, 3) if max_allocated_gb is not None else "",
            "max_reserved_gb": round(max_reserved_gb, 3) if max_reserved_gb is not None else "",
            "mean_model_tflops_per_gpu": round(mean_mfu, 2) if mean_mfu is not None else "",
            "mean_mfu_pct_of_peak": round(mean_mfu_pct, 2) if mean_mfu_pct is not None else "",
            "log_path": str(path),
        }
        row.update(_gpu_metrics_for_log(path))
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-root", required=True, type=Path)
    parser.add_argument("--seq-length", required=True, type=int)
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--peak-tflops-per-gpu", type=float, default=312.0)
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args()

    rows = _rows(args.logs_root, args.seq_length, args.warmup_iters, args.peak_tflops_per_gpu)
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
            f"(median {row['median_step_ms']} ms/step, "
            f"max_alloc={row['max_allocated_gb']} GB, "
            f"max_reserved={row['max_reserved_gb']} GB, "
            f"model_tflops={row['mean_model_tflops_per_gpu']}, "
            f"mfu={row['mean_mfu_pct_of_peak']}%, "
            f"mean_gpu={row.get('mean_gpu_util_pct', '')}%, "
            f"max_vram={row.get('max_vram_used_pct', '')}%, "
            f"counted {row['steps_counted']} steps)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
