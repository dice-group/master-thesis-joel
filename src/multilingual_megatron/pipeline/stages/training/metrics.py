from __future__ import annotations

import csv
import math
import re
import statistics
from pathlib import Path
from typing import Any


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
LOSS_RE = re.compile(
    r"\b(?:lm loss|train loss|loss)\s*[:=]\s*"
    r"(?P<loss>nan|[-+]?inf|[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
    re.IGNORECASE,
)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1))
    return ordered[index]


def gpu_csv_for_log(path: Path) -> Path:
    if path.name.endswith(".train.slurm.log"):
        return path.with_name(path.name.removesuffix(".train.slurm.log") + ".train.gpu.csv")
    if path.name.endswith(".slurm.log"):
        return path.with_name(path.name.removesuffix(".slurm.log") + ".gpu.csv")
    return path.with_suffix(".gpu.csv")


def gpu_metrics_for_log(path: Path) -> dict[str, float | str]:
    gpu_csv = gpu_csv_for_log(path)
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


def parse_training_log_metrics(
    path: Path,
    *,
    seq_length: int,
    warmup_iters: int,
    peak_tflops_per_gpu: float = 0.0,
) -> dict[str, Any]:
    values: list[float] = []
    batch_sizes: list[int] = []
    max_allocated_gb: float | None = None
    max_reserved_gb: float | None = None
    mfu_values: list[float] = []
    loss_values: list[float] = []
    iteration = 0
    pending_mfu: float | None = None
    nonfinite_loss_seen = False

    if not path.exists():
        return {}

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        loss_match = LOSS_RE.search(line)
        if loss_match:
            raw_loss = loss_match.group("loss").lower()
            try:
                loss_value = float(raw_loss)
            except ValueError:
                loss_value = float("nan")
            if math.isfinite(loss_value):
                loss_values.append(loss_value)
            else:
                nonfinite_loss_seen = True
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

    metrics: dict[str, Any] = {}
    if values:
        mean_ms = statistics.mean(values)
        median_ms = statistics.median(values)
        p95_ms = _percentile(values, 0.95)
        global_batch_size = batch_sizes[-1]
        mean_tokens_per_second = global_batch_size * seq_length / (mean_ms / 1000.0)
        median_tokens_per_second = global_batch_size * seq_length / (median_ms / 1000.0)
        mean_mfu = statistics.mean(mfu_values) if mfu_values else None
        mean_mfu_pct = (
            (100.0 * mean_mfu / peak_tflops_per_gpu)
            if mean_mfu is not None and peak_tflops_per_gpu > 0
            else None
        )
        metrics.update(
            {
                "steps_counted": len(values),
                "seq_length": int(seq_length),
                "global_batch_size": int(global_batch_size),
                "mean_step_ms": round(mean_ms, 3),
                "median_step_ms": round(median_ms, 3),
                "step_time_p50_ms": round(median_ms, 3),
                "step_time_p95_ms": round(p95_ms, 3),
                "mean_tokens_per_second": round(mean_tokens_per_second, 2),
                "median_tokens_per_second": round(median_tokens_per_second, 2),
                "mean_model_tflops_per_gpu": round(mean_mfu, 2) if mean_mfu is not None else "",
                "mean_mfu_pct_of_peak": round(mean_mfu_pct, 2) if mean_mfu_pct is not None else "",
            }
        )
    if max_allocated_gb is not None:
        metrics["max_allocated_gb"] = round(max_allocated_gb, 3)
    if max_reserved_gb is not None:
        metrics["max_reserved_gb"] = round(max_reserved_gb, 3)
    if nonfinite_loss_seen:
        metrics["loss_finite"] = False
    elif loss_values:
        metrics["loss_finite"] = True
        metrics["latest_loss"] = round(loss_values[-1], 6)
    else:
        metrics["loss_finite"] = "unknown"
    metrics.update(gpu_metrics_for_log(path))
    return metrics
