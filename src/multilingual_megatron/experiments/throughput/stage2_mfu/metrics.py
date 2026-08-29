"""Training-log parsing and stable-window metrics for Stage 2 campaigns."""

from __future__ import annotations

import math
import re
import statistics
from typing import Any, Sequence


ITER_RE = re.compile(
    r"iteration\s+(\d+)/\s*(\d+).*?elapsed time per iteration \(ms\):\s*([0-9.]+)"
    r".*?throughput per GPU \(TFLOP/s/GPU\):\s*([0-9.]+).*?lm loss:\s*([0-9.Ee+-]+)"
    r".*?grad norm:\s*([0-9.Ee+-]+).*?number of skipped iterations:\s*(\d+)"
    r".*?number of nan iterations:\s*(\d+)"
)
MEMORY_LINE_RE = re.compile(
    r"\[Rank\s+(\d+)\][^\n]*?memory \(GB\) \| (.*?)(?=\[Rank\s+\d+\]|\n|$)"
)
MEMORY_VALUE_RE = re.compile(r"([a-z0-9-]+):\s*([0-9.]+)", re.I)


def percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def parse_iteration_records(text: str, *, warmup_iters: int = 0) -> list[dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    for match in ITER_RE.finditer(text):
        iteration, total, elapsed_ms, reported_tflops, loss, grad, skipped, nan = match.groups()
        record = {
            "iteration": int(iteration),
            "total": int(total),
            "elapsed_ms": float(elapsed_ms),
            "reported_tflops_per_gpu": float(reported_tflops),
            "loss": float(loss),
            "grad_norm": float(grad),
            "skipped": int(skipped),
            "nan": int(nan),
        }
        if record["iteration"] >= warmup_iters:
            records[record["iteration"]] = record
    return [records[key] for key in sorted(records)]


def parse_memory(text: str) -> dict[str, Any]:
    per_rank: dict[int, dict[str, float]] = {}
    for match in MEMORY_LINE_RE.finditer(text):
        rank = int(match.group(1))
        values = {key.lower(): float(value) for key, value in MEMORY_VALUE_RE.findall(match.group(2))}
        prior = per_rank.setdefault(rank, {})
        for key, value in values.items():
            prior[key] = max(value, prior.get(key, float("-inf")))
    max_alloc = max(
        (values.get("mem-max-allocated-gigabytes", 0.0) for values in per_rank.values()),
        default=None,
    )
    max_reserved = max(
        (values.get("mem-max-reserved-gigabytes", 0.0) for values in per_rank.values()),
        default=None,
    )
    return {
        "per_rank": {str(rank): values for rank, values in sorted(per_rank.items())},
        "max_allocated_gib": max_alloc,
        "max_reserved_gib": max_reserved,
    }

def stable_plateau(
    records: Sequence[dict[str, Any]],
    *,
    log_interval: int,
    window_steps: int,
    window_count: int,
    max_spread_pct: float,
) -> dict[str, Any]:
    records_per_window = window_steps // log_interval
    need = records_per_window * window_count
    if records_per_window <= 0 or len(records) < need:
        return {"stable": False, "reason": f"need {need} post-warmup log records", "windows": []}
    tail = list(records[-need:])
    windows = []
    for index in range(window_count):
        chunk = tail[index * records_per_window : (index + 1) * records_per_window]
        windows.append(
            {
                "first_iteration": chunk[0]["iteration"],
                "last_iteration": chunk[-1]["iteration"],
                "median_step_ms": statistics.median(item["elapsed_ms"] for item in chunk),
            }
        )
    medians = [item["median_step_ms"] for item in windows]
    spread = (max(medians) - min(medians)) / statistics.mean(medians) * 100
    return {
        "stable": spread <= max_spread_pct,
        "spread_pct": spread,
        "max_spread_pct": max_spread_pct,
        "windows": windows,
    }
