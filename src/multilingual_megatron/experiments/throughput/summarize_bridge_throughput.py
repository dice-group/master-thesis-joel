#!/usr/bin/env python3
"""Summarize Megatron Bridge per-step throughput from pipeline train logs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from multilingual_megatron.pipeline.stages.training.metrics import parse_training_log_metrics


def _train_log_candidates(logs_root: Path) -> dict[str, list[Path]]:
    train_root = logs_root / "train_runs"
    logs: dict[str, list[Path]] = {}

    def add(run_id: str, path: Path) -> None:
        logs.setdefault(run_id, []).append(path)

    if train_root.exists():
        for pattern in ("*/*.train.log", "*/*.train.slurm.log"):
            for path in train_root.glob(pattern):
                add(path.parent.name, path)

    attempts_root = logs_root / "attempts"
    if attempts_root.exists():
        for pattern in ("*/stages/train/*/train.log", "*/stages/train/*/train.slurm.log"):
            for path in attempts_root.glob(pattern):
                add(path.parent.name, path)
        for path in attempts_root.glob("*/chain/slurm/chain_train.*.slurm.log"):
            stem = path.name.removeprefix("chain_train.").removesuffix(".slurm.log")
            add(stem.rsplit(".", 1)[0], path)

    slurm_root = logs_root / "chain" / "slurm"
    if slurm_root.exists():
        for path in slurm_root.glob("chain_train.*.slurm.log"):
            stem = path.name.removeprefix("chain_train.").removesuffix(".slurm.log")
            add(stem.rsplit(".", 1)[0], path)

    row_root = logs_root.parent
    runs_root = row_root / "runs"
    if runs_root.exists():
        for path in runs_root.glob("*/segments/*.train.log"):
            add(path.parent.parent.name, path)

    return logs


def _latest_train_logs(logs_root: Path) -> dict[str, Path]:
    latest: dict[str, Path] = {}
    for run_id, paths in _train_log_candidates(logs_root).items():
        if paths:
            latest[run_id] = max(paths, key=lambda path: path.stat().st_mtime)
    return latest


def _rows(
    logs_root: Path,
    seq_length: int,
    warmup_iters: int,
    peak_tflops_per_gpu: float,
    window_size: int = 0,
) -> list[dict[str, str | float | int]]:
    rows: list[dict[str, str | float | int]] = []
    for run_id, paths in sorted(_train_log_candidates(logs_root).items()):
        metrics: dict[str, float | int | str] = {}
        path: Path | None = None
        for candidate in sorted(paths, key=lambda item: item.stat().st_mtime, reverse=True):
            candidate_metrics = parse_training_log_metrics(
                candidate,
                seq_length=seq_length,
                warmup_iters=warmup_iters,
                peak_tflops_per_gpu=peak_tflops_per_gpu,
                window_size=window_size,
            )
            if candidate_metrics.get("steps_counted"):
                metrics = candidate_metrics
                path = candidate
                break
        if path is None:
            continue
        if not metrics.get("steps_counted"):
            continue
        row: dict[str, str | float | int] = {
            "run_id": run_id,
            "steps_counted": metrics.get("steps_counted", ""),
            "seq_length": metrics.get("seq_length", seq_length),
            "global_batch_size": metrics.get("global_batch_size", ""),
            "mean_step_ms": metrics.get("mean_step_ms", ""),
            "median_step_ms": metrics.get("median_step_ms", ""),
            "p90_step_ms": metrics.get("p90_step_ms", ""),
            "p99_step_ms": metrics.get("p99_step_ms", ""),
            "step_std_ms": metrics.get("step_std_ms", ""),
            "step_time_cv_pct": metrics.get("step_time_cv_pct", ""),
            "p99_over_median_step_time": metrics.get("p99_over_median_step_time", ""),
            "mean_tokens_per_second": metrics.get("mean_tokens_per_second", ""),
            "median_tokens_per_second": metrics.get("median_tokens_per_second", ""),
            "max_allocated_gb": metrics.get("max_allocated_gb", ""),
            "max_reserved_gb": metrics.get("max_reserved_gb", ""),
            "mean_model_tflops_per_gpu": metrics.get("mean_model_tflops_per_gpu", ""),
            "mean_mfu_pct_of_peak": metrics.get("mean_mfu_pct_of_peak", ""),
            "log_path": str(path),
        }
        for key in (
            "iteration_lines",
            "last_iteration",
            "reported_total_iterations",
            "last_consumed_samples",
            "observed_tokens",
            "lm_loss_lines",
            "grad_norm_lines",
            "nonfinite_lm_loss_count",
            "nonfinite_grad_norm_count",
            "max_skipped_iterations",
            "max_nan_iterations",
            "finite_loss_and_gradients",
            "gpu_monitor_csv",
            "mean_gpu_util_pct",
            "max_gpu_util_pct",
            "mean_vram_used_pct",
            "max_vram_used_pct",
            "mean_power_w",
            "max_power_w",
            "drop_metric_lines",
            "max_dropped_assignment_rate",
            "max_tokens_with_zero_kept_experts",
        ):
            if key in metrics:
                row[key] = metrics[key]
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-root", required=True, type=Path)
    parser.add_argument("--seq-length", required=True, type=int)
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--peak-tflops-per-gpu", type=float, default=312.0)
    parser.add_argument("--window-size", type=int, default=0)
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args()

    rows = _rows(args.logs_root, args.seq_length, args.warmup_iters, args.peak_tflops_per_gpu, window_size=args.window_size)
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
