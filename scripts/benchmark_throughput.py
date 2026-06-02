#!/usr/bin/env python3
"""Create or refresh the throughput benchmark table for representative runs.

This script does not fabricate throughput. It records the representative
benchmark plan and, when existing training artifacts contain token/sec fields,
copies those measurements into the report. The actual benchmark launch remains
the generated pipeline command shown per row.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pilot_common import read_csv, write_csv


def _bool(raw: str) -> bool:
    return str(raw).strip().lower() in {"1", "true", "yes", "y"}


def _read_existing_tokens_per_sec(run_id: str) -> tuple[float | None, str]:
    root = Path("outputs/pipeline_runs/multilingual_moe_pilot") / run_id
    candidates = list(root.rglob("train_results.json")) + list(root.rglob("bridge_command.json"))
    for path in candidates:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for key in ("global_tokens_per_sec", "tokens_per_second", "train_tokens_per_second"):
            value = payload.get(key)
            if value is None:
                continue
            try:
                parsed = float(value)
            except (TypeError, ValueError):
                continue
            if parsed > 0:
                return parsed, str(path)
        tokens = payload.get("num_input_tokens_seen")
        runtime = payload.get("train_runtime")
        try:
            tokens_f = float(tokens)
            runtime_f = float(runtime)
        except (TypeError, ValueError):
            continue
        if tokens_f > 0 and runtime_f > 0:
            return tokens_f / runtime_f, str(path)
    return None, ""


def _read_log_metrics(run_id: str) -> dict[str, float | str]:
    root = Path("outputs/pipeline_runs/multilingual_moe_pilot") / run_id
    logs = sorted(root.glob("logs/pipeline_run_*.log"), key=lambda path: path.stat().st_mtime)
    if not logs:
        return {}

    metrics: dict[str, float | str] = {"log_artifact": str(logs[-1])}
    text = logs[-1].read_text(encoding="utf-8", errors="replace")

    step_matches = re.findall(
        r"Step Time :\s*([0-9.]+)s GPU utilization:\s*([0-9.]+)MODEL_TFLOP/s/GPU",
        text,
    )
    if step_matches:
        step_time, tflops = step_matches[-1]
        metrics["step_time_s"] = float(step_time)
        metrics["dense_equiv_tflops_per_gpu"] = float(tflops)

    memory_matches = re.findall(r"mem-max-allocated-gigabytes:\s*([0-9.]+)", text)
    if memory_matches:
        metrics["max_gpu_memory_allocated_gb"] = max(float(raw) for raw in memory_matches)

    return metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("configs/run_manifests/manifest_pilot.csv"))
    parser.add_argument("--representative-only", default="true")
    parser.add_argument("--output", type=Path, default=Path("reports/throughput_benchmarks.csv"))
    args = parser.parse_args()

    rows = []
    for row in read_csv(args.manifest):
        representative = _bool(row.get("representative_throughput", ""))
        if _bool(args.representative_only) and not representative:
            continue
        tok_s, artifact = _read_existing_tokens_per_sec(row["run_id"])
        log_metrics = _read_log_metrics(row["run_id"])
        rows.append(
            {
                "run_id": row["run_id"],
                "N_act_target": row["N_act_target"],
                "K": row["K"],
                "R": row["R"],
                "k": row["k"],
                "E_phys": row["E_phys"],
                "benchmark_kind": "real_dataloader" if _bool(row.get("real_dataloader_benchmark", "")) else "synthetic_or_shared_tokenized",
                "warmup_optimizer_steps": 50,
                "timed_optimizer_steps": 200,
                "global_tokens_per_sec": tok_s if tok_s else "",
                "T_tok_s": tok_s if tok_s else "",
                "tokens_per_sec_per_gpu": tok_s if tok_s else "",
                "step_time_s": log_metrics.get("step_time_s", ""),
                "max_gpu_memory_allocated_gb": log_metrics.get("max_gpu_memory_allocated_gb", ""),
                "dense_equiv_tflops_per_gpu": log_metrics.get("dense_equiv_tflops_per_gpu", ""),
                "moe_comm_overhead_s": "",
                "dataloader_wait_s": "",
                "status": "measured_from_artifact" if tok_s else "pending_run",
                "measurement_artifact": artifact or log_metrics.get("log_artifact", ""),
                "config_path": row["config_path"],
                "benchmark_command": f"PYTHONPATH=src:. python -m multilingual_megatron.pipeline --config {row['config_path']} --profile {row['profile']} --start-at train --stop-after train",
            }
        )
    write_csv(args.output, rows)
    measured = sum(1 for row in rows if row["status"] == "measured_from_artifact")
    print(f"Wrote {args.output} with {len(rows)} benchmark rows ({measured} measured, {len(rows) - measured} pending)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
