#!/usr/bin/env python3
"""Recompute H100 GPU-hour budgets from measured throughput rows."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from multilingual_megatron.pipeline.stages.sampling.tools.multilingual_moe_scaling import (
    E_CORE,
    H100_ASSUMED_MFU,
    H100_PEAK_TFLOPS_PER_GPU,
    K_CORE,
    LADDERS,
    MOE_MULTIPLIERS,
)


def _float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int = 0) -> int:
    try:
        if value in (None, ""):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _read_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                row = dict(row)
                row["_source_csv"] = str(path)
                rows.append(row)
    return rows


def _ladder_from_scale(scale_label: str) -> str:
    value = str(scale_label).strip().lower()
    if value.startswith("thesis_") and len(value) == len("thesis_a"):
        return value[-1:].upper()
    return value.upper()


def _logical_gpu_hours(*, tokens: int, tps_per_gpu: float, logical_gpus: int) -> float:
    if tokens <= 0 or tps_per_gpu <= 0:
        return 0.0
    return float(tokens) * max(1, logical_gpus) / (tps_per_gpu * 3600.0)


def _fallback_tps_per_gpu(*, n_act: int, experts: int) -> float:
    effective_flops = H100_PEAK_TFLOPS_PER_GPU * 1e12 * H100_ASSUMED_MFU
    return effective_flops / (6.0 * float(n_act) * float(MOE_MULTIPLIERS[int(experts)]))


def _select_measured(rows: list[dict[str, str]], *, memory_gate_gb: float) -> dict[tuple[str, int], dict[str, Any]]:
    by_shape: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("status") != "ok":
            continue
        logical_gpus = _int(row.get("num_gpus"), 1)
        if logical_gpus != 1:
            continue
        tps = _float(row.get("median_tokens_per_second_per_gpu") or row.get("median_tokens_per_second"))
        if tps <= 0:
            continue
        ladder = _ladder_from_scale(row.get("scale_label", ""))
        experts = _int(row.get("num_experts"))
        if ladder not in {"A", "B", "C", "D"} or experts <= 0:
            continue
        max_reserved_gb = _float(row.get("max_reserved_gb"))
        by_shape[(ladder, experts)].append(
            {
                "ladder": ladder,
                "experts": experts,
                "variant_label": row.get("variant_label", ""),
                "run_id": row.get("run_id", ""),
                "stage": row.get("stage", ""),
                "source_csv": row.get("_source_csv", ""),
                "median_tokens_per_second_per_gpu": tps,
                "logical_gpus": logical_gpus,
                "max_reserved_gb": max_reserved_gb,
                "proposal_mfu_pct_of_peak": _float(row.get("proposal_mfu_pct_of_peak")),
                "megatron_mfu_pct_of_peak": _float(row.get("megatron_mfu_pct_of_peak")),
                "memory_gate_status": "pass" if max_reserved_gb <= memory_gate_gb else "over_gate",
            }
        )

    selected: dict[tuple[str, int], dict[str, Any]] = {}
    for shape, candidates in by_shape.items():
        passing = [item for item in candidates if item["memory_gate_status"] == "pass"]
        pool = passing or candidates
        winner = max(pool, key=lambda item: item["median_tokens_per_second_per_gpu"])
        if not passing:
            winner = dict(winner)
            winner["memory_gate_status"] = "no_passing_candidate"
        selected[shape] = winner
    return selected


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _summary(rows: list[dict[str, Any]], winners: list[dict[str, Any]], *, memory_gate_gb: float) -> dict[str, Any]:
    total_gpu_hours = sum(float(row["estimated_gpu_hours"]) for row in rows)
    by_ladder: dict[str, float] = defaultdict(float)
    by_experts: dict[str, float] = defaultdict(float)
    by_source: dict[str, float] = defaultdict(float)
    for row in rows:
        by_ladder[str(row["ladder"])] += float(row["estimated_gpu_hours"])
        by_experts[str(row["E"])] += float(row["estimated_gpu_hours"])
        by_source[str(row["throughput_source"])] += float(row["estimated_gpu_hours"])
    return {
        "schema_version": 1,
        "h100_peak_tflops_per_gpu": H100_PEAK_TFLOPS_PER_GPU,
        "assumed_h100_mfu": H100_ASSUMED_MFU,
        "fallback_moe_multipliers": {str(key): value for key, value in MOE_MULTIPLIERS.items()},
        "memory_gate_gb": memory_gate_gb,
        "logical_training_gpus_per_row": 1,
        "trajectory_count": len(rows),
        "total_estimated_gpu_hours": round(total_gpu_hours, 3),
        "estimated_gpu_hours_by_ladder": {key: round(value, 3) for key, value in sorted(by_ladder.items())},
        "estimated_gpu_hours_by_experts": {key: round(value, 3) for key, value in sorted(by_experts.items(), key=lambda item: int(item[0]))},
        "estimated_gpu_hours_by_source": {key: round(value, 3) for key, value in sorted(by_source.items())},
        "measured_winners": winners,
        "notes": [
            "Measured rows use median tokens/sec/GPU from clean or optimization CSVs and one logical training GPU.",
            "Fallback rows use 35% H100 SXM BF16 non-sparse peak and the proposal MoE wall-clock multipliers.",
            "K variants reuse the same systems shape because corpus content is not expected to materially change model-step throughput.",
            "Exclusive Slurm allocations are measurement hygiene, not the logical training GPU count used in this budget.",
        ],
    }


def _write_report(path: Path, summary: dict[str, Any], trajectory_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# H100 Scaling-Law GPU-Hour Budget",
        "",
        f"- H100 peak denominator: `{summary['h100_peak_tflops_per_gpu']}` TFLOP/s/GPU",
        f"- Fallback MFU: `{summary['assumed_h100_mfu'] * 100:.1f}%`",
        f"- Memory gate for measured winner selection: `{summary['memory_gate_gb']}` GB reserved",
        f"- Total trajectories: `{summary['trajectory_count']}`",
        f"- Total estimated logical GPU-hours: `{summary['total_estimated_gpu_hours']}`",
        "",
        "## Measured Winners",
        "",
        "| ladder | E | variant | tok/s/GPU | active MFU % | max reserved GB | gate |",
        "| --- | ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for item in summary["measured_winners"]:
        lines.append(
            "| {ladder} | {experts} | {variant_label} | {median_tokens_per_second_per_gpu:.2f} | "
            "{proposal_mfu_pct_of_peak:.2f} | {max_reserved_gb:.3f} | {memory_gate_status} |".format(**item)
        )
    lines.extend(
        [
            "",
            "## Totals",
            "",
            "| group | estimated GPU-h |",
            "| --- | ---: |",
        ]
    )
    for key, value in summary["estimated_gpu_hours_by_ladder"].items():
        lines.append(f"| ladder {key} | {value:.3f} |")
    for key, value in summary["estimated_gpu_hours_by_experts"].items():
        lines.append(f"| E={key} | {value:.3f} |")
    lines.extend(["", "## Trajectory Rows", "", "| ladder | E | K | source | tok/s/GPU | D_max | GPU-h |", "| --- | ---: | ---: | --- | ---: | ---: | ---: |"])
    for row in trajectory_rows:
        lines.append(
            "| {ladder} | {E} | {K} | {throughput_source} | {tokens_per_second_per_gpu:.2f} | "
            "{D_max} | {estimated_gpu_hours:.3f} |".format(**row)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_budget_rows(measured_rows: list[dict[str, str]], *, memory_gate_gb: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    selected = _select_measured(measured_rows, memory_gate_gb=memory_gate_gb)
    trajectory_rows: list[dict[str, Any]] = []
    winners = [dict(value) for _, value in sorted(selected.items())]
    ladder_by_label = {ladder.label: ladder for ladder in LADDERS}
    for ladder in LADDERS:
        for experts in E_CORE:
            measured = selected.get((ladder.label, int(experts)))
            if measured:
                tps = float(measured["median_tokens_per_second_per_gpu"])
                source = "measured"
                variant = measured["variant_label"]
                mfu = measured["proposal_mfu_pct_of_peak"]
                max_reserved = measured["max_reserved_gb"]
                memory_status = measured["memory_gate_status"]
            else:
                tps = _fallback_tps_per_gpu(n_act=ladder.n_act, experts=int(experts))
                source = "fallback_35pct_sxm"
                variant = ""
                mfu = H100_ASSUMED_MFU * 100.0 / float(MOE_MULTIPLIERS[int(experts)])
                max_reserved = ""
                memory_status = "unmeasured"
            for k in K_CORE:
                hours = _logical_gpu_hours(tokens=ladder.token_checkpoints[-1], tps_per_gpu=tps, logical_gpus=1)
                trajectory_rows.append(
                    {
                        "ladder": ladder.label,
                        "E": int(experts),
                        "K": int(k),
                        "N_act": ladder.n_act,
                        "N_total": ladder_by_label[ladder.label].n_total(int(experts)),
                        "D_max": ladder.token_checkpoints[-1],
                        "tokens_per_second_per_gpu": round(tps, 2),
                        "logical_training_gpus": 1,
                        "estimated_gpu_hours": round(hours, 3),
                        "throughput_source": source,
                        "variant_label": variant,
                        "proposal_mfu_pct_of_peak": round(float(mfu), 3),
                        "max_reserved_gb": max_reserved,
                        "memory_gate_status": memory_status,
                    }
                )
    return trajectory_rows, winners


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-csv", action="append", default=[], help="Throughput result CSV. May be passed multiple times.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--memory-gate-gb", type=float, default=84.0)
    args = parser.parse_args()

    result_paths = [Path(value) for value in args.results_csv]
    measured_rows = _read_rows(result_paths)
    trajectory_rows, winners = build_budget_rows(measured_rows, memory_gate_gb=float(args.memory_gate_gb))
    summary = _summary(trajectory_rows, winners, memory_gate_gb=float(args.memory_gate_gb))

    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "h100_scaling_law_gpu_hour_budget.csv", trajectory_rows)
    (output_dir / "h100_scaling_law_gpu_hour_budget_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_report(output_dir / "h100_scaling_law_gpu_hour_budget.md", summary, trajectory_rows)
    print(f"[OK] wrote budget artifacts under {output_dir}")
    print(f"[SUMMARY] total_logical_gpu_hours={summary['total_estimated_gpu_hours']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
