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

STEP_TIME_CV_LIMIT_PCT = 5.0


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
    if value.startswith("scaling_") and len(value) == len("scaling_a"):
        return value[-1:].upper()
    return value.upper()


def _gpu_hours_from_tps_per_gpu(*, tokens: int, tps_per_gpu: float) -> float:
    if tokens <= 0 or tps_per_gpu <= 0:
        return 0.0
    return float(tokens) / (tps_per_gpu * 3600.0)


def _wall_hours_from_tps_per_gpu(*, tokens: int, tps_per_gpu: float, logical_gpus: int) -> float:
    if tokens <= 0 or tps_per_gpu <= 0 or logical_gpus <= 0:
        return 0.0
    return float(tokens) / (tps_per_gpu * float(logical_gpus) * 3600.0)


def _fallback_tps_per_gpu(*, n_act: int, experts: int) -> float:
    effective_flops = H100_PEAK_TFLOPS_PER_GPU * 1e12 * H100_ASSUMED_MFU
    return effective_flops / (6.0 * float(n_act) * float(MOE_MULTIPLIERS[int(experts)]))


def _measured_tps_per_gpu(row: dict[str, str], *, logical_gpus: int) -> float:
    per_gpu = _float(row.get("median_tokens_per_second_per_gpu"))
    if per_gpu > 0:
        return per_gpu
    aggregate = _float(row.get("median_tokens_per_second"))
    if aggregate <= 0:
        return 0.0
    return aggregate / float(max(1, logical_gpus))


def _is_diagnostic_row(row: dict[str, str]) -> bool:
    stage = str(row.get("stage", "")).lower()
    variant = str(row.get("variant_label", "")).lower()
    if "nsys" in stage or "nsys" in variant:
        return True
    return bool(str(row.get("nsys_status", "")).strip())


def _stage_is_excluded(row: dict[str, str], exclude_stages: set[str]) -> bool:
    if not exclude_stages:
        return False
    return str(row.get("stage", "")).strip() in exclude_stages


def _variant_is_excluded(row: dict[str, str], exclude_variants: set[str]) -> bool:
    if not exclude_variants:
        return False
    return str(row.get("variant_label", "")).strip() in exclude_variants


def _stability_gate_status(row: dict[str, str]) -> str:
    if row.get("step_time_cv_pct") in (None, ""):
        return "pass"
    if _float(row.get("step_time_cv_pct")) >= STEP_TIME_CV_LIMIT_PCT:
        return "unstable_cv"
    return "pass"


def _select_measured(
    rows: list[dict[str, str]],
    *,
    memory_gate_gb: float,
    allow_memory_gated: bool = False,
    exclude_stages: set[str] | None = None,
    exclude_variants: set[str] | None = None,
) -> dict[tuple[str, int], dict[str, Any]]:
    excluded = exclude_stages or set()
    excluded_variants = exclude_variants or set()
    by_shape: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if _stage_is_excluded(row, excluded):
            continue
        if _variant_is_excluded(row, excluded_variants):
            continue
        if row.get("status") != "ok":
            continue
        if _is_diagnostic_row(row):
            continue
        logical_gpus = _int(row.get("num_gpus"), 1)
        tps = _measured_tps_per_gpu(row, logical_gpus=logical_gpus)
        if tps <= 0:
            continue
        ladder = _ladder_from_scale(row.get("scale_label", ""))
        experts = _int(row.get("num_experts"))
        if ladder not in {"A", "B", "C", "D"} or experts <= 0:
            continue
        max_reserved_gb = _float(row.get("max_reserved_gb"))
        stability_gate_status = _stability_gate_status(row)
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
                "step_time_cv_pct": _float(row.get("step_time_cv_pct")),
                "proposal_mfu_pct_of_peak": _float(row.get("proposal_mfu_pct_of_peak")),
                "megatron_mfu_pct_of_peak": _float(row.get("megatron_mfu_pct_of_peak")),
                "memory_gate_status": "pass" if max_reserved_gb <= memory_gate_gb else "over_gate",
                "stability_gate_status": stability_gate_status,
            }
        )

    selected: dict[tuple[str, int], dict[str, Any]] = {}
    for shape, candidates in by_shape.items():
        stable = [item for item in candidates if item["stability_gate_status"] == "pass"]
        passing = [item for item in stable if item["memory_gate_status"] == "pass"]
        if not passing and not allow_memory_gated:
            continue
        if not passing and not stable:
            continue
        pool = passing or stable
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


def _summary(
    rows: list[dict[str, Any]],
    winners: list[dict[str, Any]],
    *,
    memory_gate_gb: float,
    allow_memory_gated: bool,
) -> dict[str, Any]:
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
        "allow_memory_gated_winners": allow_memory_gated,
        "trajectory_count": len(rows),
        "total_estimated_gpu_hours": round(total_gpu_hours, 3),
        "estimated_gpu_hours_by_ladder": {key: round(value, 3) for key, value in sorted(by_ladder.items())},
        "estimated_gpu_hours_by_experts": {key: round(value, 3) for key, value in sorted(by_experts.items(), key=lambda item: int(item[0]))},
        "estimated_gpu_hours_by_source": {key: round(value, 3) for key, value in sorted(by_source.items())},
        "measured_winners": winners,
        "notes": [
            "Measured rows use median tokens/sec/GPU from clean non-profiled rows.",
            "Diagnostic Nsys rows are excluded from measured winner selection.",
            "Rows above the memory gate are excluded unless --allow-memory-gated-winners is set.",
            f"Measured winners with step-time CV >= {STEP_TIME_CV_LIMIT_PCT:.1f}% are excluded from budget selection.",
            "For multi-GPU EP rows, GPU-hours are tokens divided by tok/s/GPU; wall-hours are GPU-hours divided by the selected GPU count.",
            "Fallback rows use 35% H100 SXM BF16 non-sparse peak and the proposal MoE wall-clock multipliers.",
            "K variants reuse the same systems shape because corpus content is not expected to materially change model-step throughput.",
            "Exclusive Slurm allocations are measurement hygiene; this budget counts logical training GPU-hours.",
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
        "| ladder | E | GPUs | variant | tok/s/GPU | active MFU % | max reserved GB | step CV % | gate |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in summary["measured_winners"]:
        lines.append(
            "| {ladder} | {experts} | {logical_gpus} | {variant_label} | {median_tokens_per_second_per_gpu:.2f} | "
            "{proposal_mfu_pct_of_peak:.2f} | {max_reserved_gb:.3f} | {step_time_cv_pct:.3f} | "
            "{memory_gate_status}/{stability_gate_status} |".format(**item)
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
    lines.extend(
        [
            "",
            "## Trajectory Rows",
            "",
            "| ladder | E | K | source | GPUs | tok/s/GPU | D_max | GPU-h | wall-h |",
            "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in trajectory_rows:
        lines.append(
            "| {ladder} | {E} | {K} | {throughput_source} | {logical_training_gpus} | "
            "{tokens_per_second_per_gpu:.2f} | {D_max} | {estimated_gpu_hours:.3f} | "
            "{estimated_wall_hours:.3f} |".format(**row)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_budget_rows(
    measured_rows: list[dict[str, str]],
    *,
    memory_gate_gb: float,
    allow_memory_gated: bool = False,
    exclude_stages: set[str] | None = None,
    exclude_variants: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    selected = _select_measured(
        measured_rows,
        memory_gate_gb=memory_gate_gb,
        allow_memory_gated=allow_memory_gated,
        exclude_stages=exclude_stages,
        exclude_variants=exclude_variants,
    )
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
                stability_status = measured["stability_gate_status"]
                logical_gpus = int(measured["logical_gpus"])
            else:
                tps = _fallback_tps_per_gpu(n_act=ladder.n_act, experts=int(experts))
                source = "fallback_35pct_sxm"
                variant = ""
                mfu = H100_ASSUMED_MFU * 100.0 / float(MOE_MULTIPLIERS[int(experts)])
                max_reserved = ""
                memory_status = "unmeasured"
                stability_status = "unmeasured"
                logical_gpus = 1
            for k in K_CORE:
                gpu_hours = _gpu_hours_from_tps_per_gpu(tokens=ladder.token_checkpoints[-1], tps_per_gpu=tps)
                wall_hours = _wall_hours_from_tps_per_gpu(
                    tokens=ladder.token_checkpoints[-1],
                    tps_per_gpu=tps,
                    logical_gpus=logical_gpus,
                )
                trajectory_rows.append(
                    {
                        "ladder": ladder.label,
                        "E": int(experts),
                        "K": int(k),
                        "N_act": ladder.n_act,
                        "N_total": ladder_by_label[ladder.label].n_total(int(experts)),
                        "D_max": ladder.token_checkpoints[-1],
                        "tokens_per_second_per_gpu": round(tps, 2),
                        "logical_training_gpus": logical_gpus,
                        "estimated_gpu_hours": round(gpu_hours, 3),
                        "estimated_wall_hours": round(wall_hours, 3),
                        "throughput_source": source,
                        "variant_label": variant,
                        "proposal_mfu_pct_of_peak": round(float(mfu), 3),
                        "max_reserved_gb": max_reserved,
                        "memory_gate_status": memory_status,
                        "stability_gate_status": stability_status,
                    }
                )
    return trajectory_rows, winners


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-csv", action="append", default=[], help="Throughput result CSV. May be passed multiple times.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--memory-gate-gb", type=float, default=84.0)
    parser.add_argument(
        "--allow-memory-gated-winners",
        action="store_true",
        help="Allow measured rows above the memory gate to replace fallback throughput when no memory-passing candidate exists.",
    )
    parser.add_argument(
        "--exclude-stage",
        action="append",
        default=[],
        help="Exclude a measured probe stage from budget winner selection while keeping it in the evidence CSV.",
    )
    parser.add_argument(
        "--exclude-variant",
        action="append",
        default=[],
        help="Exclude a specific variant_label from budget winner selection while keeping it in the evidence CSV.",
    )
    args = parser.parse_args()

    result_paths = [Path(value) for value in args.results_csv]
    measured_rows = _read_rows(result_paths)
    exclude_stages = {str(stage).strip() for stage in args.exclude_stage if str(stage).strip()}
    exclude_variants = {str(variant).strip() for variant in args.exclude_variant if str(variant).strip()}
    trajectory_rows, winners = build_budget_rows(
        measured_rows,
        memory_gate_gb=float(args.memory_gate_gb),
        allow_memory_gated=bool(args.allow_memory_gated_winners),
        exclude_stages=exclude_stages,
        exclude_variants=exclude_variants,
    )
    summary = _summary(
        trajectory_rows,
        winners,
        memory_gate_gb=float(args.memory_gate_gb),
        allow_memory_gated=bool(args.allow_memory_gated_winners),
    )

    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "h100_scaling_law_gpu_hour_budget.csv", trajectory_rows)
    (output_dir / "h100_scaling_law_gpu_hour_budget_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_report(output_dir / "h100_scaling_law_gpu_hour_budget.md", summary, trajectory_rows)
    print(f"[OK] wrote budget artifacts under {output_dir}")
    print(f"[SUMMARY] total_logical_gpu_hours={summary['total_estimated_gpu_hours']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
