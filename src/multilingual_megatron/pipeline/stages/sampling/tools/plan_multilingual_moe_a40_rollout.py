#!/usr/bin/env python3
"""Build staged A40 rollout plans from multilingual MoE run configs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline_tools.multilingual_moe_scaling import (
    A40_EFFECTIVE_FLOPS_PER_GPU_HOUR,
    DEFAULT_STUDY_DIR,
    STUDY_ID,
    estimate_gpu_hours,
    write_csv,
    write_json,
)


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _row(run: dict, *, stage: str, target_tokens: int, purpose: str) -> dict[str, object]:
    rollout = run["a40_rollout"]
    n_act = int(run["counts"]["N_act"])
    experts = int(run["E"])
    hours = 0.0
    if target_tokens > 0:
        hours = estimate_gpu_hours(
            n_act=n_act,
            tokens=target_tokens,
            experts=experts,
            effective_flops_per_gpu_hour=A40_EFFECTIVE_FLOPS_PER_GPU_HOUR,
        )
    return {
        "stage": stage,
        "run_id": run["run_id"],
        "purpose": purpose,
        "ladder": run["ladder"],
        "E": experts,
        "K": int(run["K"]),
        "target_tokens": target_tokens,
        "target_checkpoint": target_tokens if target_tokens > 0 else "",
        "a40_gpus": int(rollout["gpus"]),
        "tensor_parallel": int(rollout["tensor_parallel"]),
        "expert_parallel": int(rollout["expert_parallel"]),
        "estimated_a40_gpu_hours": f"{hours:.3f}",
        "notes": rollout["notes"],
    }


def build_rollout_rows(runs: list[dict]) -> list[dict[str, object]]:
    by_id = {run["run_id"]: run for run in runs}
    rows: list[dict[str, object]] = []

    # Metadata validation is represented as one aggregate row because it is CPU-only.
    rows.append(
        {
            "stage": "metadata",
            "run_id": "all_80",
            "purpose": "generate and validate all configs without GPU",
            "ladder": "all",
            "E": "all",
            "K": "all",
            "target_tokens": 0,
            "target_checkpoint": "",
            "a40_gpus": 0,
            "tensor_parallel": 0,
            "expert_parallel": 0,
            "estimated_a40_gpu_hours": "0.000",
            "notes": "python generator and validator only",
        }
    )

    for run_id in (
        f"{STUDY_ID}_LA_E1_K1",
        f"{STUDY_ID}_LA_E32_K100",
        f"{STUDY_ID}_LD_E32_K100",
    ):
        rows.append(_row(by_id[run_id], stage="dryrun", target_tokens=0, purpose="render Bridge command and metadata"))

    for experts in (1, 4):
        for k in (1, 100):
            rows.append(
                _row(
                    by_id[f"{STUDY_ID}_LA_E{experts}_K{k}"],
                    stage="a40_init",
                    target_tokens=0,
                    purpose="tiny CUDA/config/tokenizer smoke before token-scale training",
                )
            )

    for experts in (1, 4, 16, 32):
        for k in (1, 100):
            rows.append(
                _row(
                    by_id[f"{STUDY_ID}_LA_E{experts}_K{k}"],
                    stage="a40_smoke",
                    target_tokens=500_000_000,
                    purpose="first checkpoint with per-language validation and router diagnostics",
                )
            )

    for experts in (1, 4, 16, 32):
        for k in (1, 4, 16, 50, 100):
            rows.append(
                _row(
                    by_id[f"{STUDY_ID}_LA_E{experts}_K{k}"],
                    stage="a40_pilot",
                    target_tokens=4_000_000_000,
                    purpose="complete ladder-A core pilot trajectory",
                )
            )
    return rows


def _summary(rows: list[dict[str, object]]) -> dict[str, object]:
    by_stage: dict[str, dict[str, float]] = {}
    for row in rows:
        stage = str(row["stage"])
        item = by_stage.setdefault(stage, {"rows": 0, "estimated_a40_gpu_hours": 0.0})
        item["rows"] += 1
        item["estimated_a40_gpu_hours"] += float(row["estimated_a40_gpu_hours"])
    return {
        "schema_version": 1,
        "study_id": STUDY_ID,
        "effective_a40_flops_per_gpu_hour": A40_EFFECTIVE_FLOPS_PER_GPU_HOUR,
        "partition_assumptions": {
            "partition": "gpu_a40",
            "gpus_total_visible": 30,
            "gpus_per_node": 3,
            "max_walltime": "7-00:00:00",
        },
        "stage_summary": by_stage,
        "notes": [
            "The A40 estimates are planning estimates, not measured MFU.",
            "Run a40_init before any 0.5B-token smoke target.",
            "Avoid 3-way tensor parallelism for this grid.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", default=str(DEFAULT_STUDY_DIR))
    parser.add_argument("--output-csv", default=str(DEFAULT_STUDY_DIR / "a40_rollout_plan.csv"))
    parser.add_argument("--output-json", default=str(DEFAULT_STUDY_DIR / "a40_rollout_summary.json"))
    args = parser.parse_args()

    runs = _load_jsonl(Path(args.study_dir) / "run_configs.jsonl")
    rows = build_rollout_rows(runs)
    write_csv(Path(args.output_csv), rows)
    write_json(Path(args.output_json), _summary(rows))
    print(f"Wrote A40 rollout plan to {args.output_csv}")
    print(f"Wrote A40 rollout summary to {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

