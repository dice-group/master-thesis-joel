#!/usr/bin/env python3
"""Generate the thesis Stage-1 scaling-law grid from the proposal constants."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


VOCAB_SIZE = 64_000
SEQ_LENGTH = 2048
SAMPLING_ALPHA = 0.3
EXPERT_COUNTS = (1, 4, 16, 32)
LANGUAGE_COUNTS = (1, 16, 50, 200)
LANGUAGE_SET_NOTES = {
    1: "en",
    16: "de,en,es,fr,hi,id,it,ja,nl,pl,pt,ru,sv,tr,vi,zh",
    50: "ATLAS-style 50-language set intersected with corpus inventory",
    200: "K50 plus highest-availability remaining languages after filtering",
}
LADDERS = {
    "thesis_a": {
        "ladder": "A",
        "num_attention_heads": 8,
        "num_layers": 8,
        "hidden_size": 512,
        "ffn_hidden_size": 1536,
        "checkpoint_tokens": (500_000_000, 1_000_000_000, 2_000_000_000, 4_000_000_000, 8_000_000_000),
    },
    "thesis_b": {
        "ladder": "B",
        "num_attention_heads": 12,
        "num_layers": 12,
        "hidden_size": 768,
        "ffn_hidden_size": 2304,
        "checkpoint_tokens": (
            500_000_000,
            1_000_000_000,
            2_000_000_000,
            4_000_000_000,
            8_000_000_000,
            16_000_000_000,
        ),
    },
    "thesis_c": {
        "ladder": "C",
        "num_attention_heads": 16,
        "num_layers": 16,
        "hidden_size": 1024,
        "ffn_hidden_size": 3072,
        "checkpoint_tokens": (
            500_000_000,
            1_000_000_000,
            2_000_000_000,
            4_000_000_000,
            8_000_000_000,
            16_000_000_000,
            32_000_000_000,
        ),
    },
    "thesis_d": {
        "ladder": "D",
        "num_attention_heads": 20,
        "num_layers": 20,
        "hidden_size": 1280,
        "ffn_hidden_size": 3840,
        "checkpoint_tokens": (
            500_000_000,
            1_000_000_000,
            2_000_000_000,
            4_000_000_000,
            8_000_000_000,
            16_000_000_000,
            32_000_000_000,
        ),
    },
}
BATCH_RAMP = (
    {"until_tokens": 500_000_000, "tokens_per_step": 65_536, "global_batch_size": 32},
    {"until_tokens": 1_000_000_000, "tokens_per_step": 131_072, "global_batch_size": 64},
    {"until_tokens": None, "tokens_per_step": 262_144, "global_batch_size": 128},
)
H100_PEAK_TFLOPS = 756.0


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or ["id"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _active_non_embedding_params(spec: dict[str, Any]) -> int:
    return 13 * int(spec["num_layers"]) * int(spec["hidden_size"]) ** 2


def _embedding_params(spec: dict[str, Any]) -> int:
    return 2 * VOCAB_SIZE * int(spec["hidden_size"])


def _active_params(spec: dict[str, Any]) -> int:
    return _embedding_params(spec) + _active_non_embedding_params(spec)


def _total_params(spec: dict[str, Any], experts: int) -> int:
    hidden = int(spec["hidden_size"])
    layers = int(spec["num_layers"])
    return _embedding_params(spec) + (4 + 9 * experts) * layers * hidden * hidden


def _local_params_for_ep(spec: dict[str, Any], experts: int, expert_parallel: int) -> int:
    hidden = int(spec["hidden_size"])
    layers = int(spec["num_layers"])
    non_expert = _embedding_params(spec) + 4 * layers * hidden * hidden
    local_experts = 9 * layers * hidden * hidden * experts / max(1, expert_parallel)
    return int(math.ceil(non_expert + local_experts))


def _peak_lr(spec: dict[str, Any], experts: int) -> float:
    n_active_nonemb = _active_non_embedding_params(spec)
    return math.exp(8.39 - 0.81 * math.log(n_active_nonemb) - 0.25 * math.log(experts))


def _steps_for_tokens(target_tokens: int) -> int:
    consumed = 0
    steps = 0
    previous_limit = 0
    for segment in BATCH_RAMP:
        limit = segment["until_tokens"]
        tokens_per_step = int(segment["tokens_per_step"])
        segment_target = target_tokens if limit is None else min(target_tokens, int(limit))
        if segment_target > previous_limit:
            needed = segment_target - consumed
            segment_steps = math.ceil(needed / tokens_per_step)
            steps += segment_steps
            consumed += segment_steps * tokens_per_step
        if limit is None or target_tokens <= int(limit):
            return steps
        previous_limit = int(limit)
    return steps


def _rough_h100_gpu_hours(active_params: int, tokens: int, *, mfu: float, sparse_overhead: float) -> float:
    train_flops = 6 * active_params * tokens * sparse_overhead
    gpu_seconds = train_flops / (H100_PEAK_TFLOPS * 1e12 * mfu)
    return gpu_seconds / 3600


def _recommended_ep(spec: dict[str, Any], experts: int, train_state_limit_gb: float) -> int:
    if experts == 1:
        return 1
    for ep in (1, 2, 4, 8, 16, 32):
        if experts % ep != 0:
            continue
        state_gb = _local_params_for_ep(spec, experts, ep) * 16 / 1e9
        if state_gb <= train_state_limit_gb:
            return ep
    return experts


def _recommended_h100_gpus(experts: int, expert_parallel: int) -> int:
    if experts == 1:
        return 1
    for gpus in (1, 2, 4):
        if gpus % expert_parallel == 0:
            return gpus
    return 4


def _parameter_rows(train_state_limit_gb: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scale_label, spec in LADDERS.items():
        for experts in EXPERT_COUNTS:
            active = _active_params(spec)
            total = _total_params(spec, experts)
            ep = _recommended_ep(spec, experts, train_state_limit_gb)
            local_params = _local_params_for_ep(spec, experts, ep)
            rows.append(
                {
                    "scale_label": scale_label,
                    "ladder": spec["ladder"],
                    "experts": experts,
                    "family": "thesis_dense" if experts == 1 else "thesis_switch_moe",
                    "variant_label": "e1_dense" if experts == 1 else f"e{experts}_top1_ep{ep}",
                    "num_layers": spec["num_layers"],
                    "hidden_size": spec["hidden_size"],
                    "ffn_hidden_size": spec["ffn_hidden_size"],
                    "num_attention_heads": spec["num_attention_heads"],
                    "vocab_size": VOCAB_SIZE,
                    "seq_length": SEQ_LENGTH,
                    "active_params": active,
                    "total_params": total,
                    "active_non_embedding_params": _active_non_embedding_params(spec),
                    "peak_lr": f"{_peak_lr(spec, experts):.8g}",
                    "recommended_h100_expert_parallel": ep,
                    "recommended_h100_gpus": _recommended_h100_gpus(experts, ep),
                    "estimated_local_params_at_recommended_ep": local_params,
                    "rough_train_state_gb_per_rank": round(local_params * 16 / 1e9, 2),
                }
            )
    return rows


def _trajectory_rows(param_rows: list[dict[str, Any]], mfu: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sparse_overhead = {1: 1.0, 4: 1.10, 16: 1.25, 32: 1.35}
    for params in param_rows:
        scale_label = str(params["scale_label"])
        spec = LADDERS[scale_label]
        experts = int(params["experts"])
        final_tokens = max(spec["checkpoint_tokens"])
        for language_count in LANGUAGE_COUNTS:
            rows.append(
                {
                    "trajectory_id": f"{scale_label}_e{experts}_k{language_count}",
                    "scale_label": scale_label,
                    "ladder": spec["ladder"],
                    "experts": experts,
                    "language_count": language_count,
                    "language_set": LANGUAGE_SET_NOTES[language_count],
                    "sampling_alpha": SAMPLING_ALPHA,
                    "family": params["family"],
                    "variant_label": params["variant_label"],
                    "active_params": params["active_params"],
                    "total_params": params["total_params"],
                    "peak_lr": params["peak_lr"],
                    "final_tokens": final_tokens,
                    "final_optimizer_steps": _steps_for_tokens(final_tokens),
                    "recommended_h100_gpus": params["recommended_h100_gpus"],
                    "recommended_h100_expert_parallel": params["recommended_h100_expert_parallel"],
                    "estimated_h100_gpu_hours_at_assumed_mfu": round(
                        _rough_h100_gpu_hours(
                            int(params["active_params"]),
                            final_tokens,
                            mfu=mfu,
                            sparse_overhead=sparse_overhead[experts],
                        ),
                        2,
                    ),
                }
            )
    return rows


def _checkpoint_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scale_label, spec in LADDERS.items():
        for experts in EXPERT_COUNTS:
            for language_count in LANGUAGE_COUNTS:
                for checkpoint_tokens in spec["checkpoint_tokens"]:
                    rows.append(
                        {
                            "trajectory_id": f"{scale_label}_e{experts}_k{language_count}",
                            "checkpoint_tokens": checkpoint_tokens,
                            "optimizer_steps": _steps_for_tokens(checkpoint_tokens),
                            "global_batch_size_at_checkpoint": 128 if checkpoint_tokens > 1_000_000_000 else (64 if checkpoint_tokens > 500_000_000 else 32),
                        }
                    )
    return rows


def _summary(
    param_rows: list[dict[str, Any]],
    trajectory_rows: list[dict[str, Any]],
    checkpoint_rows: list[dict[str, Any]],
    *,
    assumed_mfu: float,
) -> dict[str, Any]:
    return {
        "source": "docs/throughput_scaling_study_plan.md",
        "ladders": len(LADDERS),
        "expert_counts": list(EXPERT_COUNTS),
        "language_counts": list(LANGUAGE_COUNTS),
        "trajectories": len(trajectory_rows),
        "checkpoint_observations": len(checkpoint_rows),
        "parameter_rows": len(param_rows),
        "vocab_size": VOCAB_SIZE,
        "seq_length": SEQ_LENGTH,
        "sampling_alpha": SAMPLING_ALPHA,
        "target_hardware": "H100",
        "h100_peak_tflops_per_gpu": H100_PEAK_TFLOPS,
        "assumed_h100_mfu_for_gpu_hour_estimates": assumed_mfu,
        "batch_ramp": list(BATCH_RAMP),
        "warmup_tokens": 130_000_000,
        "final_decay_fraction": 0.2,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/thesis_scaling"))
    parser.add_argument("--assumed-mfu", type=float, default=0.35)
    parser.add_argument("--train-state-limit-gb", type=float, default=72.0)
    args = parser.parse_args()

    output_dir = args.output_dir
    param_rows = _parameter_rows(train_state_limit_gb=float(args.train_state_limit_gb))
    trajectory_rows = _trajectory_rows(param_rows, mfu=float(args.assumed_mfu))
    checkpoint_rows = _checkpoint_rows()
    summary = _summary(
        param_rows,
        trajectory_rows,
        checkpoint_rows,
        assumed_mfu=float(args.assumed_mfu),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "parameter_table.csv", param_rows)
    _write_csv(output_dir / "trajectory_manifest.csv", trajectory_rows)
    _write_csv(output_dir / "checkpoint_manifest.csv", checkpoint_rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] wrote thesis scaling manifest to {output_dir}")
    print(f"[OK] trajectories={len(trajectory_rows)} checkpoint_observations={len(checkpoint_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
