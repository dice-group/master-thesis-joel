#!/usr/bin/env python3
"""Run per-architecture H100 throughput sweeps from pipeline profiles.

The sweep materializes temporary resolved pipeline configs under the output
directory, then launches the normal pipeline train stage for one run/candidate
at a time. This keeps all tokenizer/data lineage in the existing pipeline while
allowing small hardware-tuning overrides without committing dozens of profiles.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.runtime import _deep_merge, _load_pipeline_config, _resolve_profile


RUN_IDS = [
    "dense_gpt_fair_t1",
    "generic_moe_fair_t1",
    "qwen3_dense_fair_t1",
    "qwen3_30b_a3b_moe_fair_t1",
    "qwen3_235b_a22b_moe_fair_t1",
    "gemma3_fair_t1",
    "nemotron_hybrid_fair_t1",
    "kimi_k25_mla_moe_fair_t1",
    "deepseek_v3_mla_moe_mtp_fair_t1",
]

SELECTED_MICRO_BATCH = {
    "dense_gpt_fair_t1": 16,
    "generic_moe_fair_t1": 16,
    "qwen3_dense_fair_t1": 8,
    "qwen3_30b_a3b_moe_fair_t1": 16,
    "qwen3_235b_a22b_moe_fair_t1": 16,
    "gemma3_fair_t1": 8,
    "nemotron_hybrid_fair_t1": 8,
    "kimi_k25_mla_moe_fair_t1": 8,
    "deepseek_v3_mla_moe_mtp_fair_t1": 8,
}


@dataclass(frozen=True)
class Candidate:
    name: str
    global_batch_size: int
    micro_batch_mode: str = "selected"
    seq_length: int = 4096
    extra_overrides: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    description: str = ""

    def micro_batch_size(self, run_id: str) -> int:
        if self.micro_batch_mode == "selected":
            return SELECTED_MICRO_BATCH[run_id]
        return int(self.micro_batch_mode)


DEFAULT_CANDIDATES = [
    Candidate(
        name="gbs32_selected_mbs",
        global_batch_size=32,
        description="Current per-architecture local H100 setting.",
    ),
    Candidate(
        name="gbs64_selected_mbs",
        global_batch_size=64,
        description="Larger optimizer batch with same per-model microbatch.",
    ),
    Candidate(
        name="gbs128_selected_mbs",
        global_batch_size=128,
        description="Even larger optimizer batch; tests accumulation overhead.",
    ),
    Candidate(
        name="gbs32_no_recompute",
        global_batch_size=32,
        extra_overrides=("model.recompute_modules=[]",),
        description="Disable activation recompute/checkpointing where memory allows.",
    ),
    Candidate(
        name="seq2048_gbs64_selected_mbs",
        global_batch_size=64,
        seq_length=2048,
        description="Shorter-context throughput probe using the same tokenized prefixes.",
    ),
]

KERNEL_PROBES = [
    Candidate(
        name="attn_auto_fused_env",
        global_batch_size=32,
        env={
            "NVTE_FLASH_ATTN": "0",
            "NVTE_FUSED_ATTN": "1",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=("model.attention_backend=auto",),
        description="Probe TE auto/fused attention path on this host.",
    ),
    Candidate(
        name="grad_accum_fusion",
        global_batch_size=32,
        extra_overrides=("model.gradient_accumulation_fusion=true",),
        description="Probe fused weight-gradient accumulation; requires Apex extension.",
    ),
]


def _slug(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "-" for ch in value).strip("-")


def _candidate_by_name(include_kernel_probes: bool) -> dict[str, Candidate]:
    candidates = list(DEFAULT_CANDIDATES)
    if include_kernel_probes:
        candidates.extend(KERNEL_PROBES)
    return {candidate.name: candidate for candidate in candidates}


def _base_training_overrides(profile: dict[str, Any]) -> list[str]:
    training = profile.get("training", {})
    if not isinstance(training, dict):
        return []
    overrides = training.get("overrides", [])
    return [str(item) for item in overrides] if isinstance(overrides, list) else []


def _materialize_config(
    *,
    repo_root: Path,
    config_path: Path,
    base_profile_name: str,
    output_root: Path,
    run_id: str,
    candidate: Candidate,
    train_iters: int,
    log_interval: int,
) -> tuple[Path, str, Path]:
    config = _load_pipeline_config(config_path)
    base_profile = _resolve_profile(config, base_profile_name)
    candidate_slug = _slug(candidate.name)
    run_root = output_root / candidate_slug / run_id
    profile_name = f"h100_sweep_{candidate_slug}_{_slug(run_id)}"

    training_overrides = _base_training_overrides(base_profile)
    training_overrides.extend(candidate.extra_overrides)

    profile_override = {
        "output_root": str(run_root),
        "logs_dir": str(run_root / "logs"),
        "runtime": {
            "env": candidate.env,
        },
        "sample": {
            "output_dir": "outputs/pipeline_runs/bridge_arch_fair_t1_tokenizer_h100_probe_local/sampled",
        },
        "tokenizer_training": {
            "output_dir": "outputs/pipeline_runs/bridge_arch_fair_t1_tokenizer_h100_probe_local/tokenizers",
        },
        "tokenization": {
            "output_dir": "outputs/pipeline_runs/bridge_arch_fair_t1_tokenizer_h100_probe_local/tokenized_megatron",
        },
        "training": {
            "output_dir": str(run_root / "runs"),
            "seq_length": candidate.seq_length,
            "train": {
                "train_iters": train_iters,
                "global_batch_size": candidate.global_batch_size,
                "micro_batch_size": candidate.micro_batch_size(run_id),
                "log_interval": log_interval,
                "token_budget_tokens": "",
            },
            "eval": {
                "eval_interval": train_iters,
                "eval_iters": 0,
            },
            "overrides": training_overrides,
        },
        "benchmark": {
            "output_dir": str(run_root / "benchmarks"),
        },
        "summary": {
            "summary_csv": str(run_root / "summary.csv"),
            "gate_json": str(run_root / "gate.json"),
        },
    }

    resolved_profile = _deep_merge(base_profile, profile_override)
    sweep_config = {
        "schema_version": config.get("schema_version", 1),
        "defaults": {},
        "profiles": {profile_name: resolved_profile},
    }
    config_out = run_root / "sweep_config.json"
    config_out.parent.mkdir(parents=True, exist_ok=True)
    config_out.write_text(json.dumps(sweep_config, indent=2) + "\n", encoding="utf-8")
    return config_out, profile_name, run_root


def _run_one(
    *,
    repo_root: Path,
    config_path: Path,
    profile_name: str,
    run_id: str,
    driver_log: Path,
    force: bool,
) -> int:
    cmd = [
        sys.executable,
        "-m",
        "pipeline.run",
        "--config",
        str(config_path),
        "--profile",
        profile_name,
        "--start-at",
        "train",
        "--stop-after",
        "train",
        "--run-id",
        run_id,
    ]
    if force:
        cmd.extend(["--force-stage", "train"])

    with driver_log.open("a", encoding="utf-8") as handle:
        handle.write(f"[CMD] {' '.join(cmd)}\n")
        handle.flush()
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            env=os.environ.copy(),
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
        handle.write(f"[EXIT] {proc.returncode}\n")
    return int(proc.returncode)


def _summarize_one(run_root: Path, seq_length: int) -> dict[str, str]:
    cmd = [
        sys.executable,
        "pipeline_tools/summarize_bridge_throughput.py",
        "--logs-root",
        str(run_root / "logs"),
        "--seq-length",
        str(seq_length),
        "--warmup-iters",
        "5",
        "--output-csv",
        str(run_root / "throughput.csv"),
    ]
    subprocess.run(cmd, check=False)
    csv_path = run_root / "throughput.csv"
    if not csv_path.exists():
        return {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows[0] if rows else {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline"))
    parser.add_argument("--base-profile", default="bridge_arch_fair_t1_tokenizer_h100_probe_local")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/pipeline_runs/h100_wide_sweep_local"))
    parser.add_argument("--train-iters", type=int, default=20)
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--runs", nargs="*", default=RUN_IDS)
    parser.add_argument("--candidates", nargs="*", default=[candidate.name for candidate in DEFAULT_CANDIDATES])
    parser.add_argument("--include-kernel-probes", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--stop-on-failure", action="store_true")
    args = parser.parse_args()

    repo_root = REPO_ROOT
    output_root = args.output_root if args.output_root.is_absolute() else repo_root / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    candidate_map = _candidate_by_name(args.include_kernel_probes)
    selected_candidates = []
    for name in args.candidates:
        if name not in candidate_map:
            raise SystemExit(f"Unknown candidate {name!r}. Available: {sorted(candidate_map)}")
        selected_candidates.append(candidate_map[name])

    results: list[dict[str, str | int]] = []
    for candidate in selected_candidates:
        for run_id in args.runs:
            if run_id not in RUN_IDS:
                raise SystemExit(f"Unknown run id {run_id!r}. Available: {RUN_IDS}")
            config_path, profile_name, run_root = _materialize_config(
                repo_root=repo_root,
                config_path=args.config if args.config.is_absolute() else repo_root / args.config,
                base_profile_name=args.base_profile,
                output_root=output_root,
                run_id=run_id,
                candidate=candidate,
                train_iters=max(1, int(args.train_iters)),
                log_interval=max(1, int(args.log_interval)),
            )
            if args.force and (run_root / "runs").exists():
                shutil.rmtree(run_root / "runs")
            driver_log = output_root / "sweep_driver.log"
            print(f"[SWEEP_START] candidate={candidate.name} run={run_id}")
            exit_code = _run_one(
                repo_root=repo_root,
                config_path=config_path,
                profile_name=profile_name,
                run_id=run_id,
                driver_log=driver_log,
                force=args.force,
            )
            metrics = _summarize_one(run_root, candidate.seq_length) if exit_code == 0 else {}
            row: dict[str, str | int] = {
                "candidate": candidate.name,
                "run_id": run_id,
                "exit_code": exit_code,
                "global_batch_size": candidate.global_batch_size,
                "micro_batch_size": candidate.micro_batch_size(run_id),
                "seq_length": candidate.seq_length,
                "description": candidate.description,
            }
            row.update(metrics)
            results.append(row)
            print(f"[SWEEP_RESULT] candidate={candidate.name} run={run_id} exit={exit_code}")
            if exit_code != 0 and args.stop_on_failure:
                break

    out_csv = output_root / "sweep_results.csv"
    fieldnames: list[str] = []
    for row in results:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"[OK] sweep_results={out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
