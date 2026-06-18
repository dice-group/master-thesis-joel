#!/usr/bin/env python3
"""Run larger single-H100 Generic Switch-MoE arithmetic-intensity probes."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from multilingual_megatron.repo import find_repo_root


REPO_ROOT = find_repo_root(Path(__file__))
DEFAULT_PROFILE = "bridge_600m_moe_h100_profile_local"
DEFAULT_RUN = "generic_moe_fair_t15"
DEFAULT_PEAK_TFLOPS = 756.0

FIT_CANDIDATES = [
    "moe_h1536_l24_e4_mbs1_gbs16_fp8",
    "moe_h1536_l24_e4_mbs2_gbs32_fp8",
    "moe_h1536_l24_e4_mbs3_gbs48_fp8",
    "moe_h1536_l24_e6_mbs1_gbs16_fp8",
    "moe_h1536_l24_e6_mbs2_gbs32_fp8",
]

CAPACITY_CANDIDATES = [
    "moe_h1536_l24_e4_mbs2_gbs32_fp8_cap125",
]

PROFILE_CANDIDATES = [
    "moe_h1536_l24_e4_mbs3_gbs48_fp8_torch_profile",
    "moe_h1536_l24_e4_mbs2_gbs32_fp8_torch_profile",
]

ROUTER_CANDIDATES = [
    "moe_h1536_l24_e4_mbs3_gbs48_fp8_router_fusion",
]

KERNEL_FUSION_CANDIDATES = [
    "moe_h1536_l24_e4_mbs3_gbs48_fp8_kernel_fusions",
    "moe_h1536_l24_e4_mbs2_gbs32_fp8_kernel_fusions",
]

CUDA_GRAPH_CANDIDATES = [
    "moe_h1536_l24_e4_mbs3_gbs48_fp8_kernel_fusions_cuda_graph_te",
]

ATTENTION_CANDIDATES = [
    "moe_h1536_l24_e4_mbs3_gbs48_fp8_attn_auto_no_unfused",
    "moe_h1536_l24_e4_mbs3_gbs48_fp8_attn_fused",
    "moe_h1536_l24_e4_mbs3_gbs48_fp8_attn_flash",
    "moe_h1536_l24_e4_mbs4_gbs64_fp8_attn_flash",
]

NSYS_CANDIDATES = [
    "moe_h1536_l24_e4_mbs3_gbs48_fp8",
]


def _default_candidates(phase: str) -> list[str]:
    if phase == "nsys":
        return list(NSYS_CANDIDATES)
    if phase == "router":
        return list(ROUTER_CANDIDATES)
    if phase == "kernel-fusions":
        return list(KERNEL_FUSION_CANDIDATES)
    if phase == "cuda-graphs":
        return list(CUDA_GRAPH_CANDIDATES)
    if phase == "attention":
        return list(ATTENTION_CANDIDATES)
    if phase == "profile":
        return list(PROFILE_CANDIDATES)
    if phase == "capacity":
        return list(CAPACITY_CANDIDATES)
    return list(FIT_CANDIDATES)


def _default_iters(phase: str) -> int:
    if phase == "fit":
        return 12
    if phase == "capacity":
        return 12
    if phase == "profile":
        return 12
    if phase == "router":
        return 12
    if phase == "kernel-fusions":
        return 12
    if phase == "cuda-graphs":
        return 12
    if phase == "attention":
        return 12
    if phase == "nsys":
        return 30
    return 40


def _sweep_command(args: argparse.Namespace, candidates: list[str]) -> list[str]:
    train_iters = int(args.train_iters or _default_iters(args.phase))
    cmd = [
        sys.executable,
        "-m",
        "multilingual_megatron.experiments.throughput.run_h100_arch_sweep",
        "--config",
        str(args.config),
        "--tier",
        "t15",
        "--base-profile",
        str(args.base_profile),
        "--output-root",
        str(args.output_root),
        "--train-iters",
        str(train_iters),
        "--log-interval",
        str(args.log_interval),
        "--runs",
        DEFAULT_RUN,
        "--candidates",
        *candidates,
        "--sequential-runs",
        "--peak-tflops-per-gpu",
        str(args.peak_tflops_per_gpu),
    ]
    if args.force:
        cmd.append("--force")
    if args.stop_on_failure:
        cmd.append("--stop-on-failure")
    return cmd


def _nsys_command(args: argparse.Namespace, sweep_cmd: list[str]) -> list[str]:
    nsys_out = args.output_root / "nsys" / args.nsys_label
    nsys_out.parent.mkdir(parents=True, exist_ok=True)
    return [
        "nsys",
        "profile",
        "--force-overwrite=true",
        "--trace=cuda,nvtx,osrt,cublas,cudnn,nccl",
        "--sample=none",
        "--stats=false",
        "--output",
        str(nsys_out),
        *sweep_cmd,
    ]


def _run_nsys_stats(args: argparse.Namespace) -> None:
    if shutil.which("nsys") is None:
        print("[WARN] nsys not found; skipping Nsight stats export")
        return
    nsys_rep = args.output_root / "nsys" / f"{args.nsys_label}.nsys-rep"
    if not nsys_rep.exists():
        print(f"[WARN] Nsight report not found: {nsys_rep}")
        return
    stats_root = args.output_root / "nsys" / args.nsys_label
    stats_root.mkdir(parents=True, exist_ok=True)
    kernel_base = stats_root / "cuda_gpu_kern_sum"
    subprocess.run(
        [
            "nsys",
            "stats",
            "--report",
            "cuda_gpu_kern_sum",
            "--format",
            "csv",
            "--output",
            str(kernel_base),
            str(nsys_rep),
        ],
        cwd=REPO_ROOT,
        check=False,
    )
    kernel_csv = kernel_base.with_suffix(".csv")
    if not kernel_csv.exists():
        matches = sorted(stats_root.glob(f"{kernel_base.name}*.csv"))
        kernel_csv = matches[0] if matches else kernel_csv
    if kernel_csv.exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "multilingual_megatron.pipeline.stages.sampling.tools.summarize_nsys_moe_profile",
                "--kernel-csv",
                str(kernel_csv),
                "--output-dir",
                str(stats_root),
            ],
            cwd=REPO_ROOT,
            check=False,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline"))
    parser.add_argument("--base-profile", default=DEFAULT_PROFILE)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/pipeline_runs/h100_larger_moe_single_gpu"))
    parser.add_argument(
        "--phase",
        choices=("fit", "capacity", "confirm", "profile", "router", "kernel-fusions", "cuda-graphs", "attention", "nsys"),
        default="fit",
    )
    parser.add_argument("--candidates", nargs="*", default=None)
    parser.add_argument("--train-iters", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=4)
    parser.add_argument("--peak-tflops-per-gpu", type=float, default=DEFAULT_PEAK_TFLOPS)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--nsys-label", default="h1536_l24_e4_mbs3_fp8")
    args = parser.parse_args()

    args.output_root = args.output_root if args.output_root.is_absolute() else REPO_ROOT / args.output_root
    candidates = list(args.candidates) if args.candidates else _default_candidates(args.phase)
    sweep_cmd = _sweep_command(args, candidates)
    cmd = _nsys_command(args, sweep_cmd) if args.phase == "nsys" else sweep_cmd
    env = os.environ.copy()
    local_bin = Path.home() / ".local" / "bin"
    if local_bin.exists():
        env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}:{env.get('PYTHONPATH', '')}"
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    print("[H100_LARGER_MOE_PROFILE] " + " ".join(str(part) for part in cmd))
    if args.dry_run:
        return 0

    start = time.perf_counter()
    result = subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=False)
    elapsed = time.perf_counter() - start
    print(f"[H100_LARGER_MOE_PROFILE_EXIT] code={result.returncode} elapsed_seconds={elapsed:.3f}")
    if args.phase == "nsys" and result.returncode == 0:
        _run_nsys_stats(args)
    return int(result.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
