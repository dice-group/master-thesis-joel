#!/usr/bin/env python3
"""Run the focused single-H100 600M Generic Switch-MoE MFU/profiling workflow."""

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

SMOKE_CANDIDATES = ["moe600_mbs1_gbs16_baseline"]
BASELINE_CANDIDATES = [
    "moe600_mbs1_gbs16_baseline",
    "moe600_mbs2_gbs32_baseline",
    "moe600_mbs4_gbs32_baseline",
]
SWEEP_CANDIDATES = [
    "moe600_mbs1_gbs16_baseline",
    "moe600_mbs2_gbs32_baseline",
    "moe600_mbs4_gbs32_baseline",
    "moe600_mbs2_gbs32_grouped_gemm",
    "moe600_mbs2_gbs32_permute_fusion",
    "moe600_mbs2_gbs32_moe_fusions",
    "moe600_mbs2_gbs64_moe_fusions",
    "moe600_mbs3_gbs48_moe_fusions",
    "moe600_mbs3_gbs48_clean_bf16",
    "moe600_mbs4_gbs64_moe_fusions",
    "moe600_mbs4_gbs64_clean_te_ce",
    "moe600_mbs4_gbs64_clean_native_ce_recompute",
    "moe600_mbs4_gbs64_fp8_delayed",
    "moe600_mbs5_gbs80_fp8_delayed",
    "moe600_mbs3_gbs48_fp8_delayed",
    "moe600_mbs3_gbs48_cuda_graph_te",
    "moe600_mbs2_gbs32_moe_fusions_gaf",
    "moe600_mbs2_gbs64_moe_fusions_gaf",
    "moe600_mbs4_gbs64_moe_fusions_gaf",
    "moe600_mbs2_gbs32_moe_fusions_attn_auto",
    "moe600_mbs2_gbs32_moe_fusions_attn_flash",
    "moe600_mbs2_gbs32_moe_fusions_no_recompute",
    "moe600_mbs2_gbs32_moe_fusions_distopt",
]
CONFIRM_CANDIDATES = ["moe600_mbs4_gbs64_fp8_delayed"]
NSYS_CANDIDATES = ["moe600_mbs4_gbs64_fp8_delayed"]


def _default_candidates(phase: str) -> list[str]:
    if phase == "smoke":
        return list(SMOKE_CANDIDATES)
    if phase == "baseline":
        return list(BASELINE_CANDIDATES)
    if phase == "confirm":
        return list(CONFIRM_CANDIDATES)
    if phase == "nsys":
        return list(NSYS_CANDIDATES)
    return list(SWEEP_CANDIDATES)


def _default_iters(phase: str) -> int:
    if phase == "smoke":
        return 10
    if phase == "confirm":
        return 200
    if phase == "nsys":
        return 60
    return 120


def _run_gpu_monitor(output_root: Path, gpu: str) -> subprocess.Popen[str] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    output_root.mkdir(parents=True, exist_ok=True)
    monitor_csv = output_root / "gpu_monitor.csv"
    handle = monitor_csv.open("w", encoding="utf-8")
    handle.write("timestamp,index,uuid,utilization_gpu_pct,memory_used_mib,memory_total_mib,power_draw_w\n")
    handle.flush()
    cmd = [
        "nvidia-smi",
        f"--id={gpu}",
        "--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total,power.draw",
        "--format=csv,noheader,nounits",
        "--loop-ms=1000",
    ]
    proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.DEVNULL, text=True)
    proc._h100_moe_monitor_handle = handle  # type: ignore[attr-defined]
    return proc


def _stop_gpu_monitor(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    handle = getattr(proc, "_h100_moe_monitor_handle", None)
    if handle is not None:
        handle.close()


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
    parser.add_argument("--output-root", type=Path, default=Path("outputs/pipeline_runs/h100_600m_moe_single_gpu"))
    parser.add_argument("--phase", choices=("smoke", "baseline", "sweep", "confirm", "nsys"), default="sweep")
    parser.add_argument("--candidates", nargs="*", default=None)
    parser.add_argument("--train-iters", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--peak-tflops-per-gpu", type=float, default=DEFAULT_PEAK_TFLOPS)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--nsys-label", default="moe600_profile")
    parser.add_argument("--no-gpu-monitor", action="store_true")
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

    print("[600M_MOE_PROFILE] " + " ".join(str(part) for part in cmd))
    if args.dry_run:
        return 0

    monitor = None if args.no_gpu_monitor else _run_gpu_monitor(args.output_root, str(args.gpu))
    start = time.perf_counter()
    try:
        result = subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=False)
    finally:
        _stop_gpu_monitor(monitor)
    elapsed = time.perf_counter() - start
    print(f"[600M_MOE_PROFILE_EXIT] code={result.returncode} elapsed_seconds={elapsed:.3f}")
    if args.phase == "nsys" and result.returncode == 0:
        _run_nsys_stats(args)
    return int(result.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
