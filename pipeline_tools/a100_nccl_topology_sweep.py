#!/usr/bin/env python3
"""Run lightweight A100 topology and NCCL pair diagnostics inside one node.

The script is intended for a Slurm allocation with four visible GPUs. It prints
`nvidia-smi topo -m`, then benchmarks every two-GPU pairing with torch/NCCL
all-reduce and all-to-all. If nccl-tests binaries are available in PATH, their
locations are reported so the same allocation can be extended with native
nccl-tests later.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from itertools import combinations


PAIRS = tuple(combinations(range(4), 2))
SIZES_MIB = (8, 64, 256)


def _run(cmd: list[str], *, env: dict[str, str] | None = None, check: bool = False) -> subprocess.CompletedProcess[str]:
    print(f"\n[cmd] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    print(proc.stdout, end="", flush=True)
    if check and proc.returncode != 0:
        raise SystemExit(proc.returncode)
    return proc


def _torchrun_for_pair(pair: tuple[int, int], op: str, size_mib: int, iters: int, warmup: int) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = f"{pair[0]},{pair[1]}"
    env.setdefault("NCCL_DEBUG", "WARN")
    env.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "8")
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc_per_node=2",
        __file__,
        "--worker",
        "--op",
        op,
        "--size-mib",
        str(size_mib),
        "--iters",
        str(iters),
        "--warmup",
        str(warmup),
    ]
    _run(cmd, env=env, check=True)


def _worker(args: argparse.Namespace) -> None:
    import torch
    import torch.distributed as dist

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")

    numel = max(1, args.size_mib * 1024 * 1024 // 4)
    tensor = torch.ones(numel, device="cuda", dtype=torch.float32)
    output = torch.empty_like(tensor)
    split_sizes = [numel // dist.get_world_size()] * dist.get_world_size()
    split_sizes[-1] += numel - sum(split_sizes)

    def run_once() -> None:
        if args.op == "all_reduce":
            dist.all_reduce(tensor)
        elif args.op == "alltoall":
            dist.all_to_all_single(output, tensor, output_split_sizes=split_sizes, input_split_sizes=split_sizes)
        else:  # pragma: no cover
            raise ValueError(args.op)

    for _ in range(args.warmup):
        run_once()
    torch.cuda.synchronize()
    dist.barrier()

    start = time.perf_counter()
    for _ in range(args.iters):
        run_once()
    torch.cuda.synchronize()
    dist.barrier()
    elapsed = (time.perf_counter() - start) / max(1, args.iters)

    elapsed_tensor = torch.tensor([elapsed], device="cuda", dtype=torch.float64)
    dist.all_reduce(elapsed_tensor, op=dist.ReduceOp.MAX)
    elapsed = float(elapsed_tensor.item())
    bytes_per_rank = args.size_mib * 1024 * 1024
    if args.op == "all_reduce":
        effective_bytes = bytes_per_rank * 2 * (dist.get_world_size() - 1) / dist.get_world_size()
    else:
        effective_bytes = bytes_per_rank
    gbps = effective_bytes / elapsed / 1e9
    if dist.get_rank() == 0:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        print(
            f"[torch_nccl] visible={visible} op={args.op} size_mib={args.size_mib} "
            f"avg_ms={elapsed * 1000:.3f} effective_GBps={gbps:.2f}",
            flush=True,
        )
    dist.destroy_process_group()


def _driver(args: argparse.Namespace) -> None:
    print("[topology] CUDA_VISIBLE_DEVICES=", os.environ.get("CUDA_VISIBLE_DEVICES", ""), flush=True)
    _run(["nvidia-smi", "topo", "-m"])
    for binary in ("all_reduce_perf", "alltoall_perf"):
        path = shutil.which(binary)
        print(f"[nccl_tests] {binary}: {path or 'not found in PATH'}", flush=True)

    for pair in PAIRS:
        print(f"\n[pair] {pair[0]}-{pair[1]}", flush=True)
        for size_mib in SIZES_MIB:
            _torchrun_for_pair(pair, "all_reduce", size_mib, args.iters, args.warmup)
            _torchrun_for_pair(pair, "alltoall", size_mib, args.iters, args.warmup)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--op", choices=("all_reduce", "alltoall"), default="all_reduce")
    parser.add_argument("--size-mib", type=int, default=64)
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    if args.worker:
        _worker(args)
    else:
        _driver(args)


if __name__ == "__main__":
    main()
