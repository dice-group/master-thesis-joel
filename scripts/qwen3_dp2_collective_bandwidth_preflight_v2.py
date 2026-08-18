#!/usr/bin/env python3
"""Compare bounded DP2 transport modes without constructing the Qwen model.

This keeps the v1 LOC receipt immutable while allowing a separately labelled
PXB comparison.  It reuses the same native 40M-parameter DP2 primitive tests,
with all four cross-node pairs active concurrently.
"""

from __future__ import annotations

import json
import os
import traceback
from typing import Any

import torch
import torch.distributed as dist

from qwen3_dp2_collective_bandwidth_preflight import (
    BUCKET_PARAMETERS,
    DP_GROUP_SIZE,
    EP_GROUP_SIZE,
    EXPECTED_NCCL_VERSION,
    EXPECTED_WORLD_SIZE,
    MEASURE_ITERS,
    WARMUP_ITERS,
    all_gather_trial,
    dp_groups,
    reduce_scatter_trial,
    runtime_nccl_version,
)


SUPPORTED_GDR_LEVELS = {"LOC", "PIX", "PXB"}


def main() -> int:
    expected_gdr_level = os.environ.get("QWEN_EXPECTED_NCCL_NET_GDR_LEVEL", "LOC")
    expected_cross_nic = os.environ.get("QWEN_EXPECTED_NCCL_CROSS_NIC")
    if expected_gdr_level not in SUPPORTED_GDR_LEVELS:
        raise RuntimeError(f"unsupported bounded DP2 GDR level: {expected_gdr_level}")
    if expected_cross_nic is not None and expected_cross_nic != "0":
        raise RuntimeError(
            "bounded DP2 comparison only permits the rail-preserving "
            f"NCCL_CROSS_NIC=0 variant, got {expected_cross_nic}"
        )
    if os.environ.get("EP_REUSE_NCCL_COMM") != "0":
        raise RuntimeError("DP2 collective preflight requires EP_REUSE_NCCL_COMM=0")
    if os.environ.get("NCCL_NET_GDR_LEVEL") != expected_gdr_level:
        raise RuntimeError(
            "DP2 collective preflight GDR mismatch: "
            f"expected {expected_gdr_level}, got {os.environ.get('NCCL_NET_GDR_LEVEL')}"
        )
    if expected_cross_nic is not None and os.environ.get("NCCL_CROSS_NIC") != expected_cross_nic:
        raise RuntimeError(
            "DP2 collective preflight cross-NIC mismatch: "
            f"expected {expected_cross_nic}, got {os.environ.get('NCCL_CROSS_NIC')}"
        )

    rank = int(os.environ["SLURM_PROCID"])
    local_rank = int(os.environ["SLURM_LOCALID"])
    world_size = int(os.environ["SLURM_NTASKS"])
    payload: dict[str, Any] = {
        "event": "QWEN_DP2_COLLECTIVE_FAIL",
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "bucket_parameters": BUCKET_PARAMETERS,
        "warmup_iters": WARMUP_ITERS,
        "measure_iters": MEASURE_ITERS,
        "nccl_net_gdr_level": expected_gdr_level,
        "nccl_cross_nic": expected_cross_nic,
    }
    emitted = False
    try:
        if world_size != EXPECTED_WORLD_SIZE:
            raise RuntimeError(f"expected eight ranks, got {world_size}")
        if local_rank != rank % EP_GROUP_SIZE:
            raise RuntimeError(
                f"expected node-local rank ordering, got global={rank} local={local_rank}"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dist.init_process_group(
            "nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
            device_id=device,
        )
        group = dp_groups()[rank % EP_GROUP_SIZE]
        group_ranks = [rank % EP_GROUP_SIZE, rank % EP_GROUP_SIZE + EP_GROUP_SIZE]
        if group.size() != DP_GROUP_SIZE or group.rank() != rank // EP_GROUP_SIZE:
            raise RuntimeError("cross-node data-parallel subgroup membership/rank mismatch")
        if runtime_nccl_version() != EXPECTED_NCCL_VERSION:
            raise RuntimeError("unexpected NCCL runtime version")

        results = []
        for dtype in (torch.bfloat16, torch.float32):
            results.append(
                reduce_scatter_trial(
                    group=group,
                    group_ranks=group_ranks,
                    rank_value=float(rank + 1),
                    dtype=dtype,
                    device=device,
                )
            )
            dist.barrier(group=group)
            results.append(
                all_gather_trial(
                    group=group,
                    group_ranks=group_ranks,
                    rank_value=float(rank + 1),
                    dtype=dtype,
                    device=device,
                )
            )
            dist.barrier(group=group)

        local_ok = all(item["value_check"] for item in results) and all(
            item["median_ms"] > 0.0 and item["algorithmic_gbps"] > 0.0 for item in results
        )
        global_ok = torch.tensor(int(local_ok), device=device)
        dist.all_reduce(global_ok, op=dist.ReduceOp.MIN)
        payload.update(
            {
                "event": "QWEN_DP2_COLLECTIVE_PASS"
                if int(global_ok.item()) == 1
                else "QWEN_DP2_COLLECTIVE_FAIL",
                "hostname": os.uname().nodename.split(".", 1)[0],
                "backend": dist.get_backend(group),
                "dp_group_is_world": group is dist.group.WORLD,
                "dp_group_size": group.size(),
                "dp_group_rank": group.rank(),
                "dp_group_ranks": group_ranks,
                "runtime_nccl_version": runtime_nccl_version(),
                "cuda_device": torch.cuda.get_device_name(device),
                "results": results,
            }
        )
        print(json.dumps(payload, sort_keys=True), flush=True)
        emitted = True
        return 0 if int(global_ok.item()) == 1 else 1
    except Exception as exc:
        payload.update(
            {
                "event": "QWEN_DP2_COLLECTIVE_FAIL",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        if not emitted:
            print(json.dumps(payload, sort_keys=True), flush=True)
        return 1
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
