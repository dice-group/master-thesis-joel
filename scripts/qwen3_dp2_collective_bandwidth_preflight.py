#!/usr/bin/env python3
"""Measure the Qwen L33 EP4/DP2 DistOpt collective primitives without a model.

The frozen Qwen recipe uses Megatron's distributed optimizer.  At DP2 that
means cross-node reduce-scatter for gradients and all-gather for parameters.
This bounded probe exercises exactly those two NCCL primitives on the four
cross-node DP2 pairs, at Megatron Core's default 40M-parameter bucket size.
It does not construct a model or emit training throughput evidence.
"""

from __future__ import annotations

import json
import os
import statistics
import traceback
from typing import Any

import torch
import torch.distributed as dist

from qwen3_deepep_ep4_dp2_topology_preflight import (
    DP_GROUP_SIZE,
    EP_GROUP_SIZE,
    EXPECTED_NCCL_VERSION,
    EXPECTED_WORLD_SIZE,
    runtime_nccl_version,
)


# MCore's default DDP bucket is max(40_000_000, 1_000_000 * dp_size)
# parameters; this holder always uses DP2.
BUCKET_PARAMETERS = 40_000_000
WARMUP_ITERS = 2
MEASURE_ITERS = 8


def dp_groups() -> list[dist.ProcessGroup]:
    """Create Megatron's DP2 groups in the global deterministic order."""

    return [
        dist.new_group(ranks=[local_rank, local_rank + EP_GROUP_SIZE], backend="nccl")
        for local_rank in range(EP_GROUP_SIZE)
    ]


def elapsed_ms(start: torch.cuda.Event, end: torch.cuda.Event, device: torch.device) -> float:
    end.synchronize()
    return float(start.elapsed_time(end))


def reduce_scatter_trial(
    *,
    group: dist.ProcessGroup,
    group_ranks: list[int],
    rank_value: float,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    """Measure the DistOpt gradient reduce-scatter at one native bucket size."""

    output = torch.empty(BUCKET_PARAMETERS, device=device, dtype=dtype)
    input_tensor = torch.full(
        (BUCKET_PARAMETERS * DP_GROUP_SIZE,), rank_value, device=device, dtype=dtype
    )
    for _ in range(WARMUP_ITERS):
        dist.reduce_scatter_tensor(output, input_tensor, group=group)
    torch.cuda.synchronize(device)
    timings = []
    for _ in range(MEASURE_ITERS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        dist.reduce_scatter_tensor(output, input_tensor, group=group)
        end.record()
        timings.append(elapsed_ms(start, end, device))
    # Every member contributes a rank-unique constant.  The reduced chunk must
    # therefore contain the sum of the two explicit cross-node DP ranks, not
    # merely this rank's value multiplied by the group size.
    expected = float(sum(member_rank + 1 for member_rank in group_ranks))
    valid = bool(torch.all(output == expected).item())
    payload_bytes = BUCKET_PARAMETERS * torch.empty((), dtype=dtype).element_size()
    return {
        "collective": "reduce_scatter_tensor",
        "dtype": str(dtype).removeprefix("torch."),
        "bucket_parameters": BUCKET_PARAMETERS,
        "bucket_payload_bytes": payload_bytes,
        "input_bytes": input_tensor.numel() * input_tensor.element_size(),
        "median_ms": statistics.median(timings),
        "p90_ms": sorted(timings)[int(0.9 * (len(timings) - 1))],
        "algorithmic_gbps": payload_bytes / (statistics.median(timings) / 1000.0) / 1e9,
        "iterations": MEASURE_ITERS,
        "value_check": valid,
    }


def all_gather_trial(
    *,
    group: dist.ProcessGroup,
    group_ranks: list[int],
    rank_value: float,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    """Measure the DistOpt parameter all-gather at one native bucket size."""

    input_tensor = torch.full((BUCKET_PARAMETERS,), rank_value, device=device, dtype=dtype)
    output = torch.empty(
        BUCKET_PARAMETERS * DP_GROUP_SIZE, device=device, dtype=dtype
    )
    for _ in range(WARMUP_ITERS):
        dist.all_gather_into_tensor(output, input_tensor, group=group)
    torch.cuda.synchronize(device)
    timings = []
    for _ in range(MEASURE_ITERS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        dist.all_gather_into_tensor(output, input_tensor, group=group)
        end.record()
        timings.append(elapsed_ms(start, end, device))
    expected = torch.empty_like(output)
    expected[:BUCKET_PARAMETERS].fill_(float(group_ranks[0] + 1))
    expected[BUCKET_PARAMETERS:].fill_(float(group_ranks[1] + 1))
    valid = bool(torch.equal(output, expected))
    payload_bytes = BUCKET_PARAMETERS * input_tensor.element_size()
    return {
        "collective": "all_gather_into_tensor",
        "dtype": str(dtype).removeprefix("torch."),
        "bucket_parameters": BUCKET_PARAMETERS,
        "bucket_payload_bytes": payload_bytes,
        "output_bytes": output.numel() * output.element_size(),
        "median_ms": statistics.median(timings),
        "p90_ms": sorted(timings)[int(0.9 * (len(timings) - 1))],
        "algorithmic_gbps": payload_bytes / (statistics.median(timings) / 1000.0) / 1e9,
        "iterations": MEASURE_ITERS,
        "value_check": valid,
    }


def main() -> int:
    if os.environ.get("EP_REUSE_NCCL_COMM") != "0":
        raise RuntimeError("DP2 collective preflight requires EP_REUSE_NCCL_COMM=0")
    if os.environ.get("NCCL_NET_GDR_LEVEL") != "LOC":
        raise RuntimeError("DP2 collective preflight requires NCCL_NET_GDR_LEVEL=LOC")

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
