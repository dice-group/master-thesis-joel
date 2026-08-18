#!/usr/bin/env python3
"""Diagnose the two-node NCCL path before Qwen's DeepEP EP8 gate.

This is deliberately a no-model probe.  It proves the same eight-rank world
and distinct EP8 subgroup construction used by the DeepEP gate, then runs one
small all-reduce and barrier.  Its JSON stage records are diagnostic only and
must never be treated as DeepEP or throughput evidence.
"""

from __future__ import annotations

import json
import os
import traceback

import torch
import torch.distributed as dist


EXPECTED_WORLD_SIZE = 8
EXPECTED_SUM = sum(range(EXPECTED_WORLD_SIZE))


def emit(*, event: str, rank: int, local_rank: int, **fields: object) -> None:
    print(
        json.dumps(
            {
                "event": event,
                "rank": rank,
                "local_rank": local_rank,
                **fields,
            },
            sort_keys=True,
        ),
        flush=True,
    )


def main() -> int:
    rank = int(os.environ["SLURM_PROCID"])
    local_rank = int(os.environ["SLURM_LOCALID"])
    world_size = int(os.environ["SLURM_NTASKS"])
    ep_group = None
    try:
        if world_size != EXPECTED_WORLD_SIZE:
            raise RuntimeError(f"expected {EXPECTED_WORLD_SIZE} ranks, got {world_size}")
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
        emit(
            event="NCCL_EP8_SUBGROUP_PROBE_STAGE",
            rank=rank,
            local_rank=local_rank,
            stage="world_initialized",
        )

        ep_group = dist.new_group(ranks=list(range(world_size)), backend="nccl")
        if ep_group is dist.group.WORLD:
            raise RuntimeError("new EP8 group unexpectedly aliases WORLD")
        if ep_group.size() != world_size or ep_group.rank() != rank:
            raise RuntimeError("EP8 subgroup membership/rank mismatch")
        emit(
            event="NCCL_EP8_SUBGROUP_PROBE_STAGE",
            rank=rank,
            local_rank=local_rank,
            stage="ep8_group_created",
            group_is_world=False,
            group_size=ep_group.size(),
            group_rank=ep_group.rank(),
        )

        value = torch.tensor(float(rank), device=device)
        dist.all_reduce(value, op=dist.ReduceOp.SUM, group=ep_group)
        torch.cuda.synchronize(device)
        observed_sum = int(value.item())
        if observed_sum != EXPECTED_SUM:
            raise RuntimeError(
                f"EP8 all-reduce produced {observed_sum}, expected {EXPECTED_SUM}"
            )
        emit(
            event="NCCL_EP8_SUBGROUP_PROBE_STAGE",
            rank=rank,
            local_rank=local_rank,
            stage="all_reduce_pass",
            observed_sum=observed_sum,
        )

        dist.barrier(group=ep_group)
        emit(
            event="NCCL_EP8_SUBGROUP_PROBE_PASS",
            rank=rank,
            local_rank=local_rank,
            stage="barrier_pass",
        )
        return 0
    except Exception as exc:
        emit(
            event="NCCL_EP8_SUBGROUP_PROBE_FAIL",
            rank=rank,
            local_rank=local_rank,
            error_type=type(exc).__name__,
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        return 1
    finally:
        if ep_group is not None:
            dist.destroy_process_group(ep_group)
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
