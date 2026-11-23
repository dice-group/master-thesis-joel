#!/usr/bin/env python3
"""Validate DeepEP V2 through a distinct all-ranks expert subgroup.

The earlier compatibility preflight used ``dist.group.WORLD`` and passed, but
the full EP8 model supplied Megatron Core's distinct ETPxEP process group and
crashed while DeepEP inspected a reused NCCL communicator pointer.  This test
recreates that exact process-group distinction while forcing DeepEP to create
and own a communicator (``EP_REUSE_NCCL_COMM=0``).
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from packaging.version import Version


EXPECTED_WORLD_SIZE = 8
EXPECTED_NCCL_VERSION = 23007
EXPECTED_TOPOLOGY = {
    "num_rdma_ranks": 2,
    "num_nvlink_ranks": 4,
    "num_scaleout_ranks": 2,
    "num_scaleup_ranks": 4,
}


def runtime_nccl_version() -> int:
    library = ctypes.CDLL("libnccl.so.2")
    version = ctypes.c_int()
    status = library.ncclGetVersion(ctypes.byref(version))
    if status != 0:
        raise RuntimeError(f"ncclGetVersion failed with status {status}")
    return int(version.value)


def loaded_nccl_paths() -> list[str]:
    return sorted(
        {
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text(encoding="utf-8").splitlines()
            if "libnccl" in line
        }
    )


def prepare_nvrx_compatibility() -> None:
    """Match the recipe launcher's narrow compatibility shim."""

    nvrx = importlib.import_module("nvidia_resiliency_ext")
    if not hasattr(nvrx, "__version__"):
        try:
            nvrx.__version__ = importlib.metadata.version("nvidia-resiliency-ext")
        except importlib.metadata.PackageNotFoundError:
            nvrx.__version__ = importlib.metadata.version("nvidia_resiliency_ext")
    if Version(str(nvrx.__version__)) < Version("0.6.0"):
        importlib.import_module("nvidia_resiliency_ext.inprocess")
        for module_name in (
            "nvidia_resiliency_ext.checkpointing.async_ckpt.core",
            "nvidia_resiliency_ext.checkpointing.async_ckpt.cached_metadata_filesystem_reader",
            "nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async",
            "nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver",
        ):
            sys.modules[module_name] = None


def main() -> None:
    if os.environ.get("EP_REUSE_NCCL_COMM") != "0":
        raise RuntimeError("preflight requires EP_REUSE_NCCL_COMM=0")

    rank = int(os.environ["SLURM_PROCID"])
    local_rank = int(os.environ["SLURM_LOCALID"])
    world_size = int(os.environ["SLURM_NTASKS"])
    if world_size != EXPECTED_WORLD_SIZE:
        raise RuntimeError(f"expected eight ranks, got {world_size}")

    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        "nccl",
        init_method="env://",
        rank=rank,
        world_size=world_size,
        device_id=torch.device("cuda", local_rank),
    )
    ep_group = None
    buffer = None
    try:
        # This has the same members as WORLD but must be a distinct process
        # group, matching Megatron Core's ETPxEP group for EP8/ETP1.
        ep_group = dist.new_group(ranks=list(range(world_size)), backend="nccl")
        if ep_group is dist.group.WORLD:
            raise RuntimeError("new expert group unexpectedly aliases WORLD")
        if ep_group.size() != world_size or ep_group.rank() != rank:
            raise RuntimeError("expert subgroup membership/rank mismatch")

        import deep_ep

        prepare_nvrx_compatibility()
        from deep_ep.utils import comm as deepep_comm
        from megatron.core.transformer.moe import fused_a2a

        if deep_ep.Buffer.__name__ != "ElasticCompatBuffer":
            raise RuntimeError(f"unexpected DeepEP Buffer: {deep_ep.Buffer}")
        if fused_a2a.fused_dispatch is None or fused_a2a.fused_combine is None:
            raise RuntimeError("Megatron Core did not activate the DeepEP flex API")
        fused_a2a.set_deepep_num_sms(20)

        tokens, hidden, num_experts = 128, 1664, 32
        token_ids = torch.arange(tokens, device="cuda", dtype=torch.float32)
        x = (
            (token_ids[:, None] + rank * tokens)
            .expand(tokens, hidden)
            .to(torch.bfloat16)
            .contiguous()
            .requires_grad_(True)
        )
        topk_idx = ((torch.arange(tokens, device="cuda") + rank) % num_experts).to(
            deep_ep.topk_idx_t
        )[:, None]
        topk_weights = torch.ones(
            (tokens, 1), device="cuda", dtype=torch.float32, requires_grad=True
        )

        # Do not prime the subgroup with a PyTorch collective.  DeepEP must
        # take its EP_REUSE=0 branch and construct the owned communicator used
        # by the real ElasticBuffer path.
        recv_x, _, recv_weights, tokens_per_expert, handle = fused_a2a.fused_dispatch(
            x,
            topk_idx,
            topk_weights,
            num_experts,
            ep_group,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        expert_like = recv_x * recv_weights.sum(dim=-1, keepdim=True).to(recv_x.dtype)
        combined_x, _ = fused_a2a.fused_combine(
            expert_like,
            ep_group,
            handle,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        forward_error = float((combined_x.float() - x.detach().float()).abs().max().item())
        combined_x.float().mean().backward()
        torch.cuda.synchronize()

        buffer = fused_a2a._buffer
        elastic = buffer._elastic
        comm_handle = deepep_comm._storage.get(ep_group)
        paths = loaded_nccl_paths()
        nccl_version = runtime_nccl_version()
        topology = {
            "num_rdma_ranks": int(elastic.num_rdma_ranks),
            "num_nvlink_ranks": int(elastic.num_nvlink_ranks),
            "num_scaleout_ranks": int(elastic.num_scaleout_ranks),
            "num_scaleup_ranks": int(elastic.num_scaleup_ranks),
        }
        local_ok = (
            forward_error == 0.0
            and x.grad is not None
            and topk_weights.grad is not None
            and bool(torch.isfinite(x.grad).all().item())
            and bool(torch.isfinite(topk_weights.grad).all().item())
            and int(tokens_per_expert.sum().item()) == tokens
            and comm_handle is not None
            and bool(comm_handle.managed)
            and nccl_version == EXPECTED_NCCL_VERSION
            and len(paths) == 1
            and "/nccl_site/nvidia/nccl/lib/libnccl.so.2" in paths[0]
            and topology == EXPECTED_TOPOLOGY
        )
        ok = torch.tensor(int(local_ok), device="cuda")
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=ep_group)

        payload = {
            "event": (
                "DEEPEP_MCORE_SUBGROUP_PASS"
                if int(ok.item()) == 1
                else "DEEPEP_MCORE_SUBGROUP_FAIL"
            ),
            "rank": rank,
            "local_rank": local_rank,
            "hostname": os.uname().nodename.split(".", 1)[0],
            "world_size": world_size,
            "group_is_world": ep_group is dist.group.WORLD,
            "group_size": ep_group.size(),
            "group_rank": ep_group.rank(),
            "ep_reuse_nccl_comm": os.environ["EP_REUSE_NCCL_COMM"],
            "deepep_comm_managed": bool(comm_handle and comm_handle.managed),
            "buffer_class": type(buffer).__name__,
            "runtime_nccl_version": nccl_version,
            "loaded_nccl_paths": paths,
            **topology,
            "forward_max_abs_error": forward_error,
            "x_grad_finite": bool(x.grad is not None and torch.isfinite(x.grad).all().item()),
            "router_grad_finite": bool(
                topk_weights.grad is not None and torch.isfinite(topk_weights.grad).all().item()
            ),
            "tokens_per_expert_sum": int(tokens_per_expert.sum().item()),
            "memory_allocated_gib": torch.cuda.memory_allocated() / 2**30,
            "memory_reserved_gib": torch.cuda.memory_reserved() / 2**30,
        }
        print(json.dumps(payload, sort_keys=True), flush=True)
        if int(ok.item()) != 1:
            raise RuntimeError("DeepEP subgroup health gate failed on at least one rank")

        dist.barrier(group=ep_group)
        buffer.destroy()
        buffer = None
        deepep_comm.destroy_all_managed_nccl_comm()
        dist.barrier(group=ep_group)
    finally:
        if buffer is not None and hasattr(buffer, "destroy"):
            buffer.destroy()
        if ep_group is not None:
            dist.destroy_process_group(ep_group)
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
