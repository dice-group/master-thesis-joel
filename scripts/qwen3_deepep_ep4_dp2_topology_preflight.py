#!/usr/bin/env python3
"""Gate the locality assumptions of Qwen L33 EP4/DP2 without model training.

The live holder has two four-GPU H100 nodes.  This probe deliberately creates
the rank groups that Megatron's ``tp-cp-ep-dp-pp`` ordering gives an EP4/DP2
run: EP groups [0..3] and [4..7], plus DP groups [0,4] through [3,7].  It runs
one Qwen-shaped Top-8 DeepEP dispatch/combine/backward inside each local EP
group and a small cross-node NCCL all-reduce inside each DP group.

It is a topology gate only.  It neither builds the Qwen model nor reports
throughput evidence.
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import traceback
from typing import Any

import torch
import torch.distributed as dist
from packaging.version import Version


EXPECTED_WORLD_SIZE = 8
EP_GROUP_SIZE = 4
DP_GROUP_SIZE = 2
EXPECTED_NCCL_VERSION = 23007
EXPECTED_EP_TOPOLOGY = {
    "num_rdma_ranks": 1,
    "num_nvlink_ranks": 4,
    "num_scaleout_ranks": 1,
    "num_scaleup_ranks": 4,
}
HIDDEN_SIZE = 1280
NUM_EXPERTS = 128
ROUTER_TOPK = 8
TOKENS_PER_RANK = 128
DEEPEP_NUM_SMS = 20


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
    """Match the narrow runtime compatibility shim used by the recipe."""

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


def qwen_topk_routing(
    *, tokens: int, ep_local_rank: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return balanced, remote-exercising Top-8 Qwen-shaped routing.

    Each rank contributes assignments to all 128 experts.  With EP4 this
    exercises all four local expert shards rather than accidentally testing a
    self-routed path only.
    """

    token_ids = torch.arange(tokens, device=device, dtype=torch.long)
    offsets = torch.arange(ROUTER_TOPK, device=device, dtype=torch.long)
    expert_ids = (
        token_ids[:, None] * ROUTER_TOPK
        + offsets[None, :]
        + ep_local_rank
    ) % NUM_EXPERTS
    weights = torch.full(
        (tokens, ROUTER_TOPK),
        1.0 / ROUTER_TOPK,
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    return expert_ids, weights


def materialize_router_gradient(gradient: torch.Tensor) -> torch.Tensor:
    """Meet DeepEP's contiguous reverse Top-8-weight interface contract."""

    return gradient.contiguous()


def build_groups() -> tuple[list[dist.ProcessGroup], list[dist.ProcessGroup]]:
    """Create all groups in the global deterministic order Megatron uses."""

    ep_groups = [
        dist.new_group(ranks=list(range(start, start + EP_GROUP_SIZE)), backend="nccl")
        for start in range(0, EXPECTED_WORLD_SIZE, EP_GROUP_SIZE)
    ]
    dp_groups = [
        dist.new_group(ranks=[local_rank, local_rank + EP_GROUP_SIZE], backend="nccl")
        for local_rank in range(EP_GROUP_SIZE)
    ]
    return ep_groups, dp_groups


def main() -> int:
    if os.environ.get("DEEPEP_USE_ELASTIC_COMPAT") != "1":
        raise RuntimeError("EP4/DP2 topology preflight requires ElasticCompat DeepEP")
    if os.environ.get("EP_REUSE_NCCL_COMM") != "0":
        raise RuntimeError("EP4/DP2 topology preflight requires EP_REUSE_NCCL_COMM=0")
    if os.environ.get("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN") != "4":
        raise RuntimeError(
            "EP4/DP2 topology preflight requires NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=4"
        )

    rank = int(os.environ["SLURM_PROCID"])
    local_rank = int(os.environ["SLURM_LOCALID"])
    world_size = int(os.environ["SLURM_NTASKS"])
    payload: dict[str, Any] = {
        "event": "DEEPEP_EP4_DP2_TOPOLOGY_FAIL",
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "hidden_size": HIDDEN_SIZE,
        "num_experts": NUM_EXPERTS,
        "router_topk": ROUTER_TOPK,
        "local_assignment_count": TOKENS_PER_RANK * ROUTER_TOPK,
    }
    ep_group = None
    dp_group = None
    buffer = None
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
        capability = torch.cuda.get_device_capability(device)
        if capability < (9, 0):
            raise RuntimeError(f"Qwen preflight requires H100/SM90, got {capability}")
        properties = torch.cuda.get_device_properties(device)
        dist.init_process_group(
            "nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
            device_id=device,
        )
        ep_groups, dp_groups = build_groups()
        ep_group = ep_groups[rank // EP_GROUP_SIZE]
        dp_group = dp_groups[rank % EP_GROUP_SIZE]
        ep_ranks = list(range((rank // EP_GROUP_SIZE) * EP_GROUP_SIZE, (rank // EP_GROUP_SIZE + 1) * EP_GROUP_SIZE))
        dp_ranks = [rank % EP_GROUP_SIZE, rank % EP_GROUP_SIZE + EP_GROUP_SIZE]
        if ep_group.size() != EP_GROUP_SIZE or ep_group.rank() != local_rank:
            raise RuntimeError("local expert subgroup membership/rank mismatch")
        if dp_group.size() != DP_GROUP_SIZE or dp_group.rank() != rank // EP_GROUP_SIZE:
            raise RuntimeError("cross-node data-parallel subgroup membership/rank mismatch")

        import deep_ep

        prepare_nvrx_compatibility()
        from deep_ep.utils import comm as deepep_comm
        from megatron.core.transformer.moe import fused_a2a

        if deep_ep.Buffer.__name__ != "ElasticCompatBuffer":
            raise RuntimeError(f"unexpected DeepEP Buffer: {deep_ep.Buffer}")
        if fused_a2a.fused_dispatch is None or fused_a2a.fused_combine is None:
            raise RuntimeError("Megatron Core did not activate the DeepEP flex API")
        fused_a2a.set_deepep_num_sms(DEEPEP_NUM_SMS)

        x = torch.randn(
            TOKENS_PER_RANK,
            HIDDEN_SIZE,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        topk_idx, topk_weights = qwen_topk_routing(
            tokens=TOKENS_PER_RANK,
            ep_local_rank=local_rank,
            device=device,
        )
        topk_idx = topk_idx.to(deep_ep.topk_idx_t)

        # The EP group is deliberately local.  No PyTorch collective primes
        # it: ElasticCompat must construct and own its distinct communicator.
        recv_x, _, recv_weights, tokens_per_expert, handle = fused_a2a.fused_dispatch(
            x,
            topk_idx,
            topk_weights,
            NUM_EXPERTS,
            ep_group,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        recv_weights.register_hook(materialize_router_gradient)
        expert_like = recv_x * recv_weights.sum(dim=-1, keepdim=True).to(recv_x.dtype)
        combined_x, _ = fused_a2a.fused_combine(
            expert_like,
            ep_group,
            handle,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        loss = combined_x.float().square().mean()
        loss.backward()
        torch.cuda.synchronize(device)

        # Match the cross-node gradient-reduction shape of DP2 without
        # constructing a model or treating this as throughput evidence.
        dp_value = torch.tensor(float(rank + 1), device=device)
        dist.all_reduce(dp_value, op=dist.ReduceOp.SUM, group=dp_group)
        partner = rank + EP_GROUP_SIZE if rank < EP_GROUP_SIZE else rank - EP_GROUP_SIZE
        dp_all_reduce_ok = float(dp_value.item()) == float(rank + partner + 2)
        dist.barrier(group=dp_group)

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
        forward_error = float(
            (combined_x.float() - x.detach().float()).abs().max().item()
        )
        local_ok = (
            forward_error == 0.0
            and math.isfinite(float(loss.item()))
            and x.grad is not None
            and topk_weights.grad is not None
            and bool(torch.isfinite(x.grad).all().item())
            and bool(torch.isfinite(topk_weights.grad).all().item())
            and int(tokens_per_expert.sum().item()) == TOKENS_PER_RANK * ROUTER_TOPK
            and comm_handle is not None
            and bool(comm_handle.managed)
            and nccl_version == EXPECTED_NCCL_VERSION
            and len(paths) == 1
            and "/nccl_site/nvidia/nccl/lib/libnccl.so.2" in paths[0]
            and topology == EXPECTED_EP_TOPOLOGY
            and dp_all_reduce_ok
        )
        global_ok = torch.tensor(int(local_ok), device=device)
        dist.all_reduce(global_ok, op=dist.ReduceOp.MIN)
        payload.update(
            {
                "event": (
                    "DEEPEP_EP4_DP2_TOPOLOGY_PASS"
                    if int(global_ok.item()) == 1
                    else "DEEPEP_EP4_DP2_TOPOLOGY_FAIL"
                ),
                "hostname": os.uname().nodename.split(".", 1)[0],
                "ep_group_ranks": ep_ranks,
                "ep_group_is_world": ep_group is dist.group.WORLD,
                "ep_group_size": ep_group.size(),
                "ep_group_rank": ep_group.rank(),
                "dp_group_ranks": dp_ranks,
                "dp_group_is_world": dp_group is dist.group.WORLD,
                "dp_group_size": dp_group.size(),
                "dp_group_rank": dp_group.rank(),
                "ep_reuse_nccl_comm": os.environ["EP_REUSE_NCCL_COMM"],
                "hybrid_ep_ranks_per_nvlink_domain": os.environ[
                    "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN"
                ],
                "deepep_comm_managed": bool(comm_handle and comm_handle.managed),
                "buffer_class": type(buffer).__name__,
                "runtime_nccl_version": nccl_version,
                "loaded_nccl_paths": paths,
                "cuda_device": torch.cuda.get_device_name(device),
                "cuda_capability": list(capability),
                "cuda_memory_total_gib": properties.total_memory / 2**30,
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "deep_ep": importlib.metadata.version("deep_ep"),
                "deepep_num_sms": DEEPEP_NUM_SMS,
                **topology,
                "forward_max_abs_error": forward_error,
                "loss": float(loss.item()),
                "x_grad_finite": bool(
                    x.grad is not None and torch.isfinite(x.grad).all().item()
                ),
                "router_grad_finite": bool(
                    topk_weights.grad is not None
                    and torch.isfinite(topk_weights.grad).all().item()
                ),
                "tokens_per_expert_sum": int(tokens_per_expert.sum().item()),
                "dp_all_reduce_value": float(dp_value.item()),
                "dp_all_reduce_ok": dp_all_reduce_ok,
                "memory_allocated_gib": torch.cuda.memory_allocated(device) / 2**30,
                "memory_reserved_gib": torch.cuda.memory_reserved(device) / 2**30,
            }
        )
        print(json.dumps(payload, sort_keys=True), flush=True)
        emitted = True
        if int(global_ok.item()) != 1:
            return 1

        dist.barrier(group=ep_group)
        buffer.destroy()
        buffer = None
        deepep_comm.destroy_all_managed_nccl_comm()
        dist.barrier(group=dp_group)
        return 0
    except Exception as exc:
        payload.update(
            {
                "event": "DEEPEP_EP4_DP2_TOPOLOGY_FAIL",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        if not emitted:
            print(json.dumps(payload, sort_keys=True), flush=True)
        return 1
    finally:
        if buffer is not None and hasattr(buffer, "destroy"):
            buffer.destroy()
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
