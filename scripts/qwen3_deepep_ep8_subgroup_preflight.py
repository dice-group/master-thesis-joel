#!/usr/bin/env python3
"""Gate Qwen L33 Top-8 DeepEP on an eight-rank, two-node subgroup.

This is deliberately a runtime and topology check, not throughput evidence.
It recreates Megatron Core's distinct EP8 communicator and requires DeepEP to
own it, while retaining the Qwen L33 hidden width, 128 experts, and Top-8
routing geometry.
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
EXPECTED_NCCL_VERSION = 23007
EXPECTED_TOPOLOGY = {
    "num_rdma_ranks": 2,
    "num_nvlink_ranks": 4,
    "num_scaleout_ranks": 2,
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
    *, tokens: int, rank: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return deterministic Top-8 Qwen-shaped routing with normalized weights."""

    token_ids = torch.arange(tokens, device=device, dtype=torch.long)
    offsets = torch.arange(ROUTER_TOPK, device=device, dtype=torch.long)
    expert_ids = (
        token_ids[:, None] * ROUTER_TOPK
        + offsets[None, :]
        + rank * ROUTER_TOPK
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
    """Meet DeepEP's contiguous reverse Top-8-weight interface contract.

    The tiny preflight surrogate reduces the received Top-8 weights, whose
    backwards expansion is stride-zero.  Production expert computation
    materializes a per-route gradient before it reaches ``FusedDispatch``;
    materialize the equivalent test-only gradient here rather than testing an
    accidental autograd layout.
    """

    return gradient.contiguous()


def main() -> int:
    if os.environ.get("EP_REUSE_NCCL_COMM") != "0":
        raise RuntimeError("preflight requires EP_REUSE_NCCL_COMM=0")
    if os.environ.get("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN") != "4":
        raise RuntimeError(
            "preflight requires NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=4"
        )

    rank = int(os.environ["SLURM_PROCID"])
    local_rank = int(os.environ["SLURM_LOCALID"])
    world_size = int(os.environ["SLURM_NTASKS"])
    payload: dict[str, Any] = {
        "event": "DEEPEP_MCORE_SUBGROUP_FAIL",
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "hidden_size": HIDDEN_SIZE,
        "num_experts": NUM_EXPERTS,
        "router_topk": ROUTER_TOPK,
        "expected_tokens_per_expert_sum": TOKENS_PER_RANK * ROUTER_TOPK,
    }
    ep_group = None
    buffer = None
    emitted = False
    try:
        if world_size != EXPECTED_WORLD_SIZE:
            raise RuntimeError(f"expected eight ranks, got {world_size}")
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

        # This is deliberately distinct from WORLD, matching Megatron Core's
        # ETPxEP group for EP8/ETP1 rather than exercising a weaker WORLD path.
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
        fused_a2a.set_deepep_num_sms(DEEPEP_NUM_SMS)

        x = torch.randn(
            TOKENS_PER_RANK,
            HIDDEN_SIZE,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        topk_idx, topk_weights = qwen_topk_routing(
            tokens=TOKENS_PER_RANK, rank=rank, device=device
        )
        topk_idx = topk_idx.to(deep_ep.topk_idx_t)

        # Do not prime the subgroup with a PyTorch collective. DeepEP must
        # construct and own the NCCL communicator on its EP_REUSE=0 path.
        recv_x, _, recv_weights, tokens_per_expert, handle = fused_a2a.fused_dispatch(
            x,
            topk_idx,
            topk_weights,
            NUM_EXPERTS,
            ep_group,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        # ``FusedDispatch.backward`` passes this gradient to DeepEP combine,
        # which requires a contiguous float32 Top-8 tensor.  The reduction
        # below is intentionally minimal and would otherwise produce a
        # stride-zero expanded gradient unlike the real expert path.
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
            and int(tokens_per_expert.sum().item())
            == TOKENS_PER_RANK * ROUTER_TOPK
            and comm_handle is not None
            and bool(comm_handle.managed)
            and nccl_version == EXPECTED_NCCL_VERSION
            and len(paths) == 1
            and "/nccl_site/nvidia/nccl/lib/libnccl.so.2" in paths[0]
            and topology == EXPECTED_TOPOLOGY
        )
        ok = torch.tensor(int(local_ok), device=device)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=ep_group)
        payload.update(
            {
                "event": (
                    "DEEPEP_MCORE_SUBGROUP_PASS"
                    if int(ok.item()) == 1
                    else "DEEPEP_MCORE_SUBGROUP_FAIL"
                ),
                "hostname": os.uname().nodename.split(".", 1)[0],
                "group_is_world": ep_group is dist.group.WORLD,
                "group_size": ep_group.size(),
                "group_rank": ep_group.rank(),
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
                "memory_allocated_gib": torch.cuda.memory_allocated(device) / 2**30,
                "memory_reserved_gib": torch.cuda.memory_reserved(device) / 2**30,
            }
        )
        print(json.dumps(payload, sort_keys=True), flush=True)
        emitted = True
        if int(ok.item()) != 1:
            return 1

        dist.barrier(group=ep_group)
        buffer.destroy()
        buffer = None
        deepep_comm.destroy_all_managed_nccl_comm()
        dist.barrier(group=ep_group)
        return 0
    except Exception as exc:
        payload.update(
            {
                "event": "DEEPEP_MCORE_SUBGROUP_FAIL",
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
        if ep_group is not None:
            dist.destroy_process_group(ep_group)
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
