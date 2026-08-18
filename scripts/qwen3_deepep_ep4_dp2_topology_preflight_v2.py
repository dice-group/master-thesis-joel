#!/usr/bin/env python3
"""EP4/DP2 topology gate using Megatron's real DeepEP permutation sequence.

This retry preserves the v1 receipt and replaces its hand-written expert
surrogate with the exact DeepEP manager sequence used by the flex dispatcher:
metadata -> dispatch -> expert permutation -> identity weighted expert ->
unpermutation -> combine.  It remains a no-model, no-throughput probe.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import traceback
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as functional

from qwen3_deepep_ep4_dp2_topology_preflight import (
    DEEPEP_NUM_SMS,
    DP_GROUP_SIZE,
    EP_GROUP_SIZE,
    EXPECTED_EP_TOPOLOGY,
    EXPECTED_NCCL_VERSION,
    EXPECTED_WORLD_SIZE,
    HIDDEN_SIZE,
    NUM_EXPERTS,
    ROUTER_TOPK,
    TOKENS_PER_RANK,
    build_groups,
    loaded_nccl_paths,
    prepare_nvrx_compatibility,
    runtime_nccl_version,
)


# An identity Top-8 expert path accumulates eight BF16 weighted copies of a
# token. One BF16 ulp at this probe's value range is expected even when the
# dispatch, permutation, unpermutation, and combine sequence is correct.
FORWARD_ATOL_BF16 = 0.03125


def qwen_topk_routing(
    *, tokens: int, ep_local_rank: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return Top-8 routing that spreads each token over local EP shards."""

    token_ids = torch.arange(tokens, device=device, dtype=torch.long)
    offsets = torch.arange(ROUTER_TOPK, device=device, dtype=torch.long)
    topk_idx = (
        token_ids[:, None] * ROUTER_TOPK
        + offsets[None, :]
        + ep_local_rank
    ) % NUM_EXPERTS
    topk_weights = torch.full(
        (tokens, ROUTER_TOPK),
        1.0 / ROUTER_TOPK,
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    routing_map = functional.one_hot(topk_idx, num_classes=NUM_EXPERTS).sum(dim=1).bool()
    probs = torch.zeros(
        (tokens, NUM_EXPERTS), device=device, dtype=torch.float32
    ).scatter(1, topk_idx, topk_weights)
    return routing_map, probs, topk_weights


def manager_config() -> SimpleNamespace:
    """Only the frozen dispatcher fields read by Megatron's private manager."""

    return SimpleNamespace(
        moe_router_dtype="fp32",
        moe_expert_capacity_factor=None,
        moe_permute_fusion=True,
        moe_deepep_num_sms=DEEPEP_NUM_SMS,
        moe_router_padding_for_quantization=False,
        # get_align_size_for_quantization() is reached by the manager's
        # permutation path even for this BF16 probe.  Keep its minimal
        # TransformerConfig surface explicit so a missing attribute cannot
        # turn an otherwise valid transport result into a probe failure.
        use_transformer_engine_op_fuser=False,
        fp8=None,
        fp4=None,
    )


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
        "probe_implementation": "mcore_deepep_manager_permute_unpermute_identity_expert",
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
        ep_ranks = list(
            range((rank // EP_GROUP_SIZE) * EP_GROUP_SIZE, (rank // EP_GROUP_SIZE + 1) * EP_GROUP_SIZE)
        )
        dp_ranks = [rank % EP_GROUP_SIZE, rank % EP_GROUP_SIZE + EP_GROUP_SIZE]
        if ep_group.size() != EP_GROUP_SIZE or ep_group.rank() != local_rank:
            raise RuntimeError("local expert subgroup membership/rank mismatch")
        if dp_group.size() != DP_GROUP_SIZE or dp_group.rank() != rank // EP_GROUP_SIZE:
            raise RuntimeError("cross-node data-parallel subgroup membership/rank mismatch")

        import deep_ep

        prepare_nvrx_compatibility()
        from deep_ep.utils import comm as deepep_comm
        from megatron.core.transformer.moe import fused_a2a
        from megatron.core.transformer.moe.token_dispatcher import _DeepepManager

        if deep_ep.Buffer.__name__ != "ElasticCompatBuffer":
            raise RuntimeError(f"unexpected DeepEP Buffer: {deep_ep.Buffer}")
        if fused_a2a.fused_dispatch is None or fused_a2a.fused_combine is None:
            raise RuntimeError("Megatron Core did not activate the DeepEP flex API")

        x = torch.randn(
            TOKENS_PER_RANK,
            HIDDEN_SIZE,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        routing_map, probs, topk_weights = qwen_topk_routing(
            tokens=TOKENS_PER_RANK,
            ep_local_rank=local_rank,
            device=device,
        )
        manager = _DeepepManager(
            group=ep_group,
            num_local_experts=NUM_EXPERTS // EP_GROUP_SIZE,
            router_topk=ROUTER_TOPK,
            num_experts=NUM_EXPERTS,
            config=manager_config(),
        )
        manager.setup_metadata(routing_map, probs)
        dispatched_x = manager.dispatch(
            x, async_finish=True, allocate_on_comm_stream=True
        )
        permuted_x, permuted_probs = manager.get_permuted_hidden_states_by_experts(dispatched_x)
        identity_expert_output = permuted_x * permuted_probs.to(permuted_x.dtype).unsqueeze(-1)
        restored_x = manager.get_restored_hidden_states_by_experts(identity_expert_output)
        combined_x = manager.combine(
            restored_x, async_finish=True, allocate_on_comm_stream=True
        )
        loss = combined_x.float().square().mean()
        loss.backward()
        torch.cuda.synchronize(device)

        # Cross-node DP2 is intentionally limited to a gradient-reduction
        # shaped collective; this probe never builds a model.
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
        tokens_per_expert = manager.get_number_of_tokens_per_expert()
        local_ok = (
            math.isfinite(forward_error)
            and forward_error <= FORWARD_ATOL_BF16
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
                "forward_max_abs_error_tolerance": FORWARD_ATOL_BF16,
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
