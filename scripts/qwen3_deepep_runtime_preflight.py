#!/usr/bin/env python3
"""Fail-fast Qwen L33 EP4/Top-8 DeepEP runtime preflight on four H100s.

This is a diagnostic gate, not throughput evidence. It exercises Megatron
Core's fused DeepEP dispatch/combine API with the Qwen hidden width, expert
count, Top-K, and EP world size before constructing the full model.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
import traceback
from typing import Any

import torch
import torch.distributed as dist


EXPECTED_WORLD_SIZE = 4
HIDDEN_SIZE = 1280
NUM_EXPERTS = 128
ROUTER_TOPK = 8
TOKENS_PER_RANK = 128
DEEPEP_NUM_SMS = 20


def cuda_version_tuple(value: str | None) -> tuple[int, int]:
    parts = str(value or "0.0").split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"invalid CUDA version: {value!r}") from exc


def blockwise_fp8_supported(
    *, torch_cuda: str | None, capability: tuple[int, int]
) -> bool:
    return capability >= (9, 0) and cuda_version_tuple(torch_cuda) >= (12, 9)


def qwen_topk_routing(
    *, tokens: int, rank: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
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


def _rank_env(name: str, slurm_name: str, default: int = 0) -> int:
    return int(os.environ.get(name, os.environ.get(slurm_name, str(default))))


def main() -> int:
    rank = _rank_env("RANK", "SLURM_PROCID")
    local_rank = _rank_env("LOCAL_RANK", "SLURM_LOCALID")
    world_size = _rank_env("WORLD_SIZE", "SLURM_NTASKS", 1)
    payload: dict[str, Any] = {
        "event": "QWEN3_DEEPEP_PREFLIGHT_FAIL",
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "hidden_size": HIDDEN_SIZE,
        "num_experts": NUM_EXPERTS,
        "router_topk": ROUTER_TOPK,
    }
    try:
        if world_size != EXPECTED_WORLD_SIZE:
            raise RuntimeError(
                f"Qwen EP4 preflight requires {EXPECTED_WORLD_SIZE} ranks, got {world_size}"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        capability = torch.cuda.get_device_capability(device)
        if capability < (9, 0):
            raise RuntimeError(f"Qwen preflight requires H100/SM90, got {capability}")

        dist.init_process_group(
            "nccl",
            rank=rank,
            world_size=world_size,
            device_id=device,
        )
        import deep_ep
        from megatron.core.transformer.moe import fused_a2a

        if not deep_ep.Buffer.is_sm90_compiled():
            raise RuntimeError("DeepEP is not compiled for SM90")
        if fused_a2a.fused_dispatch is None or fused_a2a.fused_combine is None:
            raise RuntimeError("Megatron Core did not activate the DeepEP fused API")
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
        recv_x, _, recv_weights, tokens_per_expert, handle = fused_a2a.fused_dispatch(
            x,
            topk_idx,
            topk_weights,
            NUM_EXPERTS,
            dist.group.WORLD,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        expert_like = recv_x * recv_weights.sum(dim=-1, keepdim=True).to(recv_x.dtype)
        combined_x, _ = fused_a2a.fused_combine(
            expert_like,
            dist.group.WORLD,
            handle,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        loss = combined_x.float().square().mean()
        loss.backward()
        torch.cuda.synchronize(device)

        local_ok = bool(
            combined_x.shape == x.shape
            and torch.isfinite(combined_x).all().item()
            and math.isfinite(float(loss.item()))
            and x.grad is not None
            and torch.isfinite(x.grad).all().item()
            and topk_weights.grad is not None
            and torch.isfinite(topk_weights.grad).all().item()
            and int(tokens_per_expert.sum().item())
            == TOKENS_PER_RANK * ROUTER_TOPK
        )
        globally_ok = torch.tensor(int(local_ok), device=device)
        dist.all_reduce(globally_ok, op=dist.ReduceOp.MIN)
        payload.update(
            {
                "event": (
                    "QWEN3_DEEPEP_PREFLIGHT_PASS"
                    if int(globally_ok.item()) == 1
                    else "QWEN3_DEEPEP_PREFLIGHT_FAIL"
                ),
                "host": os.uname().nodename.split(".", 1)[0],
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "deep_ep": importlib.metadata.version("deep_ep"),
                "cuda_device": torch.cuda.get_device_name(device),
                "cuda_capability": list(capability),
                "sm90_compiled": True,
                "deepep_num_sms": DEEPEP_NUM_SMS,
                "tokens_per_expert_sum": int(tokens_per_expert.sum().item()),
                "loss": float(loss.item()),
                "x_grad_finite": bool(torch.isfinite(x.grad).all().item()),
                "router_grad_finite": bool(
                    torch.isfinite(topk_weights.grad).all().item()
                ),
                "blockwise_fp8_supported": blockwise_fp8_supported(
                    torch_cuda=torch.version.cuda, capability=capability
                ),
            }
        )
        print(json.dumps(payload, sort_keys=True), flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return 0 if int(globally_ok.item()) == 1 else 1
    except Exception as exc:
        payload.update(
            {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        print(json.dumps(payload, sort_keys=True), flush=True)
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
