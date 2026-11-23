"""Fail-fast H100 preflight for EP4 Nemotron single-grouped expert weights.

This deliberately exercises 128 local experts, the geometry that exceeded the
64-entry discrete grouped-GEMM interface in the earlier TE 2.17 FP8 run.  It
uses the supported high-precision primary-weight path; Hopper FP8 blockwise
single-grouped weights remain blocked by Megatron Core's numerical-safety gate.
"""

from __future__ import annotations

import os

os.environ.setdefault("NVTE_GROUPED_LINEAR_SINGLE_PARAM", "1")

import torch
import transformer_engine as te
from transformer_engine.pytorch.ops import GroupedLinear, ScaledSReLU, Sequential


def main() -> None:
    assert torch.cuda.is_available(), "CUDA is required"
    device = torch.device("cuda:0")
    assert torch.cuda.get_device_capability(device)[0] == 9, "preflight requires Hopper"

    groups = 128
    tokens_per_group = 8
    latent_size = 384
    expert_hidden_size = 1024
    dtype = torch.bfloat16

    fc1 = GroupedLinear(
        groups,
        latent_size,
        expert_hidden_size,
        bias=False,
        device=device,
        dtype=dtype,
        single_grouped_weight=True,
    )
    activation = ScaledSReLU()
    fc2 = GroupedLinear(
        groups,
        expert_hidden_size,
        latent_size,
        bias=False,
        device=device,
        dtype=dtype,
        single_grouped_weight=True,
    )
    expert_mlp = Sequential(fc1, activation, fc2)

    assert fc1.single_grouped_weight and fc2.single_grouped_weight
    assert hasattr(fc1, "weight") and not hasattr(fc1, "weight0")
    assert hasattr(fc2, "weight") and not hasattr(fc2, "weight0")

    total_tokens = groups * tokens_per_group
    x = torch.randn(total_tokens, latent_size, device=device, dtype=dtype, requires_grad=True)
    splits = torch.full((groups,), tokens_per_group, device=device, dtype=torch.int32)
    probs = torch.rand(total_tokens, device=device, dtype=dtype)

    torch.cuda.reset_peak_memory_stats(device)
    y = expert_mlp(x, splits, probs, splits)
    loss = y.float().square().mean()
    loss.backward()
    torch.cuda.synchronize(device)

    params = list(expert_mlp.parameters())
    assert y.shape == x.shape
    assert torch.isfinite(y).all().item() and torch.isfinite(loss).item()
    assert x.grad is not None and torch.isfinite(x.grad).all().item()
    assert params and all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params)

    print(
        "PASS",
        f"torch={torch.__version__}",
        f"cuda={torch.version.cuda}",
        f"te={te.__version__}",
        f"te_file={te.__file__}",
        "precision=bf16",
        "single_grouped_weight=true",
        f"groups={groups}",
        f"gpu={torch.cuda.get_device_name(device)}",
        f"shape={tuple(y.shape)}",
        f"loss={loss.item():.8f}",
        f"params={len(params)}",
        f"peak_mib={torch.cuda.max_memory_allocated(device) / 2**20:.1f}",
    )


if __name__ == "__main__":
    main()
