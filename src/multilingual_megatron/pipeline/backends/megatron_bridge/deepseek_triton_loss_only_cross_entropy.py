"""Exact TP1 BF16 loss-only/recomputed cross entropy Triton kernels.

This module is imported only by the explicit DeepSeek CE experiment.  The
forward kernel never materializes a vocabulary-sized gradient.  The backward
kernel recomputes the row softmax in FP32 registers and overwrites the dead
BF16 logits storage with the scaled input gradient.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


_SUPPORTED_LOGITS_SHAPES = (
    (4096, 2, 129280),
    (4096, 3, 129280),
)
_BLOCK_SIZE = 32768
_IGNORE_INDEX = -100


@triton.jit
def _loss_only_forward_kernel(
    logits_ptr,
    logits_row_stride,
    labels_ptr,
    loss_ptr,
    n_cols,
    ignore_index,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute one unreduced CE loss per row without a gradient output."""

    row = tl.program_id(0).to(tl.int64)
    row_logits_ptr = logits_ptr + row * logits_row_stride
    target = tl.load(labels_ptr + row)
    target_in_range = (target >= 0) & (target < n_cols)
    safe_target = tl.where(target_in_range, target, 0)
    target_logit = tl.load(
        row_logits_ptr + safe_target,
    ).to(tl.float32)

    row_max = float("-inf")
    row_sum = 0.0
    for start in range(0, n_cols, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        values = tl.load(
            row_logits_ptr + offsets,
            mask=offsets < n_cols,
            other=float("-inf"),
        ).to(tl.float32)
        block_max = tl.max(values)
        next_max = tl.maximum(row_max, block_max)
        row_sum = row_sum * tl.exp(row_max - next_max) + tl.sum(
            tl.exp(values - next_max)
        )
        row_max = next_max

    loss = tl.where(
        target == ignore_index,
        0.0,
        tl.where(
            target_in_range,
            -(target_logit - row_max - tl.log(row_sum)),
            float("inf"),
        ),
    )
    tl.store(loss_ptr + row, loss)


@triton.jit
def _recomputed_backward_inplace_kernel(
    logits_and_grad_ptr,
    logits_row_stride,
    labels_ptr,
    grad_output_ptr,
    n_cols,
    ignore_index,
    BLOCK_SIZE: tl.constexpr,
):
    """Recompute FP32 softmax and store the scaled gradient as BF16 in place."""

    row = tl.program_id(0).to(tl.int64)
    row_logits_ptr = logits_and_grad_ptr + row * logits_row_stride
    target = tl.load(labels_ptr + row)
    grad_output = tl.load(grad_output_ptr + row).to(tl.float32)
    active_row = target != ignore_index

    row_max = float("-inf")
    row_sum = 0.0
    for start in range(0, n_cols, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        values = tl.load(
            row_logits_ptr + offsets,
            mask=offsets < n_cols,
            other=float("-inf"),
        ).to(tl.float32)
        block_max = tl.max(values)
        next_max = tl.maximum(row_max, block_max)
        row_sum = row_sum * tl.exp(row_max - next_max) + tl.sum(
            tl.exp(values - next_max)
        )
        row_max = next_max

    # Each program owns one complete row.  All logits have been consumed before
    # this destructive second pass begins, so the input and output may alias.
    for start in range(0, n_cols, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        values = tl.load(
            row_logits_ptr + offsets,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        probability = tl.exp(values - row_max) / row_sum
        one_hot = tl.where(offsets == target, 1.0, 0.0)
        gradient = tl.where(
            active_row,
            (probability - one_hot) * grad_output,
            0.0,
        )
        # The pointer element type is BF16.  Triton keeps the expression in FP32
        # registers and performs the only rounding at this final store.
        tl.store(row_logits_ptr + offsets, gradient, mask=mask)


class ExactTP1BF16LossOnlyCrossEntropy:
    """Small launch wrapper with an intentionally fixed, inspectable contract."""

    backend_name = "study_triton_exact_tp1_bf16_loss_only_recompute"
    forward_fp32_vocab_gradient_bytes = 0
    backward_fp32_vocab_temporary_bytes = 0
    supported_logits_shapes = _SUPPORTED_LOGITS_SHAPES

    @staticmethod
    def _validate(logits: torch.Tensor, labels: torch.Tensor) -> None:
        if tuple(logits.shape) not in _SUPPORTED_LOGITS_SHAPES:
            raise RuntimeError(
                "Triton CE logits shape "
                f"{tuple(logits.shape)!r} not in {_SUPPORTED_LOGITS_SHAPES!r}"
            )
        if logits.dtype != torch.bfloat16 or logits.device.type != "cuda":
            raise RuntimeError("Triton CE requires CUDA BF16 logits")
        if not logits.is_contiguous() or logits.storage_offset() != 0:
            raise RuntimeError("Triton CE requires base contiguous logits storage")
        if tuple(labels.shape) != tuple(logits.shape[:-1]):
            raise RuntimeError("Triton CE labels do not match the exact logits rows")
        if labels.dtype != torch.int64 or labels.device != logits.device:
            raise RuntimeError("Triton CE requires CUDA int64 labels on the logits device")
        if not labels.is_contiguous():
            raise RuntimeError("Triton CE requires contiguous labels")

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        self._validate(logits, labels)
        n_rows = labels.numel()
        loss = torch.empty(labels.shape, dtype=torch.float32, device=logits.device)
        _loss_only_forward_kernel[(n_rows,)](
            logits,
            logits.stride(-2),
            labels,
            loss,
            logits.shape[-1],
            _IGNORE_INDEX,
            BLOCK_SIZE=_BLOCK_SIZE,
            num_warps=32,
        )
        return loss

    def backward_inplace(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        grad_output: torch.Tensor,
    ) -> torch.Tensor:
        self._validate(logits, labels)
        if tuple(grad_output.shape) != tuple(labels.shape):
            raise RuntimeError("Triton CE grad_output does not match the loss shape")
        if grad_output.device != logits.device or not grad_output.is_floating_point():
            raise RuntimeError("Triton CE grad_output must be floating point on the logits device")
        grad_output = grad_output.contiguous()
        _recomputed_backward_inplace_kernel[(labels.numel(),)](
            logits,
            logits.stride(-2),
            labels,
            grad_output,
            logits.shape[-1],
            _IGNORE_INDEX,
            BLOCK_SIZE=_BLOCK_SIZE,
            num_warps=32,
        )
        return logits


def build_exact_tp1_bf16_loss_only_runner() -> ExactTP1BF16LossOnlyCrossEntropy:
    """Return the exact runner; importing this module proves Triton availability."""

    return ExactTP1BF16LossOnlyCrossEntropy()
