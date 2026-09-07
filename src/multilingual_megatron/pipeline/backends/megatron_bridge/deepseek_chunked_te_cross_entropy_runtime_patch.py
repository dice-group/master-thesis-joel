"""Opt-in chunked Transformer Engine cross entropy for the DeepSeek MBS3 gate.

Transformer Engine 2.19 saves a full FP32 vocabulary-gradient tensor during
cross-entropy forward.  The exact Stage-2 MBS3 logits need about 5.9 GiB for
that tensor and OOM after the otherwise successful forward pass.  This narrow
runtime experiment computes TE cross entropy in first-dimension chunks, saves
the existing BF16 logits, and recomputes each FP32 gradient chunk in backward
before upstream scaling and the final BF16 boundary cast.

The patch is inert unless ``BRIDGE_CHUNKED_TE_CROSS_ENTROPY=1``.  It deliberately
fails closed outside BF16 CUDA, three-dimensional logits, TP1, and non-graph
execution.  ``PROOF_REQUIRE_CHUNKED_TE_CROSS_ENTROPY=1`` additionally pins the
exact measured ``[4096, 3, 129280]`` DeepSeek MBS3 boundary.  The separately
guarded ``BRIDGE_CHUNKED_TE_CROSS_ENTROPY_REUSE_LOGITS=1`` experiment treats
those saved logits as single-use backward scratch and overwrites them with the
BF16 input gradient, avoiding another full-size allocation.

``BRIDGE_TRITON_LOSS_ONLY_CROSS_ENTROPY=1`` selects a separately proved exact
MBS2-or-MBS3 implementation.  Its forward kernel computes only online max/sum
and loss; its backward kernel recomputes max/sum and writes the scaled gradient
directly to the dead BF16 logits storage.  It therefore allocates no FP32
vocabulary-sized gradient in either direction.  The older chunked path remains
MBS3-only under its exact proof guard.
"""

from __future__ import annotations

import importlib
import inspect
import os
from importlib import metadata
from typing import Any

import torch


_ENABLE_ENV = "BRIDGE_CHUNKED_TE_CROSS_ENTROPY"
_ROWS_ENV = "BRIDGE_CHUNKED_TE_CROSS_ENTROPY_ROWS"
_REQUIRE_ENV = "PROOF_REQUIRE_CHUNKED_TE_CROSS_ENTROPY"
_REUSE_LOGITS_ENV = "BRIDGE_CHUNKED_TE_CROSS_ENTROPY_REUSE_LOGITS"
_REQUIRE_REUSE_LOGITS_ENV = "PROOF_REQUIRE_CHUNKED_TE_CROSS_ENTROPY_REUSE_LOGITS"
_TRITON_LOSS_ONLY_ENV = "BRIDGE_TRITON_LOSS_ONLY_CROSS_ENTROPY"
_REQUIRE_TRITON_LOSS_ONLY_ENV = "PROOF_REQUIRE_TRITON_LOSS_ONLY_CROSS_ENTROPY"
_DEFAULT_CHUNK_ROWS = 128
_EXACT_LOGITS_SHAPE = (4096, 3, 129280)
_TRITON_LOSS_ONLY_EXACT_SHAPES = (
    (4096, 2, 129280),
    _EXACT_LOGITS_SHAPE,
)
_EXACT_TE_VERSION = "2.19.0.dev0+f07a8602"

_TRITON_CROSS_ENTROPY: Any | None = None
_CHUNK_ROWS = _DEFAULT_CHUNK_ROWS
_REQUIRE_EXACT = False
_REUSE_LOGITS_FOR_GRAD = False
_TRITON_LOSS_ONLY_RUNNER: Any | None = None
_USE_TRITON_LOSS_ONLY = False
_PROOF_PRINTED = False
_BACKWARD_PROOF_PRINTED = False
_TRITON_LOSS_ONLY_PROOF_PRINTED = False
_TRITON_LOSS_ONLY_BACKWARD_PROOF_PRINTED = False


def _read_bool_env(name: str) -> bool:
    value = str(os.environ.get(name, "")).strip()
    if value not in {"", "0", "1"}:
        raise RuntimeError(f"{name} must be empty, 0, or 1")
    return value == "1"


def _read_chunk_rows() -> int:
    raw = str(os.environ.get(_ROWS_ENV, _DEFAULT_CHUNK_ROWS)).strip()
    try:
        rows = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{_ROWS_ENV} must be a positive integer") from exc
    if rows <= 0:
        raise RuntimeError(f"{_ROWS_ENV} must be a positive integer")
    return rows


def _tp_world_size(tp_group: Any) -> int:
    if tp_group is None:
        return 1
    size = getattr(tp_group, "size", None)
    if callable(size):
        return int(size())
    return int(torch.distributed.get_world_size(group=tp_group))


def _validate_runtime_contract(
    logits: torch.Tensor,
    labels: torch.Tensor,
    tp_group: Any,
    is_cg_capturable: bool,
    *,
    chunk_rows: int,
    require_exact: bool,
    exact_logits_shapes: tuple[tuple[int, ...], ...] | None = None,
) -> int:
    """Reject any execution boundary not covered by this experiment."""

    mismatches: list[str] = []
    shape = tuple(getattr(logits, "shape", ()))
    if len(shape) != 3:
        mismatches.append(f"logits.shape={shape!r} expected 3D")
    if getattr(logits, "dtype", None) != torch.bfloat16:
        mismatches.append(
            f"logits.dtype={getattr(logits, 'dtype', None)!r} expected=torch.bfloat16"
        )
    if getattr(getattr(logits, "device", None), "type", None) != "cuda":
        mismatches.append(f"logits.device={getattr(logits, 'device', None)!r} expected=cuda")
    if len(shape) == 3:
        if chunk_rows >= shape[0]:
            mismatches.append(
                f"chunk_rows={chunk_rows} must be smaller than logits.shape[0]={shape[0]}"
            )
        try:
            if logits.stride(-1) != 1 or logits.stride(-2) != shape[-1]:
                mismatches.append("logits must be contiguous across batch/vocabulary dimensions")
        except (AttributeError, TypeError):
            mismatches.append("logits strides are not inspectable")
    label_shape = tuple(getattr(labels, "shape", ()))
    if len(shape) == 3 and label_shape != shape[:-1]:
        mismatches.append(f"labels.shape={label_shape!r} expected={shape[:-1]!r}")
    if getattr(labels, "dtype", None) != torch.int64:
        mismatches.append(f"labels.dtype={getattr(labels, 'dtype', None)!r} expected=torch.int64")
    if getattr(getattr(labels, "device", None), "type", None) != "cuda":
        mismatches.append(f"labels.device={getattr(labels, 'device', None)!r} expected=cuda")
    if bool(is_cg_capturable):
        mismatches.append("is_cg_capturable=True expected=False")

    try:
        world_size = _tp_world_size(tp_group)
    except Exception as exc:  # pragma: no cover - defensive failure on foreign PGs.
        raise RuntimeError("could not prove tensor-parallel world size") from exc
    if world_size != 1:
        mismatches.append(f"tensor_parallel_world_size={world_size} expected=1")
    if require_exact:
        supported_exact_shapes = exact_logits_shapes or (_EXACT_LOGITS_SHAPE,)
        if shape not in supported_exact_shapes:
            mismatches.append(
                f"logits.shape={shape!r} expected exact one of "
                f"{supported_exact_shapes!r}"
            )
    if not mismatches and torch.cuda.is_current_stream_capturing():
        mismatches.append("active CUDA graph capture expected=False")
    if mismatches:
        raise RuntimeError(
            "chunked TE cross entropy rejected an unsupported boundary: " + "; ".join(mismatches)
        )
    return world_size


def _run_chunked_forward(
    logits: torch.Tensor,
    labels: torch.Tensor,
    tp_group: Any,
    *,
    chunk_rows: int,
    triton_cross_entropy: Any,
) -> tuple[torch.Tensor, int]:
    """Run TE forward chunk-by-chunk and discard each temporary FP32 gradient."""

    loss = torch.empty(labels.shape, dtype=torch.float32, device=logits.device)
    calls = 0
    for start in range(0, logits.shape[0], chunk_rows):
        stop = min(start + chunk_rows, logits.shape[0])
        loss_chunk, gradient_chunk = triton_cross_entropy.cross_entropy_forward(
            logits[start:stop],
            labels[start:stop],
            0.0,
            False,
            tp_group,
            -100,
        )
        expected_gradient_shape = tuple(logits[start:stop].shape)
        if tuple(gradient_chunk.shape) != expected_gradient_shape:
            raise RuntimeError(
                "TE cross_entropy_forward returned an unexpected gradient shape: "
                f"actual={tuple(gradient_chunk.shape)!r} expected={expected_gradient_shape!r}"
            )
        if gradient_chunk.dtype != torch.float32:
            raise RuntimeError(
                "TE cross_entropy_forward returned an unexpected gradient dtype: "
                f"actual={gradient_chunk.dtype!r} expected=torch.float32"
            )
        if tuple(loss_chunk.shape) != tuple(labels[start:stop].shape):
            raise RuntimeError("TE cross_entropy_forward returned an unexpected loss shape")
        loss[start:stop].copy_(loss_chunk)
        calls += 1
        # Do not retain two FP32 chunks while the next TE call allocates.
        del loss_chunk, gradient_chunk
    return loss, calls


def _validate_logits_reuse_contract(logits: torch.Tensor) -> None:
    """Prove the narrow autograd boundary needed for destructive storage reuse."""

    mismatches: list[str] = []
    if not logits.requires_grad:
        mismatches.append("logits.requires_grad expected=True")
    if logits.is_leaf:
        mismatches.append("logits.is_leaf expected=False")
    if logits.grad_fn is None:
        mismatches.append("logits.grad_fn expected a producer")
    if not logits.is_contiguous():
        mismatches.append("logits.is_contiguous expected=True")
    if logits.storage_offset() != 0:
        mismatches.append(f"logits.storage_offset={logits.storage_offset()} expected=0")
    if mismatches:
        raise RuntimeError(
            "chunked TE cross entropy rejected logits-gradient storage reuse: "
            + "; ".join(mismatches)
        )


def _run_recomputed_backward(
    logits: torch.Tensor,
    labels: torch.Tensor,
    grad_output: torch.Tensor,
    tp_group: Any,
    *,
    chunk_rows: int,
    triton_cross_entropy: Any,
    reuse_logits_for_grad: bool = False,
) -> torch.Tensor:
    """Recompute FP32 CE gradients, scale them, then store the BF16 result.

    At the exact training boundary the logits are dead once their own CE chunk
    has been recomputed.  The opt-in reuse path overwrites those chunks in
    order and returns the same BF16 storage as the input gradient.  This avoids
    a second full ``[S, B, V]`` BF16 allocation (2.96 GiB for MBS3) while
    preserving FP32 upstream scaling before the final BF16 cast.
    """

    expected_shape = tuple(logits.shape[:-1])
    if tuple(grad_output.shape) != expected_shape:
        raise RuntimeError(
            f"grad_output.shape={tuple(grad_output.shape)!r} expected={expected_shape!r}"
        )
    if grad_output.device != logits.device:
        raise RuntimeError("grad_output and saved cross-entropy logits must share a device")
    if not grad_output.is_floating_point():
        raise RuntimeError("grad_output must have a floating-point dtype")
    if reuse_logits_for_grad:
        if logits.dtype != torch.bfloat16:
            raise RuntimeError("saved logits must be BF16 for gradient-buffer reuse")
        if not logits.is_contiguous():
            raise RuntimeError("saved logits must be contiguous for gradient-buffer reuse")
        grad_input = logits
    else:
        grad_input = torch.empty(logits.shape, dtype=torch.bfloat16, device=logits.device)
    for start in range(0, logits.shape[0], chunk_rows):
        stop = min(start + chunk_rows, logits.shape[0])
        loss_chunk, gradient_chunk = triton_cross_entropy.cross_entropy_forward(
            logits[start:stop],
            labels[start:stop],
            0.0,
            False,
            tp_group,
            -100,
        )
        if gradient_chunk.dtype != torch.float32:
            raise RuntimeError("recomputed TE cross-entropy gradient must be FP32 before scaling")
        if tuple(gradient_chunk.shape) != tuple(logits[start:stop].shape):
            raise RuntimeError("recomputed TE cross-entropy gradient has an unexpected shape")
        # Preserve TE semantics: upstream scaling happens in FP32, and only the
        # final gradient returned to the BF16 logits boundary is rounded to BF16.
        gradient_chunk.mul_(grad_output[start:stop].unsqueeze(-1))
        grad_input[start:stop].copy_(gradient_chunk)
        del loss_chunk, gradient_chunk
    return grad_input


class _ChunkedTECrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        logits: torch.Tensor,
        labels: torch.Tensor,
        tp_group: Any,
        is_cg_capturable: bool,
    ):
        if _TRITON_CROSS_ENTROPY is None:
            raise RuntimeError("chunked TE cross entropy was called before installation")
        world_size = _validate_runtime_contract(
            logits,
            labels,
            tp_group,
            is_cg_capturable,
            chunk_rows=_CHUNK_ROWS,
            require_exact=_REQUIRE_EXACT,
        )
        if _REUSE_LOGITS_FOR_GRAD:
            _validate_logits_reuse_contract(logits)
        loss, calls = _run_chunked_forward(
            logits,
            labels,
            tp_group,
            chunk_rows=_CHUNK_ROWS,
            triton_cross_entropy=_TRITON_CROSS_ENTROPY,
        )
        ctx.save_for_backward(logits.detach(), labels.detach())
        ctx.tp_group = tp_group
        ctx.chunk_rows = _CHUNK_ROWS
        ctx.triton_cross_entropy = _TRITON_CROSS_ENTROPY
        ctx.reuse_logits_for_grad = _REUSE_LOGITS_FOR_GRAD

        global _PROOF_PRINTED
        if not _PROOF_PRINTED:
            print(
                "[CHUNKED_TE_CROSS_ENTROPY_PROOF] "
                f"shape={tuple(logits.shape)} chunk_rows={_CHUNK_ROWS} "
                f"te_forward_calls={calls} saved_logits_dtype={logits.dtype} "
                f"tp_world_size={world_size} cuda_graph=False backward_recompute=true "
                f"reuse_saved_logits_for_grad={str(_REUSE_LOGITS_FOR_GRAD).lower()}",
                flush=True,
            )
            _PROOF_PRINTED = True
        return loss

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        logits, labels = ctx.saved_tensors
        grad_input = _run_recomputed_backward(
            logits,
            labels,
            grad_output,
            ctx.tp_group,
            chunk_rows=ctx.chunk_rows,
            triton_cross_entropy=ctx.triton_cross_entropy,
            reuse_logits_for_grad=ctx.reuse_logits_for_grad,
        )
        reused_storage = grad_input.data_ptr() == logits.data_ptr()
        if reused_storage != ctx.reuse_logits_for_grad:
            raise RuntimeError(
                "chunked TE cross entropy gradient-buffer reuse proof failed: "
                f"requested={ctx.reuse_logits_for_grad} observed={reused_storage}"
            )
        global _BACKWARD_PROOF_PRINTED
        if not _BACKWARD_PROOF_PRINTED:
            print(
                "[CHUNKED_TE_CROSS_ENTROPY_BACKWARD_PROOF] "
                f"reuse_saved_logits_for_grad={str(reused_storage).lower()} "
                "fp32_upstream_scaling=true bf16_boundary_cast=true",
                flush=True,
            )
            _BACKWARD_PROOF_PRINTED = True
        return grad_input, None, None, None


def _require_triton_loss_only_runner_api(runner: Any) -> None:
    """Pin the small study-local launch API before replacing MCore symbols."""

    expected = {
        "forward": ("logits", "labels"),
        "backward_inplace": ("logits", "labels", "grad_output"),
    }
    for name, parameters in expected.items():
        function = getattr(runner, name, None)
        if function is None or tuple(inspect.signature(function).parameters) != parameters:
            raise RuntimeError(f"unexpected study Triton loss-only runner {name} API")
    if getattr(runner, "forward_fp32_vocab_gradient_bytes", None) != 0:
        raise RuntimeError("study Triton loss-only forward must allocate zero FP32 vocab gradients")
    if getattr(runner, "backward_fp32_vocab_temporary_bytes", None) != 0:
        raise RuntimeError("study Triton loss-only backward must allocate zero FP32 vocab temporaries")
    if (
        tuple(getattr(runner, "supported_logits_shapes", ()))
        != _TRITON_LOSS_ONLY_EXACT_SHAPES
    ):
        raise RuntimeError("study Triton loss-only runner exact shape contract drifted")


def _triton_loss_only_shape_contract(shape: tuple[int, ...]) -> str:
    if shape == _TRITON_LOSS_ONLY_EXACT_SHAPES[0]:
        return "mbs2"
    if shape == _TRITON_LOSS_ONLY_EXACT_SHAPES[1]:
        return "mbs3"
    raise RuntimeError(f"unsupported Triton loss-only CE shape {shape!r}")


class _TritonLossOnlyCrossEntropy(torch.autograd.Function):
    """Exact loss-only forward plus destructive recomputed backward."""

    @staticmethod
    def forward(
        ctx: Any,
        logits: torch.Tensor,
        labels: torch.Tensor,
        tp_group: Any,
        is_cg_capturable: bool,
    ):
        runner = _TRITON_LOSS_ONLY_RUNNER
        if runner is None:
            raise RuntimeError("Triton loss-only cross entropy was called before installation")
        world_size = _validate_runtime_contract(
            logits,
            labels,
            tp_group,
            is_cg_capturable,
            chunk_rows=_CHUNK_ROWS,
            require_exact=True,
            exact_logits_shapes=_TRITON_LOSS_ONLY_EXACT_SHAPES,
        )
        _validate_logits_reuse_contract(logits)
        shape_contract = _triton_loss_only_shape_contract(tuple(logits.shape))
        loss = runner.forward(logits, labels)
        if tuple(loss.shape) != tuple(labels.shape) or loss.dtype != torch.float32:
            raise RuntimeError(
                "study Triton loss-only forward returned an invalid loss: "
                f"shape={tuple(loss.shape)!r} dtype={loss.dtype!r}"
            )
        ctx.save_for_backward(logits.detach(), labels.detach())
        ctx.runner = runner

        global _TRITON_LOSS_ONLY_PROOF_PRINTED
        if not _TRITON_LOSS_ONLY_PROOF_PRINTED:
            print(
                "[TRITON_LOSS_ONLY_CROSS_ENTROPY_PROOF] "
                f"shape={tuple(logits.shape)} shape_contract={shape_contract} "
                f"saved_logits_dtype={logits.dtype} "
                f"tp_world_size={world_size} cuda_graph=False forward_loss_only=true "
                "forward_fp32_vocab_gradient_bytes=0 backward_recompute=true "
                "backward_fp32_vocab_temporary_bytes=0 reuse_saved_logits_for_grad=true",
                flush=True,
            )
            _TRITON_LOSS_ONLY_PROOF_PRINTED = True
        return loss

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        logits, labels = ctx.saved_tensors
        grad_input = ctx.runner.backward_inplace(logits, labels, grad_output)
        if grad_input is not logits and grad_input.data_ptr() != logits.data_ptr():
            raise RuntimeError("study Triton loss-only backward did not reuse logits storage")
        if tuple(grad_input.shape) != tuple(logits.shape) or grad_input.dtype != torch.bfloat16:
            raise RuntimeError("study Triton loss-only backward returned an invalid gradient")

        global _TRITON_LOSS_ONLY_BACKWARD_PROOF_PRINTED
        if not _TRITON_LOSS_ONLY_BACKWARD_PROOF_PRINTED:
            print(
                "[TRITON_LOSS_ONLY_CROSS_ENTROPY_BACKWARD_PROOF] "
                "recomputed_online_softmax=true fp32_register_math=true "
                "backward_fp32_vocab_temporary_bytes=0 bf16_boundary_store=true "
                "reuse_saved_logits_for_grad=true",
                flush=True,
            )
            _TRITON_LOSS_ONLY_BACKWARD_PROOF_PRINTED = True
        return grad_input, None, None, None


def _chunked_te_parallel_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    tp_group: Any,
    is_cg_capturable: bool = False,
) -> torch.Tensor:
    if _USE_TRITON_LOSS_ONLY:
        return _TritonLossOnlyCrossEntropy.apply(
            logits, labels, tp_group, is_cg_capturable
        )
    return _ChunkedTECrossEntropy.apply(logits, labels, tp_group, is_cg_capturable)


setattr(_chunked_te_parallel_cross_entropy, "_study_chunked_te_cross_entropy", True)


def _require_te_api(triton_cross_entropy: Any) -> None:
    expected = {
        "cross_entropy_forward": (
            "_input",
            "target",
            "label_smoothing",
            "reduce_loss",
            "dist_process_group",
            "ignore_idx",
        ),
        "cross_entropy_backward": ("grad_input", "grad_output", "is_cg_capturable"),
    }
    for name, parameters in expected.items():
        function = getattr(triton_cross_entropy, name, None)
        if function is None or tuple(inspect.signature(function).parameters) != parameters:
            raise RuntimeError(f"unexpected TE Triton {name} API")


def install_deepseek_chunked_te_cross_entropy_patch() -> bool:
    """Install the exact opt-in patch into both MCore CE symbol locations."""

    enabled = _read_bool_env(_ENABLE_ENV)
    required = _read_bool_env(_REQUIRE_ENV)
    reuse_logits = _read_bool_env(_REUSE_LOGITS_ENV)
    require_reuse_logits = _read_bool_env(_REQUIRE_REUSE_LOGITS_ENV)
    triton_loss_only = _read_bool_env(_TRITON_LOSS_ONLY_ENV)
    require_triton_loss_only = _read_bool_env(_REQUIRE_TRITON_LOSS_ONLY_ENV)
    if required and not enabled:
        raise RuntimeError(f"{_REQUIRE_ENV}=1 requires {_ENABLE_ENV}=1")
    if reuse_logits and not required:
        raise RuntimeError(f"{_REUSE_LOGITS_ENV}=1 requires {_REQUIRE_ENV}=1")
    if require_reuse_logits and not reuse_logits:
        raise RuntimeError(
            f"{_REQUIRE_REUSE_LOGITS_ENV}=1 requires {_REUSE_LOGITS_ENV}=1"
        )
    if triton_loss_only and not enabled:
        raise RuntimeError(f"{_TRITON_LOSS_ONLY_ENV}=1 requires {_ENABLE_ENV}=1")
    if triton_loss_only and not required:
        raise RuntimeError(f"{_TRITON_LOSS_ONLY_ENV}=1 requires {_REQUIRE_ENV}=1")
    if triton_loss_only and not reuse_logits:
        raise RuntimeError(f"{_TRITON_LOSS_ONLY_ENV}=1 requires {_REUSE_LOGITS_ENV}=1")
    if require_triton_loss_only and not triton_loss_only:
        raise RuntimeError(
            f"{_REQUIRE_TRITON_LOSS_ONLY_ENV}=1 requires {_TRITON_LOSS_ONLY_ENV}=1"
        )
    if not enabled:
        return False
    chunk_rows = _read_chunk_rows()

    te_triton = importlib.import_module("transformer_engine.pytorch.triton.cross_entropy")
    _require_te_api(te_triton)
    language_module = importlib.import_module(
        "megatron.core.models.common.language_module.language_module"
    )
    te_extension = importlib.import_module("megatron.core.extensions.transformer_engine")
    original = getattr(language_module, "te_parallel_cross_entropy", None)
    extension_original = getattr(te_extension, "te_parallel_cross_entropy", None)
    if original is None or extension_original is None or original is not extension_original:
        raise RuntimeError("could not prove the unmodified MCore TE cross-entropy wrapper")
    expected_wrapper_parameters = ("logits", "labels", "tp_group", "is_cg_capturable")
    if tuple(inspect.signature(original).parameters) != expected_wrapper_parameters:
        raise RuntimeError("unexpected MCore te_parallel_cross_entropy API")
    if required:
        actual_version = metadata.version("transformer_engine")
        if actual_version != _EXACT_TE_VERSION:
            raise RuntimeError(
                "chunked TE cross entropy exact proof requires Transformer Engine "
                f"{_EXACT_TE_VERSION}, found {actual_version}"
            )

    triton_loss_only_runner = None
    if triton_loss_only:
        kernel_module = importlib.import_module(
            "multilingual_megatron.pipeline.backends.megatron_bridge."
            "deepseek_triton_loss_only_cross_entropy"
        )
        builder = getattr(kernel_module, "build_exact_tp1_bf16_loss_only_runner", None)
        if builder is None or tuple(inspect.signature(builder).parameters):
            raise RuntimeError("unexpected study Triton loss-only runner builder API")
        triton_loss_only_runner = builder()
        _require_triton_loss_only_runner_api(triton_loss_only_runner)

    global _TRITON_CROSS_ENTROPY, _CHUNK_ROWS, _REQUIRE_EXACT
    global _REUSE_LOGITS_FOR_GRAD, _PROOF_PRINTED, _BACKWARD_PROOF_PRINTED
    global _TRITON_LOSS_ONLY_RUNNER, _USE_TRITON_LOSS_ONLY
    global _TRITON_LOSS_ONLY_PROOF_PRINTED, _TRITON_LOSS_ONLY_BACKWARD_PROOF_PRINTED
    _TRITON_CROSS_ENTROPY = te_triton
    _CHUNK_ROWS = chunk_rows
    _REQUIRE_EXACT = required
    _REUSE_LOGITS_FOR_GRAD = reuse_logits
    _TRITON_LOSS_ONLY_RUNNER = triton_loss_only_runner
    _USE_TRITON_LOSS_ONLY = triton_loss_only
    _PROOF_PRINTED = False
    _BACKWARD_PROOF_PRINTED = False
    _TRITON_LOSS_ONLY_PROOF_PRINTED = False
    _TRITON_LOSS_ONLY_BACKWARD_PROOF_PRINTED = False
    language_module.te_parallel_cross_entropy = _chunked_te_parallel_cross_entropy
    te_extension.te_parallel_cross_entropy = _chunked_te_parallel_cross_entropy
    print(
        "[CHUNKED_TE_CROSS_ENTROPY_INSTALL] "
        f"chunk_rows={chunk_rows} require_exact={required} te_version="
        f"{metadata.version('transformer_engine')} "
        f"reuse_saved_logits_for_grad={str(reuse_logits).lower()} "
        f"require_reuse_proof={str(require_reuse_logits).lower()} "
        f"triton_loss_only={str(triton_loss_only).lower()} "
        f"require_triton_loss_only_proof={str(require_triton_loss_only).lower()}",
        flush=True,
    )
    return True
