"""Exact-contract Qwen DeepEP fused indices-to-multihot candidate.

The pinned DeepEP Flex dispatcher converts received ``[tokens, topk]`` expert
indices into a local multihot routing map with a sequence of eager PyTorch
indexing operations.  Pinned Megatron-Core already contains a Triton
implementation, but normally exposes it only through the process-wide
experimental-feature switch.  This opt-in study patch replaces only
``_DeepepManager._indices_to_multihot`` and leaves every other experimental
path disabled.
"""

from __future__ import annotations

import os
from typing import Any

from .runtime_patches import _qwen_global_aux_batch_config_errors


_TOKEN_DISPATCHER_SOURCE_SHA256 = (
    "0c1c98aef81b9ed1904e61cca390f97f8ffd9a71b267ebfad6c0d88a72a6d374"
)
_FUSED_INDICES_CONVERTER_SOURCE_SHA256 = (
    "7a115b78185e3291b50f5be921d624d84af7cc370eadc687afe322bc8238ffd0"
)
_PINNED_TORCH_VERSION = "2.11.0+cu126"
_PINNED_TORCH_GIT_VERSION = "70d99e998b4955e0049d13a98d77ae1b14db1f45"
_PINNED_TRITON_VERSION = "3.6.0"


def _sha256_file(path: Any) -> str:
    import hashlib
    from pathlib import Path

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _qwen_fused_indices_multihot_config_errors(config: Any) -> list[str]:
    """Return mismatches against the measured Qwen L33 DeepEP contract."""

    errors = _qwen_global_aux_batch_config_errors(config)
    model_config = getattr(config, "model", None)
    train_config = getattr(config, "train", None)
    expected_model = {
        "hidden_size": 1280,
        "moe_grouped_gemm": True,
        "moe_permute_fusion": True,
        "moe_router_padding_for_quantization": False,
        "moe_shared_expert_overlap": False,
    }
    for name, expected in expected_model.items():
        observed = getattr(model_config, name, None)
        if observed != expected:
            errors.append(f"model.{name}={observed!r}, expected {expected!r}")
    expected_train = {"manual_gc": True, "manual_gc_interval": 0}
    for name, expected in expected_train.items():
        observed = getattr(train_config, name, None)
        if observed != expected:
            errors.append(f"train.{name}={observed!r}, expected {expected!r}")
    return errors


def _pytorch_accepts_extra_trailing_none(torch_module: Any) -> bool:
    """Probe the pinned autograd behavior used by the upstream converter.

    Pinned MCore returns four entries from ``backward`` for a three-argument
    ``Function.apply`` call.  PyTorch 2.11 accepts the extra trailing ``None``;
    probe that exact behavior at installation so a runtime drift fails closed.
    """

    class _TrailingNoneProbe(torch_module.autograd.Function):
        @staticmethod
        def forward(ctx: Any, tensor: Any, first_unused: Any, second_unused: Any) -> Any:
            del ctx, first_unused, second_unused
            return tensor.clone()

        @staticmethod
        def backward(ctx: Any, gradient: Any) -> tuple[Any, None, None, None]:
            del ctx
            return gradient, None, None, None

    tensor = torch_module.tensor(1.0, requires_grad=True)
    try:
        _TrailingNoneProbe.apply(tensor, 1, 2).backward()
    except RuntimeError:
        return False
    return tensor.grad is not None and float(tensor.grad) == 1.0


def install_qwen_fused_indices_multihot_patch(config: Any = None) -> bool:
    """Use only MCore's pinned Triton indices converter in Qwen DeepEP Flex."""

    if (
        str(os.environ.get("PROOF_ENABLE_QWEN_FUSED_INDICES_TO_MULTIHOT", "")).strip()
        != "1"
    ):
        return False

    required_environment = {
        "DEEPEP_USE_ELASTIC_COMPAT": "1",
        "NVTE_EXT_MARGIN_SM": "24",
        "PROOF_ENABLE_QWEN_GLOBAL_AUX_BATCH": "1",
        "PROOF_ENABLE_TE_GROUPED_LINEAR_CPU_SPLIT_CACHE": "1",
    }
    environment_errors = [
        f"{name}={os.environ.get(name)!r}, expected {expected!r}"
        for name, expected in required_environment.items()
        if str(os.environ.get(name, "")).strip() != expected
    ]
    incompatible_switches = (
        "PROOF_ENABLE_QWEN_SPARSE_INDEX_PERMUTE",
        "PROOF_ENABLE_QWEN_DEEPEP_IDENTITY_PAD_ELISION",
        "PROOF_ENABLE_QWEN_DEEPEP_DISPATCH_DIAGNOSTIC",
        "PROOF_ENABLE_QWEN_DDP_ACCUMULATE_GRAD_STREAM_PRESEED",
        "PROOF_ALIGN_DDP_INIT_TO_ACTIVE_STREAM",
    )
    environment_errors.extend(
        f"{name}=1 is an undeclared concurrent experiment"
        for name in incompatible_switches
        if str(os.environ.get(name, "")).strip() == "1"
    )
    if environment_errors:
        raise RuntimeError(
            "Qwen fused indices-to-multihot substrate guard failed: "
            + "; ".join(environment_errors)
        )

    config_errors = _qwen_fused_indices_multihot_config_errors(config)
    if config_errors:
        raise RuntimeError(
            "Qwen fused indices-to-multihot config guard failed: "
            + "; ".join(config_errors)
        )

    try:
        import atexit
        import inspect
        import json
        from pathlib import Path

        import torch
        import triton
        from megatron.core import config as mcore_config
        from megatron.core.fusions import fused_indices_converter
        from megatron.core.transformer.moe import token_dispatcher
    except Exception as exc:  # pragma: no cover - depends on the cluster runtime.
        raise RuntimeError(
            "PROOF_ENABLE_QWEN_FUSED_INDICES_TO_MULTIHOT=1 could not import the "
            f"pinned MCore/Triton runtime: {exc}"
        ) from exc

    manager_class = token_dispatcher._DeepepManager
    current = manager_class._indices_to_multihot
    if getattr(current, "_study_qwen_fused_indices_multihot", False):
        return True

    observed_versions = {
        "torch": str(torch.__version__),
        "torch_git": str(getattr(torch.version, "git_version", "")),
        "triton": str(triton.__version__),
    }
    expected_versions = {
        "torch": _PINNED_TORCH_VERSION,
        "torch_git": _PINNED_TORCH_GIT_VERSION,
        "triton": _PINNED_TRITON_VERSION,
    }
    if observed_versions != expected_versions:
        raise RuntimeError(
            "Qwen fused indices-to-multihot version guard failed: observed "
            f"{observed_versions!r}, expected {expected_versions!r}"
        )
    if not _pytorch_accepts_extra_trailing_none(torch):
        raise RuntimeError(
            "Pinned PyTorch no longer accepts MCore's extra trailing None gradient"
        )
    if not bool(fused_indices_converter.HAVE_TRITON):
        raise RuntimeError("Qwen fused indices-to-multihot requires MCore HAVE_TRITON=True")
    if mcore_config.is_experimental_enabled():
        raise RuntimeError(
            "Qwen fused indices-to-multihot requires global MCore experimental mode off"
        )
    if not torch.cuda.is_available() or int(torch.cuda.device_count()) < 1:
        raise RuntimeError("Qwen fused indices-to-multihot requires an available H100 GPU")
    visible_device_names = [
        str(torch.cuda.get_device_name(index))
        for index in range(int(torch.cuda.device_count()))
    ]
    if any("H100" not in name for name in visible_device_names):
        raise RuntimeError(
            "Qwen fused indices-to-multihot is H100-only; observed visible devices "
            f"{visible_device_names!r}"
        )

    expected_module = "megatron.core.transformer.moe.token_dispatcher"
    if str(getattr(current, "__module__", "")) != expected_module:
        raise RuntimeError(
            "Qwen fused indices-to-multihot refused a wrapped or unexpected method: "
            f"module={getattr(current, '__module__', None)!r}"
        )
    if tuple(inspect.signature(current).parameters) != ("self", "indices", "probs"):
        raise RuntimeError(
            "Qwen fused indices-to-multihot manager signature guard failed: observed "
            f"{tuple(inspect.signature(current).parameters)!r}"
        )
    if tuple(
        inspect.signature(fused_indices_converter.fused_indices_to_multihot).parameters
    ) != ("indices", "probs_indices", "num_of_local_experts"):
        raise RuntimeError("Qwen fused indices-to-multihot wrapper signature guard failed")
    if tuple(inspect.signature(fused_indices_converter.IndicesToMultihot.forward).parameters) != (
        "ctx",
        "indices",
        "probs_indices",
        "num_of_local_experts",
    ):
        raise RuntimeError("Qwen fused indices-to-multihot forward signature guard failed")
    if tuple(inspect.signature(fused_indices_converter.IndicesToMultihot.backward).parameters) != (
        "ctx",
        "grad_multihot_indices",
        "grad_probs_in_multihot",
    ):
        raise RuntimeError("Qwen fused indices-to-multihot backward signature guard failed")
    if (
        token_dispatcher.fused_indices_to_multihot
        is not fused_indices_converter.fused_indices_to_multihot
    ):
        raise RuntimeError("Qwen fused indices-to-multihot import alias identity guard failed")

    source_specs = (
        (
            Path(token_dispatcher.__file__).resolve(),
            "/megatron/core/transformer/moe/token_dispatcher.py",
            _TOKEN_DISPATCHER_SOURCE_SHA256,
        ),
        (
            Path(fused_indices_converter.__file__).resolve(),
            "/megatron/core/fusions/fused_indices_converter.py",
            _FUSED_INDICES_CONVERTER_SOURCE_SHA256,
        ),
    )
    for source_path, expected_suffix, expected_hash in source_specs:
        if not source_path.as_posix().endswith(expected_suffix):
            raise RuntimeError(
                "Qwen fused indices-to-multihot source-path guard failed: observed "
                f"{str(source_path)!r}, expected suffix {expected_suffix!r}"
            )
        observed_hash = _sha256_file(source_path)
        if observed_hash != expected_hash:
            raise RuntimeError(
                "Qwen fused indices-to-multihot source-hash guard failed for "
                f"{source_path.name}: observed {observed_hash!r}, expected {expected_hash!r}"
            )

    original_indices_to_multihot = current
    fused_indices_to_multihot = fused_indices_converter.fused_indices_to_multihot
    counters = {
        "calls": 0,
        "rows": 0,
        "requires_grad_calls": 0,
        "empty_reference_calls": 0,
        "triton_calls": 0,
        "min_rows": None,
        "max_rows": None,
    }
    announced = False

    def _indices_to_multihot_fused(self: Any, indices: Any, probs: Any):
        nonlocal announced
        manager_observed = {
            "type": type(self).__name__,
            "num_local_experts": getattr(self, "num_local_experts", None),
            "router_topk": getattr(self, "router_topk", None),
            "num_experts": getattr(self, "num_experts", None),
            "router_dtype": getattr(self, "router_dtype", None),
            "capacity_factor": getattr(self, "capacity_factor", None),
            "permute_fusion": getattr(self, "permute_fusion", None),
        }
        manager_supported = (
            isinstance(self, manager_class)
            and manager_observed["num_local_experts"] == 32
            and manager_observed["router_topk"] == 8
            and manager_observed["num_experts"] == 128
            and manager_observed["router_dtype"] == "fp32"
            and manager_observed["capacity_factor"] is None
            and manager_observed["permute_fusion"] is True
            and getattr(self.config, "moe_router_padding_for_quantization", None) is False
        )
        if not manager_supported:
            raise RuntimeError(
                "Qwen fused indices-to-multihot manager contract failed: "
                f"{manager_observed!r}"
            )
        if not torch.is_tensor(indices) or not torch.is_tensor(probs):
            raise RuntimeError("Qwen fused indices-to-multihot expected tensor inputs")
        rows = int(indices.shape[0]) if int(getattr(indices, "ndim", -1)) == 2 else -1
        input_observed = {
            "indices_shape": tuple(getattr(indices, "shape", ())),
            "indices_dtype": str(getattr(indices, "dtype", None)),
            "indices_device": str(getattr(indices, "device", None)),
            "indices_contiguous": bool(indices.is_contiguous()),
            "probs_shape": tuple(getattr(probs, "shape", ())),
            "probs_dtype": str(getattr(probs, "dtype", None)),
            "probs_device": str(getattr(probs, "device", None)),
            "probs_contiguous": bool(probs.is_contiguous()),
            "probs_requires_grad": bool(getattr(probs, "requires_grad", False)),
        }
        input_supported = (
            0 <= rows <= 32768
            and tuple(indices.shape) == (rows, 8)
            and tuple(probs.shape) == (rows, 8)
            and indices.dtype == torch.int64
            and probs.dtype == torch.float32
            and indices.device.type == "cuda"
            and probs.device == indices.device
            and indices.is_contiguous()
            and probs.is_contiguous()
            and probs.requires_grad
        )
        if not input_supported:
            raise RuntimeError(
                "Qwen fused indices-to-multihot input contract failed: "
                f"{input_observed!r}"
            )

        # Triton cannot launch a zero-sized grid.  DeepEP can legitimately
        # deliver no tokens to one EP rank for a layer/microbatch, so preserve
        # the pinned eager implementation's exact empty-domain autograd
        # semantics for that case.  This is a guarded domain branch, not a
        # runtime-error fallback; every non-empty call still uses Triton.
        if rows == 0:
            routing_map, multihot_probs = original_indices_to_multihot(
                self, indices, probs
            )
            counters["empty_reference_calls"] += 1
        else:
            routing_map, multihot_probs = fused_indices_to_multihot(indices, probs, 32)
            counters["triton_calls"] += 1
        output_observed = {
            "routing_shape": tuple(getattr(routing_map, "shape", ())),
            "routing_dtype": str(getattr(routing_map, "dtype", None)),
            "routing_device": str(getattr(routing_map, "device", None)),
            "probs_shape": tuple(getattr(multihot_probs, "shape", ())),
            "probs_dtype": str(getattr(multihot_probs, "dtype", None)),
            "probs_device": str(getattr(multihot_probs, "device", None)),
            "probs_requires_grad": bool(getattr(multihot_probs, "requires_grad", False)),
            "probs_grad_fn": type(getattr(multihot_probs, "grad_fn", None)).__name__,
        }
        output_supported = (
            torch.is_tensor(routing_map)
            and torch.is_tensor(multihot_probs)
            and tuple(routing_map.shape) == (rows, 32)
            and tuple(multihot_probs.shape) == (rows, 32)
            and routing_map.dtype == torch.bool
            and multihot_probs.dtype == torch.float32
            and routing_map.device == indices.device
            and multihot_probs.device == indices.device
            and routing_map.is_contiguous()
            and multihot_probs.is_contiguous()
            and multihot_probs.requires_grad
            and (
                rows == 0
                or output_observed["probs_grad_fn"] == "IndicesToMultihotBackward"
            )
        )
        if not output_supported:
            raise RuntimeError(
                "Qwen fused indices-to-multihot output contract failed: "
                f"{output_observed!r}"
            )

        counters["calls"] += 1
        counters["rows"] += rows
        counters["requires_grad_calls"] += 1
        counters["min_rows"] = (
            rows if counters["min_rows"] is None else min(int(counters["min_rows"]), rows)
        )
        counters["max_rows"] = (
            rows if counters["max_rows"] is None else max(int(counters["max_rows"]), rows)
        )
        if not announced:
            rank = -1
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                rank = int(torch.distributed.get_rank())
            print(
                "[study_qwen_fused_multihot] "
                + json.dumps(
                    {
                        "active": True,
                        "global_experimental": False,
                        "local_experts": 32,
                        "rank": rank,
                        "rows": rows,
                        "source_guarded": True,
                        "topk": 8,
                        "trailing_none_probe": True,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            announced = True
        return routing_map, multihot_probs

    def _emit_summary() -> None:
        print(
            "[study_qwen_fused_multihot] "
            + json.dumps(
                {
                    **counters,
                    "expected_calls_per_update_per_rank": 264,
                    "expected_startup5_calls_per_rank": 1320,
                    "expected_candidate50_calls_per_rank": 13200,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    _indices_to_multihot_fused._study_qwen_fused_indices_multihot = True  # type: ignore[attr-defined]
    _indices_to_multihot_fused._study_original = original_indices_to_multihot  # type: ignore[attr-defined]
    _indices_to_multihot_fused._study_counters = counters  # type: ignore[attr-defined]
    manager_class._indices_to_multihot = _indices_to_multihot_fused
    atexit.register(_emit_summary)
    print(
        "[study_qwen_fused_multihot] installed exact Qwen DeepEP-only Triton converter",
        flush=True,
    )
    return True
