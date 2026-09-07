"""Opt-in runtime patches for study-local Megatron Bridge runs."""

from __future__ import annotations

import os
from typing import Any


def install_bridge_cp_rank_compat_patch() -> bool:
    """Patch Bridge GPT batch slicing for newer Megatron-Core signatures.

    This is only for temporary override-checkout experiments. Megatron-Core
    core_r0.18 requires an explicit ``is_hybrid_cp`` argument, while the
    currently vendored Bridge calls the older signature. Keep this opt-in so
    production runs on the pinned submodule are unaffected.
    """

    if str(os.environ.get("PROOF_ENABLE_BRIDGE_CP_RANK_COMPAT", "")).strip() != "1":
        return False

    try:
        import inspect

        import megatron.bridge.training.gpt_step as gpt_step
    except Exception as exc:  # pragma: no cover - depends on Bridge runtime.
        print(f"[study_mcore_compat] could not import gpt_step: {exc}", flush=True)
        return False

    current = getattr(gpt_step, "get_batch_on_this_cp_rank", None)
    if current is None:
        print("[study_mcore_compat] gpt_step has no get_batch_on_this_cp_rank", flush=True)
        return False
    if getattr(current, "_study_bridge_cp_rank_compat", False):
        return True

    try:
        signature = inspect.signature(current)
    except (TypeError, ValueError):
        return False
    parameter = signature.parameters.get("is_hybrid_cp")
    if parameter is None or parameter.default is not inspect.Parameter.empty:
        return False

    original_get_batch_on_this_cp_rank = current

    def _get_batch_on_this_cp_rank_compat(batch: Any, *args: Any, **kwargs: Any):
        kwargs.setdefault("is_hybrid_cp", False)
        return original_get_batch_on_this_cp_rank(batch, *args, **kwargs)

    _get_batch_on_this_cp_rank_compat._study_bridge_cp_rank_compat = True  # type: ignore[attr-defined]
    _get_batch_on_this_cp_rank_compat._study_original = original_get_batch_on_this_cp_rank  # type: ignore[attr-defined]
    gpt_step.get_batch_on_this_cp_rank = _get_batch_on_this_cp_rank_compat
    print(
        "[study_mcore_compat] installed get_batch_on_this_cp_rank is_hybrid_cp=False wrapper",
        flush=True,
    )
    return True


def install_ddp_default_stream_alignment_patch() -> bool:
    """Construct Bridge DDP on the active CUDA stream.

    Bridge's unimodal ``_ddp_wrap`` constructs DDP on a dedicated stream.
    PyTorch retains the resulting ``AccumulateGrad`` nodes, so later work on
    the active stream emits a mismatch warning and makes scoped graph capture
    unsafe.  Keep the workaround opt-in and process-local, intercepting only
    the ``torch.cuda.Stream()`` call made directly by ``_ddp_wrap``.
    """

    if str(os.environ.get("PROOF_ALIGN_DDP_INIT_TO_ACTIVE_STREAM", "")).strip() != "1":
        return False

    try:
        import inspect

        import torch
        import megatron.bridge.models.common.unimodal as unimodal
        import megatron.bridge.models.model_provider as model_provider
    except Exception as exc:  # pragma: no cover - depends on Megatron runtime.
        print(f"[study_ddp_stream] could not install alignment patch: {exc}", flush=True)
        return False

    current = unimodal._ddp_wrap
    if getattr(current, "_study_ddp_default_stream_alignment", False):
        return True

    original_get_model = current
    original_code = getattr(original_get_model, "__code__", None)
    if original_code is None:
        print("[study_ddp_stream] Bridge _ddp_wrap has no Python code object", flush=True)
        return False

    def _get_model_with_aligned_ddp_stream(*args: Any, **kwargs: Any):
        original_stream_constructor = torch.cuda.Stream

        def _stream_constructor(*stream_args: Any, **stream_kwargs: Any):
            caller = inspect.currentframe().f_back
            if caller is not None and caller.f_code is original_code:
                return torch.cuda.current_stream()
            return original_stream_constructor(*stream_args, **stream_kwargs)

        torch.cuda.Stream = _stream_constructor
        try:
            return original_get_model(*args, **kwargs)
        finally:
            torch.cuda.Stream = original_stream_constructor

    _get_model_with_aligned_ddp_stream._study_ddp_default_stream_alignment = True  # type: ignore[attr-defined]
    _get_model_with_aligned_ddp_stream._study_original = original_get_model  # type: ignore[attr-defined]
    if model_provider._ddp_wrap is not original_get_model:
        print(
            "[study_ddp_stream] native provider _ddp_wrap alias does not match source",
            flush=True,
        )
        return False
    unimodal._ddp_wrap = _get_model_with_aligned_ddp_stream
    model_provider._ddp_wrap = _get_model_with_aligned_ddp_stream
    print("[study_ddp_stream] aligning DDP initialization to the active CUDA stream", flush=True)
    return True


def install_moe_allgather_ep1_topk1_fastpath() -> bool:
    """Install a narrow EP1/top-k=1 MoE allgather dispatcher fast path.

    This is intentionally opt-in and process-local. It avoids editing the
    Megatron-LM submodule while letting us measure whether removing one
    dynamic scalar extraction from the all-local dropless path improves the
    current H100 EP1 E4 bottleneck.
    """

    if str(os.environ.get("PROOF_ENABLE_MOE_EP1_TOPK1_FASTPATH", "")).strip() != "1":
        return False

    try:
        from megatron.core.transformer.moe import token_dispatcher
    except Exception as exc:  # pragma: no cover - depends on Bridge runtime.
        if str(os.environ.get("PROOF_MOE_EP1_TOPK1_FASTPATH_VERBOSE", "")).strip() == "1":
            print(f"[study_moe_fastpath] could not import token_dispatcher: {exc}", flush=True)
        return False

    dispatcher_cls = token_dispatcher.MoEAllGatherTokenDispatcher
    current = dispatcher_cls.dispatch_postprocess
    if getattr(current, "_study_ep1_topk1_fastpath", False):
        return True

    original_dispatch_postprocess = current

    def _supports_fastpath(self: Any, hidden_states: Any, probs: Any) -> bool:
        config = getattr(self, "config", None)
        if config is None:
            return False
        if int(getattr(self, "tp_size", 1)) != 1 or int(getattr(self, "ep_size", 1)) != 1:
            return False
        if int(getattr(config, "moe_router_topk", 0)) != 1:
            return False
        if getattr(config, "moe_expert_capacity_factor", None) is not None:
            return False
        if bool(getattr(config, "moe_pad_expert_input_to_capacity", False)):
            return False
        if getattr(self, "routing_map", None) is None:
            return False
        local_indices = list(getattr(self, "local_expert_indices", []) or [])
        if not local_indices:
            return False
        num_moe_experts = int(getattr(config, "num_moe_experts", len(local_indices)))
        if int(getattr(self, "num_local_experts", len(local_indices))) != num_moe_experts:
            return False
        if local_indices[0] != 0 or local_indices[-1] != num_moe_experts - 1:
            return False
        if getattr(hidden_states, "shape", None) is None or getattr(probs, "shape", None) is None:
            return False
        if hidden_states.shape[0] != self.routing_map.shape[0]:
            return False
        return probs.shape[0] == self.routing_map.shape[0]

    def _dispatch_postprocess_fastpath(self: Any, hidden_states: Any, probs: Any):
        if not _supports_fastpath(self, hidden_states, probs):
            return original_dispatch_postprocess(self, hidden_states, probs)

        self.hidden_shape_before_permute = hidden_states.shape
        self.local_map = self.routing_map[
            :, self.local_expert_indices[0] : self.local_expert_indices[-1] + 1
        ].contiguous()
        self.local_probs = probs[
            :, self.local_expert_indices[0] : self.local_expert_indices[-1] + 1
        ].contiguous()

        tokens_per_expert = self.local_map.sum(dim=0).long().cpu()
        num_out_tokens = int(hidden_states.shape[0])

        (
            permuted_local_hidden_states,
            _,
            self.reversed_local_input_permutation_mapping,
            _,
            _,
        ) = token_dispatcher.permute(
            hidden_states,
            self.local_map,
            num_out_tokens=num_out_tokens,
            fused=self.config.moe_permute_fusion,
        )

        self.local_probs = self.local_probs.T.contiguous().masked_select(
            self.local_map.T.contiguous()
        )
        self.routing_map = None
        return permuted_local_hidden_states, tokens_per_expert, self.local_probs

    _dispatch_postprocess_fastpath._study_ep1_topk1_fastpath = True  # type: ignore[attr-defined]
    _dispatch_postprocess_fastpath._study_original = original_dispatch_postprocess  # type: ignore[attr-defined]
    dispatcher_cls.dispatch_postprocess = _dispatch_postprocess_fastpath
    if str(os.environ.get("PROOF_MOE_EP1_TOPK1_FASTPATH_VERBOSE", "")).strip() == "1":
        print("[study_moe_fastpath] installed EP1 top-k=1 dispatch_postprocess patch", flush=True)
    return True


def install_moe_alltoall_sync_profiler() -> bool:
    """Install an opt-in profiler for MoE all-to-all DtoH synchronization.

    This is diagnostic only. It times the study-relevant Python wall-clock cost
    of the dispatcher metadata synchronization points without editing the
    Megatron-LM submodule. Keep it opt-in because it adds lightweight Python
    timing work to every MoE all-to-all dispatcher call.
    """

    if str(os.environ.get("PROOF_PROFILE_MOE_A2A_SYNC", "")).strip() != "1":
        return False

    try:
        import atexit
        import json
        import time
        from collections import defaultdict

        from megatron.core.transformer.moe import token_dispatcher
    except Exception as exc:  # pragma: no cover - depends on Bridge runtime.
        print(f"[study_moe_a2a_sync] could not install profiler: {exc}", flush=True)
        return False

    dispatcher_cls = token_dispatcher.MoEAlltoAllTokenDispatcher
    current = dispatcher_cls._maybe_dtoh_and_synchronize
    if getattr(current, "_study_a2a_sync_profiler", False):
        return True

    original_maybe_dtoh = current
    raw_points = str(os.environ.get("PROOF_PROFILE_MOE_A2A_SYNC_POINTS", "")).strip()
    profile_points = {item.strip() for item in raw_points.split(",") if item.strip()}
    stats: dict[tuple[str, str, str, int, int, int], dict[str, float]] = defaultdict(
        lambda: {"calls": 0.0, "total_ms": 0.0, "max_ms": 0.0}
    )

    def _rank() -> int:
        for name in ("RANK", "SLURM_PROCID", "LOCAL_RANK"):
            raw = os.environ.get(name)
            if raw is not None:
                try:
                    return int(raw)
                except ValueError:
                    continue
        return -1

    def _profiled_maybe_dtoh(self: Any, point: str, tokens_per_expert: Any = None):
        dtoh_point = str(getattr(self, "cuda_dtoh_point", ""))
        sync_point = str(getattr(self, "cuda_sync_point", ""))
        ep_size = int(getattr(self, "ep_size", 0) or 0)
        tp_size = int(getattr(self, "tp_size", 0) or 0)
        num_local_experts = int(getattr(self, "num_local_experts", 0) or 0)
        measure = point == dtoh_point or point == sync_point
        if profile_points and point not in profile_points:
            measure = False
        if not measure:
            return original_maybe_dtoh(self, point, tokens_per_expert)

        start = time.perf_counter()
        result = original_maybe_dtoh(self, point, tokens_per_expert)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        key = (str(point), dtoh_point, sync_point, ep_size, tp_size, num_local_experts)
        bucket = stats[key]
        bucket["calls"] += 1.0
        bucket["total_ms"] += elapsed_ms
        bucket["max_ms"] = max(bucket["max_ms"], elapsed_ms)
        return result

    def _emit_summary() -> None:
        rank = _rank()
        for (point, dtoh_point, sync_point, ep_size, tp_size, num_local_experts), bucket in sorted(
            stats.items()
        ):
            calls = int(bucket["calls"])
            if calls <= 0:
                continue
            total_ms = float(bucket["total_ms"])
            payload = {
                "rank": rank,
                "point": point,
                "cuda_dtoh_point": dtoh_point,
                "cuda_sync_point": sync_point,
                "ep_size": ep_size,
                "tp_size": tp_size,
                "num_local_experts": num_local_experts,
                "calls": calls,
                "total_ms": round(total_ms, 3),
                "mean_ms": round(total_ms / calls, 6),
                "max_ms": round(float(bucket["max_ms"]), 6),
            }
            print(f"[study_moe_a2a_sync] {json.dumps(payload, sort_keys=True)}", flush=True)

    _profiled_maybe_dtoh._study_a2a_sync_profiler = True  # type: ignore[attr-defined]
    _profiled_maybe_dtoh._study_original = original_maybe_dtoh  # type: ignore[attr-defined]
    dispatcher_cls._maybe_dtoh_and_synchronize = _profiled_maybe_dtoh
    atexit.register(_emit_summary)
    point_note = ",".join(sorted(profile_points)) if profile_points else "dtoh_or_sync_points"
    print(f"[study_moe_a2a_sync] installed MoE alltoall sync profiler points={point_note}", flush=True)
    return True


def install_moe_alltoall_nccl_stream_patch() -> bool:
    """Force the standard MoE all-to-all dispatcher onto its async NCCL path.

    This is an opt-in systems probe. It only toggles the dispatcher's existing
    ``use_nccl_stream`` flag after construction; it does not alter routing,
    capacity, token dropping, or padding semantics.
    """

    if str(os.environ.get("PROOF_ENABLE_MOE_A2A_NCCL_STREAM", "")).strip() != "1":
        return False

    try:
        from megatron.core.transformer.moe import token_dispatcher
    except Exception as exc:  # pragma: no cover - depends on Bridge runtime.
        print(f"[study_moe_a2a_nccl_stream] could not import token_dispatcher: {exc}", flush=True)
        return False

    dispatcher_cls = token_dispatcher.MoEAlltoAllTokenDispatcher
    current = dispatcher_cls.__init__
    if getattr(current, "_study_a2a_nccl_stream_patch", False):
        return True

    original_init = current

    def _init_with_nccl_stream(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        self.use_nccl_stream = True

    _init_with_nccl_stream._study_a2a_nccl_stream_patch = True  # type: ignore[attr-defined]
    _init_with_nccl_stream._study_original = original_init  # type: ignore[attr-defined]
    dispatcher_cls.__init__ = _init_with_nccl_stream
    print("[study_moe_a2a_nccl_stream] forcing MoE alltoall use_nccl_stream=True", flush=True)
    return True


def install_moe_alltoall_batched_dispatch_patch() -> bool:
    """Launch the token/probability dispatch all-to-alls before waiting.

    The standard all-to-all dispatcher sends hidden states and routing
    probabilities through two consecutive collectives and waits after each one.
    This opt-in probe preserves split sizes, routing, probability precision, and
    autograd semantics, but launches both forward dispatch collectives first and
    then waits on both handles. It targets host/collective scheduling overhead
    without changing the scientific recipe.
    """

    if str(os.environ.get("PROOF_ENABLE_MOE_A2A_BATCHED_DISPATCH", "")).strip() != "1":
        return False

    try:
        import torch

        from megatron.core.transformer.moe import token_dispatcher
    except Exception as exc:  # pragma: no cover - depends on Bridge runtime.
        print(f"[study_moe_a2a_batched_dispatch] could not import token_dispatcher: {exc}", flush=True)
        return False

    dispatcher_cls = token_dispatcher.MoEAlltoAllTokenDispatcher
    current = dispatcher_cls.token_dispatch
    if getattr(current, "_study_a2a_batched_dispatch_patch", False):
        return True

    original_token_dispatch = current

    def _world_size(group: Any) -> int:
        size = getattr(group, "size", None)
        if callable(size):
            return int(size())
        return int(torch.distributed.get_world_size(group=group))

    def _output_like(input_tensor: Any, output_split_sizes: Any) -> Any:
        if output_split_sizes is None:
            return torch.empty_like(input_tensor)
        return input_tensor.new_empty(
            size=[sum(output_split_sizes)] + list(input_tensor.size()[1:]),
            dtype=input_tensor.dtype,
            device=torch.cuda.current_device(),
        )

    class _BatchedDispatchAllToAll(torch.autograd.Function):
        @staticmethod
        def forward(ctx, group, tokens, probs, output_split_sizes, input_split_sizes):
            ctx.group = group
            ctx.output_split_sizes = output_split_sizes
            ctx.input_split_sizes = input_split_sizes

            if _world_size(group) == 1:
                return tokens, probs

            tokens = tokens.contiguous()
            probs = probs.contiguous()
            output_tokens = _output_like(tokens, output_split_sizes)
            output_probs = _output_like(probs, output_split_sizes)
            token_handle = torch.distributed.all_to_all_single(
                output_tokens,
                tokens,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=group,
                async_op=True,
            )
            prob_handle = torch.distributed.all_to_all_single(
                output_probs,
                probs,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=group,
                async_op=True,
            )
            token_handle.wait()
            prob_handle.wait()
            return output_tokens, output_probs

        @staticmethod
        def backward(ctx, grad_tokens, grad_probs):
            if _world_size(ctx.group) == 1:
                return None, grad_tokens, grad_probs, None, None

            grad_tokens = grad_tokens.contiguous()
            grad_probs = grad_probs.contiguous()
            output_grad_tokens = _output_like(grad_tokens, ctx.input_split_sizes)
            output_grad_probs = _output_like(grad_probs, ctx.input_split_sizes)
            token_handle = torch.distributed.all_to_all_single(
                output_grad_tokens,
                grad_tokens,
                output_split_sizes=ctx.input_split_sizes,
                input_split_sizes=ctx.output_split_sizes,
                group=ctx.group,
                async_op=True,
            )
            prob_handle = torch.distributed.all_to_all_single(
                output_grad_probs,
                grad_probs,
                output_split_sizes=ctx.input_split_sizes,
                input_split_sizes=ctx.output_split_sizes,
                group=ctx.group,
                async_op=True,
            )
            token_handle.wait()
            prob_handle.wait()
            return None, output_grad_tokens, output_grad_probs, None, None

    def _token_dispatch_batched(self: Any, permutated_local_input_tokens: Any, permuted_probs: Any):
        if getattr(self, "shared_experts", None) is not None:
            return original_token_dispatch(self, permutated_local_input_tokens, permuted_probs)

        self.tokens_per_expert = self._maybe_dtoh_and_synchronize(
            "before_ep_alltoall", self.tokens_per_expert
        )
        return _BatchedDispatchAllToAll.apply(
            self.ep_group,
            permutated_local_input_tokens,
            permuted_probs,
            self.output_splits,
            self.input_splits,
        )

    _token_dispatch_batched._study_a2a_batched_dispatch_patch = True  # type: ignore[attr-defined]
    _token_dispatch_batched._study_original = original_token_dispatch  # type: ignore[attr-defined]
    dispatcher_cls.token_dispatch = _token_dispatch_batched
    print(
        "[study_moe_a2a_batched_dispatch] batching hidden/probability dispatch alltoalls",
        flush=True,
    )
    return True


def install_moe_alltoall_cpu_split_list_patch() -> bool:
    """Convert MoE all-to-all CPU split metadata to Python lists.

    The standard dropless all-to-all path copies dynamic split tensors to CPU
    before calling ``torch.distributed.all_to_all_single``. This opt-in probe
    keeps the same synchronization and routing semantics, but normalizes the
    small CPU split arrays to plain integer lists before the collective.
    """

    if str(os.environ.get("PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS", "")).strip() != "1":
        return False

    try:
        from megatron.core.transformer.moe import token_dispatcher
    except Exception as exc:  # pragma: no cover - depends on Bridge runtime.
        print(f"[study_moe_a2a_split_lists] could not import token_dispatcher: {exc}", flush=True)
        return False

    dispatcher_cls = token_dispatcher.MoEAlltoAllTokenDispatcher
    current = dispatcher_cls._maybe_dtoh_and_synchronize
    if getattr(current, "_study_a2a_cpu_split_list_patch", False):
        return True

    original_maybe_dtoh = current

    def _to_int_list(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, list):
            return [int(item) for item in value]
        if isinstance(value, tuple):
            return [int(item) for item in value]
        tolist = getattr(value, "tolist", None)
        if callable(tolist):
            listed = tolist()
            if isinstance(listed, list):
                return [int(item) for item in listed]
            return int(listed)
        return value

    def _maybe_dtoh_with_split_lists(self: Any, point: str, tokens_per_expert: Any = None):
        result = original_maybe_dtoh(self, point, tokens_per_expert)
        if point == getattr(self, "cuda_sync_point", ""):
            self.input_splits = _to_int_list(getattr(self, "input_splits", None))
            self.output_splits = _to_int_list(getattr(self, "output_splits", None))
            self.output_splits_tp = _to_int_list(getattr(self, "output_splits_tp", None))
        return result

    _maybe_dtoh_with_split_lists._study_a2a_cpu_split_list_patch = True  # type: ignore[attr-defined]
    _maybe_dtoh_with_split_lists._study_original = original_maybe_dtoh  # type: ignore[attr-defined]
    dispatcher_cls._maybe_dtoh_and_synchronize = _maybe_dtoh_with_split_lists
    print("[study_moe_a2a_split_lists] converting MoE alltoall CPU splits to lists", flush=True)
    return True


def install_moe_alltoall_padded_equal_splits_patch() -> bool:
    """Pad MoE EP all-to-all-v chunks to equal sizes before communication.

    This opt-in systems probe keeps token routing, expert assignment, token
    dropping, and expert computation unchanged. It pads only the communication
    buffers to test whether variable-size all-to-all is the remaining wall for
    EP-heavy D/E32 rows, then removes the padding immediately after the
    collective.
    """

    if str(os.environ.get("PROOF_ENABLE_MOE_A2A_PADDED_EQUAL_SPLITS", "")).strip() != "1":
        return False

    try:
        import atexit
        import json
        from collections import defaultdict

        import torch

        from megatron.core.transformer.moe import token_dispatcher
    except Exception as exc:  # pragma: no cover - depends on Bridge runtime.
        print(f"[study_moe_a2a_padded_equal] could not import token_dispatcher: {exc}", flush=True)
        return False

    dispatcher_cls = token_dispatcher.MoEAlltoAllTokenDispatcher
    current = dispatcher_cls.token_dispatch
    if getattr(current, "_study_a2a_padded_equal_splits_patch", False):
        return True

    original_token_dispatch = current
    original_token_combine = dispatcher_cls.token_combine
    stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "calls": 0.0,
            "input_rows": 0.0,
            "output_rows": 0.0,
            "padded_rows": 0.0,
            "max_chunk": 0.0,
        }
    )

    def _world_size(group: Any) -> int:
        size = getattr(group, "size", None)
        if callable(size):
            return int(size())
        return int(torch.distributed.get_world_size(group=group))

    def _rank() -> int:
        for name in ("RANK", "SLURM_PROCID", "LOCAL_RANK"):
            raw = os.environ.get(name)
            if raw is not None:
                try:
                    return int(raw)
                except ValueError:
                    continue
        return -1

    def _to_int_list(value: Any) -> list[int] | None:
        if value is None:
            return None
        if isinstance(value, list):
            return [int(item) for item in value]
        if isinstance(value, tuple):
            return [int(item) for item in value]
        tolist = getattr(value, "tolist", None)
        if callable(tolist):
            listed = tolist()
            if isinstance(listed, list):
                return [int(item) for item in listed]
            return [int(listed)]
        return [int(value)]

    def _global_chunk_size(input_tensor: Any, group: Any, input_splits: list[int]) -> int:
        local_max = max(input_splits) if input_splits else 0
        static_raw = str(os.environ.get("PROOF_MOE_A2A_PADDED_EQUAL_MIN_CHUNK", "")).strip()
        if static_raw:
            local_max = max(local_max, int(static_raw))
        if _world_size(group) <= 1:
            return local_max
        max_tensor = torch.tensor([local_max], dtype=torch.long, device=input_tensor.device)
        torch.distributed.all_reduce(max_tensor, op=torch.distributed.ReduceOp.MAX, group=group)
        return int(max_tensor.item())

    def _pad_chunks(input_tensor: Any, input_splits: list[int], chunk: int) -> Any:
        trailing_shape = list(input_tensor.shape[1:])
        chunks = list(input_tensor.split(input_splits, dim=0))
        padded_chunks = []
        for split_size, chunk_tensor in zip(input_splits, chunks):
            pad_rows = chunk - int(split_size)
            if pad_rows < 0:
                raise RuntimeError(
                    f"padded alltoall chunk {chunk} is smaller than split {split_size}"
                )
            if pad_rows:
                padding = input_tensor.new_zeros([pad_rows] + trailing_shape)
                chunk_tensor = torch.cat((chunk_tensor, padding), dim=0)
            padded_chunks.append(chunk_tensor)
        return torch.cat(padded_chunks, dim=0)

    def _unpad_chunks(output_tensor: Any, output_splits: list[int], chunk: int) -> Any:
        chunks = output_tensor.split(chunk, dim=0)
        return torch.cat(
            [chunk_tensor[: int(split_size)] for split_size, chunk_tensor in zip(output_splits, chunks)],
            dim=0,
        )

    def _record(direction: str, input_splits: list[int], output_splits: list[int], chunk: int) -> None:
        bucket = stats[direction]
        input_rows = float(sum(input_splits))
        output_rows = float(sum(output_splits))
        padded_rows = float(chunk * len(input_splits))
        bucket["calls"] += 1.0
        bucket["input_rows"] += input_rows
        bucket["output_rows"] += output_rows
        bucket["padded_rows"] += padded_rows
        bucket["max_chunk"] = max(bucket["max_chunk"], float(chunk))

    def _padded_equal_all_to_all(
        group: Any,
        input_tensor: Any,
        output_splits: Any,
        input_splits: Any,
        direction: str,
        chunk: int | None = None,
    ) -> tuple[Any, int]:
        input_split_list = _to_int_list(input_splits)
        output_split_list = _to_int_list(output_splits)
        world_size = _world_size(group)
        if (
            world_size <= 1
            or input_split_list is None
            or output_split_list is None
            or len(input_split_list) != world_size
            or len(output_split_list) != world_size
        ):
            return (
                token_dispatcher.all_to_all(
                    group,
                    input_tensor,
                    output_splits,
                    input_splits,
                    use_nccl_stream=False,
                ),
                0,
            )

        if chunk is None:
            chunk = _global_chunk_size(input_tensor, group, input_split_list)
        packed_input = _pad_chunks(input_tensor.contiguous(), input_split_list, chunk)
        packed_output = torch.empty_like(packed_input)
        torch.distributed.all_to_all_single(packed_output, packed_input, group=group)
        output = _unpad_chunks(packed_output, output_split_list, chunk)
        _record(direction, input_split_list, output_split_list, chunk)
        return output, chunk

    class _PaddedEqualAllToAll(torch.autograd.Function):
        @staticmethod
        def forward(ctx, group, input_tensor, output_splits, input_splits, direction):
            output, chunk = _padded_equal_all_to_all(
                group, input_tensor, output_splits, input_splits, str(direction)
            )
            ctx.group = group
            ctx.output_splits = output_splits
            ctx.input_splits = input_splits
            ctx.chunk = chunk
            ctx.direction = str(direction)
            return output

        @staticmethod
        def backward(ctx, grad_output):
            grad_input, _ = _padded_equal_all_to_all(
                ctx.group,
                grad_output,
                ctx.input_splits,
                ctx.output_splits,
                f"{ctx.direction}_backward",
                chunk=ctx.chunk or None,
            )
            return None, grad_input, None, None, None

    def _token_dispatch_padded_equal(
        self: Any, permutated_local_input_tokens: Any, permuted_probs: Any
    ):
        if getattr(self, "shared_experts", None) is not None:
            return original_token_dispatch(self, permutated_local_input_tokens, permuted_probs)

        self.tokens_per_expert = self._maybe_dtoh_and_synchronize(
            "before_ep_alltoall", self.tokens_per_expert
        )
        global_input_tokens = _PaddedEqualAllToAll.apply(
            self.ep_group,
            permutated_local_input_tokens,
            self.output_splits,
            self.input_splits,
            "dispatch_tokens",
        )
        global_probs = _PaddedEqualAllToAll.apply(
            self.ep_group,
            permuted_probs,
            self.output_splits,
            self.input_splits,
            "dispatch_probs",
        )
        return global_input_tokens, global_probs

    def _token_combine_padded_equal(
        self: Any,
        hidden_states: Any,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ):
        if getattr(self, "shared_experts", None) is not None:
            return original_token_combine(self, hidden_states, async_finish, allocate_on_comm_stream)
        return _PaddedEqualAllToAll.apply(
            self.ep_group,
            hidden_states,
            self.input_splits,
            self.output_splits,
            "combine_tokens",
        )

    def _emit_summary() -> None:
        rank = _rank()
        for direction, bucket in sorted(stats.items()):
            calls = int(bucket["calls"])
            if calls <= 0:
                continue
            input_rows = float(bucket["input_rows"])
            padded_rows = float(bucket["padded_rows"])
            payload = {
                "rank": rank,
                "direction": direction,
                "calls": calls,
                "input_rows": int(input_rows),
                "output_rows": int(bucket["output_rows"]),
                "padded_rows": int(padded_rows),
                "padding_overhead_pct": round(
                    ((padded_rows / input_rows) - 1.0) * 100.0 if input_rows else 0.0, 3
                ),
                "max_chunk": int(bucket["max_chunk"]),
            }
            print(f"[study_moe_a2a_padded_equal] {json.dumps(payload, sort_keys=True)}", flush=True)

    _token_dispatch_padded_equal._study_a2a_padded_equal_splits_patch = True  # type: ignore[attr-defined]
    _token_dispatch_padded_equal._study_original = original_token_dispatch  # type: ignore[attr-defined]
    _token_combine_padded_equal._study_a2a_padded_equal_splits_patch = True  # type: ignore[attr-defined]
    _token_combine_padded_equal._study_original = original_token_combine  # type: ignore[attr-defined]
    dispatcher_cls.token_dispatch = _token_dispatch_padded_equal
    dispatcher_cls.token_combine = _token_combine_padded_equal
    atexit.register(_emit_summary)
    print("[study_moe_a2a_padded_equal] padding MoE alltoall-v chunks to equal splits", flush=True)
    return True


def install_te_grouped_mlp_inspector() -> bool:
    """Install an opt-in model-construction inspector for TEGroupedMLP modules."""

    if str(os.environ.get("PROOF_INSPECT_TE_GROUPED_MLP", "")).strip() != "1":
        return False

    try:
        import inspect
        import importlib.metadata as importlib_metadata

        from megatron.bridge.models.gpt_provider import GPTModelProvider
        from transformer_engine.pytorch.ops import ScaledSwiGLU
    except Exception as exc:  # pragma: no cover - depends on Bridge runtime.
        print(f"[study_te_grouped_mlp] could not install inspector: {exc}", flush=True)
        return False

    current = GPTModelProvider.provide
    if getattr(current, "_study_te_grouped_mlp_inspector", False):
        return True

    require_fused = str(os.environ.get("PROOF_REQUIRE_TE_GROUPED_MLP_FUSED", "")).strip() == "1"
    require_moe_act_recompute = (
        str(os.environ.get("PROOF_REQUIRE_TE_MOE_ACT_RECOMPUTE", "")).strip() == "1"
    )
    require_layernorm_recompute = (
        str(os.environ.get("PROOF_REQUIRE_LAYERNORM_RECOMPUTE", "")).strip() == "1"
    )
    activation_recompute_api = (
        "activation_recompute_in_mlp" in inspect.signature(ScaledSwiGLU).parameters
    )
    original_provide = current

    def _version(package: str) -> str:
        try:
            return importlib_metadata.version(package)
        except Exception:
            return "unknown"

    def _provide_with_inspection(self: Any, *args: Any, **kwargs: Any):
        model = original_provide(self, *args, **kwargs)
        te_version = _version("transformer-engine")
        mbridge_version = _version("megatron-bridge")
        print(
            "[study_te_grouped_mlp] "
            f"transformer_engine={te_version} megatron_bridge={mbridge_version} "
            f"use_transformer_engine_op_fuser={getattr(self, 'use_transformer_engine_op_fuser', None)} "
            f"use_te_activation_func={getattr(self, 'use_te_activation_func', None)} "
            f"moe_grouped_gemm={getattr(self, 'moe_grouped_gemm', None)} "
            f"num_moe_experts={getattr(self, 'num_moe_experts', None)}",
            flush=True,
        )

        grouped_mlp_count = 0
        fused_true_count = 0
        fused_attr_absent_count = 0
        activation_recompute_true_count = 0
        layernorm_layer_count = 0
        layernorm_recompute_true_count = 0
        for name, module in model.named_modules():
            if hasattr(module, "recompute_input_layernorm") and hasattr(
                module, "recompute_pre_mlp_layernorm"
            ):
                layernorm_layer_count += 1
                input_recompute = bool(module.recompute_input_layernorm)
                pre_mlp_recompute = bool(module.recompute_pre_mlp_layernorm)
                input_class = module.input_layernorm.__class__.__name__
                pre_mlp_class = module.pre_mlp_layernorm.__class__.__name__
                input_required = input_class != "IdentityOp"
                pre_mlp_required = pre_mlp_class != "IdentityOp"
                enabled = (not input_required or input_recompute) and (
                    not pre_mlp_required or pre_mlp_recompute
                )
                if enabled:
                    layernorm_recompute_true_count += 1
                print(
                    "[study_layernorm_recompute] "
                    f"module={name} layernorm_recompute={enabled} "
                    "available_layernorm_paths_recomputed="
                    f"{enabled} input_layernorm={input_recompute} "
                    f"input_layernorm_class={input_class} "
                    f"pre_mlp_layernorm={pre_mlp_recompute} "
                    f"pre_mlp_layernorm_class={pre_mlp_class}",
                    flush=True,
                )
            if module.__class__.__name__ != "TEGroupedMLP":
                continue
            grouped_mlp_count += 1
            fused_attr = getattr(module, "_with_fused_impl", "<absent>")
            fused_forward = hasattr(module, "_fused_forward")
            if fused_attr == "<absent>":
                fused_attr_absent_count += 1
            if fused_attr is True:
                fused_true_count += 1
            activation_recompute = bool(getattr(module, "activation_recompute", False))
            if activation_recompute:
                activation_recompute_true_count += 1
            print(
                "[study_te_grouped_mlp] "
                f"module={name} class={module.__class__.__name__} "
                f"with_fused_impl={fused_attr} has_fused_forward={fused_forward} "
                f"activation_recompute={activation_recompute} "
                f"activation_recompute_api={activation_recompute_api} "
                f"linear_fc1={module.linear_fc1.__class__.__name__} "
                f"linear_fc2={module.linear_fc2.__class__.__name__} "
                f"activation={getattr(getattr(module, 'activation_func', None), '__class__', type(None)).__name__}",
                flush=True,
            )

        print(
            "[study_te_grouped_mlp] "
            f"summary count={grouped_mlp_count} fused_true={fused_true_count} "
            f"fused_attr_absent={fused_attr_absent_count} "
            f"activation_recompute_true={activation_recompute_true_count} "
            f"activation_recompute_api={activation_recompute_api}",
            flush=True,
        )
        print(
            "[study_layernorm_recompute] "
            f"summary count={layernorm_layer_count} "
            f"enabled={layernorm_recompute_true_count}",
            flush=True,
        )
        if require_fused and (grouped_mlp_count == 0 or fused_true_count != grouped_mlp_count):
            raise RuntimeError(
                "PROOF_REQUIRE_TE_GROUPED_MLP_FUSED=1 but not all TEGroupedMLP modules "
                "reported _with_fused_impl=True."
            )
        if require_moe_act_recompute and (
            not activation_recompute_api
            or grouped_mlp_count == 0
            or activation_recompute_true_count != grouped_mlp_count
        ):
            raise RuntimeError(
                "PROOF_REQUIRE_TE_MOE_ACT_RECOMPUTE=1 but the Transformer Engine API "
                "or one or more TEGroupedMLP modules did not enable fused moe_act recomputation."
            )
        if require_layernorm_recompute and (
            layernorm_layer_count == 0
            or layernorm_recompute_true_count != layernorm_layer_count
        ):
            raise RuntimeError(
                "PROOF_REQUIRE_LAYERNORM_RECOMPUTE=1 but one or more TransformerLayer "
                "modules did not enable every materialized LayerNorm recomputation path."
            )
        return model

    _provide_with_inspection._study_te_grouped_mlp_inspector = True  # type: ignore[attr-defined]
    _provide_with_inspection._study_original = original_provide  # type: ignore[attr-defined]
    GPTModelProvider.provide = _provide_with_inspection
    print("[study_te_grouped_mlp] installed TEGroupedMLP inspector", flush=True)
    return True


def install_mtp_full_recompute_padding_mask_compat_patch() -> bool:
    """Bridge the pinned MTP full-recompute signature mismatch, opt-in only.

    The pinned ``MultiTokenPredictionLayer.forward`` forwards ``padding_mask``
    into ``_checkpointed_forward`` when full recomputation is enabled, but the
    helper has no corresponding parameter.  Its non-recompute path also omits
    that argument when calling ``_proj_and_transformer_layer``.  This wrapper
    therefore only drops that already-unused keyword for the exact older
    helper signature.  It refuses to patch newer runtimes that accept the
    argument and does not alter any upstream source file.
    """

    if str(os.environ.get("PROOF_ENABLE_MTP_FULL_RECOMPUTE_PADDING_MASK_COMPAT", "")).strip() != "1":
        return False

    try:
        import inspect

        from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionLayer
    except Exception as exc:  # pragma: no cover - depends on the cluster runtime.
        print(f"[study_mtp_recompute_compat] could not import MTP layer: {exc}", flush=True)
        return False

    current = MultiTokenPredictionLayer._checkpointed_forward
    if getattr(current, "_study_mtp_full_recompute_padding_mask_compat", False):
        return True
    try:
        parameters = inspect.signature(current).parameters
    except (TypeError, ValueError):
        return False
    if "padding_mask" in parameters:
        return False

    original_checkpointed_forward = current

    def _checkpointed_forward_compat(self: Any, *args: Any, **kwargs: Any):
        # The MTP non-recompute call path already does not forward this value
        # to ``_proj_and_transformer_layer``.  Match that established behavior
        # only for full recompute, where the pinned caller currently errors.
        if "padding_mask" in kwargs:
            config = getattr(self, "config", None)
            if getattr(config, "recompute_granularity", None) != "full":
                raise RuntimeError(
                    "MTP padding-mask compatibility wrapper was invoked outside full recompute"
                )
            kwargs.pop("padding_mask")
        return original_checkpointed_forward(self, *args, **kwargs)

    _checkpointed_forward_compat._study_mtp_full_recompute_padding_mask_compat = True  # type: ignore[attr-defined]
    _checkpointed_forward_compat._study_original = original_checkpointed_forward  # type: ignore[attr-defined]
    MultiTokenPredictionLayer._checkpointed_forward = _checkpointed_forward_compat
    print(
        "[study_mtp_recompute_compat] installed full-recompute padding_mask signature wrapper",
        flush=True,
    )
    return True


def install_fused_te_moe_act_checkpoint_patch() -> bool:
    """Checkpoint scaled activation output in the narrow fused-TE H100 MoE path.

    Megatron Core's non-fused ``TEGroupedMLP`` path already uses
    ``CheckpointWithoutOutput`` to release the activation between FC1 and FC2.
    The current Transformer Engine operation-fuser path bypasses that mechanism
    on H100 BF16.  This study-local, opt-in shim splits the existing three TE
    operations into FC1 / scaled activation / FC2 containers and applies the
    same MCore checkpoint around only that activation.  It supports the exact
    TE scaled operations constructed by MCore (SwiGLU, clamped QGeGLU, or
    weighted squared ReLU), retains the real TE GroupedLinear ops, and does not
    edit Megatron-LM.

    This is deliberately fail-closed.  It is valid only for the configuration
    exercised by the campaign: fused BF16, TP/ETP1, no FP8/FP4, no activation
    offload/paged stash, and no delayed expert weight-gradient computation.
    """

    if str(os.environ.get("PROOF_ENABLE_FUSED_TE_MOE_ACT_CHECKPOINT", "")).strip() != "1":
        return False

    try:
        import torch

        from megatron.core import tensor_parallel
        from megatron.core.transformer.moe.experts import TEGroupedMLP
    except Exception as exc:  # pragma: no cover - depends on the cluster runtime.
        print(f"[study_te_fused_moe_act] could not install checkpoint patch: {exc}", flush=True)
        return False

    current = TEGroupedMLP._fused_forward
    if getattr(current, "_study_fused_te_moe_act_checkpoint", False):
        return True

    def _unsupported_reason(module: Any, hidden_states: Any) -> str | None:
        config = getattr(module, "config", None)
        if config is None:
            return "missing configuration"
        if not bool(getattr(module, "_with_fused_impl", False)):
            return "TEGroupedMLP is not using the fused implementation"
        if not bool(getattr(module, "activation_recompute", False)):
            return "moe_act activation recomputation is not enabled"
        if bool(getattr(config, "fp8", False)) or bool(getattr(config, "fp4", False)):
            return "FP8/FP4 is not supported by this BF16-only checkpoint shim"
        if bool(getattr(config, "moe_paged_stash", False)):
            return "paged MoE stash is not supported"
        if bool(getattr(config, "moe_apply_probs_on_input", False)):
            return "pre-multiplied router probabilities are not supported"
        if bool(getattr(module, "offload_expert_fc1", False)) or bool(
            getattr(module, "offload_moe_act", False)
        ):
            return "expert activation offload is not supported"
        if bool(getattr(getattr(module, "linear_fc1", None), "delay_wgrad_compute", False)) or bool(
            getattr(getattr(module, "linear_fc2", None), "delay_wgrad_compute", False)
        ):
            return "delayed expert weight-gradient computation is not supported"
        try:
            if int(module.tp_group.size()) != 1:
                return "TP/ETP must be exactly one"
        except Exception:
            return "could not verify the TP/ETP group size"
        if not isinstance(hidden_states, torch.Tensor) or hidden_states.dtype != torch.bfloat16:
            return "the fused checkpoint shim only supports BF16 hidden states"
        return None

    def _require_tensor(value: Any, operation: str) -> Any:
        if not isinstance(value, torch.Tensor):
            raise RuntimeError(
                "fused MoE activation checkpoint expected a tensor from "
                f"{operation}, received {type(value).__name__}"
            )
        return value

    def _split_ops(module: Any) -> tuple[Any, Any, Any]:
        cached = getattr(module, "_study_fused_moe_act_checkpoint_ops", None)
        if cached is not None:
            return cached
        if getattr(module, "_fused_ops", None) is not None:
            raise RuntimeError(
                "fused MoE activation checkpoint must be installed before the first fused "
                "TEGroupedMLP forward; refusing to mix cached fused operation containers"
            )

        # _make_fused_ops constructs TE operation shells backed by the original
        # GroupedLinear weights.  The temporary full container is intentionally
        # not retained; the split containers below are held in a tuple, matching
        # MCore's own convention of avoiding duplicate module registration.
        full_ops = module._make_fused_ops()
        if len(full_ops) != 3:
            raise RuntimeError(
                "fused MoE activation checkpoint expected exactly FC1, activation, and FC2 ops"
            )
        fc1_ops = full_ops[0:1]
        activation_ops = full_ops[1:2]
        fc2_ops = full_ops[2:3]
        activation_op = activation_ops[0]
        supported_activation_names = {
            "ScaledSwiGLU",
            "ScaledClampedQGeGLU",
            "ScaledSReLU",
        }
        if activation_op.__class__.__name__ not in supported_activation_names:
            raise RuntimeError(
                "fused MoE activation checkpoint received unsupported TE activation "
                f"{activation_op.__class__.__name__}"
            )
        # This shim owns output-discarding recomputation.  A split TE activation
        # is no longer inside TE's joint GroupedMLP fused op, whose basic path
        # rejects activation_recompute_in_mlp=True.
        if hasattr(activation_op, "activation_recompute_in_mlp"):
            activation_op.activation_recompute_in_mlp = False
        # The original full container emulates DDP pre-forward hooks.  Since it
        # is not executed after splitting, run that exact hook once before FC1.
        fc1_ops.register_forward_pre_hook(module._make_fused_impl_pre_forward_hook())
        module._study_fused_moe_act_checkpoint_ops = (fc1_ops, activation_ops, fc2_ops)
        return module._study_fused_moe_act_checkpoint_ops

    def _fused_forward_with_moe_act_checkpoint(
        self: Any,
        permuted_local_hidden_states: Any,
        tokens_per_expert: Any,
        permuted_probs: Any,
        output_buffer: Any = None,
        grad_input_buffer: Any = None,
    ) -> Any:
        if output_buffer is not None or grad_input_buffer is not None:
            raise RuntimeError(
                "fused MoE activation checkpoint does not support NCCL-EP zero-copy buffers"
            )
        reason = _unsupported_reason(self, permuted_local_hidden_states)
        if reason is not None:
            raise RuntimeError(f"fused MoE activation checkpoint is unsupported: {reason}")

        fc1_ops, activation_ops, fc2_ops = _split_ops(self)
        fc1_output = _require_tensor(
            fc1_ops(permuted_local_hidden_states, tokens_per_expert), "TE GroupedLinear FC1"
        )

        activation_checkpoint = tensor_parallel.CheckpointWithoutOutput()
        self.activation_checkpoint = activation_checkpoint

        def _activation_forward(fc1_input: Any, probs: Any) -> Any:
            return _require_tensor(activation_ops(fc1_input, probs), "TE ScaledSwiGLU")

        activation_output = _require_tensor(
            activation_checkpoint.checkpoint(_activation_forward, fc1_output, permuted_probs),
            "checkpointed TE ScaledSwiGLU",
        )
        output = _require_tensor(
            fc2_ops(activation_output, tokens_per_expert), "TE GroupedLinear FC2"
        )
        # FC2 is the direct consumer that saves activation-output views for its
        # backward pass, exactly the contract required by CheckpointWithoutOutput.
        activation_checkpoint.discard_output_and_register_recompute(output)

        if not bool(getattr(self, "_study_fused_moe_act_checkpoint_announced", False)):
            print(
                "[study_te_fused_moe_act] checkpoint_active=True "
                "with_fused_impl=True activation_recompute=True bf16=True tp_size=1 "
                "delay_wgrad_compute=False",
                flush=True,
            )
            self._study_fused_moe_act_checkpoint_announced = True
        return output

    _fused_forward_with_moe_act_checkpoint._study_fused_te_moe_act_checkpoint = True  # type: ignore[attr-defined]
    _fused_forward_with_moe_act_checkpoint._study_original = current  # type: ignore[attr-defined]
    TEGroupedMLP._fused_forward = _fused_forward_with_moe_act_checkpoint
    print(
        "[study_te_fused_moe_act] installed BF16 TP1 fused MoE activation checkpoint patch",
        flush=True,
    )
    return True


def install_p2p_batch_sync_disabled_guard() -> bool:
    """Fail closed unless the live PP communicator disables the legacy device sync.

    Megatron Core documents ``batch_p2p_sync`` as a workaround for an older
    PyTorch ``batch_isend_irecv`` race. The promoted PP4/EP2 run uses PyTorch
    2.11 and its non-interleaved schedule otherwise performs a device-wide
    ``torch.cuda.synchronize()`` after every batched pipeline exchange. This
    guard makes an opt-in configuration experiment auditable without changing
    Megatron-LM source or communication behavior itself.
    """

    if str(os.environ.get("PROOF_REQUIRE_P2P_BATCH_SYNC_DISABLED", "")).strip() != "1":
        return False

    try:
        from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
    except Exception as exc:  # pragma: no cover - depends on the cluster runtime.
        print(f"[study_p2p_runtime] could not install P2P guard: {exc}", flush=True)
        return False

    current = P2PCommunicator._communicate
    if getattr(current, "_study_p2p_batch_sync_disabled_guard", False):
        return True

    original_communicate = current
    announced = False

    def _communicate_with_guard(self: Any, *args: Any, **kwargs: Any):
        nonlocal announced
        config = getattr(self, "config", None)
        batch_p2p_comm = bool(getattr(config, "batch_p2p_comm", False))
        batch_p2p_sync = bool(getattr(config, "batch_p2p_sync", True))
        overlap_p2p_comm = bool(getattr(config, "overlap_p2p_comm", False))
        if not batch_p2p_comm or batch_p2p_sync or overlap_p2p_comm:
            raise RuntimeError(
                "PROOF_REQUIRE_P2P_BATCH_SYNC_DISABLED=1 requires the live P2P communicator "
                "to use batch_p2p_comm=True, batch_p2p_sync=False, and overlap_p2p_comm=False; "
                f"observed batch_p2p_comm={batch_p2p_comm}, "
                f"batch_p2p_sync={batch_p2p_sync}, overlap_p2p_comm={overlap_p2p_comm}"
            )
        if not announced:
            print(
                "[study_p2p_runtime] batch_p2p_comm=True "
                "batch_p2p_sync=False overlap_p2p_comm=False",
                flush=True,
            )
            announced = True
        return original_communicate(self, *args, **kwargs)

    _communicate_with_guard._study_p2p_batch_sync_disabled_guard = True  # type: ignore[attr-defined]
    _communicate_with_guard._study_original = original_communicate  # type: ignore[attr-defined]
    P2PCommunicator._communicate = _communicate_with_guard
    print("[study_p2p_runtime] installed P2P batch-sync-disabled guard", flush=True)
    return True


_TE_GROUPED_LINEAR_CPU_SPLIT_CACHE_ATTR = "_proof_te_grouped_linear_cpu_split_cache"


def _cached_te_grouped_linear_cpu_splits(
    split_sizes: Any,
    *,
    input_rows: int,
    torch_module: Any,
) -> tuple[Any, bool]:
    """Return an immutable-by-contract CPU snapshot keyed by tensor identity/version."""

    source_id = id(split_sizes)
    source_version = int(split_sizes._version)
    cached = getattr(split_sizes, _TE_GROUPED_LINEAR_CPU_SPLIT_CACHE_ATTR, None)
    if (
        isinstance(cached, tuple)
        and len(cached) == 3
        and cached[0] == source_id
        and cached[1] == source_version
    ):
        cpu_splits = cached[2]
        cache_hit = True
    else:
        cpu_splits = split_sizes.detach().to(
            device="cpu",
            dtype=torch_module.int64,
            non_blocking=False,
            copy=True,
        )
        setattr(
            split_sizes,
            _TE_GROUPED_LINEAR_CPU_SPLIT_CACHE_ATTR,
            (source_id, source_version, cpu_splits),
        )
        cache_hit = False

    if cpu_splits.device.type != "cpu" or cpu_splits.dtype != torch_module.int64:
        raise RuntimeError("TE grouped-linear split cache produced non-CPU/int64 metadata")
    if cpu_splits.ndim != 1 or int(cpu_splits.numel()) != 32:
        raise RuntimeError(
            "TE grouped-linear split cache requires exactly 32 one-dimensional expert splits"
        )
    if bool(cpu_splits.lt(0).any().item()):
        raise RuntimeError("TE grouped-linear split cache observed a negative expert split")
    split_rows = int(cpu_splits.sum().item())
    if split_rows != int(input_rows):
        raise RuntimeError(
            "TE grouped-linear split cache row mismatch: "
            f"sum(splits)={split_rows}, input_rows={int(input_rows)}"
        )
    return cpu_splits, cache_hit


def install_te_grouped_linear_cpu_split_cache_patch(model_config: Any = None) -> bool:
    """Cache Qwen E32 TE op-fuser split metadata on CPU once per routed tensor.

    Transformer Engine 2.14.1's operation-fuser GroupedLinear calls
    ``split_sizes.tolist()`` in FC1/FC2 forward and again from both backward
    contexts.  The dense Qwen path supplies CUDA int64 metadata, while the
    sparse index-permute path already supplies CPU int64 metadata.  This opt-in
    wrapper validates and caches one CPU snapshot, reuses it for FC2, and causes
    both backward contexts to retain the CPU snapshot.  Tensor identity plus
    ``_version`` prevents stale reuse.
    """

    if (
        str(os.environ.get("PROOF_ENABLE_TE_GROUPED_LINEAR_CPU_SPLIT_CACHE", "")).strip()
        != "1"
    ):
        return False

    try:
        import atexit
        import inspect
        import json

        import torch
        import transformer_engine
        from transformer_engine.pytorch.ops.basic import grouped_linear
    except Exception as exc:  # pragma: no cover - depends on the cluster runtime.
        raise RuntimeError(
            "PROOF_ENABLE_TE_GROUPED_LINEAR_CPU_SPLIT_CACHE=1 could not import the "
            f"pinned Transformer Engine operation-fuser runtime: {exc}"
        ) from exc

    grouped_linear_cls = grouped_linear.GroupedLinear
    current = grouped_linear_cls.fuser_forward
    if getattr(current, "_study_te_grouped_linear_cpu_split_cache", False):
        return True

    te_version = str(getattr(transformer_engine, "__version__", ""))
    if te_version != "2.14.1":
        raise RuntimeError(
            "TE grouped-linear split cache is pinned to Transformer Engine 2.14.1; "
            f"observed {te_version!r}"
        )
    if not torch.cuda.is_available() or int(torch.cuda.device_count()) < 1:
        raise RuntimeError("TE grouped-linear split cache requires an available H100 GPU")
    visible_device_names = [
        str(torch.cuda.get_device_name(device_index))
        for device_index in range(int(torch.cuda.device_count()))
    ]
    if any("H100" not in name for name in visible_device_names):
        raise RuntimeError(
            "TE grouped-linear split cache is H100-only; observed visible devices "
            f"{visible_device_names!r}"
        )

    if model_config is None:
        raise RuntimeError("TE grouped-linear split cache requires the live model config")
    cuda_graph_impl = str(getattr(model_config, "cuda_graph_impl", ""))
    attention_only_graph = (
        str(os.environ.get("PROOF_ENABLE_QWEN_FUSED_ATTN_GRAPH", "")).strip() == "1"
        and cuda_graph_impl == "transformer_engine"
        and getattr(model_config, "cuda_graph_scope", None)
        in ("attn", ["attn"], ("attn",))
    )
    if cuda_graph_impl != "none" and not attention_only_graph:
        raise RuntimeError(
            "TE grouped-linear split cache requires graph mode none or the guarded "
            "attention-only graph; observed "
            f"impl={cuda_graph_impl!r} scope={getattr(model_config, 'cuda_graph_scope', None)!r}"
        )
    if not bool(getattr(model_config, "use_transformer_engine_op_fuser", False)):
        raise RuntimeError(
            "TE grouped-linear split cache requires use_transformer_engine_op_fuser=True"
        )

    expected_module = "transformer_engine.pytorch.ops.basic.grouped_linear"
    if str(getattr(current, "__module__", "")) != expected_module:
        raise RuntimeError(
            "TE grouped-linear split cache refused a wrapped or unexpected fuser_forward: "
            f"module={getattr(current, '__module__', None)!r}"
        )
    expected_parameters = (
        ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("basic_op_ctxs", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("input_", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("basic_op_extra_inputs", inspect.Parameter.KEYWORD_ONLY),
        ("prev_op_grad_output_quantizer", inspect.Parameter.KEYWORD_ONLY),
        ("next_op_input_quantizer", inspect.Parameter.KEYWORD_ONLY),
        ("basic_op_kwargs", inspect.Parameter.KEYWORD_ONLY),
    )
    observed_parameters = tuple(
        (name, parameter.kind)
        for name, parameter in inspect.signature(current).parameters.items()
    )
    if observed_parameters != expected_parameters:
        raise RuntimeError(
            "TE grouped-linear split cache source-signature guard failed: "
            f"observed {observed_parameters!r}"
        )
    source = inspect.getsource(current)
    required_source_markers = (
        "split_sizes = basic_op_extra_inputs[0][0]",
        "split_sizes_int = [int(s) for s in split_sizes.tolist()]",
        "ctx.save_for_backward(split_sizes, *xs, *ws)",
    )
    missing_markers = [marker for marker in required_source_markers if marker not in source]
    if missing_markers:
        raise RuntimeError(
            "TE grouped-linear split cache source guard failed; missing markers "
            f"{missing_markers!r}"
        )

    original_fuser_forward = current
    counters = {"calls": 0, "cache_hits": 0, "cache_misses": 0}
    announced = False

    def _fuser_forward_with_cpu_split_cache(
        self: Any,
        basic_op_ctxs: Any,
        input_: Any,
        *,
        basic_op_extra_inputs: Any,
        prev_op_grad_output_quantizer: Any,
        next_op_input_quantizer: Any,
        basic_op_kwargs: Any,
    ):
        nonlocal announced
        split_sizes = (
            basic_op_extra_inputs[0][0]
            if len(basic_op_extra_inputs) == 1 and len(basic_op_extra_inputs[0]) == 1
            else None
        )
        observed = {
            "num_groups": int(getattr(self, "num_groups", -1)),
            "input_dtype": str(getattr(input_, "dtype", None)),
            "input_device": str(getattr(input_, "device", None)),
            "split_dtype": str(getattr(split_sizes, "dtype", None)),
            "split_device": str(getattr(split_sizes, "device", None)),
            "split_ndim": int(getattr(split_sizes, "ndim", -1)),
            "split_numel": int(split_sizes.numel()) if torch.is_tensor(split_sizes) else -1,
        }
        supported = (
            int(getattr(self, "num_groups", -1)) == 32
            and torch.is_tensor(input_)
            and input_.dtype == torch.bfloat16
            and input_.device.type == "cuda"
            and torch.is_tensor(split_sizes)
            and split_sizes.dtype == torch.int64
            and split_sizes.device.type in {"cpu", "cuda"}
            and split_sizes.ndim == 1
            and int(split_sizes.numel()) == 32
        )
        if not supported:
            raise RuntimeError(
                "TE grouped-linear split cache expected the pinned H100 BF16/E32 "
                "CPU-or-CUDA-int64 "
                f"operation-fuser call; observed {observed!r}"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "TE grouped-linear split cache refuses CUDA graph capture of dynamic MoE"
            )

        cpu_splits, cache_hit = _cached_te_grouped_linear_cpu_splits(
            split_sizes,
            input_rows=int(input_.shape[0]),
            torch_module=torch,
        )
        counters["calls"] += 1
        counters["cache_hits" if cache_hit else "cache_misses"] += 1
        if not announced:
            print(
                "[study_te_split_cache] active=True te=2.14.1 h100=True bf16=True "
                f"groups=32 cuda_graph_impl={cuda_graph_impl}",
                flush=True,
            )
            announced = True

        patched_extra_inputs = [(cpu_splits,)]
        return original_fuser_forward(
            self,
            basic_op_ctxs,
            input_,
            basic_op_extra_inputs=patched_extra_inputs,
            prev_op_grad_output_quantizer=prev_op_grad_output_quantizer,
            next_op_input_quantizer=next_op_input_quantizer,
            basic_op_kwargs=basic_op_kwargs,
        )

    def _emit_summary() -> None:
        payload = {
            "calls": counters["calls"],
            "cache_hits": counters["cache_hits"],
            "cache_misses": counters["cache_misses"],
            "expected_cuda_dtoh_per_update": "num_moe_layers*gradient_accumulation_steps",
        }
        print(f"[study_te_split_cache] {json.dumps(payload, sort_keys=True)}", flush=True)

    _fuser_forward_with_cpu_split_cache._study_te_grouped_linear_cpu_split_cache = True  # type: ignore[attr-defined]
    _fuser_forward_with_cpu_split_cache._study_original = original_fuser_forward  # type: ignore[attr-defined]
    _fuser_forward_with_cpu_split_cache._study_counters = counters  # type: ignore[attr-defined]
    grouped_linear_cls.fuser_forward = _fuser_forward_with_cpu_split_cache
    atexit.register(_emit_summary)
    print(
        "[study_te_split_cache] installed TE 2.14.1 H100 BF16/E32 CPU split cache",
        flush=True,
    )
    return True


_QWEN_GLOBAL_AUX_BATCH_SOURCE_HASHES = {
    "router.py": "3f397084d1a7df2bc97d5740abee637f3bae96665c84e7063cc754c06510a893",
    "moe_utils.py": "629c48538f2d69a2e110ec5f5b5925d20ccf541a7e960adff43ebb61d4528713",
    "gpt_model.py": "6142aa14aac0b34926ac559d85bfc620c6df651063f0110d4694566f8a0ed231",
}


def _qwen_static_mbs1_enabled() -> bool:
    """Return whether the exact dropless MBS1 EP-capacity probe is active."""

    return str(os.environ.get("QWEN_DEVICE_RESIDENT_MBS1_STATIC", "")).strip() == "1"


def _qwen_global_aux_batch_model_errors(model_config: Any) -> list[str]:
    """Return exact-contract mismatches for the Qwen L33 global-aux batch path."""

    if model_config is None:
        return ["missing model config"]
    allow_fused_moe_act_recompute = (
        str(os.environ.get("PROOF_ENABLE_FUSED_TE_MOE_ACT_CHECKPOINT", "")).strip() == "1"
        and str(os.environ.get("PROOF_REQUIRE_TE_MOE_ACT_RECOMPUTE", "")).strip() == "1"
    )
    allow_attention_cuda_graph = (
        str(os.environ.get("PROOF_ENABLE_QWEN_FUSED_ATTN_GRAPH", "")).strip() == "1"
    )
    expected = {
        "num_layers": 33,
        "num_moe_experts": 128,
        "moe_layer_freq": 1,
        "moe_router_topk": 8,
        "moe_router_load_balancing_type": "global_aux_loss",
        "moe_aux_loss_coeff": 0.001,
        "moe_z_loss_coeff": 0.0,
        "moe_router_score_function": "softmax",
        "moe_router_dtype": "fp32",
        "moe_router_enable_expert_bias": False,
        "moe_expert_capacity_factor": None,
        "moe_pad_expert_input_to_capacity": False,
        "moe_token_dropping": False,
        "moe_router_fusion": True,
        "moe_token_dispatcher_type": "flex",
        "moe_flex_dispatcher_backend": "deepep",
        "moe_deepep_num_sms": 24,
        "overlap_moe_expert_parallel_comm": True,
        "tensor_model_parallel_size": 1,
        "pipeline_model_parallel_size": 1,
        "context_parallel_size": 1,
        "expert_model_parallel_size": 4,
        "expert_tensor_parallel_size": 1,
        "sequence_parallel": False,
        "mtp_num_layers": None,
        "recompute_granularity": (
            "selective" if allow_fused_moe_act_recompute else None
        ),
        "calculate_per_token_loss": False,
        "cuda_graph_impl": (
            "transformer_engine" if allow_attention_cuda_graph else "none"
        ),
        "transformer_impl": "transformer_engine",
        "use_transformer_engine_op_fuser": True,
        "bf16": True,
        "seq_length": 4096,
    }
    errors = []
    for name, expected_value in expected.items():
        observed = getattr(model_config, name, None)
        if observed != expected_value:
            errors.append(f"model.{name}={observed!r}, expected {expected_value!r}")
    if allow_fused_moe_act_recompute:
        # The fused checkpoint wrapper recomputes only the TE expert activation;
        # it does not rerun router/global-aux collection.  Keep the exception
        # fail-closed to the exact baseline attention plus MoE-activation list.
        expected_modules = ["core_attn", "moe_act"]
        observed_modules = getattr(model_config, "recompute_modules", None)
        if observed_modules != expected_modules:
            errors.append(
                f"model.recompute_modules={observed_modules!r}, expected {expected_modules!r}"
            )
    return errors


def _qwen_global_aux_batch_config_errors(config: Any) -> list[str]:
    """Return full recipe mismatches that would change the batching proof."""

    if config is None:
        return ["missing recipe config"]
    errors = _qwen_global_aux_batch_model_errors(getattr(config, "model", None))
    if str(os.environ.get("PROOF_ENABLE_QWEN_FUSED_ATTN_GRAPH", "")).strip() == "1":
        observed_scope = getattr(getattr(config, "model", None), "cuda_graph_scope", None)
        if observed_scope not in ("attn", ["attn"], ("attn",)):
            errors.append(
                f"model.cuda_graph_scope={observed_scope!r}, expected attention-only scope"
            )
    expected_paths = {
        "train.micro_batch_size": 1 if _qwen_static_mbs1_enabled() else 2,
        "train.global_batch_size": 64,
        "dataset.seq_length": 4096,
        "mixed_precision": "bf16_mixed",
    }
    for path, expected_value in expected_paths.items():
        owner = config
        for component in path.split("."):
            owner = getattr(owner, component, None)
            if owner is None:
                break
        if owner != expected_value:
            errors.append(f"{path}={owner!r}, expected {expected_value!r}")
    return errors


def _make_qwen_deferred_global_aux_autograd(
    torch_module: Any, loss_scale_provider: Any
) -> Any:
    """Build the layer-local deferred aux node used by fine-grained backward."""

    class _DeferredGlobalAux(torch_module.autograd.Function):
        @staticmethod
        def forward(ctx: Any, probs: Any, scores: Any, gradient_state: Any) -> Any:
            ctx.gradient_state = gradient_state
            ctx.scores_shape = tuple(scores.shape)
            return probs

        @staticmethod
        def backward(ctx: Any, grad_probs: Any) -> tuple[Any, Any, None]:
            state = ctx.gradient_state
            if not bool(state.get("ready", False)):
                raise RuntimeError(
                    "Qwen deferred global-aux backward ran before count-batch postprocess"
                )
            counts = state["averaged_tokens_per_expert"]
            loss_scale = loss_scale_provider.main_loss_backward_scale
            if loss_scale is None:
                loss_scale = torch_module.tensor(1.0, device=counts.device)
                loss_scale_provider.main_loss_backward_scale = loss_scale
            grad_scores = (
                counts.reshape(1, -1).expand(ctx.scores_shape)
                * state["aux_gradient_factor"]
                * loss_scale
            )
            return grad_probs, grad_scores, None

    return _DeferredGlobalAux


def _compute_qwen_global_aux_loss_batch(
    entries: list[dict[str, Any]],
    *,
    expected_layers: int,
    torch_module: Any,
    all_reduce: Any,
    switch_load_balancing_loss_func: Any,
    metrics_tracker: Any,
) -> Any:
    """Reduce all layer token counts once and reproduce each original aux loss.

    Token counts are nondifferentiable.  Stacking their elementwise SUM reductions
    changes only collective granularity; each layer still uses its own current
    microbatch count, running global-batch prefix, router probabilities, coefficient,
    and logging slot.
    """

    if len(entries) != expected_layers:
        raise RuntimeError(
            "Qwen global-aux batch expected exactly "
            f"{expected_layers} MoE layers, observed {len(entries)}"
        )
    layer_numbers = [int(entry["router"].layer_number) for entry in entries]
    expected_numbers = list(range(1, expected_layers + 1))
    if layer_numbers != expected_numbers:
        raise RuntimeError(
            "Qwen global-aux batch requires ordered layer numbers "
            f"{expected_numbers!r}; observed {layer_numbers!r}"
        )

    reduce_group = entries[0]["reduce_group"]
    if any(entry["reduce_group"] is not reduce_group for entry in entries[1:]):
        raise RuntimeError("Qwen global-aux batch observed mixed reduction groups")
    if int(reduce_group.size()) != 4:
        raise RuntimeError(
            "Qwen global-aux batch requires a four-rank TPxDPxCP group; "
            f"observed {int(reduce_group.size())}"
        )

    global_counts = torch_module.stack(
        [entry["local_tokens_per_expert"] for entry in entries], dim=0
    ).contiguous()
    all_reduce(global_counts, group=reduce_group)

    aux_losses = []
    for index, entry in enumerate(entries):
        router = entry["router"]
        config = router.config
        tokens_per_expert = global_counts[index]
        router.global_tokens_per_expert.add_(tokens_per_expert)
        router.ga_steps.add_(1)
        averaged_tokens_per_expert = router.global_tokens_per_expert / router.ga_steps
        aux_loss_coeff = router.get_aux_loss_coeff("global_aux_loss")
        gradient_state = entry["gradient_state"]
        gradient_state["averaged_tokens_per_expert"] = averaged_tokens_per_expert.detach()
        gradient_state["aux_gradient_factor"] = (
            config.num_moe_experts
            * aux_loss_coeff
            / (router.topk * entry["total_num_tokens"] * entry["total_num_tokens"])
        )
        gradient_state["ready"] = True
        with torch_module.no_grad():
            aux_loss = switch_load_balancing_loss_func(
                probs=entry["scores_for_aux_loss"].detach(),
                tokens_per_expert=averaged_tokens_per_expert,
                total_num_tokens=entry["total_num_tokens"],
                topk=router.topk,
                num_experts=config.num_moe_experts,
                moe_aux_loss_coeff=aux_loss_coeff,
                fused=config.moe_router_fusion,
            )
        metrics_tracker.record(
            "global_load_balancing_loss",
            aux_loss / aux_loss_coeff,
            router.layer_number,
            config.num_layers,
            reduce_group=reduce_group,
            needs_dp_avg=False,
        )
        aux_losses.append(aux_loss)

    return aux_losses


def install_qwen_global_aux_loss_batch_patch(config: Any = None) -> bool:
    """Batch Qwen L33 global-aux token-count reductions across its 33 layers.

    The pinned implementation reduces one nondifferentiable E128 count vector
    for every layer and microbatch: 33 layers x GA8 = 264 collectives/update.
    This opt-in patch queues those vectors until the same microbatch's GPT
    postprocess, performs one [33, 128] SUM reduction, reconstructs every
    layer's original running-prefix global auxiliary loss, and attaches all 33
    layer's detached logging scalar and fills a deferred gradient node already
    attached to that layer's router output.  This keeps MCore's layerwise
    backward ownership and unchanged loss scale while reducing count
    collectives to eight/update.
    """

    if str(os.environ.get("PROOF_ENABLE_QWEN_GLOBAL_AUX_BATCH", "")).strip() != "1":
        return False

    try:
        import atexit
        import hashlib
        import inspect
        import json
        from pathlib import Path

        import torch

        from megatron.core.models.gpt import gpt_model
        from megatron.core.transformer.moe import moe_utils as moe_utils_module
        from megatron.core.transformer.moe import router as router_module
        from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
        from megatron.core.transformer.moe.moe_utils import (
            MoEAuxLossAutoScaler,
            switch_load_balancing_loss_func,
        )
    except Exception as exc:  # pragma: no cover - depends on the cluster runtime.
        raise RuntimeError(
            "PROOF_ENABLE_QWEN_GLOBAL_AUX_BATCH=1 could not import the pinned MCore "
            f"global-aux runtime: {exc}"
        ) from exc

    errors = _qwen_global_aux_batch_config_errors(config)
    if errors:
        raise RuntimeError(
            "Qwen global-aux batch config guard failed: " + "; ".join(errors)
        )
    if str(os.environ.get("NVTE_EXT_MARGIN_SM", "")).strip() != "24":
        raise RuntimeError(
            "Qwen global-aux batch campaign requires NVTE_EXT_MARGIN_SM=24"
        )
    if not torch.cuda.is_available() or int(torch.cuda.device_count()) < 1:
        raise RuntimeError("Qwen global-aux batch requires an available H100 GPU")
    visible_devices = [
        str(torch.cuda.get_device_name(index))
        for index in range(int(torch.cuda.device_count()))
    ]
    if any("H100" not in name for name in visible_devices):
        raise RuntimeError(
            "Qwen global-aux batch is H100-only; observed visible devices "
            f"{visible_devices!r}"
        )

    source_modules = {
        "router.py": router_module,
        "moe_utils.py": moe_utils_module,
        "gpt_model.py": gpt_model,
    }
    for name, module in source_modules.items():
        source_path = Path(str(getattr(module, "__file__", ""))).resolve()
        if not source_path.is_file():
            raise RuntimeError(f"Qwen global-aux batch could not resolve {name} source")
        observed_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
        expected_hash = _QWEN_GLOBAL_AUX_BATCH_SOURCE_HASHES[name]
        if observed_hash != expected_hash:
            raise RuntimeError(
                f"Qwen global-aux batch {name} source guard failed: "
                f"observed sha256={observed_hash}, expected {expected_hash}"
            )

    router_current = router_module.TopKRouter._apply_global_aux_loss
    postprocess_current = gpt_model.GPTModel._postprocess
    router_patched = getattr(router_current, "_study_qwen_global_aux_batch", False)
    postprocess_patched = getattr(postprocess_current, "_study_qwen_global_aux_batch", False)
    if router_patched or postprocess_patched:
        if router_patched and postprocess_patched:
            return True
        raise RuntimeError("Qwen global-aux batch found a partially installed runtime patch")

    if str(getattr(router_current, "__module__", "")) != router_module.__name__:
        raise RuntimeError("Qwen global-aux batch refuses an already-wrapped router method")
    if str(getattr(postprocess_current, "__module__", "")) != gpt_model.__name__:
        raise RuntimeError("Qwen global-aux batch refuses an already-wrapped GPT postprocess")
    expected_router_parameters = (
        "self",
        "probs",
        "scores_for_aux_loss",
        "routing_map",
        "with_padding_mask",
    )
    if tuple(inspect.signature(router_current).parameters) != expected_router_parameters:
        raise RuntimeError(
            "Qwen global-aux batch router signature guard failed: observed "
            f"{tuple(inspect.signature(router_current).parameters)!r}"
        )

    original_router_apply = router_current
    original_postprocess = postprocess_current
    pending: list[dict[str, Any]] = []
    counters = {"microbatches": 0, "layers": 0, "count_allreduces": 0}
    announced = False
    tokens_per_rank = 4096 if _qwen_static_mbs1_enabled() else 8192
    gradient_accumulation_steps = 16 if _qwen_static_mbs1_enabled() else 8
    deferred_global_aux = _make_qwen_deferred_global_aux_autograd(
        torch, MoEAuxLossAutoScaler
    )

    def _apply_global_aux_loss_batched(
        self: Any,
        probs: Any,
        scores_for_aux_loss: Any,
        routing_map: Any,
        with_padding_mask: bool = False,
    ) -> Any:
        if with_padding_mask:
            raise RuntimeError("Qwen global-aux batch does not support padded-token batches")
        router_errors = _qwen_global_aux_batch_model_errors(getattr(self, "config", None))
        if router_errors:
            raise RuntimeError(
                "Qwen global-aux batch router guard failed: " + "; ".join(router_errors)
            )
        if len(pending) >= 33:
            raise RuntimeError(
                "Qwen global-aux batch crossed a microbatch boundary without postprocessing"
            )
        if not torch.is_tensor(scores_for_aux_loss) or not torch.is_tensor(routing_map):
            raise RuntimeError("Qwen global-aux batch expected tensor router inputs")
        if scores_for_aux_loss.device.type != "cuda" or scores_for_aux_loss.dtype != torch.float32:
            raise RuntimeError(
                "Qwen global-aux batch requires CUDA FP32 auxiliary scores; observed "
                f"device={scores_for_aux_loss.device}, dtype={scores_for_aux_loss.dtype}"
            )
        if routing_map.device.type != "cuda" or routing_map.dtype != torch.bool:
            raise RuntimeError(
                "Qwen global-aux batch requires a CUDA bool routing map; observed "
                f"device={routing_map.device}, dtype={routing_map.dtype}"
            )
        expected_shape = (tokens_per_rank, 128)
        if (
            tuple(scores_for_aux_loss.shape) != expected_shape
            or tuple(routing_map.shape) != expected_shape
        ):
            raise RuntimeError(
                "Qwen global-aux batch requires the guarded MBS x S4096 x E128 router shapes; "
                f"observed scores={tuple(scores_for_aux_loss.shape)}, "
                f"routing_map={tuple(routing_map.shape)}"
            )
        reduce_group = self.tp_dp_cp_group
        if reduce_group is None or int(reduce_group.size()) != 4:
            raise RuntimeError("Qwen global-aux batch requires a four-rank TPxDPxCP group")
        local_tokens_per_expert = routing_map.sum(dim=0)
        if local_tokens_per_expert.dtype != torch.int64 or tuple(
            local_tokens_per_expert.shape
        ) != (128,):
            raise RuntimeError("Qwen global-aux batch produced unexpected local expert counts")
        gradient_state = {"ready": False}
        pending.append(
            {
                "router": self,
                "scores_for_aux_loss": scores_for_aux_loss,
                "local_tokens_per_expert": local_tokens_per_expert,
                "total_num_tokens": tokens_per_rank * 4,
                "reduce_group": reduce_group,
                "gradient_state": gradient_state,
            }
        )
        return deferred_global_aux.apply(probs, scores_for_aux_loss, gradient_state)

    def _postprocess_with_global_aux_batch(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal announced
        output = original_postprocess(self, *args, **kwargs)
        if not pending:
            return output
        if not self.training or not torch.is_grad_enabled():
            raise RuntimeError("Qwen global-aux batch queued losses outside a training graph")
        if not torch.is_tensor(output):
            raise RuntimeError(
                "Qwen global-aux batch requires a tensor GPT postprocess output; "
                f"observed {type(output).__name__}"
            )
        entries = list(pending)
        pending.clear()
        _compute_qwen_global_aux_loss_batch(
            entries,
            expected_layers=33,
            torch_module=torch,
            all_reduce=torch.distributed.all_reduce,
            switch_load_balancing_loss_func=switch_load_balancing_loss_func,
            metrics_tracker=get_moe_metrics_tracker(),
        )
        counters["microbatches"] += 1
        counters["layers"] += len(entries)
        counters["count_allreduces"] += 1
        if not announced:
            print(
                "[study_qwen_aux_batch] active=True layers=33 experts=128 "
                f"ga={gradient_accumulation_steps} "
                f"count_allreduces_per_update={gradient_accumulation_steps} "
                "objective=prefix_global_aux_loss",
                flush=True,
            )
            announced = True
        return output

    def _emit_summary() -> None:
        payload = {
            **counters,
            "expected_baseline_count_allreduces_per_update": 33
            * gradient_accumulation_steps,
            "expected_batched_count_allreduces_per_update": gradient_accumulation_steps,
        }
        print(f"[study_qwen_aux_batch] {json.dumps(payload, sort_keys=True)}", flush=True)

    _apply_global_aux_loss_batched._study_qwen_global_aux_batch = True  # type: ignore[attr-defined]
    _apply_global_aux_loss_batched._study_original = (  # type: ignore[attr-defined]
        original_router_apply
    )
    _postprocess_with_global_aux_batch._study_qwen_global_aux_batch = (  # type: ignore[attr-defined]
        True
    )
    _postprocess_with_global_aux_batch._study_original = (  # type: ignore[attr-defined]
        original_postprocess
    )
    router_module.TopKRouter._apply_global_aux_loss = _apply_global_aux_loss_batched
    gpt_model.GPTModel._postprocess = _postprocess_with_global_aux_batch
    atexit.register(_emit_summary)
    print(
        "[study_qwen_aux_batch] installed exact Qwen L33 global-aux collective batch",
        flush=True,
    )
    return True
