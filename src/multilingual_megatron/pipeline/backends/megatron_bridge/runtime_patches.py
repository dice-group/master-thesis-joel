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


def install_te_grouped_mlp_inspector() -> bool:
    """Install an opt-in model-construction inspector for TEGroupedMLP modules."""

    if str(os.environ.get("PROOF_INSPECT_TE_GROUPED_MLP", "")).strip() != "1":
        return False

    try:
        import importlib.metadata as importlib_metadata

        from megatron.bridge.models.gpt_provider import GPTModelProvider
    except Exception as exc:  # pragma: no cover - depends on Bridge runtime.
        print(f"[study_te_grouped_mlp] could not install inspector: {exc}", flush=True)
        return False

    current = GPTModelProvider.provide
    if getattr(current, "_study_te_grouped_mlp_inspector", False):
        return True

    require_fused = str(os.environ.get("PROOF_REQUIRE_TE_GROUPED_MLP_FUSED", "")).strip() == "1"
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
        for name, module in model.named_modules():
            if module.__class__.__name__ != "TEGroupedMLP":
                continue
            grouped_mlp_count += 1
            fused_attr = getattr(module, "_with_fused_impl", "<absent>")
            fused_forward = hasattr(module, "_fused_forward")
            if fused_attr == "<absent>":
                fused_attr_absent_count += 1
            if fused_attr is True:
                fused_true_count += 1
            print(
                "[study_te_grouped_mlp] "
                f"module={name} class={module.__class__.__name__} "
                f"with_fused_impl={fused_attr} has_fused_forward={fused_forward} "
                f"linear_fc1={module.linear_fc1.__class__.__name__} "
                f"linear_fc2={module.linear_fc2.__class__.__name__} "
                f"activation={getattr(getattr(module, 'activation_func', None), '__class__', type(None)).__name__}",
                flush=True,
            )

        print(
            "[study_te_grouped_mlp] "
            f"summary count={grouped_mlp_count} fused_true={fused_true_count} "
            f"fused_attr_absent={fused_attr_absent_count}",
            flush=True,
        )
        if require_fused and (grouped_mlp_count == 0 or fused_true_count != grouped_mlp_count):
            raise RuntimeError(
                "PROOF_REQUIRE_TE_GROUPED_MLP_FUSED=1 but not all TEGroupedMLP modules "
                "reported _with_fused_impl=True."
            )
        return model

    _provide_with_inspection._study_te_grouped_mlp_inspector = True  # type: ignore[attr-defined]
    _provide_with_inspection._study_original = original_provide  # type: ignore[attr-defined]
    GPTModelProvider.provide = _provide_with_inspection
    print("[study_te_grouped_mlp] installed TEGroupedMLP inspector", flush=True)
    return True
