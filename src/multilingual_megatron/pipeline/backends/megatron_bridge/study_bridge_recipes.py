#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Study-local Megatron Bridge pretraining recipes.

These recipes intentionally avoid AutoBridge and checkpoint conversion imports.
They are for from-scratch architecture smoke tests driven by the orchestration
repo while keeping the reusable Bridge fork import-light.
"""

from __future__ import annotations

import copy
import importlib.util
import inspect
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

from .megatron_training_import_shim import (
    install_bridge_mamba_model_import_shim,
    install_bridge_mimo_model_import_shim,
    install_bridge_packed_sequence_specs_import_shim,
    install_bridge_pretraining_dataset_import_shims,
    install_megatron_training_config_import_shim,
    install_mcore_cuda_graphs_import_shim,
)

install_megatron_training_config_import_shim()
install_bridge_packed_sequence_specs_import_shim()
install_bridge_pretraining_dataset_import_shims()
install_bridge_mamba_model_import_shim()
install_bridge_mimo_model_import_shim()
install_mcore_cuda_graphs_import_shim()

import torch
import torch.nn.functional as F
from megatron.core.activations import squared_relu
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.models.backends import LocalSpecProvider
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec, get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec_for_backend
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer.attention import SelfAttentionSubmodules
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.multi_latent_attention import (
    MLASelfAttention,
    MLASelfAttentionSubmodules,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.torch_norm import WrappedTorchNorm
from megatron.core.transformer.transformer_layer import (
    TransformerLayer,
    TransformerLayerSubmodules,
)

from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.models.mla_provider import MLAModelProvider
from megatron.bridge.models import gpt_provider as bridge_gpt_provider
from megatron.bridge.recipes.gpt.vanilla_gpt import vanilla_gpt_pretrain_config
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.mixed_precision import MixedPrecisionConfig

from .scaling_registry import (
    ARCHITECTURE_FAMILIES,
    SCALE_SPECS,
    recipe_name as _scaling_recipe_name,
    scale_spec as _scaling_scale_spec,
)


FAIR_TIER_SPECS = {
    "t1": {
        "target_total_params": 100_000_000,
        "num_layers": 4,
        "hidden_size": 384,
        "ffn_hidden_size": 1024,
        "num_attention_heads": 6,
        "num_query_groups": 3,
        "mamba_num_groups": 4,
        "qwen_moe_experts": 8,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "mla_experts": 8,
        "kimi_topk": 4,
        "deepseek_topk": 2,
    },
    "t2": {
        "target_total_params": 300_000_000,
        "num_layers": 8,
        "hidden_size": 512,
        "ffn_hidden_size": 1536,
        "num_attention_heads": 8,
        "num_query_groups": 4,
        "mamba_num_groups": 4,
        "qwen_moe_experts": 12,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "mla_experts": 16,
        "kimi_topk": 8,
        "deepseek_topk": 2,
    },
    "t15": {
        "target_active_params": 600_000_000,
        "num_layers": 28,
        "hidden_size": 1024,
        "ffn_hidden_size": 4096,
        "num_attention_heads": 16,
        "num_query_groups": 8,
        "mamba_num_groups": 8,
        "qwen_moe_experts": 12,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "mla_experts": 12,
        "kimi_topk": 4,
        "deepseek_topk": 2,
    },
    "t3": {
        "target_total_params": 1_000_000_000,
        "num_layers": 12,
        "hidden_size": 768,
        "ffn_hidden_size": 2048,
        "num_attention_heads": 12,
        "num_query_groups": 4,
        "mamba_num_groups": 8,
        "qwen_moe_experts": 16,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "mla_experts": 16,
        "kimi_topk": 8,
        "deepseek_topk": 2,
    },
}


FAIR_TIER_ARCH_SPECS = {
    # Total-trainable-parameter targets are approximate because the model
    # families have different attention, routing, MTP, and embedding semantics.
    # The fair tiers intentionally prefer matching total trainable parameters
    # over preserving every native-family dimension.
    "t1": {
        "dense": {"num_layers": 6, "hidden_size": 512, "ffn_hidden_size": 2560, "num_attention_heads": 8},
        "generic_moe": {
            "num_layers": 6,
            "hidden_size": 512,
            "ffn_hidden_size": 1280,
            "num_attention_heads": 8,
            "generic_moe_experts": 2,
        },
        "qwen3_dense": {
            "num_layers": 8,
            "hidden_size": 512,
            "ffn_hidden_size": 1280,
            "num_attention_heads": 8,
            "num_query_groups": 4,
        },
        "glm_dense": {
            "num_layers": 8,
            "hidden_size": 512,
            "ffn_hidden_size": 1536,
            "num_attention_heads": 8,
            "num_query_groups": 4,
        },
        "qwen3_moe": {
            "num_layers": 4,
            "hidden_size": 512,
            "ffn_hidden_size": 512,
            "num_attention_heads": 8,
            "num_query_groups": 4,
            "qwen_moe_experts": 6,
        },
        "gemma3": {
            "num_layers": 4,
            "hidden_size": 512,
            "ffn_hidden_size": 1280,
            "num_attention_heads": 8,
            "num_query_groups": 4,
            "gemma_ffn_multiplier": 2,
        },
        "nemotron_hybrid": {
            "num_layers": 8,
            "hidden_size": 512,
            "ffn_hidden_size": 1536,
            "num_attention_heads": 8,
            "num_query_groups": 4,
            "mamba_num_groups": 4,
        },
        "mla_moe": {
            "num_layers": 4,
            "hidden_size": 384,
            "ffn_hidden_size": 1024,
            "num_attention_heads": 6,
            "mla_experts": 8,
            "kimi_topk": 4,
            "deepseek_topk": 2,
        },
    },
    "t2": {
        "dense": {"num_layers": 8, "hidden_size": 1280, "ffn_hidden_size": 2560, "num_attention_heads": 10},
        "generic_moe": {
            "num_layers": 4,
            "hidden_size": 1280,
            "ffn_hidden_size": 1280,
            "num_attention_heads": 10,
            "generic_moe_experts": 6,
        },
        "qwen3_dense": {
            "num_layers": 20,
            "hidden_size": 896,
            "ffn_hidden_size": 2176,
            "num_attention_heads": 14,
            "num_query_groups": 7,
        },
        "glm_dense": {
            "num_layers": 16,
            "hidden_size": 768,
            "ffn_hidden_size": 2048,
            "num_attention_heads": 12,
            "num_query_groups": 6,
        },
        "qwen3_moe": {
            "num_layers": 4,
            "hidden_size": 896,
            "ffn_hidden_size": 896,
            "num_attention_heads": 14,
            "num_query_groups": 7,
            "qwen_moe_experts": 16,
        },
        "gemma3": {
            "num_layers": 12,
            "hidden_size": 896,
            "ffn_hidden_size": 2048,
            "num_attention_heads": 14,
            "num_query_groups": 7,
            "gemma_ffn_multiplier": 2,
        },
        "nemotron_hybrid": {
            "num_layers": 16,
            "hidden_size": 1024,
            "ffn_hidden_size": 3072,
            "num_attention_heads": 16,
            "num_query_groups": 8,
            "mamba_num_groups": 8,
        },
        "mla_moe": {
            "num_layers": 8,
            "hidden_size": 512,
            "ffn_hidden_size": 1536,
            "num_attention_heads": 8,
            "mla_experts": 12,
            "kimi_topk": 4,
            "deepseek_topk": 2,
        },
    },
    "t15": {
        "dense": {"num_layers": 36, "hidden_size": 1024, "ffn_hidden_size": 4096, "num_attention_heads": 16},
        "generic_moe": {
            "num_layers": 36,
            "hidden_size": 1024,
            "ffn_hidden_size": 4096,
            "num_attention_heads": 16,
            "generic_moe_experts": 8,
        },
        "qwen3_dense": {
            "num_layers": 38,
            "hidden_size": 1024,
            "ffn_hidden_size": 3072,
            "num_attention_heads": 16,
            "num_query_groups": 8,
        },
        "glm_dense": {
            "num_layers": 32,
            "hidden_size": 1024,
            "ffn_hidden_size": 3072,
            "num_attention_heads": 16,
            "num_query_groups": 8,
        },
        "qwen3_moe_small": {
            "num_layers": 28,
            "hidden_size": 1024,
            "ffn_hidden_size": 2048,
            "num_attention_heads": 16,
            "num_query_groups": 8,
            "qwen_moe_experts": 12,
        },
        "qwen3_moe_large": {
            "num_layers": 14,
            "hidden_size": 1024,
            "ffn_hidden_size": 2048,
            "num_attention_heads": 16,
            "num_query_groups": 8,
            "qwen_moe_experts": 16,
        },
        "gemma3": {
            "num_layers": 42,
            "hidden_size": 1024,
            "ffn_hidden_size": 2048,
            "num_attention_heads": 16,
            "num_query_groups": 8,
            "gemma_ffn_multiplier": 2,
        },
        "nemotron_hybrid": {
            "num_layers": 40,
            "hidden_size": 1024,
            "ffn_hidden_size": 4096,
            "num_attention_heads": 16,
            "num_query_groups": 8,
            "mamba_num_groups": 8,
        },
        "mla_moe": {
            "num_layers": 28,
            "hidden_size": 1024,
            "ffn_hidden_size": 2048,
            "num_attention_heads": 16,
            "mla_experts": 12,
            "kimi_topk": 4,
            "deepseek_topk": 2,
            "mla_moe_ffn_hidden_size": 768,
            "mla_shared_expert_intermediate_size": 1024,
        },
    },
    "t3": {
        "dense": {"num_layers": 16, "hidden_size": 1536, "ffn_hidden_size": 12288, "num_attention_heads": 24},
        "generic_moe": {
            "num_layers": 28,
            "hidden_size": 896,
            "ffn_hidden_size": 1280,
            "num_attention_heads": 14,
            "generic_moe_experts": 12,
        },
        "qwen3_dense": {
            "num_layers": 12,
            "hidden_size": 1536,
            "ffn_hidden_size": 12288,
            "num_attention_heads": 24,
            "num_query_groups": 12,
        },
        "glm_dense": {
            "num_layers": 24,
            "hidden_size": 1536,
            "ffn_hidden_size": 4096,
            "num_attention_heads": 24,
            "num_query_groups": 12,
        },
        "qwen3_moe": {
            "num_layers": 4,
            "hidden_size": 1280,
            "ffn_hidden_size": 3200,
            "num_attention_heads": 20,
            "num_query_groups": 10,
            "qwen_moe_experts": 16,
        },
        "gemma3": {
            "num_layers": 10,
            "hidden_size": 1536,
            "ffn_hidden_size": 8192,
            "num_attention_heads": 24,
            "num_query_groups": 12,
            "gemma_ffn_multiplier": 2,
        },
        "nemotron_hybrid": {
            "num_layers": 24,
            "hidden_size": 1536,
            "ffn_hidden_size": 6144,
            "num_attention_heads": 24,
            "num_query_groups": 12,
            "mamba_num_groups": 8,
        },
        "mla_moe": {
            "num_layers": 12,
            "hidden_size": 768,
            "ffn_hidden_size": 2048,
            "num_attention_heads": 12,
            "mla_experts": 16,
            "kimi_topk": 8,
            "deepseek_topk": 2,
        },
    },
}


@lru_cache(maxsize=1)
def _gemma3_provider_module():
    import megatron.bridge

    module_name = "_study_bridge_gemma3_provider"
    if module_name in sys.modules:
        return sys.modules[module_name]
    module_path = Path(megatron.bridge.__file__).resolve().parent / "models" / "gemma" / "gemma3_provider.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Gemma3 provider module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _finish_qwen_tokenized_local_config(cfg: ConfigContainer) -> ConfigContainer:
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.tokenizer_model = "Qwen/Qwen3-0.6B"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.dataset.seq_length = cfg.model.seq_length
    cfg.mixed_precision = None
    cfg.model.bf16 = False
    cfg.optimizer.bf16 = False
    cfg.optimizer.use_distributed_optimizer = False
    cfg.ddp.use_distributed_optimizer = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.overlap_param_gather = False
    cfg.model.params_dtype = torch.float32
    cfg.optimizer.params_dtype = torch.float32
    return cfg


def _kv_channels(spec: dict[str, int]) -> int:
    return int(spec["hidden_size"]) // int(spec["num_attention_heads"])


def _generic_dense_gpt_config(spec: dict[str, int]) -> ConfigContainer:
    cfg = vanilla_gpt_pretrain_config()
    cfg.model = GPTModelProvider(
        num_layers=spec["num_layers"],
        hidden_size=spec["hidden_size"],
        ffn_hidden_size=spec["ffn_hidden_size"],
        num_attention_heads=spec["num_attention_heads"],
        num_query_groups=spec["num_attention_heads"],
        kv_channels=_kv_channels(spec),
        vocab_size=151936,
        seq_length=4096,
        position_embedding_type="rope",
        rotary_base=10000,
        normalization="LayerNorm",
        activation_func=F.gelu,
        gated_linear_unit=False,
        add_bias_linear=True,
        add_qkv_bias=True,
        qk_layernorm=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        share_embeddings_and_output_weights=True,
        should_pad_vocab=True,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        sequence_parallel=False,
        init_method_std=0.02,
        transformer_impl="local",
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=False,
    )
    return _finish_qwen_tokenized_local_config(cfg)


def _generic_moe_gpt_config(spec: dict[str, int]) -> ConfigContainer:
    cfg = _generic_dense_gpt_config(spec)
    cfg.model.add_bias_linear = False
    cfg.model.num_moe_experts = spec.get(
        "generic_moe_experts",
        4 if spec["hidden_size"] <= 384 else 8,
    )
    cfg.model.moe_ffn_hidden_size = spec.get("generic_moe_ffn_hidden_size", spec["ffn_hidden_size"])
    cfg.model.moe_layer_freq = 1
    cfg.model.moe_router_topk = 1
    cfg.model.moe_router_pre_softmax = True
    cfg.model.moe_router_load_balancing_type = "aux_loss"
    cfg.model.moe_aux_loss_coeff = 1e-3
    cfg.model.moe_token_dispatcher_type = "allgather"
    cfg.model.moe_router_dtype = "fp32"
    cfg.model.moe_grouped_gemm = False
    cfg.model.moe_permute_fusion = False
    cfg.model.moe_router_force_load_balancing = False
    return cfg


def _qwen3_dense_config(spec: dict[str, int]) -> ConfigContainer:
    cfg = vanilla_gpt_pretrain_config()
    cfg.model = GPTModelProvider(
        num_layers=spec["num_layers"],
        hidden_size=spec["hidden_size"],
        ffn_hidden_size=spec["ffn_hidden_size"],
        num_attention_heads=spec["num_attention_heads"],
        num_query_groups=spec["num_query_groups"],
        kv_channels=_kv_channels(spec),
        vocab_size=151936,
        seq_length=4096,
        position_embedding_type="rope",
        rotary_base=1000000,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=False,
        qk_layernorm=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        share_embeddings_and_output_weights=True,
        should_pad_vocab=True,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        sequence_parallel=False,
        init_method_std=0.02,
        transformer_impl="local",
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=False,
    )
    return _finish_qwen_tokenized_local_config(cfg)


def _glm_dense_config(spec: dict[str, int]) -> ConfigContainer:
    cfg = vanilla_gpt_pretrain_config()
    cfg.model = GPTModelProvider(
        num_layers=spec["num_layers"],
        hidden_size=spec["hidden_size"],
        ffn_hidden_size=spec["ffn_hidden_size"],
        num_attention_heads=spec["num_attention_heads"],
        num_query_groups=spec["num_query_groups"],
        kv_channels=_kv_channels(spec),
        vocab_size=151552,
        seq_length=4096,
        position_embedding_type="rope",
        rotary_base=10000,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=False,
        qk_layernorm=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        share_embeddings_and_output_weights=False,
        should_pad_vocab=True,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        sequence_parallel=False,
        init_method_std=0.02,
        transformer_impl="local",
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=False,
    )
    return _finish_qwen_tokenized_local_config(cfg)


def _qwen3_moe_fair_config(spec: dict[str, int], *, topk_key: str) -> ConfigContainer:
    return _qwen3_moe_proxy_config(
        num_layers=spec["num_layers"],
        hidden_size=spec["hidden_size"],
        ffn_hidden_size=spec.get("qwen_moe_ffn_hidden_size", spec["ffn_hidden_size"]),
        num_attention_heads=spec["num_attention_heads"],
        num_query_groups=spec["num_query_groups"],
        num_moe_experts=spec["qwen_moe_experts"],
        moe_router_topk=spec[topk_key],
    )


def _gemma3_fair_config(spec: dict[str, int]) -> ConfigContainer:
    gemma3 = _gemma3_provider_module()
    cfg = vanilla_gpt_pretrain_config()
    cfg.model = gemma3.Gemma3ModelProvider1B(
        num_layers=spec["num_layers"],
        hidden_size=spec["hidden_size"],
        num_attention_heads=spec["num_attention_heads"],
        num_query_groups=max(1, spec["num_query_groups"]),
        kv_channels=_kv_channels(spec),
        ffn_hidden_size=spec["ffn_hidden_size"] * spec.get("gemma_ffn_multiplier", 2),
        vocab_size=151936,
        seq_length=4096,
        window_size=512,
        softmax_scale=1.0 / math.sqrt(_kv_channels(spec)),
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        sequence_parallel=False,
        transformer_impl="local",
        transformer_layer_spec=_local_gemma3_layer_spec,
        layernorm_zero_centered_gamma=False,
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=False,
    )
    return _finish_qwen_tokenized_local_config(cfg)


def _mamba_pattern(num_layers: int) -> str:
    return "M*" * (num_layers // 2) if num_layers % 2 == 0 else ("M*" * (num_layers // 2)) + "M"


def _nemotron_hybrid_fair_config(spec: dict[str, int]) -> ConfigContainer:
    from megatron.bridge.models.mamba.mamba_provider import MambaModelProvider

    cfg = vanilla_gpt_pretrain_config()
    mamba_num_heads = max(1, spec["hidden_size"] // 64)
    cfg.model = MambaModelProvider(
        hybrid_layer_pattern=_mamba_pattern(spec["num_layers"]),
        num_layers=spec["num_layers"],
        hidden_size=spec["hidden_size"],
        mamba_num_heads=mamba_num_heads,
        mamba_head_dim=64,
        mamba_state_dim=64,
        mamba_num_groups=math.gcd(mamba_num_heads, spec["mamba_num_groups"]),
        kv_channels=_kv_channels(spec),
        ffn_hidden_size=spec["ffn_hidden_size"],
        num_attention_heads=spec["num_attention_heads"],
        num_query_groups=spec["num_query_groups"],
        vocab_size=151936,
        seq_length=4096,
        activation_func=squared_relu,
        normalization="RMSNorm",
        add_bias_linear=False,
        gated_linear_unit=False,
        position_embedding_type="none",
        share_embeddings_and_output_weights=True,
        make_vocab_size_divisible_by=128,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
        transformer_impl="local",
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=False,
        apply_rope_fusion=False,
        mamba_stack_spec=_local_mamba_hybrid_stack_spec,
    )
    return _finish_qwen_tokenized_local_config(cfg)


def _mla_moe_fair_config(
    spec: dict[str, int],
    *,
    kimi_style: bool,
    include_mtp: bool,
) -> ConfigContainer:
    bridge_gpt_provider.mtp_block_spec = _local_mtp_block_spec
    cfg = vanilla_gpt_pretrain_config()
    hidden_size = spec["hidden_size"]
    num_heads = spec["num_attention_heads"]
    kv_channels = _kv_channels(spec)
    qk_pos = max(16, kv_channels // 4)
    qk_nope = max(32, kv_channels - qk_pos)
    if (qk_nope + qk_pos) != kv_channels:
        qk_nope = kv_channels - qk_pos
    cfg.model = MLAModelProvider(
        num_layers=spec["num_layers"],
        hidden_size=hidden_size,
        ffn_hidden_size=spec["ffn_hidden_size"],
        num_attention_heads=num_heads,
        num_query_groups=num_heads,
        q_lora_rank=max(64, hidden_size // 4),
        kv_lora_rank=max(64, hidden_size // 4),
        qk_head_dim=qk_nope,
        qk_pos_emb_head_dim=qk_pos,
        v_head_dim=kv_channels,
        multi_latent_attention=True,
        vocab_size=151936,
        seq_length=4096,
        position_embedding_type="rope",
        rope_type="yarn",
        rotary_base=10000.0,
        rotary_scaling_factor=1,
        original_max_position_embeddings=4096,
        mscale=1.0,
        mscale_all_dim=1.0,
        rotary_percent=1.0,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=False,
        qk_layernorm=kimi_style,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        share_embeddings_and_output_weights=True,
        should_pad_vocab=True,
        num_moe_experts=spec["mla_experts"],
        moe_ffn_hidden_size=spec.get("mla_moe_ffn_hidden_size", max(256, spec["ffn_hidden_size"] // 4)),
        moe_shared_expert_intermediate_size=spec.get(
            "mla_shared_expert_intermediate_size",
            max(512, spec["ffn_hidden_size"] // 2),
        ),
        moe_layer_freq=[0] + [1] * (spec["num_layers"] - 1),
        moe_router_topk=spec["kimi_topk"] if kimi_style else spec["deepseek_topk"],
        moe_router_num_groups=1,
        moe_router_group_topk=1,
        moe_router_topk_scaling_factor=1.0,
        moe_router_pre_softmax=kimi_style,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_load_balancing_type="seq_aux_loss",
        moe_router_dtype="fp32",
        moe_aux_loss_coeff=1e-3,
        moe_grouped_gemm=False,
        moe_token_dispatcher_type="allgather",
        moe_permute_fusion=False,
        moe_shared_expert_overlap=False,
        moe_router_force_load_balancing=False,
        mtp_num_layers=1 if include_mtp else 0,
        mtp_loss_scaling_factor=0.1,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
        init_method_std=0.02,
        transformer_impl="local",
        transformer_layer_spec=_local_mla_layer_spec,
        attention_backend="unfused",
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=False,
        apply_rope_fusion=False,
    )
    return _finish_qwen_tokenized_local_config(cfg)


def _local_mamba_hybrid_stack_spec() -> ModuleSpec:
    from megatron.core.models.hybrid import hybrid_block
    from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
    from megatron.core.ssm import mamba_mixer as mamba_mixer_module
    from megatron.core.ssm.mamba_layer import MambaLayer, MambaLayerSubmodules
    from megatron.core.ssm.mamba_mixer import MambaMixer, MambaMixerSubmodules

    # HybridStack currently imports TENorm directly for the final norm. In this
    # local no-TE smoke environment we patch only the module global used by the
    # study proxy instead of changing Megatron Core.
    hybrid_block.TENorm = WrappedTorchNorm
    mixer_module = MambaMixer
    if not mamba_mixer_module.HAVE_MAMBA_SSM:
        allow_smoke_fallback = str(os.environ.get("PROOF_ALLOW_MAMBA_SMOKE_FALLBACK", "")).strip() == "1"
        if not allow_smoke_fallback:
            raise ImportError(
                "mamba-ssm is required for Nemotron hybrid recipes. Set "
                "PROOF_ALLOW_MAMBA_SMOKE_FALLBACK=1 only for pipeline smoke tests "
                "that intentionally use the lightweight surrogate mixer."
            )
        mixer_module = _SmokeMambaMixer
    return ModuleSpec(
        module=HybridStack,
        submodules=HybridStackSubmodules(
            mamba_layer=ModuleSpec(
                module=MambaLayer,
                submodules=MambaLayerSubmodules(
                    norm=WrappedTorchNorm,
                    mixer=ModuleSpec(
                        module=mixer_module,
                        submodules=MambaMixerSubmodules(
                            in_proj=ColumnParallelLinear,
                            out_proj=RowParallelLinear,
                        ),
                    ),
                    mamba_bda=get_bias_dropout_add,
                ),
            ),
            attention_layer=get_gpt_layer_local_spec(normalization="RMSNorm"),
        ),
    )


class _SmokeMambaMixer(MegatronModule):
    """Kernel-free Mamba mixer surrogate for smoke-testing hybrid wiring only."""

    def __init__(
        self,
        config,
        submodules: MambaMixerSubmodules,
        d_model,
        *args,
        pg_collection=None,
        **kwargs,
    ):
        super().__init__(config)
        if pg_collection is None:
            raise ValueError("pg_collection must be provided for _SmokeMambaMixer")
        self.config = config
        self.in_proj = build_module(
            submodules.in_proj,
            d_model,
            d_model * 2,
            config=config,
            init_method=config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="fc1",
            tp_group=pg_collection.tp,
        )
        self.out_proj = build_module(
            submodules.out_proj,
            d_model,
            d_model,
            config=config,
            init_method=config.output_layer_init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=False,
            tp_comm_buffer_name="fc2",
            tp_group=pg_collection.tp,
        )

    def forward(self, hidden_states, inference_context=None, *, inference_params=None, packed_seq_params=None):
        projected, _ = self.in_proj(hidden_states)
        gate, value = projected.chunk(2, dim=-1)
        mixed = F.silu(gate) * value
        return self.out_proj(mixed)


def _is_gemma3_local_attn_layer(layer_number: int, layer_pattern: tuple[int, int]) -> bool:
    return layer_number % sum(layer_pattern) != 0


class _LocalGemma3DotProductAttention(DotProductAttention):
    """Local Gemma3 attention core with global/local window switching."""

    def __init__(
        self,
        config,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        attention_dropout: float | None = None,
        **kwargs,
    ):
        config = copy.deepcopy(config)
        if _is_gemma3_local_attn_layer(layer_number, config.interleaved_attn_pattern):
            config.window_size = (config.window_size - 1, 0)
        else:
            config.window_size = None
        if getattr(config, "is_vision_language", False):
            attn_mask_type = AttnMaskType.arbitrary
        super().__init__(
            config=config,
            layer_number=layer_number,
            attn_mask_type=attn_mask_type,
            attention_type=attention_type,
            attention_dropout=attention_dropout,
            **kwargs,
        )


def _local_gemma3_layer_spec(config: ConfigContainer) -> ModuleSpec:
    backend = LocalSpecProvider()
    gemma3 = _gemma3_provider_module()
    layer_norm = backend.layer_norm(
        rms_norm=config.normalization == "RMSNorm",
        for_qk=False,
        has_residual=True,
    )
    qk_norm = backend.layer_norm(rms_norm=config.normalization == "RMSNorm", for_qk=True)
    return ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=layer_norm,
            self_attention=ModuleSpec(
                module=gemma3.Gemma3SelfAttention,
                params={"attn_mask_type": AttnMaskType.causal},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=backend.column_parallel_linear(),
                    core_attention=_LocalGemma3DotProductAttention,
                    q_layernorm=qk_norm if config.qk_layernorm else IdentityOp,
                    k_layernorm=qk_norm if config.qk_layernorm else IdentityOp,
                    linear_proj=backend.row_parallel_linear(),
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=layer_norm,
            mlp=ModuleSpec(
                module=MLP,
                submodules=MLPSubmodules(
                    linear_fc1=backend.column_parallel_linear(),
                    linear_fc2=backend.row_parallel_linear(),
                ),
            ),
            mlp_bda=get_bias_dropout_add,
        ),
    )


class _LocalMLADotProductAttention(DotProductAttention):
    """Local DotProductAttention shim for MLA-specific channel kwargs."""

    def __init__(self, *args, k_channels=None, v_channels=None, **kwargs):
        del k_channels, v_channels
        super().__init__(*args, **kwargs)


def _local_mla_layer_spec(config: ConfigContainer) -> ModuleSpec:
    backend = LocalSpecProvider()
    layer_norm = backend.layer_norm(
        rms_norm=config.normalization == "RMSNorm",
        for_qk=False,
        has_residual=True,
    )
    qk_norm = backend.layer_norm(rms_norm=config.normalization == "RMSNorm", for_qk=True)
    mlp = get_moe_module_spec_for_backend(
        backend=backend,
        num_experts=config.num_moe_experts,
        moe_grouped_gemm=config.moe_grouped_gemm,
    )
    return ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=layer_norm,
            self_attention=ModuleSpec(
                module=MLASelfAttention,
                params={"attn_mask_type": AttnMaskType.causal},
                submodules=MLASelfAttentionSubmodules(
                    linear_q_proj=backend.column_parallel_linear(),
                    linear_q_down_proj=backend.column_parallel_linear(),
                    linear_q_up_proj=backend.column_parallel_linear(),
                    linear_kv_down_proj=backend.column_parallel_linear(),
                    linear_kv_up_proj=backend.column_parallel_linear(),
                    core_attention=_LocalMLADotProductAttention,
                    linear_proj=backend.row_parallel_linear(),
                    q_layernorm=qk_norm if config.qk_layernorm else IdentityOp,
                    kv_layernorm=qk_norm if config.qk_layernorm else IdentityOp,
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=layer_norm,
            mlp=mlp,
            mlp_bda=get_bias_dropout_add,
        ),
    )


def _local_mtp_block_spec(config: ConfigContainer, vp_stage=None):
    if not getattr(config, "mtp_num_layers", None):
        return None
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_mtp_block_spec

    if callable(config.transformer_layer_spec):
        if "vp_stage" in inspect.signature(config.transformer_layer_spec).parameters:
            spec = config.transformer_layer_spec(config, vp_stage=vp_stage)
        else:
            spec = config.transformer_layer_spec(config)
    else:
        spec = config.transformer_layer_spec
    return get_gpt_mtp_block_spec(config, spec, use_transformer_engine=False, vp_stage=vp_stage)


def qwen3_600m_pretrain_config() -> ConfigContainer:
    """Return a from-scratch Qwen3-0.6B dense pretraining config.

    The model shape mirrors the public Qwen3-0.6B config while avoiding
    Hugging Face weight loading. Runtime choices such as batch size, sequence
    length, precision, and checkpoint paths are still supplied by the pipeline
    profile and CLI overrides.
    """
    cfg = vanilla_gpt_pretrain_config()
    cfg.model = GPTModelProvider(
        num_layers=28,
        hidden_size=1024,
        ffn_hidden_size=3072,
        num_attention_heads=16,
        num_query_groups=8,
        kv_channels=128,
        vocab_size=151936,
        seq_length=40960,
        position_embedding_type="rope",
        rotary_base=1000000,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=False,
        qk_layernorm=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        share_embeddings_and_output_weights=True,
        should_pad_vocab=True,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        sequence_parallel=False,
        init_method_std=0.02,
        transformer_impl="local",
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=False,
    )
    return _finish_qwen_tokenized_local_config(cfg)


def _pilot_local_layer_spec(config, vp_stage=None):
    if str(getattr(config, "transformer_impl", "")).strip() == "transformer_engine":
        signature = inspect.signature(get_gpt_layer_with_transformer_engine_spec).parameters
        kwargs = {}
        if "use_te_op_fuser" in signature:
            kwargs["use_te_op_fuser"] = getattr(config, "use_transformer_engine_op_fuser", False)
        if "use_te_activation_func" in signature:
            kwargs["use_te_activation_func"] = getattr(config, "use_te_activation_func", False)
        if "dense_grouped_gemm" in signature:
            kwargs["dense_grouped_gemm"] = getattr(config, "dense_grouped_gemm", False)
        return get_gpt_layer_with_transformer_engine_spec(
            num_experts=getattr(config, "num_moe_experts", None),
            moe_grouped_gemm=getattr(config, "moe_grouped_gemm", False),
            qk_layernorm=getattr(config, "qk_layernorm", False),
            **kwargs,
        )
    return get_gpt_layer_local_spec(
        num_experts=getattr(config, "num_moe_experts", None),
        moe_grouped_gemm=getattr(config, "moe_grouped_gemm", False),
        qk_layernorm=getattr(config, "qk_layernorm", False),
        normalization="RMSNorm",
    )


def pilot_switch_swiglu_pretrain_config() -> ConfigContainer:
    """Return the pilot's Bridge-native Switch/SwiGLU GPT config.

    Dimensions, vocab size, and MoE routing are supplied by generated pipeline
    overrides. The recipe exists so callable fields such as ``activation_func``
    are configured in Python rather than via string overrides.
    """
    cfg = vanilla_gpt_pretrain_config()
    cfg.model = GPTModelProvider(
        num_layers=8,
        hidden_size=512,
        ffn_hidden_size=1536,
        num_attention_heads=8,
        num_query_groups=8,
        kv_channels=64,
        attention_backend="unfused",
        vocab_size=64_000,
        seq_length=2048,
        position_embedding_type="rope",
        rotary_base=10000,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=False,
        qk_layernorm=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        share_embeddings_and_output_weights=True,
        should_pad_vocab=True,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
        init_method_std=0.02,
        transformer_impl="transformer_engine",
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=True,
        transformer_layer_spec=_pilot_local_layer_spec,
    )
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.dataset.seq_length = cfg.model.seq_length
    cfg.model.bf16 = True
    cfg.optimizer.bf16 = True
    cfg.optimizer.use_distributed_optimizer = False
    cfg.ddp.use_distributed_optimizer = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.overlap_param_gather = False
    return cfg


def _finish_thesis_switch_config(cfg: ConfigContainer) -> ConfigContainer:
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.dataset.seq_length = cfg.model.seq_length
    cfg.mixed_precision = "bf16_mixed"
    cfg.model.bf16 = True
    cfg.optimizer.bf16 = True
    cfg.optimizer.use_distributed_optimizer = False
    # The optimizer builder defaults to AdamW weight_decay=0.1 but its
    # scheduler defaults to a constant 0.033 and overwrites every param-group
    # value on the first scheduler step.  Freeze both sides of the A/B-v2
    # contract explicitly so the effective runtime value is 0.1.
    cfg.optimizer.optimizer = "adam"
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.adam_eps = 1e-8
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.decoupled_weight_decay = True
    cfg.optimizer.clip_grad = 1.0
    cfg.scheduler.start_weight_decay = 0.1
    cfg.scheduler.end_weight_decay = 0.1
    cfg.scheduler.weight_decay_incr_style = "constant"
    cfg.ddp.use_distributed_optimizer = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.overlap_param_gather = False
    return cfg


def _thesis_switch_base_config(spec: dict[str, int]) -> ConfigContainer:
    cfg = vanilla_gpt_pretrain_config()
    cfg.model = GPTModelProvider(
        num_layers=spec["num_layers"],
        hidden_size=spec["hidden_size"],
        ffn_hidden_size=spec["ffn_hidden_size"],
        num_attention_heads=spec["num_attention_heads"],
        num_query_groups=spec.get("num_query_groups", spec["num_attention_heads"]),
        kv_channels=_kv_channels(spec),
        attention_backend="auto",
        vocab_size=spec.get("vocab_size", 64_000),
        seq_length=spec.get("seq_length", 2048),
        position_embedding_type="rope",
        rotary_base=10000,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=False,
        qk_layernorm=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        share_embeddings_and_output_weights=False,
        should_pad_vocab=False,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
        init_method_std=0.02,
        transformer_impl="transformer_engine",
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=True,
        transformer_layer_spec=_pilot_local_layer_spec,
    )
    return _finish_thesis_switch_config(cfg)


def _thesis_dense_config(spec: dict[str, int]) -> ConfigContainer:
    return _thesis_switch_base_config(spec)


def _thesis_switch_moe_config(spec: dict[str, int]) -> ConfigContainer:
    cfg = _thesis_switch_base_config(spec)
    cfg.model.num_moe_experts = spec.get("thesis_num_experts", spec.get("thesis_default_experts", 4))
    cfg.model.moe_ffn_hidden_size = spec["ffn_hidden_size"]
    cfg.model.moe_layer_freq = 1
    cfg.model.moe_router_topk = 1
    cfg.model.moe_router_pre_softmax = True
    cfg.model.moe_router_load_balancing_type = "aux_loss"
    cfg.model.moe_aux_loss_coeff = 0.01
    cfg.model.moe_z_loss_coeff = 0.001
    cfg.model.moe_token_dispatcher_type = "allgather"
    cfg.model.moe_router_dtype = "fp32"
    cfg.model.moe_grouped_gemm = True
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_router_force_load_balancing = False
    return cfg


def _qwen3_moe_proxy_config(
    *,
    num_layers: int,
    hidden_size: int,
    ffn_hidden_size: int,
    num_attention_heads: int,
    num_query_groups: int,
    num_moe_experts: int,
    moe_router_topk: int,
) -> ConfigContainer:
    cfg = vanilla_gpt_pretrain_config()
    cfg.model = GPTModelProvider(
        num_layers=num_layers,
        hidden_size=hidden_size,
        ffn_hidden_size=ffn_hidden_size,
        moe_ffn_hidden_size=ffn_hidden_size,
        num_attention_heads=num_attention_heads,
        num_query_groups=num_query_groups,
        kv_channels=hidden_size // num_attention_heads,
        vocab_size=151936,
        seq_length=4096,
        position_embedding_type="rope",
        rotary_base=1000000,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=False,
        qk_layernorm=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        share_embeddings_and_output_weights=True,
        should_pad_vocab=True,
        num_moe_experts=num_moe_experts,
        moe_layer_freq=1,
        moe_router_topk=moe_router_topk,
        moe_router_pre_softmax=False,
        moe_router_load_balancing_type="aux_loss",
        moe_aux_loss_coeff=1e-3,
        moe_token_dispatcher_type="allgather",
        moe_router_score_function="softmax",
        moe_router_dtype="fp32",
        moe_grouped_gemm=False,
        moe_permute_fusion=False,
        moe_router_padding_for_fp8=False,
        moe_router_force_load_balancing=False,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
        init_method_std=0.02,
        transformer_impl="local",
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=False,
    )
    return _finish_qwen_tokenized_local_config(cfg)


def qwen3_30b_a3b_moe_proxy_pretrain_config() -> ConfigContainer:
    """Return a small Qwen3-30B-A3B-inspired MoE proxy.

    This is intentionally not the full native 30B-A3B recipe. It keeps Qwen3
    decoder conventions and sparse MoE routing, but uses local allgather
    dispatch and small dimensions for a single-H100 pipeline smoke.
    """
    return _qwen3_moe_proxy_config(
        num_layers=8,
        hidden_size=512,
        ffn_hidden_size=1536,
        num_attention_heads=8,
        num_query_groups=4,
        num_moe_experts=8,
        moe_router_topk=2,
    )


def qwen3_235b_a22b_moe_proxy_pretrain_config() -> ConfigContainer:
    """Return a larger Qwen3-235B-A22B-inspired MoE proxy.

    This exercises a wider top-k router and more experts than the 30B proxy
    while staying small enough for local sequential smoke testing.
    """
    return _qwen3_moe_proxy_config(
        num_layers=12,
        hidden_size=768,
        ffn_hidden_size=2048,
        num_attention_heads=12,
        num_query_groups=4,
        num_moe_experts=16,
        moe_router_topk=4,
    )


def stage2_qwen3_moe_l33_pretrain_config() -> ConfigContainer:
    """Return the verified Stage 2 Qwen3-derived L33 preflight recipe."""
    cfg = vanilla_gpt_pretrain_config()
    cfg.model = GPTModelProvider(
        num_layers=33,
        hidden_size=1280,
        ffn_hidden_size=3840,
        moe_ffn_hidden_size=480,
        num_attention_heads=20,
        num_query_groups=4,
        kv_channels=128,
        vocab_size=151936,
        seq_length=4096,
        position_embedding_type="rope",
        rotary_base=1000000,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=False,
        qk_layernorm=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        share_embeddings_and_output_weights=False,
        should_pad_vocab=True,
        num_moe_experts=128,
        moe_layer_freq=1,
        moe_router_topk=8,
        moe_router_pre_softmax=False,
        moe_router_load_balancing_type="global_aux_loss",
        moe_aux_loss_coeff=1e-3,
        moe_z_loss_coeff=0.0,
        moe_token_dispatcher_type="alltoall",
        moe_router_score_function="softmax",
        moe_router_dtype="fp32",
        moe_grouped_gemm=True,
        moe_permute_fusion=True,
        moe_router_padding_for_fp8=False,
        moe_router_force_load_balancing=False,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=4,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
        init_method_std=0.02,
        transformer_impl="transformer_engine",
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=True,
    )
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.tokenizer_model = "Qwen/Qwen3-30B-A3B"
    # S2-D11: 151,643 learned lexical entries plus 22 frozen added tokens.
    # The model vocabulary stays padded independently to 151,936.
    cfg.tokenizer.vocab_size = 151665
    cfg.dataset.seq_length = 4096
    cfg.train.micro_batch_size = 1
    cfg.train.global_batch_size = 64
    cfg.mixed_precision = "bf16_mixed"
    cfg.model.bf16 = True
    cfg.optimizer.optimizer = "adam"
    cfg.optimizer.lr = 2e-4  # Provisional for loss-blind systems preflight.
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.adam_eps = 1e-8
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.decoupled_weight_decay = True
    cfg.optimizer.clip_grad = 1.0
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    cfg.optimizer.use_distributed_optimizer = True
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.overlap_param_gather = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.scheduler.start_weight_decay = 0.1
    cfg.scheduler.end_weight_decay = 0.1
    cfg.scheduler.weight_decay_incr_style = "constant"
    return cfg


def stage2_nemotron3_super_l35_pretrain_config() -> ConfigContainer:
    """Return the authoritative scaled Nemotron 3 Super LatentMoE recipe.

    This is intentionally a focused study-local adaptation of Bridge's native
    ``nemotron_3_super_pretrain_config``.  It retains the native Super family
    semantics (hybrid Mamba/attention/LatentMoE stack, sigmoid routing,
    repeated MTP, Transformer Engine, and AdamW settings), while replacing
    only the predeclared Stage-2 geometry.  It does not use ``AutoBridge``:
    resolving the released 120B checkpoint provider would require optional
    multimodal dataset imports that are not a requirement of this pretraining
    orchestration recipe.

    The real Mamba provider is deliberately required.  The generic study
    runner normally installs an import-light Mamba placeholder for unrelated
    GPT recipes; a Nemotron launch must set
    ``PROOF_DISABLE_BRIDGE_MAMBA_IMPORT_SHIM=1`` and fail closed otherwise.
    """
    from megatron.bridge.models.nemotronh.nemotron_h_provider import NemotronHModelProvider

    if not hasattr(NemotronHModelProvider, "finalize"):
        raise RuntimeError(
            "The real Bridge Mamba provider is required for the Nemotron Stage-2 recipe. "
            "Set PROOF_DISABLE_BRIDGE_MAMBA_IMPORT_SHIM=1 before importing the runner."
        )

    cfg = vanilla_gpt_pretrain_config()
    cfg.model = NemotronHModelProvider(
        # S2-D14 / S2-D17: exactly 35 main decoder blocks.
        hybrid_layer_pattern="MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEME",
        hidden_size=1536,
        num_attention_heads=12,
        num_query_groups=2,
        kv_channels=128,
        mamba_num_heads=48,
        mamba_head_dim=64,
        mamba_state_dim=128,
        mamba_num_groups=8,
        ffn_hidden_size=2048,
        seq_length=8192,
        vocab_size=131072,
        should_pad_vocab=False,
        share_embeddings_and_output_weights=False,
        # S2-D14 / S2-D16: native LatentMoE and router semantics.
        num_moe_experts=512,
        moe_latent_size=384,
        moe_ffn_hidden_size=1024,
        moe_shared_expert_intermediate_size=2048,
        moe_router_topk=22,
        moe_router_topk_scaling_factor=5.0,
        moe_router_num_groups=1,
        moe_router_group_topk=1,
        moe_router_pre_softmax=False,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_bias_update_rate=1e-3,
        moe_router_load_balancing_type="seq_aux_loss",
        moe_router_dtype="fp32",
        moe_aux_loss_coeff=1e-4,
        moe_expert_capacity_factor=None,
        moe_pad_expert_input_to_capacity=False,
        moe_token_dropping=False,
        moe_grouped_gemm=True,
        moe_permute_fusion=True,
        moe_shared_expert_overlap=False,
        moe_token_dispatcher_type="alltoall",
        moe_flex_dispatcher_backend="hybridep",
        # S2-D17: one physical *E MTP block, recursively used for two depths.
        mtp_num_layers=2,
        mtp_hybrid_override_pattern="*E",
        mtp_use_repeated_layer=True,
        keep_mtp_spec_in_bf16=True,
        calculate_per_token_loss=True,
        mtp_loss_scaling_factor=0.3,
        # Native Super numerical and residual conventions.
        position_embedding_type="none",
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        activation_func=squared_relu,
        gated_linear_unit=False,
        add_bias_linear=False,
        add_qkv_bias=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        init_method_std=0.014,
        apply_rope_fusion=False,
        use_fused_weighted_squared_relu=True,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        pipeline_dtype=torch.bfloat16,
        virtual_pipeline_model_parallel_size=None,
        context_parallel_size=1,
        sequence_parallel=False,
        expert_tensor_parallel_size=1,
        expert_model_parallel_size=8,
        transformer_impl="transformer_engine",
        attention_backend="fused",
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
        use_te_rng_tracker=True,
        cuda_graph_impl="transformer_engine",
        cuda_graph_scope=["attn", "mamba", "moe_router", "moe_preprocess"],
        cuda_graph_warmup_steps=3,
    )

    # Native tokenizer and the fixed sequence/global-batch semantics (S2-D15).
    # Production replaces this authority identifier with the audited local
    # reconstruction from the Megatron data manifest. Keep the family default
    # Super (rather than Nano) so an un-overridden recipe cannot silently train
    # with the wrong tokenizer contract.
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.tokenizer_model = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16"
    cfg.tokenizer.vocab_size = 131072
    cfg.dataset.seq_length = 8192
    cfg.dataset.blend = None
    cfg.dataset.num_workers = 1
    cfg.dataset.mmap_bin_files = False
    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = False
    cfg.train.manual_gc_interval = 0
    cfg.validation.eval_interval = 1000

    # BF16 parameters/compute with conventional FP32 AdamW master state.
    cfg.mixed_precision = "bf16_mixed"
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16
    cfg.optimizer.optimizer = "adam"
    cfg.optimizer.lr = 4.5e-4
    cfg.optimizer.min_lr = 4.5e-6
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.decoupled_weight_decay = True
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.adam_eps = 1e-8
    cfg.optimizer.clip_grad = 1.0
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    cfg.scheduler.lr_warmup_iters = 333
    cfg.scheduler.start_weight_decay = 0.1
    cfg.scheduler.end_weight_decay = 0.1
    cfg.scheduler.lr_decay_style = "WSD"

    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.checkpoint.async_save = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.overlap_param_gather = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.average_in_collective = False
    return cfg


def stage2_deepseek_v3_mla_moe_l27_pretrain_config() -> ConfigContainer:
    """Return the analytical Stage 2 scaled DeepSeek-V3 preflight recipe.

    This is a study-local, active-parameter-matched derivative of the native
    DeepSeek-V3 base-pretraining architecture.  It retains MLA, three dense
    prefix layers, DeepSeekMoE shared/routed experts, sigmoid expert-bias
    routing, and one MTP module.  It is not a DeepSeek-V3.2 or V4 recipe.

    The geometry and analytical ledger are frozen in
    ``configs/stage2/architectures/deepseek_v3_mla_moe_13p95b_a1p149b_v1.json``.
    Production promotion still requires a real H100 initialization and
    optimizer-step receipt that reconstructs the unique and active counts.
    """
    cfg = vanilla_gpt_pretrain_config()
    cfg.model = MLAModelProvider(
        num_layers=27,
        hidden_size=1536,
        ffn_hidden_size=3968,
        num_attention_heads=24,
        num_query_groups=24,
        q_lora_rank=320,
        kv_lora_rank=128,
        qk_head_dim=128,
        qk_pos_emb_head_dim=64,
        v_head_dim=128,
        multi_latent_attention=True,
        vocab_size=129280,
        seq_length=4096,
        position_embedding_type="rope",
        rope_type="yarn",
        rotary_base=10000.0,
        rotary_scaling_factor=40,
        original_max_position_embeddings=4096,
        mscale=1.0,
        mscale_all_dim=1.0,
        rotary_percent=1.0,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=False,
        qk_layernorm=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        share_embeddings_and_output_weights=False,
        should_pad_vocab=False,
        num_moe_experts=256,
        moe_ffn_hidden_size=448,
        moe_shared_expert_intermediate_size=448,
        moe_layer_freq=[0, 0, 0] + [1] * 24,
        moe_router_topk=8,
        moe_router_num_groups=8,
        moe_router_group_topk=4,
        moe_router_topk_scaling_factor=2.5,
        moe_router_pre_softmax=True,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_bias_update_rate=1e-3,
        moe_router_load_balancing_type="seq_aux_loss",
        moe_router_dtype="fp32",
        moe_aux_loss_coeff=1e-4,
        moe_expert_capacity_factor=None,
        moe_pad_expert_input_to_capacity=False,
        moe_token_dropping=False,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        moe_permute_fusion=True,
        moe_shared_expert_overlap=True,
        moe_router_force_load_balancing=False,
        mtp_num_layers=1,
        mtp_loss_scaling_factor=0.3,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        pipeline_dtype=torch.bfloat16,
        virtual_pipeline_model_parallel_size=None,
        context_parallel_size=1,
        expert_model_parallel_size=8,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
        init_method_std=0.006,
        transformer_impl="transformer_engine",
        attention_backend=None,
        apply_rope_fusion=False,
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )

    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.tokenizer_model = "deepseek-ai/DeepSeek-V3-Base"
    cfg.tokenizer.vocab_size = 129280
    cfg.dataset.seq_length = 4096
    cfg.dataset.blend = None
    cfg.dataset.num_workers = 1
    cfg.train.global_batch_size = 64
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = False
    cfg.train.manual_gc_interval = 0

    cfg.mixed_precision = MixedPrecisionConfig(
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        autocast_enabled=False,
        grad_reduce_in_fp32=False,
    )
    cfg.optimizer.optimizer = "adam"
    cfg.optimizer.lr = 2.2e-4
    cfg.optimizer.min_lr = 2.2e-5
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.decoupled_weight_decay = True
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.adam_eps = 1e-8
    cfg.optimizer.clip_grad = 1.0
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.scheduler.start_weight_decay = 0.1
    cfg.scheduler.end_weight_decay = 0.1
    cfg.scheduler.weight_decay_incr_style = "constant"
    cfg.scheduler.lr_warmup_iters = 2000

    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.overlap_param_gather = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.grad_reduce_in_fp32 = False
    return cfg


def gemma3_1b_native_proxy_pretrain_config() -> ConfigContainer:
    """Return a Gemma3-1B native-provider proxy for local smoke testing.

    Bridge natively supports Gemma3-1B. The production recipe uses Transformer
    Engine kernels; this study-local variant keeps the native Gemma3 provider,
    dimensions, embedding scaling, and global/local RoPE behavior while using
    Megatron Core local layer modules so it runs in the current no-TE smoke env.
    """
    gemma3 = _gemma3_provider_module()
    cfg = vanilla_gpt_pretrain_config()
    cfg.model = gemma3.Gemma3ModelProvider1B(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        sequence_parallel=False,
        transformer_impl="local",
        transformer_layer_spec=_local_gemma3_layer_spec,
        layernorm_zero_centered_gamma=False,
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=False,
    )
    return _finish_qwen_tokenized_local_config(cfg)


def nemotron_h_nano_hybrid_proxy_pretrain_config() -> ConfigContainer:
    """Return a small Nemotron-H/Nano-style hybrid Mamba-Transformer proxy.

    This exercises the Bridge MambaModelProvider path with a compact hybrid
    pattern containing Mamba and attention layers. It is not a faithful
    parameter-scale replica of Nemotron Nano v2 or Nemotron 3 Nano.
    """
    from megatron.bridge.models.mamba.mamba_provider import MambaModelProvider

    cfg = vanilla_gpt_pretrain_config()
    cfg.model = MambaModelProvider(
        hybrid_layer_pattern="M*M*",
        num_layers=4,
        hidden_size=512,
        mamba_num_heads=8,
        mamba_head_dim=64,
        mamba_state_dim=64,
        mamba_num_groups=4,
        kv_channels=64,
        ffn_hidden_size=1536,
        num_attention_heads=8,
        num_query_groups=4,
        vocab_size=151936,
        seq_length=4096,
        activation_func=squared_relu,
        normalization="RMSNorm",
        add_bias_linear=False,
        gated_linear_unit=False,
        position_embedding_type="none",
        make_vocab_size_divisible_by=128,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
        transformer_impl="local",
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=False,
        apply_rope_fusion=False,
        mamba_stack_spec=_local_mamba_hybrid_stack_spec,
    )
    return _finish_qwen_tokenized_local_config(cfg)


def kimi_k25_mla_moe_proxy_pretrain_config() -> ConfigContainer:
    """Return a small Kimi-K2.5-style MLA + MoE language proxy.

    Kimi K2.5 is exposed in Bridge as a native VLM/SFT target. This proxy
    focuses on the text backbone mechanisms relevant to pretraining pipeline
    validation: MLA, one dense warmup layer followed by MoE layers, shared
    experts, Kimi-style top-k sparse routing, and a Kimi-sized vocabulary.
    """
    cfg = vanilla_gpt_pretrain_config()
    cfg.model = MLAModelProvider(
        num_layers=6,
        hidden_size=512,
        ffn_hidden_size=1536,
        num_attention_heads=8,
        num_query_groups=8,
        q_lora_rank=128,
        kv_lora_rank=128,
        qk_head_dim=48,
        qk_pos_emb_head_dim=16,
        v_head_dim=64,
        multi_latent_attention=True,
        vocab_size=164352,
        seq_length=4096,
        position_embedding_type="rope",
        rope_type="yarn",
        rotary_base=10000.0,
        rotary_scaling_factor=1,
        original_max_position_embeddings=4096,
        mscale=1.0,
        mscale_all_dim=1.0,
        rotary_percent=1.0,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=False,
        qk_layernorm=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        share_embeddings_and_output_weights=False,
        should_pad_vocab=True,
        num_moe_experts=16,
        moe_ffn_hidden_size=384,
        moe_shared_expert_intermediate_size=1024,
        moe_layer_freq=[0, 1, 1, 1, 1, 1],
        moe_router_topk=8,
        moe_router_num_groups=1,
        moe_router_group_topk=1,
        moe_router_topk_scaling_factor=1.0,
        moe_router_pre_softmax=True,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_load_balancing_type="seq_aux_loss",
        moe_router_dtype="fp32",
        moe_aux_loss_coeff=1e-3,
        moe_grouped_gemm=False,
        moe_token_dispatcher_type="allgather",
        moe_permute_fusion=False,
        moe_shared_expert_overlap=False,
        moe_router_force_load_balancing=False,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
        init_method_std=0.02,
        transformer_impl="local",
        transformer_layer_spec=_local_mla_layer_spec,
        attention_backend="unfused",
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=False,
        apply_rope_fusion=False,
    )
    return _finish_qwen_tokenized_local_config(cfg)


def deepseek_v3_mla_moe_mtp_proxy_pretrain_config() -> ConfigContainer:
    """Return a small DeepSeek-V2/V3-style MLA + MoE + MTP proxy.

    The proxy keeps the distinguishing mechanisms for pipeline validation:
    multi-latent attention, sparse MoE routing, shared experts, and one MTP
    layer. Production DeepSeek V2/V3 recipes remain in Bridge for cluster runs.
    """
    bridge_gpt_provider.mtp_block_spec = _local_mtp_block_spec
    cfg = vanilla_gpt_pretrain_config()
    cfg.model = MLAModelProvider(
        num_layers=6,
        hidden_size=512,
        ffn_hidden_size=1536,
        num_attention_heads=8,
        num_query_groups=8,
        q_lora_rank=128,
        kv_lora_rank=128,
        qk_head_dim=48,
        qk_pos_emb_head_dim=16,
        v_head_dim=64,
        multi_latent_attention=True,
        vocab_size=151936,
        seq_length=4096,
        position_embedding_type="rope",
        rope_type="yarn",
        rotary_base=10000.0,
        rotary_scaling_factor=1,
        original_max_position_embeddings=4096,
        mscale=1.0,
        mscale_all_dim=1.0,
        rotary_percent=1.0,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=False,
        qk_layernorm=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        share_embeddings_and_output_weights=False,
        should_pad_vocab=True,
        num_moe_experts=8,
        moe_ffn_hidden_size=512,
        moe_shared_expert_intermediate_size=1024,
        moe_layer_freq=[0, 1, 1, 1, 1, 1],
        moe_router_topk=2,
        moe_router_num_groups=1,
        moe_router_group_topk=1,
        moe_router_topk_scaling_factor=1.0,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_load_balancing_type="seq_aux_loss",
        moe_router_dtype="fp32",
        moe_aux_loss_coeff=1e-3,
        moe_grouped_gemm=False,
        moe_token_dispatcher_type="allgather",
        moe_permute_fusion=False,
        moe_shared_expert_overlap=False,
        moe_router_force_load_balancing=False,
        mtp_num_layers=1,
        mtp_loss_scaling_factor=0.1,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
        init_method_std=0.02,
        transformer_impl="local",
        transformer_layer_spec=_local_mla_layer_spec,
        attention_backend="unfused",
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=False,
        apply_rope_fusion=False,
    )
    return _finish_qwen_tokenized_local_config(cfg)


def _tier_spec(tier: str) -> dict[str, int]:
    try:
        return FAIR_TIER_SPECS[tier]
    except KeyError as exc:
        raise ValueError(f"Unknown fair tier: {tier}") from exc


def _arch_tier_spec(tier: str, arch: str) -> dict[str, int]:
    spec = dict(_tier_spec(tier))
    arch_specs = FAIR_TIER_ARCH_SPECS.get(tier, {})
    spec.update(arch_specs.get(arch, {}))
    return spec


def _make_fair_recipe(name: str, tier: str, arch: str, builder):
    def _recipe() -> ConfigContainer:
        return builder(_arch_tier_spec(tier, arch))

    _recipe.__name__ = name
    _recipe.__qualname__ = name
    tier_spec = _tier_spec(tier)
    target = tier_spec.get("target_active_params", tier_spec.get("target_total_params"))
    target_kind = "active" if "target_active_params" in tier_spec else "trainable"
    _recipe.__doc__ = (
        f"Return the {tier.upper()} parameter-matched fair-comparison config for "
        f"{name.removesuffix('_pretrain_config')} targeting about {target:,} {target_kind} parameters."
    )
    return _recipe


for _tier_name in FAIR_TIER_SPECS:
    globals()[f"dense_gpt_fair_{_tier_name}_pretrain_config"] = _make_fair_recipe(
        f"dense_gpt_fair_{_tier_name}_pretrain_config",
        _tier_name,
        "dense",
        _generic_dense_gpt_config,
    )
    globals()[f"generic_moe_fair_{_tier_name}_pretrain_config"] = _make_fair_recipe(
        f"generic_moe_fair_{_tier_name}_pretrain_config",
        _tier_name,
        "generic_moe",
        _generic_moe_gpt_config,
    )
    globals()[f"qwen3_dense_fair_{_tier_name}_pretrain_config"] = _make_fair_recipe(
        f"qwen3_dense_fair_{_tier_name}_pretrain_config",
        _tier_name,
        "qwen3_dense",
        _qwen3_dense_config,
    )
    globals()[f"glm_dense_fair_{_tier_name}_pretrain_config"] = _make_fair_recipe(
        f"glm_dense_fair_{_tier_name}_pretrain_config",
        _tier_name,
        "glm_dense",
        _glm_dense_config,
    )
    globals()[f"qwen3_30b_a3b_moe_fair_{_tier_name}_pretrain_config"] = _make_fair_recipe(
        f"qwen3_30b_a3b_moe_fair_{_tier_name}_pretrain_config",
        _tier_name,
        "qwen3_moe_small" if _tier_name == "t15" else "qwen3_moe",
        lambda spec: _qwen3_moe_fair_config(spec, topk_key="qwen_moe_topk_small"),
    )
    globals()[f"qwen3_235b_a22b_moe_fair_{_tier_name}_pretrain_config"] = _make_fair_recipe(
        f"qwen3_235b_a22b_moe_fair_{_tier_name}_pretrain_config",
        _tier_name,
        "qwen3_moe_large" if _tier_name == "t15" else "qwen3_moe",
        lambda spec: _qwen3_moe_fair_config(spec, topk_key="qwen_moe_topk_large"),
    )
    globals()[f"gemma3_fair_{_tier_name}_pretrain_config"] = _make_fair_recipe(
        f"gemma3_fair_{_tier_name}_pretrain_config",
        _tier_name,
        "gemma3",
        _gemma3_fair_config,
    )
    globals()[f"nemotron_hybrid_fair_{_tier_name}_pretrain_config"] = _make_fair_recipe(
        f"nemotron_hybrid_fair_{_tier_name}_pretrain_config",
        _tier_name,
        "nemotron_hybrid",
        _nemotron_hybrid_fair_config,
    )
    globals()[f"kimi_k25_mla_moe_fair_{_tier_name}_pretrain_config"] = _make_fair_recipe(
        f"kimi_k25_mla_moe_fair_{_tier_name}_pretrain_config",
        _tier_name,
        "mla_moe",
        lambda spec: _mla_moe_fair_config(spec, kimi_style=True, include_mtp=False),
    )
    globals()[f"deepseek_v3_mla_moe_mtp_fair_{_tier_name}_pretrain_config"] = _make_fair_recipe(
        f"deepseek_v3_mla_moe_mtp_fair_{_tier_name}_pretrain_config",
        _tier_name,
        "mla_moe",
        lambda spec: _mla_moe_fair_config(spec, kimi_style=False, include_mtp=True),
    )
    globals()[f"deepseek_v3_mla_moe_fair_{_tier_name}_pretrain_config"] = _make_fair_recipe(
        f"deepseek_v3_mla_moe_fair_{_tier_name}_pretrain_config",
        _tier_name,
        "mla_moe",
        lambda spec: _mla_moe_fair_config(spec, kimi_style=False, include_mtp=False),
    )


def _make_scaling_recipe(name: str, scale_label: str, arch_key: str, builder):
    def _recipe() -> ConfigContainer:
        return builder(_scaling_scale_spec(scale_label, arch_key))

    _recipe.__name__ = name
    _recipe.__qualname__ = name
    target = SCALE_SPECS[scale_label].get("target_active_params", SCALE_SPECS[scale_label].get("target_total_params"))
    _recipe.__doc__ = (
        f"Return the sparse throughput-scaling config for "
        f"{name.removesuffix('_pretrain_config')} targeting about {target:,} parameters."
    )
    return _recipe


_SCALING_BUILDERS = {
    "thesis_dense": _thesis_dense_config,
    "thesis_switch_moe": _thesis_switch_moe_config,
    "dense": _generic_dense_gpt_config,
    "generic_moe": _generic_moe_gpt_config,
    "qwen3_dense": _qwen3_dense_config,
    "glm_dense": _glm_dense_config,
    "qwen3_moe_small": lambda spec: _qwen3_moe_fair_config(spec, topk_key="qwen_moe_topk_small"),
    "qwen3_moe_large": lambda spec: _qwen3_moe_fair_config(spec, topk_key="qwen_moe_topk_large"),
    "gemma3": _gemma3_fair_config,
    "nemotron_hybrid": _nemotron_hybrid_fair_config,
    "kimi_mla_moe": lambda spec: _mla_moe_fair_config(spec, kimi_style=True, include_mtp=False),
    "deepseek_mla_moe_mtp": lambda spec: _mla_moe_fair_config(spec, kimi_style=False, include_mtp=True),
    "deepseek_mla_moe": lambda spec: _mla_moe_fair_config(spec, kimi_style=False, include_mtp=False),
}


for _scale_label in SCALE_SPECS:
    for _family, _family_cfg in ARCHITECTURE_FAMILIES.items():
        _builder_name = str(_family_cfg["builder"])
        globals()[_scaling_recipe_name(_family, _scale_label)] = _make_scaling_recipe(
            _scaling_recipe_name(_family, _scale_label),
            _scale_label,
            str(_family_cfg["arch_key"]),
            _SCALING_BUILDERS[_builder_name],
        )
