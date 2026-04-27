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

import inspect
import torch
import torch.nn.functional as F
from megatron.core.activations import squared_relu
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.models.backends import LocalSpecProvider
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec_for_backend
from megatron.core.models.hybrid import hybrid_block
from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
from megatron.core.ssm.mamba_layer import MambaLayer, MambaLayerSubmodules
from megatron.core.ssm.mamba_mixer import MambaMixer, MambaMixerSubmodules
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.multi_latent_attention import (
    MLASelfAttention,
    MLASelfAttentionSubmodules,
)
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.torch_norm import WrappedTorchNorm
from megatron.core.transformer.transformer_layer import (
    TransformerLayer,
    TransformerLayerSubmodules,
)

from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.models.mamba.mamba_provider import MambaModelProvider
from megatron.bridge.models.mla_provider import MLAModelProvider
from megatron.bridge.models import gpt_provider as bridge_gpt_provider
from megatron.bridge.recipes.gpt.vanilla_gpt import vanilla_gpt_pretrain_config
from megatron.bridge.training.config import ConfigContainer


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


def _local_mamba_hybrid_stack_spec() -> ModuleSpec:
    # HybridStack currently imports TENorm directly for the final norm. In this
    # local no-TE smoke environment we patch only the module global used by the
    # study proxy instead of changing Megatron Core.
    hybrid_block.TENorm = WrappedTorchNorm
    return ModuleSpec(
        module=HybridStack,
        submodules=HybridStackSubmodules(
            mamba_layer=ModuleSpec(
                module=MambaLayer,
                submodules=MambaLayerSubmodules(
                    norm=WrappedTorchNorm,
                    mixer=ModuleSpec(
                        module=MambaMixer,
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


def nemotron_h_nano_hybrid_proxy_pretrain_config() -> ConfigContainer:
    """Return a small Nemotron-H/Nano-style hybrid Mamba-Transformer proxy.

    This exercises the Bridge MambaModelProvider path with a compact hybrid
    pattern containing Mamba and attention layers. It is not a faithful
    parameter-scale replica of Nemotron Nano v2 or Nemotron 3 Nano.
    """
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
