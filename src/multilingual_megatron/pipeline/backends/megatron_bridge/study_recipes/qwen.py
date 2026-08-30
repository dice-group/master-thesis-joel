# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Qwen dense and MoE study-local recipes."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.recipes.gpt.vanilla_gpt import vanilla_gpt_pretrain_config
from megatron.bridge.training.config import ConfigContainer

from .common import _finish_qwen_tokenized_local_config, _kv_channels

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


def _qwen3_moe_small_config(spec: dict[str, int]) -> ConfigContainer:
    return _qwen3_moe_fair_config(spec, topk_key="qwen_moe_topk_small")


def _qwen3_moe_large_config(spec: dict[str, int]) -> ConfigContainer:
    return _qwen3_moe_fair_config(spec, topk_key="qwen_moe_topk_large")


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
