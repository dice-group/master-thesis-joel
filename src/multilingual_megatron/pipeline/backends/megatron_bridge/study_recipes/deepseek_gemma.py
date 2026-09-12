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

"""Gemma and DeepSeek/Kimi MLA study-local recipes."""

from __future__ import annotations

import copy
import importlib.util
import inspect
import math
import sys
from functools import lru_cache, partial
from pathlib import Path

import torch
import torch.nn.functional as F
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.models.backends import LocalSpecProvider
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec_for_backend
from megatron.core.transformer.attention import SelfAttentionSubmodules
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.multi_latent_attention import (
    MLASelfAttention,
    MLASelfAttentionSubmodules,
)
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import (
    TransformerLayer,
    TransformerLayerSubmodules,
)
from megatron.bridge.models import gpt_provider as bridge_gpt_provider
from megatron.bridge.models.mla_provider import MLAModelProvider
from megatron.bridge.recipes.gpt.vanilla_gpt import vanilla_gpt_pretrain_config
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.mixed_precision import MixedPrecisionConfig

from .common import _finish_qwen_tokenized_local_config, _kv_channels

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


def _kimi_mla_moe_config(spec: dict[str, int]) -> ConfigContainer:
    return _mla_moe_fair_config(spec, kimi_style=True, include_mtp=False)


def _deepseek_mla_moe_mtp_config(spec: dict[str, int]) -> ConfigContainer:
    return _mla_moe_fair_config(spec, kimi_style=False, include_mtp=True)


def _deepseek_mla_moe_config(spec: dict[str, int]) -> ConfigContainer:
    return _mla_moe_fair_config(spec, kimi_style=False, include_mtp=False)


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
        # The block builder honors both MLA and the three-layer dense prefix;
        # GPTModelProvider's default single-layer builder does neither.
        transformer_layer_spec=partial(get_gpt_decoder_block_spec, use_transformer_engine=True),
        vocab_size=129280,
        seq_length=4096,
        position_embedding_type="rope",
        rope_type="rope",
        rotary_base=10000.0,
        # V3 applies YaRN only during later context extension (report section 4.3).
        # Factor 40 also changes MLA softmax scaling inside the 4K window.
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
    cfg.tokenizer.vocab_size = 128815  # Actual IDs; model padding remains 129280.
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
        grad_reduce_in_fp32=True,
    )
    cfg.optimizer.optimizer = "adam"
    cfg.optimizer.lr = 2.2e-4
    cfg.optimizer.min_lr = cfg.optimizer.lr * 0.0075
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
    cfg.scheduler.lr_warmup_iters = 496
    cfg.scheduler.lr_decay_style = "WSD"
    cfg.scheduler.lr_wsd_decay_style = "minus_sqrt"
    # The real-data timing forecast sets the endpoint and final-20% cooldown.
    # These cannot be inferred from the old mock run's short train_iters.
    cfg.scheduler.lr_decay_iters = None
    cfg.scheduler.lr_wsd_decay_iters = None

    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.overlap_param_gather = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.grad_reduce_in_fp32 = True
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
