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

"""Nemotron hybrid and LatentMoE study-local recipes."""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from megatron.core.activations import squared_relu
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.torch_norm import WrappedTorchNorm
from megatron.bridge.recipes.gpt.vanilla_gpt import vanilla_gpt_pretrain_config
from megatron.bridge.training.config import ConfigContainer

from .common import _finish_qwen_tokenized_local_config, _kv_channels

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
