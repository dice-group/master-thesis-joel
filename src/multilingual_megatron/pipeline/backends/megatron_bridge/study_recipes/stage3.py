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

"""Stage 3 stored-capacity proxy recipes: dense, Stage 2-style MoE, fine-grained and latent MoE.

Every family shares one backbone per rung (GQA, QK-norm, RMSNorm, SwiGLU,
tied 131k embeddings, context 4096) and one training setup (BF16, Muon (unit-RMS scaling) on
2-D weights with Adam on embeddings/norms/router, width-muP, WSD with a
1-sqrt cooldown). FFN widths are derived so that every family has the same
active non-embedding parameters as the dense model of its rung.

Arms vary through CLI overrides (expert count, LR, data manifest); the
ledger (:func:`parameter_ledger`) is the source of truth for counts.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from megatron.bridge.models.gpt_provider import GPTModelProvider, default_layer_spec
from megatron.bridge.recipes.gpt.vanilla_gpt import vanilla_gpt_pretrain_config
from dataclasses import dataclass

from megatron.bridge.training.config import ConfigContainer, OptimizerConfigOverrideProvider, OptimizerConfigOverrideProviderContext
from megatron.core.optimizer.optimizer_config import ParamKey

from multilingual_megatron.models.moe.grouped_experts import with_torch_grouped_experts
from megatron.bridge.training.mixed_precision import MixedPrecisionConfig

VOCAB_SIZE = 131072
SEQ_LENGTH = 4096
MUP_BASE_HIDDEN = 768
FFN_MULTIPLE = 64
EXPERT_MULTIPLE = 16  # grouped-GEMM friendly, fine enough to match active counts within 2%

# Backbone per rung; ``target_active`` counts active non-embedding parameters.
RUNGS: dict[str, dict[str, int]] = {
    "r1": {"num_layers": 12, "hidden_size": 768, "num_attention_heads": 12, "num_query_groups": 4, "target_active": 100_000_000},
    "r2": {"num_layers": 20, "hidden_size": 1024, "num_attention_heads": 16, "num_query_groups": 4, "target_active": 300_000_000},
    "r3": {"num_layers": 24, "hidden_size": 1536, "num_attention_heads": 12, "num_query_groups": 4, "target_active": 700_000_000},
    "r4": {"num_layers": 26, "hidden_size": 2048, "num_attention_heads": 16, "num_query_groups": 4, "target_active": 1_100_000_000},
}

# family -> (routed experts, top-k, shared experts, latent factor); latent MoE
# multiplies experts and top-k by the factor and runs experts at hidden/factor.
FAMILIES: dict[str, dict[str, int]] = {
    "dense": {"experts": 0, "topk": 0, "shared": 0, "latent_factor": 1},
    "qwen3moe": {"experts": 128, "topk": 8, "shared": 0, "latent_factor": 1},
    "moe": {"experts": 128, "topk": 8, "shared": 1, "latent_factor": 1},
    "latent_moe": {"experts": 128, "topk": 8, "shared": 1, "latent_factor": 4},
}


def _round(value: float, multiple: int = FFN_MULTIPLE) -> int:
    return max(multiple, int(round(value / multiple)) * multiple)


def _attention_params(rung: dict[str, int]) -> int:
    d, h, g = rung["hidden_size"], rung["num_attention_heads"], rung["num_query_groups"]
    head = d // h
    return 2 * d * d + 2 * d * g * head + 2 * head + 2 * d  # q,o + k,v + qk-norm + 2 layer norms


def shape(rung_name: str, family: str) -> dict[str, int]:
    """Concrete widths: dense FFN for the target, expert width so active FFN FLOPs match it."""
    rung = RUNGS[rung_name]
    fam = FAMILIES[family]
    d, layers = rung["hidden_size"], rung["num_layers"]
    dense_ffn = _round((rung["target_active"] / layers - _attention_params(rung)) / (3 * d))
    out = {**rung, "ffn_hidden_size": dense_ffn, **{k: v for k, v in fam.items()}}
    if fam["experts"]:
        latent = d // fam["latent_factor"]
        active_experts = fam["topk"] + fam["shared"]
        # Shared experts run at full width; routed experts at the latent width.
        # Routed: top-k * 3 * latent * f; shared: 3 * d * f; latent projections 2 * d * latent.
        proj = 2 * d * latent if fam["latent_factor"] > 1 else 0
        budget = 3 * d * dense_ffn - proj
        per_width = fam["topk"] * fam["latent_factor"] * 3 * latent + fam["shared"] * 3 * d
        router_params = (d + 1) * fam["experts"] * fam["latent_factor"]
        out.update(
            moe_ffn_hidden_size=_round((budget - router_params) / per_width, EXPERT_MULTIPLE),
            num_moe_experts=fam["experts"] * fam["latent_factor"],
            moe_router_topk=fam["topk"] * fam["latent_factor"],
            moe_latent_size=latent if fam["latent_factor"] > 1 else 0,
            active_experts=active_experts,
        )
    return out


def parameter_ledger(rung_name: str, family: str, *, num_moe_experts: int | None = None, vocab_size: int = VOCAB_SIZE) -> dict[str, int]:
    """Analytical total / active / embedding parameter counts (tied embeddings)."""
    s = shape(rung_name, family)
    d, layers = s["hidden_size"], s["num_layers"]
    embedding = vocab_size * d
    attention = _attention_params(s)
    if not s["experts"]:
        ffn_total = ffn_active = 3 * d * s["ffn_hidden_size"]
    else:
        experts = num_moe_experts or s["num_moe_experts"]
        width = s["moe_latent_size"] or d
        per_expert = 3 * width * s["moe_ffn_hidden_size"]
        shared = s["shared"] * 3 * d * s["moe_ffn_hidden_size"]
        proj = 2 * d * s["moe_latent_size"] if s["moe_latent_size"] else 0
        router = d * experts  # the expert bias is a buffer, not a parameter
        ffn_total = experts * per_expert + shared + proj + router
        ffn_active = s["moe_router_topk"] * per_expert + shared + proj + router
    return {
        "embedding": embedding,
        "active_non_embedding": layers * (attention + ffn_active) + d,
        "total_non_embedding": layers * (attention + ffn_total) + d,
        "total": layers * (attention + ffn_total) + d + embedding,
    }


def _stage3_layer_spec(config: "Stage3GPTModelProvider"):
    if config.num_moe_experts and config.expert_backend == "torch":
        return with_torch_grouped_experts(default_layer_spec)(config)
    return default_layer_spec(config)


@dataclass
class Stage3GPTModelProvider(GPTModelProvider):
    """GPT provider with a switch for the expert linears.

    ``expert_backend="torch"`` runs each expert linear as one ``torch._grouped_mm``
    over a stacked weight (no per-expert host work); ``"te"`` keeps TE's GroupedLinear.
    """

    expert_backend: str = "torch"


def _model(s: dict[str, int]) -> GPTModelProvider:
    moe = {}
    if s["experts"]:
        moe = dict(
            num_moe_experts=s["num_moe_experts"],
            moe_ffn_hidden_size=s["moe_ffn_hidden_size"],
            moe_router_topk=s["moe_router_topk"],
            moe_layer_freq=1,
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=True,
            moe_permute_fusion=True,
            moe_router_dtype="fp32",
            moe_router_fusion=True,
            moe_aux_loss_coeff=0.0,
            moe_z_loss_coeff=0.0,
        )
        if s["shared"]:
            moe["moe_shared_expert_intermediate_size"] = s["shared"] * s["moe_ffn_hidden_size"]
        if s["moe_latent_size"]:
            moe["moe_latent_size"] = s["moe_latent_size"]
        if s["shared"]:
            # DeepSeek-V3 style: sigmoid scores, aux-loss-free expert-bias balancing.
            moe.update(
                moe_router_score_function="sigmoid",
                moe_router_enable_expert_bias=True,
                moe_router_bias_update_rate=1e-3,
                moe_router_load_balancing_type="seq_aux_loss",
                moe_aux_loss_coeff=1e-4,
            )
        else:
            # Stage 2 Qwen3 recipe: softmax router with a global auxiliary loss.
            moe.update(moe_router_score_function="softmax", moe_router_load_balancing_type="global_aux_loss", moe_aux_loss_coeff=1e-3)
    provider = Stage3GPTModelProvider(
        transformer_layer_spec=_stage3_layer_spec,
        num_layers=s["num_layers"],
        hidden_size=s["hidden_size"],
        ffn_hidden_size=s["ffn_hidden_size"],
        num_attention_heads=s["num_attention_heads"],
        num_query_groups=s["num_query_groups"],
        kv_channels=s["hidden_size"] // s["num_attention_heads"],
        vocab_size=VOCAB_SIZE,
        should_pad_vocab=False,
        seq_length=SEQ_LENGTH,
        position_embedding_type="rope",
        rotary_base=500000,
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
        use_mup=True,
        mup_base_hidden_size=MUP_BASE_HIDDEN,
        init_method_std=0.02,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
        transformer_impl="transformer_engine",
        attention_backend="fused",  # must agree with the runtime NVTE_*_ATTN variables
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=True,
        # Measured on 1 H100 at R1 (docs/stage3/readiness.md), loss unchanged: TE's in-place
        # parallel CE avoids the FP32 logits copy (79 -> 45 GB at MBS 8); SwiGLU/RoPE/router fusions.
        cross_entropy_fusion_impl="te",
        bias_activation_fusion=True,
        apply_rope_fusion=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        **moe,
    )
    if s["experts"]:
        provider.register_pre_wrap_hook(_router_on_adam)
    return provider


def _router_on_adam(model: list) -> list:
    """Pre-wrap hook: tag router weights so Muon leaves them to Adam at the decoupled LR.

    Megatron's Muon sends every 2-D non-embedding weight to Muon, routers
    included, and forbids an ``optimizer`` key in param overrides. Its Adam
    predicate, the decoupled-LR key, the muP exclusions and the layer-wise
    buffer split all read ``is_embedding_or_output_parameter``, so the tag
    gives the router exactly the embedding's treatment.
    """
    for chunk in model:
        for name, param in chunk.named_parameters():
            if name.endswith("router.weight"):
                param.is_embedding_or_output_parameter = True
    return model


@dataclass
class Stage3OptimizerOverrides(OptimizerConfigOverrideProvider):
    """Bridge defaults plus no weight decay on the router."""

    def build_config_overrides(self, context: OptimizerConfigOverrideProviderContext):
        overrides = super().build_config_overrides(context) or {}
        overrides[ParamKey(name="*router.weight")] = {"wd_mult": 0.0}
        return overrides


def stage3_config(rung_name: str, family: str) -> ConfigContainer:
    s = shape(rung_name, family)
    cfg = vanilla_gpt_pretrain_config()
    cfg.model = _model(s)
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"  # set per arm by the data manifest
    cfg.tokenizer.vocab_size = VOCAB_SIZE
    cfg.dataset.seq_length = SEQ_LENGTH
    cfg.train.micro_batch_size = 8  # fastest at R1 for moe/qwen3moe/dense; latent_moe is within 4% at 4
    cfg.train.global_batch_size = 256  # about 1M tokens per step
    cfg.mixed_precision = MixedPrecisionConfig(
        bf16=True, params_dtype=torch.bfloat16, pipeline_dtype=torch.bfloat16, autocast_enabled=False, grad_reduce_in_fp32=True
    )
    opt = cfg.optimizer
    opt.optimizer = "dist_muon"
    opt.lr = 2e-2  # Muon matrices and Adam norms; bracketed in P1
    opt.min_lr = 2e-4
    opt.decoupled_lr = 3e-3  # Adam on the tied embedding/output and the router
    opt.decoupled_min_lr = 3e-5
    opt.weight_decay = 0.1
    opt.clip_grad = 1.0
    opt.bf16 = True
    opt.muon_momentum = 0.95
    # unit_rms_norm keeps Muon's per-step change width-independent (muP-correct);
    # "spectral" with lr 2e-2 would move every weight by about lr per step.
    opt.muon_scale_mode = "unit_rms_norm"
    opt.muon_scalar_optimizer = "adam"
    opt.adam_beta1, opt.adam_beta2, opt.adam_eps = 0.9, 0.95, 1e-8
    opt.use_distributed_optimizer = False
    opt.use_precision_aware_optimizer = False
    opt.main_grads_dtype = torch.float32
    opt.main_params_dtype = torch.float32
    opt.exp_avg_dtype = torch.float32
    opt.exp_avg_sq_dtype = torch.float32
    # Muon requires the non-sharded optimizer path and no param-gather overlap.
    cfg.ddp.use_distributed_optimizer = False
    cfg.ddp.overlap_param_gather = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.optimizer_config_override_provider = Stage3OptimizerOverrides()
    sch = cfg.scheduler
    sch.lr_decay_style = "WSD"
    sch.lr_wsd_decay_style = "minus_sqrt"
    sch.lr_warmup_iters = 200
    sch.start_weight_decay = sch.end_weight_decay = 0.1
    sch.weight_decay_incr_style = "constant"
    return cfg


def _make(rung_name: str, family: str):
    def _recipe() -> ConfigContainer:
        return stage3_config(rung_name, family)

    name = f"stage3_{family}_{rung_name}_pretrain_config"
    _recipe.__name__ = _recipe.__qualname__ = name
    _recipe.__doc__ = f"Stage 3 {family} proxy at rung {rung_name} ({RUNGS[rung_name]['target_active']:,} active non-embedding)."
    return name, _recipe


STAGE3_RECIPES = dict(_make(r, f) for r in RUNGS for f in FAMILIES)
