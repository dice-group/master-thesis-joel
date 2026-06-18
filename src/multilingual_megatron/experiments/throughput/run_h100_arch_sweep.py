#!/usr/bin/env python3
"""Run per-architecture H100 throughput sweeps from pipeline profiles.

The sweep materializes temporary resolved pipeline configs under the output
directory, then launches the normal pipeline train stage for one run/candidate
at a time. This keeps all tokenizer/data lineage in the existing pipeline while
allowing small hardware-tuning overrides without committing dozens of profiles.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from multilingual_megatron.repo import find_repo_root

REPO_ROOT = find_repo_root(Path(__file__))
SRC_ROOT = REPO_ROOT / "src"
for _path in (str(SRC_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from multilingual_megatron.pipeline.runtime import _deep_merge, _load_pipeline_config, _resolve_profile


def _pipeline_env(repo_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo_root / 'src'}:{repo_root}:{env.get('PYTHONPATH', '')}"
    return env


T1_RUN_IDS = [
    "dense_gpt_fair_t1",
    "generic_moe_fair_t1",
    "qwen3_dense_fair_t1",
    "qwen3_30b_a3b_moe_fair_t1",
    "qwen3_235b_a22b_moe_fair_t1",
    "gemma3_fair_t1",
    "nemotron_hybrid_fair_t1",
    "kimi_k25_mla_moe_fair_t1",
    "deepseek_v3_mla_moe_mtp_fair_t1",
]

T15_RUN_IDS = [
    "dense_gpt_fair_t15",
    "generic_moe_fair_t15",
    "qwen3_dense_fair_t15",
    "qwen3_30b_a3b_moe_fair_t15",
    "qwen3_235b_a22b_moe_fair_t15",
    "gemma3_fair_t15",
    "nemotron_hybrid_fair_t15",
    "kimi_k25_mla_moe_fair_t15",
    "deepseek_v3_mla_moe_mtp_fair_t15",
]

RUN_IDS_BY_TIER = {
    "t1": T1_RUN_IDS,
    "t15": T15_RUN_IDS,
}

DEFAULT_BRIDGE_TRAIN_PYTHON = "/local/joeldag/miniconda3/envs/bridge-train/bin/python"
DEFAULT_BRIDGE_TRAIN_PREFIX = "/local/joeldag/miniconda3/envs/bridge-train"

SELECTED_MICRO_BATCH = {
    "dense_gpt_fair_t1": 16,
    "generic_moe_fair_t1": 16,
    "qwen3_dense_fair_t1": 8,
    "qwen3_30b_a3b_moe_fair_t1": 16,
    "qwen3_235b_a22b_moe_fair_t1": 16,
    "gemma3_fair_t1": 8,
    "nemotron_hybrid_fair_t1": 8,
    "kimi_k25_mla_moe_fair_t1": 8,
    "deepseek_v3_mla_moe_mtp_fair_t1": 8,
    "dense_gpt_fair_t15": 1,
    "generic_moe_fair_t15": 1,
    "qwen3_dense_fair_t15": 1,
    "qwen3_30b_a3b_moe_fair_t15": 1,
    "qwen3_235b_a22b_moe_fair_t15": 1,
    "gemma3_fair_t15": 1,
    "nemotron_hybrid_fair_t15": 1,
    "kimi_k25_mla_moe_fair_t15": 1,
    "deepseek_v3_mla_moe_mtp_fair_t15": 1,
}


@dataclass(frozen=True)
class Candidate:
    name: str
    global_batch_size: int
    micro_batch_mode: str = "selected"
    micro_batch_overrides: dict[str, int] = field(default_factory=dict)
    seq_length: int = 4096
    extra_overrides: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    description: str = ""

    def micro_batch_size(self, run_id: str) -> int:
        if run_id in self.micro_batch_overrides:
            return int(self.micro_batch_overrides[run_id])
        if self.micro_batch_mode == "selected":
            if run_id not in SELECTED_MICRO_BATCH:
                raise KeyError(f"No selected micro-batch configured for run {run_id!r}")
            return SELECTED_MICRO_BATCH[run_id]
        return int(self.micro_batch_mode)


def _h2048_fa3_moe_candidate(
    *,
    layers: int,
    experts: int,
    micro_batch_size: int,
    dense_ffn: int = 8192,
    expert_ffn: int,
    suffix: str = "",
    recompute_modules: tuple[str, ...] = (),
    additional_overrides: tuple[str, ...] = (),
) -> Candidate:
    name = (
        f"moe_h2048_l{layers}_e{experts}_mbs{micro_batch_size}_gbs{micro_batch_size * 16}"
        f"_ffn{dense_ffn}_expert{expert_ffn}_fp8_attn_flash{suffix}"
    )
    extra_overrides = [
        "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
        f"model.num_layers={layers}",
        "model.hidden_size=2048",
        f"model.ffn_hidden_size={dense_ffn}",
        f"model.moe_ffn_hidden_size={expert_ffn}",
        "model.num_attention_heads=32",
        "model.num_query_groups=16",
        f"model.num_moe_experts={experts}",
        "model.moe_router_topk=1",
        "model.moe_grouped_gemm=true",
        "model.moe_permute_fusion=true",
        "model.moe_router_fusion=false",
        "model.moe_per_layer_logging=false",
        "model.moe_router_padding_for_fp8=false",
        "model.moe_router_dtype=fp32",
        "model.moe_expert_capacity_factor=null",
        "model.moe_pad_expert_input_to_capacity=false",
        "model.expert_model_parallel_size=1",
        "model.tensor_model_parallel_size=1",
        "model.pipeline_model_parallel_size=1",
        "model.context_parallel_size=1",
        "model.bias_activation_fusion=false",
        "model.bias_dropout_fusion=true",
        "model.persist_layer_norm=true",
        "model.apply_rope_fusion=true",
        "model.masked_softmax_fusion=true",
        "model.cross_entropy_loss_fusion=true",
        "model.cross_entropy_fusion_impl=te",
        "model.gradient_accumulation_fusion=true",
        "model.attention_backend=flash",
        "profiling.use_pytorch_profiler=false",
        "train.manual_gc=true",
        "train.manual_gc_interval=100",
    ]
    if recompute_modules:
        module_list = ",".join(f"'{module}'" for module in recompute_modules)
        extra_overrides.extend(
            (
                "model.recompute_granularity=selective",
                f"model.recompute_modules=[{module_list}]",
            )
        )
    extra_overrides.extend(additional_overrides)
    return Candidate(
        name=name,
        global_batch_size=micro_batch_size * 16,
        micro_batch_overrides={"generic_moe_fair_t15": micro_batch_size},
        seq_length=2048,
        env={
            "BRIDGE_PREFER_VENV_CUDA_LIBS": "1",
            "NVTE_DEBUG": "1",
            "NVTE_DEBUG_LEVEL": "2",
            "NVTE_FLASH_ATTN": "1",
            "NVTE_FUSED_ATTN": "0",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=tuple(extra_overrides),
        description=(
            f"H100 h2048/l{layers}/e{experts}/top1, dense FFN {dense_ffn}, expert FFN "
            f"{expert_ffn}, FP8+FA3, MBS={micro_batch_size}"
            + (f", selective recompute={recompute_modules}." if recompute_modules else ".")
        ),
    )


DEFAULT_CANDIDATES = [
    Candidate(
        name="gbs32_selected_mbs",
        global_batch_size=32,
        description="Current per-architecture local H100 setting.",
    ),
    Candidate(
        name="gbs64_selected_mbs",
        global_batch_size=64,
        description="Larger optimizer batch with same per-model microbatch.",
    ),
    Candidate(
        name="gbs128_selected_mbs",
        global_batch_size=128,
        description="Even larger optimizer batch; tests accumulation overhead.",
    ),
    Candidate(
        name="gbs32_no_recompute",
        global_batch_size=32,
        extra_overrides=("model.recompute_modules=[]",),
        description="Disable activation recompute/checkpointing where memory allows.",
    ),
    Candidate(
        name="seq2048_gbs64_selected_mbs",
        global_batch_size=64,
        seq_length=2048,
        description="Shorter-context throughput probe using the same tokenized prefixes.",
    ),
]

KERNEL_PROBES = [
    Candidate(
        name="h100_attn_fused_clean_env",
        global_batch_size=32,
        env={
            "NVTE_DISABLE_NVRTC": "1",
            "NVTE_DEBUG": "1",
            "NVTE_DEBUG_LEVEL": "2",
            "NVTE_FLASH_ATTN": "0",
            "NVTE_FUSED_ATTN": "1",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=("model.attention_backend=fused",),
        description="Probe TE fused attention under the clean bridge-train CUDA12 environment.",
    ),
    Candidate(
        name="h100_attn_auto_clean_env",
        global_batch_size=32,
        env={
            "NVTE_DISABLE_NVRTC": "1",
            "NVTE_DEBUG": "1",
            "NVTE_DEBUG_LEVEL": "2",
            "NVTE_FLASH_ATTN": "0",
            "NVTE_FUSED_ATTN": "1",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=("model.attention_backend=auto",),
        description="Probe TE auto attention under the clean bridge-train CUDA12 environment.",
    ),
    Candidate(
        name="h100_seq2048_gbs64_mbs32",
        global_batch_size=64,
        micro_batch_overrides={
            "dense_gpt_fair_t1": 32,
            "generic_moe_fair_t1": 32,
        },
        seq_length=2048,
        description="Increase per-step work at shorter context to test small-kernel overhead.",
    ),
    Candidate(
        name="h100_seq2048_gbs64_mbs64",
        global_batch_size=64,
        micro_batch_overrides={
            "dense_gpt_fair_t1": 64,
            "generic_moe_fair_t1": 64,
        },
        seq_length=2048,
        description="Maximal single-step microbatch probe at seq=2048 for T1 dense/MoE.",
    ),
    Candidate(
        name="h100_seq2048_gbs128_mbs64",
        global_batch_size=128,
        micro_batch_overrides={
            "dense_gpt_fair_t1": 64,
            "generic_moe_fair_t1": 64,
        },
        seq_length=2048,
        description="Same large microbatch with one accumulation step for GBS=128.",
    ),
    Candidate(
        name="h100_moe_fusions",
        global_batch_size=32,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
        ),
        description="Enable grouped GEMM and permutation fusion for local H100 MoE probes.",
    ),
    Candidate(
        name="h100_moe_fusions_seq2048_mbs32",
        global_batch_size=64,
        micro_batch_overrides={
            "generic_moe_fair_t1": 32,
        },
        seq_length=2048,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
        ),
        description="Combine optimized MoE kernels with the higher-work seq=2048 microbatch probe.",
    ),
    Candidate(
        name="attn_auto_fused_env",
        global_batch_size=32,
        env={
            "NVTE_FLASH_ATTN": "0",
            "NVTE_FUSED_ATTN": "1",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=("model.attention_backend=auto",),
        description="Probe TE auto/fused attention path on this host.",
    ),
    Candidate(
        name="attn_flash_env",
        global_batch_size=32,
        env={
            "NVTE_FLASH_ATTN": "1",
            "NVTE_FUSED_ATTN": "0",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=("model.attention_backend=flash",),
        description="Probe FlashAttention path on this host.",
    ),
    Candidate(
        name="masked_softmax_fusion",
        global_batch_size=32,
        extra_overrides=("model.masked_softmax_fusion=true",),
        description="Probe fused masked softmax while keeping the conservative attention backend.",
    ),
    Candidate(
        name="grad_accum_fusion",
        global_batch_size=32,
        extra_overrides=("model.gradient_accumulation_fusion=true",),
        description="Probe fused weight-gradient accumulation; requires Apex extension.",
    ),
    Candidate(
        name="fusions_on",
        global_batch_size=32,
        extra_overrides=(
            "model.masked_softmax_fusion=true",
            "model.gradient_accumulation_fusion=true",
        ),
        description="Probe both softmax and gradient-accumulation fusion flags.",
    ),
    Candidate(
        name="gbs32_mbs2_safe_dense_paths",
        global_batch_size=32,
        micro_batch_overrides={
            "dense_gpt_fair_t15": 2,
            "qwen3_dense_fair_t15": 2,
            "qwen3_235b_a22b_moe_fair_t15": 2,
            "gemma3_fair_t15": 2,
            "nemotron_hybrid_fair_t15": 2,
        },
        description="Raise microbatch only for T1.5 runs with enough observed H100 memory headroom.",
    ),
    Candidate(
        name="gbs64_mbs2_safe_dense_paths",
        global_batch_size=64,
        micro_batch_overrides={
            "dense_gpt_fair_t15": 2,
            "qwen3_dense_fair_t15": 2,
            "qwen3_235b_a22b_moe_fair_t15": 2,
            "gemma3_fair_t15": 2,
            "nemotron_hybrid_fair_t15": 2,
        },
        description="Same safe microbatch increase with a larger global batch.",
    ),
    Candidate(
        name="attn_auto_fused_mbs2_safe_paths",
        global_batch_size=32,
        env={
            "NVTE_FLASH_ATTN": "0",
            "NVTE_FUSED_ATTN": "1",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=("model.attention_backend=auto",),
        micro_batch_overrides={
            "dense_gpt_fair_t15": 2,
            "generic_moe_fair_t15": 2,
            "qwen3_dense_fair_t15": 2,
            "qwen3_30b_a3b_moe_fair_t15": 2,
            "qwen3_235b_a22b_moe_fair_t15": 2,
            "gemma3_fair_t15": 2,
            "nemotron_hybrid_fair_t15": 2,
        },
        description="Combine TE auto/fused attention with MBS=2 for paths with observed memory headroom.",
    ),
    Candidate(
        name="attn_auto_fused_mbs4_dense_paths",
        global_batch_size=32,
        env={
            "NVTE_FLASH_ATTN": "0",
            "NVTE_FUSED_ATTN": "1",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=("model.attention_backend=auto",),
        micro_batch_overrides={
            "dense_gpt_fair_t15": 4,
            "qwen3_dense_fair_t15": 4,
        },
        description="Probe more aggressive MBS=4 only on dense paths after TE auto/fused reduced memory.",
    ),
]

H100_600M_MOE_PROBES = [
    Candidate(
        name="moe600_mbs1_gbs16_baseline",
        global_batch_size=16,
        micro_batch_overrides={"generic_moe_fair_t15": 1},
        seq_length=2048,
        description="600M Generic Switch-MoE baseline at MBS=1, GBS=16.",
    ),
    Candidate(
        name="moe600_mbs2_gbs32_baseline",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        description="600M Generic Switch-MoE baseline at MBS=2, GBS=32.",
    ),
    Candidate(
        name="moe600_mbs4_gbs32_baseline",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 4},
        seq_length=2048,
        description="600M Generic Switch-MoE fit probe at MBS=4, GBS=32.",
    ),
    Candidate(
        name="moe600_mbs3_gbs48_moe_fusions",
        global_batch_size=48,
        micro_batch_overrides={"generic_moe_fair_t15": 3},
        seq_length=2048,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
        ),
        description="A40-style useful-work push: MBS=3 with MoE fusions.",
    ),
    Candidate(
        name="moe600_mbs3_gbs48_clean_bf16",
        global_batch_size=48,
        micro_batch_overrides={"generic_moe_fair_t15": 3},
        seq_length=2048,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Clean BF16 MBS=3 row: no profiler and no MoE per-layer logging.",
    ),
    Candidate(
        name="moe600_mbs4_gbs64_moe_fusions",
        global_batch_size=64,
        micro_batch_overrides={"generic_moe_fair_t15": 4},
        seq_length=2048,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
        ),
        description="A40-style useful-work push: MBS=4 with MoE fusions.",
    ),
    Candidate(
        name="moe600_mbs4_gbs64_clean_te_ce",
        global_batch_size=64,
        micro_batch_overrides={"generic_moe_fair_t15": 4},
        seq_length=2048,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="MBS=4 memory-fit probe with TE cross entropy and clean MoE runtime logging.",
    ),
    Candidate(
        name="moe600_mbs4_gbs64_clean_native_ce_recompute",
        global_batch_size=64,
        micro_batch_overrides={"generic_moe_fair_t15": 4},
        seq_length=2048,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=native",
            "model.recompute_granularity=selective",
            "model.recompute_modules=['moe_act']",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="MBS=4 fit probe with selective MoE activation recompute if TE CE is not usable.",
    ),
    Candidate(
        name="moe600_mbs4_gbs64_fp8_delayed",
        global_batch_size=64,
        micro_batch_overrides={"generic_moe_fair_t15": 4},
        seq_length=2048,
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="MBS=4 H100 FP8 delayed-scaling probe.",
    ),
    Candidate(
        name="moe600_mbs5_gbs80_fp8_delayed",
        global_batch_size=80,
        micro_batch_overrides={"generic_moe_fair_t15": 5},
        seq_length=2048,
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="MBS=5 H100 FP8 delayed-scaling fit probe.",
    ),
    Candidate(
        name="moe600_mbs3_gbs48_fp8_delayed",
        global_batch_size=48,
        micro_batch_overrides={"generic_moe_fair_t15": 3},
        seq_length=2048,
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Best fitting row with H100 FP8 delayed scaling.",
    ),
    Candidate(
        name="moe600_mbs3_gbs48_cuda_graph_te",
        global_batch_size=48,
        micro_batch_overrides={"generic_moe_fair_t15": 3},
        seq_length=2048,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.cuda_graph_impl=transformer_engine",
            "model.use_te_rng_tracker=true",
            "model.cuda_graph_scope=['attn','moe_router','moe_preprocess']",
            "model.cuda_graph_warmup_steps=3",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Partial TE CUDA Graph probe for the best MBS=3 row.",
    ),
    Candidate(
        name="moe600_mbs2_gbs64_moe_fusions",
        global_batch_size=64,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
        ),
        description="Keep MBS=2 but increase accumulation to test overhead amortization.",
    ),
    Candidate(
        name="moe600_mbs2_gbs32_grouped_gemm",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        extra_overrides=("model.moe_grouped_gemm=true",),
        description="Isolate grouped GEMM for 600M Generic Switch-MoE.",
    ),
    Candidate(
        name="moe600_mbs2_gbs32_permute_fusion",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        extra_overrides=("model.moe_permute_fusion=true",),
        description="Isolate MoE permutation fusion for 600M Generic Switch-MoE.",
    ),
    Candidate(
        name="moe600_mbs2_gbs32_moe_fusions",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
        ),
        description="Enable grouped GEMM and permutation fusion for 600M Generic Switch-MoE.",
    ),
    Candidate(
        name="moe600_mbs2_gbs32_moe_fusions_gaf",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.gradient_accumulation_fusion=true",
        ),
        description="MoE fusions plus gradient accumulation fusion at MBS=2.",
    ),
    Candidate(
        name="moe600_mbs2_gbs32_moe_fusions_torch_profile",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "profiling.use_pytorch_profiler=true",
            "profiling.profile_step_start=6",
            "profiling.profile_step_end=8",
            "profiling.profile_ranks=[0]",
            "profiling.pytorch_profiler_collect_shapes=false",
            "profiling.pytorch_profiler_collect_callstack=false",
        ),
        description="Best short-run MoE fusion config with PyTorch profiler active on rank 0.",
    ),
    Candidate(
        name="moe600_mbs3_gbs48_moe_fusions_torch_profile",
        global_batch_size=48,
        micro_batch_overrides={"generic_moe_fair_t15": 3},
        seq_length=2048,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "profiling.use_pytorch_profiler=true",
            "profiling.profile_step_start=6",
            "profiling.profile_step_end=8",
            "profiling.profile_ranks=[0]",
            "profiling.pytorch_profiler_collect_shapes=false",
            "profiling.pytorch_profiler_collect_callstack=false",
        ),
        description="Best MBS=3/GBS=48 MoE fusion row with PyTorch profiler active on rank 0.",
    ),
    Candidate(
        name="moe600_mbs2_gbs64_moe_fusions_gaf",
        global_batch_size=64,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.gradient_accumulation_fusion=true",
        ),
        description="Same fused row with more accumulation to test overhead amortization.",
    ),
    Candidate(
        name="moe600_mbs4_gbs64_moe_fusions_gaf",
        global_batch_size=64,
        micro_batch_overrides={"generic_moe_fair_t15": 4},
        seq_length=2048,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.gradient_accumulation_fusion=true",
        ),
        description="Aggressive MBS=4 fused fit/MFU probe.",
    ),
    Candidate(
        name="moe600_mbs2_gbs32_moe_fusions_attn_auto",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        env={
            "NVTE_FLASH_ATTN": "0",
            "NVTE_FUSED_ATTN": "1",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=(
            "model.attention_backend=auto",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
        ),
        description="MoE fusions with Transformer Engine auto/fused attention.",
    ),
    Candidate(
        name="moe600_mbs2_gbs32_moe_fusions_attn_flash",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        env={
            "NVTE_FLASH_ATTN": "1",
            "NVTE_FUSED_ATTN": "0",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=(
            "model.attention_backend=flash",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
        ),
        description="MoE fusions with FlashAttention if supported by the environment.",
    ),
    Candidate(
        name="moe600_mbs2_gbs32_moe_fusions_no_recompute",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        extra_overrides=(
            "model.recompute_modules=[]",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
        ),
        description="Check whether disabling recompute improves full-step MFU.",
    ),
    Candidate(
        name="moe600_mbs2_gbs32_moe_fusions_distopt",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "ddp.use_distributed_optimizer=true",
            "optimizer.use_distributed_optimizer=true",
        ),
        description="Test distributed optimizer memory/runtime behavior even on one visible H100.",
    ),
    Candidate(
        name="moe600_seq4096_mbs1_gbs16_moe_fusions_gaf",
        global_batch_size=16,
        micro_batch_overrides={"generic_moe_fair_t15": 1},
        seq_length=4096,
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.gradient_accumulation_fusion=true",
        ),
        description="4096-context transfer check for the best 2048-context fused recipe.",
    ),
]

LARGER_H100_MOE_PROBES = [
    Candidate(
        name="moe_h1536_l24_e4_mbs1_gbs16_fp8",
        global_batch_size=16,
        micro_batch_overrides={"generic_moe_fair_t15": 1},
        seq_length=2048,
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Larger H100 MoE: h=1536, layers=24, 4 larger experts, top1, FP8, MBS=1.",
    ),
    Candidate(
        name="moe_h1536_l24_e4_mbs2_gbs32_fp8",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Larger H100 MoE: h=1536, layers=24, 4 larger experts, top1, FP8, MBS=2.",
    ),
    Candidate(
        name="moe_h1536_l24_e4_mbs2_gbs32_fp8_torch_profile",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "profiling.use_pytorch_profiler=true",
            "profiling.profile_step_start=6",
            "profiling.profile_step_end=10",
            "profiling.profile_ranks=[0]",
            "profiling.pytorch_profiler_collect_shapes=false",
            "profiling.pytorch_profiler_collect_callstack=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Larger H100 MoE MBS=2 with rank-0 PyTorch profiler for kernel-family attribution.",
    ),
    Candidate(
        name="moe_h1536_l24_e4_mbs3_gbs48_fp8",
        global_batch_size=48,
        micro_batch_overrides={"generic_moe_fair_t15": 3},
        seq_length=2048,
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Larger H100 MoE: h=1536, layers=24, 4 larger experts, top1, FP8, MBS=3 fit probe.",
    ),
    Candidate(
        name="moe_h1536_l24_e4_mbs3_gbs48_fp8_router_fusion",
        global_batch_size=48,
        micro_batch_overrides={"generic_moe_fair_t15": 3},
        seq_length=2048,
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=true",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Best larger H100 MoE MBS=3 with TE router fusion enabled.",
    ),
    Candidate(
        name="moe_h1536_l24_e4_mbs3_gbs48_fp8_kernel_fusions",
        global_batch_size=48,
        micro_batch_overrides={"generic_moe_fair_t15": 3},
        seq_length=2048,
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "model.bias_activation_fusion=false",
            "model.bias_dropout_fusion=true",
            "model.persist_layer_norm=true",
            "model.apply_rope_fusion=true",
            "model.masked_softmax_fusion=true",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "model.gradient_accumulation_fusion=true",
            "model.attention_backend=auto",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Best larger H100 MoE MBS=3 with safe norm/CE/attention/residual fusions enabled.",
    ),
    Candidate(
        name="moe_h1536_l24_e4_mbs2_gbs32_fp8_kernel_fusions",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "model.bias_activation_fusion=false",
            "model.bias_dropout_fusion=true",
            "model.persist_layer_norm=true",
            "model.apply_rope_fusion=true",
            "model.masked_softmax_fusion=true",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "model.gradient_accumulation_fusion=true",
            "model.attention_backend=auto",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="MBS=2 fallback for the larger H100 MoE safe kernel-fusion probe.",
    ),
    Candidate(
        name="moe_h1536_l24_e4_mbs3_gbs48_fp8_kernel_fusions_cuda_graph_te",
        global_batch_size=48,
        micro_batch_overrides={"generic_moe_fair_t15": 3},
        seq_length=2048,
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "model.bias_activation_fusion=false",
            "model.bias_dropout_fusion=true",
            "model.persist_layer_norm=true",
            "model.apply_rope_fusion=true",
            "model.masked_softmax_fusion=true",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "model.gradient_accumulation_fusion=true",
            "model.attention_backend=auto",
            "model.cuda_graph_impl=transformer_engine",
            "model.use_te_rng_tracker=true",
            "model.cuda_graph_scope=['attn','moe_router','moe_preprocess']",
            "model.cuda_graph_warmup_steps=3",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Best larger H100 MoE safe-fusion row with partial TE CUDA Graph capture.",
    ),
    Candidate(
        name="moe_h1536_l24_e4_mbs3_gbs48_fp8_attn_auto_no_unfused",
        global_batch_size=48,
        micro_batch_overrides={"generic_moe_fair_t15": 3},
        seq_length=2048,
        env={
            "BRIDGE_PREFER_VENV_CUDA_LIBS": "1",
            "BRIDGE_SHADOW_CUDART13_WITH_CUDA12": "1",
            "NVTE_DEBUG": "1",
            "NVTE_DEBUG_LEVEL": "1",
            "NVTE_DISABLE_NVRTC": "1",
            "NVTE_FLASH_ATTN": "1",
            "NVTE_FUSED_ATTN": "1",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "model.bias_activation_fusion=false",
            "model.bias_dropout_fusion=true",
            "model.persist_layer_norm=true",
            "model.apply_rope_fusion=true",
            "model.masked_softmax_fusion=true",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "model.gradient_accumulation_fusion=true",
            "model.attention_backend=auto",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Safe-fusion MBS=3 with TE auto attention, flash/fused enabled, unfused disabled, and TE debug logs.",
    ),
    Candidate(
        name="moe_h1536_l24_e4_mbs3_gbs48_fp8_attn_fused",
        global_batch_size=48,
        micro_batch_overrides={"generic_moe_fair_t15": 3},
        seq_length=2048,
        env={
            "BRIDGE_PREFER_VENV_CUDA_LIBS": "1",
            "BRIDGE_SHADOW_CUDART13_WITH_CUDA12": "1",
            "NVTE_DEBUG": "1",
            "NVTE_DEBUG_LEVEL": "1",
            "NVTE_DISABLE_NVRTC": "1",
            "NVTE_FLASH_ATTN": "0",
            "NVTE_FUSED_ATTN": "1",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "model.bias_activation_fusion=false",
            "model.bias_dropout_fusion=true",
            "model.persist_layer_norm=true",
            "model.apply_rope_fusion=true",
            "model.masked_softmax_fusion=true",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "model.gradient_accumulation_fusion=true",
            "model.attention_backend=fused",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Safe-fusion MBS=3 with TE fused attention forced and unfused backend disabled.",
    ),
    Candidate(
        name="moe_h1536_l24_e4_mbs3_gbs48_fp8_attn_flash",
        global_batch_size=48,
        micro_batch_overrides={"generic_moe_fair_t15": 3},
        seq_length=2048,
        env={
            "BRIDGE_PREFER_VENV_CUDA_LIBS": "1",
            "NVTE_DEBUG": "1",
            "NVTE_DEBUG_LEVEL": "2",
            "NVTE_FLASH_ATTN": "1",
            "NVTE_FUSED_ATTN": "0",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "model.bias_activation_fusion=false",
            "model.bias_dropout_fusion=true",
            "model.persist_layer_norm=true",
            "model.apply_rope_fusion=true",
            "model.masked_softmax_fusion=true",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "model.gradient_accumulation_fusion=true",
            "model.attention_backend=flash",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Safe-fusion MBS=3 with FlashAttention forced and unfused backend disabled.",
    ),
    Candidate(
        name="moe_h1536_l24_e4_mbs4_gbs64_fp8_attn_flash",
        global_batch_size=64,
        micro_batch_overrides={"generic_moe_fair_t15": 4},
        seq_length=2048,
        env={
            "BRIDGE_PREFER_VENV_CUDA_LIBS": "1",
            "NVTE_DEBUG": "1",
            "NVTE_DEBUG_LEVEL": "2",
            "NVTE_FLASH_ATTN": "1",
            "NVTE_FUSED_ATTN": "0",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "model.bias_activation_fusion=false",
            "model.bias_dropout_fusion=true",
            "model.persist_layer_norm=true",
            "model.apply_rope_fusion=true",
            "model.masked_softmax_fusion=true",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "model.gradient_accumulation_fusion=true",
            "model.attention_backend=flash",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="MBS=4 version of the FA3 single-H100 h1536/l24/e4 profile.",
    ),
    Candidate(
        name="moe_h2048_l24_e4_mbs2_gbs32_ffn8192_expert12288_fp8_attn_flash",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        env={
            "BRIDGE_PREFER_VENV_CUDA_LIBS": "1",
            "NVTE_DEBUG": "1",
            "NVTE_DEBUG_LEVEL": "2",
            "NVTE_FLASH_ATTN": "1",
            "NVTE_FUSED_ATTN": "0",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=2048",
            "model.ffn_hidden_size=8192",
            "model.moe_ffn_hidden_size=12288",
            "model.num_attention_heads=32",
            "model.num_query_groups=16",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "model.bias_activation_fusion=false",
            "model.bias_dropout_fusion=true",
            "model.persist_layer_norm=true",
            "model.apply_rope_fusion=true",
            "model.masked_softmax_fusion=true",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "model.gradient_accumulation_fusion=true",
            "model.attention_backend=flash",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Width-first H100 MoE: h2048/l24/e4/top1, dense FFN 8192, expert FFN 12288, FP8+FA3, MBS=2.",
    ),
    Candidate(
        name="moe_h2048_l24_e4_mbs3_gbs48_ffn8192_expert12288_fp8_attn_flash",
        global_batch_size=48,
        micro_batch_overrides={"generic_moe_fair_t15": 3},
        seq_length=2048,
        env={
            "BRIDGE_PREFER_VENV_CUDA_LIBS": "1",
            "NVTE_DEBUG": "1",
            "NVTE_DEBUG_LEVEL": "2",
            "NVTE_FLASH_ATTN": "1",
            "NVTE_FUSED_ATTN": "0",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=2048",
            "model.ffn_hidden_size=8192",
            "model.moe_ffn_hidden_size=12288",
            "model.num_attention_heads=32",
            "model.num_query_groups=16",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "model.bias_activation_fusion=false",
            "model.bias_dropout_fusion=true",
            "model.persist_layer_norm=true",
            "model.apply_rope_fusion=true",
            "model.masked_softmax_fusion=true",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "model.gradient_accumulation_fusion=true",
            "model.attention_backend=flash",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Width-first H100 MoE: h2048/l24/e4/top1, dense FFN 8192, expert FFN 12288, FP8+FA3, MBS=3.",
    ),
    Candidate(
        name="moe_h2048_l24_e4_mbs4_gbs64_ffn8192_expert12288_fp8_attn_flash",
        global_batch_size=64,
        micro_batch_overrides={"generic_moe_fair_t15": 4},
        seq_length=2048,
        env={
            "BRIDGE_PREFER_VENV_CUDA_LIBS": "1",
            "NVTE_DEBUG": "1",
            "NVTE_DEBUG_LEVEL": "2",
            "NVTE_FLASH_ATTN": "1",
            "NVTE_FUSED_ATTN": "0",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=2048",
            "model.ffn_hidden_size=8192",
            "model.moe_ffn_hidden_size=12288",
            "model.num_attention_heads=32",
            "model.num_query_groups=16",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "model.bias_activation_fusion=false",
            "model.bias_dropout_fusion=true",
            "model.persist_layer_norm=true",
            "model.apply_rope_fusion=true",
            "model.masked_softmax_fusion=true",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "model.gradient_accumulation_fusion=true",
            "model.attention_backend=flash",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Width-first H100 MoE: h2048/l24/e4/top1, dense FFN 8192, expert FFN 12288, FP8+FA3, MBS=4.",
    ),
    Candidate(
        name="moe_h2048_l24_e4_mbs2_gbs32_ffn8192_expert8192_fp8_attn_flash",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        env={
            "BRIDGE_PREFER_VENV_CUDA_LIBS": "1",
            "NVTE_DEBUG": "1",
            "NVTE_DEBUG_LEVEL": "2",
            "NVTE_FLASH_ATTN": "1",
            "NVTE_FUSED_ATTN": "0",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=2048",
            "model.ffn_hidden_size=8192",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=32",
            "model.num_query_groups=16",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "model.bias_activation_fusion=false",
            "model.bias_dropout_fusion=true",
            "model.persist_layer_norm=true",
            "model.apply_rope_fusion=true",
            "model.masked_softmax_fusion=true",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "model.gradient_accumulation_fusion=true",
            "model.attention_backend=flash",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Width-first H100 MoE memory backoff: h2048/l24/e4/top1, dense FFN 8192, expert FFN 8192, FP8+FA3, MBS=2.",
    ),
    Candidate(
        name="moe_h2048_l24_e4_mbs3_gbs48_ffn8192_expert8192_fp8_attn_flash",
        global_batch_size=48,
        micro_batch_overrides={"generic_moe_fair_t15": 3},
        seq_length=2048,
        env={
            "BRIDGE_PREFER_VENV_CUDA_LIBS": "1",
            "NVTE_DEBUG": "1",
            "NVTE_DEBUG_LEVEL": "2",
            "NVTE_FLASH_ATTN": "1",
            "NVTE_FUSED_ATTN": "0",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=2048",
            "model.ffn_hidden_size=8192",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=32",
            "model.num_query_groups=16",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "model.bias_activation_fusion=false",
            "model.bias_dropout_fusion=true",
            "model.persist_layer_norm=true",
            "model.apply_rope_fusion=true",
            "model.masked_softmax_fusion=true",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "model.gradient_accumulation_fusion=true",
            "model.attention_backend=flash",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Width-first H100 MoE memory backoff: h2048/l24/e4/top1, dense FFN 8192, expert FFN 8192, FP8+FA3, MBS=3.",
    ),
    Candidate(
        name="moe_h2048_l24_e4_mbs4_gbs64_ffn8192_expert8192_fp8_attn_flash",
        global_batch_size=64,
        micro_batch_overrides={"generic_moe_fair_t15": 4},
        seq_length=2048,
        env={
            "BRIDGE_PREFER_VENV_CUDA_LIBS": "1",
            "NVTE_DEBUG": "1",
            "NVTE_DEBUG_LEVEL": "2",
            "NVTE_FLASH_ATTN": "1",
            "NVTE_FUSED_ATTN": "0",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=2048",
            "model.ffn_hidden_size=8192",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=32",
            "model.num_query_groups=16",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "model.bias_activation_fusion=false",
            "model.bias_dropout_fusion=true",
            "model.persist_layer_norm=true",
            "model.apply_rope_fusion=true",
            "model.masked_softmax_fusion=true",
            "model.cross_entropy_loss_fusion=true",
            "model.cross_entropy_fusion_impl=te",
            "model.gradient_accumulation_fusion=true",
            "model.attention_backend=flash",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Width-first H100 MoE memory backoff: h2048/l24/e4/top1, dense FFN 8192, expert FFN 8192, FP8+FA3, MBS=4.",
    ),
    _h2048_fa3_moe_candidate(
        layers=24,
        experts=4,
        micro_batch_size=4,
        expert_ffn=8192,
        suffix="_recompute_moe",
        recompute_modules=("moe",),
    ),
    _h2048_fa3_moe_candidate(layers=22, experts=4, micro_batch_size=4, expert_ffn=8192),
    _h2048_fa3_moe_candidate(layers=20, experts=4, micro_batch_size=4, expert_ffn=8192),
    _h2048_fa3_moe_candidate(layers=24, experts=4, micro_batch_size=3, expert_ffn=9216),
    _h2048_fa3_moe_candidate(layers=24, experts=4, micro_batch_size=3, expert_ffn=10240),
    _h2048_fa3_moe_candidate(layers=24, experts=4, micro_batch_size=3, expert_ffn=11264),
    _h2048_fa3_moe_candidate(layers=24, experts=3, micro_batch_size=3, expert_ffn=10240),
    _h2048_fa3_moe_candidate(layers=24, experts=3, micro_batch_size=3, expert_ffn=12288),
    _h2048_fa3_moe_candidate(layers=24, experts=2, micro_batch_size=3, expert_ffn=12288),
    _h2048_fa3_moe_candidate(layers=24, experts=2, micro_batch_size=3, expert_ffn=13312),
    _h2048_fa3_moe_candidate(layers=24, experts=2, micro_batch_size=3, expert_ffn=14336),
    _h2048_fa3_moe_candidate(layers=20, experts=2, micro_batch_size=4, expert_ffn=12288),
    _h2048_fa3_moe_candidate(layers=20, experts=2, micro_batch_size=4, expert_ffn=13312),
    _h2048_fa3_moe_candidate(layers=20, experts=2, micro_batch_size=4, expert_ffn=14336),
    _h2048_fa3_moe_candidate(layers=20, experts=2, micro_batch_size=4, expert_ffn=16384),
    _h2048_fa3_moe_candidate(
        layers=20,
        experts=2,
        micro_batch_size=4,
        expert_ffn=16384,
        suffix="_quality_diag",
        additional_overrides=(
            "dataset.split='98,2,0'",
            "validation.eval_interval=10",
            "validation.eval_iters=2",
            "model.moe_per_layer_logging=true",
        ),
    ),
    _h2048_fa3_moe_candidate(layers=24, experts=2, micro_batch_size=3, dense_ffn=9216, expert_ffn=12288),
    Candidate(
        name="moe_h1536_l24_e4_mbs3_gbs48_fp8_torch_profile",
        global_batch_size=48,
        micro_batch_overrides={"generic_moe_fair_t15": 3},
        seq_length=2048,
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "profiling.use_pytorch_profiler=true",
            "profiling.profile_step_start=6",
            "profiling.profile_step_end=10",
            "profiling.profile_ranks=[0]",
            "profiling.pytorch_profiler_collect_shapes=false",
            "profiling.pytorch_profiler_collect_callstack=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Larger H100 MoE MBS=3 with rank-0 PyTorch profiler for best-shape attribution.",
    ),
    Candidate(
        name="moe_h1536_l24_e6_mbs1_gbs16_fp8",
        global_batch_size=16,
        micro_batch_overrides={"generic_moe_fair_t15": 1},
        seq_length=2048,
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=6",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Larger H100 MoE: h=1536, layers=24, 6 larger experts, top1, FP8, MBS=1.",
    ),
    Candidate(
        name="moe_h1536_l24_e6_mbs2_gbs32_fp8",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=6",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=null",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Larger H100 MoE: h=1536, layers=24, 6 larger experts, top1, FP8, MBS=2.",
    ),
    Candidate(
        name="moe_h1536_l24_e4_mbs2_gbs32_fp8_cap125",
        global_batch_size=32,
        micro_batch_overrides={"generic_moe_fair_t15": 2},
        seq_length=2048,
        extra_overrides=(
            "mixed_precision=bf16_with_fp8_delayed_scaling_mixed",
            "model.num_layers=24",
            "model.hidden_size=1536",
            "model.ffn_hidden_size=4096",
            "model.moe_ffn_hidden_size=8192",
            "model.num_attention_heads=24",
            "model.num_query_groups=12",
            "model.num_moe_experts=4",
            "model.moe_router_topk=1",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
            "model.moe_router_fusion=false",
            "model.moe_per_layer_logging=false",
            "model.moe_router_padding_for_fp8=false",
            "model.moe_router_dtype=fp32",
            "model.moe_expert_capacity_factor=1.25",
            "model.moe_pad_expert_input_to_capacity=false",
            "model.expert_model_parallel_size=1",
            "model.tensor_model_parallel_size=1",
            "model.pipeline_model_parallel_size=1",
            "model.context_parallel_size=1",
            "profiling.use_pytorch_profiler=false",
            "train.manual_gc=true",
            "train.manual_gc_interval=100",
        ),
        description="Larger H100 MoE with 4 experts and capacity factor 1.25 without padding.",
    ),
]

NOCTUA2_A100_PROBES = [
    Candidate(
        name="noctua2_gbs64_mbs4",
        global_batch_size=64,
        micro_batch_mode="4",
        description="A100-safe larger global batch with the validated MBS=4 setting.",
    ),
    Candidate(
        name="noctua2_gbs128_mbs4",
        global_batch_size=128,
        micro_batch_mode="4",
        description="A100-safe large global batch to measure gradient-accumulation efficiency.",
    ),
    Candidate(
        name="noctua2_attn_auto_fused_mbs4",
        global_batch_size=64,
        micro_batch_mode="4",
        env={
            "NVTE_FLASH_ATTN": "0",
            "NVTE_FUSED_ATTN": "1",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=("model.attention_backend=auto",),
        description="Probe Transformer Engine fused attention on A100 with conservative MBS=4.",
    ),
    Candidate(
        name="noctua2_masked_softmax_mbs4",
        global_batch_size=64,
        micro_batch_mode="4",
        extra_overrides=("model.masked_softmax_fusion=true",),
        description="Probe fused masked softmax while retaining unfused attention.",
    ),
    Candidate(
        name="noctua2_moe_grouped_gemm_mbs4",
        global_batch_size=64,
        micro_batch_mode="4",
        extra_overrides=("model.moe_grouped_gemm=true",),
        description="Probe grouped GEMM for MoE layers on A100.",
    ),
    Candidate(
        name="noctua2_moe_permute_fusion_mbs4",
        global_batch_size=64,
        micro_batch_mode="4",
        extra_overrides=("model.moe_permute_fusion=true",),
        description="Probe MoE token permutation fusion on A100.",
    ),
    Candidate(
        name="noctua2_moe_fusions_mbs4",
        global_batch_size=64,
        micro_batch_mode="4",
        extra_overrides=(
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
        ),
        description="Probe grouped GEMM plus permutation fusion for MoE layers on A100.",
    ),
    Candidate(
        name="noctua2_deepseek_mtp_off_mbs4",
        global_batch_size=64,
        micro_batch_mode="4",
        extra_overrides=("model.mtp_num_layers=0",),
        description="Diagnostic: isolate DeepSeek MTP overhead on A100.",
    ),
    Candidate(
        name="noctua2_attn_auto_moe_fusions_mbs4",
        global_batch_size=64,
        micro_batch_mode="4",
        env={
            "NVTE_FLASH_ATTN": "0",
            "NVTE_FUSED_ATTN": "1",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=(
            "model.attention_backend=auto",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
        ),
        description="Probe TE fused attention plus MoE grouped GEMM/permutation fusion on A100.",
    ),
    Candidate(
        name="noctua2_attn_auto_fused_mbs8",
        global_batch_size=64,
        micro_batch_mode="8",
        env={
            "NVTE_FLASH_ATTN": "0",
            "NVTE_FUSED_ATTN": "1",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=("model.attention_backend=auto",),
        description="Probe whether TE fused attention makes MBS=8 viable on A100 dense paths.",
    ),
    Candidate(
        name="noctua2_attn_auto_moe_fusions_mbs8",
        global_batch_size=64,
        micro_batch_mode="8",
        env={
            "NVTE_FLASH_ATTN": "0",
            "NVTE_FUSED_ATTN": "1",
            "NVTE_UNFUSED_ATTN": "0",
        },
        extra_overrides=(
            "model.attention_backend=auto",
            "model.moe_grouped_gemm=true",
            "model.moe_permute_fusion=true",
        ),
        description="Probe whether fused attention plus MoE fusions allow MBS=8 for A100 MoE paths.",
    ),
]


def _slug(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "-" for ch in value).strip("-")


def _candidate_by_name(include_kernel_probes: bool) -> dict[str, Candidate]:
    candidates = list(DEFAULT_CANDIDATES)
    if include_kernel_probes:
        candidates.extend(KERNEL_PROBES)
    candidates.extend(H100_600M_MOE_PROBES)
    candidates.extend(LARGER_H100_MOE_PROBES)
    candidates.extend(NOCTUA2_A100_PROBES)
    return {candidate.name: candidate for candidate in candidates}


def _base_training_overrides(profile: dict[str, Any]) -> list[str]:
    training = profile.get("training", {})
    if not isinstance(training, dict):
        return []
    overrides = training.get("overrides", [])
    return [str(item) for item in overrides] if isinstance(overrides, list) else []


def _stage_output_dir(profile: dict[str, Any], key: str, fallback: str) -> str:
    cfg = profile.get(key, {})
    if isinstance(cfg, dict):
        value = str(cfg.get("output_dir", "")).strip()
        if value:
            return value
    return fallback


def _runtime_env(candidate: Candidate) -> dict[str, str]:
    bridge_train_env = _bridge_train_runtime_env()
    env = {
        "BRIDGE_LOG_THROUGHPUT": "1",
        "BRIDGE_THROUGHPUT_WINDOW_SIZE": "20",
        "BRIDGE_PREFER_VENV_CUDA_LIBS": "0",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "TMPDIR": "/local/joeldag/tmp",
        "TMP": "/local/joeldag/tmp",
        "TEMP": "/local/joeldag/tmp",
    }
    env.update(bridge_train_env)
    env.update(candidate.env)
    _maybe_shadow_cudart13_with_cuda12(env)
    return env


def _maybe_shadow_cudart13_with_cuda12(env: dict[str, str]) -> None:
    if str(env.get("BRIDGE_SHADOW_CUDART13_WITH_CUDA12", "")).strip() != "1":
        return
    prefix = _bridge_train_prefix()
    cuda12 = prefix / "lib" / "libcudart.so.12"
    if not cuda12.exists():
        return
    shadow_dir = Path(str(env.get("TMPDIR", "/local/joeldag/tmp"))) / "bridge_cuda12_runtime_shadow"
    shadow_dir.mkdir(parents=True, exist_ok=True)
    shadow = shadow_dir / "libcudart.so.13"
    if shadow.exists() or shadow.is_symlink():
        shadow.unlink()
    shadow.symlink_to(cuda12)
    for key in ("LD_LIBRARY_PATH", "LIBRARY_PATH"):
        existing = str(env.get(key, "")).strip()
        env[key] = f"{shadow_dir}:{existing}" if existing else str(shadow_dir)


def _bridge_train_python() -> str:
    value = os.environ.get("BRIDGE_TRAIN_PYTHON", DEFAULT_BRIDGE_TRAIN_PYTHON)
    path_value = Path(value)
    if not path_value.is_absolute() and (REPO_ROOT / path_value).exists():
        return str(REPO_ROOT / path_value)
    return value


def _bridge_train_prefix() -> Path:
    explicit = str(os.environ.get("BRIDGE_TRAIN_PREFIX", "")).strip()
    if explicit:
        return Path(explicit)
    python = Path(_bridge_train_python()).resolve()
    return python.parents[1] if len(python.parents) >= 2 else Path(DEFAULT_BRIDGE_TRAIN_PREFIX)


def _bridge_train_runtime_env() -> dict[str, str]:
    if str(os.environ.get("BRIDGE_RUNTIME_MODE", "")).strip().lower() == "container":
        env = {
            "BRIDGE_RUNTIME_MODE": "container",
            "BRIDGE_PREFER_VENV_CUDA_LIBS": "0",
            "PYTHONNOUSERSITE": "1",
        }
        python = Path(_bridge_train_python())
        if python.is_absolute():
            env["PATH"] = f"{python.parent}:${{PATH}}"
        return env

    prefix = _bridge_train_prefix()
    site_packages = sorted((prefix / "lib").glob("python*/site-packages"))
    lib_dirs = [prefix / "lib"]
    for site in site_packages:
        lib_dirs.extend(path for path in sorted(site.glob("nvidia/*/lib")) if path.is_dir())
        lib_dirs.extend(path for path in sorted(site.glob("transformer_engine/wheel_lib")) if path.is_dir())
    lib_path = ":".join(str(path) for path in lib_dirs if path.exists())
    return {
        "CONDA_DEFAULT_ENV": "bridge-train",
        "CONDA_PREFIX": str(prefix),
        "CUDA_HOME": str(prefix),
        "CUDA_PATH": str(prefix),
        "LD_LIBRARY_PATH": lib_path,
        "PATH": f"{prefix / 'bin'}:${{PATH}}",
        "PYTHONNOUSERSITE": "1",
    }


def _materialize_config(
    *,
    repo_root: Path,
    config_path: Path,
    base_profile_name: str,
    output_root: Path,
    run_id: str,
    candidate: Candidate,
    train_iters: int,
    log_interval: int,
) -> tuple[Path, str, Path]:
    config = _load_pipeline_config(config_path)
    base_profile = _resolve_profile(config, base_profile_name)
    candidate_slug = _slug(candidate.name)
    run_root = output_root / candidate_slug / run_id
    profile_name = f"h100_sweep_{candidate_slug}_{_slug(run_id)}"

    training_overrides = _base_training_overrides(base_profile)
    training_overrides.extend(candidate.extra_overrides)

    profile_override = {
        "output_root": str(run_root),
        "logs_dir": str(run_root / "logs"),
        "runtime": {
            "env": _runtime_env(candidate),
        },
        "sample": {
            "output_dir": _stage_output_dir(base_profile, "sample", str(run_root / "sampled")),
        },
        "tokenizer_training": {
            "output_dir": _stage_output_dir(base_profile, "tokenizer_training", str(run_root / "tokenizers")),
        },
        "tokenization": {
            "output_dir": _stage_output_dir(base_profile, "tokenization", str(run_root / "tokenized_megatron")),
        },
        "training": {
            "launcher": "python",
            "python_executable": _bridge_train_python(),
            "output_dir": str(run_root / "runs"),
            "seq_length": candidate.seq_length,
            "train": {
                "train_iters": train_iters,
                "global_batch_size": candidate.global_batch_size,
                "micro_batch_size": candidate.micro_batch_size(run_id),
                "log_interval": log_interval,
                "token_budget_tokens": "",
            },
            "eval": {
                "eval_interval": train_iters,
                "eval_iters": 0,
            },
            "overrides": training_overrides,
        },
        "benchmark": {
            "output_dir": str(run_root / "benchmarks"),
        },
        "summary": {
            "summary_csv": str(run_root / "summary.csv"),
            "gate_json": str(run_root / "gate.json"),
        },
    }

    resolved_profile = _deep_merge(base_profile, profile_override)
    for run in resolved_profile["training"].get("runs", []):
        if not isinstance(run, dict):
            continue
        run_id_value = str(run.get("id", ""))
        run_train = run.get("train", {})
        if not isinstance(run_train, dict):
            run_train = {}
        run_train["micro_batch_size"] = candidate.micro_batch_size(run_id_value)
        run["train"] = run_train

    sweep_config = {
        "schema_version": config.get("schema_version", 1),
        "defaults": {},
        "profiles": {profile_name: resolved_profile},
    }
    config_out = run_root / "sweep_config.json"
    config_out.parent.mkdir(parents=True, exist_ok=True)
    config_out.write_text(json.dumps(sweep_config, indent=2) + "\n", encoding="utf-8")
    return config_out, profile_name, run_root


def _materialize_batch_config(
    *,
    repo_root: Path,
    config_path: Path,
    base_profile_name: str,
    output_root: Path,
    run_ids: list[str],
    candidate: Candidate,
    train_iters: int,
    log_interval: int,
) -> tuple[Path, str, Path]:
    config = _load_pipeline_config(config_path)
    base_profile = _resolve_profile(config, base_profile_name)
    candidate_slug = _slug(candidate.name)
    run_root = output_root / candidate_slug
    profile_name = f"h100_sweep_{candidate_slug}"

    training_overrides = _base_training_overrides(base_profile)
    training_overrides.extend(candidate.extra_overrides)

    all_runs = base_profile.get("training", {}).get("runs", [])
    if not isinstance(all_runs, list):
        raise SystemExit(f"Base profile {base_profile_name!r} has no training.runs list")
    selected = [run for run in all_runs if isinstance(run, dict) and str(run.get("id", "")) in set(run_ids)]
    selected_ids = [str(run.get("id", "")) for run in selected]
    missing = [run_id for run_id in run_ids if run_id not in selected_ids]
    if missing:
        raise SystemExit(f"Base profile {base_profile_name!r} is missing requested runs: {missing}")

    profile_override = {
        "output_root": str(run_root),
        "logs_dir": str(run_root / "logs"),
        "runtime": {
            "env": _runtime_env(candidate),
        },
        "sample": {
            "output_dir": _stage_output_dir(base_profile, "sample", str(run_root / "sampled")),
        },
        "tokenizer_training": {
            "output_dir": _stage_output_dir(base_profile, "tokenizer_training", str(run_root / "tokenizers")),
        },
        "tokenization": {
            "output_dir": _stage_output_dir(base_profile, "tokenization", str(run_root / "tokenized_megatron")),
        },
        "training": {
            "launcher": "python",
            "python_executable": _bridge_train_python(),
            "output_dir": str(run_root / "runs"),
            "seq_length": candidate.seq_length,
            "train": {
                "train_iters": train_iters,
                "global_batch_size": candidate.global_batch_size,
                "micro_batch_size": candidate.micro_batch_size(run_ids[0]),
                "log_interval": log_interval,
                "token_budget_tokens": "",
            },
            "eval": {
                "eval_interval": train_iters,
                "eval_iters": 0,
            },
            "overrides": training_overrides,
            "runs": selected,
        },
        "benchmark": {
            "output_dir": str(run_root / "benchmarks"),
        },
        "summary": {
            "summary_csv": str(run_root / "summary.csv"),
            "gate_json": str(run_root / "gate.json"),
        },
    }

    resolved_profile = _deep_merge(base_profile, profile_override)
    resolved_profile["training"]["runs"] = selected
    for run in resolved_profile["training"]["runs"]:
        run_id = str(run.get("id", ""))
        run_train = run.get("train", {})
        if not isinstance(run_train, dict):
            run_train = {}
        run_train["micro_batch_size"] = candidate.micro_batch_size(run_id)
        run["train"] = run_train

    sweep_config = {
        "schema_version": config.get("schema_version", 1),
        "defaults": {},
        "profiles": {profile_name: resolved_profile},
    }
    config_out = run_root / "sweep_config.json"
    config_out.parent.mkdir(parents=True, exist_ok=True)
    config_out.write_text(json.dumps(sweep_config, indent=2) + "\n", encoding="utf-8")
    return config_out, profile_name, run_root


def _run_one(
    *,
    repo_root: Path,
    config_path: Path,
    profile_name: str,
    run_id: str,
    driver_log: Path,
    force: bool,
) -> int:
    cmd = [
        sys.executable,
        "-m",
        "multilingual_megatron.pipeline",
        "--config",
        str(config_path),
        "--profile",
        profile_name,
        "--start-at",
        "train",
        "--stop-after",
        "train",
        "--run-id",
        run_id,
    ]
    if force:
        cmd.extend(["--force-stage", "train"])

    with driver_log.open("a", encoding="utf-8") as handle:
        handle.write(f"[CMD] {' '.join(cmd)}\n")
        handle.flush()
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            env=_pipeline_env(repo_root),
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
        handle.write(f"[EXIT] {proc.returncode}\n")
    return int(proc.returncode)


def _run_profile(
    *,
    repo_root: Path,
    config_path: Path,
    profile_name: str,
    driver_log: Path,
    force: bool,
) -> int:
    cmd = [
        sys.executable,
        "-m",
        "multilingual_megatron.pipeline",
        "--config",
        str(config_path),
        "--profile",
        profile_name,
        "--start-at",
        "train",
        "--stop-after",
        "train",
    ]
    if force:
        cmd.extend(["--force-stage", "train"])

    with driver_log.open("a", encoding="utf-8") as handle:
        handle.write(f"[CMD] {' '.join(cmd)}\n")
        handle.flush()
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            env=_pipeline_env(repo_root),
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
        handle.write(f"[EXIT] {proc.returncode}\n")
    return int(proc.returncode)


def _summarize_one(run_root: Path, seq_length: int, peak_tflops_per_gpu: float) -> dict[str, str]:
    cmd = [
        sys.executable,
        "-m",
        "multilingual_megatron.experiments.throughput.summarize_bridge_throughput",
        "--logs-root",
        str(run_root / "logs"),
        "--seq-length",
        str(seq_length),
        "--warmup-iters",
        "5",
        "--peak-tflops-per-gpu",
        str(peak_tflops_per_gpu),
        "--output-csv",
        str(run_root / "throughput.csv"),
    ]
    subprocess.run(cmd, check=False, cwd=REPO_ROOT)
    csv_path = run_root / "throughput.csv"
    if not csv_path.exists():
        return {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows[0] if rows else {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline"))
    parser.add_argument("--tier", choices=sorted(RUN_IDS_BY_TIER), default="t1")
    parser.add_argument("--base-profile", default="")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/pipeline_runs/h100_wide_sweep_local"))
    parser.add_argument("--train-iters", type=int, default=20)
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--runs", nargs="*", default=None)
    parser.add_argument("--candidates", nargs="*", default=[candidate.name for candidate in DEFAULT_CANDIDATES])
    parser.add_argument("--include-kernel-probes", action="store_true")
    parser.add_argument("--sequential-runs", action="store_true", help="Run one pipeline train job per run/candidate instead of batching runs per candidate.")
    parser.add_argument("--peak-tflops-per-gpu", type=float, default=989.0, help="Peak BF16 TFLOP/s/GPU used for MFU percentage.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--stop-on-failure", action="store_true")
    args = parser.parse_args()

    repo_root = REPO_ROOT
    default_base_profile = {
        "t1": "bridge_arch_fair_t1_tokenizer_h100_probe_local",
        "t15": "bridge_arch_fair_t15_otus_100step_util_probe",
    }[args.tier]
    base_profile = args.base_profile or default_base_profile
    run_ids = args.runs if args.runs is not None and args.runs else RUN_IDS_BY_TIER[args.tier]
    output_root = args.output_root if args.output_root.is_absolute() else repo_root / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    candidate_map = _candidate_by_name(args.include_kernel_probes)
    selected_candidates = []
    for name in args.candidates:
        if name not in candidate_map:
            raise SystemExit(f"Unknown candidate {name!r}. Available: {sorted(candidate_map)}")
        selected_candidates.append(candidate_map[name])

    results: list[dict[str, str | int]] = []
    if not args.sequential_runs:
        for candidate in selected_candidates:
            config_path, profile_name, run_root = _materialize_batch_config(
                repo_root=repo_root,
                config_path=args.config if args.config.is_absolute() else repo_root / args.config,
                base_profile_name=base_profile,
                output_root=output_root,
                run_ids=list(run_ids),
                candidate=candidate,
                train_iters=max(1, int(args.train_iters)),
                log_interval=max(1, int(args.log_interval)),
            )
            if args.force and (run_root / "runs").exists():
                shutil.rmtree(run_root / "runs")
            driver_log = output_root / "sweep_driver.log"
            print(f"[SWEEP_START] candidate={candidate.name} runs={','.join(run_ids)}")
            exit_code = _run_profile(
                repo_root=repo_root,
                config_path=config_path,
                profile_name=profile_name,
                driver_log=driver_log,
                force=args.force,
            )
            metrics_csv = run_root / "throughput.csv"
            if exit_code == 0:
                _summarize_one(run_root, candidate.seq_length, args.peak_tflops_per_gpu)
            rows: list[dict[str, str]] = []
            if metrics_csv.exists():
                with metrics_csv.open(newline="", encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
            rows_by_run = {row.get("run_id", ""): row for row in rows}
            for run_id in run_ids:
                row: dict[str, str | int] = {
                    "candidate": candidate.name,
                    "run_id": run_id,
                    "exit_code": exit_code,
                    "global_batch_size": candidate.global_batch_size,
                    "micro_batch_size": candidate.micro_batch_size(run_id),
                    "seq_length": candidate.seq_length,
                    "description": candidate.description,
                }
                row.update(rows_by_run.get(run_id, {}))
                results.append(row)
            print(f"[SWEEP_RESULT] candidate={candidate.name} exit={exit_code}")
            if exit_code != 0 and args.stop_on_failure:
                break

        out_csv = output_root / "sweep_results.csv"
        fieldnames: list[str] = []
        for row in results:
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)
        with out_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"[OK] sweep_results={out_csv}")
        return 0

    for candidate in selected_candidates:
        for run_id in run_ids:
            available_run_ids = RUN_IDS_BY_TIER[args.tier]
            if run_id not in available_run_ids:
                raise SystemExit(f"Unknown run id {run_id!r}. Available for {args.tier}: {available_run_ids}")
            config_path, profile_name, run_root = _materialize_config(
                repo_root=repo_root,
                config_path=args.config if args.config.is_absolute() else repo_root / args.config,
                base_profile_name=base_profile,
                output_root=output_root,
                run_id=run_id,
                candidate=candidate,
                train_iters=max(1, int(args.train_iters)),
                log_interval=max(1, int(args.log_interval)),
            )
            if args.force and (run_root / "runs").exists():
                shutil.rmtree(run_root / "runs")
            driver_log = output_root / "sweep_driver.log"
            print(f"[SWEEP_START] candidate={candidate.name} run={run_id}")
            exit_code = _run_one(
                repo_root=repo_root,
                config_path=config_path,
                profile_name=profile_name,
                run_id=run_id,
                driver_log=driver_log,
                force=args.force,
            )
            metrics = _summarize_one(run_root, candidate.seq_length, args.peak_tflops_per_gpu) if exit_code == 0 else {}
            row: dict[str, str | int] = {
                "candidate": candidate.name,
                "run_id": run_id,
                "exit_code": exit_code,
                "global_batch_size": candidate.global_batch_size,
                "micro_batch_size": candidate.micro_batch_size(run_id),
                "seq_length": candidate.seq_length,
                "description": candidate.description,
            }
            row.update(metrics)
            results.append(row)
            print(f"[SWEEP_RESULT] candidate={candidate.name} run={run_id} exit={exit_code}")
            if exit_code != 0 and args.stop_on_failure:
                break

    out_csv = output_root / "sweep_results.csv"
    fieldnames: list[str] = []
    for row in results:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"[OK] sweep_results={out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
