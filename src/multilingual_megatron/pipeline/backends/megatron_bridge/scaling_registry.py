#!/usr/bin/env python3
"""Scale registry for sparse architecture throughput probes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


ARCHITECTURE_FAMILIES = {
    "thesis_dense": {
        "arch_key": "thesis_switch",
        "tokenizer_id": "multilingual_sp_unigram_64k_k200_s03",
        "builder": "thesis_dense",
    },
    "thesis_switch_moe": {
        "arch_key": "thesis_switch",
        "tokenizer_id": "multilingual_sp_unigram_64k_k200_s03",
        "builder": "thesis_switch_moe",
    },
    "dense_gpt": {
        "arch_key": "dense",
        "tokenizer_id": "dense_gpt2_bpe_t15",
        "builder": "dense",
    },
    "generic_moe": {
        "arch_key": "generic_moe",
        "tokenizer_id": "generic_moe_gpt2_bpe_t15",
        "builder": "generic_moe",
    },
    "qwen3_dense": {
        "arch_key": "qwen3_dense",
        "tokenizer_id": "qwen3_dense_bpe_t15",
        "builder": "qwen3_dense",
    },
    "glm_dense": {
        "arch_key": "glm_dense",
        "tokenizer_id": "glm_dense_bpe_t15",
        "builder": "glm_dense",
    },
    "qwen3_30b_a3b_moe": {
        "arch_key": "qwen3_moe_small",
        "tokenizer_id": "qwen3_30b_a3b_bpe_t15",
        "builder": "qwen3_moe_small",
    },
    "qwen3_235b_a22b_moe": {
        "arch_key": "qwen3_moe_large",
        "tokenizer_id": "qwen3_235b_a22b_bpe_t15",
        "builder": "qwen3_moe_large",
    },
    "gemma3": {
        "arch_key": "gemma3",
        "tokenizer_id": "gemma3_unigram_t15",
        "builder": "gemma3",
    },
    "nemotron_hybrid": {
        "arch_key": "nemotron_hybrid",
        "tokenizer_id": "nemotron_hybrid_bpe_t15",
        "builder": "nemotron_hybrid",
    },
    "nemotron_hybrid_te": {
        "arch_key": "nemotron_hybrid",
        "tokenizer_id": "nemotron_hybrid_bpe_t15",
        "builder": "nemotron_hybrid_te",
    },
    "nemotron3_nano_moe_te": {
        "arch_key": "nemotron3_nano_moe",
        "tokenizer_id": "nemotron3_nano_spm_64k",
        "builder": "nemotron3_nano_moe_te",
    },
    "kimi_k25_mla_moe": {
        "arch_key": "mla_moe",
        "tokenizer_id": "kimi_k25_bpe_t15",
        "builder": "kimi_mla_moe",
    },
    "kimi_k25_mla_moe_te": {
        "arch_key": "mla_moe",
        "tokenizer_id": "kimi_k25_bpe_t15",
        "builder": "kimi_mla_moe_te",
    },
    "deepseek_v3_mla_moe_mtp": {
        "arch_key": "mla_moe",
        "tokenizer_id": "deepseek_v3_bpe_t15",
        "builder": "deepseek_mla_moe_mtp",
    },
    "deepseek_v3_mla_moe_mtp_te": {
        "arch_key": "mla_moe",
        "tokenizer_id": "deepseek_v3_bpe_t15",
        "builder": "deepseek_mla_moe_mtp_te",
    },
    "deepseek_v3_mla_moe": {
        "arch_key": "mla_moe",
        "tokenizer_id": "deepseek_v3_bpe_t15",
        "builder": "deepseek_mla_moe",
    },
    "deepseek_v3_mla_moe_te": {
        "arch_key": "mla_moe",
        "tokenizer_id": "deepseek_v3_bpe_t15",
        "builder": "deepseek_mla_moe_te",
    },
    "deepseek_v3_gqa_moe_control": {
        "arch_key": "mla_moe",
        "tokenizer_id": "deepseek_v3_bpe_t15",
        "builder": "deepseek_gqa_moe_control",
    },
    "kimi_k25_gqa_moe_control": {
        "arch_key": "mla_moe",
        "tokenizer_id": "kimi_k25_bpe_t15",
        "builder": "kimi_gqa_moe_control",
    },
    "glm45_air_moe": {
        "arch_key": "glm45_air_moe",
        "tokenizer_id": "glm45_air_moe_bpe_t15",
        "builder": "glm45_air_moe",
    },
    "glm45_air_moe_te": {
        "arch_key": "glm45_air_moe",
        "tokenizer_id": "glm45_air_moe_bpe_t15",
        "builder": "glm45_air_moe_te",
    },
}


SCALE_SPECS: dict[str, dict[str, int]] = {
    "thesis_a": {
        "target_active_params": 92_798_976,
        "num_layers": 8,
        "hidden_size": 512,
        "ffn_hidden_size": 1536,
        "num_attention_heads": 8,
        "num_query_groups": 8,
        "vocab_size": 64_000,
        "seq_length": 2048,
        "thesis_default_experts": 4,
    },
    "thesis_b": {
        "target_active_params": 190_316_544,
        "num_layers": 12,
        "hidden_size": 768,
        "ffn_hidden_size": 2304,
        "num_attention_heads": 12,
        "num_query_groups": 12,
        "vocab_size": 64_000,
        "seq_length": 2048,
        "thesis_default_experts": 4,
    },
    "thesis_c": {
        "target_active_params": 349_175_808,
        "num_layers": 16,
        "hidden_size": 1024,
        "ffn_hidden_size": 3072,
        "num_attention_heads": 16,
        "num_query_groups": 16,
        "vocab_size": 64_000,
        "seq_length": 2048,
        "thesis_default_experts": 4,
    },
    "thesis_d": {
        "target_active_params": 589_824_000,
        "num_layers": 20,
        "hidden_size": 1280,
        "ffn_hidden_size": 3840,
        "num_attention_heads": 20,
        "num_query_groups": 20,
        "vocab_size": 64_000,
        "seq_length": 2048,
        "thesis_default_experts": 4,
    },
    "100m": {
        "target_total_params": 100_000_000,
        "target_active_params": 100_000_000,
        "num_layers": 6,
        "hidden_size": 512,
        "ffn_hidden_size": 2048,
        "num_attention_heads": 8,
        "num_query_groups": 4,
        "mamba_num_groups": 4,
        "qwen_moe_experts": 6,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "generic_moe_experts": 2,
        "mla_experts": 8,
        "kimi_topk": 4,
        "deepseek_topk": 2,
    },
    "150m_active": {
        "target_total_params": 150_000_000,
        "target_active_params": 150_000_000,
        "num_layers": 8,
        "hidden_size": 768,
        "ffn_hidden_size": 1024,
        "num_attention_heads": 8,
        "num_query_groups": 4,
        "mamba_num_groups": 4,
        "qwen_moe_experts": 8,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "generic_moe_experts": 8,
        "mla_experts": 8,
        "kimi_topk": 4,
        "deepseek_topk": 2,
    },
    "300m": {
        "target_total_params": 300_000_000,
        "target_active_params": 300_000_000,
        "num_layers": 12,
        "hidden_size": 768,
        "ffn_hidden_size": 3072,
        "num_attention_heads": 12,
        "num_query_groups": 6,
        "mamba_num_groups": 6,
        "qwen_moe_experts": 8,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "generic_moe_experts": 4,
        "mla_experts": 8,
        "kimi_topk": 4,
        "deepseek_topk": 2,
    },
    "600m_active": {
        "target_total_params": 600_000_000,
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
        "generic_moe_experts": 8,
        "mla_experts": 12,
        "nemotron_moe_experts": 8,
        "nemotron_moe_topk": 2,
        "kimi_topk": 4,
        "deepseek_topk": 2,
    },
    "1b1_narrow_active": {
        "target_total_params": 1_100_000_000,
        "target_active_params": 1_100_000_000,
        "num_layers": 48,
        "hidden_size": 1280,
        "ffn_hidden_size": 5120,
        "num_attention_heads": 20,
        "num_query_groups": 10,
        "mamba_num_groups": 10,
        "qwen_moe_experts": 12,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "generic_moe_experts": 4,
        "mla_experts": 12,
        "kimi_topk": 4,
        "deepseek_topk": 2,
    },
    "1b18_narrow_active": {
        "target_total_params": 1_180_000_000,
        "target_active_params": 1_180_000_000,
        "num_layers": 52,
        "hidden_size": 1280,
        "ffn_hidden_size": 5120,
        "num_attention_heads": 20,
        "num_query_groups": 10,
        "mamba_num_groups": 10,
        "qwen_moe_experts": 12,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "generic_moe_experts": 4,
        "mla_experts": 12,
        "kimi_topk": 4,
        "deepseek_topk": 2,
    },
    "1b2_active": {
        "target_total_params": 1_200_000_000,
        "target_active_params": 1_200_000_000,
        "num_layers": 36,
        "hidden_size": 1536,
        "ffn_hidden_size": 6144,
        "num_attention_heads": 24,
        "num_query_groups": 12,
        "mamba_num_groups": 12,
        "qwen_moe_experts": 12,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "generic_moe_experts": 4,
        "mla_experts": 12,
        "kimi_topk": 4,
        "deepseek_topk": 2,
    },
    "1b27_active": {
        "target_total_params": 1_270_000_000,
        "target_active_params": 1_270_000_000,
        "num_layers": 38,
        "hidden_size": 1536,
        "ffn_hidden_size": 6144,
        "num_attention_heads": 24,
        "num_query_groups": 12,
        "mamba_num_groups": 12,
        "qwen_moe_experts": 12,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "generic_moe_experts": 4,
        "mla_experts": 12,
        "kimi_topk": 4,
        "deepseek_topk": 2,
    },
    "1b3": {
        "target_total_params": 1_300_000_000,
        "target_active_params": 1_300_000_000,
        "num_layers": 24,
        "hidden_size": 1536,
        "ffn_hidden_size": 6144,
        "num_attention_heads": 24,
        "num_query_groups": 12,
        "mamba_num_groups": 12,
        "qwen_moe_experts": 12,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "generic_moe_experts": 8,
        "mla_experts": 12,
        "kimi_topk": 4,
        "deepseek_topk": 2,
    },
    "2b7": {
        "target_total_params": 2_700_000_000,
        "target_active_params": 2_700_000_000,
        "num_layers": 32,
        "hidden_size": 2048,
        "ffn_hidden_size": 8192,
        "num_attention_heads": 32,
        "num_query_groups": 16,
        "mamba_num_groups": 16,
        "qwen_moe_experts": 16,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "generic_moe_experts": 8,
        "mla_experts": 16,
        "kimi_topk": 4,
        "deepseek_topk": 2,
    },
    "6b_to_8b": {
        "target_total_params": 7_000_000_000,
        "target_active_params": 7_000_000_000,
        "num_layers": 40,
        "hidden_size": 3072,
        "ffn_hidden_size": 12288,
        "num_attention_heads": 24,
        "num_query_groups": 12,
        "mamba_num_groups": 24,
        "qwen_moe_experts": 24,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "generic_moe_experts": 12,
        "mla_experts": 24,
        "kimi_topk": 4,
        "deepseek_topk": 2,
    },
    "13b": {
        "target_total_params": 13_000_000_000,
        "target_active_params": 13_000_000_000,
        "num_layers": 40,
        "hidden_size": 4096,
        "ffn_hidden_size": 16384,
        "num_attention_heads": 32,
        "num_query_groups": 16,
        "mamba_num_groups": 32,
        "qwen_moe_experts": 32,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "generic_moe_experts": 16,
        "mla_experts": 32,
        "kimi_topk": 4,
        "deepseek_topk": 2,
    },
    "27b": {
        "target_total_params": 27_000_000_000,
        "target_active_params": 27_000_000_000,
        "num_layers": 56,
        "hidden_size": 5120,
        "ffn_hidden_size": 20480,
        "num_attention_heads": 40,
        "num_query_groups": 20,
        "mamba_num_groups": 40,
        "qwen_moe_experts": 48,
        "qwen_moe_topk_small": 2,
        "qwen_moe_topk_large": 4,
        "generic_moe_experts": 24,
        "mla_experts": 48,
        "kimi_topk": 6,
        "deepseek_topk": 2,
    },
}


SCALE_ARCH_OVERRIDES: dict[str, dict[str, dict[str, int]]] = {
    "100m": {
        "dense": {"num_layers": 6, "hidden_size": 512, "ffn_hidden_size": 2560, "num_attention_heads": 8},
        "generic_moe": {"num_layers": 6, "hidden_size": 512, "ffn_hidden_size": 1280, "num_attention_heads": 8},
        "qwen3_dense": {"num_layers": 8, "hidden_size": 512, "ffn_hidden_size": 1280, "num_attention_heads": 8},
        "glm_dense": {"num_layers": 8, "hidden_size": 512, "ffn_hidden_size": 1280, "num_attention_heads": 8},
        "qwen3_moe_small": {"num_layers": 4, "hidden_size": 512, "ffn_hidden_size": 512, "num_attention_heads": 8},
        "qwen3_moe_large": {"num_layers": 4, "hidden_size": 512, "ffn_hidden_size": 512, "num_attention_heads": 8},
        "gemma3": {"num_layers": 4, "hidden_size": 512, "ffn_hidden_size": 1280, "num_attention_heads": 8},
        "nemotron_hybrid": {"num_layers": 8, "hidden_size": 512, "ffn_hidden_size": 1536, "num_attention_heads": 8},
        "mla_moe": {"num_layers": 4, "hidden_size": 384, "ffn_hidden_size": 1024, "num_attention_heads": 6},
        "glm45_air_moe": {"num_layers": 4, "hidden_size": 512, "ffn_hidden_size": 1024, "num_attention_heads": 8, "mla_experts": 4, "glm_topk": 2},
    },
    "150m_active": {
        "dense": {"num_layers": 8, "hidden_size": 768, "ffn_hidden_size": 2048, "num_attention_heads": 8},
        "generic_moe": {
            "num_layers": 12,
            "hidden_size": 768,
            "ffn_hidden_size": 1280,
            "generic_moe_ffn_hidden_size": 1280,
            "num_attention_heads": 8,
        },
        "qwen3_dense": {"num_layers": 12, "hidden_size": 768, "ffn_hidden_size": 1536, "num_attention_heads": 8},
        "qwen3_moe_small": {"num_layers": 8, "hidden_size": 768, "ffn_hidden_size": 1024, "num_attention_heads": 8},
        "qwen3_moe_large": {"num_layers": 8, "hidden_size": 768, "ffn_hidden_size": 512, "num_attention_heads": 8},
        "gemma3": {"num_layers": 8, "hidden_size": 768, "ffn_hidden_size": 1024, "num_attention_heads": 8},
        "nemotron_hybrid": {"num_layers": 12, "hidden_size": 768, "ffn_hidden_size": 2048, "num_attention_heads": 8},
        "mla_moe": {
            "num_layers": 8,
            "hidden_size": 768,
            "ffn_hidden_size": 1024,
            "num_attention_heads": 8,
            "mla_moe_ffn_hidden_size": 256,
            "mla_shared_expert_intermediate_size": 1280,
        },
    },
    "300m": {
        "dense": {"num_layers": 8, "hidden_size": 1280, "ffn_hidden_size": 2560, "num_attention_heads": 10},
        "generic_moe": {"num_layers": 4, "hidden_size": 1280, "ffn_hidden_size": 1280, "num_attention_heads": 10},
        "qwen3_dense": {"num_layers": 20, "hidden_size": 896, "ffn_hidden_size": 2176, "num_attention_heads": 14},
        "glm_dense": {"num_layers": 20, "hidden_size": 896, "ffn_hidden_size": 2176, "num_attention_heads": 14},
        "qwen3_moe_small": {"num_layers": 4, "hidden_size": 896, "ffn_hidden_size": 896, "num_attention_heads": 14},
        "qwen3_moe_large": {"num_layers": 4, "hidden_size": 896, "ffn_hidden_size": 896, "num_attention_heads": 14},
        "gemma3": {"num_layers": 12, "hidden_size": 896, "ffn_hidden_size": 2048, "num_attention_heads": 14},
        "nemotron_hybrid": {"num_layers": 16, "hidden_size": 1024, "ffn_hidden_size": 3072, "num_attention_heads": 16},
        "mla_moe": {"num_layers": 8, "hidden_size": 512, "ffn_hidden_size": 1536, "num_attention_heads": 8},
        "glm45_air_moe": {"num_layers": 8, "hidden_size": 768, "ffn_hidden_size": 1536, "num_attention_heads": 12, "mla_experts": 4, "glm_topk": 2},
    },
    "600m_active": {
        "dense": {"num_layers": 36, "hidden_size": 1024, "ffn_hidden_size": 4096, "num_attention_heads": 16},
        "generic_moe": {"num_layers": 36, "hidden_size": 1024, "ffn_hidden_size": 4096, "num_attention_heads": 16},
        "qwen3_dense": {"num_layers": 38, "hidden_size": 1024, "ffn_hidden_size": 3072, "num_attention_heads": 16},
        "glm_dense": {"num_layers": 38, "hidden_size": 1024, "ffn_hidden_size": 3072, "num_attention_heads": 16},
        "qwen3_moe_small": {"num_layers": 28, "hidden_size": 1024, "ffn_hidden_size": 2048, "num_attention_heads": 16},
        "qwen3_moe_large": {"num_layers": 14, "hidden_size": 1024, "ffn_hidden_size": 2048, "num_attention_heads": 16},
        "gemma3": {"num_layers": 42, "hidden_size": 1024, "ffn_hidden_size": 2048, "num_attention_heads": 16},
        "nemotron_hybrid": {"num_layers": 40, "hidden_size": 1024, "ffn_hidden_size": 4096, "num_attention_heads": 16},
        "nemotron3_nano_moe": {
            "num_layers": 40,
            "hidden_size": 1024,
            "ffn_hidden_size": 2048,
            "num_attention_heads": 16,
            "num_query_groups": 1,
            "mamba_state_dim": 128,
            "mamba_num_groups": 8,
            "mamba_head_dim": 64,
            "nemotron_moe_experts": 8,
            "nemotron_moe_topk": 2,
            "nemotron_moe_ffn_hidden_size": 2048,
            "nemotron_shared_expert_intermediate_size": 6144,
            "hybrid_layer_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEMEMEME",
        },
        "mla_moe": {
            "num_layers": 40,
            "hidden_size": 1024,
            "ffn_hidden_size": 2048,
            "num_attention_heads": 16,
            "mla_moe_ffn_hidden_size": 768,
            "mla_shared_expert_intermediate_size": 1024,
        },
        "glm45_air_moe": {
            "num_layers": 24,
            "hidden_size": 1024,
            "ffn_hidden_size": 2048,
            "num_attention_heads": 16,
            "mla_experts": 8,
            "glm_topk": 2,
            "mla_moe_ffn_hidden_size": 768,
            "mla_shared_expert_intermediate_size": 1024,
        },
    },
    "1b1_narrow_active": {
        "generic_moe": {
            "num_layers": 48,
            "hidden_size": 1280,
            "ffn_hidden_size": 5120,
            "generic_moe_ffn_hidden_size": 5120,
            "num_attention_heads": 20,
            "num_query_groups": 10,
            "generic_moe_experts": 4,
        },
    },
    "1b18_narrow_active": {
        "generic_moe": {
            "num_layers": 52,
            "hidden_size": 1280,
            "ffn_hidden_size": 5120,
            "generic_moe_ffn_hidden_size": 5120,
            "num_attention_heads": 20,
            "num_query_groups": 10,
            "generic_moe_experts": 4,
        },
    },
    "1b2_active": {
        "generic_moe": {
            "num_layers": 36,
            "hidden_size": 1536,
            "ffn_hidden_size": 6144,
            "generic_moe_ffn_hidden_size": 6144,
            "num_attention_heads": 24,
            "num_query_groups": 12,
            "generic_moe_experts": 4,
        },
    },
    "1b27_active": {
        "generic_moe": {
            "num_layers": 38,
            "hidden_size": 1536,
            "ffn_hidden_size": 6144,
            "generic_moe_ffn_hidden_size": 6144,
            "num_attention_heads": 24,
            "num_query_groups": 12,
            "generic_moe_experts": 4,
        },
    },
    "1b3": {
        "generic_moe": {
            "num_layers": 40,
            "hidden_size": 1536,
            "ffn_hidden_size": 6144,
            "generic_moe_ffn_hidden_size": 6144,
            "num_attention_heads": 24,
            "num_query_groups": 12,
            "generic_moe_experts": 4,
        },
        "qwen3_dense": {"ffn_hidden_size": 4096},
        "glm_dense": {"ffn_hidden_size": 4096},
        "qwen3_moe_small": {"num_layers": 24, "ffn_hidden_size": 3072},
        "qwen3_moe_large": {"num_layers": 16, "ffn_hidden_size": 3072},
        "gemma3": {"ffn_hidden_size": 3072},
        "mla_moe": {"hidden_size": 1280, "ffn_hidden_size": 3072, "num_attention_heads": 20},
        "glm45_air_moe": {"hidden_size": 1280, "ffn_hidden_size": 3072, "num_attention_heads": 20, "mla_experts": 8, "glm_topk": 2},
    },
    "2b7": {
        "qwen3_dense": {"ffn_hidden_size": 5504},
        "glm_dense": {"ffn_hidden_size": 5504},
        "qwen3_moe_small": {"num_layers": 28, "ffn_hidden_size": 4096},
        "qwen3_moe_large": {"num_layers": 20, "ffn_hidden_size": 4096},
        "gemma3": {"ffn_hidden_size": 4096},
        "mla_moe": {"hidden_size": 1536, "ffn_hidden_size": 4096, "num_attention_heads": 24},
        "glm45_air_moe": {"hidden_size": 1536, "ffn_hidden_size": 4096, "num_attention_heads": 24, "mla_experts": 8, "glm_topk": 2},
    },
    "6b_to_8b": {
        "qwen3_dense": {"ffn_hidden_size": 8192},
        "glm_dense": {"ffn_hidden_size": 8192},
        "qwen3_moe_small": {"num_layers": 36, "ffn_hidden_size": 6144},
        "qwen3_moe_large": {"num_layers": 28, "ffn_hidden_size": 6144},
        "gemma3": {"ffn_hidden_size": 6144},
        "mla_moe": {"hidden_size": 2048, "ffn_hidden_size": 6144, "num_attention_heads": 32},
        "glm45_air_moe": {"hidden_size": 2048, "ffn_hidden_size": 6144, "num_attention_heads": 32, "mla_experts": 12, "glm_topk": 2},
    },
    "13b": {
        "qwen3_dense": {"ffn_hidden_size": 11008},
        "glm_dense": {"ffn_hidden_size": 11008},
        "qwen3_moe_small": {"num_layers": 40, "ffn_hidden_size": 8192},
        "qwen3_moe_large": {"num_layers": 32, "ffn_hidden_size": 8192},
        "gemma3": {"ffn_hidden_size": 8192},
        "mla_moe": {"hidden_size": 3072, "ffn_hidden_size": 8192, "num_attention_heads": 24},
        "glm45_air_moe": {"hidden_size": 3072, "ffn_hidden_size": 8192, "num_attention_heads": 24, "mla_experts": 16, "glm_topk": 2},
    },
    "27b": {
        "qwen3_dense": {"ffn_hidden_size": 13824},
        "glm_dense": {"ffn_hidden_size": 13824},
        "qwen3_moe_small": {"num_layers": 48, "ffn_hidden_size": 10240},
        "qwen3_moe_large": {"num_layers": 40, "ffn_hidden_size": 10240},
        "gemma3": {"ffn_hidden_size": 10240},
        "mla_moe": {"hidden_size": 4096, "ffn_hidden_size": 11008, "num_attention_heads": 32},
        "glm45_air_moe": {"hidden_size": 4096, "ffn_hidden_size": 11008, "num_attention_heads": 32, "mla_experts": 24, "glm_topk": 2},
    },
}


@dataclass(frozen=True)
class ScalingRecipe:
    family: str
    scale_label: str
    run_id: str
    recipe: str
    tokenizer_id: str
    spec: dict[str, int]
    estimated_total_params: int
    estimated_active_params: int


def scale_spec(scale_label: str, arch_key: str) -> dict[str, int]:
    if scale_label not in SCALE_SPECS:
        raise KeyError(f"Unknown scale label: {scale_label}")
    spec = dict(SCALE_SPECS[scale_label])
    spec.update(SCALE_ARCH_OVERRIDES.get(scale_label, {}).get(arch_key, {}))
    if "num_query_groups" not in spec or spec["num_query_groups"] > spec["num_attention_heads"]:
        spec["num_query_groups"] = spec["num_attention_heads"]
    if spec["num_attention_heads"] % max(1, spec["num_query_groups"]) != 0:
        spec["num_query_groups"] = max(1, spec["num_attention_heads"] // 2)
    return spec


def recipe_name(family: str, scale_label: str) -> str:
    return f"{family}_scale_{scale_label}_pretrain_config"


def run_id(family: str, scale_label: str, gpus: int | None = None) -> str:
    base = f"{family}_scale_{scale_label}"
    return f"{base}_g{gpus}" if gpus is not None else base


def _dense_layer_params(spec: dict[str, int], *, gated: bool, gqa: bool) -> int:
    hidden = int(spec["hidden_size"])
    ffn = int(spec["ffn_hidden_size"])
    heads = max(1, int(spec["num_attention_heads"]))
    groups = max(1, int(spec.get("num_query_groups", heads))) if gqa else heads
    attn = int(hidden * hidden * (2.0 + 2.0 * groups / heads))
    mlp = hidden * ffn * (3 if gated else 2)
    norms = hidden * 2
    return attn + mlp + norms


def estimate_params(family: str, spec: dict[str, int], vocab_size: int = 128_000) -> tuple[int, int]:
    hidden = int(spec["hidden_size"])
    layers = int(spec["num_layers"])
    vocab_size = int(spec.get("vocab_size", vocab_size))
    embedding = vocab_size * hidden
    if family == "thesis_dense":
        active = 2 * embedding + 13 * layers * hidden * hidden
        return active, active
    if family == "thesis_switch_moe":
        experts = int(spec.get("thesis_num_experts", spec.get("thesis_default_experts", 4)))
        total = 2 * embedding + (4 + 9 * experts) * layers * hidden * hidden
        active = 2 * embedding + 13 * layers * hidden * hidden
        return total, active
    if family == "dense_gpt":
        per_layer = _dense_layer_params(spec, gated=False, gqa=False)
        total = embedding + layers * per_layer
        return total, total
    if family in {"qwen3_dense", "glm_dense"}:
        per_layer = _dense_layer_params(spec, gated=True, gqa=True)
        total = embedding + layers * per_layer
        return total, total
    if family == "gemma3":
        gemma_spec = dict(spec)
        gemma_spec["ffn_hidden_size"] = int(spec["ffn_hidden_size"]) * int(spec.get("gemma_ffn_multiplier", 2))
        per_layer = _dense_layer_params(gemma_spec, gated=True, gqa=True)
        total = embedding + layers * per_layer
        return total, total
    if family in {"nemotron_hybrid", "nemotron_hybrid_te"}:
        per_layer = _dense_layer_params(spec, gated=False, gqa=True)
        mamba_extra = hidden * hidden * 3
        total = embedding + layers * (per_layer + mamba_extra // 2)
        return total, total
    if family == "nemotron3_nano_moe_te":
        pattern = str(spec.get("hybrid_layer_pattern", ""))
        mamba_layers = pattern.count("M") or layers // 2
        attention_layers = pattern.count("*") or max(1, layers // 10)
        moe_layers = pattern.count("E") or max(1, layers - mamba_layers - attention_layers)
        heads = max(1, int(spec["num_attention_heads"]))
        groups = max(1, int(spec.get("num_query_groups", 1)))
        attention = int(hidden * hidden * (2.0 + 2.0 * groups / heads))
        mamba = hidden * hidden * 3
        expert_ffn = int(spec.get("nemotron_moe_ffn_hidden_size", spec["ffn_hidden_size"]))
        expert = hidden * expert_ffn * 2
        experts = int(spec.get("nemotron_moe_experts", 1))
        topk = int(spec.get("nemotron_moe_topk", 1))
        shared = hidden * int(spec.get("nemotron_shared_expert_intermediate_size", 0)) * 2
        norms = hidden * 2
        total = embedding + mamba_layers * (mamba + norms) + attention_layers * (attention + norms)
        total += moe_layers * (experts * expert + shared + norms)
        active = embedding + mamba_layers * (mamba + norms) + attention_layers * (attention + norms)
        active += moe_layers * (topk * expert + shared + norms)
        return total, active

    if family == "generic_moe":
        dense_no_mlp = _dense_layer_params(spec, gated=False, gqa=False) - hidden * int(spec["ffn_hidden_size"]) * 2
        expert = hidden * int(spec.get("generic_moe_ffn_hidden_size", spec["ffn_hidden_size"])) * 2
        experts = int(spec.get("generic_moe_experts", 1))
        total = embedding + layers * (dense_no_mlp + experts * expert)
        active = embedding + layers * (dense_no_mlp + expert)
        return total, active

    if family in {
        "qwen3_30b_a3b_moe",
        "qwen3_235b_a22b_moe",
        "kimi_k25_mla_moe",
        "kimi_k25_mla_moe_te",
        "deepseek_v3_mla_moe_mtp",
        "deepseek_v3_mla_moe_mtp_te",
        "deepseek_v3_mla_moe",
        "deepseek_v3_mla_moe_te",
        "deepseek_v3_gqa_moe_control",
        "kimi_k25_gqa_moe_control",
        "glm45_air_moe",
        "glm45_air_moe_te",
    }:
        dense_no_mlp = _dense_layer_params(spec, gated=True, gqa=True) - hidden * int(spec["ffn_hidden_size"]) * 3
        if family.startswith("qwen3"):
            experts = int(spec.get("qwen_moe_experts", 1))
            topk = int(spec.get("qwen_moe_topk_small" if "30b" in family else "qwen_moe_topk_large", 1))
            expert_ffn = int(spec["ffn_hidden_size"])
        else:
            experts = int(spec.get("mla_experts", 1))
            if family.startswith("kimi"):
                topk = int(spec.get("kimi_topk", 1))
            elif family.startswith("deepseek"):
                topk = int(spec.get("deepseek_topk", 1))
            else:
                topk = int(spec.get("glm_topk", spec.get("deepseek_topk", 1)))
            expert_ffn = int(spec.get("mla_moe_ffn_hidden_size", max(256, spec["ffn_hidden_size"] // 4)))
        expert = hidden * expert_ffn * 3
        shared = hidden * int(spec.get("mla_shared_expert_intermediate_size", 0)) * 3
        mtp = (
            layers * hidden * hidden
            if family in {"deepseek_v3_mla_moe_mtp", "deepseek_v3_mla_moe_mtp_te", "glm45_air_moe", "glm45_air_moe_te"}
            else 0
        )
        total = embedding + layers * (dense_no_mlp + experts * expert + shared) + mtp
        active = embedding + layers * (dense_no_mlp + topk * expert + shared) + mtp
        return total, active

    per_layer = _dense_layer_params(spec, gated=True, gqa=True)
    total = embedding + layers * per_layer
    return total, total


def scaling_recipe(family: str, scale_label: str) -> ScalingRecipe:
    if family not in ARCHITECTURE_FAMILIES:
        raise KeyError(f"Unknown architecture family: {family}")
    family_cfg = ARCHITECTURE_FAMILIES[family]
    spec = scale_spec(scale_label, str(family_cfg["arch_key"]))
    total, active = estimate_params(family, spec)
    return ScalingRecipe(
        family=family,
        scale_label=scale_label,
        run_id=run_id(family, scale_label),
        recipe=recipe_name(family, scale_label),
        tokenizer_id=str(family_cfg["tokenizer_id"]),
        spec=spec,
        estimated_total_params=int(total),
        estimated_active_params=int(active),
    )


def all_scaling_recipes() -> list[ScalingRecipe]:
    return [
        scaling_recipe(family, scale_label)
        for scale_label in SCALE_SPECS
        for family in ARCHITECTURE_FAMILIES
    ]


def as_metadata_row(family: str, scale_label: str) -> dict[str, Any]:
    recipe = scaling_recipe(family, scale_label)
    row: dict[str, Any] = {
        "family": recipe.family,
        "scale_label": recipe.scale_label,
        "run_id": recipe.run_id,
        "recipe": recipe.recipe,
        "tokenizer_id": recipe.tokenizer_id,
        "estimated_total_params": recipe.estimated_total_params,
        "estimated_active_params": recipe.estimated_active_params,
    }
    for key in (
        "num_layers",
        "hidden_size",
        "ffn_hidden_size",
        "num_attention_heads",
        "num_query_groups",
        "vocab_size",
        "seq_length",
        "thesis_default_experts",
        "thesis_num_experts",
        "qwen_moe_experts",
        "generic_moe_experts",
        "generic_moe_ffn_hidden_size",
        "mla_experts",
        "mla_moe_ffn_hidden_size",
        "mla_shared_expert_intermediate_size",
        "nemotron_moe_experts",
        "nemotron_moe_topk",
        "nemotron_moe_ffn_hidden_size",
        "nemotron_shared_expert_intermediate_size",
        "qwen_moe_topk_small",
        "qwen_moe_topk_large",
        "kimi_topk",
        "deepseek_topk",
        "glm_topk",
        "mamba_state_dim",
        "mamba_head_dim",
        "hybrid_layer_pattern",
    ):
        if key in recipe.spec:
            row[key] = recipe.spec[key]
    return row
