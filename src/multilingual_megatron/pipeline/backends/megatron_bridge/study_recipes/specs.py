"""Declared fair-comparison geometry for study-local recipe families."""

from __future__ import annotations

FAIR_TIER_SPECS = {
    "t1": {
        "target_total_params": 100_000_000,
        "num_layers": 4,
        "hidden_size": 384,
        "ffn_hidden_size": 1024,
        "num_attention_heads": 6,
        "num_query_groups": 3,
    },
    "t2": {
        "target_total_params": 300_000_000,
        "num_layers": 8,
        "hidden_size": 512,
        "ffn_hidden_size": 1536,
        "num_attention_heads": 8,
        "num_query_groups": 4,
    },
    "t15": {
        "target_active_params": 600_000_000,
        "num_layers": 28,
        "hidden_size": 1024,
        "ffn_hidden_size": 4096,
        "num_attention_heads": 16,
        "num_query_groups": 8,
    },
    "t3": {
        "target_total_params": 1_000_000_000,
        "num_layers": 12,
        "hidden_size": 768,
        "ffn_hidden_size": 2048,
        "num_attention_heads": 12,
        "num_query_groups": 4,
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
    },
}
