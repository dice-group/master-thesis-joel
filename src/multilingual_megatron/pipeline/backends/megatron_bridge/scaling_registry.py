#!/usr/bin/env python3
"""Scale registry for sparse architecture throughput probes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


ARCHITECTURE_FAMILIES = {
    "scaling_dense": {
        "arch_key": "scaling_switch",
        "tokenizer_id": "multilingual_sp_unigram_64k_k200_s03",
        "builder": "scaling_dense",
    },
    "scaling_switch_moe": {
        "arch_key": "scaling_switch",
        "tokenizer_id": "multilingual_sp_unigram_64k_k200_s03",
        "builder": "scaling_switch_moe",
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
}


SCALE_SPECS: dict[str, dict[str, int]] = {
    "scaling_a": {
        "target_active_params": 92_798_976,
        "num_layers": 8,
        "hidden_size": 512,
        "ffn_hidden_size": 1536,
        "num_attention_heads": 8,
        "num_query_groups": 8,
        "vocab_size": 64_000,
        "seq_length": 2048,
        "scaling_default_experts": 4,
    },
    "scaling_b": {
        "target_active_params": 190_316_544,
        "num_layers": 12,
        "hidden_size": 768,
        "ffn_hidden_size": 2304,
        "num_attention_heads": 12,
        "num_query_groups": 12,
        "vocab_size": 64_000,
        "seq_length": 2048,
        "scaling_default_experts": 4,
    },
    "scaling_c": {
        "target_active_params": 349_175_808,
        "num_layers": 16,
        "hidden_size": 1024,
        "ffn_hidden_size": 3072,
        "num_attention_heads": 16,
        "num_query_groups": 16,
        "vocab_size": 64_000,
        "seq_length": 2048,
        "scaling_default_experts": 4,
    },
    "scaling_d": {
        "target_active_params": 589_824_000,
        "num_layers": 20,
        "hidden_size": 1280,
        "ffn_hidden_size": 3840,
        "num_attention_heads": 20,
        "num_query_groups": 20,
        "vocab_size": 64_000,
        "seq_length": 2048,
        "scaling_default_experts": 4,
    },
    # Stage 1 larger-model stress-test geometry.
    "scaling_l26": {
        "target_active_params": 1_148_878_848,
        "num_layers": 26,
        "hidden_size": 1664,
        "ffn_hidden_size": 4992,
        "num_attention_heads": 26,
        "num_query_groups": 26,
        "vocab_size": 64_000,
        "seq_length": 2048,
        "scaling_default_experts": 32,
    },
    "100m": {
        "target_total_params": 100_000_000,
        "target_active_params": 100_000_000,
        "num_layers": 6,
        "hidden_size": 512,
        "ffn_hidden_size": 2048,
        "num_attention_heads": 8,
        "num_query_groups": 4,
        "generic_moe_experts": 2,
    },
    "150m_active": {
        "target_total_params": 150_000_000,
        "target_active_params": 150_000_000,
        "num_layers": 8,
        "hidden_size": 768,
        "ffn_hidden_size": 1024,
        "num_attention_heads": 8,
        "num_query_groups": 4,
        "generic_moe_experts": 8,
    },
    "300m": {
        "target_total_params": 300_000_000,
        "target_active_params": 300_000_000,
        "num_layers": 12,
        "hidden_size": 768,
        "ffn_hidden_size": 3072,
        "num_attention_heads": 12,
        "num_query_groups": 6,
        "generic_moe_experts": 4,
    },
    "600m_active": {
        "target_total_params": 600_000_000,
        "target_active_params": 600_000_000,
        "num_layers": 28,
        "hidden_size": 1024,
        "ffn_hidden_size": 4096,
        "num_attention_heads": 16,
        "num_query_groups": 8,
        "generic_moe_experts": 8,
    },
    "1b1_narrow_active": {
        "target_total_params": 1_100_000_000,
        "target_active_params": 1_100_000_000,
        "num_layers": 48,
        "hidden_size": 1280,
        "ffn_hidden_size": 5120,
        "num_attention_heads": 20,
        "num_query_groups": 10,
        "generic_moe_experts": 4,
    },
    "1b18_narrow_active": {
        "target_total_params": 1_180_000_000,
        "target_active_params": 1_180_000_000,
        "num_layers": 52,
        "hidden_size": 1280,
        "ffn_hidden_size": 5120,
        "num_attention_heads": 20,
        "num_query_groups": 10,
        "generic_moe_experts": 4,
    },
    "1b2_active": {
        "target_total_params": 1_200_000_000,
        "target_active_params": 1_200_000_000,
        "num_layers": 36,
        "hidden_size": 1536,
        "ffn_hidden_size": 6144,
        "num_attention_heads": 24,
        "num_query_groups": 12,
        "generic_moe_experts": 4,
    },
    "1b27_active": {
        "target_total_params": 1_270_000_000,
        "target_active_params": 1_270_000_000,
        "num_layers": 38,
        "hidden_size": 1536,
        "ffn_hidden_size": 6144,
        "num_attention_heads": 24,
        "num_query_groups": 12,
        "generic_moe_experts": 4,
    },
    "1b3": {
        "target_total_params": 1_300_000_000,
        "target_active_params": 1_300_000_000,
        "num_layers": 24,
        "hidden_size": 1536,
        "ffn_hidden_size": 6144,
        "num_attention_heads": 24,
        "num_query_groups": 12,
        "generic_moe_experts": 8,
    },
    "2b7": {
        "target_total_params": 2_700_000_000,
        "target_active_params": 2_700_000_000,
        "num_layers": 32,
        "hidden_size": 2048,
        "ffn_hidden_size": 8192,
        "num_attention_heads": 32,
        "num_query_groups": 16,
        "generic_moe_experts": 8,
    },
    "6b_to_8b": {
        "target_total_params": 7_000_000_000,
        "target_active_params": 7_000_000_000,
        "num_layers": 40,
        "hidden_size": 3072,
        "ffn_hidden_size": 12288,
        "num_attention_heads": 24,
        "num_query_groups": 12,
        "generic_moe_experts": 12,
    },
    "13b": {
        "target_total_params": 13_000_000_000,
        "target_active_params": 13_000_000_000,
        "num_layers": 40,
        "hidden_size": 4096,
        "ffn_hidden_size": 16384,
        "num_attention_heads": 32,
        "num_query_groups": 16,
        "generic_moe_experts": 16,
    },
    "27b": {
        "target_total_params": 27_000_000_000,
        "target_active_params": 27_000_000_000,
        "num_layers": 56,
        "hidden_size": 5120,
        "ffn_hidden_size": 20480,
        "num_attention_heads": 40,
        "num_query_groups": 20,
        "generic_moe_experts": 24,
    },
}


SCALE_ARCH_OVERRIDES: dict[str, dict[str, dict[str, int]]] = {
    "100m": {
        "dense": {"num_layers": 6, "hidden_size": 512, "ffn_hidden_size": 2560, "num_attention_heads": 8},
        "generic_moe": {"num_layers": 6, "hidden_size": 512, "ffn_hidden_size": 1280, "num_attention_heads": 8},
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
    },
    "300m": {
        "dense": {"num_layers": 8, "hidden_size": 1280, "ffn_hidden_size": 2560, "num_attention_heads": 10},
        "generic_moe": {"num_layers": 4, "hidden_size": 1280, "ffn_hidden_size": 1280, "num_attention_heads": 10},
    },
    "600m_active": {
        "dense": {"num_layers": 36, "hidden_size": 1024, "ffn_hidden_size": 4096, "num_attention_heads": 16},
        "generic_moe": {"num_layers": 36, "hidden_size": 1024, "ffn_hidden_size": 4096, "num_attention_heads": 16},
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
    },
    "2b7": {
    },
    "6b_to_8b": {
    },
    "13b": {
    },
    "27b": {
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
    if family == "scaling_dense":
        active = 2 * embedding + 13 * layers * hidden * hidden
        return active, active
    if family == "scaling_switch_moe":
        experts = int(spec.get("scaling_num_experts", spec.get("scaling_default_experts", 4)))
        total = 2 * embedding + (4 + 9 * experts) * layers * hidden * hidden
        active = 2 * embedding + 13 * layers * hidden * hidden
        return total, active
    if family == "dense_gpt":
        per_layer = _dense_layer_params(spec, gated=False, gqa=False)
        total = embedding + layers * per_layer
        return total, total

    if family == "generic_moe":
        dense_no_mlp = _dense_layer_params(spec, gated=False, gqa=False) - hidden * int(spec["ffn_hidden_size"]) * 2
        expert = hidden * int(spec.get("generic_moe_ffn_hidden_size", spec["ffn_hidden_size"])) * 2
        experts = int(spec.get("generic_moe_experts", 1))
        total = embedding + layers * (dense_no_mlp + experts * expert)
        active = embedding + layers * (dense_no_mlp + expert)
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
        "scaling_default_experts",
        "scaling_num_experts",
        "generic_moe_experts",
        "generic_moe_ffn_hidden_size",
    ):
        if key in recipe.spec:
            row[key] = recipe.spec[key]
    return row
