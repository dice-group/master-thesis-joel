#!/usr/bin/env python3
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

"""Compatibility facade for study-local Megatron Bridge recipes.

Implementations are owned by architecture-family modules under
``study_recipes``. This module retains every existing recipe lookup name used
by pipeline profiles and ``run_study_bridge_recipe``.
"""

from __future__ import annotations

from .scaling_registry import (
    ARCHITECTURE_FAMILIES,
    SCALE_SPECS,
    recipe_name as _scaling_recipe_name,
    scale_spec as _scaling_scale_spec,
)
from .study_recipes.common import _finish_qwen_tokenized_local_config, _kv_channels
from .study_recipes.deepseek_gemma import (
    _LocalGemma3DotProductAttention,
    _LocalMLADotProductAttention,
    _deepseek_mla_moe_config,
    _deepseek_mla_moe_mtp_config,
    _gemma3_fair_config,
    _gemma3_provider_module,
    _is_gemma3_local_attn_layer,
    _kimi_mla_moe_config,
    _local_gemma3_layer_spec,
    _local_mla_layer_spec,
    _local_mtp_block_spec,
    _mla_moe_fair_config,
    deepseek_v3_mla_moe_mtp_proxy_pretrain_config,
    gemma3_1b_native_proxy_pretrain_config,
    kimi_k25_mla_moe_proxy_pretrain_config,
    stage2_deepseek_v3_mla_moe_l27_pretrain_config,
)
from .study_recipes.generic import (
    _finish_thesis_switch_config,
    _generic_dense_gpt_config,
    _generic_moe_gpt_config,
    _glm_dense_config,
    _pilot_local_layer_spec,
    _thesis_dense_config,
    _thesis_switch_base_config,
    _thesis_switch_moe_config,
    pilot_switch_swiglu_pretrain_config,
)
from .study_recipes.nemotron import (
    _SmokeMambaMixer,
    _local_mamba_hybrid_stack_spec,
    _mamba_pattern,
    _nemotron_hybrid_fair_config,
    nemotron_h_nano_hybrid_proxy_pretrain_config,
    stage2_nemotron3_super_l35_pretrain_config,
)
from .study_recipes.qwen import (
    _qwen3_dense_config,
    _qwen3_moe_fair_config,
    _qwen3_moe_large_config,
    _qwen3_moe_proxy_config,
    _qwen3_moe_small_config,
    qwen3_30b_a3b_moe_proxy_pretrain_config,
    qwen3_235b_a22b_moe_proxy_pretrain_config,
    qwen3_600m_pretrain_config,
    stage2_qwen3_moe_l33_pretrain_config,
)
from .study_recipes.registration import (
    _arch_tier_spec,
    _make_fair_recipe,
    _make_scaling_recipe,
    _tier_spec,
)
from .study_recipes.registry import RECIPE_EXPORTS, _SCALING_BUILDERS
from .study_recipes.specs import FAIR_TIER_ARCH_SPECS, FAIR_TIER_SPECS


globals().update(RECIPE_EXPORTS)

_EXPLICIT_RECIPES = (
    qwen3_600m_pretrain_config,
    pilot_switch_swiglu_pretrain_config,
    qwen3_30b_a3b_moe_proxy_pretrain_config,
    qwen3_235b_a22b_moe_proxy_pretrain_config,
    stage2_qwen3_moe_l33_pretrain_config,
    stage2_nemotron3_super_l35_pretrain_config,
    stage2_deepseek_v3_mla_moe_l27_pretrain_config,
    gemma3_1b_native_proxy_pretrain_config,
    nemotron_h_nano_hybrid_proxy_pretrain_config,
    kimi_k25_mla_moe_proxy_pretrain_config,
    deepseek_v3_mla_moe_mtp_proxy_pretrain_config,
)

# Preserve introspection and serialized callable references through the legacy
# module path even though implementations now live in family modules.
for _recipe in (*_EXPLICIT_RECIPES, *RECIPE_EXPORTS.values()):
    _recipe.__module__ = __name__


__all__ = tuple(recipe.__name__ for recipe in _EXPLICIT_RECIPES) + tuple(
    sorted(RECIPE_EXPORTS)
)
