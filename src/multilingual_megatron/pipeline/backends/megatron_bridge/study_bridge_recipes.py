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
from .study_recipes.generic import (
    _finish_scaling_switch_config,
    _generic_dense_gpt_config,
    _generic_moe_gpt_config,
    _pilot_local_layer_spec,
    _scaling_dense_config,
    _scaling_switch_base_config,
    _scaling_switch_moe_config,
    pilot_switch_swiglu_pretrain_config,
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
    pilot_switch_swiglu_pretrain_config,
)

# Preserve introspection and serialized callable references through the legacy
# module path even though implementations now live in family modules.
for _recipe in (*_EXPLICIT_RECIPES, *RECIPE_EXPORTS.values()):
    _recipe.__module__ = __name__


__all__ = tuple(recipe.__name__ for recipe in _EXPLICIT_RECIPES) + tuple(
    sorted(RECIPE_EXPORTS)
)
