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

"""Register generated fair-tier and scaling recipe names."""

from __future__ import annotations

from ..scaling_registry import (
    ARCHITECTURE_FAMILIES,
    SCALE_SPECS,
    recipe_name as _scaling_recipe_name,
)
from .deepseek_gemma import (
    _deepseek_mla_moe_config,
    _deepseek_mla_moe_mtp_config,
    _gemma3_fair_config,
    _kimi_mla_moe_config,
)
from .generic import (
    _generic_dense_gpt_config,
    _generic_moe_gpt_config,
    _glm_dense_config,
    _thesis_dense_config,
    _thesis_switch_moe_config,
)
from .nemotron import _nemotron_hybrid_fair_config
from .qwen import (
    _qwen3_dense_config,
    _qwen3_moe_large_config,
    _qwen3_moe_small_config,
)
from .registration import _make_fair_recipe, _make_scaling_recipe
from .specs import FAIR_TIER_SPECS
from .stage3 import STAGE3_RECIPES


RECIPE_EXPORTS: dict[str, object] = {}


def _export(name: str, recipe: object) -> None:
    RECIPE_EXPORTS[name] = recipe
    globals()[name] = recipe


_FAIR_BUILDERS = (
    ("dense_gpt", "dense", _generic_dense_gpt_config),
    ("generic_moe", "generic_moe", _generic_moe_gpt_config),
    ("qwen3_dense", "qwen3_dense", _qwen3_dense_config),
    ("glm_dense", "glm_dense", _glm_dense_config),
    ("gemma3", "gemma3", _gemma3_fair_config),
    ("nemotron_hybrid", "nemotron_hybrid", _nemotron_hybrid_fair_config),
    ("kimi_k25_mla_moe", "mla_moe", _kimi_mla_moe_config),
    ("deepseek_v3_mla_moe_mtp", "mla_moe", _deepseek_mla_moe_mtp_config),
    ("deepseek_v3_mla_moe", "mla_moe", _deepseek_mla_moe_config),
)


for _tier_name in FAIR_TIER_SPECS:
    for _family_name, _arch_key, _builder in _FAIR_BUILDERS:
        _recipe_name = f"{_family_name}_fair_{_tier_name}_pretrain_config"
        _export(
            _recipe_name,
            _make_fair_recipe(_recipe_name, _tier_name, _arch_key, _builder),
        )

    _small_arch = "qwen3_moe_small" if _tier_name == "t15" else "qwen3_moe"
    _small_name = f"qwen3_30b_a3b_moe_fair_{_tier_name}_pretrain_config"
    _export(
        _small_name,
        _make_fair_recipe(
            _small_name,
            _tier_name,
            _small_arch,
            _qwen3_moe_small_config,
        ),
    )

    _large_arch = "qwen3_moe_large" if _tier_name == "t15" else "qwen3_moe"
    _large_name = f"qwen3_235b_a22b_moe_fair_{_tier_name}_pretrain_config"
    _export(
        _large_name,
        _make_fair_recipe(
            _large_name,
            _tier_name,
            _large_arch,
            _qwen3_moe_large_config,
        ),
    )


_SCALING_BUILDERS = {
    "thesis_dense": _thesis_dense_config,
    "thesis_switch_moe": _thesis_switch_moe_config,
    "dense": _generic_dense_gpt_config,
    "generic_moe": _generic_moe_gpt_config,
    "qwen3_dense": _qwen3_dense_config,
    "glm_dense": _glm_dense_config,
    "qwen3_moe_small": _qwen3_moe_small_config,
    "qwen3_moe_large": _qwen3_moe_large_config,
    "gemma3": _gemma3_fair_config,
    "nemotron_hybrid": _nemotron_hybrid_fair_config,
    "kimi_mla_moe": _kimi_mla_moe_config,
    "deepseek_mla_moe_mtp": _deepseek_mla_moe_mtp_config,
    "deepseek_mla_moe": _deepseek_mla_moe_config,
}


for _scale_label in SCALE_SPECS:
    for _family, _family_cfg in ARCHITECTURE_FAMILIES.items():
        _builder_name = str(_family_cfg["builder"])
        _recipe_name = _scaling_recipe_name(_family, _scale_label)
        _export(
            _recipe_name,
            _make_scaling_recipe(
                _recipe_name,
                _scale_label,
                str(_family_cfg["arch_key"]),
                _SCALING_BUILDERS[_builder_name],
            ),
        )


for _recipe_name, _recipe in STAGE3_RECIPES.items():
    _export(_recipe_name, _recipe)


__all__ = tuple(sorted(RECIPE_EXPORTS))
