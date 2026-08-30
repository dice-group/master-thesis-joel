"""Dynamic fair-tier and scaling-recipe factories."""

from __future__ import annotations

from ..scaling_registry import SCALE_SPECS, scale_spec as _scaling_scale_spec
from .specs import FAIR_TIER_ARCH_SPECS, FAIR_TIER_SPECS


def _tier_spec(tier: str) -> dict[str, int]:
    try:
        return FAIR_TIER_SPECS[tier]
    except KeyError as exc:
        raise ValueError(f"Unknown fair tier: {tier}") from exc


def _arch_tier_spec(tier: str, arch: str) -> dict[str, int]:
    spec = dict(_tier_spec(tier))
    arch_specs = FAIR_TIER_ARCH_SPECS.get(tier, {})
    spec.update(arch_specs.get(arch, {}))
    return spec


def _make_fair_recipe(name: str, tier: str, arch: str, builder):
    def _recipe() -> ConfigContainer:
        return builder(_arch_tier_spec(tier, arch))

    _recipe.__name__ = name
    _recipe.__qualname__ = name
    _recipe.__module__ = builder.__module__
    tier_spec = _tier_spec(tier)
    target = tier_spec.get("target_active_params", tier_spec.get("target_total_params"))
    target_kind = "active" if "target_active_params" in tier_spec else "trainable"
    _recipe.__doc__ = (
        f"Return the {tier.upper()} parameter-matched fair-comparison config for "
        f"{name.removesuffix('_pretrain_config')} targeting about {target:,} {target_kind} parameters."
    )
    return _recipe


def _make_scaling_recipe(name: str, scale_label: str, arch_key: str, builder):
    def _recipe() -> ConfigContainer:
        return builder(_scaling_scale_spec(scale_label, arch_key))

    _recipe.__name__ = name
    _recipe.__qualname__ = name
    _recipe.__module__ = builder.__module__
    target = SCALE_SPECS[scale_label].get("target_active_params", SCALE_SPECS[scale_label].get("target_total_params"))
    _recipe.__doc__ = (
        f"Return the sparse throughput-scaling config for "
        f"{name.removesuffix('_pretrain_config')} targeting about {target:,} parameters."
    )
    return _recipe
