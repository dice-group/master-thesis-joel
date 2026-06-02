"""Compatibility exports for the checkpoint-conversion stage implementation."""

from . import checkpoint_conversion_stage as _impl
from .checkpoint_conversion_stage import (
    CHECKPOINT_EXPORT_INDEX,
    CheckpointConversionConfig,
    resolve_checkpoint_conversion_config,
    stage_checkpoint_conversion,
)

globals().update({name: getattr(_impl, name) for name in dir(_impl) if not name.startswith("__")})


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))


__all__ = [
    "CHECKPOINT_EXPORT_INDEX",
    "CheckpointConversionConfig",
    "resolve_checkpoint_conversion_config",
    "stage_checkpoint_conversion",
]
