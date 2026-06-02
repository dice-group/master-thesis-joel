"""Compatibility exports for the final-loss stage implementation."""

from . import final_loss_stage as _impl
from .final_loss_stage import (
    FINAL_LOSS_INDEX,
    FINAL_LOSS_MANIFEST,
    FinalLossConfig,
    FinalLossStage,
    resolve_final_loss_config,
    stage,
    stage_final_loss,
)

globals().update({name: getattr(_impl, name) for name in dir(_impl) if not name.startswith("__")})


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))


__all__ = [
    "FINAL_LOSS_INDEX",
    "FINAL_LOSS_MANIFEST",
    "FinalLossConfig",
    "FinalLossStage",
    "resolve_final_loss_config",
    "stage",
    "stage_final_loss",
]
