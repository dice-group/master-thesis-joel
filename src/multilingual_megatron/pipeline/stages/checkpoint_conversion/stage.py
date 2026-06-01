"""Checkpoint-conversion stage implementation."""

from ...types import NoOpStage

stage = NoOpStage("checkpoint_conversion", reason="checkpoint conversion is not configured in this pipeline yet")

__all__ = ["stage"]
