"""Sampling stage package."""

from ...types import FunctionStage
from .stage import stage_sample

stage = FunctionStage("sample", stage_sample, enabled_key="sample_cfg")

__all__ = ["stage"]
