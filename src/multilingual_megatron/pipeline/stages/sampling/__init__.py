"""Sampling stage package."""

from pipeline.stages.sample import stage_sample

from ...types import FunctionStage

stage = FunctionStage("sample", stage_sample, enabled_key="sample_cfg")

__all__ = ["stage"]
