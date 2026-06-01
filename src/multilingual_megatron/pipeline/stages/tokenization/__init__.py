"""Tokenization stage package."""

from pipeline.stages.tokenize import stage_tokenize

from ...types import FunctionStage

stage = FunctionStage("tokenize", stage_tokenize, enabled_key="tokenize_cfg")

__all__ = ["stage"]
