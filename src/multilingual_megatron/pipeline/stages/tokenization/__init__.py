"""Tokenization stage package."""

from ...types import FunctionStage
from .stage import stage_tokenize

stage = FunctionStage("tokenize", stage_tokenize, enabled_key="tokenize_cfg")

__all__ = ["stage"]
