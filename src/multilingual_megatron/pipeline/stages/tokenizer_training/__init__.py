"""Tokenizer-training stage package."""

from ...types import FunctionStage
from .stage import stage_tokenizer_train

stage = FunctionStage("tokenizer_train", stage_tokenizer_train, enabled_key="tokenizer_cfg")

__all__ = ["stage"]
