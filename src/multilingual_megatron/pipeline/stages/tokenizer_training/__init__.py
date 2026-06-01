"""Tokenizer-training stage package."""

from pipeline.stages.tokenizer_train import stage_tokenizer_train

from ...types import FunctionStage

stage = FunctionStage("tokenizer_train", stage_tokenizer_train, enabled_key="tokenizer_cfg")

__all__ = ["stage"]
