"""Training stage package."""

from pipeline.stages.train import stage_train

from ...types import FunctionStage

stage = FunctionStage("train", stage_train, enabled_key="train_cfg")

__all__ = ["stage"]
