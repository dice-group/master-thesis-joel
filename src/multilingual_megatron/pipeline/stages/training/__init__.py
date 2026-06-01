"""Training stage package."""

from ...types import FunctionStage
from .stage import stage_train

stage = FunctionStage("train", stage_train, enabled_key="train_cfg")

__all__ = ["stage"]
