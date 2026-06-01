"""Analysis/report stage package."""

from ...types import FunctionStage
from .stage import stage_summary

stage = FunctionStage("summary", stage_summary, enabled_key="summary_cfg")

__all__ = ["stage"]
