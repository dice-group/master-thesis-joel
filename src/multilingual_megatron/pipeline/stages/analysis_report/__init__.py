"""Analysis/report stage package."""

from pipeline.stages.summary import stage_summary

from ...types import FunctionStage

stage = FunctionStage("summary", stage_summary, enabled_key="summary_cfg")

__all__ = ["stage"]
