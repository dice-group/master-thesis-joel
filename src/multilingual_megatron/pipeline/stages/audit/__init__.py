"""Audit stage package."""

from ...types import FunctionStage
from .stage import stage_audit

stage = FunctionStage("audit", stage_audit, enabled_key="audit_cfg")

__all__ = ["stage"]
