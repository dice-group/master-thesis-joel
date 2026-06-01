"""Audit stage package."""

from pipeline.stages.audit import stage_audit

from ...types import FunctionStage

stage = FunctionStage("audit", stage_audit, enabled_key="audit_cfg")

__all__ = ["stage"]
