"""Audit stage package."""

from __future__ import annotations

from typing import Any

from ...types import ArtifactSpec, StagePlan, StageResult
from .config import resolve_audit_config
from .audit_stage import stage_audit


class AuditStage:
    name = "audit"

    def plan(self, ctx: Any) -> StagePlan:
        cfg = resolve_audit_config(ctx)
        artifacts = ()
        if cfg.enabled:
            artifacts = (
                ArtifactSpec(cfg.output_path, required=True, description="Tokenization audit report"),
            )
        return StagePlan(stage=self.name, enabled=cfg.enabled, expected_artifacts=artifacts)

    def run(self, ctx: Any, plan: StagePlan) -> StageResult:
        if not plan.enabled:
            return StageResult(stage=self.name, status="skipped", metadata={"reason": "disabled"})
        stage_audit(ctx)
        cfg = resolve_audit_config(ctx)
        return StageResult(stage=self.name, artifacts=(cfg.output_path,))

    def validate(self, ctx: Any, result: StageResult) -> None:
        del ctx, result


stage = AuditStage()

__all__ = ["AuditStage", "stage", "stage_audit"]
