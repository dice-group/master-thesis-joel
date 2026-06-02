"""Checkpoint-conversion stage package."""

from __future__ import annotations

from typing import Any

from ...types import ArtifactSpec, StagePlan, StageResult
from .checkpoint_conversion_stage import CHECKPOINT_EXPORT_INDEX, resolve_checkpoint_conversion_config, stage_checkpoint_conversion


class CheckpointConversionStage:
    name = "checkpoint_conversion"

    def plan(self, ctx: Any) -> StagePlan:
        cfg = resolve_checkpoint_conversion_config(ctx)
        artifacts = ()
        if cfg.enabled:
            artifacts = (
                ArtifactSpec(cfg.output_dir / CHECKPOINT_EXPORT_INDEX, required=True, description="Checkpoint export index"),
            )
        return StagePlan(stage=self.name, enabled=cfg.enabled, expected_artifacts=artifacts)

    def run(self, ctx: Any, plan: StagePlan) -> StageResult:
        if not plan.enabled:
            return StageResult(stage=self.name, status="skipped", metadata={"reason": "disabled"})
        stage_checkpoint_conversion(ctx)
        cfg = resolve_checkpoint_conversion_config(ctx)
        return StageResult(stage=self.name, artifacts=(cfg.output_dir / CHECKPOINT_EXPORT_INDEX,))

    def validate(self, ctx: Any, result: StageResult) -> None:
        del ctx, result


stage = CheckpointConversionStage()

__all__ = ["CHECKPOINT_EXPORT_INDEX", "CheckpointConversionStage", "resolve_checkpoint_conversion_config", "stage", "stage_checkpoint_conversion"]
