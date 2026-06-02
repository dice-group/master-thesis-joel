"""Training stage package."""

from __future__ import annotations

from typing import Any

from ...types import ArtifactSpec, StagePlan, StageResult
from .planner import TRAINING_MANIFEST_NAME
from .train_stage import stage_train


class TrainingStage:
    name = "train"

    def plan(self, ctx: Any) -> StagePlan:
        cfg = getattr(ctx, "train_cfg", {})
        enabled = bool(cfg.get("enabled", True)) if isinstance(cfg, dict) else True
        train_root = getattr(ctx, "train_root", None)
        artifacts = ()
        if enabled and train_root is not None:
            artifacts = (
                ArtifactSpec(train_root / TRAINING_MANIFEST_NAME, required=True, description="Aggregate training manifest"),
            )
        return StagePlan(stage=self.name, enabled=enabled, expected_artifacts=artifacts)

    def run(self, ctx: Any, plan: StagePlan) -> StageResult:
        if not plan.enabled:
            return StageResult(stage=self.name, status="skipped", metadata={"reason": "disabled"})
        stage_train(ctx)
        train_root = getattr(ctx, "train_root", None)
        artifacts = (train_root / TRAINING_MANIFEST_NAME,) if train_root is not None else ()
        return StageResult(stage=self.name, artifacts=artifacts)

    def validate(self, ctx: Any, result: StageResult) -> None:
        del ctx, result


stage = TrainingStage()

__all__ = ["TrainingStage", "stage", "stage_train"]
