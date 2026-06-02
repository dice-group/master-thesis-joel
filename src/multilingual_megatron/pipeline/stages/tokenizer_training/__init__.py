"""Tokenizer-training stage package."""

from __future__ import annotations

from typing import Any

from ...tokenizer_manifest import tokenizer_manifest_path
from ...types import ArtifactSpec, StagePlan, StageResult
from .tokenizer_train_stage import stage_tokenizer_train


class TokenizerTrainingStage:
    name = "tokenizer_train"

    def plan(self, ctx: Any) -> StagePlan:
        cfg = getattr(ctx, "tokenizer_cfg", {})
        enabled = bool(cfg.get("enabled", False)) if isinstance(cfg, dict) else False
        artifacts = ()
        if enabled:
            artifacts = (
                ArtifactSpec(
                    tokenizer_manifest_path(ctx),
                    required=True,
                    description="Tokenizer-training manifest",
                ),
            )
        return StagePlan(stage=self.name, enabled=enabled, expected_artifacts=artifacts)

    def run(self, ctx: Any, plan: StagePlan) -> StageResult:
        if not plan.enabled:
            return StageResult(stage=self.name, status="skipped", metadata={"reason": "disabled"})
        stage_tokenizer_train(ctx)
        return StageResult(stage=self.name, artifacts=(tokenizer_manifest_path(ctx),))

    def validate(self, ctx: Any, result: StageResult) -> None:
        del ctx, result


stage = TokenizerTrainingStage()

__all__ = ["TokenizerTrainingStage", "stage", "stage_tokenizer_train"]
