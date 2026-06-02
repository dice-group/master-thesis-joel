"""Tokenization stage package."""

from __future__ import annotations

from typing import Any

from ...types import ArtifactSpec, StagePlan, StageResult
from .tokenize_stage import stage_tokenize


class TokenizationStage:
    name = "tokenize"

    def plan(self, ctx: Any) -> StagePlan:
        cfg = getattr(ctx, "tokenize_cfg", {})
        enabled = bool(cfg.get("enabled", True)) if isinstance(cfg, dict) else True
        tokenized_dir = getattr(ctx, "tokenized_dir", None)
        artifacts = ()
        if tokenized_dir is not None:
            artifacts = (
                ArtifactSpec(tokenized_dir / "megatron_data_manifest.json", required=False, description="Megatron GPT manifest"),
                ArtifactSpec(tokenized_dir / "tokenized_manifests.json", required=False, description="Multi-tokenizer manifest index"),
                ArtifactSpec(tokenized_dir / "state.json", required=True, description="Tokenization state"),
            )
        return StagePlan(stage=self.name, enabled=enabled, expected_artifacts=artifacts)

    def run(self, ctx: Any, plan: StagePlan) -> StageResult:
        if not plan.enabled:
            return StageResult(stage=self.name, status="skipped", metadata={"reason": "disabled"})
        stage_tokenize(ctx)
        tokenized_dir = getattr(ctx, "tokenized_dir", None)
        artifacts = (tokenized_dir,) if tokenized_dir is not None else ()
        return StageResult(stage=self.name, artifacts=artifacts)

    def validate(self, ctx: Any, result: StageResult) -> None:
        del ctx, result


stage = TokenizationStage()

__all__ = ["TokenizationStage", "stage", "stage_tokenize"]
