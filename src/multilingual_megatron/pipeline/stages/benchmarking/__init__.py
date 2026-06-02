"""Benchmarking and baseline-evaluation stage package."""

from __future__ import annotations

from typing import Any

from ...types import ArtifactSpec, StagePlan, StageResult
from .baseline_eval_stage import stage_baseline_eval
from .benchmark_stage import stage_benchmark


class BenchmarkStage:
    name = "benchmark"

    def plan(self, ctx: Any) -> StagePlan:
        cfg = getattr(ctx, "benchmark_cfg", {})
        enabled = bool(cfg.get("enabled", False)) if isinstance(cfg, dict) else False
        benchmark_root = getattr(ctx, "benchmark_root", None)
        artifacts = ()
        if enabled and benchmark_root is not None:
            artifacts = (
                ArtifactSpec(benchmark_root / "benchmark_summary.json", required=True, description="Benchmark summary"),
            )
        return StagePlan(stage=self.name, enabled=enabled, expected_artifacts=artifacts)

    def run(self, ctx: Any, plan: StagePlan) -> StageResult:
        if not plan.enabled:
            return StageResult(stage=self.name, status="skipped", metadata={"reason": "disabled"})
        stage_benchmark(ctx)
        benchmark_root = getattr(ctx, "benchmark_root", None)
        artifacts = (benchmark_root / "benchmark_summary.json",) if benchmark_root is not None else ()
        return StageResult(stage=self.name, artifacts=artifacts)

    def validate(self, ctx: Any, result: StageResult) -> None:
        del ctx, result


class BaselineEvalStage:
    name = "baseline_eval"

    def plan(self, ctx: Any) -> StagePlan:
        cfg = getattr(ctx, "baseline_eval_cfg", {})
        enabled = bool(cfg.get("enabled", False)) if isinstance(cfg, dict) else False
        baseline_root = getattr(ctx, "baseline_cache_root", None)
        artifacts = ()
        if enabled and baseline_root is not None:
            artifacts = (
                ArtifactSpec(baseline_root / "manifest.json", required=True, description="Baseline eval cache manifest"),
            )
        return StagePlan(stage=self.name, enabled=enabled, expected_artifacts=artifacts)

    def run(self, ctx: Any, plan: StagePlan) -> StageResult:
        if not plan.enabled:
            return StageResult(stage=self.name, status="skipped", metadata={"reason": "disabled"})
        stage_baseline_eval(ctx)
        baseline_root = getattr(ctx, "baseline_cache_root", None)
        artifacts = (baseline_root / "manifest.json",) if baseline_root is not None else ()
        return StageResult(stage=self.name, artifacts=artifacts)

    def validate(self, ctx: Any, result: StageResult) -> None:
        if result.status == "skipped" or bool(getattr(getattr(ctx, "args", object()), "dry_run", False)):
            return
        for artifact in result.artifacts:
            if not artifact.exists():
                raise SystemExit(f"baseline_eval expected artifact missing: {artifact}")


benchmark_stage = BenchmarkStage()
baseline_eval_stage = BaselineEvalStage()

__all__ = [
    "BaselineEvalStage",
    "BenchmarkStage",
    "baseline_eval_stage",
    "benchmark_stage",
    "stage_baseline_eval",
    "stage_benchmark",
]
