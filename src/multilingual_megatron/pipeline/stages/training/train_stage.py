from __future__ import annotations

from typing import Any

from ..runtime import _missing_modules, _save_stage_state, _should_skip_stage, _stage_signature
from ...checks import check_train
from ...context import PipelineContext
from ...types import ArtifactSpec, StagePlan, StageResult
from .config import resolve_training_stage_config
from .planner import (
    TRAINING_MANIFEST_NAME,
    TRAINING_RUN_MANIFEST_NAME,
    TrainingRunPlan,
    build_training_run_plan,
    core_run_artifacts_exist,
    run_is_complete,
    write_model_tokenizer_lineage,
    write_training_command_plan,
    write_training_manifest,
    write_training_run_manifest,
)


def _run_training_plan(ctx: PipelineContext, plan: TrainingRunPlan) -> None:
    ctx.executor.run(plan.cmd, plan.env, ctx.args.dry_run, plan.log_path)


def _write_success_artifacts(
    ctx: PipelineContext,
    *,
    plan: TrainingRunPlan,
    resolved_model_path: str,
) -> None:
    write_model_tokenizer_lineage(
        plan=plan,
        model_name_or_path=resolved_model_path,
        tokenized_path=ctx.tokenized_dir,
    )
    write_training_run_manifest(
        plan=plan,
        status="complete",
        model_name_or_path=resolved_model_path,
        tokenized_path=ctx.tokenized_dir,
    )


def stage_train(ctx: PipelineContext) -> None:
    if "train" not in ctx.active_stages or not bool(ctx.train_cfg.get("enabled", True)):
        return

    backend = str(ctx.train_cfg.get("backend", "")).strip().lower()
    required_modules = ["datasets", "transformers", "torch"] if backend not in {"megatron_bridge", "bridge"} else []
    missing = _missing_modules(required_modules)
    if missing:
        raise SystemExit(f"Missing Python modules for train stage: {missing}")

    train_cfg_for_stage, resolved_model_path, runs = resolve_training_stage_config(ctx)
    ctx.train_root.mkdir(parents=True, exist_ok=True)
    plans = [build_training_run_plan(ctx, run=run, common=train_cfg_for_stage) for run in runs]
    signature = _stage_signature(
        {
            "stage": "train",
            "cfg": train_cfg_for_stage,
            "tokenized_dir": str(ctx.tokenized_dir),
        }
    )
    expected = [artifact for plan in plans for artifact in plan.expected_artifacts]
    expected.append(ctx.train_root / TRAINING_MANIFEST_NAME)
    if _should_skip_stage(
        state_path=ctx.state_path,
        stage="train",
        signature=signature,
        expected_artifacts=expected,
        force_stages=ctx.force_stages,
        dry_run=ctx.args.dry_run,
    ):
        ctx.logger.info("[SKIP] train stage (cache hit)")
        return

    pending: list[TrainingRunPlan] = []
    for plan in plans:
        plan.output_dir.mkdir(parents=True, exist_ok=True)
        write_training_command_plan(plan)
        if "train" not in ctx.force_stages and not ctx.args.dry_run and run_is_complete(plan):
            ctx.logger.info("[SKIP] train run %s (already complete)", plan.run_id)
            continue
        pending.append(plan)

    if pending and hasattr(ctx.executor, "run_batch") and len(pending) > 1:
        jobs = [(plan.cmd, plan.env, plan.log_path) for plan in pending]
        ctx.logger.info("[BATCH] Submitting %d training runs via %s", len(jobs), type(ctx.executor).__name__)
        ctx.executor.run_batch(jobs, dry_run=ctx.args.dry_run)
    else:
        for plan in pending:
            _run_training_plan(ctx, plan)

    if not ctx.args.dry_run:
        for plan in pending:
            if core_run_artifacts_exist(plan):
                _write_success_artifacts(ctx, plan=plan, resolved_model_path=resolved_model_path)
            else:
                write_training_run_manifest(
                    plan=plan,
                    status="missing_artifacts",
                    model_name_or_path=resolved_model_path,
                    tokenized_path=ctx.tokenized_dir,
                )
        for plan in plans:
            if plan not in pending and run_is_complete(plan):
                _write_success_artifacts(ctx, plan=plan, resolved_model_path=resolved_model_path)
        manifest_path = write_training_manifest(train_root=ctx.train_root, plans=plans)
        _save_stage_state(ctx.state_path, "train", signature, [str(path) for path in expected] + [str(manifest_path)])
        check_train(ctx.train_root, runs, dry_run=ctx.args.dry_run)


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
