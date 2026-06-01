from __future__ import annotations

from ..runtime import (
    _dump_json,
    _missing_modules,
    _save_stage_state,
    _should_skip_stage,
    _stage_signature,
)
from ...checks import check_train
from ...context import PipelineContext
from ...training import (
    build_training_cmd,
    describe_run_tokenization,
    describe_training_run,
    resolve_training_stage_config,
    run_training_variant,
)


def stage_train(ctx: PipelineContext) -> None:
    if "train" in ctx.active_stages and bool(ctx.train_cfg.get("enabled", True)):
        backend = str(ctx.train_cfg.get("backend", "")).strip().lower()
        required_modules = ["datasets", "transformers", "torch"] if backend not in {"megatron_bridge", "bridge"} else []
        missing = _missing_modules(required_modules)
        if missing:
            raise SystemExit(f"Missing Python modules for train stage: {missing}")
        train_cfg_for_stage, resolved_model_path, runs = resolve_training_stage_config(ctx)
        ctx.train_root.mkdir(parents=True, exist_ok=True)
        signature = _stage_signature(
            {
                "stage": "train",
                "cfg": train_cfg_for_stage,
                "tokenized_dir": str(ctx.tokenized_dir),
            }
        )
        expected = [ctx.train_root / run["id"] / "train_results.json" for run in runs]
        if _should_skip_stage(
            state_path=ctx.state_path,
            stage="train",
            signature=signature,
            expected_artifacts=expected,
            force_stages=ctx.force_stages,
            dry_run=ctx.args.dry_run,
        ):
            ctx.logger.info("[SKIP] train stage (cache hit)")
        else:
            # Collect pending runs (skip already-complete ones).
            pending: list[
                tuple[dict, str, str, Path, Path]
            ] = []  # (run_cfg, run_id, run_name_label, output_dir, log_path)
            for run in runs:
                run_id, run_name_label, output_dir, run_log_path = describe_training_run(
                    ctx,
                    run=run,
                    train_cfg_for_stage=train_cfg_for_stage,
                )
                train_results = output_dir / "train_results.json"
                trainer_state = output_dir / "trainer_state.json"
                done = output_dir / ".training_complete"
                if (
                    "train" not in ctx.force_stages
                    and (not ctx.args.dry_run)
                    and train_results.exists()
                    and trainer_state.exists()
                    and done.exists()
                ):
                    ctx.logger.info("[SKIP] train run %s (already complete)", run_id)
                    continue
                output_dir.mkdir(parents=True, exist_ok=True)
                pending.append((run, run_id, run_name_label, output_dir, run_log_path))

            if pending and hasattr(ctx.executor, "run_batch") and len(pending) > 1:
                # Parallel path: build all commands, submit as a batch.
                jobs: list[tuple[list[str], dict[str, str], Path]] = []
                for run, _run_id, run_name_label, output_dir, log_path in pending:
                    cmd, run_env = build_training_cmd(
                        repo_root=ctx.repo_root,
                        env=ctx.env,
                        output_dir=output_dir,
                        run_cfg=run,
                        common=train_cfg_for_stage,
                        language_map_path=ctx.language_map_path,
                        tokenized_path=ctx.tokenized_dir,
                        run_name=run_name_label,
                    )
                    jobs.append((cmd, run_env, log_path))
                ctx.logger.info(
                    "[BATCH] Submitting %d training runs via %s",
                    len(jobs),
                    type(ctx.executor).__name__,
                )
                ctx.executor.run_batch(jobs, dry_run=ctx.args.dry_run)
                # After batch completes, mark each output dir as done.
                if not ctx.args.dry_run:
                    for _run, _run_id, _label, output_dir, _log_path in pending:
                        (output_dir / ".training_complete").write_text("ok\n", encoding="utf-8")
            else:
                # Sequential path: one run at a time (single run or LocalExecutor).
                for run, _run_id, run_name_label, output_dir, log_path in pending:
                    run_training_variant(
                        repo_root=ctx.repo_root,
                        env=ctx.env,
                        output_dir=output_dir,
                        run_cfg=run,
                        common=train_cfg_for_stage,
                        language_map_path=ctx.language_map_path,
                        tokenized_path=ctx.tokenized_dir,
                        run_name=run_name_label,
                        log_path=log_path,
                        dry_run=ctx.args.dry_run,
                        executor=ctx.executor,
                    )

            # Write lineage manifests for all completed runs.
            if not ctx.args.dry_run:
                for run, run_id, _label, output_dir, _log_path in pending:
                    tokenization = describe_run_tokenization(
                        tokenized_path=ctx.tokenized_dir,
                        run_cfg=run,
                        common=train_cfg_for_stage,
                    )
                    _dump_json(
                        output_dir / "model_tokenizer_lineage.json",
                        {
                            "run_id": run_id,
                            "model_name_or_path": resolved_model_path,
                            "tokenized_path": str(ctx.tokenized_dir.resolve()),
                            "tokenization": tokenization,
                        },
                    )
                _save_stage_state(ctx.state_path, "train", signature, [str(path) for path in expected])
                check_train(ctx.train_root, runs, dry_run=ctx.args.dry_run)
