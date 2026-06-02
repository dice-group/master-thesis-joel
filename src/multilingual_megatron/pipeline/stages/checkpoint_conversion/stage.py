from __future__ import annotations

import json
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..runtime import _dump_json, _run_stage_cmd, _save_stage_state, _should_skip_stage, _stage_signature
from ...context import PipelineContext


CHECKPOINT_EXPORT_MANIFEST = "checkpoint_export_manifest.json"
CHECKPOINT_EXPORT_INDEX = "checkpoint_exports.json"


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


@dataclass(frozen=True, slots=True)
class CheckpointConversionConfig:
    enabled: bool
    output_dir: Path
    mode: str
    command: str
    require_training_complete: bool


def resolve_checkpoint_conversion_config(ctx: PipelineContext) -> CheckpointConversionConfig:
    raw_cfg = getattr(ctx, "profile", {}).get("checkpoint_conversion", {})
    if not isinstance(raw_cfg, dict):
        raw_cfg = {}
    repo_root = Path(getattr(ctx, "repo_root", Path.cwd()))
    output_root = Path(getattr(ctx, "output_root", repo_root / "outputs" / "pipeline_runs" / "default"))
    output_dir_raw = str(raw_cfg.get("output_dir", output_root / "checkpoint_exports")).strip()
    output_dir = Path(output_dir_raw)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    mode = str(raw_cfg.get("mode", "manifest")).strip().lower() or "manifest"
    if mode not in {"manifest", "command"}:
        raise SystemExit(f"checkpoint_conversion.mode must be 'manifest' or 'command' (got {mode!r})")
    command = str(raw_cfg.get("command", "")).strip()
    if mode == "command" and not command:
        raise SystemExit("checkpoint_conversion.mode=command requires checkpoint_conversion.command")
    return CheckpointConversionConfig(
        enabled=_as_bool(raw_cfg.get("enabled", False)),
        output_dir=output_dir,
        mode=mode,
        command=command,
        require_training_complete=_as_bool(raw_cfg.get("require_training_complete", True)),
    )


def _selected_runs(ctx: PipelineContext) -> list[dict[str, Any]]:
    runs = ctx.train_cfg.get("runs", [])
    if not isinstance(runs, list):
        raise SystemExit("checkpoint_conversion requires training.runs to be a list")
    selected_ids = {str(item) for item in getattr(ctx.args, "run_id", []) if str(item).strip()}
    if not selected_ids:
        return [dict(run) for run in runs if isinstance(run, dict)]
    return [dict(run) for run in runs if isinstance(run, dict) and str(run.get("id", "")) in selected_ids]


def _latest_checkpoint_path(train_dir: Path) -> Path:
    checkpoint_dir = train_dir / "checkpoints"
    if not checkpoint_dir.exists():
        return checkpoint_dir
    candidates = sorted([path for path in checkpoint_dir.rglob("*") if path.is_dir()])
    return candidates[-1] if candidates else checkpoint_dir


def _export_status(latest_checkpoint: Path) -> str:
    return "checkpoint_exported" if latest_checkpoint.exists() else "metadata_exported"


def _format_command(template: str, *, run_id: str, train_dir: Path, export_dir: Path, latest_checkpoint: Path) -> list[str]:
    formatted = template.format(
        run_id=run_id,
        train_dir=str(train_dir),
        export_dir=str(export_dir),
        latest_checkpoint=str(latest_checkpoint),
    )
    return shlex.split(formatted)


def _write_export_manifest(
    *,
    cfg: CheckpointConversionConfig,
    run_id: str,
    run_cfg: dict[str, Any],
    train_dir: Path,
    export_dir: Path,
    latest_checkpoint: Path,
    status: str,
) -> Path:
    manifest_path = export_dir / CHECKPOINT_EXPORT_MANIFEST
    payload = {
        "schema_version": 1,
        "stage": "checkpoint_conversion",
        "run_id": run_id,
        "status": status,
        "mode": cfg.mode,
        "source_train_dir": str(train_dir.resolve()),
        "source_checkpoint_dir": str((train_dir / "checkpoints").resolve()),
        "checkpoint_dir_exists": (train_dir / "checkpoints").exists(),
        "latest_checkpoint": str(latest_checkpoint.resolve()) if latest_checkpoint.exists() else None,
        "latest_checkpoint_exists": latest_checkpoint.exists(),
        "export_dir": str(export_dir.resolve()),
        "train_results": str((train_dir / "train_results.json").resolve()),
        "trainer_state": str((train_dir / "trainer_state.json").resolve()),
        "training_run_manifest": str((train_dir / "training_run_manifest.json").resolve()),
        "recipe": run_cfg.get("recipe", ""),
        "backend": run_cfg.get("backend", "megatron_bridge"),
    }
    _dump_json(manifest_path, payload)
    return manifest_path


def stage_checkpoint_conversion(ctx: PipelineContext) -> None:
    if "checkpoint_conversion" not in ctx.active_stages:
        return
    cfg = resolve_checkpoint_conversion_config(ctx)
    if not cfg.enabled:
        return

    runs = _selected_runs(ctx)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    expected = [cfg.output_dir / str(run["id"]) / CHECKPOINT_EXPORT_MANIFEST for run in runs]
    expected.append(cfg.output_dir / CHECKPOINT_EXPORT_INDEX)
    signature = _stage_signature(
        {
            "stage": "checkpoint_conversion",
            "cfg": getattr(ctx, "profile", {}).get("checkpoint_conversion", {}),
            "runs": [run.get("id") for run in runs],
            "train_root": str(ctx.train_root),
        }
    )
    if _should_skip_stage(
        state_path=ctx.state_path,
        stage="checkpoint_conversion",
        signature=signature,
        expected_artifacts=expected,
        force_stages=ctx.force_stages,
        dry_run=ctx.args.dry_run,
    ):
        ctx.logger.info("[SKIP] checkpoint_conversion stage (cache hit)")
        return

    index_runs: dict[str, Any] = {}
    for run in runs:
        run_id = str(run["id"])
        train_dir = ctx.train_root / run_id
        done_path = train_dir / ".training_complete"
        if cfg.require_training_complete and not done_path.exists() and not ctx.args.dry_run:
            raise SystemExit(f"checkpoint_conversion requires completed training for run '{run_id}': {done_path}")
        export_dir = cfg.output_dir / run_id
        export_dir.mkdir(parents=True, exist_ok=True)
        latest_checkpoint = _latest_checkpoint_path(train_dir)
        status = _export_status(latest_checkpoint)
        if cfg.mode == "command":
            cmd = _format_command(
                cfg.command,
                run_id=run_id,
                train_dir=train_dir,
                export_dir=export_dir,
                latest_checkpoint=latest_checkpoint,
            )
            _run_stage_cmd(
                cmd=cmd,
                env=ctx.env,
                dry_run=ctx.args.dry_run,
                logs_root=ctx.logs_root,
                stage="checkpoint_conversion",
                suffix=run_id,
                executor=ctx.executor,
            )
        if not ctx.args.dry_run:
            manifest_path = _write_export_manifest(
                cfg=cfg,
                run_id=run_id,
                run_cfg=run,
                train_dir=train_dir,
                export_dir=export_dir,
                latest_checkpoint=latest_checkpoint,
                status=status,
            )
            index_runs[run_id] = {
                "status": status,
                "export_manifest": str(manifest_path.resolve()),
                "export_dir": str(export_dir.resolve()),
                "latest_checkpoint_exists": latest_checkpoint.exists(),
            }

    if not ctx.args.dry_run:
        _dump_json(
            cfg.output_dir / CHECKPOINT_EXPORT_INDEX,
            {
                "schema_version": 1,
                "stage": "checkpoint_conversion",
                "output_dir": str(cfg.output_dir.resolve()),
                "runs": index_runs,
            },
        )
        _save_stage_state(ctx.state_path, "checkpoint_conversion", signature, [str(path) for path in expected])
    ctx.logger.info("[OK] checkpoint_exports=%s", cfg.output_dir / CHECKPOINT_EXPORT_INDEX)
