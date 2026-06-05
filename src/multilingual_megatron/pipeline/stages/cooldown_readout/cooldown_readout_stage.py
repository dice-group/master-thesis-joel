from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...context import PipelineContext
from ...runtime import _abs, _deep_merge, _dump_json, _save_stage_state, _should_skip_stage, _stage_signature
from ...types import ArtifactSpec, StagePlan, StageResult
from ..training.config import resolve_training_stage_config
from ..training.planner import (
    TRAINING_RUN_MANIFEST_NAME,
    build_training_run_plan,
    core_run_artifacts_exist,
    write_training_command_plan,
    write_training_run_manifest,
)


COOLDOWN_PLAN = "checkpoint_readout_plan.json"
COOLDOWN_PLAN_CSV = "checkpoint_readout_plan.csv"
COOLDOWN_MANIFEST = "cooldown_readout_manifest.json"
COOLDOWN_MANIFEST_CSV = "cooldown_readout_manifest.csv"
FIT_OBSERVATIONS_CSV = "checkpoint_observations_for_fit.csv"


@dataclass(frozen=True, slots=True)
class CooldownReadoutConfig:
    enabled: bool
    output_dir: Path
    horizons_tokens_by_scale: dict[str, list[int]]
    cooldown_fraction: float
    cooldown_max_tokens: int
    eval_iters: int
    require_training_complete: bool
    require_checkpoint: bool
    run_forks: bool


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _as_int_list(value: Any) -> list[int]:
    out: list[int] = []
    if value is None:
        return out
    raw_items = value if isinstance(value, list) else [value]
    for item in raw_items:
        try:
            parsed = int(item)
        except (TypeError, ValueError):
            continue
        if parsed > 0:
            out.append(parsed)
    return out


def _steps_for_tokens(tokens: int, *, global_batch_size: int, seq_length: int) -> int:
    tokens_per_step = max(1, int(global_batch_size) * int(seq_length))
    return max(1, (int(tokens) + tokens_per_step - 1) // tokens_per_step)


def _token_label(tokens: int) -> str:
    if tokens % 1_000_000_000 == 0:
        return f"{tokens // 1_000_000_000}b"
    if tokens % 1_000_000 == 0:
        return f"{tokens // 1_000_000}m"
    return str(tokens)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def resolve_cooldown_readout_config(ctx: PipelineContext) -> CooldownReadoutConfig:
    raw_cfg = getattr(ctx, "profile", {}).get("cooldown_readout", {})
    if not isinstance(raw_cfg, dict):
        raw_cfg = {}
    repo_root = Path(getattr(ctx, "repo_root", Path.cwd()))
    output_root = Path(getattr(ctx, "output_root", repo_root / "outputs" / "pipeline_runs" / "default"))
    output_dir_raw = str(raw_cfg.get("output_dir", output_root / "cooldown_readouts")).strip()
    output_dir = _abs(repo_root, output_dir_raw)
    raw_horizons = raw_cfg.get("horizons_tokens_by_scale", {})
    horizons: dict[str, list[int]] = {}
    if isinstance(raw_horizons, dict):
        for key, value in raw_horizons.items():
            values = sorted(set(_as_int_list(value)))
            if values:
                horizons[str(key)] = values
    return CooldownReadoutConfig(
        enabled=_as_bool(raw_cfg.get("enabled", False)),
        output_dir=output_dir,
        horizons_tokens_by_scale=horizons,
        cooldown_fraction=float(raw_cfg.get("cooldown_fraction", 0.05) or 0.05),
        cooldown_max_tokens=int(raw_cfg.get("cooldown_max_tokens", 256_000_000) or 256_000_000),
        eval_iters=int(raw_cfg.get("eval_iters", 10) or 10),
        require_training_complete=_as_bool(raw_cfg.get("require_training_complete", True), default=True),
        require_checkpoint=_as_bool(raw_cfg.get("require_checkpoint", True), default=True),
        run_forks=_as_bool(raw_cfg.get("run_forks", True), default=True),
    )


def _selected_runs(ctx: PipelineContext, runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected_ids = {str(item) for item in getattr(ctx.args, "run_id", []) if str(item).strip()}
    if not selected_ids:
        return [dict(run) for run in runs]
    return [dict(run) for run in runs if str(run.get("id", "")) in selected_ids]


def _json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _scale_metadata(run_cfg: dict[str, Any], train_dir: Path) -> dict[str, Any]:
    scaling = run_cfg.get("scaling", {})
    if isinstance(scaling, dict) and scaling.get("scale_label"):
        return dict(scaling)
    manifest = _json_if_exists(train_dir / TRAINING_RUN_MANIFEST_NAME)
    run_manifest_cfg = manifest.get("run_cfg", {})
    if isinstance(run_manifest_cfg, dict):
        scaling = run_manifest_cfg.get("scaling", {})
        if isinstance(scaling, dict) and scaling.get("scale_label"):
            return dict(scaling)
    recipe = str(run_cfg.get("recipe", manifest.get("recipe", "")))
    if "thesis_a" in recipe:
        return {"scale_label": "thesis_a"}
    if "thesis_b" in recipe:
        return {"scale_label": "thesis_b"}
    return {}


def _actual_batch_from_training_manifest(
    *,
    run_cfg: dict[str, Any],
    common: dict[str, Any],
    train_dir: Path,
) -> tuple[int, int, int, int]:
    train_cfg = _deep_merge(common.get("train", {}), run_cfg.get("train", {}))
    seq_length = int(run_cfg.get("seq_length", common.get("seq_length", train_cfg.get("seq_length", 2048))))
    gbs = int(train_cfg.get("global_batch_size", train_cfg.get("global_batch", 1)))
    mbs = int(train_cfg.get("micro_batch_size", train_cfg.get("micro_batch", 1)))
    train_iters = int(train_cfg.get("train_iters", 0) or 0)
    manifest = _json_if_exists(train_dir / TRAINING_RUN_MANIFEST_NAME)
    metadata = manifest.get("metadata", {})
    if isinstance(metadata, dict):
        gbs = int(metadata.get("global_batch_size", gbs) or gbs)
        mbs = int(metadata.get("micro_batch_size", mbs) or mbs)
        seq_length = int(metadata.get("seq_length", seq_length) or seq_length)
        train_iters = int(metadata.get("train_iters", train_iters) or train_iters)
    return gbs, mbs, seq_length, train_iters


def _checkpoint_dir_for_step(checkpoint_root: Path, step: int) -> Path:
    candidates = [
        checkpoint_root / f"iter_{step:07d}",
        checkpoint_root / f"iter_{step:010d}",
        checkpoint_root / f"iter_{step}",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _metric_from_train_results(output_dir: Path) -> tuple[float | None, str]:
    payload = _json_if_exists(output_dir / "train_results.json")
    for key in ("eval_loss", "final_loss", "train_loss"):
        value = payload.get(key)
        if value is None or value == "":
            continue
        try:
            return float(value), key
        except (TypeError, ValueError):
            continue
    return None, ""


def _build_readout_rows(
    *,
    ctx: PipelineContext,
    cfg: CooldownReadoutConfig,
    common: dict[str, Any],
    runs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_cfg in runs:
        base_run_id = str(run_cfg["id"])
        train_dir = ctx.train_root / base_run_id
        scaling = _scale_metadata(run_cfg, train_dir)
        scale_label = str(scaling.get("scale_label", "")).strip()
        horizons = cfg.horizons_tokens_by_scale.get(scale_label, [])
        if not horizons:
            rows.append(
                {
                    "base_run_id": base_run_id,
                    "status": "skipped",
                    "failure_reason": f"no horizons configured for scale_label={scale_label!r}",
                }
            )
            continue
        gbs, mbs, seq_length, base_train_iters = _actual_batch_from_training_manifest(
            run_cfg=run_cfg,
            common=common,
            train_dir=train_dir,
        )
        checkpoint_root = train_dir / "checkpoints"
        training_complete = (train_dir / ".training_complete").exists()
        for horizon_tokens in horizons:
            checkpoint_step = _steps_for_tokens(horizon_tokens, global_batch_size=gbs, seq_length=seq_length)
            cooldown_tokens = min(int(horizon_tokens * cfg.cooldown_fraction), cfg.cooldown_max_tokens)
            cooldown_iters = _steps_for_tokens(cooldown_tokens, global_batch_size=gbs, seq_length=seq_length)
            label = _token_label(horizon_tokens)
            readout_run_id = f"{base_run_id}_cooldown_{label}"
            readout_output_dir = cfg.output_dir / base_run_id / label
            checkpoint_path = _checkpoint_dir_for_step(checkpoint_root, checkpoint_step)
            status = "planned"
            failure_reason = ""
            if cfg.require_training_complete and not training_complete and not ctx.args.dry_run:
                status = "blocked"
                failure_reason = f"training is not complete: {train_dir / '.training_complete'}"
            elif cfg.require_checkpoint and not checkpoint_path.exists() and not ctx.args.dry_run:
                status = "blocked"
                failure_reason = f"checkpoint is missing: {checkpoint_path}"
            rows.append(
                {
                    "base_run_id": base_run_id,
                    "readout_run_id": readout_run_id,
                    "status": status,
                    "failure_reason": failure_reason,
                    "scale_label": scale_label,
                    "family": scaling.get("family", ""),
                    "variant_label": scaling.get("variant_label", ""),
                    "num_experts": scaling.get("num_experts", ""),
                    "num_gpus": scaling.get("num_gpus", ""),
                    "checkpoint_tokens": horizon_tokens,
                    "checkpoint_step": checkpoint_step,
                    "checkpoint_path": str(checkpoint_path),
                    "checkpoint_exists": checkpoint_path.exists(),
                    "cooldown_tokens": cooldown_tokens,
                    "cooldown_iters": cooldown_iters,
                    "global_batch_size": gbs,
                    "micro_batch_size": mbs,
                    "seq_length": seq_length,
                    "base_train_iters": base_train_iters,
                    "output_dir": str(readout_output_dir),
                    "log_path": str(ctx.logs_root / "cooldown_readout" / base_run_id / f"{label}.log"),
                }
            )
    return rows


def _readout_run_cfg(
    *,
    base_run_cfg: dict[str, Any],
    row: dict[str, Any],
) -> dict[str, Any]:
    out = dict(base_run_cfg)
    out["id"] = str(row["readout_run_id"])
    train_cfg = _deep_merge(out.get("train", {}), {})
    train_cfg["global_batch_size"] = int(row["global_batch_size"])
    train_cfg["global_batch"] = int(row["global_batch_size"])
    train_cfg["micro_batch_size"] = int(row["micro_batch_size"])
    train_cfg["micro_batch"] = int(row["micro_batch_size"])
    train_cfg["train_iters"] = int(row["cooldown_iters"])
    train_cfg["token_budget_tokens"] = int(row["cooldown_tokens"])
    train_cfg["save_interval"] = int(row["cooldown_iters"])
    train_cfg["save_interval_iters"] = int(row["cooldown_iters"])
    out["train"] = train_cfg
    out["eval"] = {
        "eval_interval": int(row["cooldown_iters"]),
        "eval_iters": int(row.get("eval_iters", 10) or 10),
    }
    overrides = list(out.get("overrides", [])) if isinstance(out.get("overrides", []), list) else []
    overrides.extend(
        [
            f"checkpoint.load={Path(str(row['checkpoint_path'])).parent}",
            f"checkpoint.ckpt_step={int(row['checkpoint_step'])}",
            "checkpoint.finetune=true",
            "checkpoint.load_optim=false",
            "checkpoint.load_rng=false",
            "checkpoint.load_main_params_from_ckpt=true",
            "checkpoint.exit_on_missing_checkpoint=true",
            f"checkpoint.save={Path(str(row['output_dir'])) / 'checkpoints'}",
            f"checkpoint.save_interval={int(row['cooldown_iters'])}",
            "checkpoint.async_save=true",
            "checkpoint.async_strategy=mcore",
        ]
    )
    out["overrides"] = overrides
    return out


def stage_cooldown_readout(ctx: PipelineContext) -> None:
    if "cooldown_readout" not in ctx.active_stages:
        return
    cfg = resolve_cooldown_readout_config(ctx)
    if not cfg.enabled:
        return

    common, resolved_model_path, all_runs = resolve_training_stage_config(ctx)
    runs = _selected_runs(ctx, all_runs)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = cfg.output_dir / COOLDOWN_PLAN
    manifest_path = cfg.output_dir / COOLDOWN_MANIFEST
    observations_path = cfg.output_dir / FIT_OBSERVATIONS_CSV
    signature = _stage_signature(
        {
            "stage": "cooldown_readout",
            "cfg": getattr(ctx, "profile", {}).get("cooldown_readout", {}),
            "runs": runs,
        }
    )
    expected = [plan_path, manifest_path, observations_path]
    if _should_skip_stage(
        state_path=ctx.state_path,
        stage="cooldown_readout",
        signature=signature,
        expected_artifacts=expected,
        force_stages=ctx.force_stages,
        dry_run=ctx.args.dry_run,
    ):
        ctx.logger.info("[SKIP] cooldown_readout stage (cache hit)")
        return

    rows = _build_readout_rows(ctx=ctx, cfg=cfg, common=common, runs=runs)
    for row in rows:
        row["eval_iters"] = cfg.eval_iters
    _dump_json(plan_path, {"schema_version": 1, "stage": "cooldown_readout", "rows": rows})
    _write_csv(cfg.output_dir / COOLDOWN_PLAN_CSV, rows)

    pending: list[tuple[dict[str, Any], Any]] = []
    runs_by_id = {str(run["id"]): dict(run) for run in runs}
    for row in rows:
        if row.get("status") != "planned":
            continue
        readout_run_cfg = _readout_run_cfg(base_run_cfg=runs_by_id[str(row["base_run_id"])], row=row)
        plan = build_training_run_plan(
            ctx,
            run=readout_run_cfg,
            common=common,
            output_dir=Path(str(row["output_dir"])),
            log_path=Path(str(row["log_path"])),
        )
        Path(str(row["output_dir"])).mkdir(parents=True, exist_ok=True)
        write_training_command_plan(plan)
        row["command_plan"] = str(Path(str(row["output_dir"])) / "training_command_plan.json")
        if ctx.args.dry_run:
            row["status"] = "dry_run"
            continue
        if not cfg.run_forks:
            row["status"] = "planned_not_run"
            continue
        pending.append((row, plan))

    if pending:
        jobs = [(plan.cmd, plan.env, plan.log_path) for _row, plan in pending]
        ctx.executor.run_batch(jobs, dry_run=False)

    for row, plan in pending:
        if core_run_artifacts_exist(plan):
            write_training_run_manifest(
                plan=plan,
                status="complete",
                model_name_or_path=resolved_model_path,
                tokenized_path=ctx.tokenized_dir,
            )
            loss, source = _metric_from_train_results(plan.output_dir)
            row["status"] = "complete"
            row["loss"] = loss if loss is not None else ""
            row["loss_source"] = source
        else:
            row["status"] = "missing_artifacts"
            row["failure_reason"] = "readout run did not produce core training artifacts"

    _dump_json(plan_path, {"schema_version": 1, "stage": "cooldown_readout", "rows": rows})
    _write_csv(cfg.output_dir / COOLDOWN_PLAN_CSV, rows)
    _dump_json(manifest_path, {"schema_version": 1, "stage": "cooldown_readout", "rows": rows})
    _write_csv(cfg.output_dir / COOLDOWN_MANIFEST_CSV, rows)
    observation_rows = [
        {
            "K": "",
            "E": row.get("num_experts", ""),
            "ladder": "A" if row.get("scale_label") == "thesis_a" else ("B" if row.get("scale_label") == "thesis_b" else ""),
            "family": row.get("family", ""),
            "scale_label": row.get("scale_label", ""),
            "D_checkpoint": row.get("checkpoint_tokens", ""),
            "cooldown_tokens": row.get("cooldown_tokens", ""),
            "loss": row.get("loss", ""),
            "loss_source": row.get("loss_source", ""),
            "source_run_id": row.get("base_run_id", ""),
            "readout_run_id": row.get("readout_run_id", ""),
            "checkpoint_path": row.get("checkpoint_path", ""),
            "status": row.get("status", ""),
            "failure_reason": row.get("failure_reason", ""),
        }
        for row in rows
    ]
    _write_csv(observations_path, observation_rows)
    _save_stage_state(ctx.state_path, "cooldown_readout", signature, [str(path) for path in expected])
    ctx.logger.info("[OK] cooldown_readout=%s", manifest_path)


class CooldownReadoutStage:
    name = "cooldown_readout"

    def plan(self, ctx: Any) -> StagePlan:
        cfg = resolve_cooldown_readout_config(ctx)
        artifacts = ()
        if cfg.enabled:
            artifacts = (
                ArtifactSpec(cfg.output_dir / COOLDOWN_PLAN, description="checkpoint readout plan"),
                ArtifactSpec(cfg.output_dir / COOLDOWN_MANIFEST, description="cooldown readout manifest"),
                ArtifactSpec(cfg.output_dir / FIT_OBSERVATIONS_CSV, description="fit-ready checkpoint observations"),
            )
        return StagePlan(stage=self.name, enabled=cfg.enabled, expected_artifacts=artifacts)

    def run(self, ctx: Any, plan: StagePlan) -> StageResult:
        if not plan.enabled:
            return StageResult(stage=self.name, status="skipped")
        stage_cooldown_readout(ctx)
        cfg = resolve_cooldown_readout_config(ctx)
        return StageResult(
            stage=self.name,
            artifacts=(cfg.output_dir / COOLDOWN_PLAN, cfg.output_dir / COOLDOWN_MANIFEST, cfg.output_dir / FIT_OBSERVATIONS_CSV),
        )

    def validate(self, ctx: Any, result: StageResult) -> None:
        del ctx
        missing = [path for path in result.artifacts if not path.exists()]
        if missing:
            raise SystemExit(f"cooldown_readout missing expected artifacts: {missing}")


stage = CooldownReadoutStage()


__all__ = [
    "CooldownReadoutStage",
    "resolve_cooldown_readout_config",
    "stage",
    "stage_cooldown_readout",
]
