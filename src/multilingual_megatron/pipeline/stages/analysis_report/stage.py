from __future__ import annotations

import csv
import json

from ..runtime import _dump_json, _load_json, _save_stage_state, _should_skip_stage, _stage_signature
from ...context import PipelineContext


def stage_summary(ctx: PipelineContext) -> None:
    if "summary" in ctx.active_stages:
        runs = ctx.train_cfg.get("runs", [])
        ctx.summary_path.parent.mkdir(parents=True, exist_ok=True)
        ctx.gate_path.parent.mkdir(parents=True, exist_ok=True)
        signature = _stage_signature(
            {
                "stage": "summary",
                "cfg": ctx.summary_cfg,
                "train_cfg": ctx.train_cfg,
            }
        )
        expected = [ctx.summary_path, ctx.gate_path]
        if _should_skip_stage(
            state_path=ctx.state_path,
            stage="summary",
            signature=signature,
            expected_artifacts=expected,
            force_stages=ctx.force_stages,
            dry_run=ctx.args.dry_run,
        ):
            ctx.logger.info("[SKIP] summary stage (cache hit)")
        else:
            rows: list[dict[str, object]] = []
            for run in runs:
                run_id = str(run["id"])
                output_dir = ctx.train_root / run_id
                train_results = _load_json(output_dir / "train_results.json") if (output_dir / "train_results.json").exists() else {}
                trainer_state = _load_json(output_dir / "trainer_state.json") if (output_dir / "trainer_state.json").exists() else {}
                rows.append(
                    {
                        "run_id": run_id,
                        "kind": run.get("kind"),
                        "train_loss": train_results.get("train_loss"),
                        "train_runtime": train_results.get("train_runtime"),
                        "num_input_tokens_seen": train_results.get("num_input_tokens_seen"),
                        "global_step": trainer_state.get("global_step"),
                        "backend": train_results.get("backend"),
                        "recipe": train_results.get("recipe"),
                        "dataset": train_results.get("dataset"),
                    }
                )
            if not ctx.args.dry_run:
                with ctx.summary_path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["run_id"])
                    writer.writeheader()
                    for row in rows:
                        writer.writerow(row)
            baseline_id = str(ctx.summary_cfg.get("baseline_id", rows[0]["run_id"] if rows else ""))
            metric = str(ctx.summary_cfg.get("primary_metric", "eval_loss"))
            min_rel_impr = float(ctx.summary_cfg.get("min_relative_improvement", 0.0))
            baseline_row = next((row for row in rows if row["run_id"] == baseline_id), None)
            baseline_val = baseline_row.get(metric) if baseline_row else None
            comparisons: list[dict[str, object]] = []
            passes = []
            for row in rows:
                if row["run_id"] == baseline_id:
                    continue
                value = row.get(metric)
                rel = None
                improved = False
                if isinstance(value, (int, float)) and isinstance(baseline_val, (int, float)) and (baseline_val != 0):
                    rel = (baseline_val - value) / abs(baseline_val)
                    improved = rel >= min_rel_impr
                comparisons.append(
                    {
                        "run_id": row["run_id"],
                        "metric_value": value,
                        "baseline_value": baseline_val,
                        "relative_improvement": rel,
                        "passes_gate": improved,
                    }
                )
                if improved:
                    passes.append(row["run_id"])
            gate = {
                "profile": ctx.args.profile,
                "primary_metric": metric,
                "baseline_id": baseline_id,
                "baseline_value": baseline_val,
                "min_relative_improvement": min_rel_impr,
                "passing_runs": passes,
                "comparisons": comparisons,
            }
            if not ctx.args.dry_run:
                _dump_json(ctx.gate_path, gate)
                ctx.lineage_manifest_path.parent.mkdir(parents=True, exist_ok=True)
                _dump_json(
                    ctx.lineage_manifest_path,
                    {
                        "tokenized_path": str(ctx.tokenized_dir.resolve()) if ctx.tokenized_dir.exists() else "",
                        "train_root": str(ctx.train_root.resolve()) if ctx.train_root.exists() else "",
                    },
                )
                _save_stage_state(ctx.state_path, "summary", signature, [str(ctx.summary_path), str(ctx.gate_path)])
            ctx.logger.info("[OK] summary_csv=%s", ctx.summary_path)
            ctx.logger.info("[OK] gate_json=%s", ctx.gate_path)
