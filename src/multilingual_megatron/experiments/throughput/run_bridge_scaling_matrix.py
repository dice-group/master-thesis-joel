#!/usr/bin/env python3
"""Run sparse Bridge architecture scaling probes from a matrix config.

Implementation lives in ``scaling_matrix``; this module remains the CLI and
legacy import facade for existing workflows and tests.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

from multilingual_megatron.repo import find_repo_root

REPO_ROOT = find_repo_root(Path(__file__))
SRC_ROOT = REPO_ROOT / "src"
for _path in (str(SRC_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from multilingual_megatron.pipeline.backends.megatron_bridge.scaling_registry import (
    ARCHITECTURE_FAMILIES,
    SCALE_SPECS,
    as_metadata_row,
    run_id as scaling_run_id,
)
from multilingual_megatron.experiments.throughput.scaling_matrix.planning import (
    ProbeRow,
    PromotionPlan,
    _as_list,
    _batch_autotune_variants,
    _build_rows,
    _doubling_candidates,
    _effective_num_experts,
    _family_scoped_overrides,
    _finalize_parallelism,
    _first_scale_cfg_value,
    _gpu_layout,
    _load_yaml,
    _matches_filter,
    _metadata_num_experts,
    _metadata_with_row_experts,
    _micro_batch,
    _override_value,
    _parallelism,
    _positive_int_override,
    _positive_int_value,
    _render_templates,
    _row_excluded,
    _scale_cfg_value,
    _stage_config,
    _steps_for_tokens,
    _variant_configs,
    _variant_label,
)
# Keep legacy private imports stable while ownership lives in focused modules.
from multilingual_megatron.experiments.throughput.scaling_matrix.execution import (
    _apply_env_overrides,
    _base_training_overrides,
    _dedupe_overrides_keep_last,
    _filter_overrides_for_family,
    _gres_with_count,
    _has_override_key,
    _materialize_config,
    _matrix_training_calibration_cfg,
    _override_key,
    _pipeline_env,
    _render_row_template,
    _resource_override,
    _row_root,
    _run_pipeline,
    _stage_output_dir,
)
from multilingual_megatron.experiments.throughput.scaling_matrix.results import (
    FAILURE_PATTERNS,
    SLURM_END_RE,
    _classify_failure,
    _collect_results,
    _float_value,
    _hardware_label,
    _latest_nsys_report,
    _latest_slurm_log,
    _mfu_field_value,
    _mfu_gate_pct,
    _nsys_stats_outputs,
    _peak_tflops_per_gpu,
    _projection_token_budget_tokens,
    _promotion_mfu_pct,
    _promotion_tflops_per_gpu,
    _row_float,
    _row_nsys_bin,
    _run_nsys_stats,
    _slurm_exit_code,
    _summarize,
    _summarize_nsys,
    _write_batch_autotune_selection,
    _write_csv,
    _write_mfu_rankings,
    _write_result,
)

def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _truthy_text(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _int_field(row: dict[str, Any], key: str, default: int = 0) -> int:
    try:
        return int(str(row.get(key, "")).strip())
    except (TypeError, ValueError):
        return default


def _selection_is_promotable(
    selection: dict[str, Any],
    *,
    require_target: bool,
    require_promotion: bool,
) -> bool:
    if str(selection.get("selected_status", "")).strip() not in {"ok", "selectable"}:
        return False
    if _truthy_text(selection.get("selected_memory_risky", "")):
        return False
    if require_target and not _truthy_text(selection.get("selected_meets_target", "")):
        return False
    if require_promotion and not _truthy_text(selection.get("selected_meets_promotion", "")):
        return False
    return True


def _source_row_for_selection(source_rows: list[ProbeRow], selection: dict[str, Any]) -> ProbeRow:
    selected_variant = str(selection.get("selected_variant_label", "")).strip()
    if not selected_variant:
        raise SystemExit("batch_autotune_selection.csv row is missing selected_variant_label")
    matches = [
        row
        for row in source_rows
        if row.stage == str(selection.get("stage", "")).strip()
        and row.family == str(selection.get("family", "")).strip()
        and row.scale_label == str(selection.get("scale_label", "")).strip()
        and row.variant_label == selected_variant
        and row.num_experts == _int_field(selection, "num_experts", row.num_experts)
        and row.num_gpus == _int_field(selection, "num_gpus", row.num_gpus)
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SystemExit(
            "Could not match selected batch-autotune row back to a source ProbeRow: "
            f"stage={selection.get('stage')} variant={selected_variant}"
        )
    raise SystemExit(
        "Selected batch-autotune row is ambiguous; add a more specific selection key: "
        f"stage={selection.get('stage')} variant={selected_variant}"
    )


def _stage_launch_cfg(defaults: dict[str, Any], stage_cfg: dict[str, Any]) -> dict[str, Any]:
    launch_cfg: dict[str, Any] = {}
    for source in (defaults.get("launch", {}), stage_cfg.get("launch", {})):
        if isinstance(source, dict):
            launch_cfg.update(source)
    return launch_cfg


def _dedupe_ordered(values: list[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return tuple(out)


def _promotion_variant_label(selection: dict[str, Any], source_row: ProbeRow, *, suffix: str) -> str:
    group = str(selection.get("batch_autotune_group", "")).strip() or source_row.variant_label
    selected_gbs = _int_field(selection, "selected_global_batch_size", source_row.global_batch_size)
    selected_mbs = _int_field(selection, "selected_micro_batch_size", source_row.micro_batch_size)
    suffix_text = re.sub(r"[^A-Za-z0-9_.-]+", "_", suffix.strip()).strip("_")
    parts = [group]
    if suffix_text:
        parts.append(suffix_text)
    parts.append(f"gbs{selected_gbs}")
    parts.append(f"mbs{selected_mbs}")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", "_".join(parts)).strip("_")


def _promoted_selection_plans(
    *,
    matrix: dict[str, Any],
    source_rows: list[ProbeRow],
    selections: list[dict[str, Any]],
    promotion_stage: str,
    label_suffix: str,
    require_target: bool,
    require_promotion: bool,
) -> list[PromotionPlan]:
    if not promotion_stage.strip():
        raise SystemExit("--promotion-stage is required with --promote-selected")
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults", {}), dict) else {}
    target_stage_cfg = _stage_config(matrix, promotion_stage)
    launch_cfg = _stage_launch_cfg(defaults, target_stage_cfg)

    plans: list[PromotionPlan] = []
    for selection in selections:
        if not _selection_is_promotable(
            selection,
            require_target=require_target,
            require_promotion=require_promotion,
        ):
            continue
        source_row = _source_row_for_selection(source_rows, selection)
        selected_gbs = _int_field(selection, "selected_global_batch_size", source_row.global_batch_size)
        selected_mbs = _int_field(selection, "selected_micro_batch_size", source_row.micro_batch_size)
        divisor = selected_mbs * source_row.data_parallel
        if divisor <= 0 or selected_gbs % divisor != 0:
            raise SystemExit(
                "Selected batch shape is not divisible by micro_batch_size*data_parallel: "
                f"gbs={selected_gbs}, mbs={selected_mbs}, dp={source_row.data_parallel}"
            )

        extra_flags = list(source_row.extra_sbatch_flags)
        for item in _as_list(target_stage_cfg.get("extra_sbatch_flags", [])):
            extra_flags.append(str(item))
        target_seq_length = int(target_stage_cfg.get("seq_length", source_row.seq_length))
        target_token_budget = _positive_int_value(
            _first_scale_cfg_value(
                key="token_budget_tokens",
                scale_label=source_row.scale_label,
                sources=(target_stage_cfg, defaults),
                default=source_row.token_budget_tokens,
            )
        )
        target_train_iters = int(target_stage_cfg.get("train_iters", source_row.train_iters))
        if target_token_budget > 0:
            target_train_iters = _steps_for_tokens(
                target_token_budget,
                global_batch_size=selected_gbs,
                seq_length=target_seq_length,
            )
        target_save_interval = _positive_int_value(
            _first_scale_cfg_value(
                key="save_interval",
                scale_label=source_row.scale_label,
                sources=(target_stage_cfg, defaults),
                default=source_row.save_interval,
            )
        )
        target_save_interval_tokens = _positive_int_value(
            _first_scale_cfg_value(
                key="save_interval_tokens",
                scale_label=source_row.scale_label,
                sources=(target_stage_cfg, defaults),
            )
        )
        if target_save_interval <= 0 and target_save_interval_tokens > 0:
            target_save_interval = _steps_for_tokens(
                target_save_interval_tokens,
                global_batch_size=selected_gbs,
                seq_length=target_seq_length,
            )
        label = _promotion_variant_label(selection, source_row, suffix=label_suffix)
        promoted = replace(
            source_row,
            stage=promotion_stage,
            variant_label=label,
            run_id=f"{scaling_run_id(source_row.family, source_row.scale_label, source_row.num_gpus)}_{label}",
            global_batch_size=selected_gbs,
            micro_batch_size=selected_mbs,
            train_iters=target_train_iters,
            warmup_iters=int(target_stage_cfg.get("warmup_iters", source_row.warmup_iters)),
            log_interval=int(target_stage_cfg.get("log_interval", source_row.log_interval)),
            eval_interval=int(target_stage_cfg.get("eval_interval", target_train_iters)),
            eval_iters=int(target_stage_cfg.get("eval_iters", source_row.eval_iters)),
            seq_length=target_seq_length,
            token_budget_tokens=target_token_budget,
            save_interval=target_save_interval,
            time_limit=str(target_stage_cfg.get("time", source_row.time_limit)),
            extra_sbatch_flags=_dedupe_ordered(extra_flags),
            preflight_cuda=bool(launch_cfg.get("preflight_cuda", source_row.preflight_cuda)),
            srun_args=tuple(str(item) for item in launch_cfg.get("srun_args", source_row.srun_args) if str(item).strip()),
            nsys_profile=bool(launch_cfg.get("nsys_profile", source_row.nsys_profile)),
            nsys_bin=str(launch_cfg.get("nsys_bin", source_row.nsys_bin)).strip(),
            nsys_output_dir=str(launch_cfg.get("nsys_output_dir", source_row.nsys_output_dir)).strip(),
            nsys_trace=tuple(str(item) for item in _as_list(launch_cfg.get("nsys_trace", source_row.nsys_trace)) if str(item).strip()),
            nsys_extra_args=tuple(str(item) for item in _as_list(launch_cfg.get("nsys_extra_args", source_row.nsys_extra_args)) if str(item).strip()),
            batch_autotune_group="",
            batch_autotune_kind="",
            batch_autotune_target_mfu_pct=0.0,
            batch_autotune_promotion_mfu_pct=0.0,
            batch_autotune_max_reserved_gb=0.0,
            batch_autotune_throughput_tolerance_pct=0.0,
            pipeline_start_at=str(target_stage_cfg.get("pipeline_start_at", source_row.pipeline_start_at)).strip()
            or source_row.pipeline_start_at,
            pipeline_stop_after=str(target_stage_cfg.get("pipeline_stop_after", source_row.pipeline_stop_after)).strip()
            or source_row.pipeline_stop_after,
        )
        plans.append(PromotionPlan(source_row=source_row, row=promoted, selection=dict(selection)))
    return plans


def _promotion_manifest_row(plan: PromotionPlan, *, row_root: Path, config_path: Path | None, status: str, exit_code: int | str) -> dict[str, Any]:
    row = plan.row
    selection = plan.selection
    return {
        "source_stage": plan.source_row.stage,
        "promotion_stage": row.stage,
        "family": row.family,
        "scale_label": row.scale_label,
        "num_experts": row.num_experts,
        "num_gpus": row.num_gpus,
        "source_variant_label": plan.source_row.variant_label,
        "selected_variant_label": selection.get("selected_variant_label", ""),
        "promoted_variant_label": row.variant_label,
        "run_id": row.run_id,
        "global_batch_size": row.global_batch_size,
        "micro_batch_size": row.micro_batch_size,
        "train_iters": row.train_iters,
        "token_budget_tokens": row.token_budget_tokens,
        "save_interval": row.save_interval,
        "warmup_iters": row.warmup_iters,
        "selected_mfu_pct": selection.get("selected_mfu_pct", ""),
        "selected_median_tokens_per_second": selection.get("selected_median_tokens_per_second", ""),
        "selected_max_reserved_gb": selection.get("selected_max_reserved_gb", ""),
        "selection_decision": selection.get("decision", ""),
        "selection_next_action": selection.get("next_action", ""),
        "row_root": str(row_root),
        "config_path": str(config_path) if config_path is not None else "",
        "status": status,
        "exit_code": exit_code,
    }


def _write_promotion_outputs(
    *,
    output_root: Path,
    promotion_stage: str,
    selection_path: Path,
    manifest_rows: list[dict[str, Any]],
) -> None:
    analysis_root = output_root / "analysis"
    _write_csv(analysis_root / f"{promotion_stage}_selected_production_runs.csv", manifest_rows)
    payload = {
        "schema_version": 1,
        "kind": "selected_production_runs",
        "selection_path": str(selection_path),
        "promotion_stage": promotion_stage,
        "runs": manifest_rows,
    }
    (analysis_root / f"{promotion_stage}_selected_production_runs.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )


def _promote_selected_rows(
    *,
    config_path: Path,
    base_profile_name: str,
    matrix: dict[str, Any],
    source_rows: list[ProbeRow],
    output_root: Path,
    promotion_output_root: Path,
    promotion_stage: str,
    label_suffix: str,
    require_target: bool,
    require_promotion: bool,
    promotion_groups: set[str],
    promotion_limit: int,
    dry_run: bool,
    force: bool,
    submit_only: bool,
    parallelism: int,
) -> int:
    _aggregate(output_root)
    selection_path = output_root / "analysis" / "batch_autotune_selection.csv"
    selections = _read_csv_rows(selection_path)
    if not selections:
        raise SystemExit(f"No batch-autotune selections found at {selection_path}")
    if promotion_groups:
        selections = [
            selection
            for selection in selections
            if str(selection.get("batch_autotune_group", "")).strip() in promotion_groups
        ]
        if not selections:
            raise SystemExit(f"No selected rows matched --promotion-group filters: {sorted(promotion_groups)}")
    plans = _promoted_selection_plans(
        matrix=matrix,
        source_rows=source_rows,
        selections=selections,
        promotion_stage=promotion_stage,
        label_suffix=label_suffix,
        require_target=require_target,
        require_promotion=require_promotion,
    )
    if not plans:
        raise SystemExit(
            "No selected rows were eligible for promotion. "
            "Check selected_status, selected_memory_risky, and target/promotion gates."
        )
    if promotion_limit > 0:
        plans = plans[:promotion_limit]

    manifest_rows: list[dict[str, Any]] = []

    def run_promotion(plan: PromotionPlan) -> dict[str, Any]:
        row = plan.row
        config_out, profile_name, row_root = _materialize_config(
            config_path=config_path,
            base_profile_name=base_profile_name,
            output_root=promotion_output_root,
            matrix=matrix,
            row=row,
        )
        existing = row_root / "probe_result.json"
        if existing.exists() and not force:
            try:
                existing_result = json.loads(existing.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                existing_result = {}
            status = str(existing_result.get("status", "existing"))
            exit_code: int | str = existing_result.get("exit_code", "")
            return _promotion_manifest_row(plan, row_root=row_root, config_path=config_out, status=status, exit_code=exit_code)

        print(f"[PROMOTE] stage={row.stage} run={row.run_id} gpus={row.num_gpus} config={config_out}")
        peak_tflops_per_gpu = _peak_tflops_per_gpu(matrix, row.stage)
        exit_code = _run_pipeline(
            config_path=config_out,
            profile_name=profile_name,
            row=row,
            row_root=row_root,
            dry_run=dry_run,
            force=force,
            submit_only=submit_only,
        )
        if dry_run:
            result = {
                "run_id": row.run_id,
                "stage": row.stage,
                "family": row.family,
                "scale_label": row.scale_label,
                "variant_label": row.variant_label,
                "num_gpus": row.num_gpus,
                "exit_code": exit_code,
                "status": "dry_run",
                "row_root": str(row_root),
            }
            (row_root / "probe_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            status = "dry_run"
        else:
            metrics = {"submission_mode": "submit_only"} if submit_only else _summarize(
                row,
                row_root,
                peak_tflops_per_gpu=peak_tflops_per_gpu,
            )
            result = _write_result(row, row_root, exit_code, metrics, matrix, peak_tflops_per_gpu=peak_tflops_per_gpu)
            status = str(result.get("status", ""))
        return _promotion_manifest_row(plan, row_root=row_root, config_path=config_out, status=status, exit_code=exit_code)

    if parallelism == 1:
        for plan in plans:
            manifest_rows.append(run_promotion(plan))
    else:
        with ThreadPoolExecutor(max_workers=parallelism) as pool:
            futures = [pool.submit(run_promotion, plan) for plan in plans]
            for future in as_completed(futures):
                manifest_rows.append(future.result())
    manifest_rows.sort(key=lambda row: str(row.get("run_id", "")))
    _write_promotion_outputs(
        output_root=promotion_output_root,
        promotion_stage=promotion_stage,
        selection_path=selection_path,
        manifest_rows=manifest_rows,
    )
    _aggregate(promotion_output_root)
    print(
        f"[PROMOTE_OK] selected={len(plans)} "
        f"manifest={promotion_output_root / 'analysis' / f'{promotion_stage}_selected_production_runs.csv'}"
    )
    return 0


def _aggregate(output_root: Path) -> None:
    rows = _collect_results(output_root)
    aggregate_root = output_root / "analysis"
    _write_csv(aggregate_root / "all_probe_results.csv", rows)
    one_gpu = [row for row in rows if int(row.get("num_gpus", 0) or 0) == 1]
    _write_csv(aggregate_root / "model_size_throughput_matrix.csv", one_gpu)
    _write_csv(aggregate_root / "gpu_scaling_matrix.csv", rows)
    estimates = [
        {
            "run_id": row.get("run_id", ""),
            "family": row.get("family", ""),
            "variant_label": row.get("variant_label", ""),
            "scale_label": row.get("scale_label", ""),
            "num_gpus": row.get("num_gpus", ""),
            "median_tokens_per_second": row.get("median_tokens_per_second", ""),
            "median_tokens_per_second_per_gpu": row.get("median_tokens_per_second_per_gpu", ""),
            "proposal_mfu_pct_of_peak": row.get("proposal_mfu_pct_of_peak", ""),
            "promotion_mfu_pct_of_peak": _mfu_field_value(row, "promotion_mfu_pct_of_peak"),
            "proposal_mfu_gap_to_gate_factor": row.get("proposal_mfu_gap_to_gate_factor", ""),
            "megatron_mfu_pct_of_peak": row.get("megatron_mfu_pct_of_peak", row.get("mean_mfu_pct_of_peak", "")),
            "estimated_5_5b_wall_hours": row.get("estimated_5_5b_wall_hours", ""),
            "estimated_5_5b_gpu_hours": row.get("estimated_5_5b_gpu_hours", ""),
            "estimated_12b_gpu_hours": row.get("estimated_12b_gpu_hours", ""),
            "estimated_100b_gpu_hours": row.get("estimated_100b_gpu_hours", ""),
            "status": row.get("status", ""),
        }
        for row in rows
    ]
    _write_csv(aggregate_root / "training_time_estimates.csv", estimates)
    profile_rows = [
        {
            "run_id": row.get("run_id", ""),
            "family": row.get("family", ""),
            "scale_label": row.get("scale_label", ""),
            "variant_label": row.get("variant_label", ""),
            "num_experts": row.get("num_experts", ""),
            "num_gpus": row.get("num_gpus", ""),
            "global_batch_size": row.get("global_batch_size", ""),
            "micro_batch_size": row.get("micro_batch_size", ""),
            "mean_mfu_pct_of_peak": row.get("mean_mfu_pct_of_peak", ""),
            "median_tokens_per_second": row.get("median_tokens_per_second", ""),
            "max_reserved_gb": row.get("max_reserved_gb", ""),
            "projection_token_budget_tokens": row.get("projection_token_budget_tokens", ""),
            "projected_wall_hours": row.get("projected_wall_hours", ""),
            "projected_gpu_hours": row.get("projected_gpu_hours", ""),
            "nsys_status": row.get("nsys_status", ""),
            "nsys_top_phase": row.get("nsys_top_phase", ""),
            "nsys_top_phase_pct": row.get("nsys_top_phase_pct", ""),
            "nsys_phase_communication_pct": row.get("nsys_phase_communication_pct", ""),
            "nsys_phase_dispatch_permute_pct": row.get("nsys_phase_dispatch_permute_pct", ""),
            "nsys_phase_attention_pct": row.get("nsys_phase_attention_pct", ""),
            "nsys_phase_expert_gemm_pct": row.get("nsys_phase_expert_gemm_pct", ""),
            "nsys_phase_te_gemm_pct": row.get("nsys_phase_te_gemm_pct", ""),
            "nsys_phase_optimizer_pct": row.get("nsys_phase_optimizer_pct", ""),
            "nsys_report_path": row.get("nsys_report_path", ""),
            "nsys_summary_dir": row.get("nsys_summary_dir", ""),
            "nsys_recommendations": row.get("nsys_recommendations", ""),
            "status": row.get("status", ""),
        }
        for row in rows
        if str(row.get("nsys_status", "")).strip()
        or str(row.get("projection_token_budget_tokens", "")).strip()
    ]
    _write_csv(aggregate_root / "a40_ab_ladder_profile_summary.csv", profile_rows)
    _write_mfu_rankings(aggregate_root, rows)
    _write_batch_autotune_selection(aggregate_root, rows)
    _write_promotion_report(aggregate_root / "promotion_report.md", rows)
    _write_charts(aggregate_root, rows)


def _write_promotion_report(path: Path, rows: list[dict[str, Any]]) -> None:
    non_diag_rows = [row for row in rows if str(row.get("stage", "")) != "launch_diag"]
    ok_rows = [row for row in non_diag_rows if row.get("status") == "ok"]
    ok_rows.sort(key=lambda row: float(row.get("estimated_12b_gpu_hours", "") or 1e30))
    promoted = [
        row
        for row in ok_rows
        if str(row.get("promotion_status", "")) == "promote"
        or _promotion_mfu_pct(row) >= float(row.get("mfu_gate_pct", "") or 30.0)
    ]
    promoted.sort(key=_promotion_mfu_pct, reverse=True)
    hardware_labels = sorted({str(row.get("hardware", "")).strip() for row in rows if str(row.get("hardware", "")).strip()})
    hardware_text = ", ".join(hardware_labels) if hardware_labels else "unspecified"
    peak_values = sorted({str(row.get("peak_tflops_per_gpu", "")).strip() for row in rows if str(row.get("peak_tflops_per_gpu", "")).strip()})
    peak_text = ", ".join(peak_values) if peak_values else "312.0"
    gate_values = sorted({str(row.get("mfu_gate_pct", "")).strip() for row in rows if str(row.get("mfu_gate_pct", "")).strip()})
    gate_text = ", ".join(gate_values) if gate_values else "30.0"
    lines = [
        "# Throughput Scaling Promotion Report",
        "",
        f"Generated rows: {len(rows)} (excluding {len(rows) - len(non_diag_rows)} launch_diag)",
        f"Passing rows: {len(ok_rows)}",
        f"Hardware: {hardware_text}",
        f"MFU denominator TFLOP/s/GPU: {peak_text}",
        f"MFU promotion gate: {gate_text}% of configured hardware peak",
        "Promotion MFU formula: 6 * estimated_active_params * tokens/s/GPU / peak_flops",
        f"Promoted rows: {len(promoted)}",
        "",
        "## MFU Gate Passes",
        "",
        "| family | scale | GPUs | proposal MFU % | proposal TFLOP/s/GPU | Megatron TFLOP/s/GPU | tok/s | est 12B GPU-h |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if promoted:
        for row in promoted[:20]:
            lines.append(
                "| {family} | {scale}{variant} | {gpus} | {mfu} | {proposal_tflops} | {megatron_tflops} | {tok_s} | {hours} |".format(
                    family=row.get("family", ""),
                    scale=row.get("scale_label", ""),
                    variant=f" ({row.get('variant_label')})" if row.get("variant_label") else "",
                    gpus=row.get("num_gpus", ""),
                    mfu=_mfu_field_value(row, "promotion_mfu_pct_of_peak"),
                    proposal_tflops=_mfu_field_value(row, "promotion_model_tflops_per_gpu"),
                    megatron_tflops=row.get("megatron_model_tflops_per_gpu", row.get("mean_model_tflops_per_gpu", "")),
                    tok_s=row.get("median_tokens_per_second", ""),
                    hours=row.get("estimated_12b_gpu_hours", ""),
                )
            )
    else:
        lines.append("| none |  |  |  |  |  |  |  |")
    lines.extend([
        "",
        "## Fastest 12B Estimates",
        "",
        "| family | scale | variant | GPUs | tok/s | est 12B GPU-h | status |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ])
    for row in ok_rows[:20]:
        lines.append(
            "| {family} | {scale} | {variant} | {gpus} | {tok_s} | {hours} | {status} |".format(
                family=row.get("family", ""),
                scale=row.get("scale_label", ""),
                variant=row.get("variant_label", ""),
                gpus=row.get("num_gpus", ""),
                tok_s=row.get("median_tokens_per_second", ""),
                hours=row.get("estimated_12b_gpu_hours", ""),
                status=row.get("status", ""),
            )
        )
    lines.extend(["", "## Family Status", ""])
    lines.extend([
        "| family | status | best scale | variant | GPUs | proposal MFU % | blocker | next action |",
        "| --- | --- | --- | --- | ---: | ---: | --- | --- |",
    ])
    for family in sorted({str(row.get("family", "")) for row in rows if str(row.get("family", "")).strip()}):
        fam_rows = [row for row in rows if row.get("family") == family]
        fam_ok = [row for row in fam_rows if row.get("status") == "ok"]
        best = max(fam_ok, key=_promotion_mfu_pct, default={})
        best_mfu = _promotion_mfu_pct(best) if best else 0.0
        blockers: dict[str, int] = {}
        for row in fam_rows:
            status = str(row.get("status", ""))
            if status != "ok":
                blockers[status] = blockers.get(status, 0) + 1
        blocker = max(blockers, key=blockers.get) if blockers else ""
        gate = float(best.get("mfu_gate_pct", "") or 30.0) if best else 30.0
        tune_gate = max(0.0, gate - 5.0)
        if best_mfu >= gate:
            status = "promote"
            action = "real-data confirmation"
        elif best_mfu >= tune_gate:
            status = "tune"
            action = "focused MFU sweep"
        elif fam_ok:
            status = "diagnostic"
            action = "keep small-scale only"
        else:
            status = "blocked"
            action = "fix blocker before tuning"
        lines.append(
            "| {family} | {status} | {scale} | {variant} | {gpus} | {mfu} | {blocker} | {action} |".format(
                family=family,
                status=status,
                scale=best.get("scale_label", ""),
                variant=best.get("variant_label", ""),
                gpus=best.get("num_gpus", ""),
                mfu=_mfu_field_value(best, "promotion_mfu_pct_of_peak"),
                blocker=blocker,
                action=action,
            )
        )
    failures: dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", ""))
        if status != "ok":
            failures[status] = failures.get(status, 0) + 1
    lines.extend(["", "## Failure Counts", ""])
    if failures:
        for status, count in sorted(failures.items()):
            lines.append(f"- `{status}`: {count}")
    else:
        lines.append("- none")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_charts(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        (output_dir / "chart_warning.txt").write_text(
            "matplotlib is not available; CSV and Markdown outputs were still generated.\n",
            encoding="utf-8",
        )
        return
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    if not ok_rows:
        return

    def _float(row: dict[str, Any], key: str) -> float:
        try:
            return float(row.get(key, "") or 0.0)
        except ValueError:
            return 0.0

    one_gpu = [row for row in ok_rows if int(row.get("num_gpus", 0) or 0) == 1]
    if one_gpu:
        plt.figure(figsize=(10, 6))
        for family in sorted({str(row.get("family", "")) for row in one_gpu}):
            fam_rows = [row for row in one_gpu if row.get("family") == family]
            fam_rows.sort(key=lambda row: _float(row, "estimated_active_params"))
            plt.plot(
                [_float(row, "estimated_active_params") / 1e9 for row in fam_rows],
                [_float(row, "median_tokens_per_second") for row in fam_rows],
                marker="o",
                label=family,
            )
        plt.xlabel("Estimated active parameters (B)")
        plt.ylabel("Median tokens/s")
        plt.legend(fontsize="small")
        plt.tight_layout()
        plt.savefig(output_dir / "throughput_by_model_size.png", dpi=160)
        plt.close()

        plt.figure(figsize=(10, 6))
        for family in sorted({str(row.get("family", "")) for row in one_gpu}):
            fam_rows = [row for row in one_gpu if row.get("family") == family]
            fam_rows.sort(key=lambda row: _float(row, "estimated_total_params"))
            plt.plot(
                [_float(row, "estimated_total_params") / 1e9 for row in fam_rows],
                [_float(row, "max_allocated_gb") for row in fam_rows],
                marker="o",
                label=family,
            )
        plt.xlabel("Estimated total parameters (B)")
        plt.ylabel("Max allocated GB")
        plt.legend(fontsize="small")
        plt.tight_layout()
        plt.savefig(output_dir / "memory_by_model_size.png", dpi=160)
        plt.close()

    baselines = {
        (row.get("family"), row.get("scale_label")): _float(row, "median_tokens_per_second")
        for row in ok_rows
        if int(row.get("num_gpus", 0) or 0) == 1 and _float(row, "median_tokens_per_second") > 0
    }
    scaling_rows = [
        row
        for row in ok_rows
        if (row.get("family"), row.get("scale_label")) in baselines
        and int(row.get("num_gpus", 0) or 0) > 0
    ]
    if scaling_rows:
        plt.figure(figsize=(10, 6))
        for family in sorted({str(row.get("family", "")) for row in scaling_rows}):
            fam_rows = [row for row in scaling_rows if row.get("family") == family]
            fam_rows.sort(key=lambda row: int(row.get("num_gpus", 0) or 0))
            xs = [int(row.get("num_gpus", 0) or 0) for row in fam_rows]
            ys = []
            for row in fam_rows:
                base = baselines[(row.get("family"), row.get("scale_label"))]
                ys.append((_float(row, "median_tokens_per_second") / base) / max(1, int(row.get("num_gpus", 1))))
            plt.plot(xs, ys, marker="o", label=family)
        plt.xlabel("GPUs")
        plt.ylabel("Strong-scaling efficiency")
        plt.legend(fontsize="small")
        plt.tight_layout()
        plt.savefig(output_dir / "gpu_scaling_efficiency.png", dpi=160)
        plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline"))
    parser.add_argument("--base-profile", required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--max-gpus", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--parallelism", type=int, default=1)
    parser.add_argument(
        "--rerun-status",
        action="append",
        default=[],
        help="Rerun existing rows whose probe_result.json status matches this value. May be comma-separated or repeated.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--submit-only",
        action="store_true",
        help="Submit generated row jobs with pipeline.run --submit-chain and do not poll for completion.",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Do not launch jobs; resummarize existing row logs and rewrite probe_result.json/analysis.",
    )
    parser.add_argument(
        "--promote-selected",
        action="store_true",
        help=(
            "Read analysis/batch_autotune_selection.csv for --stage, materialize fixed selected rows "
            "under --promotion-stage, and run or submit those locked production rows."
        ),
    )
    parser.add_argument(
        "--promotion-stage",
        default="",
        help="Matrix stage whose stage-level settings should be used for promoted locked production rows.",
    )
    parser.add_argument(
        "--promotion-output-root",
        type=Path,
        default=None,
        help="Output root for promoted rows. Defaults to --output-root.",
    )
    parser.add_argument(
        "--promotion-label-suffix",
        default="locked",
        help="Suffix added to promoted variant labels, e.g. group_locked_gbs128_mbs16.",
    )
    parser.add_argument(
        "--promotion-group",
        action="append",
        default=[],
        help=(
            "Only promote selected rows whose batch_autotune_group matches this value. "
            "May be comma-separated or repeated."
        ),
    )
    parser.add_argument(
        "--promotion-limit",
        type=int,
        default=0,
        help="Promote at most this many selected rows after filtering. 0 means no limit.",
    )
    parser.add_argument(
        "--promotion-require-target",
        action="store_true",
        help="Only promote selections that met their target MFU gate.",
    )
    parser.add_argument(
        "--promotion-require-promotion",
        action="store_true",
        help="Only promote selections that met their stricter promotion MFU gate.",
    )
    parser.add_argument("--stop-on-failure", action="store_true")
    args = parser.parse_args()

    output_root = args.output_root if args.output_root.is_absolute() else REPO_ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    if args.stage == "aggregate":
        _aggregate(output_root)
        print(f"[OK] analysis={output_root / 'analysis'}")
        return 0

    matrix_path = args.matrix if args.matrix.is_absolute() else REPO_ROOT / args.matrix
    config_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    matrix = _load_yaml(matrix_path)
    rows = _build_rows(matrix, args.stage, max_gpus=max(1, int(args.max_gpus)))
    if args.limit > 0 and not args.promote_selected:
        rows = rows[: args.limit]
    manifest_path = output_root / f"{args.stage}_planned_rows.csv"
    _write_csv(
        manifest_path,
        [
            _metadata_with_row_experts(as_metadata_row(row.family, row.scale_label), row.num_experts) | row.__dict__
            for row in rows
        ],
    )
    print(f"[PLAN] rows={len(rows)} manifest={manifest_path}")

    if args.promote_selected:
        promotion_output_root = args.promotion_output_root or output_root
        if not promotion_output_root.is_absolute():
            promotion_output_root = REPO_ROOT / promotion_output_root
        promotion_output_root.mkdir(parents=True, exist_ok=True)
        return _promote_selected_rows(
            config_path=config_path,
            base_profile_name=args.base_profile,
            matrix=matrix,
            source_rows=rows,
            output_root=output_root,
            promotion_output_root=promotion_output_root,
            promotion_stage=str(args.promotion_stage).strip(),
            label_suffix=str(args.promotion_label_suffix),
            require_target=bool(args.promotion_require_target),
            require_promotion=bool(args.promotion_require_promotion),
            promotion_groups={
                group.strip()
                for raw in args.promotion_group
                for group in str(raw).split(",")
                if group.strip()
            },
            promotion_limit=max(0, int(args.promotion_limit)),
            dry_run=bool(args.dry_run),
            force=bool(args.force),
            submit_only=bool(args.submit_only),
            parallelism=max(1, int(args.parallelism)),
        )

    rerun_statuses = {
        status.strip()
        for raw in args.rerun_status
        for status in str(raw).split(",")
        if status.strip()
    }

    def run_row(row: ProbeRow) -> tuple[ProbeRow, dict[str, Any]]:
        if args.collect_only:
            row_root = _row_root(output_root, row)
            row_root.mkdir(parents=True, exist_ok=True)
            existing = row_root / "probe_result.json"
            existing_result: dict[str, Any] = {}
            if existing.exists():
                existing_result = json.loads(existing.read_text(encoding="utf-8"))
            peak_tflops_per_gpu = _peak_tflops_per_gpu(matrix, row.stage)
            metrics = _summarize(row, row_root, peak_tflops_per_gpu=peak_tflops_per_gpu)
            slurm_exit = _slurm_exit_code(row_root)
            if slurm_exit is None and not metrics and existing_result.get("status") == "submitted":
                return row, existing_result
            if slurm_exit is not None:
                exit_code = slurm_exit
            elif metrics:
                exit_code = 0
            else:
                exit_code = int(existing_result.get("exit_code", 1) or 1)
            result = _write_result(row, row_root, exit_code, metrics, matrix, peak_tflops_per_gpu=peak_tflops_per_gpu)
            return row, result

        config_out, profile_name, row_root = _materialize_config(
            config_path=config_path,
            base_profile_name=args.base_profile,
            output_root=output_root,
            matrix=matrix,
            row=row,
        )
        existing = row_root / "probe_result.json"
        if existing.exists() and not args.force:
            existing_result = json.loads(existing.read_text(encoding="utf-8"))
            if str(existing_result.get("status", "")) not in rerun_statuses:
                return row, existing_result
        print(f"[RUN] stage={row.stage} run={row.run_id} gpus={row.num_gpus} config={config_out}")
        peak_tflops_per_gpu = _peak_tflops_per_gpu(matrix, row.stage)
        exit_code = _run_pipeline(
            config_path=config_out,
            profile_name=profile_name,
            row=row,
            row_root=row_root,
            dry_run=args.dry_run,
            force=args.force,
            submit_only=args.submit_only,
        )
        if args.dry_run:
            result = {
                "run_id": row.run_id,
                "stage": row.stage,
                "family": row.family,
                "scale_label": row.scale_label,
                "variant_label": row.variant_label,
                "num_gpus": row.num_gpus,
                "exit_code": exit_code,
                "status": "dry_run",
                "row_root": str(row_root),
            }
            (row_root / "probe_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            return row, result
        if args.submit_only:
            metrics = {"submission_mode": "submit_only"}
        else:
            metrics = _summarize(row, row_root, peak_tflops_per_gpu=peak_tflops_per_gpu)
        result = _write_result(row, row_root, exit_code, metrics, matrix, peak_tflops_per_gpu=peak_tflops_per_gpu)
        return row, result

    parallelism = max(1, int(args.parallelism))
    if parallelism == 1:
        for row in rows:
            row, result = run_row(row)
            print(f"[RESULT] {row.run_id} status={result['status']} exit={result.get('exit_code', '')}")
            _aggregate(output_root)
            if int(result.get("exit_code", 0) or 0) != 0 and args.stop_on_failure:
                return int(result.get("exit_code", 1) or 1)
    else:
        with ThreadPoolExecutor(max_workers=parallelism) as pool:
            futures = [pool.submit(run_row, row) for row in rows]
            for future in as_completed(futures):
                row, result = future.result()
                print(f"[RESULT] {row.run_id} status={result['status']} exit={result.get('exit_code', '')}")
                _aggregate(output_root)
                if int(result.get("exit_code", 0) or 0) != 0 and args.stop_on_failure:
                    return int(result.get("exit_code", 1) or 1)
    _aggregate(output_root)
    print(f"[OK] analysis={output_root / 'analysis'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
