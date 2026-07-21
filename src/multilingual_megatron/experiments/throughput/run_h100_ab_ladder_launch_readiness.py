#!/usr/bin/env python3
"""Gate A/B Stage 1 ladder launch readiness with bounded H100 evidence."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows, _load_yaml
from multilingual_megatron.experiments.throughput.run_h100_ab_efficiency_study import TOKENIZER_ID, DataArtifacts, data_artifacts_match
from multilingual_megatron.pipeline.runtime import _deep_merge
from multilingual_megatron.repo import find_repo_root


REPO_ROOT = find_repo_root(Path(__file__))
CONFIG_PATH = Path("configs/pipeline")
MATRIX_PATH = Path("configs/scaling/h100_ab_ladder_launch_readiness.yaml")
TRAIN_PROFILE = "h100_thesis_fw2_k200_32b_sp64k_train_base"
SCALING_RUN_MATRIX = Path("configs/scaling_law/multilingual_moe_v1/run_matrix.csv")
DEFAULT_OUTPUT_ROOT = Path("outputs/pipeline_runs/h100_ab_ladder_launch_readiness_20260627")
DEFAULT_PREPARED_DATA_ROOT = Path(
    "/scratch/hpc-prf-merlin/joel/megatron_bridge/multilingual-moe-scaling-a40/"
    "multilingual-megatron-study/outputs/pipeline_runs/thesis_fw2_k200_32b_sample_tokenize"
)
DEFAULT_TOKENIZER_ROOT = Path(
    "/scratch/hpc-prf-merlin/joel/megatron_bridge/multilingual-moe-scaling-a40/"
    "multilingual-megatron-study/outputs/pipeline_runs/thesis_fw2_k200_tokenizer_64k_manifest"
)

TUNE_STAGE = "h100_ab_ladder_e16_e32_tune"
NSYS_STAGE = "h100_ab_ladder_e16_e32_nsys"
SEGMENT_SMOKE_STAGE = "h100_ab_ladder_segment_checkpoint_smoke"
TE_GEMM_REPLAY_STAGE = "h100_ab_ladder_te_gemm_isolated_replay"
TE_GEMM_NO_GRAPH_STAGE = "h100_ab_ladder_te_gemm_no_graph_probe"
TE_GEMM_FP8_STAGE = "h100_ab_ladder_te_gemm_fp8_probe"
TE_GEMM_NSYS_STAGE = "h100_ab_ladder_te_gemm_nsys"
REAL_TRAINING_CONFIRM_STAGE = "h100_ab_ladder_real_training_confirm"

CLEAN_STAGES = (
    TUNE_STAGE,
    TE_GEMM_REPLAY_STAGE,
    TE_GEMM_NO_GRAPH_STAGE,
    TE_GEMM_FP8_STAGE,
    SEGMENT_SMOKE_STAGE,
    REAL_TRAINING_CONFIRM_STAGE,
)
NSYS_STAGES = (NSYS_STAGE, TE_GEMM_NSYS_STAGE)
ALL_STAGES = (*CLEAN_STAGES, *NSYS_STAGES)

PHASE_TO_STAGES = {
    "preflight": ALL_STAGES,
    "submit-e16-e32-tune": (TUNE_STAGE,),
    "collect-e16-e32-tune": (TUNE_STAGE,),
    "submit-e16-e32-nsys": (NSYS_STAGE,),
    "collect-e16-e32-nsys": (NSYS_STAGE,),
    "submit-te-gemm-replay": (TE_GEMM_REPLAY_STAGE,),
    "collect-te-gemm-replay": (TE_GEMM_REPLAY_STAGE,),
    "submit-te-gemm-no-graph": (TE_GEMM_NO_GRAPH_STAGE,),
    "collect-te-gemm-no-graph": (TE_GEMM_NO_GRAPH_STAGE,),
    "submit-te-gemm-fp8": (TE_GEMM_FP8_STAGE,),
    "collect-te-gemm-fp8": (TE_GEMM_FP8_STAGE,),
    "submit-te-gemm-nsys": (TE_GEMM_NSYS_STAGE,),
    "collect-te-gemm-nsys": (TE_GEMM_NSYS_STAGE,),
    "submit-segment-smoke": (SEGMENT_SMOKE_STAGE,),
    "collect-segment-smoke": (SEGMENT_SMOKE_STAGE,),
    "submit-real-training-confirm": (REAL_TRAINING_CONFIRM_STAGE,),
    "collect-real-training-confirm": (REAL_TRAINING_CONFIRM_STAGE,),
    "report": ALL_STAGES,
}

PROBLEM_TARGETS = (
    ("thesis_a", 16),
    ("thesis_a", 32),
    ("thesis_b", 32),
)

ACCEPTED_AB_MFU_TARGETS_PCT = {
    ("thesis_a", 1): 37.23,
    ("thesis_a", 4): 32.29,
    ("thesis_a", 16): 29.00,
    ("thesis_a", 32): 27.00,
    ("thesis_b", 1): 39.65,
    ("thesis_b", 4): 33.83,
    ("thesis_b", 16): 33.69,
    ("thesis_b", 32): 28.50,
}
ACCEPTED_MFU_TOLERANCE_PCT = 1.00
B_E32_TEMPORARY_ACCEPTED_MFU_FLOOR_PCT = 25.00
TEMPORARY_ACCEPTED_MFU_FLOORS_PCT = {
    ("thesis_b", 32): B_E32_TEMPORARY_ACCEPTED_MFU_FLOOR_PCT,
}
REAL_CONFIRM_MEMORY_GATE_GB = 100.0


def _abs(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _prepared_artifacts(data_root: Path, tokenizer_root: Path) -> DataArtifacts:
    data_root = _abs(data_root)
    tokenizer_root = _abs(tokenizer_root)
    tokenized_dir = data_root / "tokenized_megatron"
    tokenizers_dir = tokenizer_root / "tokenizers"
    tokenized_index = tokenized_dir / "tokenized_manifests.json"
    data_manifest = tokenized_dir / TOKENIZER_ID / "megatron_data_manifest.json"
    index = _read_json(tokenized_index)
    entry = index.get("tokenizers", {}).get(TOKENIZER_ID) if isinstance(index.get("tokenizers"), dict) else None
    if isinstance(entry, dict) and str(entry.get("data_manifest", "")).strip():
        data_manifest = _abs(Path(str(entry["data_manifest"])))
    if not data_manifest.exists() and (tokenized_dir / "megatron_data_manifest.json").exists():
        data_manifest = tokenized_dir / "megatron_data_manifest.json"
    return DataArtifacts(
        output_root=data_root,
        sampled_dir=data_root / "sampled",
        tokenizers_dir=tokenizers_dir,
        tokenized_dir=tokenized_dir,
        tokenizer_manifest=tokenizers_dir / "tokenizer_manifest.json",
        tokenized_index=tokenized_index,
        data_manifest=data_manifest,
        tokenizer_model=tokenizers_dir / TOKENIZER_ID / "tokenizer.model",
        trusted_profile=False,
        source=f"data_root:{data_root};tokenizer_root:{tokenizer_root}",
    )


def _require_ready_data(args: argparse.Namespace) -> DataArtifacts:
    artifacts = _prepared_artifacts(args.prepared_data_root, args.tokenizer_root)
    ok, reasons = data_artifacts_match(artifacts)
    if ok:
        return artifacts
    print("[ERROR] Prepared K200 64k data/tokenizer artifacts are not ready.")
    print(f"data_root={_abs(args.prepared_data_root)}")
    print(f"tokenizer_root={_abs(args.tokenizer_root)}")
    for reason in reasons:
        print(f"  - {reason}")
    raise SystemExit(2)


def _matrix_with_data(args: argparse.Namespace, artifacts: DataArtifacts, stage_names: tuple[str, ...]) -> Path:
    matrix_path = _abs(args.matrix)
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8")) or {}
    stages = matrix.get("stages", {})
    if not isinstance(matrix, dict) or not isinstance(stages, dict):
        raise SystemExit(f"Matrix has no stages mapping: {matrix_path}")
    for stage_name in stage_names:
        stage_cfg = stages.get(stage_name)
        if not isinstance(stage_cfg, dict):
            raise SystemExit(f"Matrix stage missing or invalid: {stage_name}")
        stage_cfg["data_manifest"] = str(artifacts.data_manifest)
        tokenizer_map = stage_cfg.setdefault("tokenizer_id_by_family", {})
        tokenizer_map["thesis_dense"] = TOKENIZER_ID
        tokenizer_map["thesis_switch_moe"] = TOKENIZER_ID
        data_profile_overrides = {
            "tokenizer_training": {"output_dir": str(artifacts.tokenizers_dir)},
            "tokenization": {
                "output_dir": str(artifacts.tokenized_dir),
                "model_name": str(artifacts.tokenizer_model),
                "tokenizer_type": "SentencePieceTokenizer",
            },
        }
        raw_overrides = stage_cfg.get("profile_overrides", {})
        stage_cfg["profile_overrides"] = _deep_merge(
            raw_overrides if isinstance(raw_overrides, dict) else {},
            data_profile_overrides,
        )
    out = _abs(args.output_root) / "analysis" / f"{args.phase}_prepared_data.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(matrix, sort_keys=False), encoding="utf-8")
    return out


def _matrix_cmd(
    args: argparse.Namespace,
    *,
    stage: str,
    matrix: Path,
    dry_run: bool = False,
    submit_only: bool = False,
    collect_only: bool = False,
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix",
        "--config",
        str(args.config),
        "--base-profile",
        args.train_profile,
        "--matrix",
        str(matrix),
        "--output-root",
        str(args.output_root),
        "--stage",
        stage,
        "--max-gpus",
        str(args.max_gpus),
    ]
    if dry_run:
        cmd.append("--dry-run")
    if submit_only:
        cmd.append("--submit-only")
    if collect_only:
        cmd.append("--collect-only")
    if args.force:
        cmd.append("--force")
    return cmd


def _run(cmd: list[str]) -> int:
    print("[CMD]", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=REPO_ROOT, check=False).returncode


def _override_has(row_overrides: tuple[str, ...], key: str, value: str) -> bool:
    target = f"{key}={value}"
    return any(item.strip() == target for item in row_overrides)


def _validate_ab_scaling_manifest() -> dict[str, Any]:
    rows = _read_csv(_abs(SCALING_RUN_MATRIX))
    ab_rows = [row for row in rows if row.get("ladder") in {"A", "B"}]
    errors: list[str] = []
    expected = {
        (ladder, str(experts), str(k))
        for ladder in ("A", "B")
        for experts in (1, 4, 16, 32)
        for k in (1, 16, 50, 200)
    }
    observed = {(row.get("ladder", ""), row.get("E", ""), row.get("K", "")) for row in ab_rows}
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing:
        errors.append(f"missing A/B production rows: {missing[:8]}")
    if extra:
        errors.append(f"unexpected A/B rows: {extra[:8]}")
    for row in ab_rows:
        ladder = row.get("ladder", "")
        expected_d = "8000000000" if ladder == "A" else "16000000000"
        expected_ckpts = "5" if ladder == "A" else "6"
        if row.get("D_max") != expected_d:
            errors.append(f"{row.get('run_id')}: expected D_max={expected_d}, got {row.get('D_max')}")
        if row.get("num_checkpoints") != expected_ckpts:
            errors.append(
                f"{row.get('run_id')}: expected num_checkpoints={expected_ckpts}, got {row.get('num_checkpoints')}"
            )
        if row.get("require_zero_kept_tokens") != "True":
            errors.append(f"{row.get('run_id')}: require_zero_kept_tokens must stay True")
    return {
        "path": str(_abs(SCALING_RUN_MATRIX)),
        "row_count": len(ab_rows),
        "status": "ok" if not errors and len(ab_rows) == 32 else "failed",
        "errors": errors,
    }


def _inspect_preflight(args: argparse.Namespace, matrix_path: Path, stage_names: tuple[str, ...]) -> int:
    matrix = _load_yaml(matrix_path)
    rows = []
    errors: list[str] = []
    for stage in stage_names:
        try:
            rows.extend(_build_rows(matrix, stage, max_gpus=args.max_gpus))
        except SystemExit as exc:
            errors.append(f"{stage}: {exc}")
    by_stage = {stage: [row for row in rows if row.stage == stage] for stage in stage_names}
    for row in rows:
        if row.global_batch_size != 128:
            errors.append(f"{row.variant_label}: expected target GBS=128, got {row.global_batch_size}")
        divisor = row.micro_batch_size * row.data_parallel
        if row.global_batch_size % divisor != 0:
            errors.append(
                f"{row.variant_label}: invalid GBS/MBS/DP shape "
                f"{row.global_batch_size}/{row.micro_batch_size}/{row.data_parallel}"
            )
        if row.num_experts > 1:
            if _override_has(row.extra_overrides, "model.moe_expert_capacity_factor", "1.0"):
                errors.append(f"{row.variant_label}: capacity factor override would enable token dropping")
            if _override_has(row.extra_overrides, "model.moe_pad_expert_input_to_capacity", "true"):
                errors.append(f"{row.variant_label}: pad-to-capacity is not allowed for Stage 1 production")
        if row.nsys_profile:
            nsys_bin = row.nsys_bin or os.environ.get("NSYS_BIN", "")
            if not nsys_bin or not Path(nsys_bin).exists():
                errors.append(f"{row.variant_label}: missing nsys binary {nsys_bin!r}")
    tune_rows = by_stage.get(TUNE_STAGE, [])
    if not any(row.scale_label == "thesis_b" and row.num_experts == 32 and row.tensor_parallel == 2 for row in tune_rows):
        errors.append("missing B/E32 TP2 vocab-sharding feasibility candidate")
    if not any(row.scale_label == "thesis_a" and row.num_experts == 32 and row.tensor_parallel == 2 for row in tune_rows):
        errors.append("missing A/E32 TP2 vocab-sharding feasibility candidate")
    for stage in (TE_GEMM_REPLAY_STAGE, TE_GEMM_NO_GRAPH_STAGE, TE_GEMM_FP8_STAGE, TE_GEMM_NSYS_STAGE):
        stage_rows = by_stage.get(stage, [])
        observed = {(row.scale_label, row.num_experts) for row in stage_rows}
        if observed != set(PROBLEM_TARGETS):
            errors.append(f"{stage}: expected exactly launch-blocker targets {set(PROBLEM_TARGETS)}, got {observed}")
        if not all("--exclusive" in row.extra_sbatch_flags for row in stage_rows):
            errors.append(f"{stage}: rows must request exclusive nodes to remove co-run noise")
    for row in by_stage.get(TE_GEMM_FP8_STAGE, []):
        if "mixed_precision=bf16_with_fp8_current_scaling_mixed" not in row.extra_overrides:
            errors.append(f"{row.variant_label}: FP8 probe must set bf16_with_fp8_current_scaling_mixed")
        if "model.moe_router_padding_for_fp8=false" not in row.extra_overrides:
            errors.append(f"{row.variant_label}: allgather FP8 probe must disable moe_router_padding_for_fp8")
    smoke_rows = by_stage.get(SEGMENT_SMOKE_STAGE, [])
    if len(smoke_rows) != 1:
        errors.append(f"expected one segmented checkpoint/cooldown smoke row, got {len(smoke_rows)}")
    for row in smoke_rows:
        if row.token_budget_tokens <= 0:
            errors.append(f"{row.variant_label}: segmented smoke needs a token budget")
        if row.pipeline_stop_after != "cooldown_readout":
            errors.append(f"{row.variant_label}: segmented smoke must stop after cooldown_readout")
    stage_cfg = matrix.get("stages", {}).get(SEGMENT_SMOKE_STAGE, {})
    policy = (
        stage_cfg.get("profile_overrides", {})
        .get("training", {})
        .get("train", {})
        .get("batch_policy", {})
    )
    if not policy.get("enabled"):
        errors.append("segmented smoke batch_policy must be enabled")
    schedule_gbs = [int(item.get("global_batch_size", 0) or 0) for item in policy.get("schedule", [])]
    if schedule_gbs != [32, 64, 128]:
        errors.append(f"segmented smoke batch-policy schedule must be [32, 64, 128], got {schedule_gbs}")
    real_rows = by_stage.get(REAL_TRAINING_CONFIRM_STAGE, [])
    expected_real = set(ACCEPTED_AB_MFU_TARGETS_PCT)
    observed_real = {(row.scale_label, row.num_experts) for row in real_rows}
    if observed_real != expected_real:
        errors.append(f"{REAL_TRAINING_CONFIRM_STAGE}: expected A/B x E={{1,4,16,32}}, got {observed_real}")
    if len(real_rows) != len(expected_real):
        errors.append(f"{REAL_TRAINING_CONFIRM_STAGE}: expected {len(expected_real)} rows, got {len(real_rows)}")
    for row in real_rows:
        if row.pipeline_stop_after != "cooldown_readout":
            errors.append(f"{row.variant_label}: real confirmation must stop after cooldown_readout")
        if row.token_budget_tokens <= 0:
            errors.append(f"{row.variant_label}: real confirmation needs a token budget")
        if row.save_interval <= 0:
            errors.append(f"{row.variant_label}: real confirmation must save at least one checkpoint")
        if row.nsys_profile:
            errors.append(f"{row.variant_label}: real confirmation must be non-profiled")
        if row.scale_label == "thesis_b" and row.num_experts == 32 and "model.cuda_graph_impl=none" not in row.extra_overrides:
            errors.append(f"{row.variant_label}: B/E32 confirmation must use the selected no-graph config")
    real_stage_cfg = matrix.get("stages", {}).get(REAL_TRAINING_CONFIRM_STAGE, {})
    real_policy = (
        real_stage_cfg.get("profile_overrides", {})
        .get("training", {})
        .get("train", {})
        .get("batch_policy", {})
    )
    if not real_policy.get("enabled"):
        errors.append("real confirmation batch_policy must be enabled")
    real_schedule_gbs = [int(item.get("global_batch_size", 0) or 0) for item in real_policy.get("schedule", [])]
    if real_schedule_gbs != [32, 64, 128]:
        errors.append(f"real confirmation batch-policy schedule must be [32, 64, 128], got {real_schedule_gbs}")
    scaling_manifest = _validate_ab_scaling_manifest()
    errors.extend(f"run_matrix: {error}" for error in scaling_manifest.get("errors", []))
    if scaling_manifest.get("status") != "ok":
        errors.append(f"run_matrix: expected 32 A/B rows, got {scaling_manifest.get('row_count', 0)}")
    report = {
        "schema_version": 1,
        "status": "ok" if not errors else "failed",
        "stage_count": len(stage_names),
        "row_count": len(rows),
        "errors": errors,
        "ab_scaling_manifest": scaling_manifest,
        "rows": [
            {
                "stage": row.stage,
                "variant_label": row.variant_label,
                "scale_label": row.scale_label,
                "experts": row.num_experts,
                "gpus": row.num_gpus,
                "tp": row.tensor_parallel,
                "ep": row.expert_parallel,
                "gbs": row.global_batch_size,
                "mbs": row.micro_batch_size,
                "token_budget_tokens": row.token_budget_tokens,
                "nsys_profile": row.nsys_profile,
                "pipeline_stop_after": row.pipeline_stop_after,
            }
            for row in rows
        ],
    }
    report_path = _abs(args.output_root) / "analysis" / "h100_ab_ladder_launch_readiness_preflight_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if errors:
        print(f"[ERROR] preflight_report={report_path}")
        for error in errors:
            print(f"  - {error}")
        return 2
    print(f"[OK] preflight_report={report_path}")
    return 0


def _float_value(value: Any) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return 0.0


def _clean_problem_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for scale, experts in PROBLEM_TARGETS:
        candidates = [
            row
            for row in rows
            if row.get("stage") in {TUNE_STAGE, TE_GEMM_REPLAY_STAGE, TE_GEMM_NO_GRAPH_STAGE, TE_GEMM_FP8_STAGE}
            and row.get("scale_label") == scale
            and str(row.get("num_experts", "")) == str(experts)
            and row.get("status") == "ok"
        ]
        best = max(candidates, key=lambda row: _float_value(row.get("proposal_mfu_pct_of_peak")), default={})
        mfu = _float_value(best.get("proposal_mfu_pct_of_peak"))
        cv = _float_value(best.get("step_time_cv_pct"))
        mem = _float_value(best.get("max_reserved_gb"))
        passed = bool(best) and mfu >= 30.0 and (cv == 0.0 or cv < 5.0) and (mem == 0.0 or mem < 94.0)
        out.append(
            {
                "scale": scale,
                "experts": experts,
                "best_variant": best.get("variant_label", ""),
                "status": best.get("status", "missing"),
                "mfu": mfu,
                "tok_s_gpu": _float_value(best.get("median_tokens_per_second_per_gpu")),
                "cv": cv,
                "reserved_gb": mem,
                "gpus": best.get("num_gpus", ""),
                "tp": best.get("tp", ""),
                "mbs": best.get("micro_batch_size", ""),
                "gate": "pass" if passed else "hold",
            }
        )
    return out


def _cooldown_manifest_status(row_root: Path) -> tuple[str, str]:
    manifest = row_root / "cooldown_readouts" / "cooldown_readout_manifest.json"
    if not manifest.exists():
        return "missing", str(manifest)
    payload = _read_json(manifest)
    rows = payload.get("rows", [])
    statuses = [str(row.get("status", "")) for row in rows if isinstance(row, dict)]
    if statuses and all(status == "complete" for status in statuses):
        return "complete", str(manifest)
    if statuses:
        return ",".join(statuses), str(manifest)
    return "empty", str(manifest)


def _segment_gate(rows: list[dict[str, str]]) -> dict[str, Any]:
    segment_rows = [row for row in rows if row.get("stage") == SEGMENT_SMOKE_STAGE]
    if not segment_rows:
        return {"status": "missing", "gate": "hold", "manifest": ""}
    row = segment_rows[0]
    row_root = Path(row.get("row_root", ""))
    cooldown_status, manifest = _cooldown_manifest_status(row_root)
    passed = row.get("status") == "ok" and cooldown_status == "complete"
    return {
        "status": row.get("status", ""),
        "variant": row.get("variant_label", ""),
        "cooldown_status": cooldown_status,
        "manifest": manifest,
        "gate": "pass" if passed else "hold",
    }


def _real_training_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    confirm_rows = [row for row in rows if row.get("stage") == REAL_TRAINING_CONFIRM_STAGE]
    for scale, experts in sorted(ACCEPTED_AB_MFU_TARGETS_PCT):
        candidates = [
            row
            for row in confirm_rows
            if row.get("scale_label") == scale
            and str(row.get("num_experts", "")) == str(experts)
            and row.get("status") == "ok"
        ]
        best = max(candidates, key=lambda row: _float_value(row.get("proposal_mfu_pct_of_peak")), default={})
        row_root = Path(best.get("row_root", "")) if best else Path()
        cooldown_status, manifest = _cooldown_manifest_status(row_root) if best else ("missing", "")
        mfu = _float_value(best.get("proposal_mfu_pct_of_peak"))
        cv = _float_value(best.get("step_time_cv_pct"))
        mem = _float_value(best.get("max_reserved_gb"))
        target = ACCEPTED_AB_MFU_TARGETS_PCT[(scale, experts)]
        normal_floor = target - ACCEPTED_MFU_TOLERANCE_PCT
        launch_floor = TEMPORARY_ACCEPTED_MFU_FLOORS_PCT.get((scale, experts), normal_floor)
        risk_note = "accepted_gt25_temporary" if launch_floor < normal_floor else ""
        passed = (
            bool(best)
            and cooldown_status == "complete"
            and mfu >= launch_floor
            and (cv == 0.0 or cv < 5.0)
            and (mem == 0.0 or mem < REAL_CONFIRM_MEMORY_GATE_GB)
        )
        out.append(
            {
                "scale": scale,
                "experts": experts,
                "variant": best.get("variant_label", ""),
                "status": best.get("status", "missing"),
                "cooldown_status": cooldown_status,
                "target_mfu": target,
                "normal_floor_mfu": normal_floor,
                "launch_floor_mfu": launch_floor,
                "mfu": mfu,
                "tok_s_gpu": _float_value(best.get("median_tokens_per_second_per_gpu")),
                "cv": cv,
                "reserved_gb": mem,
                "gpus": best.get("num_gpus", ""),
                "mbs": best.get("micro_batch_size", ""),
                "manifest": manifest,
                "risk_note": risk_note,
                "gate": "pass" if passed else "hold",
            }
        )
    return out


def _current_matrix_keys() -> set[tuple[str, str, str, str]]:
    matrix = _load_yaml(_abs(MATRIX_PATH))
    keys: set[tuple[str, str, str, str]] = set()
    for stage in ALL_STAGES:
        for row in _build_rows(matrix, stage, max_gpus=4):
            keys.add((row.stage, row.variant_label, row.scale_label, str(row.num_gpus)))
    return keys


def _filter_current_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    valid = _current_matrix_keys()
    out: list[dict[str, str]] = []
    for row in rows:
        key = (
            row.get("stage", ""),
            row.get("variant_label", ""),
            row.get("scale_label", ""),
            str(row.get("num_gpus", "")),
        )
        if key in valid:
            out.append(row)
    return out


def _write_report(output_root: Path) -> Path:
    analysis = output_root / "analysis"
    rows = _filter_current_rows(_read_csv(analysis / "all_probe_results.csv"))
    preflight = _read_json(analysis / "h100_ab_ladder_launch_readiness_preflight_report.json")
    problem_summary = _clean_problem_summary(rows)
    segment_summary = _segment_gate(rows)
    real_summary = _real_training_summary(rows)
    preflight_ok = preflight.get("status") == "ok"
    segment_ok = segment_summary.get("gate") == "pass"
    real_ok = all(item["gate"] == "pass" for item in real_summary)
    launch_ready = preflight_ok and segment_ok and real_ok

    lines = [
        "# H100 A/B Ladder Launch Readiness",
        "",
        "This report gates the full A/B Stage 1 launch under the fixed token-ramp policy and the accepted MFU table.",
        "",
        "## Decision",
        "",
        f"launch_ready: `{'yes' if launch_ready else 'no'}`",
        "",
        "Readiness requires: static A/B run matrix valid, a real segmented checkpoint/cooldown smoke pass,",
        "and all eight accepted A/B rows reproduced under the real train-to-cooldown path,",
        "with only the explicitly accepted temporary B/E32 `>=25.00%` MFU risk below the normal floor.",
        "",
        "## Static Preflight",
        "",
        f"status: `{preflight.get('status', 'missing')}`",
        f"rows: `{preflight.get('row_count', 0)}`",
        f"A/B production rows: `{preflight.get('ab_scaling_manifest', {}).get('row_count', 0)}`",
        "",
        "## Real Training Confirmation",
        "",
        f"tolerance: `-{ACCEPTED_MFU_TOLERANCE_PCT:.2f}` MFU points from the accepted table",
        "",
        "accepted risk: `thesis_b/E32` is temporarily launch-ready at `>=25.00%` MFU.",
        "",
        "| target | variant | GPUs | MBS | train status | cooldown | accepted MFU % | normal floor % | launch floor % | measured MFU % | tok/s/GPU | CV % | reserved GB | risk | gate |",
        "| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for item in real_summary:
        target = f"{item['scale']}/E{item['experts']}"
        lines.append(
            "| {target} | {variant} | {gpus} | {mbs} | {status} | {cooldown} | {target_mfu:.2f} | {normal_floor_mfu:.2f} | {launch_floor_mfu:.2f} | {mfu:.2f} | {tok:.2f} | {cv:.3f} | {mem:.3f} | {risk} | {gate} |".format(
                target=target,
                variant=item["variant"],
                gpus=item["gpus"],
                mbs=item["mbs"],
                status=item["status"],
                cooldown=item["cooldown_status"],
                target_mfu=item["target_mfu"],
                normal_floor_mfu=item["normal_floor_mfu"],
                launch_floor_mfu=item["launch_floor_mfu"],
                mfu=item["mfu"],
                tok=item["tok_s_gpu"],
                cv=item["cv"],
                mem=item["reserved_gb"],
                risk=item["risk_note"],
                gate=item["gate"],
            )
        )
    lines.extend(
        [
            "",
            "## Historical E16/E32 30% Context",
        "",
        "| target | best variant | GPUs | TP | MBS | status | MFU % | tok/s/GPU | CV % | reserved GB | gate |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for item in problem_summary:
        target = f"{item['scale']}/E{item['experts']}"
        lines.append(
            "| {target} | {variant} | {gpus} | {tp} | {mbs} | {status} | {mfu:.2f} | {tok:.2f} | {cv:.3f} | {mem:.3f} | {gate} |".format(
                target=target,
                variant=item["best_variant"],
                gpus=item["gpus"],
                tp=item["tp"],
                mbs=item["mbs"],
                status=item["status"],
                mfu=item["mfu"],
                tok=item["tok_s_gpu"],
                cv=item["cv"],
                mem=item["reserved_gb"],
                gate=item["gate"],
            )
        )
    lines.extend(
        [
            "",
            "## Segmented Smoke",
            "",
            "| variant | train status | cooldown status | manifest | gate |",
            "| --- | --- | --- | --- | --- |",
            "| {variant} | {status} | {cooldown} | {manifest} | {gate} |".format(
                variant=segment_summary.get("variant", ""),
                status=segment_summary.get("status", ""),
                cooldown=segment_summary.get("cooldown_status", ""),
                manifest=segment_summary.get("manifest", ""),
                gate=segment_summary.get("gate", "hold"),
            ),
            "",
            "## All Rows",
            "",
            "| stage | variant | scale | E | GPUs | TP | EP | GBS | MBS | status | MFU % | tok/s/GPU | CV % | reserved GB | nsys | top phase | top phase % |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            "| {stage} | {variant} | {scale} | {experts} | {gpus} | {tp} | {ep} | {gbs} | {mbs} | {status} | {mfu} | {tok} | {cv} | {mem} | {nsys} | {phase} | {phase_pct} |".format(
                stage=row.get("stage", ""),
                variant=row.get("variant_label", ""),
                scale=row.get("scale_label", ""),
                experts=row.get("num_experts", ""),
                gpus=row.get("num_gpus", ""),
                tp=row.get("tp", ""),
                ep=row.get("ep", ""),
                gbs=row.get("global_batch_size", ""),
                mbs=row.get("micro_batch_size", ""),
                status=row.get("status", ""),
                mfu=row.get("proposal_mfu_pct_of_peak", row.get("mean_mfu_pct_of_peak", "")),
                tok=row.get("median_tokens_per_second_per_gpu", ""),
                cv=row.get("step_time_cv_pct", ""),
                mem=row.get("max_reserved_gb", ""),
                nsys=row.get("nsys_status", ""),
                phase=row.get("nsys_top_phase", ""),
                phase_pct=row.get("nsys_top_phase_pct", ""),
            )
        )
    if not rows:
        lines.append("|  |  |  |  |  |  |  |  |  | no_results |  |  |  |  |  |  |  |")
    path = analysis / "h100_ab_ladder_launch_readiness_report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] report={path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=tuple(PHASE_TO_STAGES), required=True)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--matrix", type=Path, default=MATRIX_PATH)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--prepared-data-root", type=Path, default=DEFAULT_PREPARED_DATA_ROOT)
    parser.add_argument("--tokenizer-root", type=Path, default=DEFAULT_TOKENIZER_ROOT)
    parser.add_argument("--train-profile", default=TRAIN_PROFILE)
    parser.add_argument("--max-gpus", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_root = _abs(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    artifacts = _require_ready_data(args)
    stage_names = PHASE_TO_STAGES[args.phase]
    matrix = _matrix_with_data(args, artifacts, stage_names)

    if args.phase == "preflight":
        for stage in stage_names:
            code = _run(_matrix_cmd(args, stage=stage, matrix=matrix, dry_run=True))
            if code != 0:
                return code
        return _inspect_preflight(args, matrix, stage_names)
    if args.phase == "report":
        _write_report(output_root)
        return 0

    submit_only = args.phase.startswith("submit-")
    collect_only = args.phase.startswith("collect-")
    for stage in stage_names:
        code = _run(
            _matrix_cmd(
                args,
                stage=stage,
                matrix=matrix,
                submit_only=submit_only,
                collect_only=collect_only,
            )
        )
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
