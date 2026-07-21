#!/usr/bin/env python3
"""Bounded H100 validation for the Stage 1 token-ramp batch policy."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from multilingual_megatron.experiments.throughput.run_h100_ab_efficiency_study import (
    TOKENIZER_ID,
    DataArtifacts,
    data_artifacts_match,
)
from multilingual_megatron.pipeline.runtime import _deep_merge
from multilingual_megatron.repo import find_repo_root


REPO_ROOT = find_repo_root(Path(__file__))
CONFIG_PATH = Path("configs/pipeline")
MATRIX_PATH = Path("configs/scaling/h100_stage1_batch_policy_validation.yaml")
TRAIN_PROFILE = "h100_thesis_fw2_k200_32b_sp64k_train_base"
DEFAULT_OUTPUT_ROOT = Path("outputs/pipeline_runs/h100_stage1_batch_policy_validation_20260627")
DEFAULT_PREPARED_DATA_ROOT = Path(
    "/scratch/hpc-prf-merlin/joel/megatron_bridge/multilingual-moe-scaling-a40/"
    "multilingual-megatron-study/outputs/pipeline_runs/thesis_fw2_k200_32b_sample_tokenize"
)
DEFAULT_TOKENIZER_ROOT = Path(
    "/scratch/hpc-prf-merlin/joel/megatron_bridge/multilingual-moe-scaling-a40/"
    "multilingual-megatron-study/outputs/pipeline_runs/thesis_fw2_k200_tokenizer_64k_manifest"
)

SMOKE_STAGE = "h100_stage1_batch_policy_segment_smoke"
CLEAN_STAGE = "h100_stage1_fixed_policy_ab_clean"
NSYS_STAGE = "h100_stage1_fixed_policy_ab_nsys"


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
    if not ok:
        print("[ERROR] Prepared K200 64k data/tokenizer artifacts are not ready.")
        print(f"data_root={_abs(args.prepared_data_root)}")
        print(f"tokenizer_root={_abs(args.tokenizer_root)}")
        for reason in reasons:
            print(f"  - {reason}")
        raise SystemExit(2)
    return artifacts


def _stage_names_for_phase(phase: str) -> list[str]:
    if phase in {"preflight", "submit-smoke", "collect-smoke"}:
        return [SMOKE_STAGE]
    if phase in {"submit-ab-clean", "collect-ab-clean"}:
        return [CLEAN_STAGE]
    if phase in {"submit-ab-nsys", "collect-ab-nsys"}:
        return [NSYS_STAGE]
    if phase == "report":
        return [SMOKE_STAGE, CLEAN_STAGE, NSYS_STAGE]
    raise SystemExit(f"Unhandled phase: {phase}")


def _matrix_with_data(args: argparse.Namespace, artifacts: DataArtifacts, stage_names: list[str]) -> Path:
    matrix_path = _abs(args.matrix)
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8")) or {}
    if not isinstance(matrix, dict):
        raise SystemExit(f"Matrix must be a mapping: {matrix_path}")
    stages = matrix.get("stages", {})
    if not isinstance(stages, dict):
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
    out = _abs(args.output_root) / "analysis" / f"{'_'.join(stage_names)}_prepared_data.yaml"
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
        "1",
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


def _extra_overrides(cmd: list[Any]) -> list[str]:
    return [str(cmd[index + 1]) for index, value in enumerate(cmd[:-1]) if str(value) == "--extra-override"]


def _inspect_preflight(output_root: Path) -> int:
    plans = sorted(output_root.glob(f"{SMOKE_STAGE}/**/segment_plan.json"))
    report_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for path in plans:
        payload = _read_json(path)
        segments = payload.get("segments", [])
        gbs = [int(segment.get("global_batch_size", 0) or 0) for segment in segments if isinstance(segment, dict)]
        row: dict[str, Any] = {
            "segment_plan": str(path),
            "segments": len(segments) if isinstance(segments, list) else 0,
            "global_batch_sizes": gbs,
            "status": "ok",
        }
        if gbs != [32, 64, 128]:
            row["status"] = "bad_gbs"
            errors.append(f"{path}: expected GBS [32, 64, 128], got {gbs}")
        for segment in segments if isinstance(segments, list) else []:
            if not isinstance(segment, dict):
                continue
            overrides = _extra_overrides(segment.get("cmd", []))
            save_positions = [idx for idx, value in enumerate(overrides) if value.startswith("checkpoint.save=")]
            if not save_positions:
                row["status"] = "missing_checkpoint_save"
                errors.append(f"{path}: segment {segment.get('segment_index')} missing checkpoint.save override")
                continue
            if overrides[save_positions[-1]] == "checkpoint.save=null":
                row["status"] = "checkpoint_save_null_wins"
                errors.append(f"{path}: segment {segment.get('segment_index')} leaves checkpoint.save=null last")
        report_rows.append(row)
    if not plans:
        errors.append(f"No segment_plan.json files found under {output_root / SMOKE_STAGE}")
    report = {
        "schema_version": 1,
        "stage": SMOKE_STAGE,
        "segment_plan_count": len(plans),
        "rows": report_rows,
        "errors": errors,
        "status": "ok" if not errors else "failed",
    }
    report_path = output_root / "analysis" / "stage1_batch_policy_preflight_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] preflight_report={report_path}" if not errors else f"[ERROR] preflight_report={report_path}")
    for error in errors:
        print(f"  - {error}")
    return 0 if not errors else 2


def _failure_hint(output_root: Path, row: dict[str, str]) -> str:
    stage = str(row.get("stage", "")).strip()
    run_id = str(row.get("run_id", "")).strip()
    if not stage or not run_id:
        return ""
    for path in sorted((output_root / stage).glob("**/scaling_driver.log")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if run_id not in text:
            continue
        for line in text.splitlines():
            if line.startswith("[NSYS_PREFLIGHT_FAIL]"):
                return line.removeprefix("[NSYS_PREFLIGHT_FAIL]").strip()
            if line.startswith("[ERROR]"):
                return line.removeprefix("[ERROR]").strip()
        tail = [line for line in text.splitlines() if line.strip()]
        return tail[-1] if tail else ""
    return ""


def _write_report(output_root: Path) -> Path:
    analysis = output_root / "analysis"
    all_results = analysis / "all_probe_results.csv"
    rows: list[dict[str, str]] = []
    if all_results.exists():
        with all_results.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    lines = [
        "# H100 Stage 1 Batch-Policy Validation",
        "",
        "This report summarizes the staged validation for the token-ramp Stage 1 policy.",
        "",
        "## Preflight",
        "",
    ]
    preflight = _read_json(analysis / "stage1_batch_policy_preflight_report.json")
    lines.append(f"status: `{preflight.get('status', 'missing')}`")
    lines.append(f"segment plans: `{preflight.get('segment_plan_count', 0)}`")
    errors = preflight.get("errors", [])
    if isinstance(errors, list) and errors:
        lines.extend(["", "Errors:"])
        lines.extend(f"- {error}" for error in errors)
    lines.extend([
        "",
        "## Probe Results",
        "",
        "| stage | run | status | MFU % | tok/s/GPU | max reserved GB |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ])
    for row in rows:
        lines.append(
            "| {stage} | {run} | {status} | {mfu} | {tok} | {mem} |".format(
                stage=row.get("stage", ""),
                run=row.get("run_id", ""),
                status=row.get("status", ""),
                mfu=row.get("proposal_mfu_pct_of_peak", row.get("mean_mfu_pct_of_peak", "")),
                tok=row.get("median_tokens_per_second_per_gpu", ""),
                mem=row.get("max_reserved_gb", ""),
            )
        )
    failed_rows = [row for row in rows if row.get("status") not in {"", "ok", "submitted", "dry_run"}]
    if failed_rows:
        lines.extend([
            "",
            "## Failure Details",
            "",
            "| stage | run | status | exit | hint |",
            "| --- | --- | --- | ---: | --- |",
        ])
        for row in failed_rows:
            lines.append(
                "| {stage} | {run} | {status} | {exit_code} | {hint} |".format(
                    stage=row.get("stage", ""),
                    run=row.get("run_id", ""),
                    status=row.get("status", ""),
                    exit_code=row.get("exit_code", ""),
                    hint=_failure_hint(output_root, row),
                )
            )
    path = analysis / "h100_stage1_batch_policy_validation_report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] report={path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=(
            "preflight",
            "submit-smoke",
            "collect-smoke",
            "submit-ab-clean",
            "collect-ab-clean",
            "submit-ab-nsys",
            "collect-ab-nsys",
            "report",
        ),
        required=True,
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--matrix", type=Path, default=MATRIX_PATH)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--prepared-data-root", type=Path, default=DEFAULT_PREPARED_DATA_ROOT)
    parser.add_argument("--tokenizer-root", type=Path, default=DEFAULT_TOKENIZER_ROOT)
    parser.add_argument("--train-profile", default=TRAIN_PROFILE)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_root = _abs(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    artifacts = _require_ready_data(args)
    stage_names = _stage_names_for_phase(args.phase)
    matrix = _matrix_with_data(args, artifacts, stage_names)

    if args.phase == "preflight":
        code = _run(_matrix_cmd(args, stage=SMOKE_STAGE, matrix=matrix, dry_run=True))
        if code != 0:
            return code
        return _inspect_preflight(output_root)
    if args.phase == "submit-smoke":
        return _run(_matrix_cmd(args, stage=SMOKE_STAGE, matrix=matrix, submit_only=True))
    if args.phase == "collect-smoke":
        return _run(_matrix_cmd(args, stage=SMOKE_STAGE, matrix=matrix, collect_only=True))
    if args.phase == "submit-ab-clean":
        return _run(_matrix_cmd(args, stage=CLEAN_STAGE, matrix=matrix, submit_only=True))
    if args.phase == "collect-ab-clean":
        return _run(_matrix_cmd(args, stage=CLEAN_STAGE, matrix=matrix, collect_only=True))
    if args.phase == "submit-ab-nsys":
        return _run(_matrix_cmd(args, stage=NSYS_STAGE, matrix=matrix, submit_only=True))
    if args.phase == "collect-ab-nsys":
        return _run(_matrix_cmd(args, stage=NSYS_STAGE, matrix=matrix, collect_only=True))
    if args.phase == "report":
        _write_report(output_root)
        return 0
    raise SystemExit(f"Unhandled phase: {args.phase}")


if __name__ == "__main__":
    raise SystemExit(main())
