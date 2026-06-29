#!/usr/bin/env python3
"""Bounded H100 restoration loop for fixed-policy Stage 1 MFU locks."""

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
MATRIX_PATH = Path("configs/scaling/h100_stage1_fixed_policy_restoration.yaml")
TRAIN_PROFILE = "h100_thesis_fw2_k200_32b_sp64k_train_base"
DEFAULT_OUTPUT_ROOT = Path("outputs/pipeline_runs/h100_stage1_fixed_policy_restoration_20260627")
DEFAULT_PREPARED_DATA_ROOT = Path(
    "/scratch/hpc-prf-merlin/joel/megatron_bridge/multilingual-moe-scaling-a40/"
    "multilingual-megatron-study/outputs/pipeline_runs/thesis_fw2_k200_32b_sample_tokenize"
)
DEFAULT_TOKENIZER_ROOT = Path(
    "/scratch/hpc-prf-merlin/joel/megatron_bridge/multilingual-moe-scaling-a40/"
    "multilingual-megatron-study/outputs/pipeline_runs/thesis_fw2_k200_tokenizer_64k_manifest"
)

DENSE_AB_STAGE = "h100_stage1_fixed_policy_dense_ab_restore"
DENSE_CD_STAGE = "h100_stage1_fixed_policy_dense_cd_restore"
LOCAL_AB_STAGE = "h100_stage1_fixed_policy_local_moe_ab_restore"
LOCAL_CD_STAGE = "h100_stage1_fixed_policy_local_moe_cd_restore"
LOCAL_AB_MEMORY_STAGE = "h100_stage1_fixed_policy_local_moe_ab_memory_edge"
LOCAL_AB_PRECISION_STAGE = "h100_stage1_fixed_policy_local_moe_ab_precision_replay"
EP_STAGE = "h100_stage1_fixed_policy_ep_restore"
LOCAL_NSYS_STAGE = "h100_stage1_fixed_policy_local_nsys"
EP_NSYS_STAGE = "h100_stage1_fixed_policy_ep_nsys"

CLEAN_STAGES = (
    DENSE_AB_STAGE,
    DENSE_CD_STAGE,
    LOCAL_AB_STAGE,
    LOCAL_CD_STAGE,
    LOCAL_AB_MEMORY_STAGE,
    LOCAL_AB_PRECISION_STAGE,
    EP_STAGE,
)
NSYS_STAGES = (LOCAL_NSYS_STAGE, EP_NSYS_STAGE)
ALL_STAGES = (*CLEAN_STAGES, *NSYS_STAGES)

PHASE_TO_STAGES = {
    "preflight": ALL_STAGES,
    "submit-dense-ab": (DENSE_AB_STAGE,),
    "collect-dense-ab": (DENSE_AB_STAGE,),
    "submit-dense-cd": (DENSE_CD_STAGE,),
    "collect-dense-cd": (DENSE_CD_STAGE,),
    "submit-local-ab": (LOCAL_AB_STAGE,),
    "collect-local-ab": (LOCAL_AB_STAGE,),
    "submit-local-ab-memory": (LOCAL_AB_MEMORY_STAGE,),
    "collect-local-ab-memory": (LOCAL_AB_MEMORY_STAGE,),
    "submit-local-ab-precision": (LOCAL_AB_PRECISION_STAGE,),
    "collect-local-ab-precision": (LOCAL_AB_PRECISION_STAGE,),
    "submit-local-cd": (LOCAL_CD_STAGE,),
    "collect-local-cd": (LOCAL_CD_STAGE,),
    "submit-ep": (EP_STAGE,),
    "collect-ep": (EP_STAGE,),
    "submit-local-nsys": (LOCAL_NSYS_STAGE,),
    "collect-local-nsys": (LOCAL_NSYS_STAGE,),
    "submit-ep-nsys": (EP_NSYS_STAGE,),
    "collect-ep-nsys": (EP_NSYS_STAGE,),
    "report": ALL_STAGES,
}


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


def _inspect_preflight(args: argparse.Namespace, matrix_path: Path, stage_names: tuple[str, ...]) -> int:
    matrix = _load_yaml(matrix_path)
    rows = []
    errors: list[str] = []
    for stage in stage_names:
        try:
            rows.extend(_build_rows(matrix, stage, max_gpus=args.max_gpus))
        except SystemExit as exc:
            errors.append(f"{stage}: {exc}")
    for row in rows:
        if row.global_batch_size != 128:
            errors.append(f"{row.variant_label}: expected fixed GBS=128, got {row.global_batch_size}")
        divisor = row.micro_batch_size * row.data_parallel
        if row.global_batch_size % divisor != 0:
            errors.append(f"{row.variant_label}: invalid GBS/MBS/DP shape {row.global_batch_size}/{row.micro_batch_size}/{row.data_parallel}")
        if row.num_experts > 1:
            if _override_has(row.extra_overrides, "model.moe_expert_capacity_factor", "1.0"):
                errors.append(f"{row.variant_label}: capacity factor override would enable token dropping")
            if _override_has(row.extra_overrides, "model.moe_pad_expert_input_to_capacity", "true"):
                errors.append(f"{row.variant_label}: pad-to-capacity is not allowed for production restoration")
        if row.nsys_profile:
            nsys_bin = row.nsys_bin or os.environ.get("NSYS_BIN", "")
            if not nsys_bin or not Path(nsys_bin).exists():
                errors.append(f"{row.variant_label}: missing nsys binary {nsys_bin!r}")
    report = {
        "schema_version": 1,
        "status": "ok" if not errors else "failed",
        "stage_count": len(stage_names),
        "row_count": len(rows),
        "errors": errors,
        "rows": [
            {
                "stage": row.stage,
                "variant_label": row.variant_label,
                "scale_label": row.scale_label,
                "experts": row.num_experts,
                "gpus": row.num_gpus,
                "ep": row.expert_parallel,
                "gbs": row.global_batch_size,
                "mbs": row.micro_batch_size,
                "nsys_profile": row.nsys_profile,
            }
            for row in rows
        ],
    }
    report_path = _abs(args.output_root) / "analysis" / "fixed_policy_restoration_preflight_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if errors:
        print(f"[ERROR] preflight_report={report_path}")
        for error in errors:
            print(f"  - {error}")
        return 2
    print(f"[OK] preflight_report={report_path}")
    return 0


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_report(output_root: Path) -> Path:
    analysis = output_root / "analysis"
    rows = _read_csv(analysis / "all_probe_results.csv")
    preflight = _read_json(analysis / "fixed_policy_restoration_preflight_report.json")
    lines = [
        "# H100 Stage 1 Fixed-Policy Restoration",
        "",
        "This report tracks production-candidate H100 configs under the fixed Stage 1 plateau `GBS=128` policy.",
        "",
        "## Gates",
        "",
        "- Dense target: `>=40%` proposal MFU.",
        "- MoE target: `>=30%` proposal MFU.",
        "- Promotion source: clean non-profiled rows only.",
        "- Profiler rows: diagnostic evidence only.",
        "- Forbidden production wins: token dropping, pad-to-capacity, top-k changes, tokenizer/data/seq-length changes, row-specific GBS.",
        "",
        "## Preflight",
        "",
        f"status: `{preflight.get('status', 'missing')}`",
        f"rows: `{preflight.get('row_count', 0)}`",
        "",
        "## Results",
        "",
        "| stage | variant | scale | E | GPUs | GBS | MBS | status | MFU % | tok/s/GPU | CV % | reserved GB | nsys | gate |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        try:
            experts = int(row.get("num_experts", "0") or 0)
            mfu = float(row.get("proposal_mfu_pct_of_peak", row.get("mean_mfu_pct_of_peak", "0")) or 0.0)
        except ValueError:
            experts = 0
            mfu = 0.0
        gate = "pass" if (experts == 1 and mfu >= 40.0) or (experts > 1 and mfu >= 30.0) else "hold"
        lines.append(
            "| {stage} | {variant} | {scale} | {experts} | {gpus} | {gbs} | {mbs} | {status} | {mfu} | {tok} | {cv} | {mem} | {nsys} | {gate} |".format(
                stage=row.get("stage", ""),
                variant=row.get("variant_label", ""),
                scale=row.get("scale_label", ""),
                experts=row.get("num_experts", ""),
                gpus=row.get("num_gpus", ""),
                gbs=row.get("global_batch_size", ""),
                mbs=row.get("micro_batch_size", ""),
                status=row.get("status", ""),
                mfu=row.get("proposal_mfu_pct_of_peak", row.get("mean_mfu_pct_of_peak", "")),
                tok=row.get("median_tokens_per_second_per_gpu", ""),
                cv=row.get("step_time_cv_pct", ""),
                mem=row.get("max_reserved_gb", ""),
                nsys=row.get("nsys_status", ""),
                gate=gate,
            )
        )
    if not rows:
        lines.append("|  |  |  |  |  |  |  | no_results |  |  |  |  |  | hold |")
    path = analysis / "h100_stage1_fixed_policy_restoration_report.md"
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
