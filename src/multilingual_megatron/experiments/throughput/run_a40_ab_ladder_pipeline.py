#!/usr/bin/env python3
"""Orchestrate the A40 thesis A/B ladder profile and production workflow."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

from multilingual_megatron.repo import find_repo_root

REPO_ROOT = find_repo_root(Path(__file__))
SRC_ROOT = REPO_ROOT / "src"
for _path in (str(SRC_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows, _materialize_config
from multilingual_megatron.pipeline.runtime import _load_pipeline_config, _resolve_profile


DEFAULT_MATRIX = Path("configs/scaling/thesis_switch_moe_scaling_law_a40.yaml")
DEFAULT_CONFIG = Path("configs/pipeline")
PROFILE_STAGE = "a40_ab_ladder_realdata_calibrated_profile_50"
SOURCE_STAGE = "a40_ab_ladder_mbs_autocalibrate"
PRODUCTION_STAGE = "a40_ab_ladder_locked_production"
K_PROFILES = {
    "001": "thesis_fw2_k001_a40_ladder_train",
    "016": "thesis_fw2_k016_a40_ladder_train",
    "050": "thesis_fw2_k050_a40_ladder_train",
    "200": "thesis_fw2_k200_a40_ladder_train",
}
TOKENIZER_MANIFEST = Path("outputs/pipeline_runs/thesis_fw2_k200_tokenizer_64k_manifest/tokenizers/tokenizer_manifest.json")


def _abs(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise SystemExit(f"YAML root must be a mapping: {path}")
    return payload


def _run(cmd: list[str], *, dry_run: bool) -> int:
    print("[CMD]", " ".join(cmd))
    if dry_run:
        return 0
    proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    return int(proc.returncode)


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


def _matrix_cmd(
    *,
    config: Path,
    matrix: Path,
    base_profile: str,
    output_root: Path,
    stage: str,
    max_gpus: int,
    parallelism: int,
    dry_run: bool,
    force: bool,
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix",
        "--config",
        str(config),
        "--base-profile",
        base_profile,
        "--matrix",
        str(matrix),
        "--output-root",
        str(output_root),
        "--stage",
        stage,
        "--max-gpus",
        str(max_gpus),
        "--parallelism",
        str(parallelism),
    ]
    if dry_run:
        cmd.append("--dry-run")
    if force:
        cmd.append("--force")
    return cmd


def _profile_root(k: str, run_label: str) -> Path:
    return Path(f"outputs/pipeline_runs/a40_ab_ladder_k{k}_profile50_{run_label}")


def _production_root(k: str, run_label: str) -> Path:
    return Path(f"outputs/pipeline_runs/a40_ab_ladder_k{k}_production_{run_label}")


def _profile_group_from_variant(variant_label: str) -> str:
    if variant_label.endswith("_profile50"):
        return f"{variant_label[:-len('_profile50')]}_auto"
    return variant_label.replace("_profile50_", "_auto_")


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _write_profile_calibration_selection(profile_root: Path) -> Path:
    analysis_root = _abs(profile_root) / "analysis"
    result_rows = []
    for path in sorted(_abs(profile_root).glob("**/probe_result.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        result_rows.append(payload)
    selections: list[dict[str, Any]] = []
    for row in result_rows:
        row_root = Path(str(row.get("row_root", "")))
        run_id = str(row.get("run_id", "")).strip()
        calibration_path = row_root / "runs" / run_id / "training_calibration.json"
        if not calibration_path.exists():
            continue
        try:
            calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        selected = calibration.get("selected_candidate")
        if not isinstance(selected, dict):
            continue
        gbs = int(selected.get("global_batch_size", row.get("global_batch_size", 0)) or 0)
        mbs = int(selected.get("micro_batch_size", row.get("micro_batch_size", 0)) or 0)
        group = _profile_group_from_variant(str(row.get("variant_label", "")))
        mfu = _float(selected.get("mean_mfu_pct_of_peak", row.get("mean_mfu_pct_of_peak", "")))
        max_reserved = _float(selected.get("max_reserved_gb", row.get("max_reserved_gb", "")))
        memory_risky = max_reserved > 43.0 if max_reserved > 0 else False
        selected_status = str(selected.get("status", "")).strip() or str(row.get("status", "")).strip()
        selections.append(
            {
                "decision": str(selected.get("selection_rationale", "training_calibration_selected")),
                "stage": SOURCE_STAGE,
                "family": row.get("family", ""),
                "scale_label": row.get("scale_label", ""),
                "batch_autotune_group": group,
                "batch_autotune_kind": "fixed_pairs",
                "num_experts": row.get("num_experts", ""),
                "num_gpus": row.get("num_gpus", ""),
                "target_mfu_pct": 35.0,
                "promotion_mfu_pct": 35.0,
                "max_reserved_gb_gate": 43.0,
                "throughput_tolerance_pct": 2.0,
                "selected_variant_label": f"{group}_gbs{gbs}_mbs{mbs}_batch",
                "selected_global_batch_size": gbs,
                "selected_micro_batch_size": mbs,
                "selected_gradient_accumulation": gbs // max(1, mbs),
                "selected_mfu_pct": mfu or "",
                "selected_median_tokens_per_second": selected.get("median_tokens_per_second", row.get("median_tokens_per_second", "")),
                "selected_median_step_ms": selected.get("median_step_ms", row.get("median_step_ms", "")),
                "selected_max_reserved_gb": max_reserved or "",
                "selected_status": selected_status,
                "selected_meets_target": str(mfu >= 35.0).lower(),
                "selected_meets_promotion": str(mfu >= 35.0).lower(),
                "selected_memory_risky": str(memory_risky).lower(),
                "next_action": "promote_for_validation" if selected_status == "ok" and not memory_risky else "fix_failed_batch_candidates",
                "oom_count": "",
                "failed_count": "",
            }
        )
    if not selections:
        raise SystemExit(f"No training-calibration selections found under profile root: {profile_root}")
    _write_csv(analysis_root / "batch_autotune_selection.csv", selections)
    lines = [
        "# Batch Autotune Selection From Profile50 Training Calibration",
        "",
        "| family | scale | group | selected GBS | selected MBS | MFU % | status |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in selections:
        lines.append(
            "| {family} | {scale} | {group} | {gbs} | {mbs} | {mfu} | {status} |".format(
                family=row["family"],
                scale=row["scale_label"],
                group=row["batch_autotune_group"],
                gbs=row["selected_global_batch_size"],
                mbs=row["selected_micro_batch_size"],
                mfu=row["selected_mfu_pct"],
                status=row["selected_status"],
            )
        )
    (analysis_root / "batch_autotune_selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return analysis_root / "batch_autotune_selection.csv"


def _preflight(*, config_path: Path, matrix_path: Path, max_gpus: int) -> None:
    errors: list[str] = []
    matrix = _load_yaml(matrix_path)
    pipeline_config = _load_pipeline_config(config_path)

    tokenizer_manifest = _abs(TOKENIZER_MANIFEST)
    if not tokenizer_manifest.exists():
        errors.append(f"missing tokenizer manifest: {tokenizer_manifest}")

    for k, profile_name in K_PROFILES.items():
        try:
            profile = _resolve_profile(pipeline_config, profile_name)
        except Exception as exc:
            errors.append(f"K{k} profile cannot be resolved: {profile_name}: {exc}")
            continue
        tokenization = profile.get("tokenization", {})
        output_dir = _abs(Path(str(tokenization.get("output_dir", "")))) if isinstance(tokenization, dict) else Path()
        manifest = output_dir / "megatron_data_manifest.json"
        if not manifest.exists():
            errors.append(f"K{k} missing Megatron data manifest: {manifest}")

    profile_rows = _build_rows(matrix, PROFILE_STAGE, max_gpus=max_gpus)
    source_rows = _build_rows(matrix, SOURCE_STAGE, max_gpus=max_gpus)
    if len(profile_rows) != 8:
        errors.append(f"{PROFILE_STAGE} must materialize 8 rows, got {len(profile_rows)}")
    if len(source_rows) != 72:
        errors.append(f"{SOURCE_STAGE} must materialize 72 calibration rows, got {len(source_rows)}")
    dense_profile = [row for row in profile_rows if row.family == "thesis_dense"]
    if {row.variant_label for row in dense_profile} != {"a_e1_dense_g1_profile50", "b_e1_dense_g2_profile50"}:
        errors.append("profile50 dense rows are not the expected A/B E1 dense controls")
    with tempfile.TemporaryDirectory() as tmp:
        for row in dense_profile:
            materialized, _profile_name, _row_root = _materialize_config(
                config_path=config_path,
                base_profile_name=K_PROFILES["001"],
                output_root=Path(tmp),
                matrix=matrix,
                row=row,
            )
            payload = json.loads(materialized.read_text(encoding="utf-8"))
            profile = next(iter(payload["profiles"].values()))
            overrides = "\n".join(str(item) for item in profile["training"].get("overrides", []))
            if "model.moe_" in overrides or "model.num_moe_experts" in overrides:
                errors.append(f"dense row still contains MoE overrides: {row.variant_label}")

    nsys_bin = str(matrix.get("stages", {}).get(PROFILE_STAGE, {}).get("launch", {}).get("nsys_bin", "")).strip()
    if nsys_bin and not Path(nsys_bin).exists() and shutil.which(nsys_bin) is None:
        errors.append(f"profile50 Nsight binary is missing: {nsys_bin}")

    if errors:
        raise SystemExit("A40 A/B ladder preflight failed:\n- " + "\n- ".join(errors))
    print("[PREFLIGHT_OK] A40 A/B ladder data, tokenizer, matrix rows, and dense controls are ready.")


def _run_profile50(args: argparse.Namespace) -> int:
    for k, profile in K_PROFILES.items():
        code = _run(
            _matrix_cmd(
                config=args.config,
                matrix=args.matrix,
                base_profile=profile,
                output_root=_profile_root(k, args.run_label),
                stage=PROFILE_STAGE,
                max_gpus=args.max_gpus,
                parallelism=args.profile_parallelism,
                dry_run=args.dry_run,
                force=args.force,
            ),
            dry_run=False,
        )
        if code != 0:
            return code
    return 0


def _submit_production(args: argparse.Namespace) -> int:
    for k, profile in K_PROFILES.items():
        profile_root = _profile_root(k, args.run_label)
        production_root = _production_root(k, args.run_label)
        selection_path = _abs(profile_root) / "analysis" / "batch_autotune_selection.csv"
        if not args.dry_run:
            selection_path = _write_profile_calibration_selection(profile_root)
            print(f"[SELECTION] K{k} {selection_path}")
        cmd = _matrix_cmd(
            config=args.config,
            matrix=args.matrix,
            base_profile=profile,
            output_root=profile_root,
            stage=SOURCE_STAGE,
            max_gpus=args.max_gpus,
            parallelism=args.production_parallelism,
            dry_run=args.dry_run,
            force=args.force,
        )
        cmd.extend(
            [
                "--promote-selected",
                "--promotion-stage",
                PRODUCTION_STAGE,
                "--promotion-output-root",
                str(production_root),
                "--promotion-label-suffix",
                "locked",
                "--submit-only",
            ]
        )
        if args.dry_run and not selection_path.exists():
            print(f"[DRY_RUN_SKIP] K{k} selection file does not exist yet: {selection_path}")
            code = _run(cmd, dry_run=True)
        else:
            code = _run(cmd, dry_run=False)
        if code != 0:
            return code
    return 0


def _collect(args: argparse.Namespace) -> int:
    roots: list[Path] = []
    for k in K_PROFILES:
        roots.append(_profile_root(k, args.run_label))
        roots.append(_production_root(k, args.run_label))
    for root in roots:
        if not _abs(root).exists() and not args.dry_run:
            print(f"[COLLECT_SKIP] missing root: {root}")
            continue
        cmd = _matrix_cmd(
            config=args.config,
            matrix=args.matrix,
            base_profile=K_PROFILES["001"],
            output_root=root,
            stage="aggregate",
            max_gpus=args.max_gpus,
            parallelism=1,
            dry_run=args.dry_run,
            force=False,
        )
        code = _run(cmd, dry_run=False)
        if code != 0:
            return code
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["preflight", "profile50", "submit-production", "collect", "all"], default="preflight")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--run-label", default=dt.datetime.now().strftime("%Y%m%d_%H%M"))
    parser.add_argument("--max-gpus", type=int, default=2)
    parser.add_argument("--profile-parallelism", type=int, default=2)
    parser.add_argument("--production-parallelism", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.config = _abs(args.config)
    args.matrix = _abs(args.matrix)

    if args.phase in {"preflight", "all", "profile50", "submit-production"}:
        _preflight(config_path=args.config, matrix_path=args.matrix, max_gpus=args.max_gpus)
    if args.phase in {"profile50", "all"}:
        code = _run_profile50(args)
        if code != 0:
            return code
    if args.phase in {"submit-production", "all"}:
        code = _submit_production(args)
        if code != 0:
            return code
    if args.phase in {"collect"}:
        return _collect(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
