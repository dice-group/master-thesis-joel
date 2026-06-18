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
SELECTABLE_CALIBRATION_STATUSES = {"ok", "selectable"}
K_PROFILES = {
    "001": "thesis_fw2_k001_a40_ladder_train",
    "016": "thesis_fw2_k016_a40_ladder_train",
    "050": "thesis_fw2_k050_a40_ladder_train",
    "200": "thesis_fw2_k200_a40_ladder_train",
}
EXPECTED_K_LANGUAGE_COUNTS = {"001": 1, "016": 16, "050": 50, "200": 200}
EXPECTED_K_PREFIX_COUNTS = {"001": 4, "016": 64, "050": 200, "200": 800}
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


def _row_key(row: Any) -> tuple[str, str, str]:
    if hasattr(row, "family"):
        return (str(row.family), str(row.scale_label), str(row.variant_label))
    return (
        str(row.get("family", "")),
        str(row.get("scale_label", "")),
        str(row.get("variant_label", "")),
    )


def _read_json_dict(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _profile_result_rows(profile_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(_abs(profile_root).glob("**/probe_result.json")):
        payload = _read_json_dict(path)
        if not payload:
            continue
        payload["_probe_result_path"] = str(path)
        rows.append(payload)
    return rows


def _has_valid_nsys_evidence(row: dict[str, Any]) -> bool:
    if str(row.get("nsys_status", "")).strip() != "ok":
        return False
    row_root_raw = str(row.get("row_root", "")).strip()
    if not row_root_raw:
        return False
    row_root = Path(row_root_raw)
    if not row_root.is_absolute():
        row_root = _abs(row_root)
    report_raw = str(row.get("nsys_report_path", "")).strip()
    if not report_raw:
        return False
    report_path = Path(report_raw)
    if not report_path.exists():
        return False
    summary_raw = str(row.get("nsys_summary_dir", "")).strip()
    summary_roots: list[Path] = []
    if summary_raw:
        summary_roots.append(Path(summary_raw))
    summary_roots.extend([row_root / "analysis" / "nsys", row_root / "nsys"])
    for summary_root in summary_roots:
        phase_summary = summary_root / "phase_summary.json"
        phase_payload = _read_json_dict(phase_summary)
        phases = phase_payload.get("phases", [])
        if isinstance(phases, list) and phases:
            return True
    return False


def _has_nsys_artifact(row: dict[str, Any]) -> bool:
    """Backward-compatible loose file check used by older tests and diagnostics."""
    row_root_raw = str(row.get("row_root", "")).strip()
    if not row_root_raw:
        return False
    row_root = Path(row_root_raw)
    if not row_root.is_absolute():
        row_root = _abs(row_root)
    for nsys_root in (row_root / "nsys", row_root / "analysis" / "nsys"):
        if not nsys_root.exists():
            continue
        for pattern in ("**/*.nsys-rep", "**/*.qdrep", "**/*.sqlite", "**/*.csv", "**/*.log"):
            if any(nsys_root.glob(pattern)):
                return True
    return False


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _write_profile_calibration_selection(
    profile_root: Path,
    *,
    expected_rows: list[Any] | None = None,
    strict: bool = False,
) -> Path:
    analysis_root = _abs(profile_root) / "analysis"
    result_rows = _profile_result_rows(profile_root)
    expected_by_key = {_row_key(row): row for row in (expected_rows or [])}
    result_by_key = {_row_key(row): row for row in result_rows}
    errors: list[str] = []
    if strict and expected_by_key:
        missing = sorted(set(expected_by_key) - set(result_by_key))
        extra = sorted(set(result_by_key) - set(expected_by_key))
        if missing:
            errors.append("missing profile result rows: " + ", ".join("/".join(key) for key in missing))
        if extra:
            errors.append("unexpected profile result rows: " + ", ".join("/".join(key) for key in extra))

    selections: list[dict[str, Any]] = []
    for row in result_rows:
        key = _row_key(row)
        expected = expected_by_key.get(key)
        if strict and expected_by_key and expected is None:
            continue
        row_status = str(row.get("status", "")).strip()
        if strict and row_status != "ok":
            errors.append(f"{'/'.join(key)} profile status is {row_status!r}, expected 'ok'")
        row_root = Path(str(row.get("row_root", "")))
        run_id = str(row.get("run_id", "")).strip()
        calibration_path = row_root / "runs" / run_id / "training_calibration.json"
        if not calibration_path.exists():
            if strict:
                errors.append(f"{'/'.join(key)} missing training calibration: {calibration_path}")
            continue
        calibration = _read_json_dict(calibration_path)
        if not calibration:
            if strict:
                errors.append(f"{'/'.join(key)} invalid training calibration JSON: {calibration_path}")
            continue
        selected = calibration.get("selected_candidate")
        if not isinstance(selected, dict):
            if strict:
                errors.append(f"{'/'.join(key)} training calibration has no selected_candidate: {calibration_path}")
            continue
        gbs = int(selected.get("global_batch_size", row.get("global_batch_size", 0)) or 0)
        mbs = int(selected.get("micro_batch_size", row.get("micro_batch_size", 0)) or 0)
        dp = int(row.get("dp", row.get("data_parallel", getattr(expected, "data_parallel", 1) if expected is not None else 1)) or 1)
        group = _profile_group_from_variant(str(row.get("variant_label", "")))
        mfu = _float(selected.get("mean_mfu_pct_of_peak", row.get("mean_mfu_pct_of_peak", "")))
        max_reserved = _float(selected.get("max_reserved_gb", row.get("max_reserved_gb", "")))
        memory_risky = max_reserved > 43.0 if max_reserved > 0 else False
        selected_status = str(selected.get("status", "")).strip() or str(row.get("status", "")).strip()
        if strict and selected_status not in SELECTABLE_CALIBRATION_STATUSES:
            errors.append(
                f"{'/'.join(key)} selected candidate status is {selected_status!r}, "
                f"expected one of {sorted(SELECTABLE_CALIBRATION_STATUSES)}"
            )
        if strict and (gbs <= 0 or mbs <= 0 or gbs % max(1, mbs * dp) != 0):
            errors.append(f"{'/'.join(key)} selected batch is invalid for DP: gbs={gbs}, mbs={mbs}, dp={dp}")
        if strict and expected is not None and getattr(expected, "nsys_profile", False) and not _has_valid_nsys_evidence(row):
            errors.append(f"{'/'.join(key)} missing valid Nsight profiler evidence")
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
                "selected_gradient_accumulation": gbs // max(1, mbs * dp),
                "selected_mfu_pct": mfu or "",
                "selected_median_tokens_per_second": selected.get("median_tokens_per_second", row.get("median_tokens_per_second", "")),
                "selected_median_step_ms": selected.get("median_step_ms", row.get("median_step_ms", "")),
                "selected_max_reserved_gb": max_reserved or "",
                "selected_status": selected_status,
                "selected_meets_target": str(mfu >= 35.0).lower(),
                "selected_meets_promotion": str(mfu >= 35.0).lower(),
                "selected_memory_risky": str(memory_risky).lower(),
                "next_action": (
                    "promote_for_validation"
                    if selected_status in SELECTABLE_CALIBRATION_STATUSES and not memory_risky
                    else "fix_failed_batch_candidates"
                ),
                "oom_count": "",
                "failed_count": "",
            }
        )
    if strict and expected_by_key and len(selections) != len(expected_by_key):
        errors.append(f"expected {len(expected_by_key)} selections, found {len(selections)}")
    if errors:
        raise SystemExit(f"Profile50 verification failed for {profile_root}:\n- " + "\n- ".join(errors))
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
    else:
        tokenizer_payload = _read_json_dict(tokenizer_manifest)
        tokenizers = tokenizer_payload.get("tokenizers", {})
        if not isinstance(tokenizers, dict) or "thesis_fw2_k200_64k" not in tokenizers:
            errors.append(f"tokenizer manifest does not define thesis_fw2_k200_64k: {tokenizer_manifest}")
        else:
            tokenizer_entry = tokenizers.get("thesis_fw2_k200_64k", {})
            tokenizer_model_raw = str(tokenizer_entry.get("path", tokenizer_entry.get("base_model", ""))).strip()
            if not tokenizer_model_raw:
                errors.append(f"tokenizer manifest has no tokenizer model path: {tokenizer_manifest}")
            else:
                tokenizer_model = Path(tokenizer_model_raw)
                if not tokenizer_model.is_absolute():
                    tokenizer_model = _abs(tokenizer_model)
                if not tokenizer_model.exists():
                    errors.append(f"missing tokenizer model: {tokenizer_model}")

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
            continue
        manifest_payload = _read_json_dict(manifest)
        prefixes = manifest_payload.get("prefixes", [])
        if not isinstance(prefixes, list) or not prefixes:
            errors.append(f"K{k} Megatron data manifest has no prefixes: {manifest}")
            continue
        languages = manifest_payload.get("languages", [])
        expected_languages = EXPECTED_K_LANGUAGE_COUNTS.get(k)
        expected_prefixes = EXPECTED_K_PREFIX_COUNTS.get(k)
        if expected_languages is not None and (not isinstance(languages, list) or len(languages) != expected_languages):
            errors.append(f"K{k} expected {expected_languages} languages, got {len(languages) if isinstance(languages, list) else 'invalid'}: {manifest}")
        if expected_prefixes is not None and len(prefixes) != expected_prefixes:
            errors.append(f"K{k} expected {expected_prefixes} Megatron prefixes, got {len(prefixes)}: {manifest}")
        missing_prefix_artifacts: list[str] = []
        for prefix_raw in prefixes:
            prefix = Path(str(prefix_raw))
            for suffix in (".bin", ".idx"):
                artifact = Path(str(prefix) + suffix)
                if not artifact.exists():
                    missing_prefix_artifacts.append(str(artifact))
                    break
        if missing_prefix_artifacts:
            preview = ", ".join(missing_prefix_artifacts[:5])
            more = "" if len(missing_prefix_artifacts) <= 5 else f" (+{len(missing_prefix_artifacts) - 5} more)"
            errors.append(f"K{k} missing Megatron bin/idx artifacts: {preview}{more}")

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


def _profile_verification_rows(matrix: dict[str, Any], *, max_gpus: int) -> list[Any]:
    rows = _build_rows(matrix, PROFILE_STAGE, max_gpus=max_gpus)
    if len(rows) != 8:
        raise SystemExit(f"{PROFILE_STAGE} must materialize 8 profile rows, got {len(rows)}")
    return rows


def _verify_profile50(args: argparse.Namespace, *, matrix: dict[str, Any]) -> list[dict[str, Any]]:
    expected_rows = _profile_verification_rows(matrix, max_gpus=args.max_gpus)
    summaries: list[dict[str, Any]] = []
    errors: list[str] = []
    for k in K_PROFILES:
        profile_root = _profile_root(k, args.run_label)
        try:
            selection_path = _write_profile_calibration_selection(
                profile_root,
                expected_rows=expected_rows,
                strict=True,
            )
        except SystemExit as exc:
            errors.append(f"K{k}: {exc}")
            continue
        selections = []
        with selection_path.open("r", encoding="utf-8", newline="") as handle:
            selections = list(csv.DictReader(handle))
        summaries.append(
            {
                "k": k,
                "profile_root": str(_abs(profile_root)),
                "selection_path": str(selection_path),
                "expected_rows": len(expected_rows),
                "selection_rows": len(selections),
                "status": "ok",
            }
        )
    if errors:
        raise SystemExit("A40 profile50 verification failed:\n- " + "\n- ".join(errors))
    return summaries


def _materialized_profile(config_path: Path) -> dict[str, Any]:
    payload = _read_json_dict(config_path)
    if not payload:
        return {}
    profiles = payload.get("profiles", {})
    if not isinstance(profiles, dict) or not profiles:
        return {}
    first = next(iter(profiles.values()))
    return first if isinstance(first, dict) else {}


def _verify_production(args: argparse.Namespace, *, matrix: dict[str, Any]) -> list[dict[str, Any]]:
    allowed_status = {"submitted"}
    expected_keys = {
        (row.family, row.scale_label, str(row.num_experts), str(row.num_gpus))
        for row in _profile_verification_rows(matrix, max_gpus=args.max_gpus)
    }
    summaries: list[dict[str, Any]] = []
    errors: list[str] = []
    total_rows = 0
    for k in K_PROFILES:
        production_root = _abs(_production_root(k, args.run_label))
        manifest_path = production_root / "analysis" / f"{PRODUCTION_STAGE}_selected_production_runs.json"
        manifest = _read_json_dict(manifest_path)
        runs = manifest.get("runs", [])
        if not isinstance(runs, list):
            errors.append(f"K{k} production manifest has no runs list: {manifest_path}")
            continue
        if len(runs) != 8:
            errors.append(f"K{k} production manifest must contain 8 locked rows, got {len(runs)}: {manifest_path}")
        seen: set[tuple[str, str, str, str]] = set()
        for row in runs:
            if not isinstance(row, dict):
                errors.append(f"K{k} production manifest contains a non-object run row: {manifest_path}")
                continue
            total_rows += 1
            key = (
                str(row.get("family", "")),
                str(row.get("scale_label", "")),
                str(row.get("num_experts", "")),
                str(row.get("num_gpus", "")),
            )
            if key in seen:
                errors.append(f"K{k} duplicate production row key: {'/'.join(key)}")
            seen.add(key)
            if key not in expected_keys:
                errors.append(f"K{k} unexpected production row key: {'/'.join(key)}")
            status = str(row.get("status", "")).strip()
            if status not in allowed_status:
                errors.append(f"K{k} {row.get('run_id', '')} production status is {status!r}, expected one of {sorted(allowed_status)}")
            config_path = Path(str(row.get("config_path", "")))
            if not config_path.exists():
                errors.append(f"K{k} {row.get('run_id', '')} missing materialized config: {config_path}")
                continue
            profile = _materialized_profile(config_path)
            if not profile:
                errors.append(f"K{k} {row.get('run_id', '')} materialized config has no profile: {config_path}")
                continue
            training = profile.get("training", {})
            train_cfg = training.get("train", {}) if isinstance(training, dict) else {}
            gbs = int(row.get("global_batch_size", train_cfg.get("global_batch_size", 0)) or 0)
            mbs = int(row.get("micro_batch_size", train_cfg.get("micro_batch_size", 0)) or 0)
            num_gpus = int(row.get("num_gpus", 1) or 1)
            if gbs <= 0 or mbs <= 0 or gbs % max(1, mbs * num_gpus) != 0:
                errors.append(f"K{k} {row.get('run_id', '')} invalid locked batch: gbs={gbs}, mbs={mbs}, dp~gpus={num_gpus}")
            cooldown = profile.get("cooldown_readout", {})
            if not isinstance(cooldown, dict) or not cooldown.get("enabled"):
                errors.append(f"K{k} {row.get('run_id', '')} missing enabled cooldown_readout config: {config_path}")
            else:
                horizons = cooldown.get("horizons_tokens_by_scale", {})
                if not isinstance(horizons, dict) or not horizons.get(row.get("scale_label", "")):
                    errors.append(f"K{k} {row.get('run_id', '')} cooldown_readout missing horizons for {row.get('scale_label', '')}")
                if not cooldown.get("strict", True):
                    errors.append(f"K{k} {row.get('run_id', '')} cooldown_readout.strict must stay enabled")
            for section in ("checkpoint_conversion", "final_loss"):
                section_cfg = profile.get(section, {})
                if not isinstance(section_cfg, dict) or not section_cfg.get("enabled"):
                    errors.append(f"K{k} {row.get('run_id', '')} missing enabled {section} config: {config_path}")
        missing_keys = sorted(expected_keys - seen)
        if missing_keys:
            errors.append("K{k} missing expected production rows: {rows}".format(k=k, rows=", ".join("/".join(key) for key in missing_keys)))
        summaries.append(
            {
                "k": k,
                "production_root": str(production_root),
                "manifest_path": str(manifest_path),
                "expected_rows": 8,
                "production_rows": len(runs),
                "status": "ok" if len(runs) == 8 else "incomplete",
            }
        )
    if total_rows != 32:
        errors.append(f"production verification expected 32 total locked rows, found {total_rows}")
    if errors:
        raise SystemExit("A40 production verification failed:\n- " + "\n- ".join(errors))
    return summaries


def _write_verification_report(*, run_label: str, scope: str, rows: list[dict[str, Any]]) -> Path:
    report_root = _abs(Path("outputs/pipeline_runs"))
    report_root.mkdir(parents=True, exist_ok=True)
    report_json = report_root / f"a40_ab_ladder_verify_{run_label}_{scope}.json"
    payload = {
        "schema_version": 1,
        "run_label": run_label,
        "scope": scope,
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "rows": rows,
    }
    report_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        f"# A40 A/B Ladder Verification: {run_label}",
        "",
        f"- scope: {scope}",
        f"- rows: {len(rows)}",
        "",
        "| K | status | profile rows | production rows | path |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| {k} | {status} | {profile_rows} | {production_rows} | {path} |".format(
                k=row.get("k", ""),
                status=row.get("status", ""),
                profile_rows=row.get("selection_rows", ""),
                production_rows=row.get("production_rows", ""),
                path=row.get("selection_path", row.get("manifest_path", "")),
            )
        )
    report_md = report_json.with_suffix(".md")
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[VERIFY_REPORT] {report_json}")
    return report_json


def _verify(args: argparse.Namespace) -> int:
    rows: list[dict[str, Any]] = []
    if args.verify_scope in {"preflight", "all"}:
        _preflight(config_path=args.config, matrix_path=args.matrix, max_gpus=args.max_gpus)
    matrix = _load_yaml(args.matrix)
    if args.verify_scope in {"profile50", "all"}:
        rows.extend(_verify_profile50(args, matrix=matrix))
    if args.verify_scope in {"production", "all"}:
        rows.extend(_verify_production(args, matrix=matrix))
    _write_verification_report(run_label=args.run_label, scope=args.verify_scope, rows=rows)
    print(f"[VERIFY_OK] scope={args.verify_scope} run_label={args.run_label}")
    return 0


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
    matrix = _load_yaml(args.matrix)
    expected_rows = _profile_verification_rows(matrix, max_gpus=args.max_gpus)
    for k, profile in K_PROFILES.items():
        profile_root = _profile_root(k, args.run_label)
        production_root = _production_root(k, args.run_label)
        selection_path = _abs(profile_root) / "analysis" / "batch_autotune_selection.csv"
        if not args.dry_run:
            selection_path = _write_profile_calibration_selection(
                profile_root,
                expected_rows=expected_rows,
                strict=True,
            )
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
    parser.add_argument("--phase", choices=["preflight", "profile50", "submit-production", "collect", "verify", "all"], default="preflight")
    parser.add_argument("--verify-scope", choices=["preflight", "profile50", "production", "all"], default="all")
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
    if args.phase == "verify":
        return _verify(args)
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
