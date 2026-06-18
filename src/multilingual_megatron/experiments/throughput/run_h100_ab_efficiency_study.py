#!/usr/bin/env python3
"""Orchestrate the H100 single-GPU A/B MoE efficiency study."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from multilingual_megatron.pipeline.runtime import _load_pipeline_config, _resolve_profile
from multilingual_megatron.repo import find_repo_root


REPO_ROOT = find_repo_root(Path(__file__))
CONFIG_PATH = Path("configs/pipeline")
MATRIX_PATH = Path("configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml")
DATA_PROFILE = "h100_thesis_fw2_k200_32b_sp64k_data"
TRAIN_PROFILE = "h100_thesis_fw2_k200_32b_sp64k_train_base"
TOKENIZER_ID = "thesis_fw2_k200_64k"
NSYS_STAGE = "h100_k200_ab_single_gpu_moe_nsys_autoselect"
CLEAN_STAGE = "h100_k200_ab_single_gpu_moe_clean_winners"
DEFAULT_OUTPUT_ROOT = Path("outputs/pipeline_runs/h100_k200_ab_single_gpu_moe_efficiency")


@dataclass(frozen=True)
class DataArtifacts:
    output_root: Path
    sampled_dir: Path
    tokenizers_dir: Path
    tokenized_dir: Path
    tokenizer_manifest: Path
    tokenized_index: Path
    data_manifest: Path
    tokenizer_model: Path
    trusted_profile: bool
    source: str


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


def _run(cmd: list[str], *, dry_run: bool = False) -> int:
    print("[CMD]", " ".join(cmd), flush=True)
    if dry_run:
        return 0
    return subprocess.run(cmd, cwd=REPO_ROOT, check=False).returncode


def _profile_artifacts(config_path: Path, profile_name: str) -> DataArtifacts:
    config = _load_pipeline_config(_abs(config_path))
    profile = _resolve_profile(config, profile_name)
    output_root = _abs(Path(str(profile.get("output_root", ""))))
    sample_cfg = profile.get("sample", {}) if isinstance(profile.get("sample", {}), dict) else {}
    tokenizer_cfg = profile.get("tokenizer_training", {}) if isinstance(profile.get("tokenizer_training", {}), dict) else {}
    tokenization_cfg = profile.get("tokenization", {}) if isinstance(profile.get("tokenization", {}), dict) else {}
    sampled_dir = _abs(Path(str(sample_cfg.get("output_dir", output_root / "sampled"))))
    tokenizers_dir = _abs(Path(str(tokenizer_cfg.get("output_dir", output_root / "tokenizers"))))
    tokenized_dir = _abs(Path(str(tokenization_cfg.get("output_dir", output_root / "tokenized_megatron"))))
    tokenized_index = tokenized_dir / "tokenized_manifests.json"
    data_manifest = tokenized_dir / TOKENIZER_ID / "megatron_data_manifest.json"
    index = _read_json(tokenized_index)
    entry = index.get("tokenizers", {}).get(TOKENIZER_ID) if isinstance(index.get("tokenizers"), dict) else None
    if isinstance(entry, dict) and str(entry.get("data_manifest", "")).strip():
        data_manifest = _abs(Path(str(entry["data_manifest"])))
    tokenizer_model = tokenizers_dir / TOKENIZER_ID / "tokenizer.model"
    return DataArtifacts(
        output_root=output_root,
        sampled_dir=sampled_dir,
        tokenizers_dir=tokenizers_dir,
        tokenized_dir=tokenized_dir,
        tokenizer_manifest=tokenizers_dir / "tokenizer_manifest.json",
        tokenized_index=tokenized_index,
        data_manifest=data_manifest,
        tokenizer_model=tokenizer_model,
        trusted_profile=profile_name == DATA_PROFILE,
        source=f"profile:{profile_name}",
    )


def _external_artifacts(root: Path) -> DataArtifacts:
    root = _abs(root)
    tokenizers_dir = root / "tokenizers"
    tokenized_dir = root / "tokenized_megatron"
    sampled_dir = root / "sampled"
    tokenized_index = tokenized_dir / "tokenized_manifests.json"
    data_manifest = tokenized_dir / TOKENIZER_ID / "megatron_data_manifest.json"
    index = _read_json(tokenized_index)
    entry = index.get("tokenizers", {}).get(TOKENIZER_ID) if isinstance(index.get("tokenizers"), dict) else None
    if isinstance(entry, dict) and str(entry.get("data_manifest", "")).strip():
        data_manifest = _abs(Path(str(entry["data_manifest"])))
    if not data_manifest.exists():
        aggregate = tokenized_dir / "megatron_data_manifest.json"
        if aggregate.exists():
            data_manifest = aggregate
    return DataArtifacts(
        output_root=root,
        sampled_dir=sampled_dir,
        tokenizers_dir=tokenizers_dir,
        tokenized_dir=tokenized_dir,
        tokenizer_manifest=tokenizers_dir / "tokenizer_manifest.json",
        tokenized_index=tokenized_index,
        data_manifest=data_manifest,
        tokenizer_model=tokenizers_dir / TOKENIZER_ID / "tokenizer.model",
        trusted_profile=False,
        source=f"root:{root}",
    )


def _stage_artifacts(matrix_path: Path, stage: str) -> DataArtifacts | None:
    matrix = yaml.safe_load(_abs(matrix_path).read_text(encoding="utf-8")) or {}
    stage_cfg = matrix.get("stages", {}).get(stage, {})
    if not isinstance(stage_cfg, dict):
        return None
    manifest_value = str(stage_cfg.get("data_manifest", stage_cfg.get("megatron_data_manifest", ""))).strip()
    if not manifest_value:
        return None
    data_manifest = _abs(Path(manifest_value))
    manifest = _read_json(data_manifest)
    tokenizer_model_raw = str(manifest.get("tokenizer_model", "")).strip()
    tokenizer_model = Path(tokenizer_model_raw).expanduser() if tokenizer_model_raw else REPO_ROOT / "__missing_tokenizer_model__"
    if tokenizer_model_raw and not tokenizer_model.is_absolute():
        tokenizer_model = _abs(tokenizer_model)
    output_root = data_manifest.parent
    return DataArtifacts(
        output_root=output_root,
        sampled_dir=REPO_ROOT / "__external_sampled_unknown__",
        tokenizers_dir=tokenizer_model.parent.parent if tokenizer_model.name == "tokenizer.model" else tokenizer_model.parent,
        tokenized_dir=data_manifest.parent,
        tokenizer_manifest=tokenizer_model.parent.parent / "tokenizer_manifest.json",
        tokenized_index=data_manifest.parent / "tokenized_manifests.json",
        data_manifest=data_manifest,
        tokenizer_model=tokenizer_model,
        trusted_profile=False,
        source=f"stage:{stage}",
    )


def _prefix_exists(prefix: str) -> bool:
    prefix_path = Path(prefix)
    if prefix_path.with_suffix(".bin").exists() and prefix_path.with_suffix(".idx").exists():
        return True
    if Path(prefix + ".bin").exists() and Path(prefix + ".idx").exists():
        return True
    return bool(list(prefix_path.parent.glob(prefix_path.name + "*.bin"))) and bool(
        list(prefix_path.parent.glob(prefix_path.name + "*.idx"))
    )


def data_artifacts_match(artifacts: DataArtifacts) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    tokenizer_manifest = _read_json(artifacts.tokenizer_manifest)
    tokenizer_entry = tokenizer_manifest.get("tokenizers", {}).get(TOKENIZER_ID)
    if not isinstance(tokenizer_entry, dict):
        tokenizer_entry = {}
    result = _read_json(Path(str(tokenizer_entry.get("result_path", "")))) if tokenizer_entry else {}
    tokenization_index = _read_json(artifacts.tokenized_index)
    tokenized_entry = tokenization_index.get("tokenizers", {}).get(TOKENIZER_ID)
    data_manifest = _read_json(artifacts.data_manifest)
    sample_report = _read_json(artifacts.sampled_dir / "sampling_report.json")

    tokenizer_model = Path(str(tokenizer_entry.get("path", data_manifest.get("tokenizer_model", artifacts.tokenizer_model))))
    if not tokenizer_model.exists():
        reasons.append(f"missing tokenizer model {tokenizer_model}")
    if artifacts.data_manifest.exists() is False:
        reasons.append(f"missing Megatron data manifest {artifacts.data_manifest}")

    tokenizer_type = str(tokenizer_entry.get("tokenizer_type", result.get("tokenizer_type", data_manifest.get("tokenizer_type", ""))))
    if tokenizer_type != "SentencePieceTokenizer":
        reasons.append("tokenizer type mismatch")
    if tokenizer_entry or result:
        checks = {
            "tokenizer mode": str(tokenizer_entry.get("mode", result.get("mode", ""))) == "train_unigram",
            "normalizer": str(tokenizer_entry.get("normalizer", result.get("normalizer", ""))) == "nfkc",
            "pre_tokenizer": str(tokenizer_entry.get("pre_tokenizer", result.get("pre_tokenizer", ""))) == "metaspace",
            "requested vocab": int(tokenizer_entry.get("requested_vocab_size", result.get("requested_vocab_size", 0)) or 0) == 64_000,
            "model vocab": int(tokenizer_entry.get("vocab_size", result.get("vocab_size", tokenizer_entry.get("actual_vocab_size", 0))) or 0) == 64_000,
        }
        for label, ok in checks.items():
            if not ok:
                reasons.append(f"{label} mismatch")
        fraction = float(tokenizer_entry.get("max_sample_fraction", result.get("max_sample_fraction", 0)) or 0)
        if fraction <= 0:
            reasons.append("tokenizer fraction missing")

    source_count = int(
        tokenizer_entry.get(
            "source_file_count",
            len(tokenizer_entry.get("source_files", result.get("source_files", []))),
        )
        or 0
    )
    if (tokenizer_entry or result) and source_count < 200:
        reasons.append(f"tokenizer source_file_count < 200 ({source_count})")
    language_count = int(sample_report.get("num_languages", len(sample_report.get("languages", []))) or 0)
    if language_count and language_count != 200:
        reasons.append(f"sample language count mismatch ({language_count})")
    if isinstance(tokenized_entry, dict):
        if str(tokenized_entry.get("tokenizer_type", "")) != "SentencePieceTokenizer":
            reasons.append("tokenized index tokenizer_type mismatch")
        if int(tokenized_entry.get("vocab_size", 0) or 0) != 64_000:
            reasons.append("tokenized index vocab_size mismatch")
    manifest_langs = data_manifest.get("documents_per_language", {})
    if isinstance(manifest_langs, dict) and len(manifest_langs) < 200:
        reasons.append(f"data manifest has fewer than 200 languages ({len(manifest_langs)})")
    prefixes = data_manifest.get("prefixes", [])
    if not isinstance(prefixes, list) or not prefixes:
        reasons.append("data manifest has no prefixes")
    else:
        missing_prefixes = [str(prefix) for prefix in prefixes if not _prefix_exists(str(prefix))]
        if missing_prefixes:
            reasons.append(f"missing Megatron prefix files ({len(missing_prefixes)} missing; first={missing_prefixes[0]})")
    return not reasons, reasons


def _find_ready_data(args: argparse.Namespace) -> tuple[DataArtifacts | None, list[str]]:
    checked: list[str] = []
    candidates = []
    stage_artifacts = _stage_artifacts(args.matrix, args.nsys_stage)
    if stage_artifacts is not None:
        candidates.append(stage_artifacts)
    candidates.append(_profile_artifacts(args.config, args.data_profile))
    candidates.extend(_external_artifacts(Path(root)) for root in getattr(args, "prepared_data_root", []))
    for artifacts in candidates:
        ok, reasons = data_artifacts_match(artifacts)
        if ok:
            return artifacts, []
        checked.append(f"{artifacts.output_root}: " + "; ".join(reasons))
    return None, checked


def _prepare_data(args: argparse.Namespace) -> int:
    artifacts, reasons = _find_ready_data(args)
    if artifacts is not None:
        print(f"[OK] reusable K200 data artifacts ready: source={artifacts.source} manifest={artifacts.data_manifest}")
        return 0
    print("[INFO] data artifacts not ready for exact reuse:")
    for reason in reasons:
        print(f"  - {reason}")
    cmd = [
        sys.executable,
        "-m",
        "multilingual_megatron.pipeline",
        "--config",
        str(args.config),
        "--profile",
        args.data_profile,
        "--start-at",
        "sample",
        "--stop-after",
        "summary",
        "--submit-chain",
    ]
    if args.dry_run:
        cmd.append("--dry-run")
    return _run(cmd, dry_run=False)


def _matrix_with_data_override(args: argparse.Namespace, artifacts: DataArtifacts | None, stage: str) -> Path:
    if artifacts is None or artifacts.trusted_profile:
        return args.matrix
    matrix_path = _abs(args.matrix)
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8")) or {}
    stage_cfg = matrix["stages"][stage]
    stage_cfg["data_manifest"] = str(artifacts.data_manifest)
    tokenizer_map = stage_cfg.setdefault("tokenizer_id_by_family", {})
    tokenizer_map["thesis_switch_moe"] = TOKENIZER_ID
    out = _abs(args.output_root) / "analysis" / f"{stage}_prepared_data_override.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(matrix, sort_keys=False), encoding="utf-8")
    return out


def _matrix_cmd(args: argparse.Namespace, *, stage: str, matrix: Path | None = None, collect_only: bool = False) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix",
        "--config",
        str(args.config),
        "--base-profile",
        args.train_profile,
        "--matrix",
        str(matrix or args.matrix),
        "--output-root",
        str(args.output_root),
        "--stage",
        stage,
        "--max-gpus",
        "1",
    ]
    if args.dry_run:
        cmd.append("--dry-run")
    if args.force:
        cmd.append("--force")
    if args.submit_only:
        cmd.append("--submit-only")
    if collect_only:
        cmd.append("--collect-only")
    return cmd


def _require_data_ready(args: argparse.Namespace) -> int:
    artifacts, reasons = _find_ready_data(args)
    if artifacts is not None:
        return 0
    print("[ERROR] reusable K200 64k Megatron data artifacts are not ready.")
    for reason in reasons:
        print(f"  - {reason}")
    print("Run phase prepare-data first.")
    return 2


def _submit_nsys(args: argparse.Namespace) -> int:
    artifacts, reasons = _find_ready_data(args)
    if artifacts is None and not args.dry_run:
        print("[ERROR] reusable K200 64k Megatron data artifacts are not ready.")
        for reason in reasons:
            print(f"  - {reason}")
        print("Run phase prepare-data first.")
        return 2
    matrix = _matrix_with_data_override(args, artifacts, args.nsys_stage)
    return _run(_matrix_cmd(args, stage=args.nsys_stage, matrix=matrix), dry_run=False)


def _export_nsys_stats(output_root: Path) -> None:
    nsys = shutil.which("nsys")
    if not nsys:
        print("[WARN] nsys not found; skipping Nsight stats export")
        return
    reps = sorted(output_root.glob(f"{NSYS_STAGE}/**/nsys/*.nsys-rep"))
    stats_root = output_root / "analysis" / "nsys_stats"
    for rep in reps:
        row_id = "_".join(rep.relative_to(output_root).parts[:-2])
        row_out = stats_root / row_id
        row_out.mkdir(parents=True, exist_ok=True)
        for report in ("cuda_gpu_kern_sum", "cuda_gpu_mem_time_sum", "cuda_api_sum", "nvtx_sum", "osrt_sum"):
            cmd = [nsys, "stats", "--report", report, "--format", "csv", "--output", str(row_out / report), str(rep)]
            subprocess.run(cmd, cwd=REPO_ROOT, check=False)


def _collect_nsys(args: argparse.Namespace) -> int:
    code = _run(_matrix_cmd(args, stage=args.nsys_stage, collect_only=True), dry_run=False)
    if code == 0 and not args.dry_run:
        _export_nsys_stats(_abs(args.output_root))
    return code


def _selection_rows(output_root: Path) -> list[dict[str, str]]:
    path = output_root / "analysis" / "batch_autotune_selection.csv"
    if not path.exists():
        raise SystemExit(f"Missing batch autotune selection: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _clean_overrides(base_overrides: list[Any]) -> list[str]:
    blocked = {
        "profiling.use_nsys_profiler",
        "profiling.profile_step_start",
        "profiling.profile_step_end",
        "profiling.use_pytorch_profiler",
    }
    out: list[str] = []
    for item in base_overrides:
        raw = str(item)
        key = raw.split("=", 1)[0].strip()
        if key not in blocked:
            out.append(raw)
    out.extend(["profiling.use_nsys_profiler=false", "profiling.use_pytorch_profiler=false"])
    return out


def write_clean_winner_matrix(args: argparse.Namespace) -> Path:
    matrix_path = _abs(args.matrix)
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8")) or {}
    source_stage = matrix["stages"][args.nsys_stage]
    rows = _selection_rows(_abs(args.output_root))
    variants: list[dict[str, Any]] = []
    for row in rows:
        if row.get("selected_status") != "ok":
            continue
        if str(row.get("num_gpus", "")) != "1":
            raise SystemExit(f"Clean winner expected single-GPU row, got num_gpus={row.get('num_gpus')}")
        mbs = int(float(row["selected_micro_batch_size"]))
        gbs = int(float(row["selected_global_batch_size"]))
        experts = int(float(row["num_experts"]))
        scale = row["scale_label"]
        label = str(row["selected_variant_label"]).replace("_batch", "_clean")
        variants.append(
            {
                "label": label,
                "family": "thesis_switch_moe",
                "scale": scale,
                "gpus": [1],
                "global_batch_size": gbs,
                "micro_batch_size": mbs,
                "overrides": [
                    f"model.num_moe_experts={experts}",
                    "model.moe_token_dispatcher_type=allgather",
                ],
                "parallelism": {"tp": 1, "pp": 1, "cp": 1, "ep": 1, "etp": 1},
            }
        )
    if not variants:
        raise SystemExit("No successful selected winners to clean-confirm")

    clean_stage = {
        key: value
        for key, value in source_stage.items()
        if key not in {"batch_autotune", "variants", "launch"}
    }
    clean_stage["train_iters"] = 240
    clean_stage["warmup_iters"] = 48
    clean_stage["log_interval"] = 4
    clean_stage["eval_interval"] = 240
    clean_stage["eval_iters"] = 0
    clean_stage["launch"] = {"nsys_profile": False}
    clean_stage["overrides"] = _clean_overrides(list(source_stage.get("overrides", [])))
    clean_stage["variants"] = variants
    clean_stage["variant_ordered"] = True
    clean_matrix = {
        key: value
        for key, value in matrix.items()
        if key != "stages"
    }
    clean_matrix["stages"] = {CLEAN_STAGE: clean_stage}
    path = _abs(args.output_root) / "analysis" / "h100_clean_winners_matrix.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(clean_matrix, sort_keys=False), encoding="utf-8")
    return path


def _submit_clean_winners(args: argparse.Namespace) -> int:
    artifacts, reasons = _find_ready_data(args)
    if artifacts is None and not args.dry_run:
        print("[ERROR] reusable K200 64k Megatron data artifacts are not ready.")
        for reason in reasons:
            print(f"  - {reason}")
        print("Run phase prepare-data first.")
        return 2
    source_matrix = _matrix_with_data_override(args, artifacts, args.nsys_stage)
    clean_args = argparse.Namespace(**vars(args))
    clean_args.matrix = source_matrix
    clean_matrix = write_clean_winner_matrix(clean_args)
    return _run(_matrix_cmd(args, stage=CLEAN_STAGE, matrix=clean_matrix), dry_run=False)


def _report(args: argparse.Namespace) -> int:
    output_root = _abs(args.output_root)
    selection_path = output_root / "analysis" / "batch_autotune_selection.csv"
    all_results_path = output_root / "analysis" / "all_probe_results.csv"
    rows = _selection_rows(output_root) if selection_path.exists() else []
    clean_rows: list[dict[str, str]] = []
    if all_results_path.exists():
        with all_results_path.open(newline="", encoding="utf-8") as handle:
            clean_rows = [
                row for row in csv.DictReader(handle)
                if row.get("stage") == CLEAN_STAGE and row.get("status") == "ok"
            ]
    lines = [
        "# H100 K200 A/B Single-GPU MoE Efficiency Report",
        "",
        "Profiler rows use Nsight Systems and are diagnostic. Production projections should use clean winner rows when available.",
        "",
        "## Selected Nsys Winners",
        "",
        "| scale | experts | selected MBS | profiler MFU % | profiler tok/s | next action |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row.get('scale_label', '')} | {row.get('num_experts', '')} | "
            f"{row.get('selected_micro_batch_size', '')} | {row.get('selected_mfu_pct', '')} | "
            f"{row.get('selected_median_tokens_per_second', '')} | {row.get('next_action', '')} |"
        )
    lines.extend(["", "## Clean Confirmations", ""])
    if clean_rows:
        lines.extend([
            "| scale | experts | MBS | clean MFU % | clean tok/s | projected 100B GPU-h |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in clean_rows:
            lines.append(
                f"| {row.get('scale_label', '')} | {row.get('num_experts', '')} | "
                f"{row.get('micro_batch_size', '')} | {row.get('proposal_mfu_pct_of_peak', '')} | "
                f"{row.get('median_tokens_per_second', '')} | {row.get('estimated_100b_gpu_hours', '')} |"
            )
    else:
        lines.append("No clean winner confirmations collected yet.")
    report_path = output_root / "analysis" / "h100_k200_ab_efficiency_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] report={report_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("prepare-data", "submit-nsys", "collect-nsys", "submit-clean-winners", "report"),
        required=True,
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--matrix", type=Path, default=MATRIX_PATH)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--data-profile", default=DATA_PROFILE)
    parser.add_argument("--train-profile", default=TRAIN_PROFILE)
    parser.add_argument("--nsys-stage", default=NSYS_STAGE)
    parser.add_argument(
        "--prepared-data-root",
        action="append",
        default=[],
        help="Optional existing output root to reuse if it exposes a valid K200/64k Megatron data manifest.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--submit-only", action="store_true")
    args = parser.parse_args()

    if args.phase == "prepare-data":
        return _prepare_data(args)
    if args.phase == "submit-nsys":
        return _submit_nsys(args)
    if args.phase == "collect-nsys":
        return _collect_nsys(args)
    if args.phase == "submit-clean-winners":
        return _submit_clean_winners(args)
    if args.phase == "report":
        return _report(args)
    raise SystemExit(f"Unhandled phase: {args.phase}")


if __name__ == "__main__":
    raise SystemExit(main())
