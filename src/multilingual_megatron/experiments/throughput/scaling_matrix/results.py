"""Scaling-run metric collection, failure classification, and selection outputs."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from multilingual_megatron.repo import find_repo_root
from multilingual_megatron.pipeline.backends.megatron_bridge.scaling_registry import (
    as_metadata_row,
)
from multilingual_megatron.experiments.throughput.scaling_matrix.planning import (
    ProbeRow,
    _first_scale_cfg_value,
    _metadata_with_row_experts,
    _positive_int_value,
    _stage_config,
)

REPO_ROOT = find_repo_root(Path(__file__))

FAILURE_PATTERNS = [
    ("cuda_launch", re.compile(r"Megatron requires CUDA|cuda_available[\"']?\s*:\s*false|cuda_device_count[\"']?\s*:\s*0", re.IGNORECASE)),
    (
        "cuda_runtime_mismatch",
        re.compile(
            r"(?:[\"']?bad_cuda13_runtime[\"']?\s*[:=]\s*(?:true|1)|"
            r"libcudart\.so\.13|CUDA/13[^\\n]*libcudart|libcudart[^\\n]*CUDA/13)",
            re.IGNORECASE,
        ),
    ),
    ("invalid_parallelism", re.compile(r"num_moe_experts.*must be divisible|expert.*parallel.*size.*not.*divide|experts.*not divisible by.*ranks|expert_model_parallel_size.*invalid|virtual_pipeline_model_parallel_size must be specified", re.IGNORECASE)),
    ("triton_cache", re.compile(r"FileNotFoundError.*(?:\.triton/cache|triton_cache)|_permute_kernel\.json|TRITON_CACHE_DIR", re.IGNORECASE)),
    ("nccl", re.compile(r"NCCL error|NCCL WARN|DistBackendError|NCCL_ERROR|ncclInternalError|ncclInvalidArgument", re.IGNORECASE)),
    ("oom", re.compile(r"out of memory|OUT_OF_MEMORY|torch\.OutOfMemoryError", re.IGNORECASE)),
    ("deepep_nvshmem_disabled", re.compile(r"NVSHMEM is disable during compilation|NVSHMEM is disabled during compilation", re.IGNORECASE)),
    ("deepep_unsupported_ep_ranks", re.compile(r"Unsupported number of EP ranks", re.IGNORECASE)),
    ("missing_kernel", re.compile(r"No module named 'scaled_masked_softmax_cuda'|missing.*kernel|DeepEP is not installed", re.IGNORECASE)),
    ("attention_backend", re.compile(r"No dot product attention backend is available", re.IGNORECASE)),
    ("config_error", re.compile(r"ConfigAttributeError|ValidationError|ValueError|KeyError", re.IGNORECASE)),
    ("timeout", re.compile(r"TIMEOUT|DUE TO TIME LIMIT", re.IGNORECASE)),
    ("cancelled", re.compile(r"\bCANCELLED\b|\[SLURM_SIGNAL\]|SignalException: Process .* got signal", re.IGNORECASE)),
]
SLURM_END_RE = re.compile(r"\[SLURM_END\].*?exit_code=(?P<exit>\d+)")

def _hardware_label(matrix: dict[str, Any]) -> str:
    value = str(matrix.get("hardware", "")).strip()
    if value:
        return value
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults", {}), dict) else {}
    return str(defaults.get("hardware", "")).strip()

def _peak_tflops_per_gpu(matrix: dict[str, Any], stage: str | None = None) -> float:
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults", {}), dict) else {}
    raw = matrix.get("peak_tflops_per_gpu", defaults.get("peak_tflops_per_gpu", 312.0))
    if stage:
        stage_cfg = _stage_config(matrix, stage)
        raw = stage_cfg.get("peak_tflops_per_gpu", raw)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 312.0


def _mfu_gate_pct(matrix: dict[str, Any], stage: str | None = None) -> float:
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults", {}), dict) else {}
    raw = matrix.get("mfu_gate_pct", defaults.get("mfu_gate_pct", 30.0))
    if stage:
        stage_cfg = _stage_config(matrix, stage)
        raw = stage_cfg.get("mfu_gate_pct", raw)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 30.0


def _projection_token_budget_tokens(matrix: dict[str, Any], stage: str, scale_label: str) -> int:
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults", {}), dict) else {}
    stage_cfg = _stage_config(matrix, stage)
    return _positive_int_value(
        _first_scale_cfg_value(
            key="projection_token_budget_tokens",
            scale_label=scale_label,
            sources=(stage_cfg, defaults),
            default=_first_scale_cfg_value(
                key="token_budget_tokens",
                scale_label=scale_label,
                sources=(stage_cfg, defaults),
            ),
        )
    )


def _row_nsys_bin(row: ProbeRow) -> str:
    if row.nsys_bin:
        return row.nsys_bin
    env = dict(row.extra_env)
    raw_env_bin = env.get("NSYS_BIN", "")
    env_bin = "" if raw_env_bin is None else str(raw_env_bin).strip()
    if env_bin:
        return env_bin
    process_env_bin = str(os.environ.get("NSYS_BIN", "")).strip()
    if process_env_bin:
        return process_env_bin
    return shutil.which("nsys") or ""


def _latest_nsys_report(row_root: Path) -> Path | None:
    reports = list(row_root.glob("**/*.nsys-rep"))
    if not reports:
        return None
    return max(reports, key=lambda path: path.stat().st_mtime)


def _nsys_stats_outputs(output_dir: Path, report_name: str) -> list[Path]:
    candidates = [
        output_dir / f"{report_name}.csv",
        output_dir / f"{report_name}_{report_name}.csv",
    ]
    candidates.extend(sorted(output_dir.glob(f"{report_name}*.csv")))
    out: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        if path.exists() and path not in seen:
            seen.add(path)
            out.append(path)
    return out


def _run_nsys_stats(nsys_bin: str, report: Path, output_dir: Path, report_name: str) -> Path | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_base = output_dir / report_name
    timeout_seconds = int(os.environ.get("BRIDGE_NSYS_STATS_TIMEOUT_SECONDS", "180") or "180")
    cmd = [
        nsys_bin,
        "stats",
        "--force-overwrite=true",
        "--report",
        report_name,
        "--format",
        "csv",
        "--output",
        str(output_base),
        str(report),
    ]
    try:
        completed = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        timeout_output = "\n".join(str(part or "") for part in (exc.stdout, exc.stderr) if part)
        (output_dir / f"{report_name}.log").write_text(
            timeout_output + f"\n[TIMEOUT] nsys stats exceeded {timeout_seconds}s for {report}\n",
            encoding="utf-8",
        )
        return None
    (output_dir / f"{report_name}.log").write_text(completed.stdout or "", encoding="utf-8")
    if completed.returncode != 0:
        return None
    outputs = _nsys_stats_outputs(output_dir, report_name)
    return outputs[0] if outputs else None


def _summarize_nsys(row: ProbeRow, row_root: Path) -> dict[str, str]:
    if not row.nsys_profile:
        return {}
    summary: dict[str, str] = {"nsys_status": "missing_report"}
    report = _latest_nsys_report(row_root)
    if report is None:
        return summary
    summary["nsys_report_path"] = str(report)
    nsys_bin = _row_nsys_bin(row)
    if not nsys_bin:
        summary["nsys_status"] = "missing_nsys"
        return summary

    output_dir = row_root / "analysis" / "nsys"
    exported: dict[str, Path] = {}
    for report_name in ("cuda_gpu_kern_sum", "cuda_api_sum", "nvtx_sum"):
        csv_path = _run_nsys_stats(nsys_bin, report, output_dir, report_name)
        if csv_path is not None:
            exported[report_name] = csv_path
            summary[f"nsys_{report_name}_csv"] = str(csv_path)
    kernel_csv = exported.get("cuda_gpu_kern_sum")
    if kernel_csv is None:
        summary["nsys_status"] = "stats_failed"
        summary["nsys_summary_dir"] = str(output_dir)
        return summary

    summarize_cmd = [
        sys.executable,
        "-m",
        "multilingual_megatron.pipeline.stages.sampling.tools.summarize_nsys_moe_profile",
        "--kernel-csv",
        str(kernel_csv),
        "--output-dir",
        str(output_dir),
    ]
    phase_timeout_seconds = int(os.environ.get("BRIDGE_NSYS_PHASE_TIMEOUT_SECONDS", "120") or "120")
    try:
        completed = subprocess.run(
            summarize_cmd,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            timeout=phase_timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        timeout_output = "\n".join(str(part or "") for part in (exc.stdout, exc.stderr) if part)
        (output_dir / "phase_classifier.log").write_text(
            timeout_output + f"\n[TIMEOUT] phase classifier exceeded {phase_timeout_seconds}s\n",
            encoding="utf-8",
        )
        summary["nsys_status"] = "phase_summary_timeout"
        summary["nsys_summary_dir"] = str(output_dir)
        return summary
    (output_dir / "phase_classifier.log").write_text(completed.stdout or "", encoding="utf-8")
    summary["nsys_summary_dir"] = str(output_dir)
    phase_json = output_dir / "phase_summary.json"
    if completed.returncode != 0 or not phase_json.exists():
        summary["nsys_status"] = "phase_summary_failed"
        return summary

    try:
        payload = json.loads(phase_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        payload = {}
    phases = payload.get("phases", [])
    if isinstance(phases, list) and phases:
        top = phases[0]
        if isinstance(top, dict):
            summary["nsys_top_phase"] = str(top.get("phase", ""))
            summary["nsys_top_phase_pct"] = str(top.get("time_pct", ""))
        for phase in phases:
            if not isinstance(phase, dict):
                continue
            name = str(phase.get("phase", "")).strip()
            if name in {"communication", "dispatch_permute", "attention", "expert_gemm", "te_gemm", "optimizer"}:
                summary[f"nsys_phase_{name}_pct"] = str(phase.get("time_pct", ""))
    recommendations = payload.get("recommendations", [])
    if isinstance(recommendations, list):
        summary["nsys_recommendations"] = " | ".join(str(item) for item in recommendations[:3])
    summary["nsys_status"] = "ok"
    return summary


def _summarize(row: ProbeRow, row_root: Path, *, peak_tflops_per_gpu: float) -> dict[str, str]:
    out_csv = row_root / "throughput.csv"
    cmd = [
        sys.executable,
        "-m",
        "multilingual_megatron.experiments.throughput.summarize_bridge_throughput",
        "--logs-root",
        str(row_root / "logs"),
        "--seq-length",
        str(row.seq_length),
        "--warmup-iters",
        str(row.warmup_iters),
        "--peak-tflops-per-gpu",
        str(peak_tflops_per_gpu),
        "--window-size",
        str(row.throughput_window_size),
        "--output-csv",
        str(out_csv),
    ]
    subprocess.run(cmd, check=False, cwd=REPO_ROOT)
    if not out_csv.exists():
        return _summarize_nsys(row, row_root)
    with out_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    metrics = rows[0] if rows else {}
    metrics.update(_summarize_nsys(row, row_root))
    return metrics


def _latest_slurm_log(row_root: Path) -> Path | None:
    logs: list[Path] = []
    attempts_root = row_root / "logs" / "attempts"
    if attempts_root.exists():
        logs.extend(attempts_root.glob("*/stages/train/*/train.slurm.log"))
        logs.extend(attempts_root.glob("*/chain/slurm/chain_train.*.slurm.log"))

    slurm_root = row_root / "logs" / "chain" / "slurm"
    if slurm_root.exists():
        logs.extend(slurm_root.glob("chain_train.*.slurm.log"))
    if not logs:
        return None
    return max(logs, key=lambda path: path.stat().st_mtime)


def _slurm_exit_code(row_root: Path) -> int | None:
    latest = _latest_slurm_log(row_root)
    if latest is None:
        return None
    try:
        text = latest.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    matches = list(SLURM_END_RE.finditer(text))
    if not matches:
        return None
    return int(matches[-1].group("exit"))


def _classify_failure(row_root: Path, exit_code: int, metrics: dict[str, str]) -> str:
    if metrics.get("submission_mode") == "submit_only" and exit_code == 0:
        return "submitted"
    text_parts: list[str] = []
    for path in row_root.glob("**/*.log"):
        try:
            text_parts.append(path.read_text(encoding="utf-8", errors="replace")[-20000:])
        except OSError:
            pass
    for path in row_root.glob("**/*.jsonl"):
        try:
            text_parts.append(path.read_text(encoding="utf-8", errors="replace")[-20000:])
        except OSError:
            pass
    text = "\n".join(text_parts)
    for label, pattern in FAILURE_PATTERNS:
        if pattern.search(text):
            return label
    if exit_code == 0 and metrics:
        return "ok"
    if exit_code == 0:
        return "no_metrics"
    return "failed"


def _write_result(
    row: ProbeRow,
    row_root: Path,
    exit_code: int,
    metrics: dict[str, str],
    matrix: dict[str, Any],
    *,
    peak_tflops_per_gpu: float,
) -> dict[str, Any]:
    metadata = as_metadata_row(row.family, row.scale_label)
    metadata = _metadata_with_row_experts(metadata, row.num_experts)
    raw_status = _classify_failure(row_root, exit_code, metrics)
    if row.num_experts > 0 and row.expert_parallel > 1 and row.num_experts % row.expert_parallel != 0:
        raw_status = "invalid_parallelism"
    result: dict[str, Any] = {
        **metadata,
        "run_id": row.run_id,
        "hardware": _hardware_label(matrix),
        "peak_tflops_per_gpu": peak_tflops_per_gpu,
        "stage": row.stage,
        "variant_label": row.variant_label,
        "num_experts": row.num_experts,
        "num_gpus": row.num_gpus,
        "num_nodes": row.num_nodes,
        "gpus_per_node": row.gpus_per_node,
        "nproc_per_node": row.nproc_per_node,
        "tp": row.tensor_parallel,
        "pp": row.pipeline_parallel,
        "cp": row.context_parallel,
        "ep": row.expert_parallel,
        "etp": row.expert_tensor_parallel,
        "dp": row.data_parallel,
        "edp": row.expert_data_parallel,
        "global_batch_size": row.global_batch_size,
        "micro_batch_size": row.micro_batch_size,
        "train_iters": row.train_iters,
        "token_budget_tokens": row.token_budget_tokens,
        "save_interval": row.save_interval,
        "warmup_iters": row.warmup_iters,
        "throughput_window_size": row.throughput_window_size,
        "seq_length": row.seq_length,
        "token_budget_tokens": row.token_budget_tokens,
        "save_interval": row.save_interval,
        "mfu_peak_tflops_per_gpu": peak_tflops_per_gpu,
        "batch_autotune_group": row.batch_autotune_group,
        "batch_autotune_kind": row.batch_autotune_kind,
        "batch_autotune_target_mfu_pct": row.batch_autotune_target_mfu_pct,
        "batch_autotune_promotion_mfu_pct": row.batch_autotune_promotion_mfu_pct,
        "batch_autotune_max_reserved_gb": row.batch_autotune_max_reserved_gb,
        "batch_autotune_throughput_tolerance_pct": row.batch_autotune_throughput_tolerance_pct,
        "exit_code": exit_code,
        "status": raw_status,
        "row_root": str(row_root),
    }
    result.update(metrics)
    try:
        median_tokens_per_second = float(result.get("median_tokens_per_second", "") or 0)
    except (TypeError, ValueError):
        median_tokens_per_second = 0.0
    result["median_tokens_per_second_per_gpu"] = (
        round(median_tokens_per_second / row.num_gpus, 2) if median_tokens_per_second > 0 else ""
    )
    result["mfu_gate_pct"] = _mfu_gate_pct(matrix, row.stage)
    active_params = int(metadata.get("estimated_active_params", 0) or 0)
    median_tokens_per_second_per_gpu = (
        median_tokens_per_second / row.num_gpus
        if median_tokens_per_second > 0 and row.num_gpus > 0
        else 0.0
    )
    result["proposal_active_params"] = active_params or ""
    result["proposal_mfu_formula"] = "6*active_params*tokens_per_second_per_gpu/peak_flops_per_gpu"
    if active_params > 0 and median_tokens_per_second_per_gpu > 0 and peak_tflops_per_gpu > 0:
        proposal_tflops = 6.0 * active_params * median_tokens_per_second_per_gpu / 1e12
        proposal_mfu_pct = 100.0 * proposal_tflops / peak_tflops_per_gpu
        gate_tokens_per_second_per_gpu = (
            result["mfu_gate_pct"] / 100.0 * peak_tflops_per_gpu * 1e12 / (6.0 * active_params)
        )
        result["proposal_model_tflops_per_gpu"] = round(proposal_tflops, 2)
        result["proposal_mfu_pct_of_peak"] = round(proposal_mfu_pct, 2)
        result["proposal_mfu_gate_tokens_per_second_per_gpu"] = round(gate_tokens_per_second_per_gpu, 2)
        result["proposal_mfu_gap_to_gate_factor"] = round(
            gate_tokens_per_second_per_gpu / median_tokens_per_second_per_gpu,
            3,
        )
    else:
        result["proposal_model_tflops_per_gpu"] = ""
        result["proposal_mfu_pct_of_peak"] = ""
        result["proposal_mfu_gate_tokens_per_second_per_gpu"] = ""
        result["proposal_mfu_gap_to_gate_factor"] = ""
    result["megatron_model_tflops_per_gpu"] = result.get("mean_model_tflops_per_gpu", "")
    result["megatron_mfu_pct_of_peak"] = result.get("mean_mfu_pct_of_peak", "")
    result["promotion_mfu_pct_of_peak"] = result.get("proposal_mfu_pct_of_peak", result.get("mean_mfu_pct_of_peak", ""))
    try:
        mfu_pct = float(result.get("promotion_mfu_pct_of_peak", "") or 0.0)
    except (TypeError, ValueError):
        mfu_pct = 0.0
    result["promotion_status"] = "promote" if result["status"] == "ok" and mfu_pct >= result["mfu_gate_pct"] else "hold"
    projection_budget = _projection_token_budget_tokens(matrix, row.stage, row.scale_label)
    result["projection_token_budget_tokens"] = projection_budget or ""
    if projection_budget > 0 and median_tokens_per_second > 0:
        wall_hours = projection_budget / median_tokens_per_second / 3600.0
        result["projected_wall_hours"] = round(wall_hours, 2)
        result["projected_gpu_hours"] = round(wall_hours * row.num_gpus, 2)
    for budget, key in (
        (5_500_000_000, "estimated_5_5b_gpu_hours"),
        (12_000_000_000, "estimated_12b_gpu_hours"),
        (100_000_000_000, "estimated_100b_gpu_hours"),
    ):
        try:
            tok_s = float(result.get("median_tokens_per_second", "") or 0)
        except (TypeError, ValueError):
            tok_s = 0.0
        result[key] = round((budget / tok_s) * row.num_gpus / 3600.0, 3) if tok_s > 0 else ""
        if key == "estimated_5_5b_gpu_hours":
            result["estimated_5_5b_wall_hours"] = round((budget / tok_s) / 3600.0, 3) if tok_s > 0 else ""
    (row_root / "probe_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _collect_results(output_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(output_root.glob("**/probe_result.json")):
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    if not fieldnames:
        fieldnames = ["run_id"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _float_value(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, "") or default)
    except (TypeError, ValueError):
        return default


def _promotion_mfu_pct(row: dict[str, Any]) -> float:
    return _float_value(row, "promotion_mfu_pct_of_peak", _float_value(row, "mean_mfu_pct_of_peak"))


def _promotion_tflops_per_gpu(row: dict[str, Any]) -> float:
    return _float_value(
        row,
        "proposal_model_tflops_per_gpu",
        _float_value(row, "mean_model_tflops_per_gpu"),
    )


def _mfu_field_value(row: dict[str, Any], key: str) -> Any:
    if key == "promotion_mfu_pct_of_peak":
        value = row.get("promotion_mfu_pct_of_peak", "")
        return value if value != "" else row.get("mean_mfu_pct_of_peak", "")
    if key == "promotion_model_tflops_per_gpu":
        value = row.get("proposal_model_tflops_per_gpu", "")
        return value if value != "" else row.get("mean_model_tflops_per_gpu", "")
    return row.get(key, "")


def _write_mfu_rankings(aggregate_root: Path, rows: list[dict[str, Any]]) -> None:
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    ranked = sorted(
        ok_rows,
        key=lambda row: (
            _promotion_mfu_pct(row),
            _float_value(row, "median_tokens_per_second_per_gpu"),
        ),
        reverse=True,
    )
    _write_csv(aggregate_root / "mfu_ranked_results.csv", ranked)

    best_by_family_scale: list[dict[str, Any]] = []
    groups = sorted({(str(row.get("family", "")), str(row.get("scale_label", ""))) for row in ok_rows})
    for family, scale_label in groups:
        group = [row for row in ok_rows if row.get("family") == family and row.get("scale_label") == scale_label]
        if not group:
            continue
        best_by_family_scale.append(
            max(
                group,
                key=lambda row: (
                    _promotion_mfu_pct(row),
                    _float_value(row, "median_tokens_per_second_per_gpu"),
                ),
            )
        )
    _write_csv(aggregate_root / "best_by_family_scale.csv", best_by_family_scale)


def _row_float(row: dict[str, Any], key: str) -> float:
    return _float_value(row, key)


def _write_batch_autotune_selection(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    def select_with_tolerance(candidates: list[dict[str, Any]], tolerance_pct: float) -> dict[str, Any]:
        best = max(candidates, key=lambda row: _row_float(row, "median_tokens_per_second"))
        best_tok_s = _row_float(best, "median_tokens_per_second")
        floor = best_tok_s * max(0.0, 1.0 - tolerance_pct / 100.0)
        near_best = [
            row for row in candidates
            if _row_float(row, "median_tokens_per_second") >= floor
        ]
        return min(
            near_best,
            key=lambda row: (
                -int(row.get("micro_batch_size", 0) or 0),
                -_promotion_mfu_pct(row),
                _row_float(row, "max_reserved_gb"),
            ),
        )

    autotune_rows: list[dict[str, Any]] = []
    for row in rows:
        group = str(row.get("batch_autotune_group", "")).strip()
        kind = str(row.get("batch_autotune_kind", "")).strip()
        variant = str(row.get("variant_label", "")).strip()
        if not group and "batch_autotune" in str(row.get("stage", "")) and "_gbs" in variant:
            group = variant.split("_gbs", 1)[0]
            kind = "hardware_ceiling" if variant.endswith("_ceiling") else "fixed_gbs"
        if group:
            copy = dict(row)
            copy["batch_autotune_group"] = group
            copy["batch_autotune_kind"] = kind or "fixed_gbs"
            autotune_rows.append(copy)
    if not autotune_rows:
        return

    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in autotune_rows:
        key = (
            row.get("stage", ""),
            row.get("family", ""),
            row.get("scale_label", ""),
            row.get("batch_autotune_group", ""),
            row.get("batch_autotune_kind", ""),
            row.get("num_experts", ""),
            row.get("num_gpus", ""),
            row.get("tp", ""),
            row.get("pp", ""),
            row.get("cp", ""),
            row.get("ep", ""),
            row.get("etp", ""),
        )
        groups.setdefault(key, []).append(row)

    selected: list[dict[str, Any]] = []
    for key, group_rows in sorted(groups.items()):
        ok_rows = [row for row in group_rows if row.get("status") == "ok"]
        target = max((_row_float(row, "batch_autotune_target_mfu_pct") for row in group_rows), default=0.0)
        if target <= 0:
            target = 30.0
        promotion = max((_row_float(row, "batch_autotune_promotion_mfu_pct") for row in group_rows), default=0.0)
        if promotion <= 0:
            promotion = 35.0
        max_reserved = max((_row_float(row, "batch_autotune_max_reserved_gb") for row in group_rows), default=0.0)
        if max_reserved <= 0:
            max_reserved = 72.0
        throughput_tolerance = max((_row_float(row, "batch_autotune_throughput_tolerance_pct") for row in group_rows), default=0.0)
        if throughput_tolerance <= 0:
            throughput_tolerance = 2.0
        stable_rows = [
            row for row in ok_rows
            if max_reserved <= 0 or _row_float(row, "max_reserved_gb") <= max_reserved
        ]
        passing_rows = [
            row for row in stable_rows
            if _promotion_mfu_pct(row) >= target
        ]
        if passing_rows:
            winner = select_with_tolerance(passing_rows, throughput_tolerance)
            decision = "selected_target_pass"
        elif stable_rows:
            winner = select_with_tolerance(stable_rows, throughput_tolerance)
            decision = "selected_best_stable_below_target"
        elif ok_rows:
            winner = select_with_tolerance(ok_rows, throughput_tolerance)
            decision = "selected_best_ok_memory_risky"
        else:
            winner = max(
                group_rows,
                key=lambda row: int(row.get("micro_batch_size", 0) or 0),
            )
            decision = "blocked_no_successful_batch"

        selected_mfu = _promotion_mfu_pct(winner)
        meets_target = selected_mfu >= target
        meets_promotion = selected_mfu >= promotion
        memory_risky = _row_float(winner, "max_reserved_gb") > max_reserved
        if winner.get("status") != "ok":
            next_action = "fix_failed_batch_candidates"
        elif memory_risky:
            next_action = "memory_tune_or_reduce_mbs"
        elif not meets_target:
            next_action = "retune_batch_or_profile_kernels"
        elif not meets_promotion:
            next_action = "nsight_then_kernel_or_batch_retune"
        else:
            next_action = "promote_for_validation"

        selected.append({
            "decision": decision,
            "stage": key[0],
            "family": key[1],
            "scale_label": key[2],
            "batch_autotune_group": key[3],
            "batch_autotune_kind": key[4],
            "num_experts": key[5],
            "num_gpus": key[6],
            "target_mfu_pct": target,
            "promotion_mfu_pct": promotion,
            "max_reserved_gb_gate": max_reserved or "",
            "throughput_tolerance_pct": throughput_tolerance,
            "selected_variant_label": winner.get("variant_label", ""),
            "selected_global_batch_size": winner.get("global_batch_size", ""),
            "selected_micro_batch_size": winner.get("micro_batch_size", ""),
            "selected_gradient_accumulation": (
                int(winner.get("global_batch_size", 0) or 0) // max(1, int(winner.get("micro_batch_size", 1) or 1))
            ),
            "selected_mfu_pct": _mfu_field_value(winner, "promotion_mfu_pct_of_peak"),
            "selected_megatron_mfu_pct": winner.get("megatron_mfu_pct_of_peak", winner.get("mean_mfu_pct_of_peak", "")),
            "selected_median_tokens_per_second": winner.get("median_tokens_per_second", ""),
            "selected_median_step_ms": winner.get("median_step_ms", ""),
            "selected_max_reserved_gb": winner.get("max_reserved_gb", ""),
            "selected_status": winner.get("status", ""),
            "selected_meets_target": str(meets_target).lower(),
            "selected_meets_promotion": str(meets_promotion).lower(),
            "selected_memory_risky": str(memory_risky).lower(),
            "next_action": next_action,
            "oom_count": sum(1 for row in group_rows if row.get("status") == "oom"),
            "failed_count": sum(1 for row in group_rows if row.get("status") not in {"ok", "oom"}),
        })

    _write_csv(output_dir / "batch_autotune_selection.csv", selected)
    lines = [
        "# Batch Autotune Selection",
        "",
        "| family | scale | group | kind | selected GBS | selected MBS | GA | MFU % | tok/s | decision | next action |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in selected:
        lines.append(
            "| {family} | {scale} | {group} | {kind} | {gbs} | {mbs} | {ga} | {mfu} | {tok_s} | {decision} | {next_action} |".format(
                family=row["family"],
                scale=row["scale_label"],
                group=row["batch_autotune_group"],
                kind=row["batch_autotune_kind"],
                gbs=row["selected_global_batch_size"],
                mbs=row["selected_micro_batch_size"],
                ga=row["selected_gradient_accumulation"],
                mfu=row["selected_mfu_pct"],
                tok_s=row["selected_median_tokens_per_second"],
                decision=row["decision"],
                next_action=row["next_action"],
            )
        )
    (output_dir / "batch_autotune_selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
