#!/usr/bin/env python3
"""Check Phase -1/0/2 H100 MoE optimization-loop outputs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


PHASE_MINUS1 = "h100_k200_ad_phase_minus1_transport_topology"
PHASE0 = "h100_k200_ad_phase0_clean_baselines"
PHASE1_B_E32_LOCAL = "h100_k200_ad_phase1_b_e32_local_bf16"
PHASE2_EP_OVERLAP = "h100_k200_ad_phase2_ep_overlap"
PHASE2_C_E32_OVERLAP = "h100_k200_ad_phase2_c_e32_overlap"
PHASE2_D_E16_OVERLAP = "h100_k200_ad_phase2_d_e16_overlap"
PHASE2_STAGES = (PHASE2_EP_OVERLAP, PHASE2_C_E32_OVERLAP, PHASE2_D_E16_OVERLAP)
PHASE3_D_E16_MEMORY_RELIEF = "h100_k200_ad_phase3_d_e16_memory_relief"
PHASE3_D_E32_COMM_LAYOUT = "h100_k200_ad_phase3_d_e32_comm_layout"
PHASE3_D_E32_EP2_MEMORY_RELIEF = "h100_k200_ad_phase3_d_e32_ep2_memory_relief"
PHASE3_STAGES = (PHASE3_D_E16_MEMORY_RELIEF, PHASE3_D_E32_COMM_LAYOUT, PHASE3_D_E32_EP2_MEMORY_RELIEF)
PHASE3_D_E32_FP8_MEMORY_PROBE = "h100_k200_ad_phase3_d_e32_fp8_memory_probe"
PHASE3E_D_E32_EP4_MBS8_PRECISION_PROBE = "h100_k200_ad_phase3e_d_e32_ep4_mbs8_precision_probe"
PHASE4_MISSING_LOCK_ROWS = "h100_k200_ad_phase4_missing_lock_rows"
PHASE4B_MISSING_LOCK_REFINE = "h100_k200_ad_phase4b_missing_lock_refine"
PHASE4C_DENSE_E4_CLEANUP = "h100_k200_ad_phase4c_dense_e4_cleanup"
DEFAULT_STEP_CV_LIMIT_PCT = 5.0
DEFAULT_MAX_DROP_RATE = 0.001
NEAR_TERM_MFU_GATES = {
    ("thesis_b", 32): 20.0,
    ("thesis_c", 32): 18.5,
    ("thesis_d", 16): 22.0,
    ("thesis_d", 32): 16.0,
}
NEXT_ACTION_STAGE = {
    "run_phase1_local_b_e32": PHASE1_B_E32_LOCAL,
    "run_phase2_d_e32_overlap": PHASE2_EP_OVERLAP,
    "run_phase2_d_e16_overlap": PHASE2_D_E16_OVERLAP,
    "run_phase2_c_e32_overlap": PHASE2_C_E32_OVERLAP,
}

FORCED_BAD_ENV_PATTERNS = {
    "forced_nccl_ib_disable": re.compile(r"NCCL_IB_DISABLE(?:\s+set by environment to|\s*=)\s*1\b", re.I),
    "forced_nccl_net_socket": re.compile(r"NCCL_NET(?:\s+set by environment to|\s*=)\s*Socket\b", re.I),
    "forced_nccl_p2p_disable": re.compile(r"NCCL_P2P_DISABLE(?:\s+set by environment to|\s*=)\s*1\b", re.I),
    "forced_fi_provider_tcp": re.compile(r"FI_PROVIDER(?:\s+set by environment to|\s*=)\s*tcp\b", re.I),
}

FATAL_PATTERNS = {
    "nccl_system_error": re.compile(r"ncclSystemError|unhandled system error", re.I),
    "nccl_internal_error": re.compile(r"ncclInternalError|internal error", re.I),
    "connection_error": re.compile(r"connection (?:refused|timed out)|no route to host", re.I),
    "cuda_failure": re.compile(r"cuda failure|cuda error", re.I),
}

DROP_LINE_RE = re.compile(
    r"\[moe_token_drop\].*?"
    r"dropped_assignment_rate:\s*(?P<drop_rate>[0-9.]+).*?"
    r"tokens_with_zero_kept_experts:\s*(?P<zero_kept>[0-9.]+)",
    re.IGNORECASE,
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    if not fieldnames:
        fieldnames = ["status"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _row_root(output_root: Path, row: dict[str, str]) -> Path:
    return (
        output_root
        / row["stage"]
        / row["family"]
        / row["scale_label"]
        / f"g{row['num_gpus']}"
        / row["variant_label"]
    )


def _load_probe_result(row_root: Path) -> dict[str, Any]:
    path = row_root / "probe_result.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"status": "invalid_probe_result_json"}


def _training_overrides(row_root: Path) -> list[str]:
    path = row_root / "scaling_config.json"
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    profiles = payload.get("profiles", {})
    if not isinstance(profiles, dict) or not profiles:
        return []
    first = next(iter(profiles.values()))
    if not isinstance(first, dict):
        return []
    training = first.get("training", {})
    if not isinstance(training, dict):
        return []
    overrides = training.get("overrides", [])
    return [str(item) for item in overrides] if isinstance(overrides, list) else []


def _override_value(overrides: list[str], key: str) -> str | None:
    prefix = f"{key}="
    for item in reversed(overrides):
        raw = str(item).strip()
        if raw.startswith(prefix):
            return raw.removeprefix(prefix).strip().strip("\"'")
    return None


def _dropless_config_proven(row_root: Path) -> bool:
    overrides = _training_overrides(row_root)
    capacity = (_override_value(overrides, "model.moe_expert_capacity_factor") or "").strip().lower()
    pad_to_capacity = (_override_value(overrides, "model.moe_pad_expert_input_to_capacity") or "").strip().lower()
    return capacity in {"", "none", "null"} and pad_to_capacity in {"", "false", "0", "none", "null"}


def _planned_rows(output_root: Path, stage: str) -> list[dict[str, str]]:
    return _read_csv(output_root / f"{stage}_planned_rows.csv")


def _log_excerpt(text: str, pattern: re.Pattern[str]) -> str:
    match = pattern.search(text)
    if not match:
        return ""
    start = max(0, match.start() - 100)
    end = min(len(text), match.end() + 160)
    return " ".join(text[start:end].split())


def classify_nccl_logs(log_paths: list[Path]) -> dict[str, Any]:
    if not log_paths:
        return {
            "transport_status": "missing_logs",
            "transport_blockers": "no_nccl_logs",
            "transport_notes": "run Phase -1 and collect before judging topology",
            "nccl_log_count": 0,
        }

    texts: list[str] = []
    unreadable = 0
    for path in log_paths:
        try:
            texts.append(path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            unreadable += 1
    combined = "\n".join(texts)
    blockers: list[str] = []
    notes: list[str] = []

    for name, pattern in FORCED_BAD_ENV_PATTERNS.items():
        if pattern.search(combined):
            blockers.append(name)
            notes.append(_log_excerpt(combined, pattern))
    for name, pattern in FATAL_PATTERNS.items():
        if pattern.search(combined):
            blockers.append(name)
            notes.append(_log_excerpt(combined, pattern))

    warning_count = len(re.findall(r"\bWARN\b", combined))
    if unreadable:
        blockers.append("unreadable_nccl_logs")
    if blockers:
        status = "fail"
    elif warning_count:
        status = "review"
        notes.append(f"warning_count={warning_count}")
    else:
        status = "pass"

    return {
        "transport_status": status,
        "transport_blockers": ";".join(blockers),
        "transport_notes": " | ".join(note for note in notes if note),
        "nccl_log_count": len(log_paths),
        "nccl_warning_count": warning_count,
        "unreadable_nccl_log_count": unreadable,
    }


def check_phase_minus1(output_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for planned in _planned_rows(output_root, PHASE_MINUS1):
        row_root = _row_root(output_root, planned)
        probe = _load_probe_result(row_root)
        logs = sorted(row_root.glob("nccl_*.log"))
        transport = classify_nccl_logs(logs)
        status = str(probe.get("status", "missing_probe_result"))
        rows.append(
            {
                "stage": PHASE_MINUS1,
                "variant_label": planned.get("variant_label", ""),
                "scale_label": planned.get("scale_label", ""),
                "num_experts": planned.get("num_experts", ""),
                "num_gpus": planned.get("num_gpus", ""),
                "probe_status": status,
                "exit_code": probe.get("exit_code", ""),
                "row_root": str(row_root),
                **transport,
            }
        )
    return rows


def _float_or_none(value: Any) -> float | None:
    try:
        if value == "" or value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_or_zero(value: Any) -> int:
    parsed = _float_or_none(value)
    return int(parsed) if parsed is not None else 0


def _drop_metrics_from_row_root(row_root: Path) -> dict[str, float | int]:
    max_drop_rate = 0.0
    max_zero_kept = 0.0
    line_count = 0
    if not row_root.exists():
        return {
            "drop_metric_lines": 0,
            "max_dropped_assignment_rate": 0.0,
            "max_tokens_with_zero_kept_experts": 0.0,
        }
    for pattern in ("**/*.log", "**/*.jsonl", "**/*.out"):
        for path in row_root.glob(pattern):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for match in DROP_LINE_RE.finditer(text):
                line_count += 1
                max_drop_rate = max(max_drop_rate, float(match.group("drop_rate")))
                max_zero_kept = max(max_zero_kept, float(match.group("zero_kept")))
    return {
        "drop_metric_lines": line_count,
        "max_dropped_assignment_rate": round(max_drop_rate, 6),
        "max_tokens_with_zero_kept_experts": round(max_zero_kept, 3),
    }


def _merged_drop_metrics(probe: dict[str, Any], row_root: Path) -> dict[str, Any]:
    scanned = _drop_metrics_from_row_root(row_root)
    return {
        "drop_metric_lines": probe.get("drop_metric_lines", scanned["drop_metric_lines"]),
        "max_dropped_assignment_rate": probe.get(
            "max_dropped_assignment_rate",
            scanned["max_dropped_assignment_rate"],
        ),
        "max_tokens_with_zero_kept_experts": probe.get(
            "max_tokens_with_zero_kept_experts",
            scanned["max_tokens_with_zero_kept_experts"],
        ),
    }


def _phase0_status(
    probe: dict[str, Any],
    *,
    num_experts: int,
    memory_limit_gb: float,
    step_cv_limit_pct: float,
    max_drop_rate: float,
    dropless_config_proven: bool = False,
    min_steps_counted: int = 0,
) -> tuple[str, str]:
    status = str(probe.get("status", "missing_probe_result"))
    if status != "ok":
        return "fail", f"probe_status={status}"
    if min_steps_counted > 0:
        steps_counted = _int_or_zero(probe.get("steps_counted"))
        if steps_counted < min_steps_counted:
            return "fail", f"steps_counted={steps_counted} below {min_steps_counted}"
    reserved = _float_or_none(probe.get("max_reserved_gb"))
    mfu = _float_or_none(probe.get("proposal_mfu_pct_of_peak"))
    step_cv = _float_or_none(probe.get("step_time_cv_pct"))
    if reserved is None:
        return "review", "missing_max_reserved_gb"
    if reserved > memory_limit_gb:
        return "fail", f"max_reserved_gb={reserved} exceeds {memory_limit_gb}"
    if step_cv is None:
        return "review", "missing_step_time_cv_pct"
    if step_cv >= step_cv_limit_pct:
        return "fail", f"step_time_cv_pct={step_cv} exceeds {step_cv_limit_pct}"
    if mfu is None:
        return "review", "missing_proposal_mfu_pct_of_peak"
    if num_experts > 1:
        drop_lines = int(_float_or_none(probe.get("drop_metric_lines")) or 0)
        max_observed_drop_rate = _float_or_none(probe.get("max_dropped_assignment_rate"))
        zero_kept = _float_or_none(probe.get("max_tokens_with_zero_kept_experts"))
        if drop_lines <= 0 and not dropless_config_proven:
            return "review", "missing_moe_drop_metric_lines"
        if zero_kept is not None and zero_kept > 0:
            return "fail", f"max_tokens_with_zero_kept_experts={zero_kept}"
        if max_observed_drop_rate is not None and max_observed_drop_rate > max_drop_rate:
            return "fail", f"max_dropped_assignment_rate={max_observed_drop_rate} exceeds {max_drop_rate}"
    return "pass", ""


def _phase0_next_action(row: dict[str, Any]) -> str:
    gate_status = str(row.get("gate_status", ""))
    scale = str(row.get("scale_label", ""))
    num_experts = int(_float_or_none(row.get("num_experts")) or 0)
    mfu = _float_or_none(row.get("proposal_mfu_pct_of_peak"))
    if gate_status == "fail":
        return "fix_baseline_before_tuning"
    if gate_status == "review":
        return "collect_missing_gate_evidence"
    target = NEAR_TERM_MFU_GATES.get((scale, num_experts))
    if target is not None and (mfu is None or mfu < target):
        if scale == "thesis_b" and num_experts == 32:
            return "run_phase1_local_b_e32"
        if scale == "thesis_d" and num_experts == 32:
            return "run_phase2_d_e32_overlap"
        if scale == "thesis_d" and num_experts == 16:
            return "run_phase2_d_e16_overlap"
        if scale == "thesis_c" and num_experts == 32:
            return "run_phase2_c_e32_overlap"
    return "candidate_for_lock_or_transfer_validation"


def check_phase0(
    output_root: Path,
    *,
    stage: str = PHASE0,
    memory_limit_gb: float = 84.0,
    step_cv_limit_pct: float = DEFAULT_STEP_CV_LIMIT_PCT,
    max_drop_rate: float = DEFAULT_MAX_DROP_RATE,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for planned in _planned_rows(output_root, stage):
        row_root = _row_root(output_root, planned)
        probe = _load_probe_result(row_root)
        drop_metrics = _merged_drop_metrics(probe, row_root)
        probe = {**probe, **drop_metrics}
        num_experts = int(_float_or_none(planned.get("num_experts")) or 0)
        gate_status, gate_notes = _phase0_status(
            probe,
            num_experts=num_experts,
            memory_limit_gb=memory_limit_gb,
            step_cv_limit_pct=step_cv_limit_pct,
            max_drop_rate=max_drop_rate,
            dropless_config_proven=_dropless_config_proven(row_root),
            min_steps_counted=_int_or_zero(probe.get("throughput_window_size")),
        )
        result_row = {
            "stage": stage,
            "variant_label": planned.get("variant_label", ""),
            "scale_label": planned.get("scale_label", ""),
            "num_experts": planned.get("num_experts", ""),
            "num_gpus": planned.get("num_gpus", ""),
            "probe_status": probe.get("status", "missing_probe_result"),
            "gate_status": gate_status,
            "gate_notes": gate_notes,
            "steps_counted": probe.get("steps_counted", ""),
            "throughput_window_size": probe.get("throughput_window_size", ""),
            "proposal_mfu_pct_of_peak": probe.get("proposal_mfu_pct_of_peak", ""),
            "median_tokens_per_second_per_gpu": probe.get("median_tokens_per_second_per_gpu", ""),
            "p90_step_ms": probe.get("p90_step_ms", ""),
            "p99_step_ms": probe.get("p99_step_ms", ""),
            "step_time_cv_pct": probe.get("step_time_cv_pct", ""),
            "max_reserved_gb": probe.get("max_reserved_gb", ""),
            "drop_metric_lines": probe.get("drop_metric_lines", ""),
            "max_dropped_assignment_rate": probe.get("max_dropped_assignment_rate", ""),
            "max_tokens_with_zero_kept_experts": probe.get("max_tokens_with_zero_kept_experts", ""),
            "dropless_config_proven": _dropless_config_proven(row_root),
            "mean_gpu_util_pct": probe.get("mean_gpu_util_pct", ""),
            "mean_power_w": probe.get("mean_power_w", ""),
            "row_root": str(row_root),
        }
        result_row["next_action"] = _phase0_next_action(result_row)
        result_row["recommended_stage"] = NEXT_ACTION_STAGE.get(result_row["next_action"], "")
        rows.append(result_row)
    return rows


def _phase0_baselines(
    output_root: Path,
    *,
    memory_limit_gb: float,
    step_cv_limit_pct: float,
    max_drop_rate: float,
) -> dict[tuple[str, int], dict[str, Any]]:
    baselines: dict[tuple[str, int], dict[str, Any]] = {}
    for row in check_phase0(
        output_root,
        memory_limit_gb=memory_limit_gb,
        step_cv_limit_pct=step_cv_limit_pct,
        max_drop_rate=max_drop_rate,
    ):
        num_experts = int(_float_or_none(row.get("num_experts")) or 0)
        baselines[(str(row.get("scale_label", "")), num_experts)] = row
    return baselines


def _phase1_optimization_status(
    *,
    health_status: str,
    baseline_row: dict[str, Any] | None,
    proposal_mfu: float | None,
    improvement_pct: float | None,
    min_improvement_pct: float,
) -> tuple[str, str, str]:
    if baseline_row is None:
        return "review", "missing_phase0_baseline", "collect_baseline_before_decision"
    if str(baseline_row.get("gate_status", "")) != "pass":
        return "fail", f"phase0_baseline_gate_status={baseline_row.get('gate_status', '')}", "fix_baseline_before_tuning"
    if health_status != "pass":
        return "fail", f"phase1_health_status={health_status}", "reject_or_fix_local_row"
    target = NEAR_TERM_MFU_GATES.get(("thesis_b", 32), 20.0)
    if proposal_mfu is not None and proposal_mfu >= target:
        return "pass", f"near_term_mfu_target_met={target}", "candidate_for_lock_or_profile"
    if improvement_pct is not None and improvement_pct >= min_improvement_pct:
        return "pass", f"throughput_improvement_pct={round(improvement_pct, 3)}", "candidate_for_nsys_local_check"
    return (
        "fail",
        f"throughput_improvement_pct={round(improvement_pct or 0.0, 3)} below {min_improvement_pct}",
        "local_mbs_gbs_not_effective_try_next_controlled_path",
    )


def check_phase1(
    output_root: Path,
    *,
    memory_limit_gb: float = 84.0,
    step_cv_limit_pct: float = DEFAULT_STEP_CV_LIMIT_PCT,
    max_drop_rate: float = DEFAULT_MAX_DROP_RATE,
    min_improvement_pct: float = 5.0,
) -> list[dict[str, Any]]:
    baselines = _phase0_baselines(
        output_root,
        memory_limit_gb=memory_limit_gb,
        step_cv_limit_pct=step_cv_limit_pct,
        max_drop_rate=max_drop_rate,
    )
    baseline = baselines.get(("thesis_b", 32))
    rows: list[dict[str, Any]] = []
    for planned in _planned_rows(output_root, PHASE1_B_E32_LOCAL):
        row_root = _row_root(output_root, planned)
        probe = _load_probe_result(row_root)
        drop_metrics = _merged_drop_metrics(probe, row_root)
        probe = {**probe, **drop_metrics}
        num_experts = int(_float_or_none(planned.get("num_experts")) or 0)
        health_status, health_notes = _phase0_status(
            probe,
            num_experts=num_experts,
            memory_limit_gb=memory_limit_gb,
            step_cv_limit_pct=step_cv_limit_pct,
            max_drop_rate=max_drop_rate,
            dropless_config_proven=_dropless_config_proven(row_root),
            min_steps_counted=_int_or_zero(probe.get("throughput_window_size")),
        )
        proposal_mfu = _float_or_none(probe.get("proposal_mfu_pct_of_peak"))
        median_tps_gpu = _float_or_none(probe.get("median_tokens_per_second_per_gpu"))
        baseline_tps_gpu = _float_or_none(baseline.get("median_tokens_per_second_per_gpu")) if baseline else None
        baseline_mfu = _float_or_none(baseline.get("proposal_mfu_pct_of_peak")) if baseline else None
        improvement_pct = None
        if median_tps_gpu is not None and baseline_tps_gpu is not None and baseline_tps_gpu > 0:
            improvement_pct = 100.0 * (median_tps_gpu / baseline_tps_gpu - 1.0)
        mfu_delta_pct_points = None
        if proposal_mfu is not None and baseline_mfu is not None:
            mfu_delta_pct_points = proposal_mfu - baseline_mfu
        optimization_status, optimization_notes, next_action = _phase1_optimization_status(
            health_status=health_status,
            baseline_row=baseline,
            proposal_mfu=proposal_mfu,
            improvement_pct=improvement_pct,
            min_improvement_pct=min_improvement_pct,
        )
        rows.append(
            {
                "stage": PHASE1_B_E32_LOCAL,
                "variant_label": planned.get("variant_label", ""),
                "scale_label": planned.get("scale_label", ""),
                "num_experts": planned.get("num_experts", ""),
                "num_gpus": planned.get("num_gpus", ""),
                "probe_status": probe.get("status", "missing_probe_result"),
                "health_status": health_status,
                "health_notes": health_notes,
                "optimization_status": optimization_status,
                "optimization_notes": optimization_notes,
                "steps_counted": probe.get("steps_counted", ""),
                "throughput_window_size": probe.get("throughput_window_size", ""),
                "proposal_mfu_pct_of_peak": probe.get("proposal_mfu_pct_of_peak", ""),
                "baseline_proposal_mfu_pct_of_peak": baseline_mfu if baseline_mfu is not None else "",
                "mfu_delta_pct_points": round(mfu_delta_pct_points, 3) if mfu_delta_pct_points is not None else "",
                "median_tokens_per_second_per_gpu": probe.get("median_tokens_per_second_per_gpu", ""),
                "baseline_median_tokens_per_second_per_gpu": (
                    baseline_tps_gpu if baseline_tps_gpu is not None else ""
                ),
                "throughput_improvement_pct": round(improvement_pct, 3) if improvement_pct is not None else "",
                "p90_step_ms": probe.get("p90_step_ms", ""),
                "p99_step_ms": probe.get("p99_step_ms", ""),
                "step_time_cv_pct": probe.get("step_time_cv_pct", ""),
                "max_reserved_gb": probe.get("max_reserved_gb", ""),
                "drop_metric_lines": probe.get("drop_metric_lines", ""),
                "max_dropped_assignment_rate": probe.get("max_dropped_assignment_rate", ""),
                "max_tokens_with_zero_kept_experts": probe.get("max_tokens_with_zero_kept_experts", ""),
                "dropless_config_proven": _dropless_config_proven(row_root),
                "mean_gpu_util_pct": probe.get("mean_gpu_util_pct", ""),
                "mean_power_w": probe.get("mean_power_w", ""),
                "next_action": next_action,
                "row_root": str(row_root),
            }
        )
    return rows


def _phase2_optimization_status(
    *,
    health_status: str,
    baseline_row: dict[str, Any] | None,
    proposal_mfu: float | None,
    improvement_pct: float | None,
    scale: str,
    num_experts: int,
    min_improvement_pct: float,
) -> tuple[str, str, str]:
    if baseline_row is None:
        return "review", "missing_phase0_baseline", "collect_baseline_before_decision"
    baseline_gate = str(baseline_row.get("gate_status", ""))
    if baseline_gate != "pass":
        return "fail", f"phase0_baseline_gate_status={baseline_gate}", "fix_baseline_before_tuning"
    if health_status != "pass":
        return "fail", f"phase2_health_status={health_status}", "reject_or_fix_overlap_row"

    target = NEAR_TERM_MFU_GATES.get((scale, num_experts))
    if target is not None and proposal_mfu is not None and proposal_mfu >= target:
        return "pass", f"near_term_mfu_target_met={target}", "candidate_for_lock_or_profile"
    if improvement_pct is not None and improvement_pct >= min_improvement_pct:
        return "pass", f"throughput_improvement_pct={round(improvement_pct, 3)}", "candidate_for_nsys_overlap_check"
    return (
        "fail",
        f"throughput_improvement_pct={round(improvement_pct or 0.0, 3)} below {min_improvement_pct}",
        "overlap_not_effective_try_next_controlled_path",
    )


def check_phase2(
    output_root: Path,
    *,
    memory_limit_gb: float = 84.0,
    step_cv_limit_pct: float = DEFAULT_STEP_CV_LIMIT_PCT,
    max_drop_rate: float = DEFAULT_MAX_DROP_RATE,
    min_improvement_pct: float = 10.0,
) -> list[dict[str, Any]]:
    baselines = _phase0_baselines(
        output_root,
        memory_limit_gb=memory_limit_gb,
        step_cv_limit_pct=step_cv_limit_pct,
        max_drop_rate=max_drop_rate,
    )
    rows: list[dict[str, Any]] = []
    for phase2_stage in PHASE2_STAGES:
        for planned in _planned_rows(output_root, phase2_stage):
            row_root = _row_root(output_root, planned)
            probe = _load_probe_result(row_root)
            drop_metrics = _merged_drop_metrics(probe, row_root)
            probe = {**probe, **drop_metrics}
            num_experts = int(_float_or_none(planned.get("num_experts")) or 0)
            scale = planned.get("scale_label", "")
            health_status, health_notes = _phase0_status(
                probe,
                num_experts=num_experts,
                memory_limit_gb=memory_limit_gb,
                step_cv_limit_pct=step_cv_limit_pct,
                max_drop_rate=max_drop_rate,
                dropless_config_proven=_dropless_config_proven(row_root),
                min_steps_counted=_int_or_zero(probe.get("throughput_window_size")),
            )
            baseline = baselines.get((scale, num_experts))
            proposal_mfu = _float_or_none(probe.get("proposal_mfu_pct_of_peak"))
            median_tps_gpu = _float_or_none(probe.get("median_tokens_per_second_per_gpu"))
            baseline_tps_gpu = _float_or_none(baseline.get("median_tokens_per_second_per_gpu")) if baseline else None
            baseline_mfu = _float_or_none(baseline.get("proposal_mfu_pct_of_peak")) if baseline else None
            improvement_pct = None
            if median_tps_gpu is not None and baseline_tps_gpu is not None and baseline_tps_gpu > 0:
                improvement_pct = 100.0 * (median_tps_gpu / baseline_tps_gpu - 1.0)
            mfu_delta_pct_points = None
            if proposal_mfu is not None and baseline_mfu is not None:
                mfu_delta_pct_points = proposal_mfu - baseline_mfu
            optimization_status, optimization_notes, next_action = _phase2_optimization_status(
                health_status=health_status,
                baseline_row=baseline,
                proposal_mfu=proposal_mfu,
                improvement_pct=improvement_pct,
                scale=scale,
                num_experts=num_experts,
                min_improvement_pct=min_improvement_pct,
            )
            rows.append(
                {
                    "stage": phase2_stage,
                    "variant_label": planned.get("variant_label", ""),
                    "scale_label": scale,
                    "num_experts": planned.get("num_experts", ""),
                    "num_gpus": planned.get("num_gpus", ""),
                    "probe_status": probe.get("status", "missing_probe_result"),
                    "health_status": health_status,
                    "health_notes": health_notes,
                    "optimization_status": optimization_status,
                    "optimization_notes": optimization_notes,
                    "steps_counted": probe.get("steps_counted", ""),
                    "throughput_window_size": probe.get("throughput_window_size", ""),
                    "proposal_mfu_pct_of_peak": probe.get("proposal_mfu_pct_of_peak", ""),
                    "baseline_proposal_mfu_pct_of_peak": baseline_mfu if baseline_mfu is not None else "",
                    "mfu_delta_pct_points": round(mfu_delta_pct_points, 3) if mfu_delta_pct_points is not None else "",
                    "median_tokens_per_second_per_gpu": probe.get("median_tokens_per_second_per_gpu", ""),
                    "baseline_median_tokens_per_second_per_gpu": (
                        baseline_tps_gpu if baseline_tps_gpu is not None else ""
                    ),
                    "throughput_improvement_pct": round(improvement_pct, 3) if improvement_pct is not None else "",
                    "p90_step_ms": probe.get("p90_step_ms", ""),
                    "p99_step_ms": probe.get("p99_step_ms", ""),
                    "step_time_cv_pct": probe.get("step_time_cv_pct", ""),
                    "max_reserved_gb": probe.get("max_reserved_gb", ""),
                    "drop_metric_lines": probe.get("drop_metric_lines", ""),
                    "max_dropped_assignment_rate": probe.get("max_dropped_assignment_rate", ""),
                    "max_tokens_with_zero_kept_experts": probe.get("max_tokens_with_zero_kept_experts", ""),
                    "dropless_config_proven": _dropless_config_proven(row_root),
                    "mean_gpu_util_pct": probe.get("mean_gpu_util_pct", ""),
                    "mean_power_w": probe.get("mean_power_w", ""),
                    "next_action": next_action,
                    "row_root": str(row_root),
                }
            )
    return rows


def _phase3_references(output_root: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Return reference rows even when the reference is known memory-gated."""
    return _phase0_baselines(
        output_root,
        memory_limit_gb=10_000.0,
        step_cv_limit_pct=DEFAULT_STEP_CV_LIMIT_PCT,
        max_drop_rate=DEFAULT_MAX_DROP_RATE,
    )


def _phase3_optimization_status(
    *,
    health_status: str,
    reference_row: dict[str, Any] | None,
    proposal_mfu: float | None,
    improvement_pct: float | None,
    scale: str,
    num_experts: int,
    min_improvement_pct: float,
) -> tuple[str, str, str]:
    if reference_row is None:
        return "review", "missing_phase0_reference", "collect_reference_before_decision"
    if health_status != "pass":
        return "fail", f"phase3_health_status={health_status}", "reject_or_refine_phase3_row"
    target = NEAR_TERM_MFU_GATES.get((scale, num_experts))
    if target is not None and proposal_mfu is not None and proposal_mfu >= target:
        return "pass", f"near_term_mfu_target_met={target}", "candidate_for_clean_confirmation_or_budget"
    if improvement_pct is not None and improvement_pct >= min_improvement_pct:
        return "pass", f"throughput_improvement_pct={round(improvement_pct, 3)}", "candidate_for_profile_or_followup"
    return (
        "fail",
        f"throughput_improvement_pct={round(improvement_pct or 0.0, 3)} below {min_improvement_pct}",
        "phase3_row_not_effective_try_next_controlled_path",
    )


def check_phase3(
    output_root: Path,
    *,
    memory_limit_gb: float = 84.0,
    step_cv_limit_pct: float = DEFAULT_STEP_CV_LIMIT_PCT,
    max_drop_rate: float = DEFAULT_MAX_DROP_RATE,
    min_improvement_pct: float = 10.0,
    stages: tuple[str, ...] = PHASE3_STAGES,
) -> list[dict[str, Any]]:
    references = _phase3_references(output_root)
    rows: list[dict[str, Any]] = []
    for phase3_stage in stages:
        for planned in _planned_rows(output_root, phase3_stage):
            row_root = _row_root(output_root, planned)
            probe = _load_probe_result(row_root)
            drop_metrics = _merged_drop_metrics(probe, row_root)
            probe = {**probe, **drop_metrics}
            num_experts = int(_float_or_none(planned.get("num_experts")) or 0)
            scale = planned.get("scale_label", "")
            health_status, health_notes = _phase0_status(
                probe,
                num_experts=num_experts,
                memory_limit_gb=memory_limit_gb,
                step_cv_limit_pct=step_cv_limit_pct,
                max_drop_rate=max_drop_rate,
                dropless_config_proven=_dropless_config_proven(row_root),
                min_steps_counted=_int_or_zero(probe.get("throughput_window_size")),
            )
            reference = references.get((scale, num_experts))
            proposal_mfu = _float_or_none(probe.get("proposal_mfu_pct_of_peak"))
            median_tps_gpu = _float_or_none(probe.get("median_tokens_per_second_per_gpu"))
            reference_tps_gpu = _float_or_none(reference.get("median_tokens_per_second_per_gpu")) if reference else None
            reference_mfu = _float_or_none(reference.get("proposal_mfu_pct_of_peak")) if reference else None
            improvement_pct = None
            if median_tps_gpu is not None and reference_tps_gpu is not None and reference_tps_gpu > 0:
                improvement_pct = 100.0 * (median_tps_gpu / reference_tps_gpu - 1.0)
            mfu_delta_pct_points = None
            if proposal_mfu is not None and reference_mfu is not None:
                mfu_delta_pct_points = proposal_mfu - reference_mfu
            optimization_status, optimization_notes, next_action = _phase3_optimization_status(
                health_status=health_status,
                reference_row=reference,
                proposal_mfu=proposal_mfu,
                improvement_pct=improvement_pct,
                scale=scale,
                num_experts=num_experts,
                min_improvement_pct=min_improvement_pct,
            )
            rows.append(
                {
                    "stage": phase3_stage,
                    "variant_label": planned.get("variant_label", ""),
                    "scale_label": scale,
                    "num_experts": planned.get("num_experts", ""),
                    "num_gpus": planned.get("num_gpus", ""),
                    "probe_status": probe.get("status", "missing_probe_result"),
                    "health_status": health_status,
                    "health_notes": health_notes,
                    "optimization_status": optimization_status,
                    "optimization_notes": optimization_notes,
                    "steps_counted": probe.get("steps_counted", ""),
                    "throughput_window_size": probe.get("throughput_window_size", ""),
                    "proposal_mfu_pct_of_peak": probe.get("proposal_mfu_pct_of_peak", ""),
                    "reference_proposal_mfu_pct_of_peak": reference_mfu if reference_mfu is not None else "",
                    "mfu_delta_pct_points": round(mfu_delta_pct_points, 3) if mfu_delta_pct_points is not None else "",
                    "median_tokens_per_second_per_gpu": probe.get("median_tokens_per_second_per_gpu", ""),
                    "reference_median_tokens_per_second_per_gpu": (
                        reference_tps_gpu if reference_tps_gpu is not None else ""
                    ),
                    "throughput_improvement_pct": round(improvement_pct, 3) if improvement_pct is not None else "",
                    "p90_step_ms": probe.get("p90_step_ms", ""),
                    "p99_step_ms": probe.get("p99_step_ms", ""),
                    "step_time_cv_pct": probe.get("step_time_cv_pct", ""),
                    "max_reserved_gb": probe.get("max_reserved_gb", ""),
                    "drop_metric_lines": probe.get("drop_metric_lines", ""),
                    "max_dropped_assignment_rate": probe.get("max_dropped_assignment_rate", ""),
                    "max_tokens_with_zero_kept_experts": probe.get("max_tokens_with_zero_kept_experts", ""),
                    "dropless_config_proven": _dropless_config_proven(row_root),
                    "mean_gpu_util_pct": probe.get("mean_gpu_util_pct", ""),
                    "mean_power_w": probe.get("mean_power_w", ""),
                    "next_action": next_action,
                    "row_root": str(row_root),
                }
            )
    return rows


def _write_markdown(path: Path, title: str, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text(f"# {title}\n\nNo rows found.\n", encoding="utf-8")
        return
    columns = [key for key in rows[0] if key not in {"row_root", "transport_notes"}]
    lines = [f"# {title}", ""]
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join("---" for _ in columns) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _print_rows(rows: list[dict[str, Any]], *, status_key: str) -> None:
    for row in rows:
        print(
            "{stage} {variant}: {status} probe={probe} mfu={mfu} tok/s/GPU={tok} mem={mem} "
            "next={next_action} recommended_stage={recommended_stage}".format(
                stage=row.get("stage", ""),
                variant=row.get("variant_label", ""),
                status=row.get(status_key, ""),
                probe=row.get("probe_status", ""),
                mfu=row.get("proposal_mfu_pct_of_peak", ""),
                tok=row.get("median_tokens_per_second_per_gpu", ""),
                mem=row.get("max_reserved_gb", ""),
                next_action=row.get("next_action", ""),
                recommended_stage=row.get("recommended_stage", ""),
            )
        )


def _print_phase2_rows(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        print(
            "{stage} {variant}: health={health} optimization={optimization} mfu={mfu} "
            "baseline_mfu={baseline_mfu} delta={delta} tok/s/GPU={tok} "
            "improvement={improvement}% mem={mem} next={next_action}".format(
                stage=row.get("stage", ""),
                variant=row.get("variant_label", ""),
                health=row.get("health_status", ""),
                optimization=row.get("optimization_status", ""),
                mfu=row.get("proposal_mfu_pct_of_peak", ""),
                baseline_mfu=row.get("baseline_proposal_mfu_pct_of_peak", ""),
                delta=row.get("mfu_delta_pct_points", ""),
                tok=row.get("median_tokens_per_second_per_gpu", ""),
                improvement=row.get("throughput_improvement_pct", ""),
                mem=row.get("max_reserved_gb", ""),
                next_action=row.get("next_action", ""),
            )
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument(
        "--phase",
        choices=[
            "phase-minus1",
            "phase0",
            "phase1",
            "phase2",
            "phase3",
            "phase3-fp8",
            "phase3e-ep4-mbs8",
            "phase4",
            "phase4b",
            "phase4c",
            "all",
        ],
        default="all",
    )
    parser.add_argument("--memory-limit-gb", type=float, default=84.0)
    parser.add_argument("--step-cv-limit-pct", type=float, default=DEFAULT_STEP_CV_LIMIT_PCT)
    parser.add_argument("--max-drop-rate", type=float, default=DEFAULT_MAX_DROP_RATE)
    parser.add_argument("--min-phase2-improvement-pct", type=float, default=10.0)
    args = parser.parse_args()

    analysis = args.output_root / "analysis"
    exit_code = 0
    if args.phase in {"phase-minus1", "all"}:
        rows = check_phase_minus1(args.output_root)
        _write_csv(analysis / "h100_moe_phase_minus1_transport_check.csv", rows)
        _write_markdown(analysis / "h100_moe_phase_minus1_transport_check.md", "H100 MoE Phase -1 Transport Check", rows)
        _print_rows(rows, status_key="transport_status")
        if any(row.get("transport_status") != "pass" or row.get("probe_status") != "ok" for row in rows):
            exit_code = 1
    if args.phase in {"phase0", "all"}:
        rows = check_phase0(
            args.output_root,
            memory_limit_gb=args.memory_limit_gb,
            step_cv_limit_pct=args.step_cv_limit_pct,
            max_drop_rate=args.max_drop_rate,
        )
        _write_csv(analysis / "h100_moe_phase0_clean_baseline_check.csv", rows)
        _write_markdown(analysis / "h100_moe_phase0_clean_baseline_check.md", "H100 MoE Phase 0 Clean Baseline Check", rows)
        _print_rows(rows, status_key="gate_status")
        if any(row.get("gate_status") != "pass" for row in rows):
            exit_code = 1
    if args.phase in {"phase1", "all"}:
        rows = check_phase1(
            args.output_root,
            memory_limit_gb=args.memory_limit_gb,
            step_cv_limit_pct=args.step_cv_limit_pct,
            max_drop_rate=args.max_drop_rate,
        )
        _write_csv(analysis / "h100_moe_phase1_b_e32_local_check.csv", rows)
        _write_markdown(analysis / "h100_moe_phase1_b_e32_local_check.md", "H100 MoE Phase 1 B/E32 Local Check", rows)
        _print_phase2_rows(rows)
        if any(row.get("health_status") != "pass" or row.get("optimization_status") != "pass" for row in rows):
            exit_code = 1
    if args.phase in {"phase2", "all"}:
        rows = check_phase2(
            args.output_root,
            memory_limit_gb=args.memory_limit_gb,
            step_cv_limit_pct=args.step_cv_limit_pct,
            max_drop_rate=args.max_drop_rate,
            min_improvement_pct=args.min_phase2_improvement_pct,
        )
        _write_csv(analysis / "h100_moe_phase2_ep_overlap_check.csv", rows)
        _write_markdown(analysis / "h100_moe_phase2_ep_overlap_check.md", "H100 MoE Phase 2 EP Overlap Check", rows)
        _print_phase2_rows(rows)
        if any(row.get("health_status") != "pass" or row.get("optimization_status") != "pass" for row in rows):
            exit_code = 1
    if args.phase in {"phase3", "all"}:
        rows = check_phase3(
            args.output_root,
            memory_limit_gb=args.memory_limit_gb,
            step_cv_limit_pct=args.step_cv_limit_pct,
            max_drop_rate=args.max_drop_rate,
            min_improvement_pct=args.min_phase2_improvement_pct,
        )
        _write_csv(analysis / "h100_moe_phase3_followup_check.csv", rows)
        _write_markdown(analysis / "h100_moe_phase3_followup_check.md", "H100 MoE Phase 3 Follow-up Check", rows)
        _print_phase2_rows(rows)
        if any(row.get("health_status") != "pass" or row.get("optimization_status") != "pass" for row in rows):
            exit_code = 1
    if args.phase in {"phase3-fp8"}:
        rows = check_phase3(
            args.output_root,
            memory_limit_gb=args.memory_limit_gb,
            step_cv_limit_pct=args.step_cv_limit_pct,
            max_drop_rate=args.max_drop_rate,
            min_improvement_pct=args.min_phase2_improvement_pct,
            stages=(PHASE3_D_E32_FP8_MEMORY_PROBE,),
        )
        _write_csv(analysis / "h100_moe_phase3_d_e32_fp8_memory_probe_check.csv", rows)
        _write_markdown(
            analysis / "h100_moe_phase3_d_e32_fp8_memory_probe_check.md",
            "H100 MoE Phase 3 D/E32 FP8 Memory Probe Check",
            rows,
        )
        _print_phase2_rows(rows)
        if any(row.get("health_status") != "pass" or row.get("optimization_status") != "pass" for row in rows):
            exit_code = 1
    if args.phase in {"phase3e-ep4-mbs8"}:
        rows = check_phase3(
            args.output_root,
            memory_limit_gb=args.memory_limit_gb,
            step_cv_limit_pct=args.step_cv_limit_pct,
            max_drop_rate=args.max_drop_rate,
            min_improvement_pct=args.min_phase2_improvement_pct,
            stages=(PHASE3E_D_E32_EP4_MBS8_PRECISION_PROBE,),
        )
        _write_csv(analysis / "h100_moe_phase3e_d_e32_ep4_mbs8_precision_probe_check.csv", rows)
        _write_markdown(
            analysis / "h100_moe_phase3e_d_e32_ep4_mbs8_precision_probe_check.md",
            "H100 MoE Phase 3E D/E32 EP4 MBS8 Precision Probe Check",
            rows,
        )
        _print_phase2_rows(rows)
        if any(row.get("health_status") != "pass" or row.get("optimization_status") != "pass" for row in rows):
            exit_code = 1
    if args.phase in {"phase4"}:
        rows = check_phase0(
            args.output_root,
            stage=PHASE4_MISSING_LOCK_ROWS,
            memory_limit_gb=args.memory_limit_gb,
            step_cv_limit_pct=args.step_cv_limit_pct,
            max_drop_rate=args.max_drop_rate,
        )
        _write_csv(analysis / "h100_moe_phase4_missing_lock_rows_check.csv", rows)
        _write_markdown(
            analysis / "h100_moe_phase4_missing_lock_rows_check.md",
            "H100 MoE Phase 4 Missing Lock Rows Check",
            rows,
        )
        _print_rows(rows, status_key="gate_status")
        if any(row.get("gate_status") != "pass" for row in rows):
            exit_code = 1
    if args.phase in {"phase4b"}:
        rows = check_phase0(
            args.output_root,
            stage=PHASE4B_MISSING_LOCK_REFINE,
            memory_limit_gb=args.memory_limit_gb,
            step_cv_limit_pct=args.step_cv_limit_pct,
            max_drop_rate=args.max_drop_rate,
        )
        _write_csv(analysis / "h100_moe_phase4b_missing_lock_refine_check.csv", rows)
        _write_markdown(
            analysis / "h100_moe_phase4b_missing_lock_refine_check.md",
            "H100 MoE Phase 4B Missing Lock Refine Check",
            rows,
        )
        _print_rows(rows, status_key="gate_status")
        if any(row.get("gate_status") != "pass" for row in rows):
            exit_code = 1
    if args.phase in {"phase4c"}:
        rows = check_phase0(
            args.output_root,
            stage=PHASE4C_DENSE_E4_CLEANUP,
            memory_limit_gb=args.memory_limit_gb,
            step_cv_limit_pct=args.step_cv_limit_pct,
            max_drop_rate=args.max_drop_rate,
        )
        _write_csv(analysis / "h100_moe_phase4c_dense_e4_cleanup_check.csv", rows)
        _write_markdown(
            analysis / "h100_moe_phase4c_dense_e4_cleanup_check.md",
            "H100 MoE Phase 4C Dense/E4 Cleanup Check",
            rows,
        )
        _print_rows(rows, status_key="gate_status")
        if any(row.get("gate_status") != "pass" for row in rows):
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
