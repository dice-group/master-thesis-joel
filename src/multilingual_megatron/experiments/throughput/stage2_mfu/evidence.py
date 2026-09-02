"""Fail-closed training-log and profiler evidence analysis."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import statistics
from typing import Any, Callable, Sequence

from .common import json_dump, now, phase_root
from .metrics import (
    parse_iteration_records,
    parse_memory,
    percentile,
    stable_plateau,
)
from .nsight import analyze_sqlite, select_bottleneck


DROP_RE = re.compile(
    r"\[moe_token_drop\].*?dropped_assignment_rate:\s*([0-9.]+).*?"
    r"tokens_with_zero_kept_experts:\s*([0-9.]+)",
    re.I,
)
FUSED_GUARD = "TEGroupedMLP with_fused_impl=True has_fused_forward=True"
MOE_ACT_RECOMPUTE_GUARD = "activation_recompute=True activation_recompute_api=True"
FUSED_MOE_ACT_CHECKPOINT_GUARD = (
    "[study_te_fused_moe_act] checkpoint_active=True with_fused_impl=True activation_recompute=True"
)
P2P_BATCH_SYNC_DISABLED_GUARD = (
    "[study_p2p_runtime] batch_p2p_comm=True batch_p2p_sync=False overlap_p2p_comm=False"
)
LAYERNORM_RECOMPUTE_GUARD = (
    "layernorm_recompute=True available_layernorm_paths_recomputed=True"
)
CUDA_GRAPH_CAPTURE_GUARD = "Start CUDA Graphs capture"
ERROR_MARKERS = (
    "out of memory",
    "traceback (most recent call last)",
    "childfailederror",
    "segmentation fault",
    "floatingpointerror",
)
NCCL_VERSION_RE = re.compile(r"NCCL version\s+(\d+\.\d+\.\d+)", re.I)


def summarize_records(profile: dict[str, Any], phase: dict[str, Any], records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {}
    elapsed = [item["elapsed_ms"] for item in records]
    median_ms = statistics.median(elapsed)
    mean_ms = statistics.mean(elapsed)
    effective_global_batch_size = int(
        phase.get("overrides", {}).get(
            "train.global_batch_size", profile["frozen_contract"]["global_batch_size"]
        )
    )
    total_tokens = effective_global_batch_size * int(profile["frozen_contract"]["seq_length"])
    tokens_per_second = total_tokens / (median_ms / 1000.0)
    logical_flops = 6.0 * int(profile["frozen_contract"]["active_parameters"]) * tokens_per_second
    denominator = (
        int(profile["slurm"]["nodes"])
        * int(profile["slurm"]["gpus_per_node"])
        * float(profile["peak_tflops_per_gpu"])
        * 1e12
    )
    return {
        "first_iteration": records[0]["iteration"],
        "last_iteration": records[-1]["iteration"],
        "records": len(records),
        "median_step_ms": median_ms,
        "mean_step_ms": mean_ms,
        "p90_step_ms": percentile(elapsed, 0.90),
        "p99_step_ms": percentile(elapsed, 0.99),
        "step_time_cv_pct": statistics.pstdev(elapsed) / mean_ms * 100 if len(elapsed) > 1 else 0.0,
        "aggregate_tokens_per_second": tokens_per_second,
        "logical_6n_mfu_pct": logical_flops / denominator * 100,
        "reported_tflops_per_gpu_median": statistics.median(
            item["reported_tflops_per_gpu"] for item in records
        ),
    }


def summarize_phase(profile: dict[str, Any], phase_name: str) -> dict[str, Any]:
    phase = profile["phases"][phase_name]
    logs = sorted((phase_root(profile, phase_name) / "logs").glob("*.log"))
    text = "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in logs)
    if phase["kind"] == "deepep_subgroup_preflight":
        records = []
        for line in text.splitlines():
            if "DEEPEP_MCORE_SUBGROUP_" not in line:
                continue
            try:
                payload = json.loads(line[line.index("{") :])
            except (ValueError, json.JSONDecodeError):
                continue
            if payload.get("event") in {
                "DEEPEP_MCORE_SUBGROUP_PASS",
                "DEEPEP_MCORE_SUBGROUP_FAIL",
            }:
                records.append(payload)
        by_rank = {int(item["rank"]): item for item in records}
        expected_ranks = int(phase["ntasks"])
        expected_rank_set = set(range(expected_ranks))
        error_markers = [marker for marker in ERROR_MARKERS if marker in text.lower()]
        per_record_ok = all(
            item.get("event") == "DEEPEP_MCORE_SUBGROUP_PASS"
            and item.get("group_is_world") is False
            and int(item.get("group_size", 0)) == expected_ranks
            and int(item.get("group_rank", -1)) == rank
            and item.get("ep_reuse_nccl_comm") == "0"
            and item.get("deepep_comm_managed") is True
            and item.get("buffer_class") == "ElasticCompatBuffer"
            and int(item.get("runtime_nccl_version", 0)) == 23007
            and int(item.get("num_rdma_ranks", 0)) == 2
            and int(item.get("num_nvlink_ranks", 0)) == 4
            and int(item.get("num_scaleout_ranks", 0)) == 2
            and int(item.get("num_scaleup_ranks", 0)) == 4
            and float(item.get("forward_max_abs_error", 1.0)) == 0.0
            and item.get("x_grad_finite") is True
            and item.get("router_grad_finite") is True
            and int(item.get("tokens_per_expert_sum", 0)) == 128
            for rank, item in by_rank.items()
        )
        valid = (
            len(records) == expected_ranks
            and set(by_rank) == expected_rank_set
            and per_record_ok
            and not error_markers
        )
        result = {
            "valid": valid,
            "throughput_evidence": False,
            "passing_ranks": sum(
                item.get("event") == "DEEPEP_MCORE_SUBGROUP_PASS" for item in records
            ),
            "expected_ranks": expected_ranks,
            "unique_ranks": sorted(by_rank),
            "distinct_subgroup": bool(records)
            and all(item.get("group_is_world") is False for item in records),
            "managed_deepep_communicator": bool(records)
            and all(item.get("deepep_comm_managed") is True for item in records),
            "runtime_error_markers": error_markers,
            "records": records,
            "log_files": [str(path) for path in logs],
        }
        json_dump(phase_root(profile, phase_name) / "metrics.json", result)
        return result

    records = parse_iteration_records(text, warmup_iters=int(phase.get("warmup_iters", 0)))
    all_records = parse_iteration_records(text)
    finite = bool(all_records) and all(
        math.isfinite(item["loss"]) and math.isfinite(item["grad_norm"]) for item in all_records
    )
    complete = bool(all_records) and all_records[-1]["iteration"] >= int(phase["train_iters"])
    clean = bool(all_records) and all(item["skipped"] == 0 and item["nan"] == 0 for item in all_records)
    lowered = text.lower()
    error_markers = [marker for marker in ERROR_MARKERS if marker in lowered]
    error_markers.extend(
        str(marker).lower()
        for marker in phase.get("forbidden_log_markers", [])
        if str(marker).lower() in lowered
    )
    expected_guards = int(profile["acceptance"]["expected_fused_guard_count"])
    guard_count = text.count(FUSED_GUARD)
    moe_act_guard_count = text.count(MOE_ACT_RECOMPUTE_GUARD)
    moe_act_guard_ok = (
        not phase.get("requires_moe_act_recompute_evidence")
        or moe_act_guard_count >= expected_guards
    )
    fused_moe_act_checkpoint_guard_count = text.count(FUSED_MOE_ACT_CHECKPOINT_GUARD)
    fused_moe_act_checkpoint_guard_ok = (
        not phase.get("requires_fused_moe_act_checkpoint_evidence")
        or fused_moe_act_checkpoint_guard_count >= expected_guards
    )
    p2p_batch_sync_guard_count = text.count(P2P_BATCH_SYNC_DISABLED_GUARD)
    expected_p2p_batch_sync_guards = int(phase.get("expected_p2p_batch_sync_guard_count", 1))
    p2p_batch_sync_guard_ok = (
        not phase.get("requires_p2p_batch_sync_disabled_evidence")
        or p2p_batch_sync_guard_count >= expected_p2p_batch_sync_guards
    )
    layernorm_guard_count = text.count(LAYERNORM_RECOMPUTE_GUARD)
    layernorm_guard_ok = (
        not phase.get("requires_layernorm_recompute_evidence")
        or layernorm_guard_count >= expected_guards
    )
    cuda_graph_capture_guard_count = text.count(CUDA_GRAPH_CAPTURE_GUARD)
    expected_cuda_graph_capture_guards = int(
        phase.get("expected_cuda_graph_capture_guard_count", 0)
    )
    cuda_graph_capture_guard_ok = (
        not phase.get("requires_cuda_graph_capture_evidence")
        or cuda_graph_capture_guard_count >= expected_cuda_graph_capture_guards
    )
    memory = parse_memory(text)
    drop_records = [(float(rate), float(zero)) for rate, zero in DROP_RE.findall(text)]
    drop_health = {
        "records": len(drop_records),
        "max_dropped_assignment_rate": max((item[0] for item in drop_records), default=None),
        "max_tokens_with_zero_kept_experts": max((item[1] for item in drop_records), default=None),
    }
    drop_policy = str(
        phase.get(
            "token_drop_policy",
            "zero" if phase.get("requires_drop_evidence") else "not_required",
        )
    )
    if drop_policy == "zero":
        drop_ok = (
            bool(drop_records)
            and drop_health["max_dropped_assignment_rate"] == 0.0
            and drop_health["max_tokens_with_zero_kept_experts"] == 0.0
        )
    elif drop_policy == "allow_measured":
        max_rate = float(phase.get("max_dropped_assignment_rate", 1.0))
        drop_ok = (
            bool(drop_records)
            and drop_health["max_dropped_assignment_rate"] is not None
            and drop_health["max_dropped_assignment_rate"] <= max_rate
            and drop_health["max_tokens_with_zero_kept_experts"] == 0.0
        )
    elif drop_policy == "not_required":
        drop_ok = True
    else:
        raise ValueError(f"unsupported token_drop_policy: {drop_policy}")
    nccl_logs = sorted(phase_root(profile, phase_name).glob("nccl_*.log"))
    nccl_text = "\n".join(
        path.read_text(encoding="utf-8", errors="replace") for path in nccl_logs
    )
    nccl_versions = sorted(set(NCCL_VERSION_RE.findall(nccl_text)))
    required_nccl_version = phase.get("requires_runtime_nccl_version")
    required_nccl_records = int(phase.get("required_runtime_nccl_records", 1))
    nccl_record_count = len(NCCL_VERSION_RE.findall(nccl_text))
    nccl_runtime_ok = (
        not required_nccl_version
        or (
            str(required_nccl_version) in nccl_versions
            and nccl_record_count >= required_nccl_records
        )
    )
    gpu_capacity = float(profile["gpu_memory_gib"])
    headroom = (
        gpu_capacity - memory["max_reserved_gib"]
        if memory["max_reserved_gib"] is not None
        else None
    )
    plateau = stable_plateau(
        records,
        log_interval=int(phase["log_interval"]),
        window_steps=int(
            phase.get("plateau_window_steps", profile["acceptance"]["plateau_window_steps"])
        ),
        window_count=int(
            phase.get("plateau_window_count", profile["acceptance"]["plateau_window_count"])
        ),
        max_spread_pct=float(
            phase.get(
                "plateau_max_spread_pct",
                profile["acceptance"]["plateau_max_spread_pct"],
            )
        ),
    )
    accepted_steps = int(
        phase.get("accepted_window_steps", profile["acceptance"]["accepted_window_steps"])
    )
    accepted_records = max(1, accepted_steps // int(phase["log_interval"]))
    accepted = list(records[-accepted_records:])
    summary = summarize_records(profile, phase, accepted)
    plateau_ok = not phase.get("requires_stable_plateau") or bool(plateau.get("stable"))
    valid = (
        complete
        and finite
        and clean
        and not error_markers
        and guard_count >= expected_guards
        and moe_act_guard_ok
        and fused_moe_act_checkpoint_guard_ok
        and p2p_batch_sync_guard_ok
        and layernorm_guard_ok
        and cuda_graph_capture_guard_ok
        and drop_ok
        and nccl_runtime_ok
        and headroom is not None
        and headroom
        >= float(
            phase.get(
                "min_memory_headroom_gib",
                profile["acceptance"]["min_memory_headroom_gib"],
            )
        )
        and plateau_ok
    )
    result = {
        "valid": valid,
        "throughput_evidence": bool(phase.get("throughput_evidence", phase["kind"] == "train")),
        "complete": complete,
        "last_completed_iteration": all_records[-1]["iteration"] if all_records else None,
        "finite_loss_and_gradients": finite,
        "zero_skips_and_nans": clean,
        "runtime_error_markers": error_markers,
        "fused_grouped_mlp_guard_count": guard_count,
        "expected_fused_grouped_mlp_guard_count": expected_guards,
        "moe_act_recompute_guard_count": moe_act_guard_count,
        "moe_act_recompute_gate_passed": moe_act_guard_ok,
        "fused_moe_act_checkpoint_guard_count": fused_moe_act_checkpoint_guard_count,
        "fused_moe_act_checkpoint_gate_passed": fused_moe_act_checkpoint_guard_ok,
        "p2p_batch_sync_guard_count": p2p_batch_sync_guard_count,
        "expected_p2p_batch_sync_guard_count": expected_p2p_batch_sync_guards,
        "p2p_batch_sync_gate_passed": p2p_batch_sync_guard_ok,
        "layernorm_recompute_guard_count": layernorm_guard_count,
        "layernorm_recompute_gate_passed": layernorm_guard_ok,
        "cuda_graph_capture_guard_count": cuda_graph_capture_guard_count,
        "expected_cuda_graph_capture_guard_count": expected_cuda_graph_capture_guards,
        "cuda_graph_capture_gate_passed": cuda_graph_capture_guard_ok,
        "token_drop_health": drop_health,
        "token_drop_policy": drop_policy,
        "token_drop_gate_passed": drop_ok,
        "runtime_nccl_versions": nccl_versions,
        "runtime_nccl_record_count": nccl_record_count,
        "required_runtime_nccl_version": required_nccl_version,
        "runtime_nccl_gate_passed": nccl_runtime_ok,
        "nccl_log_files": [str(path) for path in nccl_logs],
        "memory": memory,
        "memory_headroom_gib": headroom,
        "plateau": plateau,
        "stable_plateau_gate_passed": plateau_ok,
        "accepted_window": summary,
        "semantic_class": phase.get("semantic_class", "strict_comparable"),
        "declared_variations": phase.get("declared_variations", []),
        "effective_micro_batch_size": int(
            phase.get("overrides", {}).get("train.micro_batch_size", 1)
        ),
        "effective_global_batch_size": int(
            phase.get("overrides", {}).get(
                "train.global_batch_size", profile["frozen_contract"]["global_batch_size"]
            )
        ),
        "effective_precision": phase.get("overrides", {}).get(
            "mixed_precision",
            profile.get("semantically_frozen_values", {}).get(
                "mixed_precision", profile.get("frozen_contract", {}).get("precision")
            ),
        ),
        "log_files": [str(path) for path in logs],
    }
    json_dump(phase_root(profile, phase_name) / "metrics.json", result)
    return result


def export_nsys_reports(
    profile: dict[str, Any],
    phase_name: str,
    *,
    run_checked_fn: Callable[..., Any],
) -> list[Path]:
    nsys_dir = phase_root(profile, phase_name) / "nsys"
    sqlite_paths = sorted(nsys_dir.glob("*.sqlite"))
    reports = sorted(nsys_dir.glob("*.nsys-rep"))
    # A report cannot be exported by an older Nsight Systems release.  Profile
    # phases may intentionally select a newer CUDA/Nsight module than the
    # profile-wide default, so export with the same binary that captured it.
    nsys = profile["phases"][phase_name].get(
        "nsys_bin", profile["runtime"]["nsys_bin"]
    )
    for report in reports:
        sqlite_path = report.with_suffix(".sqlite")
        if not sqlite_path.exists():
            run_checked_fn(
                [nsys, "export", "--type=sqlite", "--force-overwrite=true", "--output", str(sqlite_path), str(report)]
            )
            sqlite_paths.append(sqlite_path)
    return sorted(set(sqlite_paths))


def analyze_profile(
    profile: dict[str, Any],
    phase_name: str,
    *,
    export_nsys_reports_fn: Callable[..., list[Path]],
    analyze_sqlite_fn: Callable[[Path], dict[str, Any]],
) -> dict[str, Any]:
    phase = profile["phases"][phase_name]
    if phase["kind"] != "profile":
        raise ValueError(f"{phase_name} is not a profile phase")
    paths = export_nsys_reports_fn(profile, phase_name)
    reports = [analyze_sqlite_fn(path) for path in paths]
    root = phase_root(profile, phase_name)
    receipt_path = root / "step_receipt.json"
    metrics_path = root / "metrics.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else {}
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    invalid_reasons: list[str] = []
    if not receipt_path.exists():
        invalid_reasons.append("missing_step_receipt")
    elif int(receipt.get("exit_code", 1)) != 0:
        invalid_reasons.append(f"nonzero_exit_code:{receipt.get('exit_code')}")
    if not metrics_path.exists():
        invalid_reasons.append("missing_metrics")
    else:
        if not metrics.get("complete", False):
            invalid_reasons.append("incomplete_training_phase")
        if not metrics.get("valid", False):
            invalid_reasons.append("invalid_training_phase")
        if metrics.get("runtime_error_markers"):
            invalid_reasons.append("runtime_error_markers")
    if not reports:
        invalid_reasons.append("missing_gpu_timeline")
    result = {
        "timestamp": now(),
        "phase": phase_name,
        "throughput_evidence": False,
        "analysis_valid": not invalid_reasons,
        "invalid_reasons": invalid_reasons,
        "reports": reports,
        "critical_path": (
            select_bottleneck(reports)
            if not invalid_reasons
            else {
                "bottleneck": "invalid_profile_capture",
                "reason": "Profiler diagnostics require a complete, healthy, zero-exit phase.",
            }
        ),
    }
    json_dump(root / "bottleneck_report.json", result)
    return result


def select_next(profile: dict[str, Any], phase_name: str) -> dict[str, Any]:
    path = phase_root(profile, phase_name) / "bottleneck_report.json"
    if not path.exists():
        raise RuntimeError(f"analyze {phase_name} before selecting a candidate")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report.get("analysis_valid", False):
        reasons = ", ".join(report.get("invalid_reasons", [])) or "unspecified"
        raise RuntimeError(f"profile analysis is invalid: {reasons}")
    bottleneck = report["critical_path"]["bottleneck"]
    candidates = profile["candidate_policy"]
    if bottleneck.startswith("exposed_nccl_sendrecv"):
        chosen = candidates["exposed_nccl_sendrecv"]
    elif bottleneck.startswith("exposed_nccl_allgather"):
        chosen = candidates["exposed_nccl_allgather"]
    elif bottleneck == "host_or_pipeline_idle":
        chosen = candidates["host_or_pipeline_idle"]
    else:
        chosen = candidates["compute_kernel_efficiency"]
    result = {
        "timestamp": now(),
        "source_profile": phase_name,
        "measured_bottleneck": bottleneck,
        "chosen_candidate": chosen,
        "rule": "one documented change; unprofiled A/B/A; retain only healthy median gain >=2%",
    }
    json_dump(Path(profile["campaign_root"]) / "next_candidate.json", result)
    return result
