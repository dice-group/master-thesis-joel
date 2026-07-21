#!/usr/bin/env python3
"""Check Phase -1/0/2 H100 MoE optimization-loop outputs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

from multilingual_megatron.pipeline.stages.sampling.tools.multilingual_moe_scaling import LADDERS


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
PHASE5_E16_30PCT_PUSH = "h100_k200_ad_phase5_e16_30pct_push"
PHASE5B_E16_LOCAL_30PCT_PUSH = "h100_k200_ad_phase5b_e16_local_30pct_push"
PHASE5C_E16_LOCAL_MEMORY_EDGE = "h100_k200_ad_phase5c_e16_local_memory_edge"
PHASE6_E32_LOCAL_MEMORY_RELIEF = "h100_k200_ad_phase6_e32_local_memory_relief"
PHASE7_E32_COMM_30PCT_PUSH = "h100_k200_ad_phase7_e32_comm_30pct_push"
PHASE8_E32_MEMORY_EDGE_RECOMPUTE = "h100_k200_ad_phase8_e32_memory_edge_recompute"
PHASE9_CURRENT_WINNER_NSYS = "h100_k200_ad_phase9_current_winner_nsys"
PHASE10_COMM_ENV_ABLATION = "h100_k200_ad_phase10_comm_env_ablation"
PHASE11_FP8_CURRENT_LOCK_VIABILITY = "h100_k200_ad_phase11_fp8_current_lock_viability"
PHASE12_FP8_NO_ROUTER_PADDING_ANCHOR = "h100_k200_ad_phase12_fp8_no_router_padding_anchor"
PHASE13_BF16_CUDA_GRAPH_ATTN_CURRENT_LOCK = "h100_k200_ad_phase13_bf16_cuda_graph_attn_current_lock"
PHASE14_D_E16_EP4_LAYOUT_CROSSOVER = "h100_k200_ad_phase14_d_e16_ep4_layout_crossover"
PHASE15_COMM_CPU_AFFINITY_PROBE = "h100_k200_ad_phase15_comm_cpu_affinity_probe"
PHASE16_D_E32_STABILITY_REPLAY = "h100_k200_ad_phase16_d_e32_stability_replay"
PHASE17_E32_DEEPEP_DISPATCHER_PROBE = "h100_k200_ad_phase17_e32_deepep_dispatcher_probe"
PHASE18_E32_ALLGATHER_DISPATCHER_PROBE = "h100_k200_ad_phase18_e32_allgather_dispatcher_probe"
PHASE19_EP1_TOPK1_FASTPATH_PROBE = "h100_k200_ad_phase19_ep1_topk1_fastpath_probe"
PHASE20_NEARMISS_MEMORY_STABILITY_PROBE = "h100_k200_ad_phase20_nearmiss_memory_stability_probe"
PHASE21_C_E32_PHASE20_WINNER_NSYS = "h100_k200_ad_phase21_c_e32_phase20_winner_nsys"
PHASE22_C_E32_LIGHT_NSYS = "h100_k200_ad_phase22_c_e32_light_nsys"
PHASE23_MAX_CONNECTIONS32_PROBE = "h100_k200_ad_phase23_max_connections32_probe"
PHASE24_ETP_LAYOUT_CROSSOVER = "h100_k200_ad_phase24_etp_layout_crossover"
PHASE25_EP1_DISPATCHER_CROSSOVER = "h100_k200_ad_phase25_ep1_dispatcher_crossover"
PHASE26_D_HARD_LOCKS_LIGHT_NSYS = "h100_k200_ad_phase26_d_hard_locks_light_nsys"
PHASE27_D_E32_RECOMPUTE_OVERLAP_PROBE = "h100_k200_ad_phase27_d_e32_recompute_overlap_probe"
PHASE28_DISPATCH_WGRAD_OVERLAP_PROBE = "h100_k200_ad_phase28_dispatch_wgrad_overlap_probe"
PHASE29_MEMORY_RELIEF_NEARMISS_PROBE = "h100_k200_ad_phase29_memory_relief_nearmiss_probe"
PHASE30_A2A_SYNC_ATTRIBUTION = "h100_k200_ad_phase30_a2a_sync_attribution"
PHASE31_A2A_SYNC_POINT_REPLAY = "h100_k200_ad_phase31_a2a_sync_point_replay"
PHASE32_A2A_NCCL_STREAM_PROBE = "h100_k200_ad_phase32_a2a_nccl_stream_probe"
PHASE34_E32_HYBRIDEP_DISPATCHER_PROBE = "h100_k200_ad_phase34_e32_hybridep_dispatcher_probe"
PHASE35_E32_HYBRIDEP_UNFUSED_PROBE = "h100_k200_ad_phase35_e32_hybridep_unfused_probe"
PHASE36_E16_CORE_ATTN_RECOMPUTE_PROBE = "h100_k200_ad_phase36_e16_core_attn_recompute_probe"
PHASE39_E32_HYBRIDEP_CUDA126_PROBE = "h100_k200_ad_phase39_e32_hybridep_cuda126_probe"
PHASE40_E16_TE_OP_FUSER_PROBE = "h100_k200_ad_phase40_e16_te_op_fuser_probe"
PHASE41_E16_RESIDUAL_30PCT_PROBE = "h100_k200_ad_phase41_e16_residual_30pct_probe"
PHASE42_E32_LOCAL_TE_OP_FUSER_PROBE = "h100_k200_ad_phase42_e32_local_te_op_fuser_probe"
PHASE43_E32_LOCAL_MEMORY_EDGE_PROBE = "h100_k200_ad_phase43_e32_local_memory_edge_probe"
PHASE44_D_E16_CUDA_GRAPH_TE_OP_FUSER_PROBE = "h100_k200_ad_phase44_d_e16_cuda_graph_te_op_fuser_probe"
PHASE45_D_E16_GRAPH_OPFUSER_NSYS = "h100_k200_ad_phase45_d_e16_graph_opfuser_nsys"
PHASE46_AB_E32_LOCAL_WINNER_LIGHT_NSYS = "h100_k200_ad_phase46_ab_e32_local_winner_light_nsys"
PHASE47_D_E16_LOCK_NSYS_REPLAY = "h100_k200_ad_phase47_d_e16_lock_nsys_replay"
PHASE48_A_E32_CUDA_GRAPH_ATTN_PROBE = "h100_k200_ad_phase48_a_e32_cuda_graph_attn_probe"
PHASE49_D_E32_PRECISION_STABILITY_REPLAY = "h100_k200_ad_phase49_d_e32_precision_stability_replay"
PHASE50_D_E32_PRECISION_PLATEAU_CONFIRM = "h100_k200_ad_phase50_d_e32_precision_plateau_confirm"
PHASE51_D_E32_PLATEAU_WINNER_LIGHT_NSYS = "h100_k200_ad_phase51_d_e32_plateau_winner_light_nsys"
PHASE52_A2A_CPU_SPLIT_LISTS_PROBE = "h100_k200_ad_phase52_a2a_cpu_split_lists_probe"
PHASE53_B_E32_MEMORY_EDGE_REFINE = "h100_k200_ad_phase53_b_e32_memory_edge_refine"
PHASE54_D_E16_CURRENT_STACK_OVERLAP_PROBE = "h100_k200_ad_phase54_d_e16_current_stack_overlap_probe"
PHASE55_D_E16_OVERLAP_WINNER_LIGHT_NSYS = "h100_k200_ad_phase55_d_e16_overlap_winner_light_nsys"
PHASE56_D_E16_SOCKET_GRAPH_REGISTER_PROBE = "h100_k200_ad_phase56_d_e16_socket_graph_register_probe"
PHASE57_D_E16_GBS384_PROBE = "h100_k200_ad_phase57_d_e16_gbs384_probe"
PHASE58_E32_LOCAL_GBS_AMORTIZATION_PROBE = "h100_k200_ad_phase58_e32_local_gbs_amortization_probe"
PHASE59_D_E32_SPLIT_LISTS_TRANSFER_PROBE = "h100_k200_ad_phase59_d_e32_split_lists_transfer_probe"
PHASE60_E32_A2A_TE_OP_FUSER_TRANSFER = "h100_k200_ad_phase60_e32_a2a_te_op_fuser_transfer"
PHASE61_D_E32_SPLIT_LISTS_WINNER_LIGHT_NSYS = "h100_k200_ad_phase61_d_e32_split_lists_winner_light_nsys"
PHASE62_C_E32_MBS_EDGE_TE_OP_FUSER_PROBE = "h100_k200_ad_phase62_c_e32_mbs_edge_te_op_fuser_probe"
PHASE63_C_E32_PHASE62_WINNER_LIGHT_NSYS = "h100_k200_ad_phase63_c_e32_phase62_winner_light_nsys"
PHASE64_C_E32_PRECISION_MBS_EDGE_PROBE = "h100_k200_ad_phase64_c_e32_precision_mbs_edge_probe"
PHASE65_D_E32_SPLIT_LISTS_OP_FUSER_MBS_EDGE = "h100_k200_ad_phase65_d_e32_split_lists_op_fuser_mbs_edge"
PHASE66_D_E32_PHASE65_WINNER_LIGHT_NSYS = "h100_k200_ad_phase66_d_e32_phase65_winner_light_nsys"
PHASE67_D_E32_MBS10_MEMORY_EDGE = "h100_k200_ad_phase67_d_e32_mbs10_memory_edge"
PHASE68_D_E32_PHASE67_WINNER_LIGHT_NSYS = "h100_k200_ad_phase68_d_e32_phase67_winner_light_nsys"
PHASE69_D_E32_MBS11_MEMORY_EDGE = "h100_k200_ad_phase69_d_e32_mbs11_memory_edge"
PHASE70_D_E32_PHASE67_WINNER_WINDOWED_NSYS = "h100_k200_ad_phase70_d_e32_phase67_winner_windowed_nsys"
PHASE71_D_E32_CURRENT_STACK_OVERLAP = "h100_k200_ad_phase71_d_e32_current_stack_overlap_probe"
PHASE72_D_E32_CURRENT_STACK_NCCL_STREAM = "h100_k200_ad_phase72_d_e32_current_stack_nccl_stream_probe"
PHASE73_D_E32_BATCHED_DISPATCH = "h100_k200_ad_phase73_d_e32_batched_dispatch_probe"
PHASE74_D_E32_CURRENT_SHAPE_HYBRIDEP = "h100_k200_ad_phase74_d_e32_current_shape_hybridep_probe"
PHASE75_D_E32_PADDED_EQUAL_A2A = "h100_k200_ad_phase75_d_e32_padded_equal_a2a_probe"
PHASE76_D_E32_CURRENT_SHAPE_DEEPEP = "h100_k200_ad_phase76_d_e32_current_shape_deepep_probe"
PHASE77_D_E32_MBS12_MEMORY_EDGE = "h100_k200_ad_phase77_d_e32_mbs12_memory_edge"
PHASE78_D_E32_PHASE77_WINDOWED_NSYS = "h100_k200_ad_phase78_d_e32_phase77_windowed_nsys"
PHASE79_C_E32_PHASE64_LOCK_WINDOWED_NSYS = "h100_k200_ad_phase79_c_e32_phase64_lock_windowed_nsys"
PHASE80_C_E32_PHASE64_MBS12_LOCK_WINDOWED_NSYS = "h100_k200_ad_phase80_c_e32_phase64_mbs12_lock_windowed_nsys"
PHASE81_D_E16_PHASE57_LOCK_WINDOWED_NSYS = "h100_k200_ad_phase81_d_e16_phase57_lock_windowed_nsys"
PHASE82_D_E16_PHASE57_LOCK_NODE_GRAPH_NSYS = "h100_k200_ad_phase82_d_e16_phase57_lock_node_graph_nsys"
PHASE83_B_E4_PHASE4C_LOCK_WINDOWED_NSYS = "h100_k200_ad_phase83_b_e4_phase4c_lock_windowed_nsys"
H100_SXM_DENSE_BF16_TFLOPS = 989.5
PHASE5_TARGET_MFU_PCT = 30.0
PHASE5_MIN_IMPROVEMENT_PCT = 3.0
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
MOE_A2A_SYNC_RE = re.compile(r"^\[study_moe_a2a_sync\]\s+(?P<payload>\{.*\})$")
N_ACT_BY_SCALE = {f"thesis_{ladder.label.lower()}": int(ladder.n_act) for ladder in LADDERS}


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


def _moe_a2a_sync_metrics_from_row_root(row_root: Path) -> dict[str, Any]:
    """Extract study-local MoE alltoall sync profiler summaries from logs."""

    entries: list[dict[str, Any]] = []
    if row_root.exists():
        for pattern in ("**/*.log", "**/*.out"):
            for path in row_root.glob(pattern):
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for line in text.splitlines():
                    match = MOE_A2A_SYNC_RE.match(line.strip())
                    if not match:
                        continue
                    try:
                        payload = json.loads(match.group("payload"))
                    except json.JSONDecodeError:
                        continue
                    if str(payload.get("point", "")) == "before_ep_alltoall":
                        entries.append(payload)

    if not entries:
        return {
            "a2a_sync_metric_lines": 0,
            "a2a_sync_ranks": 0,
            "a2a_sync_calls_max_rank": "",
            "a2a_sync_total_ms_max_rank": "",
            "a2a_sync_mean_ms_max_rank": "",
            "a2a_sync_max_ms_max_rank": "",
        }

    ranks = {str(entry.get("rank", "")) for entry in entries}
    calls = [_float_or_none(entry.get("calls")) or 0.0 for entry in entries]
    total_ms = [_float_or_none(entry.get("total_ms")) or 0.0 for entry in entries]
    mean_ms = [_float_or_none(entry.get("mean_ms")) or 0.0 for entry in entries]
    max_ms = [_float_or_none(entry.get("max_ms")) or 0.0 for entry in entries]
    return {
        "a2a_sync_metric_lines": len(entries),
        "a2a_sync_ranks": len(ranks),
        "a2a_sync_calls_max_rank": int(max(calls)),
        "a2a_sync_total_ms_max_rank": round(max(total_ms), 3),
        "a2a_sync_mean_ms_max_rank": round(max(mean_ms), 6),
        "a2a_sync_max_ms_max_rank": round(max(max_ms), 6),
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


def _scale_from_ladder(value: str) -> str:
    return f"thesis_{str(value).strip().lower()}"


def _phase5_references(output_root: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Load the current selected budget winners as Phase5 references."""
    path = output_root / "analysis" / "budget" / "h100_scaling_law_gpu_hour_budget.csv"
    references: dict[tuple[str, int], dict[str, Any]] = {}
    for row in _read_csv(path):
        scale = _scale_from_ladder(row.get("ladder", ""))
        experts = _int_or_zero(row.get("E"))
        key = (scale, experts)
        if key not in references:
            references[key] = row
    return references


def _phase5_previous_reference(
    output_root: Path,
    *,
    scale: str,
    num_experts: int,
    exclude_variant: str,
    memory_limit_gb: float,
    step_cv_limit_pct: float,
) -> dict[str, Any] | None:
    """Find the best previous clean row when the budget winner is the candidate."""
    path = output_root / "analysis" / "mfu_ranked_results.csv"
    for row in _read_csv(path):
        if row.get("scale_label") != scale:
            continue
        if _int_or_zero(row.get("num_experts")) != num_experts:
            continue
        if row.get("variant_label") == exclude_variant:
            continue
        if str(row.get("status", "")) != "ok":
            continue
        if row.get("nsys_status"):
            continue
        steps_counted = _int_or_zero(row.get("steps_counted"))
        min_steps = _int_or_zero(row.get("throughput_window_size"))
        if min_steps and steps_counted < min_steps:
            continue
        max_reserved_gb = _float_or_none(row.get("max_reserved_gb"))
        if max_reserved_gb is not None and max_reserved_gb > memory_limit_gb:
            continue
        step_cv = _float_or_none(row.get("step_time_cv_pct"))
        if step_cv is not None and step_cv >= step_cv_limit_pct:
            continue
        proposal_mfu = _float_or_none(row.get("proposal_mfu_pct_of_peak"))
        tps_gpu = _float_or_none(row.get("median_tokens_per_second_per_gpu"))
        if proposal_mfu is None or tps_gpu is None:
            continue
        reference = dict(row)
        reference["tokens_per_second_per_gpu"] = tps_gpu
        return reference
    return None


def _target_tps_for_mfu(scale: str, target_mfu_pct: float) -> float:
    n_act = N_ACT_BY_SCALE.get(scale, 0)
    if n_act <= 0:
        return 0.0
    return (target_mfu_pct / 100.0) * H100_SXM_DENSE_BF16_TFLOPS * 1e12 / (6.0 * float(n_act))


def _phase5_status(
    *,
    health_status: str,
    proposal_mfu: float | None,
    improvement_pct: float | None,
    target_mfu_pct: float,
    min_improvement_pct: float,
) -> tuple[str, str, str]:
    if health_status != "pass":
        return "fail", f"phase5_health_status={health_status}", "reject_or_fix_row"
    if proposal_mfu is not None and proposal_mfu >= target_mfu_pct:
        return "pass", f"target_mfu_met={target_mfu_pct}", "candidate_for_lock_or_profile"
    if improvement_pct is not None and improvement_pct >= min_improvement_pct:
        return (
            "pass",
            f"improved_toward_30pct_by={round(improvement_pct, 3)}",
            "candidate_for_followup_or_profile",
        )
    return (
        "fail",
        f"improvement_pct={round(improvement_pct or 0.0, 3)} below {min_improvement_pct}",
        "stop_or_profile_before_more_variants",
    )


def check_phase5_e16_30pct(
    output_root: Path,
    *,
    stage: str = PHASE5_E16_30PCT_PUSH,
    memory_limit_gb: float = 84.0,
    step_cv_limit_pct: float = DEFAULT_STEP_CV_LIMIT_PCT,
    max_drop_rate: float = DEFAULT_MAX_DROP_RATE,
    target_mfu_pct: float = PHASE5_TARGET_MFU_PCT,
    min_improvement_pct: float = PHASE5_MIN_IMPROVEMENT_PCT,
) -> list[dict[str, Any]]:
    references = _phase5_references(output_root)
    rows: list[dict[str, Any]] = []
    for planned in _planned_rows(output_root, stage):
        row_root = _row_root(output_root, planned)
        probe = _load_probe_result(row_root)
        drop_metrics = _merged_drop_metrics(probe, row_root)
        sync_metrics = _moe_a2a_sync_metrics_from_row_root(row_root)
        probe = {**probe, **drop_metrics}
        scale = planned.get("scale_label", "")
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
        reference = references.get((scale, num_experts))
        reference_variant = (reference.get("variant_label") or reference.get("variant")) if reference else ""
        if reference is None or reference_variant == planned.get("variant_label", ""):
            previous = _phase5_previous_reference(
                output_root,
                scale=scale,
                num_experts=num_experts,
                exclude_variant=str(planned.get("variant_label", "")),
                memory_limit_gb=memory_limit_gb,
                step_cv_limit_pct=step_cv_limit_pct,
            )
            if previous is not None:
                reference = previous
        proposal_mfu = _float_or_none(probe.get("proposal_mfu_pct_of_peak"))
        median_tps_gpu = _float_or_none(probe.get("median_tokens_per_second_per_gpu"))
        reference_tps_gpu = _float_or_none(reference.get("tokens_per_second_per_gpu")) if reference else None
        reference_mfu = _float_or_none(reference.get("proposal_mfu_pct_of_peak")) if reference else None
        target_tps = _target_tps_for_mfu(scale, target_mfu_pct)
        improvement_pct = None
        if median_tps_gpu is not None and reference_tps_gpu is not None and reference_tps_gpu > 0:
            improvement_pct = 100.0 * (median_tps_gpu / reference_tps_gpu - 1.0)
        target_gap_pct = None
        if median_tps_gpu is not None and target_tps > 0:
            target_gap_pct = 100.0 * (target_tps / median_tps_gpu - 1.0)
        mfu_delta_pct_points = None
        if proposal_mfu is not None and reference_mfu is not None:
            mfu_delta_pct_points = proposal_mfu - reference_mfu
        optimization_status, optimization_notes, next_action = _phase5_status(
            health_status=health_status,
            proposal_mfu=proposal_mfu,
            improvement_pct=improvement_pct,
            target_mfu_pct=target_mfu_pct,
            min_improvement_pct=min_improvement_pct,
        )
        rows.append(
            {
                "stage": stage,
                "variant_label": planned.get("variant_label", ""),
                "scale_label": scale,
                "num_experts": planned.get("num_experts", ""),
                "num_gpus": planned.get("num_gpus", ""),
                "probe_status": probe.get("status", "missing_probe_result"),
                "health_status": health_status,
                "health_notes": health_notes,
                "optimization_status": optimization_status,
                "optimization_notes": optimization_notes,
                "target_mfu_pct": target_mfu_pct,
                "target_tokens_per_second_per_gpu": round(target_tps, 2) if target_tps else "",
                "target_gap_pct": round(target_gap_pct, 3) if target_gap_pct is not None else "",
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
                **sync_metrics,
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
            "phase5-e16-30pct",
            "phase5b-e16-local-30pct",
            "phase5c-e16-local-memory-edge",
            "phase6-e32-local-memory-relief",
            "phase7-e32-comm-30pct",
            "phase8-e32-memory-edge-recompute",
            "phase10-comm-env-ablation",
            "phase11-fp8-current-lock-viability",
            "phase12-fp8-no-router-padding-anchor",
            "phase13-bf16-cuda-graph-attn-current-lock",
            "phase14-d-e16-ep4-layout-crossover",
            "phase15-comm-cpu-affinity-probe",
            "phase16-d-e32-stability-replay",
            "phase17-e32-deepep-dispatcher-probe",
            "phase18-e32-allgather-dispatcher-probe",
            "phase19-ep1-topk1-fastpath-probe",
            "phase20-nearmiss-memory-stability-probe",
            "phase23-max-connections32-probe",
            "phase24-etp-layout-crossover",
            "phase25-ep1-dispatcher-crossover",
            "phase27-d-e32-recompute-overlap-probe",
            "phase28-dispatch-wgrad-overlap-probe",
            "phase29-memory-relief-nearmiss-probe",
            "phase30-a2a-sync-attribution",
            "phase31-a2a-sync-point-replay",
            "phase32-a2a-nccl-stream-probe",
            "phase34-e32-hybridep-dispatcher-probe",
            "phase35-e32-hybridep-unfused-probe",
            "phase36-e16-core-attn-recompute-probe",
            "phase39-e32-hybridep-cuda126-probe",
            "phase40-e16-te-op-fuser-probe",
            "phase41-e16-residual-30pct-probe",
            "phase42-e32-local-te-op-fuser-probe",
            "phase43-e32-local-memory-edge-probe",
            "phase44-d-e16-cuda-graph-te-op-fuser-probe",
            "phase45-d-e16-graph-opfuser-nsys",
            "phase46-ab-e32-local-winner-light-nsys",
            "phase47-d-e16-lock-nsys-replay",
            "phase48-a-e32-cuda-graph-attn-probe",
            "phase49-d-e32-precision-stability-replay",
            "phase50-d-e32-precision-plateau-confirm",
            "phase51-d-e32-plateau-winner-light-nsys",
            "phase52-a2a-cpu-split-lists-probe",
            "phase53-b-e32-memory-edge-refine",
            "phase54-d-e16-current-stack-overlap-probe",
            "phase55-d-e16-overlap-winner-light-nsys",
            "phase56-d-e16-socket-graph-register-probe",
            "phase57-d-e16-gbs384-probe",
            "phase58-e32-local-gbs-amortization-probe",
            "phase59-d-e32-split-lists-transfer-probe",
            "phase60-e32-a2a-te-op-fuser-transfer",
            "phase61-d-e32-split-lists-winner-light-nsys",
            "phase62-c-e32-mbs-edge-te-op-fuser-probe",
            "phase63-c-e32-phase62-winner-light-nsys",
            "phase64-c-e32-precision-mbs-edge-probe",
            "phase65-d-e32-split-lists-op-fuser-mbs-edge",
            "phase66-d-e32-phase65-winner-light-nsys",
            "phase67-d-e32-mbs10-memory-edge",
            "phase68-d-e32-phase67-winner-light-nsys",
            "phase69-d-e32-mbs11-memory-edge",
            "phase70-d-e32-phase67-winner-windowed-nsys",
            "phase71-d-e32-current-stack-overlap",
            "phase72-d-e32-current-stack-nccl-stream",
            "phase73-d-e32-batched-dispatch",
            "phase74-d-e32-current-shape-hybridep",
            "phase75-d-e32-padded-equal-a2a",
            "phase76-d-e32-current-shape-deepep",
            "phase77-d-e32-mbs12-memory-edge",
            "phase78-d-e32-phase77-windowed-nsys",
            "phase79-c-e32-phase64-lock-windowed-nsys",
            "phase80-c-e32-phase64-mbs12-lock-windowed-nsys",
            "phase81-d-e16-phase57-lock-windowed-nsys",
            "phase82-d-e16-phase57-lock-node-graph-nsys",
            "phase83-b-e4-phase4c-lock-windowed-nsys",
            "all",
        ],
        default="all",
    )
    parser.add_argument("--memory-limit-gb", type=float, default=84.0)
    parser.add_argument("--step-cv-limit-pct", type=float, default=DEFAULT_STEP_CV_LIMIT_PCT)
    parser.add_argument("--max-drop-rate", type=float, default=DEFAULT_MAX_DROP_RATE)
    parser.add_argument("--min-phase2-improvement-pct", type=float, default=10.0)
    parser.add_argument("--phase5-target-mfu-pct", type=float, default=PHASE5_TARGET_MFU_PCT)
    parser.add_argument("--phase5-min-improvement-pct", type=float, default=PHASE5_MIN_IMPROVEMENT_PCT)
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
    if args.phase in {
        "phase5-e16-30pct",
        "phase5b-e16-local-30pct",
        "phase5c-e16-local-memory-edge",
        "phase6-e32-local-memory-relief",
        "phase7-e32-comm-30pct",
        "phase8-e32-memory-edge-recompute",
        "phase10-comm-env-ablation",
        "phase11-fp8-current-lock-viability",
        "phase12-fp8-no-router-padding-anchor",
        "phase13-bf16-cuda-graph-attn-current-lock",
        "phase14-d-e16-ep4-layout-crossover",
        "phase15-comm-cpu-affinity-probe",
        "phase16-d-e32-stability-replay",
        "phase17-e32-deepep-dispatcher-probe",
        "phase18-e32-allgather-dispatcher-probe",
        "phase19-ep1-topk1-fastpath-probe",
        "phase20-nearmiss-memory-stability-probe",
        "phase23-max-connections32-probe",
        "phase24-etp-layout-crossover",
        "phase25-ep1-dispatcher-crossover",
        "phase27-d-e32-recompute-overlap-probe",
        "phase28-dispatch-wgrad-overlap-probe",
        "phase29-memory-relief-nearmiss-probe",
        "phase30-a2a-sync-attribution",
        "phase31-a2a-sync-point-replay",
        "phase32-a2a-nccl-stream-probe",
        "phase34-e32-hybridep-dispatcher-probe",
        "phase35-e32-hybridep-unfused-probe",
        "phase36-e16-core-attn-recompute-probe",
        "phase39-e32-hybridep-cuda126-probe",
        "phase40-e16-te-op-fuser-probe",
        "phase41-e16-residual-30pct-probe",
        "phase42-e32-local-te-op-fuser-probe",
        "phase43-e32-local-memory-edge-probe",
        "phase44-d-e16-cuda-graph-te-op-fuser-probe",
        "phase45-d-e16-graph-opfuser-nsys",
        "phase46-ab-e32-local-winner-light-nsys",
        "phase47-d-e16-lock-nsys-replay",
        "phase48-a-e32-cuda-graph-attn-probe",
        "phase49-d-e32-precision-stability-replay",
        "phase50-d-e32-precision-plateau-confirm",
        "phase51-d-e32-plateau-winner-light-nsys",
        "phase52-a2a-cpu-split-lists-probe",
        "phase53-b-e32-memory-edge-refine",
        "phase54-d-e16-current-stack-overlap-probe",
        "phase55-d-e16-overlap-winner-light-nsys",
        "phase56-d-e16-socket-graph-register-probe",
        "phase57-d-e16-gbs384-probe",
        "phase58-e32-local-gbs-amortization-probe",
        "phase59-d-e32-split-lists-transfer-probe",
        "phase60-e32-a2a-te-op-fuser-transfer",
        "phase61-d-e32-split-lists-winner-light-nsys",
        "phase62-c-e32-mbs-edge-te-op-fuser-probe",
        "phase63-c-e32-phase62-winner-light-nsys",
        "phase64-c-e32-precision-mbs-edge-probe",
        "phase65-d-e32-split-lists-op-fuser-mbs-edge",
        "phase66-d-e32-phase65-winner-light-nsys",
        "phase67-d-e32-mbs10-memory-edge",
        "phase68-d-e32-phase67-winner-light-nsys",
        "phase69-d-e32-mbs11-memory-edge",
        "phase70-d-e32-phase67-winner-windowed-nsys",
        "phase71-d-e32-current-stack-overlap",
        "phase72-d-e32-current-stack-nccl-stream",
        "phase73-d-e32-batched-dispatch",
        "phase74-d-e32-current-shape-hybridep",
        "phase75-d-e32-padded-equal-a2a",
        "phase76-d-e32-current-shape-deepep",
        "phase77-d-e32-mbs12-memory-edge",
        "phase78-d-e32-phase77-windowed-nsys",
        "phase79-c-e32-phase64-lock-windowed-nsys",
        "phase80-c-e32-phase64-mbs12-lock-windowed-nsys",
        "phase81-d-e16-phase57-lock-windowed-nsys",
        "phase82-d-e16-phase57-lock-node-graph-nsys",
        "phase83-b-e4-phase4c-lock-windowed-nsys",
    }:
        stage = PHASE5_E16_30PCT_PUSH
        output_name = "h100_moe_phase5_e16_30pct_check"
        title = "H100 MoE Phase 5 E16 30% MFU Check"
        if args.phase == "phase5b-e16-local-30pct":
            stage = PHASE5B_E16_LOCAL_30PCT_PUSH
            output_name = "h100_moe_phase5b_e16_local_30pct_check"
            title = "H100 MoE Phase 5B E16 Local 30% MFU Check"
        if args.phase == "phase5c-e16-local-memory-edge":
            stage = PHASE5C_E16_LOCAL_MEMORY_EDGE
            output_name = "h100_moe_phase5c_e16_local_memory_edge_check"
            title = "H100 MoE Phase 5C E16 Local Memory-Edge Check"
        if args.phase == "phase6-e32-local-memory-relief":
            stage = PHASE6_E32_LOCAL_MEMORY_RELIEF
            output_name = "h100_moe_phase6_e32_local_memory_relief_check"
            title = "H100 MoE Phase 6 E32 Local Memory-Relief Check"
        if args.phase == "phase7-e32-comm-30pct":
            stage = PHASE7_E32_COMM_30PCT_PUSH
            output_name = "h100_moe_phase7_e32_comm_30pct_check"
            title = "H100 MoE Phase 7 E32 Communication 30% MFU Check"
        if args.phase == "phase8-e32-memory-edge-recompute":
            stage = PHASE8_E32_MEMORY_EDGE_RECOMPUTE
            output_name = "h100_moe_phase8_e32_memory_edge_recompute_check"
            title = "H100 MoE Phase 8 E32 Memory-Edge Recompute Check"
        if args.phase == "phase10-comm-env-ablation":
            stage = PHASE10_COMM_ENV_ABLATION
            output_name = "h100_moe_phase10_comm_env_ablation_check"
            title = "H100 MoE Phase 10 Communication Env Ablation Check"
        if args.phase == "phase11-fp8-current-lock-viability":
            stage = PHASE11_FP8_CURRENT_LOCK_VIABILITY
            output_name = "h100_moe_phase11_fp8_current_lock_viability_check"
            title = "H100 MoE Phase 11 FP8 Current-Lock Viability Check"
        if args.phase == "phase12-fp8-no-router-padding-anchor":
            stage = PHASE12_FP8_NO_ROUTER_PADDING_ANCHOR
            output_name = "h100_moe_phase12_fp8_no_router_padding_anchor_check"
            title = "H100 MoE Phase 12 FP8 No-Router-Padding Anchor Check"
        if args.phase == "phase13-bf16-cuda-graph-attn-current-lock":
            stage = PHASE13_BF16_CUDA_GRAPH_ATTN_CURRENT_LOCK
            output_name = "h100_moe_phase13_bf16_cuda_graph_attn_current_lock_check"
            title = "H100 MoE Phase 13 BF16 CUDA Graph Attention Current-Lock Check"
        if args.phase == "phase14-d-e16-ep4-layout-crossover":
            stage = PHASE14_D_E16_EP4_LAYOUT_CROSSOVER
            output_name = "h100_moe_phase14_d_e16_ep4_layout_crossover_check"
            title = "H100 MoE Phase 14 D/E16 EP4 Layout Crossover Check"
        if args.phase == "phase15-comm-cpu-affinity-probe":
            stage = PHASE15_COMM_CPU_AFFINITY_PROBE
            output_name = "h100_moe_phase15_comm_cpu_affinity_probe_check"
            title = "H100 MoE Phase 15 Communication CPU Affinity Probe Check"
        if args.phase == "phase16-d-e32-stability-replay":
            stage = PHASE16_D_E32_STABILITY_REPLAY
            output_name = "h100_moe_phase16_d_e32_stability_replay_check"
            title = "H100 MoE Phase 16 D/E32 Stability Replay Check"
        if args.phase == "phase17-e32-deepep-dispatcher-probe":
            stage = PHASE17_E32_DEEPEP_DISPATCHER_PROBE
            output_name = "h100_moe_phase17_e32_deepep_dispatcher_probe_check"
            title = "H100 MoE Phase 17 E32 DeepEP Dispatcher Probe Check"
        if args.phase == "phase18-e32-allgather-dispatcher-probe":
            stage = PHASE18_E32_ALLGATHER_DISPATCHER_PROBE
            output_name = "h100_moe_phase18_e32_allgather_dispatcher_probe_check"
            title = "H100 MoE Phase 18 E32 Allgather Dispatcher Probe Check"
        if args.phase == "phase19-ep1-topk1-fastpath-probe":
            stage = PHASE19_EP1_TOPK1_FASTPATH_PROBE
            output_name = "h100_moe_phase19_ep1_topk1_fastpath_probe_check"
            title = "H100 MoE Phase 19 EP1 Top-k=1 Fastpath Probe Check"
        if args.phase == "phase20-nearmiss-memory-stability-probe":
            stage = PHASE20_NEARMISS_MEMORY_STABILITY_PROBE
            output_name = "h100_moe_phase20_nearmiss_memory_stability_probe_check"
            title = "H100 MoE Phase 20 Near-Miss Memory/Stability Probe Check"
        if args.phase == "phase23-max-connections32-probe":
            stage = PHASE23_MAX_CONNECTIONS32_PROBE
            output_name = "h100_moe_phase23_max_connections32_probe_check"
            title = "H100 MoE Phase 23 CUDA_DEVICE_MAX_CONNECTIONS=32 Probe Check"
        if args.phase == "phase24-etp-layout-crossover":
            stage = PHASE24_ETP_LAYOUT_CROSSOVER
            output_name = "h100_moe_phase24_etp_layout_crossover_check"
            title = "H100 MoE Phase 24 ETP Layout Crossover Check"
        if args.phase == "phase25-ep1-dispatcher-crossover":
            stage = PHASE25_EP1_DISPATCHER_CROSSOVER
            output_name = "h100_moe_phase25_ep1_dispatcher_crossover_check"
            title = "H100 MoE Phase 25 EP1 Dispatcher Crossover Check"
        if args.phase == "phase27-d-e32-recompute-overlap-probe":
            stage = PHASE27_D_E32_RECOMPUTE_OVERLAP_PROBE
            output_name = "h100_moe_phase27_d_e32_recompute_overlap_probe_check"
            title = "H100 MoE Phase 27 D/E32 Recompute + EP-Overlap Probe Check"
        if args.phase == "phase28-dispatch-wgrad-overlap-probe":
            stage = PHASE28_DISPATCH_WGRAD_OVERLAP_PROBE
            output_name = "h100_moe_phase28_dispatch_wgrad_overlap_probe_check"
            title = "H100 MoE Phase 28 Dispatch-Backward/WGrad Overlap Probe Check"
        if args.phase == "phase29-memory-relief-nearmiss-probe":
            stage = PHASE29_MEMORY_RELIEF_NEARMISS_PROBE
            output_name = "h100_moe_phase29_memory_relief_nearmiss_probe_check"
            title = "H100 MoE Phase 29 Memory-Relief Near-Miss Probe Check"
        if args.phase == "phase30-a2a-sync-attribution":
            stage = PHASE30_A2A_SYNC_ATTRIBUTION
            output_name = "h100_moe_phase30_a2a_sync_attribution_check"
            title = "H100 MoE Phase 30 Alltoall Sync Attribution Check"
        if args.phase == "phase31-a2a-sync-point-replay":
            stage = PHASE31_A2A_SYNC_POINT_REPLAY
            output_name = "h100_moe_phase31_a2a_sync_point_replay_check"
            title = "H100 MoE Phase 31 Alltoall Sync-Point Replay Check"
        if args.phase == "phase32-a2a-nccl-stream-probe":
            stage = PHASE32_A2A_NCCL_STREAM_PROBE
            output_name = "h100_moe_phase32_a2a_nccl_stream_probe_check"
            title = "H100 MoE Phase 32 Alltoall NCCL-Stream Probe Check"
        if args.phase == "phase34-e32-hybridep-dispatcher-probe":
            stage = PHASE34_E32_HYBRIDEP_DISPATCHER_PROBE
            output_name = "h100_moe_phase34_e32_hybridep_dispatcher_probe_check"
            title = "H100 MoE Phase 34 E32 HybridEP Dispatcher Probe Check"
        if args.phase == "phase35-e32-hybridep-unfused-probe":
            stage = PHASE35_E32_HYBRIDEP_UNFUSED_PROBE
            output_name = "h100_moe_phase35_e32_hybridep_unfused_probe_check"
            title = "H100 MoE Phase 35 E32 HybridEP Unfused Probe Check"
        if args.phase == "phase36-e16-core-attn-recompute-probe":
            stage = PHASE36_E16_CORE_ATTN_RECOMPUTE_PROBE
            output_name = "h100_moe_phase36_e16_core_attn_recompute_probe_check"
            title = "H100 MoE Phase 36 E16 Core-Attention Recompute Probe Check"
        if args.phase == "phase39-e32-hybridep-cuda126-probe":
            stage = PHASE39_E32_HYBRIDEP_CUDA126_PROBE
            output_name = "h100_moe_phase39_e32_hybridep_cuda126_probe_check"
            title = "H100 MoE Phase 39 E32 HybridEP CUDA 12.6 Probe Check"
        if args.phase == "phase40-e16-te-op-fuser-probe":
            stage = PHASE40_E16_TE_OP_FUSER_PROBE
            output_name = "h100_moe_phase40_e16_te_op_fuser_probe_check"
            title = "H100 MoE Phase 40 E16 TE Op-Fuser Probe Check"
        if args.phase == "phase41-e16-residual-30pct-probe":
            stage = PHASE41_E16_RESIDUAL_30PCT_PROBE
            output_name = "h100_moe_phase41_e16_residual_30pct_probe_check"
            title = "H100 MoE Phase 41 E16 Residual 30% Probe Check"
        if args.phase == "phase42-e32-local-te-op-fuser-probe":
            stage = PHASE42_E32_LOCAL_TE_OP_FUSER_PROBE
            output_name = "h100_moe_phase42_e32_local_te_op_fuser_probe_check"
            title = "H100 MoE Phase 42 E32 Local TE Op-Fuser Probe Check"
        if args.phase == "phase43-e32-local-memory-edge-probe":
            stage = PHASE43_E32_LOCAL_MEMORY_EDGE_PROBE
            output_name = "h100_moe_phase43_e32_local_memory_edge_probe_check"
            title = "H100 MoE Phase 43 E32 Local Memory-Edge Probe Check"
        if args.phase == "phase44-d-e16-cuda-graph-te-op-fuser-probe":
            stage = PHASE44_D_E16_CUDA_GRAPH_TE_OP_FUSER_PROBE
            output_name = "h100_moe_phase44_d_e16_cuda_graph_te_op_fuser_probe_check"
            title = "H100 MoE Phase 44 D/E16 CUDA Graph + TE Op-Fuser Probe Check"
        if args.phase == "phase45-d-e16-graph-opfuser-nsys":
            stage = PHASE45_D_E16_GRAPH_OPFUSER_NSYS
            output_name = "h100_moe_phase45_d_e16_graph_opfuser_nsys_check"
            title = "H100 MoE Phase 45 D/E16 Graph/Op-Fuser Nsys Check"
        if args.phase == "phase46-ab-e32-local-winner-light-nsys":
            stage = PHASE46_AB_E32_LOCAL_WINNER_LIGHT_NSYS
            output_name = "h100_moe_phase46_ab_e32_local_winner_light_nsys_check"
            title = "H100 MoE Phase 46 A/B E32 Local Winner Light Nsys Check"
        if args.phase == "phase47-d-e16-lock-nsys-replay":
            stage = PHASE47_D_E16_LOCK_NSYS_REPLAY
            output_name = "h100_moe_phase47_d_e16_lock_nsys_replay_check"
            title = "H100 MoE Phase 47 D/E16 Lock Nsys Replay Check"
        if args.phase == "phase48-a-e32-cuda-graph-attn-probe":
            stage = PHASE48_A_E32_CUDA_GRAPH_ATTN_PROBE
            output_name = "h100_moe_phase48_a_e32_cuda_graph_attn_probe_check"
            title = "H100 MoE Phase 48 A/E32 CUDA Graph Attention Probe Check"
        if args.phase == "phase49-d-e32-precision-stability-replay":
            stage = PHASE49_D_E32_PRECISION_STABILITY_REPLAY
            output_name = "h100_moe_phase49_d_e32_precision_stability_replay_check"
            title = "H100 MoE Phase 49 D/E32 Precision Stability Replay Check"
        if args.phase == "phase50-d-e32-precision-plateau-confirm":
            stage = PHASE50_D_E32_PRECISION_PLATEAU_CONFIRM
            output_name = "h100_moe_phase50_d_e32_precision_plateau_confirm_check"
            title = "H100 MoE Phase 50 D/E32 Precision Plateau Confirm Check"
        if args.phase == "phase51-d-e32-plateau-winner-light-nsys":
            stage = PHASE51_D_E32_PLATEAU_WINNER_LIGHT_NSYS
            output_name = "h100_moe_phase51_d_e32_plateau_winner_light_nsys_check"
            title = "H100 MoE Phase 51 D/E32 Plateau Winner Light Nsys Check"
        if args.phase == "phase52-a2a-cpu-split-lists-probe":
            stage = PHASE52_A2A_CPU_SPLIT_LISTS_PROBE
            output_name = "h100_moe_phase52_a2a_cpu_split_lists_probe_check"
            title = "H100 MoE Phase 52 A2A CPU Split-Lists Probe Check"
        if args.phase == "phase53-b-e32-memory-edge-refine":
            stage = PHASE53_B_E32_MEMORY_EDGE_REFINE
            output_name = "h100_moe_phase53_b_e32_memory_edge_refine_check"
            title = "H100 MoE Phase 53 B/E32 Memory-Edge Refine Check"
        if args.phase == "phase54-d-e16-current-stack-overlap-probe":
            stage = PHASE54_D_E16_CURRENT_STACK_OVERLAP_PROBE
            output_name = "h100_moe_phase54_d_e16_current_stack_overlap_probe_check"
            title = "H100 MoE Phase 54 D/E16 Current-Stack Overlap Probe Check"
        if args.phase == "phase55-d-e16-overlap-winner-light-nsys":
            stage = PHASE55_D_E16_OVERLAP_WINNER_LIGHT_NSYS
            output_name = "h100_moe_phase55_d_e16_overlap_winner_light_nsys_check"
            title = "H100 MoE Phase 55 D/E16 Overlap Winner Light Nsys Check"
        if args.phase == "phase56-d-e16-socket-graph-register-probe":
            stage = PHASE56_D_E16_SOCKET_GRAPH_REGISTER_PROBE
            output_name = "h100_moe_phase56_d_e16_socket_graph_register_probe_check"
            title = "H100 MoE Phase 56 D/E16 Socket/Graph-Register Probe Check"
        if args.phase == "phase57-d-e16-gbs384-probe":
            stage = PHASE57_D_E16_GBS384_PROBE
            output_name = "h100_moe_phase57_d_e16_gbs384_probe_check"
            title = "H100 MoE Phase 57 D/E16 GBS384 Probe Check"
        if args.phase == "phase58-e32-local-gbs-amortization-probe":
            stage = PHASE58_E32_LOCAL_GBS_AMORTIZATION_PROBE
            output_name = "h100_moe_phase58_e32_local_gbs_amortization_probe_check"
            title = "H100 MoE Phase 58 E32 Local GBS-Amortization Probe Check"
        if args.phase == "phase59-d-e32-split-lists-transfer-probe":
            stage = PHASE59_D_E32_SPLIT_LISTS_TRANSFER_PROBE
            output_name = "h100_moe_phase59_d_e32_split_lists_transfer_probe_check"
            title = "H100 MoE Phase 59 D/E32 Split-Lists Transfer Probe Check"
        if args.phase == "phase60-e32-a2a-te-op-fuser-transfer":
            stage = PHASE60_E32_A2A_TE_OP_FUSER_TRANSFER
            output_name = "h100_moe_phase60_e32_a2a_te_op_fuser_transfer_check"
            title = "H100 MoE Phase 60 E32 A2A TE Op-Fuser Transfer Check"
        if args.phase == "phase61-d-e32-split-lists-winner-light-nsys":
            stage = PHASE61_D_E32_SPLIT_LISTS_WINNER_LIGHT_NSYS
            output_name = "h100_moe_phase61_d_e32_split_lists_winner_light_nsys_check"
            title = "H100 MoE Phase 61 D/E32 Split-Lists Winner Light Nsys Check"
        if args.phase == "phase62-c-e32-mbs-edge-te-op-fuser-probe":
            stage = PHASE62_C_E32_MBS_EDGE_TE_OP_FUSER_PROBE
            output_name = "h100_moe_phase62_c_e32_mbs_edge_te_op_fuser_probe_check"
            title = "H100 MoE Phase 62 C/E32 MBS-Edge TE Op-Fuser Probe Check"
        if args.phase == "phase63-c-e32-phase62-winner-light-nsys":
            stage = PHASE63_C_E32_PHASE62_WINNER_LIGHT_NSYS
            output_name = "h100_moe_phase63_c_e32_phase62_winner_light_nsys_check"
            title = "H100 MoE Phase 63 C/E32 Phase62 Winner Light Nsys Check"
        if args.phase == "phase64-c-e32-precision-mbs-edge-probe":
            stage = PHASE64_C_E32_PRECISION_MBS_EDGE_PROBE
            output_name = "h100_moe_phase64_c_e32_precision_mbs_edge_probe_check"
            title = "H100 MoE Phase 64 C/E32 Precision-Aware MBS-Edge Probe Check"
        if args.phase == "phase65-d-e32-split-lists-op-fuser-mbs-edge":
            stage = PHASE65_D_E32_SPLIT_LISTS_OP_FUSER_MBS_EDGE
            output_name = "h100_moe_phase65_d_e32_split_lists_op_fuser_mbs_edge_check"
            title = "H100 MoE Phase 65 D/E32 Split-Lists Op-Fuser MBS-Edge Check"
        if args.phase == "phase66-d-e32-phase65-winner-light-nsys":
            stage = PHASE66_D_E32_PHASE65_WINNER_LIGHT_NSYS
            output_name = "h100_moe_phase66_d_e32_phase65_winner_light_nsys_check"
            title = "H100 MoE Phase 66 D/E32 Phase65 Winner Light Nsys Check"
        if args.phase == "phase67-d-e32-mbs10-memory-edge":
            stage = PHASE67_D_E32_MBS10_MEMORY_EDGE
            output_name = "h100_moe_phase67_d_e32_mbs10_memory_edge_check"
            title = "H100 MoE Phase 67 D/E32 MBS10 Memory-Edge Check"
        if args.phase == "phase68-d-e32-phase67-winner-light-nsys":
            stage = PHASE68_D_E32_PHASE67_WINNER_LIGHT_NSYS
            output_name = "h100_moe_phase68_d_e32_phase67_winner_light_nsys_check"
            title = "H100 MoE Phase 68 D/E32 Phase67 Winner Light Nsys Check"
        if args.phase == "phase69-d-e32-mbs11-memory-edge":
            stage = PHASE69_D_E32_MBS11_MEMORY_EDGE
            output_name = "h100_moe_phase69_d_e32_mbs11_memory_edge_check"
            title = "H100 MoE Phase 69 D/E32 MBS11 Memory-Edge Check"
        if args.phase == "phase70-d-e32-phase67-winner-windowed-nsys":
            stage = PHASE70_D_E32_PHASE67_WINNER_WINDOWED_NSYS
            output_name = "h100_moe_phase70_d_e32_phase67_winner_windowed_nsys_check"
            title = "H100 MoE Phase 70 D/E32 Phase67 Winner Windowed Nsys Check"
        if args.phase == "phase71-d-e32-current-stack-overlap":
            stage = PHASE71_D_E32_CURRENT_STACK_OVERLAP
            output_name = "h100_moe_phase71_d_e32_current_stack_overlap_check"
            title = "H100 MoE Phase 71 D/E32 Current-Stack EP-Overlap Check"
        if args.phase == "phase72-d-e32-current-stack-nccl-stream":
            stage = PHASE72_D_E32_CURRENT_STACK_NCCL_STREAM
            output_name = "h100_moe_phase72_d_e32_current_stack_nccl_stream_check"
            title = "H100 MoE Phase 72 D/E32 Current-Stack NCCL-Stream Check"
        if args.phase == "phase73-d-e32-batched-dispatch":
            stage = PHASE73_D_E32_BATCHED_DISPATCH
            output_name = "h100_moe_phase73_d_e32_batched_dispatch_check"
            title = "H100 MoE Phase 73 D/E32 Batched Dispatch Check"
        if args.phase == "phase74-d-e32-current-shape-hybridep":
            stage = PHASE74_D_E32_CURRENT_SHAPE_HYBRIDEP
            output_name = "h100_moe_phase74_d_e32_current_shape_hybridep_check"
            title = "H100 MoE Phase 74 D/E32 Current-Shape HybridEP Check"
        if args.phase == "phase75-d-e32-padded-equal-a2a":
            stage = PHASE75_D_E32_PADDED_EQUAL_A2A
            output_name = "h100_moe_phase75_d_e32_padded_equal_a2a_check"
            title = "H100 MoE Phase 75 D/E32 Padded Equal Alltoall Check"
        if args.phase == "phase76-d-e32-current-shape-deepep":
            stage = PHASE76_D_E32_CURRENT_SHAPE_DEEPEP
            output_name = "h100_moe_phase76_d_e32_current_shape_deepep_check"
            title = "H100 MoE Phase 76 D/E32 Current-Shape DeepEP Check"
        if args.phase == "phase77-d-e32-mbs12-memory-edge":
            stage = PHASE77_D_E32_MBS12_MEMORY_EDGE
            output_name = "h100_moe_phase77_d_e32_mbs12_memory_edge_check"
            title = "H100 MoE Phase 77 D/E32 MBS12 Memory-Edge Check"
        if args.phase == "phase78-d-e32-phase77-windowed-nsys":
            stage = PHASE78_D_E32_PHASE77_WINDOWED_NSYS
            output_name = "h100_moe_phase78_d_e32_phase77_windowed_nsys_check"
            title = "H100 MoE Phase 78 D/E32 Phase77 Windowed Nsys Check"
        if args.phase == "phase79-c-e32-phase64-lock-windowed-nsys":
            stage = PHASE79_C_E32_PHASE64_LOCK_WINDOWED_NSYS
            output_name = "h100_moe_phase79_c_e32_phase64_lock_windowed_nsys_check"
            title = "H100 MoE Phase 79 C/E32 Phase64 Lock Windowed Nsys Check"
        if args.phase == "phase80-c-e32-phase64-mbs12-lock-windowed-nsys":
            stage = PHASE80_C_E32_PHASE64_MBS12_LOCK_WINDOWED_NSYS
            output_name = "h100_moe_phase80_c_e32_phase64_mbs12_lock_windowed_nsys_check"
            title = "H100 MoE Phase 80 C/E32 Phase64 MBS12 Lock Windowed Nsys Check"
        if args.phase == "phase81-d-e16-phase57-lock-windowed-nsys":
            stage = PHASE81_D_E16_PHASE57_LOCK_WINDOWED_NSYS
            output_name = "h100_moe_phase81_d_e16_phase57_lock_windowed_nsys_check"
            title = "H100 MoE Phase 81 D/E16 Phase57 Lock Windowed Nsys Check"
        if args.phase == "phase82-d-e16-phase57-lock-node-graph-nsys":
            stage = PHASE82_D_E16_PHASE57_LOCK_NODE_GRAPH_NSYS
            output_name = "h100_moe_phase82_d_e16_phase57_lock_node_graph_nsys_check"
            title = "H100 MoE Phase 82 D/E16 Phase57 Lock Node-Graph Nsys Check"
        if args.phase == "phase83-b-e4-phase4c-lock-windowed-nsys":
            stage = PHASE83_B_E4_PHASE4C_LOCK_WINDOWED_NSYS
            output_name = "h100_moe_phase83_b_e4_phase4c_lock_windowed_nsys_check"
            title = "H100 MoE Phase 83 B/E4 Phase4c Lock Windowed Nsys Check"
        rows = check_phase5_e16_30pct(
            args.output_root,
            stage=stage,
            memory_limit_gb=args.memory_limit_gb,
            step_cv_limit_pct=args.step_cv_limit_pct,
            max_drop_rate=args.max_drop_rate,
            target_mfu_pct=args.phase5_target_mfu_pct,
            min_improvement_pct=args.phase5_min_improvement_pct,
        )
        _write_csv(analysis / f"{output_name}.csv", rows)
        _write_markdown(
            analysis / f"{output_name}.md",
            title,
            rows,
        )
        _print_phase2_rows(rows)
        if any(row.get("health_status") != "pass" or row.get("optimization_status") != "pass" for row in rows):
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
