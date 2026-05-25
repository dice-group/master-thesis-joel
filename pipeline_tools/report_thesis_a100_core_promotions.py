#!/usr/bin/env python3
"""Validate and report the thesis A100 core-model MFU promotion grid."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline_tools.run_bridge_scaling_matrix import _build_rows, _load_yaml
from pipeline_tools.scaling_registry import THESIS_SWITCH_EXPERT_COUNTS, THESIS_SWITCH_LADDERS

MATRIX_PATH = Path("configs/scaling/noctua2_a100_thesis_switch_moe_mfu_matrix.yaml")
CORE_STAGES = (
    "smoke_a_e1_e4",
    "dense_e1_mfu_sweep",
    "moe_e4_mfu_sweep",
    "moe_e16_mfu_sweep",
    "moe_e32_mfu_sweep",
)
PROMOTION_STAGES = set(CORE_STAGES) - {"smoke_a_e1_e4"}
NON_PROMOTION_STAGE_PREFIXES = ("smoke_", "proposal_")
REQUIRED_DEFAULT_OVERRIDES = {
    "mixed_precision=bf16_mixed",
    "model.transformer_impl=transformer_engine",
    "model.attention_backend=auto",
    "model.cross_entropy_loss_fusion=true",
    "model.cross_entropy_fusion_impl=te",
    "model.gradient_accumulation_fusion=true",
    "model.apply_rope_fusion=true",
    "model.bias_dropout_fusion=true",
    "model.persist_layer_norm=true",
    "model.masked_softmax_fusion=true",
    "model.moe_grouped_gemm=true",
    "model.moe_permute_fusion=true",
    "model.moe_router_fusion=true",
    "model.moe_token_dispatcher_type=alltoall",
    "model.moe_router_topk=1",
    "model.moe_router_pre_softmax=true",
    "model.moe_pad_expert_input_to_capacity=false",
    "model.moe_expert_capacity_factor=null",
    "model.overlap_moe_expert_parallel_comm=true",
    "model.delay_wgrad_compute=true",
    "checkpoint.save=null",
    "checkpoint.save_interval=0",
    "dataset.split='1,0,0'",
}
REQUIRED_ENV = {
    "CUDA_DEVICE_MAX_CONNECTIONS": "8",
    "BRIDGE_LOG_THROUGHPUT": "1",
}


def _as_repo_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = row.get(key, default)
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(row: dict[str, Any], key: str, default: int = 0) -> int:
    try:
        value = row.get(key, default)
        if value in ("", None):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _scale(ladder_key: str, experts: int) -> str:
    return f"thesis_{ladder_key}_e{experts}"


def _ladder_and_experts(scale_label: str) -> tuple[str, int] | None:
    match = re.fullmatch(r"thesis_([a-d])_e(1|4|16|32)", scale_label)
    if not match:
        return None
    return match.group(1).upper(), int(match.group(2))


def _load_result_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        resolved = _as_repo_path(path)
        with resolved.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row:
                    rows.append(dict(row))
    return rows


def _row_overrides(row: dict[str, Any]) -> list[str]:
    root = str(row.get("row_root", "")).strip()
    if not root:
        return []
    config_path = Path(root) / "scaling_config.json"
    if not config_path.exists():
        return []
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    profiles = config.get("profiles", {})
    if not isinstance(profiles, dict) or not profiles:
        return []
    profile = next(iter(profiles.values()))
    training = profile.get("training", {}) if isinstance(profile, dict) else {}
    overrides = training.get("overrides", []) if isinstance(training, dict) else []
    return [str(item) for item in overrides if str(item).strip()]


def _override_value(overrides: list[str], key: str, default: str = "") -> str:
    prefix = f"{key}="
    for item in reversed(overrides):
        if item.startswith(prefix):
            return item.removeprefix(prefix)
    return default


def _capacity_mode(row: dict[str, Any]) -> str:
    overrides = _row_overrides(row)
    value = _override_value(overrides, "model.moe_expert_capacity_factor", "")
    pad = _override_value(overrides, "model.moe_pad_expert_input_to_capacity", "false")
    if not value or value == "null":
        return "dropless"
    return f"cf={value}, pad={pad}"


def _drop_metrics(row: dict[str, Any]) -> str:
    for key in (
        "dropped_assignment_rate",
        "mean_dropped_assignment_rate",
        "final_train_drop_rate",
        "last_20_train_drop_rate",
    ):
        value = str(row.get(key, "")).strip()
        if value:
            return f"{key}={value}"
    return "not logged"


def _sort_moe_candidates(row: dict[str, Any]) -> tuple[int, float, float]:
    capacity = _capacity_mode(row)
    capacity_rank = 0 if capacity == "dropless" else (1 if capacity.startswith("cf=1.0") else 2)
    return (capacity_rank, -_float(row, "mean_mfu_pct_of_peak"), -_float(row, "median_tokens_per_second"))


def _choose_dense(rows: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    if not ok_rows:
        return None, []
    largest = max(ok_rows, key=lambda row: _int(row, "micro_batch_size"))
    best = max(ok_rows, key=lambda row: _float(row, "mean_mfu_pct_of_peak"))
    if _float(best, "mean_mfu_pct_of_peak") >= _float(largest, "mean_mfu_pct_of_peak") * 1.02:
        winner = best
    else:
        winner = largest
    rejected = [row for row in ok_rows if row is not winner]
    return winner, rejected


def _choose_moe(rows: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    if not ok_rows:
        return None, []
    ok_rows.sort(key=_sort_moe_candidates)
    winner = ok_rows[0]
    if _int(winner, "ep") == 4:
        ep2_rows = [row for row in ok_rows if _int(row, "ep") == 2 and _sort_moe_candidates(row)[0] <= _sort_moe_candidates(winner)[0]]
        if ep2_rows:
            ep2 = min(ep2_rows, key=_sort_moe_candidates)
            winner_mfu = _float(winner, "mean_mfu_pct_of_peak")
            ep2_mfu = _float(ep2, "mean_mfu_pct_of_peak")
            if winner_mfu > 0 and ep2_mfu >= winner_mfu * 0.98:
                winner = ep2
    rejected = [row for row in ok_rows if row is not winner]
    return winner, rejected


def _promotion_table(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    candidates_by_scale: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        scale_label = str(row.get("scale_label", "")).strip()
        stage = str(row.get("stage", "")).strip()
        is_promotion_stage = stage in PROMOTION_STAGES or (
            stage and not any(stage.startswith(prefix) for prefix in NON_PROMOTION_STAGE_PREFIXES)
        )
        if not is_promotion_stage or _ladder_and_experts(scale_label) is None:
            continue
        candidates_by_scale.setdefault(scale_label, []).append(row)

    promoted: list[dict[str, Any]] = []
    rejected: dict[str, list[dict[str, Any]]] = {}
    for ladder_key in THESIS_SWITCH_LADDERS:
        for experts in THESIS_SWITCH_EXPERT_COUNTS:
            scale_label = _scale(ladder_key, experts)
            candidates = candidates_by_scale.get(scale_label, [])
            if experts == 1:
                winner, rejected_rows = _choose_dense(candidates)
            else:
                winner, rejected_rows = _choose_moe(candidates)
            if winner is None:
                ladder = THESIS_SWITCH_LADDERS[ladder_key]["thesis_ladder"]
                promoted.append(
                    {
                        "scale_label": scale_label,
                        "ladder": ladder,
                        "experts": experts,
                        "status": "pending",
                    }
                )
            else:
                ladder, parsed_experts = _ladder_and_experts(scale_label) or ("", 0)
                winner = dict(winner)
                winner["ladder"] = ladder
                winner["experts"] = parsed_experts
                winner["capacity_mode"] = "dense" if parsed_experts == 1 else _capacity_mode(winner)
                winner["drop_metrics"] = "n/a" if parsed_experts == 1 else _drop_metrics(winner)
                promoted.append(winner)
                rejected[scale_label] = rejected_rows
    return promoted, rejected


def _profile_name(row: dict[str, Any]) -> str:
    root = str(row.get("row_root", "")).strip()
    if not root:
        return ""
    config_path = Path(root) / "scaling_config.json"
    if not config_path.exists():
        return ""
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return ""
    profiles = config.get("profiles", {})
    if isinstance(profiles, dict) and profiles:
        return next(iter(profiles))
    return ""


def _format_metric(row: dict[str, Any], key: str) -> str:
    value = str(row.get(key, "")).strip()
    return value if value else "pending"


def _write_markdown(path: Path, rows: list[dict[str, Any]], rejected: dict[str, list[dict[str, Any]]]) -> None:
    lines = [
        "# A100 Core Model MFU Optimization Report",
        "",
        "This report is dataset-independent. It promotes one A100 training layout per",
        "`(ladder, E)` for the 4 x 4 thesis Switch/SwiGLU core-model grid.",
        "",
        "Promotion policy: prefer dropless MoE routing; use `capacity_factor=1.0`",
        "without expert-input padding only as the first fallback and report drop",
        "metrics. Lower capacity factors are diagnostics only.",
        "",
        "## Promoted Layouts",
        "",
        "| ladder | E | scale | status | TP/PP/CP/EP/ETP | DP/EDP | MBS | GBS | seq | capacity | MFU % | TFLOP/s/GPU | tok/s/GPU | step ms | memory alloc/reserved | drop metrics |",
        "| --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        if row.get("status") == "pending":
            lines.append(
                "| {ladder} | {experts} | `{scale}` | pending | pending | pending | pending | pending | 2048 | pending | pending | pending | pending | pending | pending | pending |".format(
                    ladder=row.get("ladder", ""),
                    experts=row.get("experts", ""),
                    scale=row.get("scale_label", ""),
                )
            )
            continue
        tok_per_gpu = ""
        tok_s = _float(row, "median_tokens_per_second", math.nan)
        gpus = _int(row, "num_gpus", 0)
        if gpus > 0 and not math.isnan(tok_s):
            tok_per_gpu = f"{tok_s / gpus:.2f}"
        lines.append(
            "| {ladder} | {experts} | `{scale}` | {status} | {tp}/{pp}/{cp}/{ep}/{etp} | {dp}/{edp} | {mbs} | {gbs} | {seq} | {capacity} | {mfu} | {tflops} | {tok_gpu} | {step} | {alloc}/{reserved} GB | {drop} |".format(
                ladder=row.get("ladder", ""),
                experts=row.get("experts", ""),
                scale=row.get("scale_label", ""),
                status=row.get("status", ""),
                tp=row.get("tp", ""),
                pp=row.get("pp", ""),
                cp=row.get("cp", ""),
                ep=row.get("ep", ""),
                etp=row.get("etp", ""),
                dp=row.get("dp", ""),
                edp=row.get("edp", ""),
                mbs=row.get("micro_batch_size", ""),
                gbs=row.get("global_batch_size", ""),
                seq=row.get("seq_length", ""),
                capacity=row.get("capacity_mode", ""),
                mfu=_format_metric(row, "mean_mfu_pct_of_peak"),
                tflops=_format_metric(row, "mean_model_tflops_per_gpu"),
                tok_gpu=tok_per_gpu or "pending",
                step=_format_metric(row, "median_step_ms"),
                alloc=_format_metric(row, "max_allocated_gb"),
                reserved=_format_metric(row, "max_reserved_gb"),
                drop=row.get("drop_metrics", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Recommended Commands",
            "",
            "Use the matrix driver and the generated per-row profile for exact reruns.",
            "",
            "| scale | stage | variant | generated config | profile | row root |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in rows:
        if row.get("status") == "pending":
            lines.append(f"| `{row.get('scale_label', '')}` | pending | pending | pending | pending | pending |")
            continue
        root = str(row.get("row_root", ""))
        lines.append(
            "| `{scale}` | `{stage}` | `{variant}` | `{config}` | `{profile}` | `{root}` |".format(
                scale=row.get("scale_label", ""),
                stage=row.get("stage", ""),
                variant=row.get("variant_label", ""),
                config=str(Path(root) / "scaling_config.json") if root else "",
                profile=_profile_name(row),
                root=root,
            )
        )
    lines.extend(["", "## Rejected Alternatives", ""])
    any_rejected = False
    for scale_label in sorted(rejected):
        rows_for_scale = rejected[scale_label]
        if not rows_for_scale:
            continue
        any_rejected = True
        lines.append(f"### `{scale_label}`")
        lines.append("")
        lines.append("| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |")
        lines.append("| --- | --- | ---: | ---: | ---: | --- |")
        promoted_mfu = max((_float(row, "mean_mfu_pct_of_peak") for row in rows if row.get("scale_label") == scale_label), default=0.0)
        for row in sorted(rows_for_scale, key=lambda item: _float(item, "mean_mfu_pct_of_peak"), reverse=True)[:8]:
            reason = "lower MFU"
            if _int(row, "ep") == 4:
                reason = "more EP/NCCL exposure unless clearly faster"
            if _capacity_mode(row) not in {"dropless", "cf=1.0, pad=false"}:
                reason = "diagnostic capacity mode"
            if _float(row, "mean_mfu_pct_of_peak") >= promoted_mfu * 0.98:
                reason = "near tie; simpler promoted layout preferred"
            lines.append(
                "| `{variant}` | {tp}/{pp}/{cp}/{ep}/{etp} | {mbs} | {mfu} | {tok} | {reason} |".format(
                    variant=row.get("variant_label", ""),
                    tp=row.get("tp", ""),
                    pp=row.get("pp", ""),
                    cp=row.get("cp", ""),
                    ep=row.get("ep", ""),
                    etp=row.get("etp", ""),
                    mbs=row.get("micro_batch_size", ""),
                    mfu=_format_metric(row, "mean_mfu_pct_of_peak"),
                    tok=_format_metric(row, "median_tokens_per_second"),
                    reason=reason,
                )
            )
        lines.append("")
    if not any_rejected:
        lines.append("No completed alternatives are available yet.")
    lines.extend(
        [
            "",
            "## Profiling Gate",
            "",
            "Profile only promoted or near-promoted rows: one dense winner, best E4,",
            "best E16, best E32, and every promoted row below 30% MFU. Profiler rows",
            "are attribution evidence only; clean non-profiler rows remain the MFU",
            "source of truth.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _validate_matrix(matrix_path: Path) -> list[str]:
    matrix = _load_yaml(_as_repo_path(matrix_path))
    errors: list[str] = []
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults"), dict) else {}
    if matrix.get("hardware") != "a100":
        errors.append("matrix.hardware must be a100")
    if float(matrix.get("peak_tflops_per_gpu", defaults.get("peak_tflops_per_gpu", 0.0)) or 0.0) != 312.0:
        errors.append("A100 BF16 peak must be 312.0 TFLOP/s/GPU")
    if int(defaults.get("seq_length", 0) or 0) != 2048:
        errors.append("defaults.seq_length must be 2048")
    if int(defaults.get("max_gpus_per_node", 0) or 0) != 4:
        errors.append("defaults.max_gpus_per_node must keep probes on one 4xA100 node")
    env = defaults.get("env", {}) if isinstance(defaults.get("env"), dict) else {}
    for key, expected in REQUIRED_ENV.items():
        if str(env.get(key, "")) != expected:
            errors.append(f"defaults.env.{key} must be {expected}")
    overrides = {str(item).strip() for item in defaults.get("overrides", [])}
    missing = sorted(REQUIRED_DEFAULT_OVERRIDES - overrides)
    if missing:
        errors.append("missing required default overrides: " + ", ".join(missing))

    expected_stage_scales = {
        "smoke_a_e1_e4": ["thesis_a_e1", "thesis_a_e4"],
        "dense_e1_mfu_sweep": [_scale(key, 1) for key in THESIS_SWITCH_LADDERS],
        "moe_e4_mfu_sweep": [_scale(key, 4) for key in THESIS_SWITCH_LADDERS],
        "moe_e16_mfu_sweep": [_scale(key, 16) for key in THESIS_SWITCH_LADDERS],
        "moe_e32_mfu_sweep": [_scale(key, 32) for key in THESIS_SWITCH_LADDERS],
    }
    stages = matrix.get("stages", {}) if isinstance(matrix.get("stages"), dict) else {}
    for stage, scales in expected_stage_scales.items():
        cfg = stages.get(stage, {})
        if not isinstance(cfg, dict):
            errors.append(f"missing stage {stage}")
            continue
        if list(cfg.get("scales", [])) != scales:
            errors.append(f"{stage}.scales must be {scales}")
        if stage != "smoke_a_e1_e4" and list(cfg.get("gpus", [])) != [4]:
            errors.append(f"{stage}.gpus must be [4]")

    expected_variants = {
        "dense_e1_mfu_sweep": {"dp4_mbs4", "dp4_mbs8", "dp4_mbs16"},
        "moe_e4_mfu_sweep": {
            "ep1_dp4_mbs4",
            "ep1_dp4_mbs8",
            "ep2_dp4_mbs4",
            "ep2_dp4_mbs8",
            "ep4_dp4_mbs4",
            "ep4_dp4_mbs8",
        },
        "moe_e16_mfu_sweep": {
            "ep2_dp4_mbs2",
            "ep2_dp4_mbs4",
            "ep2_dp4_mbs8",
            "ep4_dp4_mbs2",
            "ep4_dp4_mbs4",
            "ep4_dp4_mbs8",
        },
        "moe_e32_mfu_sweep": {
            "ep2_dp4_mbs1",
            "ep2_dp4_mbs2",
            "ep2_dp4_mbs4",
            "ep4_dp4_mbs1",
            "ep4_dp4_mbs2",
            "ep4_dp4_mbs4",
        },
    }
    for stage, expected in expected_variants.items():
        cfg = stages.get(stage, {})
        labels = {str(item.get("label", "")) for item in cfg.get("variants", []) if isinstance(item, dict)}
        if labels != expected:
            errors.append(f"{stage}.variants mismatch: expected {sorted(expected)}, got {sorted(labels)}")

    for stage in CORE_STAGES:
        try:
            rows = _build_rows(matrix, stage, max_gpus=4)
        except SystemExit as exc:
            errors.append(f"{stage} cannot build rows: {exc}")
            continue
        for row in rows:
            if row.num_nodes != 1:
                errors.append(f"{row.run_id} uses {row.num_nodes} nodes; keep single-node during promotion")
            if row.seq_length != 2048:
                errors.append(f"{row.run_id} has seq_length={row.seq_length}, expected 2048")
            if row.tensor_parallel != 1 or row.pipeline_parallel != 1 or row.context_parallel != 1:
                errors.append(f"{row.run_id} changes TP/PP/CP before fit requires it")
            if row.scale_label.endswith("_e1") and row.expert_parallel != 1:
                errors.append(f"{row.run_id} dense E=1 must use EP=1")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=MATRIX_PATH)
    parser.add_argument("--validate-matrix", action="store_true")
    parser.add_argument("--results-csv", type=Path, action="append", default=[])
    parser.add_argument("--output-md", type=Path, default=Path("docs/a100_core_model_optimization_report.md"))
    args = parser.parse_args()

    if args.validate_matrix:
        errors = _validate_matrix(args.matrix)
        if errors:
            for error in errors:
                print(f"[ERROR] {error}", file=sys.stderr)
            return 1
        print(f"[OK] matrix preflight passed: {args.matrix}")

    if args.results_csv:
        rows = _load_result_rows(args.results_csv)
        promoted, rejected = _promotion_table(rows)
        _write_markdown(_as_repo_path(args.output_md), promoted, rejected)
        completed = sum(1 for row in promoted if row.get("status") != "pending")
        print(f"[OK] wrote {args.output_md} with {completed}/16 completed promotions")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
