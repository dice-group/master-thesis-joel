#!/usr/bin/env python3
"""Select stable local H100 launch configs for the thesis core model grid."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any


SCALE_ORDER = ("thesis_a", "thesis_b", "thesis_c", "thesis_d")
EXPERT_ORDER = (1, 4, 16, 32)
EXPECTED_CORE_KEYS = {(scale, experts) for scale in SCALE_ORDER for experts in EXPERT_ORDER}
DROP_LINE_RE = re.compile(
    r"\[moe_token_drop\].*?"
    r"dropped_assignment_rate:\s*(?P<drop_rate>[0-9.]+).*?"
    r"tokens_with_zero_kept_experts:\s*(?P<zero_kept>[0-9.]+)",
    re.IGNORECASE,
)


def _float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, "") or default)
    except (TypeError, ValueError):
        return default


def _int(row: dict[str, Any], key: str, default: int = 0) -> int:
    try:
        return int(float(row.get(key, "") or default))
    except (TypeError, ValueError):
        return default


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or ["core_model_id"])
        writer.writeheader()
        writer.writerows(rows)


def _result_path(args: argparse.Namespace) -> Path:
    if args.results_csv:
        return Path(args.results_csv)
    if not args.output_root:
        raise SystemExit("Provide --results-csv or --output-root")
    return Path(args.output_root) / "analysis" / "all_probe_results.csv"


def _core_key(row: dict[str, Any]) -> tuple[str, int] | None:
    scale = str(row.get("scale_label", "")).strip()
    family = str(row.get("family", "")).strip()
    if family == "thesis_dense":
        experts = 1
    else:
        experts = (
            _int(row, "thesis_num_experts", 0)
            or _int(row, "num_experts", 0)
            or _int(row, "thesis_default_experts", 0)
        )
    if scale in SCALE_ORDER and experts in EXPERT_ORDER:
        return scale, experts
    return None


def _scaling_config(row: dict[str, Any]) -> dict[str, Any]:
    row_root = Path(str(row.get("row_root", "")).strip())
    path = row_root / "scaling_config.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _profile_from_config(payload: dict[str, Any]) -> dict[str, Any]:
    profiles = payload.get("profiles", {})
    if isinstance(profiles, dict) and profiles:
        first = next(iter(profiles.values()))
        return first if isinstance(first, dict) else {}
    return {}


def _training_overrides(row: dict[str, Any]) -> list[str]:
    profile = _profile_from_config(_scaling_config(row))
    training = profile.get("training", {}) if isinstance(profile, dict) else {}
    overrides = training.get("overrides", []) if isinstance(training, dict) else []
    return [str(item) for item in overrides] if isinstance(overrides, list) else []


def _override_value(overrides: list[str], key: str) -> str | None:
    prefix = f"{key}="
    for item in reversed(overrides):
        raw = str(item).strip()
        if raw.startswith(prefix):
            return raw.removeprefix(prefix).strip().strip("\"'")
    return None


def _capacity_factor(overrides: list[str]) -> float | None:
    raw = _override_value(overrides, "model.moe_expert_capacity_factor")
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return math.nan


def _drop_metrics(row: dict[str, Any]) -> dict[str, float]:
    raw_row_root = str(row.get("row_root", "")).strip()
    if not raw_row_root:
        return {"drop_metric_lines": 0, "max_dropped_assignment_rate": 0.0, "max_tokens_with_zero_kept_experts": 0.0}
    row_root = Path(raw_row_root)
    max_drop_rate = 0.0
    max_zero_kept = 0.0
    line_count = 0
    if not row_root.exists():
        return {"drop_metric_lines": 0, "max_dropped_assignment_rate": 0.0, "max_tokens_with_zero_kept_experts": 0.0}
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
        "max_dropped_assignment_rate": max_drop_rate,
        "max_tokens_with_zero_kept_experts": max_zero_kept,
    }


def _gpu_hours(row: dict[str, Any], token_budget: float) -> float:
    tok_s = _float(row, "median_tokens_per_second", 0.0)
    gpus = max(1, _int(row, "num_gpus", 1))
    return (token_budget / tok_s) * gpus / 3600 if tok_s > 0 else 1e30


def _candidate_record(
    row: dict[str, Any],
    *,
    h100_vram_gb: float,
    max_memory_fraction: float,
    max_drop_rate: float,
    mfu_gate_pct: float,
    token_budget: float,
) -> dict[str, Any]:
    key = _core_key(row)
    if key is None:
        raise ValueError("row is not a thesis core model row")
    scale, experts = key
    overrides = _training_overrides(row)
    drop_metrics = _drop_metrics(row)
    capacity = _capacity_factor(overrides)
    max_allocated_gb = _float(row, "max_allocated_gb", 0.0)
    memory_limit_gb = h100_vram_gb * max_memory_fraction
    status = str(row.get("status", "")).strip()
    reasons: list[str] = []
    if status != "ok":
        reasons.append(f"status={status or 'missing'}")
    mfu_pct = _float(row, "mean_mfu_pct_of_peak", 0.0)
    if mfu_pct <= 0:
        reasons.append("missing_mfu")
    elif mfu_pct < mfu_gate_pct:
        reasons.append(f"mfu<{mfu_gate_pct:g}")
    if max_allocated_gb > 0 and max_allocated_gb > memory_limit_gb:
        reasons.append(f"memory>{memory_limit_gb:.1f}GB")
    if capacity is not None and (math.isnan(capacity) or capacity < 1.0):
        reasons.append(f"capacity_factor={capacity}")
    if experts > 1:
        if drop_metrics["max_tokens_with_zero_kept_experts"] > 0:
            reasons.append("zero_kept_tokens")
        if drop_metrics["max_dropped_assignment_rate"] > max_drop_rate:
            reasons.append(f"drop_rate>{max_drop_rate}")
    stable = not reasons
    return {
        "core_model_id": f"{scale}_e{experts}",
        "scale_label": scale,
        "experts": experts,
        "family": row.get("family", ""),
        "recipe": row.get("recipe", ""),
        "run_id": row.get("run_id", ""),
        "stage": row.get("stage", ""),
        "variant_label": row.get("variant_label", ""),
        "num_gpus": _int(row, "num_gpus", 0),
        "num_nodes": _int(row, "num_nodes", 0),
        "gpus_per_node": _int(row, "gpus_per_node", 0),
        "tp": _int(row, "tp", _int(row, "tensor_parallel", 1)),
        "pp": _int(row, "pp", _int(row, "pipeline_parallel", 1)),
        "cp": _int(row, "cp", _int(row, "context_parallel", 1)),
        "ep": _int(row, "ep", _int(row, "expert_parallel", 1)),
        "etp": _int(row, "etp", _int(row, "expert_tensor_parallel", 1)),
        "dp": _int(row, "dp", _int(row, "data_parallel", 1)),
        "global_batch_size": _int(row, "global_batch_size", 0),
        "micro_batch_size": _int(row, "micro_batch_size", 0),
        "seq_length": _int(row, "seq_length", 0),
        "estimated_active_params": _int(row, "estimated_active_params", 0),
        "estimated_total_params": _int(row, "estimated_total_params", 0),
        "mean_mfu_pct_of_peak": mfu_pct,
        "median_tokens_per_second": _float(row, "median_tokens_per_second", 0.0),
        "estimated_token_budget_gpu_hours": _gpu_hours(row, token_budget),
        "max_allocated_gb": max_allocated_gb,
        "moe_expert_capacity_factor": "" if capacity is None else capacity,
        **drop_metrics,
        "h100_local_stable": stable,
        "rejection_reasons": ";".join(reasons),
        "row_root": row.get("row_root", ""),
        "training_overrides": " | ".join(overrides),
    }


def _select_winners(candidates: list[dict[str, Any]], *, mfu_margin_pct: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    winners: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    missing: list[str] = []
    by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in candidates:
        by_key.setdefault((str(row["scale_label"]), int(row["experts"])), []).append(row)
    for scale, experts in sorted(EXPECTED_CORE_KEYS, key=lambda item: (SCALE_ORDER.index(item[0]), EXPERT_ORDER.index(item[1]))):
        rows = by_key.get((scale, experts), [])
        stable_rows = [row for row in rows if row["h100_local_stable"]]
        if not stable_rows:
            missing.append(f"{scale}_e{experts}")
            rejected.extend(rows)
            continue
        best_mfu = max(float(row["mean_mfu_pct_of_peak"]) for row in stable_rows)
        near_best = [row for row in stable_rows if float(row["mean_mfu_pct_of_peak"]) >= best_mfu - mfu_margin_pct]
        winner = min(
            near_best,
            key=lambda row: (
                float(row["estimated_token_budget_gpu_hours"]),
                -float(row["mean_mfu_pct_of_peak"]),
                int(row["num_gpus"]),
            ),
        )
        winner = dict(winner)
        winner["lock_status"] = "locked_h100_local"
        winners.append(winner)
        rejected.extend(row for row in rows if row["run_id"] != winner["run_id"])
    return winners, rejected, missing


def _write_summary(path: Path, winners: list[dict[str, Any]], rejected: list[dict[str, Any]], missing: list[str]) -> None:
    lines = [
        "# Thesis Local H100 Core Config Locks",
        "",
        f"Locked configs: {len(winners)} / {len(EXPECTED_CORE_KEYS)}",
        f"Rejected/non-winning rows: {len(rejected)}",
        f"Missing configs: {', '.join(missing) if missing else 'none'}",
        "",
        "| core | GPUs | EP | MBS | GBS | MFU % | tok/s | token-budget GPU-h | variant |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in winners:
        lines.append(
            "| {core} | {gpus} | {ep} | {mbs} | {gbs} | {mfu:.2f} | {tok:.2f} | {hours:.2f} | {variant} |".format(
                core=row["core_model_id"],
                gpus=row["num_gpus"],
                ep=row["ep"],
                mbs=row["micro_batch_size"],
                gbs=row["global_batch_size"],
                mfu=float(row["mean_mfu_pct_of_peak"]),
                tok=float(row["median_tokens_per_second"]),
                hours=float(row["estimated_token_budget_gpu_hours"]),
                variant=row["variant_label"],
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-csv", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/thesis_scaling_h100_local"))
    parser.add_argument("--mfu-margin-pct", type=float, default=1.0)
    parser.add_argument("--h100-vram-gb", type=float, default=80.0)
    parser.add_argument("--max-memory-fraction", type=float, default=0.90)
    parser.add_argument("--max-drop-rate", type=float, default=0.05)
    parser.add_argument("--mfu-gate-pct", type=float, default=35.0)
    parser.add_argument("--token-budget", type=float, default=12_000_000_000)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()

    results_path = _result_path(args)
    if not results_path.exists():
        raise SystemExit(f"Missing results CSV: {results_path}")
    raw_rows = _read_csv(results_path)
    candidates = [
        _candidate_record(
            row,
            h100_vram_gb=float(args.h100_vram_gb),
            max_memory_fraction=float(args.max_memory_fraction),
            max_drop_rate=float(args.max_drop_rate),
            mfu_gate_pct=float(args.mfu_gate_pct),
            token_budget=float(args.token_budget),
        )
        for row in raw_rows
        if _core_key(row) is not None
    ]
    winners, rejected, missing = _select_winners(candidates, mfu_margin_pct=float(args.mfu_margin_pct))
    if missing and not args.allow_incomplete:
        print(f"[ERROR] missing locked configs: {', '.join(missing)}")
        exit_code = 2
    else:
        exit_code = 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "locked_h100_local_core_configs.csv", winners)
    _write_csv(args.output_dir / "rejected_h100_local_core_candidates.csv", rejected)
    (args.output_dir / "locked_h100_local_core_configs.json").write_text(json.dumps(winners, indent=2) + "\n", encoding="utf-8")
    _write_summary(args.output_dir / "locked_h100_local_core_configs.md", winners, rejected, missing)
    print(f"[OK] candidates={len(candidates)} locked={len(winners)} output_dir={args.output_dir}")
    if missing:
        print(f"[WARN] missing={','.join(missing)}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
