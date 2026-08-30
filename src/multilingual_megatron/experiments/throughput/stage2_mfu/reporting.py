"""Reader-facing campaign tables, confirmations, and decision reports."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

from .common import json_dump, now, phase_root
from .forecasting import (
    production_forecast,
    production_readiness,
    scale_out_forecasts,
)


def campaign_rows(profile: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for phase_name, phase in profile["phases"].items():
        metrics_path = phase_root(profile, phase_name) / "metrics.json"
        if not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        window = metrics.get("accepted_window", {})
        tps = window.get("aggregate_tokens_per_second")
        forecast = production_forecast(profile, float(tps)) if tps else {}
        rows.append(
            {
                "phase": phase_name,
                "role": phase.get("role", ""),
                "semantic_class": phase.get("semantic_class", "strict_comparable"),
                "valid": bool(metrics.get("valid")),
                "throughput_evidence": bool(metrics.get("throughput_evidence")),
                "micro_batch_size": metrics.get("effective_micro_batch_size"),
                "global_batch_size": metrics.get("effective_global_batch_size"),
                "precision": metrics.get("effective_precision"),
                "tokens_per_second": tps,
                "logical_6n_mfu_pct": window.get("logical_6n_mfu_pct"),
                "median_step_ms": window.get("median_step_ms"),
                "memory_headroom_gib": metrics.get("memory_headroom_gib"),
                "dropped_assignment_rate": metrics.get("token_drop_health", {}).get(
                    "max_dropped_assignment_rate"
                ),
                "tokens_with_zero_kept_experts": metrics.get("token_drop_health", {}).get(
                    "max_tokens_with_zero_kept_experts"
                ),
                "hours_to_70b_derated": forecast.get("conservative_hours_to_target"),
                "gpu_hours_to_70b_derated": forecast.get("conservative_gpu_hours_to_target"),
                "fits_reservation": forecast.get("fits_reservation"),
                "declared_variations": ",".join(phase.get("declared_variations", [])),
            }
        )
    return sorted(
        rows,
        key=lambda row: float(row["tokens_per_second"] or 0.0),
        reverse=True,
    )


def confirmation_summaries(
    profile: dict[str, Any], rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    by_phase = {str(row["phase"]): row for row in rows}
    groups = profile.get("measurement_protocol", {}).get("confirmation_groups", {})
    result: dict[str, Any] = {}
    for name, spec in groups.items():
        baseline_name = str(spec["baseline_phase"])
        candidate_names = [str(value) for value in spec["candidate_phases"]]
        baseline = by_phase.get(baseline_name)
        candidates = [by_phase.get(phase_name) for phase_name in candidate_names]
        complete = bool(
            baseline
            and baseline.get("valid")
            and baseline.get("tokens_per_second")
            and all(
                row
                and row.get("valid")
                and row.get("throughput_evidence")
                and row.get("tokens_per_second")
                for row in candidates
            )
        )
        summary: dict[str, Any] = {
            "baseline_phase": baseline_name,
            "candidate_phases": candidate_names,
            "complete": complete,
            "promotion_eligible": False,
        }
        observed_values = [
            float(row["tokens_per_second"])
            for row in candidates
            if row
            and row.get("valid")
            and row.get("throughput_evidence")
            and row.get("tokens_per_second")
        ]
        summary["observed_candidate_tokens_per_second"] = observed_values
        summary["missing_candidate_phases"] = [
            phase_name
            for phase_name, row in zip(candidate_names, candidates)
            if not (
                row
                and row.get("valid")
                and row.get("throughput_evidence")
                and row.get("tokens_per_second")
            )
        ]
        if baseline and baseline.get("valid") and baseline.get("tokens_per_second"):
            baseline_tps = float(baseline["tokens_per_second"])
            min_improvement = float(spec.get("minimum_improvement_pct", 2.0))
            # Bound the best median still possible by treating every missing
            # repeat as infinitely fast.  If that optimistic bound misses the
            # threshold, further repeats cannot alter the rejection decision.
            optimistic = observed_values + [
                math.inf
            ] * (len(candidate_names) - len(observed_values))
            optimistic_median = statistics.median(optimistic) if optimistic else math.inf
            optimistic_improvement = (
                (optimistic_median / baseline_tps - 1.0) * 100.0
                if math.isfinite(optimistic_median)
                else math.inf
            )
            summary.update(
                {
                    "baseline_tokens_per_second": baseline_tps,
                    "minimum_improvement_pct": min_improvement,
                    "maximum_possible_median_tokens_per_second": (
                        optimistic_median if math.isfinite(optimistic_median) else None
                    ),
                    "maximum_possible_improvement_pct": (
                        optimistic_improvement
                        if math.isfinite(optimistic_improvement)
                        else None
                    ),
                    "promotion_impossible": optimistic_improvement < min_improvement,
                }
            )
        if complete:
            values = [float(row["tokens_per_second"]) for row in candidates if row]
            candidate_median = statistics.median(values)
            baseline_tps = float(baseline["tokens_per_second"])
            spread = (max(values) - min(values)) / candidate_median * 100.0
            improvement = (candidate_median / baseline_tps - 1.0) * 100.0
            max_spread = float(spec.get("maximum_repeat_spread_pct", 3.0))
            min_improvement = float(spec.get("minimum_improvement_pct", 2.0))
            summary.update(
                {
                    "baseline_tokens_per_second": baseline_tps,
                    "candidate_tokens_per_second": values,
                    "candidate_median_tokens_per_second": candidate_median,
                    "repeat_spread_pct": spread,
                    "improvement_over_baseline_pct": improvement,
                    "maximum_repeat_spread_pct": max_spread,
                    "minimum_improvement_pct": min_improvement,
                    "promotion_eligible": spread <= max_spread
                    and improvement >= min_improvement,
                }
            )
        result[str(name)] = summary
    return result


def write_campaign_report(profile: dict[str, Any]) -> dict[str, Any]:
    root = Path(profile["campaign_root"])
    root.mkdir(parents=True, exist_ok=True)
    rows = campaign_rows(profile)
    fieldnames = list(rows[0]) if rows else ["phase"]
    with (root / "leaderboard.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    valid = [
        row
        for row in rows
        if row["valid"] and row["throughput_evidence"] and row["tokens_per_second"]
    ]
    confirmations = confirmation_summaries(profile, rows)
    rejected_candidates = {
        phase_name
        for summary in confirmations.values()
        if not summary.get("promotion_eligible")
        and (summary.get("complete") or summary.get("promotion_impossible"))
        for phase_name in summary.get("candidate_phases", [])
    }
    decision_valid = [row for row in valid if row["phase"] not in rejected_candidates]
    strict = [row for row in decision_valid if row["semantic_class"] == "strict_comparable"]
    observed_best = valid[0] if valid else None
    best = decision_valid[0] if decision_valid else None
    best_strict = strict[0] if strict else None
    target = int(profile.get("production", {}).get("target_tokens", 70_000_000_000))
    scale_out = (
        scale_out_forecasts(profile, float(best["tokens_per_second"])) if best else []
    )
    smallest_projected_fit = next(
        (row for row in scale_out if row.get("fits_reservation")), None
    )
    decision = {
        "timestamp": now(),
        "best_any": best,
        "best_observed_unpromoted": observed_best if observed_best != best else None,
        "best_strict_comparable": best_strict,
        "provisional_one_node_production_eligible": bool(best and best.get("fits_reservation")),
        "scale_out_projections": scale_out,
        "smallest_projected_reservation_fit": smallest_projected_fit,
        "production_readiness": production_readiness(profile),
        "confirmation_summaries": confirmations,
        "eligibility_caveat": "Requires a second matched real-data confirmation, native-data gates, LR calibration, and manual approval.",
        "target_tokens": target,
        "rows": rows,
    }
    json_dump(root / "campaign_status.json", decision)
    lines = ["# Qwen one-node throughput decision", ""]
    if best:
        lines.extend(
            [
                f"- Fastest valid phase: `{best['phase']}` ({best['semantic_class']}).",
                f"- Throughput: {float(best['tokens_per_second']):,.2f} tokens/s.",
                f"- Logical MFU: {float(best['logical_6n_mfu_pct']):.3f}%.",
                f"- Derated 70B forecast: {float(best['hours_to_70b_derated']):.2f} hours / {float(best['gpu_hours_to_70b_derated']):.1f} H100 GPU-hours.",
                f"- Reservation fit at the declared start: **{'YES' if best['fits_reservation'] else 'NO'}**.",
            ]
        )
    else:
        lines.append("- No valid unprofiled throughput result is available.")
    if best_strict and best_strict is not best:
        lines.append(
            f"- Strict-comparable winner: `{best_strict['phase']}` at {float(best_strict['tokens_per_second']):,.2f} tokens/s."
        )
    if smallest_projected_fit:
        lines.append(
            "- Smallest projected reservation fit: "
            f"{smallest_projected_fit['nodes']} nodes / {smallest_projected_fit['gpus']} GPUs "
            f"at {float(smallest_projected_fit['assumed_scale_efficiency']) * 100:.0f}% assumed scale efficiency; "
            "this is a projection and must pass a reservation scale gate."
        )
    for name, confirmation in confirmations.items():
        if confirmation["complete"]:
            lines.append(
                f"- Confirmation `{name}`: {float(confirmation['candidate_median_tokens_per_second']):,.2f} tokens/s median, "
                f"{float(confirmation['repeat_spread_pct']):.2f}% spread, "
                f"{float(confirmation['improvement_over_baseline_pct']):+.2f}% versus baseline; "
                f"promotion **{'PASS' if confirmation['promotion_eligible'] else 'FAIL'}**."
            )
    lines.extend(
        [
            "- The 500 GPU-hour point is retained as a checkpoint; training may continue beyond it to reach the token target within the reservation.",
            "- Production readiness: "
            + (
                "READY"
                if decision["production_readiness"]["ready"]
                else "BLOCKED by "
                + ", ".join(decision["production_readiness"]["blockers"])
            )
            + ".",
            "- Long production remains manually gated.",
            "",
        ]
    )
    (root / "decision.md").write_text("\n".join(lines), encoding="utf-8")
    return decision
