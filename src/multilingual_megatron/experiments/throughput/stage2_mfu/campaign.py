"""Campaign gates, accounting, status, and deadline-aware orchestration."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

from .common import now, phase_root
from .forecasting import parse_timestamp


def ledger_entries(profile: dict[str, Any]) -> list[dict[str, Any]]:
    path = Path(profile["campaign_root"]) / "campaign_ledger.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def used_gpu_hours(profile: dict[str, Any]) -> float:
    return sum(float(entry.get("active_gpu_hours", 0.0)) for entry in ledger_entries(profile))


def dependency_gate(profile: dict[str, Any], phase_name: str) -> None:
    phase = profile["phases"][phase_name]
    dependency = phase.get("depends_on")
    if not dependency:
        return
    path = phase_root(profile, dependency) / "metrics.json"
    if not path.exists():
        raise RuntimeError(f"phase {phase_name} requires completed {dependency}")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if not metrics.get("valid"):
        raise RuntimeError(f"phase {phase_name} blocked because {dependency} is unhealthy")
    if phase.get("requires_dependency_stable_plateau") and not metrics.get("plateau", {}).get(
        "stable"
    ):
        raise RuntimeError(f"phase {phase_name} blocked because {dependency} has no stable plateau")
    minimum_dependency_tps = phase.get("minimum_dependency_aggregate_tokens_per_second")
    dependency_tps = metrics.get("accepted_window", {}).get("aggregate_tokens_per_second")
    if minimum_dependency_tps is not None and (
        dependency_tps is None or float(dependency_tps) < float(minimum_dependency_tps)
    ):
        raise RuntimeError(
            f"phase {phase_name} blocked because {dependency} throughput "
            f"{dependency_tps} is below {minimum_dependency_tps}"
        )


def phase_run_condition(profile: dict[str, Any], phase_name: str) -> dict[str, Any]:
    """Evaluate an optional throughput gate for a deadline-aware campaign phase."""

    condition = profile["phases"][phase_name].get("run_condition")
    if not condition:
        return {"run": True, "reason": "unconditional"}
    baseline_name = str(condition["baseline_phase"])
    candidate_name = str(condition["candidate_phase"])
    operator = str(condition["operator"])
    threshold = float(condition["threshold_pct"])
    baseline_path = phase_root(profile, baseline_name) / "metrics.json"
    candidate_path = phase_root(profile, candidate_name) / "metrics.json"
    if not baseline_path.exists():
        return {"run": False, "reason": f"missing baseline metrics: {baseline_name}"}
    if not candidate_path.exists():
        candidate_valid = False
        improvement = None
    else:
        candidate_metrics = json.loads(candidate_path.read_text(encoding="utf-8"))
        candidate_valid = bool(candidate_metrics.get("valid"))
        candidate_tps = candidate_metrics.get("accepted_window", {}).get(
            "aggregate_tokens_per_second"
        )
        baseline_metrics = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline_tps = baseline_metrics.get("accepted_window", {}).get(
            "aggregate_tokens_per_second"
        )
        improvement = (
            (float(candidate_tps) / float(baseline_tps) - 1.0) * 100.0
            if candidate_tps and baseline_tps
            else None
        )
    if operator == "candidate_below_or_invalid":
        run = not candidate_valid or improvement is None or improvement < threshold
    elif operator == "candidate_at_least":
        run = candidate_valid and improvement is not None and improvement >= threshold
    else:
        raise ValueError(f"unsupported run-condition operator: {operator}")
    return {
        "run": run,
        "reason": operator,
        "baseline_phase": baseline_name,
        "candidate_phase": candidate_name,
        "candidate_valid": candidate_valid,
        "improvement_pct": improvement,
        "threshold_pct": threshold,
    }


def campaign_status(profile: dict[str, Any]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for phase_name in profile["phases"]:
        metrics_path = phase_root(profile, phase_name) / "metrics.json"
        if metrics_path.exists():
            results[phase_name] = json.loads(metrics_path.read_text(encoding="utf-8"))
    best: dict[str, Any] | None = None
    for phase_name, metrics in results.items():
        if not metrics.get("valid") or not metrics.get("throughput_evidence"):
            continue
        window = metrics.get("accepted_window", {})
        if not window:
            continue
        if best is None or window["logical_6n_mfu_pct"] > best["logical_6n_mfu_pct"]:
            best = {"phase": phase_name, **window}
    comparisons: dict[str, Any] = {}
    protocol = profile.get("measurement_protocol", {})
    baseline_name = protocol.get("baseline_phase")
    baseline_metrics = results.get(str(baseline_name), {}) if baseline_name else {}
    baseline_window = baseline_metrics.get("accepted_window", {})
    baseline_tps = baseline_window.get("aggregate_tokens_per_second")
    for phase_name in protocol.get("candidate_phases", []):
        metrics = results.get(str(phase_name), {})
        window = metrics.get("accepted_window", {})
        candidate_tps = window.get("aggregate_tokens_per_second")
        improvement_pct = None
        if baseline_tps and candidate_tps:
            improvement_pct = (float(candidate_tps) / float(baseline_tps) - 1.0) * 100.0
        comparisons[str(phase_name)] = {
            "available": bool(window),
            "valid": bool(metrics.get("valid")),
            "aggregate_tokens_per_second": candidate_tps,
            "logical_6n_mfu_pct": window.get("logical_6n_mfu_pct"),
            "improvement_over_baseline_pct": improvement_pct,
            "promotion_eligible": bool(metrics.get("valid"))
            and bool(baseline_metrics.get("valid"))
            and improvement_pct is not None
            and improvement_pct >= float(profile["acceptance"]["min_improvement_pct"]),
        }
    return {
        "timestamp": now(),
        "active_gpu_hours_used": used_gpu_hours(profile),
        "active_gpu_hours_cap": profile["max_active_gpu_hours"],
        "best_unprofiled": best,
        "baseline_phase": baseline_name,
        "baseline_unprofiled": {
            "available": bool(baseline_window),
            "valid": bool(baseline_metrics.get("valid")),
            "aggregate_tokens_per_second": baseline_tps,
            "logical_6n_mfu_pct": baseline_window.get("logical_6n_mfu_pct"),
        },
        "unprofiled_comparisons": comparisons,
        "targets": profile["targets"],
        "phases": results,
    }


def dry_run_wave(
    profile: dict[str, Any],
    phases: Sequence[str],
    *,
    run_phase_fn: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    receipts = [run_phase_fn(profile, phase, dry_run=True) for phase in phases]
    return {
        "job_count": 0,
        "job_step_count": sum(
            1 for item in receipts if item["launch_mode"] == "srun"
        ),
        "ssh_extern_leader_count": sum(
            len(item["extern_leader_plan"])
            for item in receipts
            if item["launch_mode"]
            in {"ssh_extern", "ssh_extern_detached", "ssh_extern_gateway_detached"}
        ),
        "maximum_gpu_hours": sum(item["planned_gpu_hours"] for item in receipts),
        "phases": receipts,
    }


def expected_phase_seconds(phase: Mapping[str, Any]) -> int:
    if "expected_runtime_seconds" in phase:
        return int(phase["expected_runtime_seconds"])
    value = str(phase.get("expected_runtime_minutes", ""))
    numbers = [int(item) for item in re.findall(r"\d+", value)]
    if numbers:
        return max(numbers) * 60
    return min(int(phase["timeout_seconds"]), 900)


def run_campaign(
    profile: dict[str, Any],
    phases: Sequence[str],
    *,
    deadline: str | None = None,
    run_phase_fn: Callable[..., dict[str, Any]],
    write_campaign_report_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    search = profile.get("search_window", {})
    deadline_value = deadline or search.get("deadline")
    if not deadline_value:
        raise ValueError("campaign requires --deadline or search_window.deadline")
    end = parse_timestamp(str(deadline_value))
    safety_seconds = int(search.get("safety_margin_seconds", 1200))
    outcomes: list[dict[str, Any]] = []
    for phase_name in phases:
        if phase_name not in profile["phases"]:
            raise ValueError(f"unknown phase: {phase_name}")
        root = phase_root(profile, phase_name)
        if (root / "step_receipt.json").exists():
            outcomes.append({"phase": phase_name, "state": "already_complete"})
            continue
        condition = phase_run_condition(profile, phase_name)
        if not condition["run"]:
            outcomes.append(
                {"phase": phase_name, "state": "skipped_condition", "condition": condition}
            )
            continue
        remaining = (end - dt.datetime.now(end.tzinfo)).total_seconds()
        expected = expected_phase_seconds(profile["phases"][phase_name])
        if remaining < expected + safety_seconds:
            outcomes.append(
                {
                    "phase": phase_name,
                    "state": "skipped_deadline",
                    "remaining_seconds": remaining,
                    "expected_seconds": expected,
                }
            )
            break
        try:
            receipt = run_phase_fn(profile, phase_name)
        except Exception as exc:
            outcomes.append({"phase": phase_name, "state": "launcher_error", "error": str(exc)})
            continue
        outcomes.append(
            {
                "phase": phase_name,
                "state": "valid" if receipt.get("metrics", {}).get("valid") else "rejected",
                "exit_code": receipt.get("exit_code"),
            }
        )
        write_campaign_report_fn(profile)
    return {
        "timestamp": now(),
        "deadline": end.isoformat(),
        "outcomes": outcomes,
        "report": write_campaign_report_fn(profile),
    }
