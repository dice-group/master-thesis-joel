"""Pure production forecasts and fail-closed artifact readiness gates."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any

def parse_timestamp(value: str) -> dt.datetime:
    parsed = dt.datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp needs an explicit UTC offset: {value}")
    return parsed


def production_forecast(
    profile: dict[str, Any],
    tokens_per_second: float,
    *,
    start_at: str | None = None,
    gpu_count: int | None = None,
) -> dict[str, Any]:
    production = profile.get("production", {})
    target_tokens = int(production.get("target_tokens", 70_000_000_000))
    gpu_count = int(gpu_count or profile["required_total_gpus"])
    derate = float(production.get("throughput_derate_fraction", 0.05))
    recovery_hours = float(production.get("recovery_buffer_hours", 6.0))
    conservative_tps = float(tokens_per_second) * (1.0 - derate)
    training_hours = target_tokens / conservative_tps / 3600.0
    measured_gpu_hours = target_tokens / float(tokens_per_second) / 3600.0 * gpu_count
    conservative_gpu_hours = training_hours * gpu_count
    maximum_gpu_hours_raw = production.get("maximum_gpu_hours_per_training")
    maximum_gpu_hours = (
        float(maximum_gpu_hours_raw) if maximum_gpu_hours_raw is not None else None
    )
    target_gpu_hours_raw = production.get("target_gpu_hours_per_training")
    target_gpu_hours = (
        float(target_gpu_hours_raw) if target_gpu_hours_raw is not None else maximum_gpu_hours
    )
    tokens_at_500_gpu_hours = (
        float(tokens_per_second) * (500.0 / gpu_count) * 3600.0
    )
    result: dict[str, Any] = {
        "target_tokens": target_tokens,
        "measured_tokens_per_second": float(tokens_per_second),
        "throughput_derate_fraction": derate,
        "conservative_tokens_per_second": conservative_tps,
        "measured_hours_to_target": target_tokens / float(tokens_per_second) / 3600.0,
        "conservative_hours_to_target": training_hours,
        "measured_gpu_hours_to_target": measured_gpu_hours,
        "conservative_gpu_hours_to_target": conservative_gpu_hours,
        "target_gpu_hours_per_training": target_gpu_hours,
        "maximum_gpu_hours_per_training": maximum_gpu_hours,
        "fits_target_gpu_hours": target_gpu_hours is None
        or conservative_gpu_hours <= target_gpu_hours,
        "fits_maximum_gpu_hours": maximum_gpu_hours is None
        or conservative_gpu_hours <= maximum_gpu_hours,
        "tokens_at_500_gpu_hours": tokens_at_500_gpu_hours,
        "gpu_hours_may_exceed_500": bool(production.get("allow_gpu_hours_above_500", True)),
    }
    end_value = production.get("reservation_end")
    start_value = start_at or production.get("forecast_start")
    if end_value and start_value:
        start = parse_timestamp(str(start_value))
        end = parse_timestamp(str(end_value))
        usable_hours = max(0.0, (end - start).total_seconds() / 3600.0 - recovery_hours)
        required_conservative_tps = (
            target_tokens / (usable_hours * 3600.0) if usable_hours > 0 else math.inf
        )
        required_measured_tps = required_conservative_tps / (1.0 - derate)
        result.update(
            {
                "forecast_start": start.isoformat(),
                "reservation_end": end.isoformat(),
                "recovery_buffer_hours": recovery_hours,
                "usable_training_hours": usable_hours,
                "required_measured_tokens_per_second": required_measured_tps,
                "fits_wallclock_reservation": training_hours <= usable_hours,
                "fits_reservation": training_hours <= usable_hours
                and (
                    maximum_gpu_hours is None
                    or conservative_gpu_hours <= maximum_gpu_hours
                ),
            }
        )
    return result


def scale_out_forecasts(
    profile: dict[str, Any], one_node_tokens_per_second: float
) -> list[dict[str, Any]]:
    """Project reservation fit without pretending scale-out has been measured."""
    production = profile.get("production", {})
    efficiencies = production.get("scale_out_efficiency_assumptions", {"1": 1.0})
    gpus_per_node = int(profile["required_total_gpus"])
    rows: list[dict[str, Any]] = []
    for raw_nodes, raw_efficiency in efficiencies.items():
        nodes = int(raw_nodes)
        efficiency = float(raw_efficiency)
        aggregate_tps = float(one_node_tokens_per_second) * nodes * efficiency
        forecast = production_forecast(
            profile,
            aggregate_tps,
            gpu_count=gpus_per_node * nodes,
        )
        rows.append(
            {
                "nodes": nodes,
                "gpus": gpus_per_node * nodes,
                "assumed_scale_efficiency": efficiency,
                "projected_tokens_per_second": aggregate_tps,
                "projected_hours_to_70b_derated": forecast.get(
                    "conservative_hours_to_target"
                ),
                "projected_gpu_hours_to_70b_derated": forecast.get(
                    "conservative_gpu_hours_to_target"
                ),
                "fits_wallclock_reservation": forecast.get(
                    "fits_wallclock_reservation"
                ),
                "fits_target_gpu_hours": forecast.get("fits_target_gpu_hours"),
                "fits_maximum_gpu_hours": forecast.get("fits_maximum_gpu_hours"),
                "fits_reservation": forecast.get("fits_reservation"),
                "evidence": "projection_requires_reservation_scale_gate",
            }
        )
    return sorted(rows, key=lambda row: int(row["nodes"]))


def production_readiness(profile: dict[str, Any]) -> dict[str, Any]:
    """Expose production blockers as explicit file gates in every report."""
    configured = profile.get("production", {}).get("readiness_artifacts", {})
    artifacts: dict[str, Any] = {}
    for name, raw_path in configured.items():
        path = Path(str(raw_path)).expanduser().resolve()
        artifacts[str(name)] = {"path": str(path), "exists": path.is_file()}
    blockers = [name for name, row in artifacts.items() if not row["exists"]]
    return {
        "ready": bool(artifacts) and not blockers,
        "blockers": blockers,
        "artifacts": artifacts,
    }
