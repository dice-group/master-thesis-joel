"""Frozen expert-dependent learning-rate calibration for A/B-v2."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any


CALIBRATION_METHOD = "joint_moe_lr_multiplier_v2"
MULTIPLIERS = (2.0 ** -0.5, 1.0, 2.0 ** 0.5)
LADDER_N_NONEMBED = {"A": 27_262_976, "B": 92_012_544}
CALIBRATION_TOKENS = {"A": 545_259_520, "B": 1_840_250_880}
EXPERTS = (1, 4, 16, 32)
TUNING_EXPERTS = frozenset({1, 16})
HOLDOUT_EXPERTS = frozenset({4, 32})
PRIMARY_METRIC = "equal_language_atlas_tao_adjusted_loss"


def joint_moe_base_lr(*, n_nonembed: int, experts: int) -> float:
    if int(n_nonembed) <= 0 or int(experts) <= 0:
        raise ValueError("n_nonembed and experts must be positive")
    return math.exp(8.39 - 0.81 * math.log(int(n_nonembed)) - 0.25 * math.log(int(experts)))


def _multiplier_id(value: float) -> str:
    exponent = math.log2(float(value))
    sign = "p" if exponent >= 0 else "m"
    magnitude = str(abs(exponent)).replace(".", "p")
    return f"log2_{sign}{magnitude}"


@dataclass(frozen=True, slots=True)
class CalibrationRun:
    run_id: str
    ladder: str
    experts: int
    multiplier: float
    base_lr: float
    peak_lr: float
    token_budget: int
    language_count: int
    role: str


def calibration_runs(multipliers: Iterable[float] = MULTIPLIERS) -> list[CalibrationRun]:
    values = tuple(float(value) for value in multipliers)
    if not values or any(value <= 0.0 for value in values):
        raise ValueError("multipliers must be positive")
    if len(values) != len(set(values)):
        raise ValueError("multipliers must be unique")
    runs: list[CalibrationRun] = []
    for ladder in ("A", "B"):
        for experts in EXPERTS:
            base_lr = joint_moe_base_lr(
                n_nonembed=LADDER_N_NONEMBED[ladder],
                experts=experts,
            )
            role = "tuning" if experts in TUNING_EXPERTS else "held_out_validation"
            for multiplier in values:
                runs.append(
                    CalibrationRun(
                        run_id=(
                            f"lr_v2_{ladder.lower()}_e{experts}_{_multiplier_id(multiplier)}"
                        ),
                        ladder=ladder,
                        experts=experts,
                        multiplier=multiplier,
                        base_lr=base_lr,
                        peak_lr=base_lr * multiplier,
                        token_budget=CALIBRATION_TOKENS[ladder],
                        language_count=50,
                        role=role,
                    )
                )
    return runs


def calibration_manifest(multipliers: Iterable[float] = MULTIPLIERS) -> dict[str, Any]:
    runs = calibration_runs(multipliers)
    payload = {
        "schema_version": 1,
        "method": CALIBRATION_METHOD,
        "primary_metric": PRIMARY_METRIC,
        "language_count": 50,
        "multipliers": sorted({run.multiplier for run in runs}),
        "selection_cells": ["A/E1", "A/E16", "B/E1", "B/E16"],
        "held_out_cells": ["A/E4", "A/E32", "B/E4", "B/E32"],
        "runs": [asdict(run) for run in runs],
    }
    payload["manifest_sha256"] = _hash(payload)
    return payload


def _hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def select_multiplier(
    *,
    observations: Iterable[Mapping[str, Any]],
    multipliers: Iterable[float] = MULTIPLIERS,
    lock_boundary_after_extension: bool = False,
) -> dict[str, Any]:
    """Select one global multiplier by mean within-cell excess primary loss."""

    values = tuple(sorted(float(value) for value in multipliers))
    expected_runs = calibration_runs(values)
    tuning_runs = [run for run in expected_runs if run.role == "tuning"]
    observed: dict[tuple[str, int, float], float] = {}
    for row in observations:
        key = (str(row.get("ladder", "")), int(row.get("experts", 0)), float(row.get("multiplier", 0.0)))
        metric = float(row.get(PRIMARY_METRIC, math.nan))
        if key in observed:
            raise ValueError(f"duplicate LR calibration observation: {key}")
        if not math.isfinite(metric):
            raise ValueError(f"non-finite LR calibration metric: {key}")
        observed[key] = metric

    required = {(run.ladder, run.experts, run.multiplier) for run in tuning_runs}
    missing = sorted(required - set(observed))
    if missing:
        raise ValueError(f"missing tuning observations: {missing}")

    excess_by_multiplier = {value: [] for value in values}
    cells: dict[str, Any] = {}
    for ladder in ("A", "B"):
        for experts in sorted(TUNING_EXPERTS):
            cell_values = {
                value: observed[(ladder, experts, value)]
                for value in values
            }
            best = min(cell_values.values())
            for value, loss in cell_values.items():
                excess_by_multiplier[value].append(loss - best)
            cells[f"{ladder}/E{experts}"] = {
                "loss_by_multiplier": {str(value): cell_values[value] for value in values},
                "best_loss": best,
            }

    mean_excess = {
        value: math.fsum(excess_by_multiplier[value]) / len(excess_by_multiplier[value])
        for value in values
    }
    selected = min(values, key=lambda value: (mean_excess[value], abs(math.log2(value)), value))
    boundary = selected in {values[0], values[-1]}
    outward = None
    if boundary and not lock_boundary_after_extension:
        direction = -0.5 if selected == values[0] else 0.5
        outward = 2.0 ** (math.log2(selected) + direction)

    payload = {
        "schema_version": 1,
        "method": CALIBRATION_METHOD,
        "primary_metric": PRIMARY_METRIC,
        "selected_multiplier": selected,
        "mean_within_cell_excess_loss": {
            str(value): mean_excess[value]
            for value in values
        },
        "tuning_cells": cells,
        "winner_on_boundary": boundary,
        "required_outward_multiplier": outward,
        "selection_status": (
            "locked_after_one_extension"
            if boundary and lock_boundary_after_extension
            else ("expand_boundary" if boundary else "locked")
        ),
        "boundary_locked_after_predeclared_single_extension": bool(
            boundary and lock_boundary_after_extension
        ),
    }
    payload["selection_sha256"] = _hash(payload)
    return payload


def verify_selection_hash(payload: Mapping[str, Any]) -> bool:
    candidate = dict(payload)
    expected = candidate.pop("selection_sha256", None)
    return isinstance(expected, str) and expected == _hash(candidate)


def validate_held_out_gate(
    *,
    observations: Iterable[Mapping[str, Any]],
    selection: Mapping[str, Any],
    multipliers: Iterable[float] = MULTIPLIERS,
) -> dict[str, Any]:
    """Check held-out E4/E32 cells for a systematic exponent-direction error.

    The gate deliberately adds no post-hoc loss tolerance.  In every held-out
    cell it records whether the best tested multiplier is below, equal to, or
    above the globally selected multiplier.  Production is blocked only by a
    consistent global direction, opposite A/B directions (size exponent), or
    opposite E4/E32 directions (expert exponent).  Isolated cell preferences
    remain diagnostics rather than a reason to retune.
    """

    selected = float(selection.get("selected_multiplier", math.nan))
    if not math.isfinite(selected) or selected <= 0:
        raise ValueError("selection has no finite positive selected_multiplier")
    if selection.get("selection_status") not in {
        "locked",
        "locked_after_one_extension",
    }:
        raise ValueError("held-out production gate requires a locked LR selection")
    values = tuple(sorted(float(value) for value in multipliers))
    if selected not in values:
        raise ValueError("selected_multiplier must be included in the final candidate grid")

    observed: dict[tuple[str, int, float], float] = {}
    for row in observations:
        key = (
            str(row.get("ladder", "")),
            int(row.get("experts", 0)),
            float(row.get("multiplier", 0.0)),
        )
        metric = float(row.get(PRIMARY_METRIC, math.nan))
        if key in observed:
            raise ValueError(f"duplicate LR calibration observation: {key}")
        if not math.isfinite(metric):
            raise ValueError(f"non-finite LR calibration metric: {key}")
        observed[key] = metric

    heldout_cells = [(ladder, experts) for ladder in ("A", "B") for experts in (4, 32)]
    required = {
        (ladder, experts, multiplier)
        for ladder, experts in heldout_cells
        for multiplier in values
    }
    missing = sorted(required - set(observed))
    if missing:
        raise ValueError(f"missing held-out observations: {missing}")

    cells: dict[str, Any] = {}
    directions: dict[tuple[str, int], int] = {}
    for ladder, experts in heldout_cells:
        losses = {
            multiplier: observed[(ladder, experts, multiplier)]
            for multiplier in values
        }
        best = min(
            values,
            key=lambda value: (
                losses[value],
                abs(math.log2(value / selected)),
                value,
            ),
        )
        direction = (best > selected) - (best < selected)
        directions[(ladder, experts)] = direction
        cells[f"{ladder}/E{experts}"] = {
            "loss_by_multiplier": {str(value): losses[value] for value in values},
            "best_multiplier": best,
            "direction_relative_to_selected": direction,
        }

    reasons: list[str] = []
    direction_values = list(directions.values())
    if direction_values and all(value == direction_values[0] != 0 for value in direction_values):
        reasons.append("all held-out cells prefer the same nonzero multiplier direction")

    a_direction = directions[("A", 4)] if directions[("A", 4)] == directions[("A", 32)] else 0
    b_direction = directions[("B", 4)] if directions[("B", 4)] == directions[("B", 32)] else 0
    if a_direction != 0 and b_direction == -a_direction:
        reasons.append("held-out A and B cells prefer opposite directions (size exponent failure)")

    e4_direction = directions[("A", 4)] if directions[("A", 4)] == directions[("B", 4)] else 0
    e32_direction = directions[("A", 32)] if directions[("A", 32)] == directions[("B", 32)] else 0
    if e4_direction != 0 and e32_direction == -e4_direction:
        reasons.append("held-out E4 and E32 cells prefer opposite directions (expert exponent failure)")

    payload = {
        "schema_version": 1,
        "method": CALIBRATION_METHOD,
        "primary_metric": PRIMARY_METRIC,
        "selected_multiplier": selected,
        "candidate_multipliers": list(values),
        "cells": cells,
        "systematic_failure_reasons": reasons,
        "status": "blocked" if reasons else "ready",
    }
    payload["gate_sha256"] = _hash(payload)
    return payload


__all__ = [
    "CALIBRATION_METHOD",
    "CALIBRATION_TOKENS",
    "EXPERTS",
    "HOLDOUT_EXPERTS",
    "LADDER_N_NONEMBED",
    "MULTIPLIERS",
    "PRIMARY_METRIC",
    "TUNING_EXPERTS",
    "CalibrationRun",
    "calibration_manifest",
    "calibration_runs",
    "joint_moe_base_lr",
    "select_multiplier",
    "validate_held_out_gate",
    "verify_selection_hash",
]
