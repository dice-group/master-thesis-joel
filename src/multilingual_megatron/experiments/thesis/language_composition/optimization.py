"""Exact resource-constrained lexicographic K12 optimization."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, lil_matrix, vstack

from .common import SelectionError, SelectionInputs, mixture_stats, resource_violations
from .distances import DistanceBundle, PRIMARY_AXES, mean_pairwise_distance


@dataclass(frozen=True)
class AffineExpression:
    coefficients: np.ndarray
    constant: float = 0.0

    def value(self, solution: np.ndarray) -> float:
        return float(np.dot(self.coefficients, solution) + self.constant)

    def minus(self, other: "AffineExpression") -> "AffineExpression":
        return AffineExpression(
            coefficients=self.coefficients - other.coefficients,
            constant=self.constant - other.constant,
        )


@dataclass(frozen=True)
class ConstraintSpec:
    name: str
    coefficients: dict[int, float]
    lower: float = -math.inf
    upper: float = math.inf


@dataclass(frozen=True)
class SolveOutcome:
    solution: np.ndarray
    selected_languages: tuple[str, ...]
    selected_local_indices: tuple[int, ...]
    objective_value: float
    trace: dict[str, Any]


@dataclass(frozen=True)
class ArmOptimization:
    arm: str
    languages: tuple[str, ...]
    raw_scores: dict[str, float]
    normalized_scores: dict[str, float]
    sorted_objective: tuple[float, float, float]
    winning_axis_order: tuple[str, str, str]
    canonical_index_tuple: tuple[int, ...]


@dataclass(frozen=True)
class OptimizationRun:
    frame_name: str
    candidate_languages: tuple[str, ...]
    feasible_ranges: dict[str, dict[str, Any]]
    compact: ArmOptimization
    diverse: ArmOptimization
    solver_trace: tuple[dict[str, Any], ...]
    solver_model: dict[str, Any]


class SelectionModel:
    """Linearized K12 selection model with 50 binary membership variables."""

    def __init__(
        self,
        inputs: SelectionInputs,
        bundle: DistanceBundle,
        *,
        candidate_languages: Sequence[str],
        frame_name: str,
    ) -> None:
        self.inputs = inputs
        self.bundle = bundle
        self.languages = tuple(candidate_languages)
        self.frame_name = frame_name
        policy = inputs.spec["selection_policy"]
        resource = inputs.spec["resource_policy"]
        self.set_size = int(policy["set_size"])
        self.required_language = str(policy["required_language"])
        self.alpha = float(resource["alpha"])
        self.total_tokens = int(resource["total_tokens"])
        self.english_probability = float(resource["reference_english_probability"])
        self.english_tolerance = float(
            resource["english_probability_absolute_tolerance"]
        )
        self.effective_count = float(resource["reference_effective_language_count"])
        self.effective_tolerance = float(
            resource["effective_language_count_absolute_tolerance"]
        )
        if self.required_language not in self.languages:
            raise SelectionError("Required language is absent from optimization frame")
        if len(self.languages) < self.set_size:
            raise SelectionError("Optimization frame is smaller than the requested set")
        if not set(self.languages).issubset(bundle.languages):
            raise SelectionError("Optimization frame is not a subset of the distance frame")

        self.language_count = len(self.languages)
        self.pairs = tuple(
            (first, second)
            for first in range(self.language_count)
            for second in range(first + 1, self.language_count)
        )
        self.pair_variable_offset = self.language_count
        self.variable_count = self.language_count + len(self.pairs)
        self.variable_names = tuple(
            [f"x:{language}" for language in self.languages]
            + [
                f"y:{self.languages[first]}:{self.languages[second]}"
                for first, second in self.pairs
            ]
        )
        self.frame_indices = tuple(bundle.languages.index(item) for item in self.languages)
        self.availability = np.asarray(
            [inputs.availability_tokens[item] for item in self.languages], dtype=float
        )
        anchor = self.languages.index(self.required_language)
        raw_weights = self.availability**self.alpha
        self.weights = raw_weights / raw_weights[anchor]
        self.rows = self._build_rows(anchor)
        self.base_matrix, self.base_lower, self.base_upper = self._matrix(self.rows)
        self.bounds = Bounds(
            np.zeros(self.variable_count, dtype=float),
            np.ones(self.variable_count, dtype=float),
        )
        self.integrality = np.concatenate(
            [
                np.ones(self.language_count, dtype=int),
                np.zeros(len(self.pairs), dtype=int),
            ]
        )
        self.raw_expressions = {
            axis: self._mean_expression(bundle.primary[axis]) for axis in PRIMARY_AXES
        }

    def _build_rows(self, anchor: int) -> list[ConstraintSpec]:
        rows = [
            ConstraintSpec(
                "cardinality",
                {index: 1.0 for index in range(self.language_count)},
                float(self.set_size),
                float(self.set_size),
            ),
            ConstraintSpec("required_language", {anchor: 1.0}, 1.0, 1.0),
        ]
        for pair_index, (first, second) in enumerate(self.pairs):
            product = self.pair_variable_offset + pair_index
            rows.extend(
                [
                    ConstraintSpec(
                        f"pair_upper_first:{pair_index}",
                        {product: 1.0, first: -1.0},
                        upper=0.0,
                    ),
                    ConstraintSpec(
                        f"pair_upper_second:{pair_index}",
                        {product: 1.0, second: -1.0},
                        upper=0.0,
                    ),
                    ConstraintSpec(
                        f"pair_lower:{pair_index}",
                        {product: 1.0, first: -1.0, second: -1.0},
                        lower=-1.0,
                    ),
                ]
            )

        weight_coefficients = {
            index: float(self.weights[index]) for index in range(self.language_count)
        }
        rows.append(
            ConstraintSpec(
                "english_probability",
                weight_coefficients,
                lower=1.0 / (self.english_probability + self.english_tolerance),
                upper=1.0 / (self.english_probability - self.english_tolerance),
            )
        )

        squared_sum: dict[int, float] = {
            index: float(self.weights[index] ** 2)
            for index in range(self.language_count)
        }
        for pair_index, (first, second) in enumerate(self.pairs):
            squared_sum[self.pair_variable_offset + pair_index] = float(
                2.0 * self.weights[first] * self.weights[second]
            )
        denominator = {
            index: float(self.weights[index] ** 2)
            for index in range(self.language_count)
        }
        lower_effective = self.effective_count - self.effective_tolerance
        upper_effective = self.effective_count + self.effective_tolerance
        rows.append(
            ConstraintSpec(
                "effective_language_count_lower",
                {
                    index: squared_sum.get(index, 0.0)
                    - lower_effective * denominator.get(index, 0.0)
                    for index in squared_sum
                },
                lower=0.0,
            )
        )
        rows.append(
            ConstraintSpec(
                "effective_language_count_upper",
                {
                    index: squared_sum.get(index, 0.0)
                    - upper_effective * denominator.get(index, 0.0)
                    for index in squared_sum
                },
                upper=0.0,
            )
        )

        for selected_index, language in enumerate(self.languages):
            availability_fraction = self.availability[selected_index] / self.total_tokens
            coefficients = {
                index: -float(availability_fraction * self.weights[index])
                for index in range(self.language_count)
            }
            coefficients[selected_index] += float(self.weights[selected_index])
            rows.append(
                ConstraintSpec(
                    f"no_additional_cycling:{language}", coefficients, upper=0.0
                )
            )
        return rows

    def _mean_expression(self, full_matrix: np.ndarray) -> AffineExpression:
        coefficients = np.zeros(self.variable_count, dtype=float)
        pair_count = self.set_size * (self.set_size - 1) // 2
        for pair_index, (first, second) in enumerate(self.pairs):
            full_first = self.frame_indices[first]
            full_second = self.frame_indices[second]
            coefficients[self.pair_variable_offset + pair_index] = (
                float(full_matrix[full_first, full_second]) / pair_count
            )
        return AffineExpression(coefficients)

    def _matrix(
        self, rows: Sequence[ConstraintSpec]
    ) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
        matrix = lil_matrix((len(rows), self.variable_count), dtype=float)
        lower = np.empty(len(rows), dtype=float)
        upper = np.empty(len(rows), dtype=float)
        for row_index, row in enumerate(rows):
            lower[row_index] = row.lower
            upper[row_index] = row.upper
            for variable, value in row.coefficients.items():
                matrix[row_index, variable] = value
        return matrix.tocsr(), lower, upper

    def _extra_matrix(
        self, constraints: Sequence[ConstraintSpec]
    ) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
        if not constraints:
            return csr_matrix((0, self.variable_count)), np.asarray([]), np.asarray([])
        return self._matrix(constraints)

    def solve(
        self,
        expression: AffineExpression,
        *,
        sense: str,
        label: str,
        constraints: Sequence[ConstraintSpec] = (),
    ) -> SolveOutcome:
        if sense not in {"minimize", "maximize"}:
            raise SelectionError(f"Unknown optimization sense: {sense}")
        extra_matrix, extra_lower, extra_upper = self._extra_matrix(constraints)
        matrix = (
            vstack([self.base_matrix, extra_matrix], format="csr")
            if extra_matrix.shape[0]
            else self.base_matrix
        )
        lower = (
            np.concatenate([self.base_lower, extra_lower])
            if extra_lower.size
            else self.base_lower
        )
        upper = (
            np.concatenate([self.base_upper, extra_upper])
            if extra_upper.size
            else self.base_upper
        )
        sign = 1.0 if sense == "minimize" else -1.0
        result = milp(
            sign * expression.coefficients,
            integrality=self.integrality,
            bounds=self.bounds,
            constraints=LinearConstraint(matrix, lower, upper),
            options={"mip_rel_gap": 0.0, "presolve": True},
        )
        gap = getattr(result, "mip_gap", None)
        if result.status != 0 or result.x is None:
            raise SelectionError(
                f"MILP {label} did not prove optimality: status={result.status} {result.message}"
            )
        if gap is None or float(gap) != 0.0:
            raise SelectionError(f"MILP {label} returned nonzero or missing gap: {gap}")
        membership = result.x[: self.language_count]
        if np.max(np.abs(membership - np.rint(membership))) > 1e-6:
            raise SelectionError(f"MILP {label} returned fractional membership")
        selected_indices = tuple(
            index for index, value in enumerate(membership) if value > 0.5
        )
        if len(selected_indices) != self.set_size:
            raise SelectionError(f"MILP {label} selected the wrong number of languages")
        selected = tuple(self.languages[index] for index in selected_indices)
        objective = expression.value(result.x)
        stats = mixture_stats(
            selected,
            self.inputs.availability_tokens,
            alpha=self.alpha,
            total_tokens=self.total_tokens,
            english=self.required_language,
        )
        violations = resource_violations(
            stats,
            reference_english_probability=self.english_probability,
            english_tolerance=self.english_tolerance,
            reference_effective_language_count=self.effective_count,
            effective_language_count_tolerance=self.effective_tolerance,
        )
        if violations:
            raise SelectionError(f"MILP {label} failed resource replay: {violations}")
        trace = {
            "label": label,
            "sense": sense,
            "status": int(result.status),
            "message": str(result.message),
            "mip_gap": float(gap),
            "mip_node_count": int(getattr(result, "mip_node_count", 0) or 0),
            "scientific_objective": objective,
            "selected_languages": list(selected),
        }
        return SolveOutcome(
            solution=np.asarray(result.x, dtype=float),
            selected_languages=selected,
            selected_local_indices=selected_indices,
            objective_value=objective,
            trace=trace,
        )

    def constraint_for_expression(
        self,
        name: str,
        expression: AffineExpression,
        *,
        lower: float = -math.inf,
        upper: float = math.inf,
    ) -> ConstraintSpec:
        coefficients = {
            index: float(value)
            for index, value in enumerate(expression.coefficients)
            if value != 0.0
        }
        return ConstraintSpec(
            name,
            coefficients,
            lower=lower - expression.constant,
            upper=upper - expression.constant,
        )

    def model_payload(self) -> dict[str, Any]:
        return {
            "schema": "language_composition_milp_model/v1",
            "frame_name": self.frame_name,
            "candidate_languages": list(self.languages),
            "set_size": self.set_size,
            "variables": [
                {
                    "name": name,
                    "kind": "binary" if index < self.language_count else "continuous",
                    "lower": 0.0,
                    "upper": 1.0,
                }
                for index, name in enumerate(self.variable_names)
            ],
            "constraints": [
                {
                    "name": row.name,
                    "lower": None if not math.isfinite(row.lower) else row.lower,
                    "upper": None if not math.isfinite(row.upper) else row.upper,
                    "coefficients": {
                        self.variable_names[index]: value
                        for index, value in sorted(row.coefficients.items())
                    },
                }
                for row in self.rows
            ],
            "primary_axis_objectives": {
                axis: {
                    self.variable_names[index]: float(value)
                    for index, value in enumerate(expression.coefficients)
                    if value != 0.0
                }
                for axis, expression in self.raw_expressions.items()
            },
            "solver": {
                "interface": "scipy.optimize.milp",
                "scipy_version": scipy.__version__,
                "backend": "HiGHS",
                "mip_rel_gap": 0.0,
                "presolve": True,
                "integer_variables": self.language_count,
                "continuous_pair_variables": len(self.pairs),
            },
        }


def _normalized_expressions(
    model: SelectionModel, ranges: Mapping[str, Mapping[str, Any]]
) -> dict[str, AffineExpression]:
    result: dict[str, AffineExpression] = {}
    for axis in PRIMARY_AXES:
        lower = float(ranges[axis]["minimum"])
        upper = float(ranges[axis]["maximum"])
        span = upper - lower
        if span <= 1e-12:
            raise SelectionError(f"Feasible range collapsed for {axis}")
        result[axis] = AffineExpression(
            model.raw_expressions[axis].coefficients / span,
            constant=-lower / span,
        )
    return result


def _lexicographic_compare(
    left: Sequence[float],
    right: Sequence[float],
    *,
    sense: str,
    tolerance: float,
) -> int:
    """Return -1 if left is better, 1 if right is better, and 0 for a tie."""

    for left_value, right_value in zip(left, right):
        if abs(left_value - right_value) <= tolerance:
            continue
        if sense == "minimize":
            return -1 if left_value < right_value else 1
        return -1 if left_value > right_value else 1
    return 0


def _raw_scores(
    model: SelectionModel, languages: Sequence[str]
) -> dict[str, float]:
    return {
        axis: mean_pairwise_distance(
            languages,
            frame=model.bundle.languages,
            matrix=model.bundle.primary[axis],
        )
        for axis in PRIMARY_AXES
    }


def _normalized_scores(
    raw: Mapping[str, float], ranges: Mapping[str, Mapping[str, Any]]
) -> dict[str, float]:
    return {
        axis: (float(raw[axis]) - float(ranges[axis]["minimum"]))
        / (float(ranges[axis]["maximum"]) - float(ranges[axis]["minimum"]))
        for axis in PRIMARY_AXES
    }


def _solve_arm(
    model: SelectionModel,
    ranges: Mapping[str, Mapping[str, Any]],
    *,
    arm: str,
    trace: list[dict[str, Any]],
    lock_tolerance: float,
    comparison_tolerance: float,
) -> ArmOptimization:
    if arm == "compact":
        sense = "minimize"
        reverse = True
        order_relation = "descending"
    elif arm == "diverse":
        sense = "maximize"
        reverse = False
        order_relation = "ascending"
    else:
        raise SelectionError(f"Unknown arm: {arm}")
    normalized = _normalized_expressions(model, ranges)
    permutation_results: list[
        tuple[
            tuple[float, float, float],
            tuple[str, str, str],
            tuple[ConstraintSpec, ...],
            SolveOutcome,
        ]
    ] = []
    for permutation in itertools.permutations(PRIMARY_AXES):
        constraints: list[ConstraintSpec] = []
        for index in range(2):
            difference = normalized[permutation[index]].minus(
                normalized[permutation[index + 1]]
            )
            if order_relation == "descending":
                constraints.append(
                    model.constraint_for_expression(
                        f"{arm}:{permutation}:order:{index}",
                        difference,
                        lower=0.0,
                    )
                )
            else:
                constraints.append(
                    model.constraint_for_expression(
                        f"{arm}:{permutation}:order:{index}",
                        difference,
                        upper=0.0,
                    )
                )
        outcome: SolveOutcome | None = None
        for stage, axis in enumerate(permutation, start=1):
            outcome = model.solve(
                normalized[axis],
                sense=sense,
                label=f"{model.frame_name}:{arm}:{permutation}:stage{stage}:{axis}",
                constraints=constraints,
            )
            trace.append(outcome.trace)
            value = outcome.objective_value
            constraints.append(
                model.constraint_for_expression(
                    f"{arm}:{permutation}:lock:{axis}",
                    normalized[axis],
                    lower=value - lock_tolerance,
                    upper=value + lock_tolerance,
                )
            )
        if outcome is None:
            raise SelectionError(f"No lexicographic stages were solved for {arm}")
        raw = _raw_scores(model, outcome.selected_languages)
        scores = _normalized_scores(raw, ranges)
        sorted_objective = tuple(sorted(scores.values(), reverse=reverse))
        permutation_results.append(
            (
                sorted_objective,
                tuple(permutation),
                tuple(constraints),
                outcome,
            )
        )

    best_score = permutation_results[0][0]
    for score, _permutation, _constraints, _outcome in permutation_results[1:]:
        if (
            _lexicographic_compare(
                score,
                best_score,
                sense=sense,
                tolerance=comparison_tolerance,
            )
            < 0
        ):
            best_score = score
    contenders = [
        item
        for item in permutation_results
        if _lexicographic_compare(
            item[0],
            best_score,
            sense=sense,
            tolerance=comparison_tolerance,
        )
        == 0
    ]

    canonical: list[
        tuple[tuple[int, ...], tuple[str, str, str], SolveOutcome]
    ] = []
    for _score, permutation, frozen_constraints, initial in contenders:
        constraints = list(frozen_constraints)
        outcome = initial
        for local_index, language in enumerate(model.languages):
            objective = np.zeros(model.variable_count, dtype=float)
            objective[local_index] = 1.0
            outcome = model.solve(
                AffineExpression(objective),
                sense="maximize",
                label=f"{model.frame_name}:{arm}:{permutation}:tie:{language}",
                constraints=constraints,
            )
            trace.append(outcome.trace)
            chosen = 1.0 if outcome.solution[local_index] > 0.5 else 0.0
            constraints.append(
                ConstraintSpec(
                    f"{arm}:{permutation}:tie_lock:{language}",
                    {local_index: 1.0},
                    chosen,
                    chosen,
                )
            )
        final = outcome
        frame_indices = tuple(
            model.bundle.languages.index(language) for language in final.selected_languages
        )
        canonical.append((frame_indices, permutation, final))
    canonical.sort(key=lambda item: item[0])
    frame_indices, winning_order, final = canonical[0]
    raw = _raw_scores(model, final.selected_languages)
    scores = _normalized_scores(raw, ranges)
    sorted_objective = tuple(sorted(scores.values(), reverse=reverse))
    if (
        _lexicographic_compare(
            sorted_objective,
            best_score,
            sense=sense,
            tolerance=2.0 * comparison_tolerance,
        )
        != 0
    ):
        raise SelectionError(f"Canonical {arm} tie-break changed the primary objective")
    return ArmOptimization(
        arm=arm,
        languages=final.selected_languages,
        raw_scores=raw,
        normalized_scores=scores,
        sorted_objective=sorted_objective,
        winning_axis_order=winning_order,
        canonical_index_tuple=frame_indices,
    )


def optimize_language_sets(
    inputs: SelectionInputs,
    bundle: DistanceBundle,
    *,
    candidate_languages: Sequence[str] | None = None,
    frame_name: str = "primary",
) -> OptimizationRun:
    candidates = tuple(candidate_languages or inputs.candidate_languages)
    model = SelectionModel(
        inputs,
        bundle,
        candidate_languages=candidates,
        frame_name=frame_name,
    )
    trace: list[dict[str, Any]] = []
    ranges: dict[str, dict[str, Any]] = {}
    for axis in PRIMARY_AXES:
        minimum = model.solve(
            model.raw_expressions[axis],
            sense="minimize",
            label=f"{frame_name}:range:{axis}:minimum",
        )
        maximum = model.solve(
            model.raw_expressions[axis],
            sense="maximize",
            label=f"{frame_name}:range:{axis}:maximum",
        )
        trace.extend([minimum.trace, maximum.trace])
        ranges[axis] = {
            "minimum": minimum.objective_value,
            "maximum": maximum.objective_value,
            "minimum_languages": list(minimum.selected_languages),
            "maximum_languages": list(maximum.selected_languages),
        }
    optimization = inputs.spec["optimization_policy"]
    lock_tolerance = float(optimization["objective_lock_tolerance"])
    comparison_tolerance = float(optimization["objective_comparison_tolerance"])
    compact = _solve_arm(
        model,
        ranges,
        arm="compact",
        trace=trace,
        lock_tolerance=lock_tolerance,
        comparison_tolerance=comparison_tolerance,
    )
    diverse = _solve_arm(
        model,
        ranges,
        arm="diverse",
        trace=trace,
        lock_tolerance=lock_tolerance,
        comparison_tolerance=comparison_tolerance,
    )
    if any(float(item["mip_gap"]) != 0.0 or int(item["status"]) != 0 for item in trace):
        raise SelectionError("Solver trace contains a non-optimal result")
    return OptimizationRun(
        frame_name=frame_name,
        candidate_languages=candidates,
        feasible_ranges=ranges,
        compact=compact,
        diverse=diverse,
        solver_trace=tuple(trace),
        solver_model=model.model_payload(),
    )
