"""Fail-closed Stage-1 scaling-law readiness, scoring, and refit workflow.

The workflow has four ordered receipts:

``simulate`` -> ``freeze`` -> ``score-cd`` -> ``refit-ad``.

Synthetic C/D values are used only by ``simulate`` to test identifiability.
They are never accepted by the real C/D scorer or the final A--D refit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Sequence

from multilingual_megatron.experiments.thesis.stage1_scaling_fit import (
    MODEL_ORDER,
    FitDataset,
    FitRow,
    Stage1FitError,
    _base_prediction,
    build_ab_v2_dataset,
    build_result_dataset,
    dataset_summary,
    evaluate_fit,
    fit_candidate,
    fit_candidate_ladder,
    fit_contract,
    predict_with_intercepts,
    write_json,
)


SIMULATION_SCHEMA = "stage1_recovery_simulation/v1"
FREEZE_SCHEMA = "stage1_analysis_freeze/v1"
SCORE_SCHEMA = "stage1_cd_frozen_score/v1"
REFIT_SCHEMA = "stage1_ad_refit/v1"
DEFAULT_SEED = 20260721
REQUIRED_REPLICATES = 100
REQUIRED_SIMULATION_STARTS = 16
REQUIRED_SIMULATION_MAX_NFEV = 4_000

GATE_THRESHOLDS = {
    "optimizer_success_rate_min": 0.95,
    "boundary_hit_rate_max": 0.05,
    "m1_wrong_m0_rate_max": 0.10,
    "m1_wrong_m2_rate_max": 0.10,
    "m0_recovery_rate_min": 0.80,
    "strong_m2_recovery_and_negative_phi1_rate_min": 0.80,
    "correct_spec_cd_ratio_at_most_1_10_rate_min": 0.90,
    "misspecified_cd_ratio_at_most_1_25_rate_min": 0.90,
}


class ReadinessError(Stage1FitError):
    """Raised when a readiness receipt or ordered workflow step is invalid."""


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReadinessError(f"Cannot read JSON object {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ReadinessError(f"Expected JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    clean = {key: value for key, value in payload.items() if key != "receipt_sha256"}
    encoded = json.dumps(
        clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with a deterministic self-hash."""

    sealed = dict(payload)
    sealed.pop("receipt_sha256", None)
    sealed["receipt_sha256"] = _canonical_sha256(sealed)
    return sealed


def load_receipt(path: Path, *, schema: str) -> dict[str, Any]:
    payload = _load_json(path)
    if payload.get("schema") != schema:
        raise ReadinessError(f"Expected {schema} receipt: {path}")
    expected = payload.get("receipt_sha256")
    if not isinstance(expected, str) or expected != _canonical_sha256(payload):
        raise ReadinessError(f"Receipt hash mismatch: {path}")
    return payload


def _fit_values(fit: dict[str, Any]) -> list[float]:
    return [float(fit["parameters"][name]) for name in fit["parameter_names"]]


def _selected_fit(artifact: dict[str, Any]) -> dict[str, Any]:
    if artifact.get("method_id") != "stage1_per_language_candidate_ladder_v2":
        raise ReadinessError("Unexpected preliminary fit method")
    current_fitter_hash = fit_contract(starts=2, seed=0, max_nfev=1)["code_sha256"]
    if artifact.get("fit_contract", {}).get("code_sha256") != current_fitter_hash:
        raise ReadinessError("Preliminary fit artifact was produced by different fitter code")
    ladder = artifact.get("fit", {})
    if ladder.get("selected_preliminary_model") != "moe_language_count":
        raise ReadinessError("Freeze contract requires the preliminary M1 selection")
    try:
        return ladder["candidates"]["moe_language_count"]["full_fit"]
    except (KeyError, TypeError) as exc:
        raise ReadinessError("Preliminary fit artifact lacks the selected M1 fit") from exc


def _combine(datasets: Iterable[FitDataset]) -> FitDataset:
    parts = tuple(datasets)
    rows = tuple(row for dataset in parts for row in dataset.rows)
    checkpoint_ids = [row.checkpoint_id for row in rows]
    if len(set(checkpoint_ids)) != sum(
        len({row.checkpoint_id for row in dataset.rows}) for dataset in parts
    ):
        raise ReadinessError("Duplicate checkpoint IDs across ladder datasets")
    return FitDataset(
        rows=rows,
        source_paths={
            f"part{index}:{key}": value
            for index, dataset in enumerate(parts)
            for key, value in dataset.source_paths.items()
        },
        source_sha256={
            f"part{index}:{key}": value
            for index, dataset in enumerate(parts)
            for key, value in dataset.source_sha256.items()
        },
        cache_sha256={
            key: value for dataset in parts for key, value in dataset.cache_sha256.items()
        },
    )


def build_cd_dataset(
    *,
    c_result_root: Path,
    d_result_root: Path,
    corpus_root: Path,
    c_spec: Path,
    d_spec: Path,
) -> FitDataset:
    """Strictly ingest the complete, real 112+112 checkpoint C/D panels."""

    for path in (c_result_root, d_result_root, c_spec, d_spec):
        if "synthetic" in str(path).lower() or "simulat" in str(path).lower():
            raise ReadinessError(f"Synthetic path is forbidden for C/D scoring: {path}")
    c = build_result_dataset(
        result_root=c_result_root,
        corpus_root=corpus_root,
        spec_path=c_spec,
        expected_ladders=("C",),
        expected_checkpoints=112,
        expected_trajectories=16,
        expected_rows=7_364,
    )
    d = build_result_dataset(
        result_root=d_result_root,
        corpus_root=corpus_root,
        spec_path=d_spec,
        expected_ladders=("D",),
        expected_checkpoints=112,
        expected_trajectories=16,
        expected_rows=7_364,
    )
    combined = _combine((c, d))
    if len(combined.rows) != 14_728:
        raise ReadinessError("C/D row count changed after strict ingest")
    return combined


def _planned_cd_design(ab: FitDataset, c_spec: Path, d_spec: Path) -> FitDataset:
    """Create design-only rows for simulation; never a real-data input path."""

    specs = [_load_json(c_spec), _load_json(d_spec)]
    b_rows = [row for row in ab.rows if row.ladder == "B"]
    by_trajectory: dict[tuple[int, int], dict[str, list[FitRow]]] = {}
    for row in b_rows:
        key = (row.experts, row.language_count)
        by_trajectory.setdefault(key, {}).setdefault(row.checkpoint_id, []).append(row)
    generated: list[FitRow] = []
    for spec in specs:
        ladder_item = spec["axes"]["ladders"][0]
        ladder = str(ladder_item["id"])
        horizons = [
            int(value)
            for value in spec["training_policy"]["checkpoint_horizons_tokens"][ladder]
        ]
        for experts in spec["axes"]["experts"]:
            for language_count in spec["axes"]["language_counts"]:
                checkpoints = by_trajectory[(int(experts), int(language_count))]
                ordered = sorted(
                    checkpoints.values(), key=lambda rows: rows[0].total_tokens
                )
                if len(ordered) != 6:
                    raise ReadinessError("B template must have six checkpoints")
                for horizon_index, nominal_tokens in enumerate(horizons):
                    template = ordered[min(horizon_index, len(ordered) - 1)]
                    ratio = nominal_tokens / template[0].total_tokens
                    checkpoint_id = (
                        f"synthetic_design_{ladder.lower()}_e{experts}_"
                        f"k{language_count:03d}_d{nominal_tokens}"
                    )
                    for row in template:
                        generated.append(
                            replace(
                                row,
                                trajectory_id=f"{ladder}:E{experts}:K{language_count}",
                                checkpoint_id=checkpoint_id,
                                ladder=ladder,
                                active_parameters=float(ladder_item["N_act"]),
                                active_parameters_nonembed=float(
                                    ladder_item["N_act_nonembed"]
                                ),
                                total_tokens=float(nominal_tokens),
                                self_exposure_tokens=row.self_exposure_tokens * ratio,
                                adjusted_loss=0.0,
                                raw_nll=0.0,
                            )
                        )
    if len(generated) != 14_728:
        raise ReadinessError(f"Expected 14,728 synthetic design rows, got {len(generated)}")
    return FitDataset(
        rows=tuple(generated),
        source_paths={"simulation_only": "planned C/D axes derived from B blend shares"},
        source_sha256={},
        cache_sha256={},
    )


def _noise_calibration(ab: FitDataset, selected: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    predictions = predict_with_intercepts(
        selected["model"], _fit_values(selected), ab.rows, selected["language_intercepts"]
    )
    residuals = np.asarray(
        [row.adjusted_loss for row in ab.rows], dtype=float
    ) - predictions
    trajectory_means: dict[str, list[float]] = {}
    checkpoint_means: dict[str, list[float]] = {}
    by_k: dict[int, list[float]] = {}
    for row, residual in zip(ab.rows, residuals):
        trajectory_means.setdefault(row.trajectory_id, []).append(float(residual))
        checkpoint_means.setdefault(row.checkpoint_id, []).append(float(residual))
        by_k.setdefault(row.language_count, []).append(float(residual))
    trajectory_sd = float(
        np.std([np.mean(values) for values in trajectory_means.values()], ddof=1)
    )
    checkpoint_sd = float(
        np.std([np.mean(values) for values in checkpoint_means.values()], ddof=1)
    )
    row_sd_by_k = {
        str(key): max(float(np.std(values, ddof=1)), 1e-6)
        for key, values in by_k.items()
    }
    return {
        "method": "Gaussian trajectory plus checkpoint plus K-specific row residuals",
        "trajectory_sd": trajectory_sd,
        "checkpoint_sd": checkpoint_sd,
        "row_sd_by_K": row_sd_by_k,
        "calibration_rows": len(residuals),
    }


def _scenario_truths(fit_artifact: dict[str, Any]) -> dict[str, dict[str, Any]]:
    candidates = fit_artifact["fit"]["candidates"]
    m0 = candidates["nd_baseline"]["full_fit"]
    m1 = candidates["moe_language_count"]["full_fit"]
    weak = candidates["expert_language_interaction"]["full_fit"]
    strong = json.loads(json.dumps(weak))
    strong["parameters"]["phi_1"] = -0.025
    return {
        "m0": {"truth_model": "nd_baseline", "fit": m0, "misspecified": False},
        "m1": {"truth_model": "moe_language_count", "fit": m1, "misspecified": False},
        "weak_m2": {
            "truth_model": "expert_language_interaction",
            "fit": weak,
            "misspecified": False,
        },
        "strong_m2": {
            "truth_model": "expert_language_interaction",
            "fit": strong,
            "misspecified": False,
        },
        "misspecified": {
            "truth_model": "moe_language_count",
            "fit": m1,
            "misspecified": True,
        },
    }


def _simulate_rows(
    rows: Sequence[FitRow],
    *,
    truth: dict[str, Any],
    calibration: dict[str, Any],
    generator: Any,
) -> tuple[FitRow, ...]:
    import numpy as np

    fit = truth["fit"]
    base = _base_prediction(fit["model"], _fit_values(fit), rows)
    floors = fit["language_intercepts"]
    trajectory_noise = {
        value: generator.normal(0, calibration["trajectory_sd"])
        for value in {row.trajectory_id for row in rows}
    }
    checkpoint_noise = {
        value: generator.normal(0, calibration["checkpoint_sd"])
        for value in {row.checkpoint_id for row in rows}
    }
    simulated: list[FitRow] = []
    for row, mean in zip(rows, base):
        if row.language not in floors:
            raise ReadinessError(f"Missing simulated language floor: {row.language}")
        value = float(mean) + float(floors[row.language])
        if truth["misspecified"]:
            value += 0.015 * math.log(row.experts) ** 2 * math.log(row.language_count)
        value += trajectory_noise[row.trajectory_id]
        value += checkpoint_noise[row.checkpoint_id]
        value += generator.normal(0, calibration["row_sd_by_K"][str(row.language_count)])
        simulated.append(replace(row, adjusted_loss=value, raw_nll=value + 8.0))
    if not np.all(np.isfinite([row.adjusted_loss for row in simulated])):
        raise ReadinessError("Simulation produced a non-finite response")
    return tuple(simulated)


def _all_fit_diagnostics(ladder: dict[str, Any]) -> tuple[list[bool], list[bool]]:
    success: list[bool] = []
    boundary: list[bool] = []
    for candidate in ladder["candidates"].values():
        fits = [candidate["full_fit"]]
        fits.extend(
            value["fit_diagnostics"] for value in candidate["holdouts"].values()
        )
        for fit in fits:
            success.append(bool(fit["optimizer_success"]))
            boundary.append(bool(fit["boundary_parameters"]))
    return success, boundary


def _rmse(fit: dict[str, Any], rows: Sequence[FitRow]) -> float:
    return float(evaluate_fit(fit, rows)["weighted_rmse"])


def evaluate_simulation_gates(
    *, replicates: int, scenarios: dict[str, dict[str, Any]], optimizer: dict[str, float]
) -> dict[str, Any]:
    """Evaluate the immutable pre-C/D simulation thresholds."""

    def selection_rate(scenario: str, model: str) -> float:
        return float(scenarios[scenario]["selection_counts"].get(model, 0) / replicates)

    correctly_specified = ["m0", "m1", "weak_m2", "strong_m2"]
    correct_ratios = [
        value
        for name in correctly_specified
        for value in scenarios[name]["cd_frozen_to_oracle_rmse_ratios"]
    ]
    misspecified_ratios = scenarios["misspecified"][
        "cd_frozen_to_oracle_rmse_ratios"
    ]
    strong_joint = scenarios["strong_m2"][
        "ad_m2_selected_with_negative_phi1"
    ] / replicates
    observed = {
        "replicates_per_scenario": replicates,
        "optimizer_success_rate": optimizer["success_rate"],
        "boundary_hit_rate": optimizer["boundary_rate"],
        "m1_wrong_m0_rate": selection_rate("m1", "nd_baseline"),
        "m1_wrong_m2_rate": selection_rate("m1", "expert_language_interaction"),
        "m0_recovery_rate": selection_rate("m0", "nd_baseline"),
        "strong_m2_recovery_and_negative_phi1_rate": strong_joint,
        "correct_spec_cd_ratio_at_most_1_10_rate": sum(
            value <= 1.10 for value in correct_ratios
        ) / len(correct_ratios),
        "misspecified_cd_ratio_at_most_1_25_rate": sum(
            value <= 1.25 for value in misspecified_ratios
        ) / len(misspecified_ratios),
    }
    checks = {
        "exactly_100_replicates": replicates == REQUIRED_REPLICATES,
        "optimizer_success": observed["optimizer_success_rate"]
        >= GATE_THRESHOLDS["optimizer_success_rate_min"],
        "boundary_hits": observed["boundary_hit_rate"]
        <= GATE_THRESHOLDS["boundary_hit_rate_max"],
        "m1_not_confused_with_m0": observed["m1_wrong_m0_rate"]
        <= GATE_THRESHOLDS["m1_wrong_m0_rate_max"],
        "m1_not_overfit_as_m2": observed["m1_wrong_m2_rate"]
        <= GATE_THRESHOLDS["m1_wrong_m2_rate_max"],
        "m0_recovery": observed["m0_recovery_rate"]
        >= GATE_THRESHOLDS["m0_recovery_rate_min"],
        "strong_m2_recovery_and_sign": observed[
            "strong_m2_recovery_and_negative_phi1_rate"
        ]
        >= GATE_THRESHOLDS["strong_m2_recovery_and_negative_phi1_rate_min"],
        "correct_spec_cd_prediction": observed[
            "correct_spec_cd_ratio_at_most_1_10_rate"
        ]
        >= GATE_THRESHOLDS["correct_spec_cd_ratio_at_most_1_10_rate_min"],
        "misspecified_cd_prediction": observed[
            "misspecified_cd_ratio_at_most_1_25_rate"
        ]
        >= GATE_THRESHOLDS["misspecified_cd_ratio_at_most_1_25_rate_min"],
    }
    return {
        "thresholds": GATE_THRESHOLDS,
        "observed": observed,
        "checks": checks,
        "passed": all(checks.values()),
    }


_SIMULATION_CONTEXT: dict[str, Any] | None = None


def _initialize_simulation_worker(
    ab: FitDataset,
    planned_cd: FitDataset,
    truths: dict[str, dict[str, Any]],
    calibration: dict[str, Any],
    starts: int,
    seed: int,
    max_nfev: int,
) -> None:
    global _SIMULATION_CONTEXT
    _SIMULATION_CONTEXT = {
        "ab": ab,
        "planned_cd": planned_cd,
        "truths": truths,
        "calibration": calibration,
        "starts": starts,
        "seed": seed,
        "max_nfev": max_nfev,
    }


def _run_simulation_replicate(task: tuple[int, str, int]) -> dict[str, Any]:
    import numpy as np

    if _SIMULATION_CONTEXT is None:
        raise ReadinessError("Simulation worker was not initialized")
    scenario_index, name, replicate = task
    context = _SIMULATION_CONTEXT
    truth = context["truths"][name]
    seed = int(context["seed"])
    starts = int(context["starts"])
    max_nfev = int(context["max_nfev"])
    generator = np.random.default_rng(seed + scenario_index * 1_000_000 + replicate)
    ab_rows = _simulate_rows(
        context["ab"].rows,
        truth=truth,
        calibration=context["calibration"],
        generator=generator,
    )
    cd_rows = _simulate_rows(
        context["planned_cd"].rows,
        truth=truth,
        calibration=context["calibration"],
        generator=generator,
    )
    ladder = fit_candidate_ladder(
        FitDataset(ab_rows, {}, {}, {}),
        starts=starts,
        seed=seed + scenario_index * 100_000 + replicate * 100,
        max_nfev=max_nfev,
    )
    selected_model = ladder["selected_preliminary_model"]
    fitted = ladder["candidates"][selected_model]["full_fit"]
    success, boundary = _all_fit_diagnostics(ladder)
    frozen_rmse = _rmse(fitted, cd_rows)
    combined_rows = tuple(ab_rows) + tuple(cd_rows)
    ad_ladder = None
    ad_selected = None
    ad_negative_phi1 = False
    if name == "strong_m2":
        ad_ladder = fit_candidate_ladder(
            FitDataset(combined_rows, {}, {}, {}),
            starts=starts,
            seed=seed + scenario_index * 100_000 + replicate * 100 + 50,
            max_nfev=max_nfev,
        )
        ad_selected = ad_ladder["selected_preliminary_model"]
        ad_fit = ad_ladder["candidates"][ad_selected]["full_fit"]
        ad_negative_phi1 = (
            ad_selected == "expert_language_interaction"
            and ad_fit["parameters"]["phi_1"] < 0
        )
        ad_success, ad_boundary = _all_fit_diagnostics(ad_ladder)
        success.extend(ad_success)
        boundary.extend(ad_boundary)
    if truth["misspecified"]:
        oracle_candidates = [
            fit_candidate(
                model,
                combined_rows,
                starts=starts,
                seed=seed + replicate + 10_000 * index,
                max_nfev=max_nfev,
            )
            for index, model in enumerate(MODEL_ORDER)
        ]
        oracle = min(oracle_candidates, key=lambda item: _rmse(item, cd_rows))
    elif ad_ladder is not None:
        oracle = ad_ladder["candidates"][truth["truth_model"]]["full_fit"]
    else:
        oracle = fit_candidate(
            truth["truth_model"],
            combined_rows,
            starts=starts,
            seed=seed + replicate + 50_000,
            max_nfev=max_nfev,
        )
    oracle_rmse = max(_rmse(oracle, cd_rows), 1e-12)
    return {
        "scenario": name,
        "selected_model": selected_model,
        "selected_m2_negative_phi1": (
            selected_model == "expert_language_interaction"
            and fitted["parameters"]["phi_1"] < 0
        ),
        "ad_selected_model": ad_selected,
        "ad_selected_m2_negative_phi1": ad_negative_phi1,
        "cd_frozen_to_oracle_rmse_ratio": frozen_rmse / oracle_rmse,
        "optimizer_success": success,
        "boundary_hits": boundary,
    }


def run_simulation(
    *,
    ab: FitDataset,
    planned_cd: FitDataset,
    fit_artifact: dict[str, Any],
    replicates: int,
    starts: int,
    seed: int,
    max_nfev: int,
    workers: int = 1,
) -> dict[str, Any]:
    if replicates <= 0:
        raise ReadinessError("Replicates must be positive")
    if workers <= 0:
        raise ReadinessError("Workers must be positive")
    selected = _selected_fit(fit_artifact)
    calibration = _noise_calibration(ab, selected)
    truths = _scenario_truths(fit_artifact)
    scenario_definitions = {
        name: {
            "truth_model": truth["truth_model"],
            "global_parameters": truth["fit"]["parameters"],
            "misspecification_term": (
                "0.015*log(E)^2*log(K)" if truth["misspecified"] else None
            ),
        }
        for name, truth in truths.items()
    }
    results: dict[str, dict[str, Any]] = {
        name: {
            "truth_model": truth["truth_model"],
            "selection_counts": {model: 0 for model in MODEL_ORDER},
            "m2_selected_with_negative_phi1": 0,
            "ad_selection_counts": {model: 0 for model in MODEL_ORDER},
            "ad_m2_selected_with_negative_phi1": 0,
            "cd_frozen_to_oracle_rmse_ratios": [],
        }
        for name, truth in truths.items()
    }
    successes: list[bool] = []
    boundaries: list[bool] = []
    tasks = [
        (scenario_index, name, replicate)
        for scenario_index, name in enumerate(truths)
        for replicate in range(replicates)
    ]
    initializer_args = (
        ab, planned_cd, truths, calibration, starts, seed, max_nfev
    )
    if workers == 1:
        _initialize_simulation_worker(*initializer_args)
        outcomes = map(_run_simulation_replicate, tasks)
    else:
        from concurrent.futures import ProcessPoolExecutor

        executor = ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_simulation_worker,
            initargs=initializer_args,
        )
        outcomes = executor.map(_run_simulation_replicate, tasks, chunksize=1)
    try:
        for outcome in outcomes:
            name = outcome["scenario"]
            results[name]["selection_counts"][outcome["selected_model"]] += 1
            if outcome["selected_m2_negative_phi1"]:
                results[name]["m2_selected_with_negative_phi1"] += 1
            if outcome["ad_selected_model"] is not None:
                results[name]["ad_selection_counts"][outcome["ad_selected_model"]] += 1
            if outcome["ad_selected_m2_negative_phi1"]:
                results[name]["ad_m2_selected_with_negative_phi1"] += 1
            results[name]["cd_frozen_to_oracle_rmse_ratios"].append(
                outcome["cd_frozen_to_oracle_rmse_ratio"]
            )
            successes.extend(outcome["optimizer_success"])
            boundaries.extend(outcome["boundary_hits"])
    finally:
        if workers != 1:
            executor.shutdown()
    optimizer = {
        "fits_counted": len(successes),
        "success_rate": sum(successes) / len(successes),
        "boundary_rate": sum(boundaries) / len(boundaries),
    }
    gates = evaluate_simulation_gates(
        replicates=replicates, scenarios=results, optimizer=optimizer
    )
    gates["observed"].update(
        {"starts": starts, "seed": seed, "max_nfev": max_nfev}
    )
    gates["checks"].update(
        {
            "exactly_16_starts": starts == REQUIRED_SIMULATION_STARTS,
            "frozen_seed": seed == DEFAULT_SEED,
            "exactly_4000_max_nfev": max_nfev == REQUIRED_SIMULATION_MAX_NFEV,
        }
    )
    gates["passed"] = all(gates["checks"].values())
    return {
        "noise_calibration": calibration,
        "scenario_definitions": scenario_definitions,
        "scenarios": results,
        "optimizer": optimizer,
        "gates": gates,
        "passed": gates["passed"],
    }


def _score_by_ladder(fit: dict[str, Any], rows: Sequence[FitRow]) -> dict[str, Any]:
    ladders = sorted({row.ladder for row in rows})
    return {
        ladder: evaluate_fit(fit, [row for row in rows if row.ladder == ladder])
        for ladder in ladders
    } | {"combined": evaluate_fit(fit, rows)}


def _fit_sensitivities(
    dataset: FitDataset, *, starts: int, seed: int, max_nfev: int
) -> dict[str, Any]:
    return {
        "huber_adjusted_loss": fit_candidate(
            "moe_language_count",
            dataset.rows,
            starts=starts,
            seed=seed,
            max_nfev=max_nfev,
            objective="huber",
            huber_scale=0.05,
        ),
        "nonembedding_active_parameters": fit_candidate(
            "moe_language_count",
            dataset.rows,
            starts=starts,
            seed=seed + 1_000,
            max_nfev=max_nfev,
            parameter_basis="nonembed",
        ),
    }


def _write_receipt(path: Path, payload: dict[str, Any]) -> None:
    write_json(path, seal_receipt(payload))


def _common_ab_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ab-result-root", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument(
        "--ab-spec",
        type=Path,
        default=Path("configs/scaling_law/multilingual_moe_ab_v2/study_spec.json"),
    )
    parser.add_argument("--fit-artifact", type=Path, required=True)


def _common_cd_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--c-result-root", type=Path, required=True)
    parser.add_argument("--d-result-root", type=Path, required=True)
    parser.add_argument(
        "--c-spec",
        type=Path,
        default=Path("configs/scaling_law/multilingual_moe_c_v1/study_spec.json"),
    )
    parser.add_argument(
        "--d-spec",
        type=Path,
        default=Path("configs/scaling_law/multilingual_moe_d_v1/study_spec.json"),
    )


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    simulate = subparsers.add_parser("simulate", help="run deterministic recovery gate")
    _common_ab_arguments(simulate)
    simulate.add_argument(
        "--c-spec",
        type=Path,
        default=Path("configs/scaling_law/multilingual_moe_c_v1/study_spec.json"),
    )
    simulate.add_argument(
        "--d-spec",
        type=Path,
        default=Path("configs/scaling_law/multilingual_moe_d_v1/study_spec.json"),
    )
    simulate.add_argument("--replicates", type=int, default=REQUIRED_REPLICATES)
    simulate.add_argument("--starts", type=int, default=REQUIRED_SIMULATION_STARTS)
    simulate.add_argument("--workers", type=int, default=1)
    simulate.add_argument("--seed", type=int, default=DEFAULT_SEED)
    simulate.add_argument("--max-nfev", type=int, default=REQUIRED_SIMULATION_MAX_NFEV)
    simulate.add_argument("--output", type=Path, required=True)

    freeze = subparsers.add_parser("freeze", help="freeze the pre-C/D analysis")
    _common_ab_arguments(freeze)
    freeze.add_argument("--simulation-receipt", type=Path, required=True)
    freeze.add_argument("--starts", type=int, default=16)
    freeze.add_argument("--seed", type=int, default=DEFAULT_SEED)
    freeze.add_argument("--max-nfev", type=int, default=4_000)
    freeze.add_argument("--output", type=Path, required=True)

    score = subparsers.add_parser("score-cd", help="score untouched real C/D")
    _common_cd_arguments(score)
    score.add_argument("--corpus-root", type=Path, required=True)
    score.add_argument("--freeze-receipt", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)

    refit = subparsers.add_parser("refit-ad", help="refit only after frozen C/D score")
    _common_ab_arguments(refit)
    _common_cd_arguments(refit)
    refit.add_argument("--freeze-receipt", type=Path, required=True)
    refit.add_argument("--score-receipt", type=Path, required=True)
    refit.add_argument("--starts", type=int, default=16)
    refit.add_argument("--seed", type=int, default=DEFAULT_SEED)
    refit.add_argument("--max-nfev", type=int, default=4_000)
    refit.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if getattr(args, "starts", 2) < 2:
        raise SystemExit("--starts must be at least 2")

    if args.command == "simulate":
        ab = build_ab_v2_dataset(
            result_root=args.ab_result_root,
            corpus_root=args.corpus_root,
            spec_path=args.ab_spec,
        )
        fit_artifact = _load_json(args.fit_artifact)
        planned = _planned_cd_design(ab, args.c_spec, args.d_spec)
        result = run_simulation(
            ab=ab,
            planned_cd=planned,
            fit_artifact=fit_artifact,
            replicates=args.replicates,
            starts=args.starts,
            seed=args.seed,
            max_nfev=args.max_nfev,
            workers=args.workers,
        )
        payload = {
            "schema": SIMULATION_SCHEMA,
            "role": "identifiability gate only; synthetic values are not evidence",
            "fit_artifact": {
                "path": str(args.fit_artifact.resolve()),
                "sha256": _sha256(args.fit_artifact),
            },
            "inputs": {
                "ab_source_sha256": ab.source_sha256,
                "ab_cache_sha256": ab.cache_sha256,
                "c_spec_sha256": _sha256(args.c_spec),
                "d_spec_sha256": _sha256(args.d_spec),
                "readiness_code_sha256": _sha256(Path(__file__).resolve()),
            },
            "settings": {
                "replicates": args.replicates,
                "starts": args.starts,
                "workers": args.workers,
                "seed": args.seed,
                "max_nfev": args.max_nfev,
            },
            "result": result,
            "passed": result["passed"],
        }
        _write_receipt(args.output, payload)
        print(f"Wrote simulation receipt to {args.output}; passed={result['passed']}")
        return 0 if result["passed"] else 2

    if args.command == "freeze":
        simulation = load_receipt(args.simulation_receipt, schema=SIMULATION_SCHEMA)
        if simulation.get("passed") is not True:
            raise ReadinessError("Cannot freeze: simulation gate did not pass")
        if simulation["inputs"].get("readiness_code_sha256") != _sha256(
            Path(__file__).resolve()
        ):
            raise ReadinessError("Readiness code differs from the simulated implementation")
        if simulation["fit_artifact"]["sha256"] != _sha256(args.fit_artifact):
            raise ReadinessError("Fit artifact differs from the simulation input")
        fit_artifact = _load_json(args.fit_artifact)
        selected = _selected_fit(fit_artifact)
        ab = build_ab_v2_dataset(
            result_root=args.ab_result_root,
            corpus_root=args.corpus_root,
            spec_path=args.ab_spec,
        )
        if simulation["inputs"].get("ab_source_sha256") != ab.source_sha256 or (
            simulation["inputs"].get("ab_cache_sha256") != ab.cache_sha256
        ):
            raise ReadinessError("A/B inputs differ from the simulated design")
        sensitivities = _fit_sensitivities(
            ab, starts=args.starts, seed=args.seed, max_nfev=args.max_nfev
        )
        payload = {
            "schema": FREEZE_SCHEMA,
            "status": "frozen_before_real_C_or_D_loss_ingest",
            "claim_scope": (
                "conditional on fixed LR=2e-4, frozen data/tokenizer/routing recipe; "
                "no coefficient-sign or seed-general claim"
            ),
            "selected_model": "moe_language_count",
            "selected_fit": selected,
            "primary_contract": fit_contract(
                starts=args.starts, seed=args.seed, max_nfev=args.max_nfev
            ),
            "readiness_code_sha256": _sha256(Path(__file__).resolve()),
            "sensitivities": sensitivities,
            "inputs": {
                "fit_artifact_path": str(args.fit_artifact.resolve()),
                "fit_artifact_sha256": _sha256(args.fit_artifact),
                "simulation_receipt_path": str(args.simulation_receipt.resolve()),
                "simulation_receipt_sha256": simulation["receipt_sha256"],
                "ab_source_sha256": ab.source_sha256,
                "ab_cache_sha256": ab.cache_sha256,
            },
            "planned_cd_spec_sha256": {
                "C": simulation["inputs"]["c_spec_sha256"],
                "D": simulation["inputs"]["d_spec_sha256"],
            },
            "ordering_rule": (
                "Score complete real C and D without refitting; refit A-D only after "
                "the frozen-score receipt exists"
            ),
            "atlas_transfer_repetition": "deferred",
        }
        _write_receipt(args.output, payload)
        print(f"Wrote frozen analysis receipt to {args.output}")
        return 0

    if args.command == "score-cd":
        freeze = load_receipt(args.freeze_receipt, schema=FREEZE_SCHEMA)
        if freeze.get("readiness_code_sha256") != _sha256(Path(__file__).resolve()):
            raise ReadinessError("Scoring code differs from the frozen implementation")
        if freeze.get("planned_cd_spec_sha256") != {
            "C": _sha256(args.c_spec),
            "D": _sha256(args.d_spec),
        }:
            raise ReadinessError("C/D study spec differs from the simulated frozen design")
        cd = build_cd_dataset(
            c_result_root=args.c_result_root,
            d_result_root=args.d_result_root,
            corpus_root=args.corpus_root,
            c_spec=args.c_spec,
            d_spec=args.d_spec,
        )
        scores = _score_by_ladder(freeze["selected_fit"], cd.rows)
        payload = {
            "schema": SCORE_SCHEMA,
            "status": "real_C_and_D_scored_with_frozen_A_B_model",
            "synthetic_inputs": False,
            "freeze_receipt_path": str(args.freeze_receipt.resolve()),
            "freeze_receipt_sha256": freeze["receipt_sha256"],
            "dataset": dataset_summary(cd),
            "source_paths": cd.source_paths,
            "source_sha256": cd.source_sha256,
            "cache_sha256": cd.cache_sha256,
            "readiness_code_sha256": _sha256(Path(__file__).resolve()),
            "scores": scores,
            "interpretation": "Unfavorable scores remain valid out-of-sample evidence",
        }
        _write_receipt(args.output, payload)
        print(f"Wrote frozen C/D score receipt to {args.output}")
        return 0

    if args.command == "refit-ad":
        freeze = load_receipt(args.freeze_receipt, schema=FREEZE_SCHEMA)
        score = load_receipt(args.score_receipt, schema=SCORE_SCHEMA)
        if freeze.get("readiness_code_sha256") != _sha256(Path(__file__).resolve()):
            raise ReadinessError("Refit code differs from the frozen implementation")
        if score.get("freeze_receipt_sha256") != freeze["receipt_sha256"]:
            raise ReadinessError("Score receipt does not descend from this freeze receipt")
        if score.get("synthetic_inputs") is not False:
            raise ReadinessError("Synthetic C/D data cannot unlock A-D refit")
        ab = build_ab_v2_dataset(
            result_root=args.ab_result_root,
            corpus_root=args.corpus_root,
            spec_path=args.ab_spec,
        )
        if freeze["inputs"].get("ab_source_sha256") != ab.source_sha256 or (
            freeze["inputs"].get("ab_cache_sha256") != ab.cache_sha256
        ):
            raise ReadinessError("A/B inputs differ from the frozen analysis")
        cd = build_cd_dataset(
            c_result_root=args.c_result_root,
            d_result_root=args.d_result_root,
            corpus_root=args.corpus_root,
            c_spec=args.c_spec,
            d_spec=args.d_spec,
        )
        combined = _combine((ab, cd))
        payload = {
            "schema": REFIT_SCHEMA,
            "status": "post_frozen_score_A_D_refit",
            "dataset": dataset_summary(combined),
            "source_paths": combined.source_paths,
            "source_sha256": combined.source_sha256,
            "cache_sha256": combined.cache_sha256,
            "readiness_code_sha256": _sha256(Path(__file__).resolve()),
            "predecessors": {
                "freeze_receipt_sha256": freeze["receipt_sha256"],
                "score_receipt_sha256": score["receipt_sha256"],
            },
            "fit_contract": fit_contract(
                starts=args.starts, seed=args.seed, max_nfev=args.max_nfev
            ),
            "fit": fit_candidate_ladder(
                combined,
                starts=args.starts,
                seed=args.seed,
                max_nfev=args.max_nfev,
            ),
        }
        _write_receipt(args.output, payload)
        print(f"Wrote post-score A-D refit receipt to {args.output}")
        return 0

    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
