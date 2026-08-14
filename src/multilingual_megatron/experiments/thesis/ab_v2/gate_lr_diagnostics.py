"""Analyze the frozen A/B seed panel and LR-neighbor diagnostic evidence."""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from .artifacts import _verified_receipt_evidence
from .common import (
    PRIMARY_METRIC,
    PRIMARY_TRAINING_SEED,
    REPLICATION_TRAINING_SEEDS,
    Paths,
    WorkflowError,
    _atomic_json,
    _file_sha256,
    _job,
    _load_object,
    _payload_sha256,
)
from .estimates import _expected_wsd_branch_endpoint
from .gate_evaluation import (
    _cohort_metric_from_eval,
    _metric_from_eval,
    _validate_full_evaluation_artifacts,
)
from .training_health import _training_health_for_segment_plan
from .training_profile import _peak_lr_for_job
from .variant import active_policy


def _describe(values: Sequence[float]) -> dict[str, float | int]:
    if not values or any(not math.isfinite(float(value)) for value in values):
        raise WorkflowError("cannot summarize empty or non-finite diagnostic values")
    observed = [float(value) for value in values]
    return {
        "count": len(observed),
        "mean": statistics.fmean(observed),
        "sample_standard_deviation": statistics.stdev(observed)
        if len(observed) > 1
        else 0.0,
        "minimum": min(observed),
        "maximum": max(observed),
        "range": max(observed) - min(observed),
    }


def _analyze_lr_diagnostic_rows(
    rows: Sequence[Mapping[str, Any]], *, systematic_block_count: int
) -> dict[str, Any]:
    """Apply the frozen descriptive seed panel and 3-of-4 transfer rule."""

    by_identity: dict[tuple[str, int, int, int, float], Mapping[str, Any]] = {}
    for row in rows:
        identity = (
            str(row["ladder"]),
            int(row["experts"]),
            int(row["K"]),
            int(row["model_seed"]),
            float(row["lr_multiplier"]),
        )
        if identity in by_identity:
            raise WorkflowError(f"duplicate LR diagnostic identity: {identity}")
        by_identity[identity] = row

    expected_seed = {
        (ladder, experts, k, seed, 1.0)
        for ladder in active_policy().ladders
        for experts in (1, 32)
        for k in (1, 200)
        for seed in REPLICATION_TRAINING_SEEDS
    }
    expected_neighbors = {
        ("B", experts, k, PRIMARY_TRAINING_SEED, multiplier)
        for experts in (1, 32)
        for k in (1, 200)
        for multiplier in (0.5, 2.0)
    }
    expected = expected_seed | expected_neighbors
    if set(by_identity) != expected:
        raise WorkflowError(
            "LR diagnostic identities differ from the frozen 24-seed-plus-8-neighbor panel"
        )

    seed_cells: dict[str, Any] = {}
    for ladder in active_policy().ladders:
        for experts in (1, 32):
            for k in (1, 200):
                cell = f"{ladder}/E{experts}/K{k}"
                selected = [
                    by_identity[(ladder, experts, k, seed, 1.0)]
                    for seed in REPLICATION_TRAINING_SEEDS
                ]
                seed_cells[cell] = {
                    "primary_validation": _describe(
                        [float(row[PRIMARY_METRIC]) for row in selected]
                    ),
                    "english_common_cohort": _describe(
                        [float(row["english_common_cohort_loss"]) for row in selected]
                    ),
                    "by_seed": {
                        str(int(row["model_seed"])): {
                            PRIMARY_METRIC: float(row[PRIMARY_METRIC]),
                            "english_common_cohort_loss": float(
                                row["english_common_cohort_loss"]
                            ),
                        }
                        for row in selected
                    },
                }

    expert_effects: list[dict[str, Any]] = []
    language_effects: list[dict[str, Any]] = []
    interactions: list[dict[str, Any]] = []
    for ladder in active_policy().ladders:
        for seed in REPLICATION_TRAINING_SEEDS:
            for k in (1, 200):
                dense = by_identity[(ladder, 1, k, seed, 1.0)]
                moe = by_identity[(ladder, 32, k, seed, 1.0)]
                expert_effects.append(
                    {
                        "ladder": ladder,
                        "K": k,
                        "seed": seed,
                        "E32_minus_E1_primary_loss": float(moe[PRIMARY_METRIC])
                        - float(dense[PRIMARY_METRIC]),
                    }
                )
            for experts in (1, 32):
                k1 = by_identity[(ladder, experts, 1, seed, 1.0)]
                k200 = by_identity[(ladder, experts, 200, seed, 1.0)]
                language_effects.append(
                    {
                        "ladder": ladder,
                        "experts": experts,
                        "seed": seed,
                        "K200_minus_K1_english_loss": float(
                            k200["english_common_cohort_loss"]
                        )
                        - float(k1["english_common_cohort_loss"]),
                    }
                )
            k1_effect = (
                float(by_identity[(ladder, 32, 1, seed, 1.0)]["english_common_cohort_loss"])
                - float(by_identity[(ladder, 1, 1, seed, 1.0)]["english_common_cohort_loss"])
            )
            k200_effect = (
                float(by_identity[(ladder, 32, 200, seed, 1.0)]["english_common_cohort_loss"])
                - float(by_identity[(ladder, 1, 200, seed, 1.0)]["english_common_cohort_loss"])
            )
            interactions.append(
                {
                    "ladder": ladder,
                    "seed": seed,
                    "expert_by_K_english_difference_in_differences": k200_effect
                    - k1_effect,
                }
            )

    lr_cells: dict[str, Any] = {}
    direction_counts = {"0.5": 0, "2.0": 0}
    for experts in (1, 32):
        for k in (1, 200):
            cell = f"B/E{experts}/K{k}"
            baseline = by_identity[("B", experts, k, PRIMARY_TRAINING_SEED, 1.0)]
            seed_range = float(seed_cells[cell]["primary_validation"]["range"])
            candidates: dict[str, Any] = {}
            for multiplier in (0.5, 2.0):
                neighbor = by_identity[
                    ("B", experts, k, PRIMARY_TRAINING_SEED, multiplier)
                ]
                improvement = float(baseline[PRIMARY_METRIC]) - float(
                    neighbor[PRIMARY_METRIC]
                )
                clear = improvement > seed_range
                direction_counts[str(multiplier)] += int(clear)
                candidates[str(multiplier)] = {
                    "primary_validation_loss": float(neighbor[PRIMARY_METRIC]),
                    "improvement_over_1x": improvement,
                    "clear_beyond_seed_range": clear,
                }
            lr_cells[cell] = {
                "baseline_1x_primary_validation_loss": float(
                    baseline[PRIMARY_METRIC]
                ),
                "three_seed_1x_range": seed_range,
                "neighbors": candidates,
            }
    blocked_directions = [
        multiplier
        for multiplier, count in direction_counts.items()
        if count >= systematic_block_count
    ]
    return {
        "seed_uncertainty": {
            "interpretation": (
                "descriptive A/B reference only; not a formal confidence interval or "
                "a C/D seed-variance estimate"
            ),
            "cells": seed_cells,
            "paired_expert_effects": expert_effects,
            "paired_language_effects_on_english": language_effects,
            "expert_by_K_interactions_on_english": interactions,
        },
        "learning_rate_transfer": {
            "comparison": "seed-1234 neighbors against seed-1234 1x",
            "clear_improvement_threshold": "strictly larger than the cell's three-seed 1x range",
            "systematic_block_count": systematic_block_count,
            "clear_cell_counts_by_multiplier": direction_counts,
            "blocked_directions": blocked_directions,
            "cells": lr_cells,
            "automatic_learning_rate_mutation": False,
        },
        "production_decision": "block" if blocked_directions else "ready",
    }


def _run_lr_diagnostic_gate(
    manifest: Mapping[str, Any],
    job: Mapping[str, Any],
    paths: Paths,
    runtime: Mapping[str, Any],
) -> None:
    from multilingual_megatron.pipeline.stages.training.checkpoint_state import (
        inspect_full_state_checkpoint,
    )

    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    evidence: dict[str, Any] = {}
    for eval_job_id in job["arguments"]["evaluation_jobs"]:
        source = _job(manifest, str(eval_job_id))
        args = source.get("arguments", {})
        training_job_id = str(args.get("training_job_id", ""))
        training_job = _job(manifest, training_job_id)
        training_args = training_job.get("arguments", {})
        eval_path = paths.jobs / str(eval_job_id) / "evaluation_manifest.json"
        result_path = paths.jobs / training_job_id / "result.json"
        try:
            evidence[str(eval_job_id)] = _verified_receipt_evidence(
                manifest, str(eval_job_id)
            )
            evidence[training_job_id] = _verified_receipt_evidence(
                manifest, training_job_id
            )
            artifacts = _validate_full_evaluation_artifacts(eval_path)
            primary = _metric_from_eval(eval_path)
            english = _cohort_metric_from_eval(eval_path, "english")
            result = _load_object(result_path)
            if (
                result.get("status") != "complete"
                or result.get("arguments") != training_args
                or training_args.get("purpose") != "lr_diagnostic"
                or int(training_args.get("D", 0))
                != int(job["arguments"]["horizon_tokens"])
                or result.get("training_health", {}).get("status") != "ok"
            ):
                raise WorkflowError("training result does not match the diagnostic contract")
            if not math.isclose(
                float(result.get("peak_lr", math.nan)),
                _peak_lr_for_job(manifest, training_args),
                rel_tol=0.0,
                abs_tol=0.0,
            ):
                raise WorkflowError("training result peak LR lineage is invalid")
            segment_plan = Path(str(result.get("segment_plan", "")))
            if (
                not segment_plan.is_file()
                or result.get("segment_plan_sha256") != _file_sha256(segment_plan)
            ):
                raise WorkflowError("training segment-plan identity is invalid")
            nominal_horizon = int(job["arguments"]["horizon_tokens"])
            expected_endpoint = _expected_wsd_branch_endpoint(
                runtime,
                ladder=str(training_args["ladder"]),
                experts=int(training_args["experts"]),
                nominal_horizon_tokens=nominal_horizon,
            )
            if training_args.get("expected_endpoint") != expected_endpoint:
                raise WorkflowError("training expected-endpoint contract drifted")
            if (
                int(result.get("actual_end_tokens", 0))
                != expected_endpoint["actual_end_tokens"]
                or int(result.get("expected_consumed_samples", 0))
                != expected_endpoint["expected_consumed_samples"]
                or int(result.get("final_checkpoint_step", 0))
                != expected_endpoint["expected_end_step"]
            ):
                raise WorkflowError(
                    "training result differs from its exact batch-aligned endpoint"
                )
            plan_payload = _load_object(segment_plan)
            branches = [
                row
                for row in plan_payload.get("branches", [])
                if int(row.get("target_tokens", 0)) == nominal_horizon
            ]
            if (
                int(plan_payload.get("dataset_horizon_tokens", 0))
                != nominal_horizon
                or len(branches) != 1
                or int(branches[0].get("actual_end_tokens", 0))
                != expected_endpoint["actual_end_tokens"]
                or int(branches[0].get("expected_consumed_samples", 0))
                != expected_endpoint["expected_consumed_samples"]
                or int(branches[0].get("expected_end_step", 0))
                != expected_endpoint["expected_end_step"]
            ):
                raise WorkflowError("segment plan differs from the nominal-2B contract")
            reparsed_health = _training_health_for_segment_plan(
                segment_plan, require_moe=int(training_args["experts"]) > 1
            )
            checkpoint = inspect_full_state_checkpoint(
                checkpoint_root=Path(str(result["final_checkpoint_root"])),
                expected_step=int(result["final_checkpoint_step"]),
                expected_consumed_samples=int(result["expected_consumed_samples"]),
            )
            if not checkpoint.valid_full_state:
                raise WorkflowError(
                    f"diagnostic final checkpoint is invalid: {checkpoint.errors}"
                )
            for key in (
                "trajectory_id",
                "diagnostic_roles",
                "ladder",
                "experts",
                "K",
                "D",
                "model_seed",
                "dataset_random_seed",
                "expected_endpoint",
                "base_peak_lr",
                "lr_multiplier",
                "peak_lr",
            ):
                if args.get(key) != training_args.get(key):
                    raise WorkflowError(f"evaluation/training {key} lineage differs")
            row = {
                "evaluation_job_id": str(eval_job_id),
                "training_job_id": training_job_id,
                "trajectory_id": str(args["trajectory_id"]),
                "diagnostic_roles": list(args["diagnostic_roles"]),
                "ladder": str(args["ladder"]),
                "experts": int(args["experts"]),
                "K": int(args["K"]),
                "D": int(args["D"]),
                "model_seed": int(args["model_seed"]),
                "dataset_random_seed": int(args["dataset_random_seed"]),
                "base_peak_lr": float(args["base_peak_lr"]),
                "lr_multiplier": float(args["lr_multiplier"]),
                "peak_lr": float(args["peak_lr"]),
                "nominal_horizon_tokens": nominal_horizon,
                "actual_end_tokens": expected_endpoint["actual_end_tokens"],
                "token_overshoot": expected_endpoint["actual_end_tokens"] - nominal_horizon,
                PRIMARY_METRIC: primary,
                "english_common_cohort_loss": english,
                "evaluation_artifacts": artifacts,
                "training_health_sha256": _payload_sha256(reparsed_health),
                "checkpoint_state": checkpoint.to_dict(),
            }
            rows.append(row)
        except (KeyError, TypeError, ValueError, WorkflowError) as exc:
            errors.append(f"{eval_job_id}: {exc}")

    analysis: dict[str, Any] = {}
    if not errors:
        try:
            analysis = _analyze_lr_diagnostic_rows(
                rows,
                systematic_block_count=int(
                    job["arguments"]["systematic_block_count"]
                ),
            )
        except (KeyError, TypeError, ValueError, WorkflowError) as exc:
            errors.append(f"diagnostic analysis: {exc}")
    blocked = analysis.get("production_decision") == "block"
    report = {
        "schema_version": 1,
        "status": "failed" if errors else ("blocked" if blocked else "ready"),
        "errors": errors,
        "expected_trajectories": 32,
        "observed_trajectories": len(rows),
        "token_endpoint_contract": {
            "interpretation": (
                "nominal 2B-token horizon with exact deterministic whole-batch "
                "endpoint; no nominal undershoot"
            ),
            "nominal_horizon_tokens": int(job["arguments"]["horizon_tokens"]),
            "observed_actual_end_tokens": sorted(
                {int(row["actual_end_tokens"]) for row in rows}
            ),
            "observed_token_overshoots": sorted(
                {int(row["token_overshoot"]) for row in rows}
            ),
        },
        "rows": rows,
        "analysis": analysis,
        "verified_dependency_evidence": evidence,
        "automatic_learning_rate_mutation": False,
    }
    report["gate_sha256"] = _payload_sha256(report)
    _atomic_json(paths.control / "lr_diagnostic_gate.json", report)
    if errors:
        raise WorkflowError("LR diagnostic gate failed: " + "; ".join(errors))
    if blocked:
        directions = analysis["learning_rate_transfer"]["blocked_directions"]
        raise WorkflowError(
            f"LR transfer gate blocked production for supervisor review: {directions}"
        )
