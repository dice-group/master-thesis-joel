#!/usr/bin/env python3
"""Orchestrate the sealed Stage 1 A--D analytical data release.

The release is intentionally split into:

* canonical typed Parquet tables under ``tables/``;
* exact acquisition receipts and immutable-source hashes under ``receipts/``;
* a human-oriented Excel view and README; and
* a manifest whose integrity hash covers the manifest payload and every
  generated release artifact except the manifest file itself.

The builder never edits source run artifacts.  It also keeps independent
training trajectories, repeated checkpoint readouts, and per-language
observations as separate statistical grains.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

from multilingual_megatron.experiments.thesis.stage1_ad_release import (
    EXPECTED_COUNTS,
    LADDER_COUNTS,
    PROVENANCE_CLASSES,
    RELEASE_NAME,
    SCHEMA,
    ReleaseBuildSpec,
    Stage1ReleaseError,
    _canonical_bytes,
    _json_cell,
    _load_json,
    _model_and_trajectory_rows,
    _primary_roots,
    _production_jobs,
    _require_analysis_stack,
    _sha256,
    _source_registry,
    _write_json,
    historical_release_build_spec,
    load_release_build_spec,
)
from multilingual_megatron.experiments.thesis.stage1_ad_execution_specs import (
    build_execution_spec_rows,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_data import (
    build_data_exposure_rows,
    build_routing_rows,
    build_training_tables,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_compute import (
    build_physical_compute_category_summary,
    classify_compute_records,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_provenance import (
    append_analysis_protocol_states,
    build_launch_provenance,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_relations import (
    validate_release_relations,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_training_enrichment import (
    build_readout_compute_attribution,
    enrich_model_configs,
    enrich_training_summaries,
    validate_production_graph,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_validation_qa import (
    build_language_dimensions,
    build_validation_cohorts,
    reconstruct_and_verify_aggregates,
    validate_duplicate_candidate_routing,
    validate_routing_rows,
    validate_validation_identities,
)
from multilingual_megatron.experiments.thesis.stage1_ad_slurm import (
    collect_slurm_accounting,
)
from multilingual_megatron.experiments.thesis.stage1_ad_validation import (
    build_direct_cd_ledger,
    build_stage1_ad_validation,
)


CORPUS_MANIFEST = Path(
    "outputs/pipeline_runs/h100_ab_v2_k12_fixed_lr_attempt3/"
    "corpus/release_32b/corpus_manifest.json"
)
CD_LEDGER = Path("result_analysis/stage1_cd_analysis/cross_root_result_ledger.json")
ANALYSIS_REGISTRY_PATHS = (
    Path("result_analysis/stage1_cd_20260723/freeze_receipt.json"),
    Path("result_analysis/stage1_cd_20260723/simulation_receipt.json"),
    Path("result_analysis/stage1_cd_20260723/protocol_amendment.json"),
    Path("result_analysis/stage1_cd_20260723/frozen_launched_d_study_spec.json"),
    Path(
        "result_analysis/stage1_cd_20260723/"
        "analysis_first_pause_cancellation_manifest_20260730.json"
    ),
    Path(
        "result_analysis/stage1_cd_20260723/"
        "analysis_first_pause_cancellation_receipt_20260730.json"
    ),
    Path("result_analysis/stage1_cd_analysis/analysis_summary.json"),
    Path("result_analysis/stage1_cd_analysis/cross_root_result_ledger.json"),
    Path("result_analysis/stage1_cd_result_analysis.ipynb"),
    Path("result_analysis/stage1_scaling_law_step_by_step.ipynb"),
    Path("result_analysis/fit_input_validation_loss_joined.csv"),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _run_text(command: Sequence[str], *, cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            list(command),
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return str(value)


def _columnar_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert nested cells to canonical JSON while preserving scalar types."""

    result: list[dict[str, Any]] = []
    for source in records:
        row: dict[str, Any] = {}
        for key, value in source.items():
            if isinstance(value, (Mapping, list, tuple, set)):
                row[str(key)] = _json_cell(_json_safe(value))
            else:
                row[str(key)] = _json_safe(value)
        result.append(row)
    return result


def _canonical_qa_evidence_cell(value: Any) -> str | None:
    """Render heterogeneous observed/expected QA evidence as canonical JSON."""

    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
    return _json_cell(_json_safe(value))


def _assign_qa_issue_ids(
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach stable, unique IDs without treating build timestamps as identity."""

    occurrences: defaultdict[str, int] = defaultdict(int)
    result: list[dict[str, Any]] = []
    for source in rows:
        row = dict(source)
        identity_payload = {
            key: value
            for key, value in sorted(row.items())
            if key not in {"checked_at_utc", "qa_issue_id"}
        }
        digest = hashlib.sha256(_canonical_bytes(identity_payload)).hexdigest()
        occurrence = occurrences[digest]
        occurrences[digest] += 1
        row["qa_issue_id"] = f"qa-{digest[:24]}-{occurrence:03d}"
        result.append(row)
    return result


def _training_configuration_rows(
    training_jobs: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for job in training_jobs:
        path = Path(str(job["training_manifest_path"])).resolve()
        payload = _load_json(path)
        metadata = payload.get("metadata", {})
        run_cfg = payload.get("run_cfg", {})
        train = run_cfg.get("train", {}) if isinstance(run_cfg, Mapping) else {}
        policy = train.get("batch_policy", {}) if isinstance(train, Mapping) else {}
        rows.append(
            {
                "training_job_id": job["training_job_id"],
                "trajectory_id": job["trajectory_id"],
                "ladder": job["ladder"],
                "experts": job["experts"],
                "language_count": job["language_count"],
                "job_role": job["job_role"],
                "recipe": payload.get("recipe") or run_cfg.get("recipe"),
                "backend": payload.get("backend") or run_cfg.get("backend"),
                "sequence_length": metadata.get("seq_length"),
                "micro_batch_size": metadata.get("micro_batch_size"),
                "global_batch_size": metadata.get("global_batch_size"),
                "train_iterations": metadata.get("train_iters"),
                "evaluation_interval": metadata.get("eval_interval"),
                "evaluation_iterations": metadata.get("eval_iters"),
                "target_token_budget": metadata.get("target_token_budget_tokens"),
                "planning_method": metadata.get("planning_method"),
                "schedule_mode": policy.get("mode"),
                "warmup_tokens": policy.get("warmup_tokens"),
                "decay_fraction": policy.get("decay_fraction"),
                "data_parallel_size": policy.get("data_parallel_size"),
                "data_manifest_path": run_cfg.get("data_manifest"),
                "data_manifest_sha256": run_cfg.get("data_manifest_sha256"),
                "model_name_or_path": payload.get("model_name_or_path"),
                "tokenized_path": payload.get("tokenized_path"),
                "training_manifest_path": str(path),
                "training_manifest_sha256": _sha256(path),
                "resolved_overrides_json": _json_cell(run_cfg.get("overrides", [])),
                "batch_policy_json": _json_cell(policy),
                "run_configuration_json": _json_cell(run_cfg),
                "training_metadata_json": _json_cell(metadata),
                "dataset_configuration_json": _json_cell(payload.get("dataset", {})),
                "tokenization_configuration_json": _json_cell(
                    payload.get("tokenization", {})
                ),
                "artifact_configuration_json": _json_cell(payload.get("artifacts", {})),
                "field_provenance_json": _json_cell(
                    {
                        "training_manifest_path": "observed",
                        "training_manifest_sha256": "derived",
                        "recipe": "configured",
                        "backend": "configured",
                        "sequence_length": "configured",
                        "micro_batch_size": "configured",
                        "global_batch_size": "configured",
                        "train_iterations": "configured",
                        "evaluation_interval": "configured",
                        "evaluation_iterations": "configured",
                        "target_token_budget": "configured",
                        "planning_method": "configured",
                        "schedule_mode": "configured",
                        "warmup_tokens": "configured",
                        "decay_fraction": "configured",
                        "data_parallel_size": "configured",
                    }
                ),
                "provenance_class": "configured",
            }
        )
    return rows


def _dataset_rows(
    corpus_manifest_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    corpus = _load_json(corpus_manifest_path)
    manifest_sha = _sha256(corpus_manifest_path)
    release_rows = [
        {
            "dataset_release_id": corpus.get("release_id"),
            "schema_version": corpus.get("schema_version"),
            "release_status": corpus.get("release_status"),
            "ready": corpus.get("ready"),
            "language_count": len(corpus.get("languages", {})),
            "manifest_path": str(corpus_manifest_path.resolve()),
            "manifest_file_sha256": manifest_sha,
            "embedded_manifest_sha256": corpus.get("manifest_sha256"),
            "selection_contract_json": _json_cell(corpus.get("selection_contract", {})),
            "inputs_json": _json_cell(corpus.get("inputs", {})),
            "validation_prefix_inputs_json": _json_cell(
                corpus.get("validation_prefix_inputs", {})
            ),
            "blocking_languages_json": _json_cell(corpus.get("blocking_languages", [])),
            "provenance_class": "observed",
        }
    ]
    language_rows: list[dict[str, Any]] = []
    for language, record in sorted(corpus.get("languages", {}).items()):
        train = record.get("train", {})
        validation = record.get("validation", {})
        train_output = train.get("output", {})
        validation_output = validation.get("output", {})
        coverage = record.get("source_coverage", {})
        language_rows.append(
            {
                "dataset_release_id": corpus.get("release_id"),
                "language": language,
                "exact_unique_language_tokens_including_eod": record.get(
                    "exact_unique_language_tokens_including_eod"
                ),
                "unique_language_tokens_lower_bound_including_eod": record.get(
                    "observed_unique_language_tokens_lower_bound_including_eod"
                ),
                "train_status": train.get("status"),
                "train_target_tokens": train.get("target_tokens"),
                "train_selected_tokens": train.get("selected_tokens"),
                "train_shortfall_tokens": train.get("shortfall_tokens"),
                "train_emitted_documents": train.get("emitted_documents"),
                "train_path": train_output.get("path"),
                "train_sha256": train_output.get("sha256"),
                "validation_status": validation.get("status"),
                "validation_target_tokens": validation.get("target_tokens"),
                "validation_selected_tokens": validation.get("selected_tokens"),
                "validation_shortfall_tokens": validation.get("shortfall_tokens"),
                "validation_emitted_documents": validation.get("emitted_documents"),
                "validation_path": validation_output.get("path"),
                "validation_sha256": validation_output.get("sha256"),
                "complete_source_scan": coverage.get("complete_source_scan"),
                "acquisition_status": coverage.get("acquisition_status"),
                "source_coverage_report_path": coverage.get("report_path"),
                "source_coverage_report_payload_sha256": coverage.get(
                    "report_payload_sha256"
                ),
                "language_manifest_record_json": _json_cell(record),
                "corpus_manifest_path": str(corpus_manifest_path.resolve()),
                "corpus_manifest_sha256": manifest_sha,
                "provenance_class": "observed",
            }
        )
    if len(language_rows) != 200:
        raise Stage1ReleaseError(
            f"Expected 200 corpus language records, got {len(language_rows)}"
        )
    return release_rows, language_rows


def _analysis_registry(
    root: Path,
    paths: Sequence[Path] = ANALYSIS_REGISTRY_PATHS,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    role_by_name = {
        "freeze_receipt.json": "predeclared_freeze_receipt",
        "simulation_receipt.json": "prelaunch_simulation_receipt",
        "protocol_amendment.json": "protocol_amendment",
        "frozen_launched_d_study_spec.json": "frozen_d_protocol",
        "analysis_first_pause_cancellation_manifest_20260730.json": (
            "queued_job_cancellation_manifest"
        ),
        "analysis_first_pause_cancellation_receipt_20260730.json": (
            "queued_job_cancellation_receipt"
        ),
        "analysis_summary.json": "prior_cd_descriptive_analysis",
        "cross_root_result_ledger.json": "canonical_cd_result_ledger",
        "stage1_cd_result_analysis.ipynb": "prior_cd_analysis_notebook",
        "stage1_scaling_law_step_by_step.ipynb": ("prior_scaling_law_notebook"),
        "fit_input_validation_loss_joined.csv": "prior_fit_input_export",
        "analysis_manifest.json": "learning_rate_analysis_manifest",
        "comparison_summary.json": "learning_rate_cross_cluster_summary",
        "STATISTICAL_ANALYSIS.md": "learning_rate_statistical_analysis",
    }
    for relative in paths:
        path = (root / relative).resolve()
        rows.append(
            {
                "analysis_artifact_id": relative.name,
                "artifact_role": role_by_name.get(relative.name, "analysis"),
                "path": str(path),
                "exists": path.is_file(),
                "size_bytes": path.stat().st_size if path.is_file() else None,
                "sha256": _sha256(path) if path.is_file() else None,
                "status": "observed" if path.is_file() else "missing",
                "scope_disclosure": (
                    "Registered historical analysis/protocol artifact; its "
                    "conclusions are not automatically promoted to the new "
                    "A-D release."
                ),
                "sequence_order": None,
                "depends_on": None,
                "provenance_class": "observed",
            }
        )
    return rows


def _jointmoe_analysis_registry(
    root: Path,
    build_spec: ReleaseBuildSpec,
) -> list[dict[str, Any]]:
    """Register LR/seed evidence without mixing it into the canonical fit panel."""

    rows = _analysis_registry(root, build_spec.analysis_registry_paths)
    missing = [row["path"] for row in rows if not row["exists"]]
    if missing:
        raise Stage1ReleaseError(
            "JointMoE analysis artifacts are missing: " + ", ".join(missing)
        )
    manifest_rows = [
        row for row in rows if row["artifact_role"] == "learning_rate_analysis_manifest"
    ]
    comparison_rows = [
        row
        for row in rows
        if row["artifact_role"] == "learning_rate_cross_cluster_summary"
    ]
    if len(manifest_rows) != 1 or len(comparison_rows) != 1:
        raise Stage1ReleaseError(
            "JointMoE release requires exactly one LR analysis manifest and summary"
        )
    lr_manifest_path = Path(str(manifest_rows[0]["path"]))
    lr_manifest = _load_json(lr_manifest_path)
    if (
        lr_manifest.get("schema") != "stage1_lr_confirmation_analysis_manifest/v1"
        or lr_manifest.get("status") != "complete"
        or not isinstance(lr_manifest.get("artifacts"), Mapping)
    ):
        raise Stage1ReleaseError(f"LR analysis manifest is incomplete: {lr_manifest_path}")
    for name, expected_sha256 in lr_manifest["artifacts"].items():
        artifact_path = lr_manifest_path.parent / str(name)
        if not artifact_path.is_file() or _sha256(artifact_path) != str(expected_sha256):
            raise Stage1ReleaseError(f"LR analysis artifact hash drift: {artifact_path}")
    generator_path = root / str(lr_manifest.get("generator", ""))
    if (
        not generator_path.is_file()
        or _sha256(generator_path) != str(lr_manifest.get("generator_sha256", ""))
    ):
        raise Stage1ReleaseError(f"LR analysis generator hash drift: {generator_path}")
    comparison_path = Path(str(comparison_rows[0]["path"]))
    comparison = _load_json(comparison_path)
    conclusion = comparison.get("scientific_conclusion", {})
    if (
        comparison.get("schema")
        != "stage1_lr_confirmation_cross_cluster_analysis/v1"
        or comparison.get("status") != "complete"
        or not isinstance(conclusion, Mapping)
        or conclusion.get("aggregate_leader_h100") != "x100"
        or conclusion.get("aggregate_leader_noctua2") != "x100"
        or conclusion.get("h100_preregistered_decision")
        != "inconclusive_boundary"
    ):
        raise Stage1ReleaseError(
            f"LR comparison conclusion or scope changed: {comparison_path}"
        )
    if build_spec.seed_confirmation_summary is not None:
        path = (root / build_spec.seed_confirmation_summary).resolve()
        summary = _load_json(path)
        results = summary.get("results")
        seeds = sorted(
            {
                int(row.get("model_seed", -1))
                for row in results
                if isinstance(row, Mapping)
            }
        ) if isinstance(results, list) else []
        dataset_seeds = sorted(
            {
                int(row.get("dataset_random_seed", -1))
                for row in results
                if isinstance(row, Mapping)
            }
        ) if isinstance(results, list) else []
        seed_cells = {
            seed: {
                (int(row["experts"]), int(row["K"]))
                for row in results
                if isinstance(row, Mapping) and int(row.get("model_seed", -1)) == seed
            }
            for seed in seeds
        }
        if (
            summary.get("status") != "complete"
            or summary.get("errors") != []
            or not isinstance(results, list)
            or int(summary.get("observed_results", -1))
            != int(summary.get("expected_results", -2))
            or len(results) != 108
            or seeds != [5678, 91011]
            or dataset_seeds != seeds
            or any(
                cells
                != {
                    (experts, language_count)
                    for experts in (1, 16, 32)
                    for language_count in (1, 12, 200)
                }
                for cells in seed_cells.values()
            )
        ):
            raise Stage1ReleaseError(
                f"Seed-confirmation sidecar is incomplete or changed: {path}"
            )
        rows.append(
            {
                "analysis_artifact_id": "stage1_b_seed_confirmation_v1",
                "artifact_role": "separate_seed_robustness_sidecar",
                "path": str(path),
                "exists": True,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "status": "observed_complete",
                "scope_disclosure": (
                    "Two additional seeds for nine B-ladder cells. These rows are "
                    "not part of the 64-trajectory primary scaling-law fit."
                ),
                "sequence_order": None,
                "depends_on": None,
                "provenance_class": "observed",
            }
        )
    rows.append(
        {
            "analysis_artifact_id": "stage1_scaling_fit_jointmoe_x1_v1",
            "artifact_role": "structured_holdout_fit",
            "path": str(
                (root / "result_analysis/stage1_scaling_fit_jointmoe_x1_v1").resolve()
            ),
            "exists": False,
            "size_bytes": None,
            "sha256": None,
            "status": "pending_release_bound_fit",
            "scope_disclosure": (
                "Primary model selection must use the three frozen independent "
                "trajectory holdouts before the selected all-data refit."
            ),
            "sequence_order": 1,
            "depends_on": None,
            "provenance_class": "planned",
        }
    )
    return rows


def _flatten_slurm_report(
    report: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    attempt_rows: list[dict[str, Any]] = []
    allocation_rows: list[dict[str, Any]] = []
    allocation_seen: set[tuple[str, str]] = set()
    for attempt in report.get("attempts", []):
        row = {
            key: value
            for key, value in attempt.items()
            if key not in {"parent_record", "array_task_records", "evidence"}
        }
        row["evidence_json"] = _json_cell(attempt.get("evidence", []))
        row["parent_record_json"] = _json_cell(attempt.get("parent_record"))
        row["array_task_records_json"] = _json_cell(
            attempt.get("array_task_records", [])
        )
        attempt_rows.append(row)
        allocation_source = attempt.get("array_task_records") or (
            [attempt.get("parent_record")]
            if attempt.get("parent_record") is not None
            else []
        )
        for allocation in allocation_source:
            record_id = str(allocation["slurm_record_id"])
            key = (str(attempt["attempt_uid"]), record_id)
            if key in allocation_seen:
                continue
            allocation_seen.add(key)
            allocation_row = dict(allocation)
            raw = allocation_row.pop("raw_sacct_record", {})
            provenance = allocation_row.pop("field_provenance", {})
            allocation_rows.append(
                {
                    "allocation_uid": (f"{attempt['attempt_uid']}:{record_id}"),
                    "attempt_uid": attempt["attempt_uid"],
                    "logical_job_id": attempt["logical_job_id"],
                    "run_root": attempt["run_root"],
                    **allocation_row,
                    "raw_sacct_record_json": _json_cell(raw),
                    "field_provenance_json": _json_cell(provenance),
                    "provenance_class": "observed",
                }
            )
    return attempt_rows, allocation_rows


def _compute_summary_rows(
    *,
    training_jobs: Sequence[Mapping[str, Any]],
    training_summary: Sequence[Mapping[str, Any]],
    attempts: Sequence[Mapping[str, Any]],
    allocations: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    summary_by_id = {str(row["training_job_id"]): row for row in training_summary}
    attempts_by_key: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in attempts:
        attempts_by_key[(str(row["run_root"]), str(row["logical_job_id"]))].append(row)
    allocations_by_attempt: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in allocations:
        allocations_by_attempt[str(row["attempt_uid"])].append(row)

    rows: list[dict[str, Any]] = []
    for job in training_jobs:
        key = (str(Path(str(job["run_root"])).resolve()), str(job["training_job_id"]))
        job_attempts = attempts_by_key.get(key, [])
        job_allocations = [
            allocation
            for attempt in job_attempts
            for allocation in allocations_by_attempt.get(
                str(attempt["attempt_uid"]), []
            )
        ]
        states = sorted(
            {
                str(allocation.get("state", ""))
                for allocation in job_allocations
                if allocation.get("state")
            }
        )
        gpu_types: Counter[str] = Counter()
        for allocation in job_allocations:
            raw_types = allocation.get("allocated_gpu_type_counts")
            if isinstance(raw_types, str):
                try:
                    raw_types = json.loads(raw_types)
                except json.JSONDecodeError:
                    raw_types = {}
            if isinstance(raw_types, Mapping):
                gpu_types.update(
                    {str(name): int(count) for name, count in raw_types.items()}
                )
        accounted = [
            row for row in job_attempts if row.get("accounting_status") == "observed"
        ]
        metric = summary_by_id.get(str(job["training_job_id"]), {})
        rows.append(
            {
                "training_job_id": job["training_job_id"],
                "trajectory_id": job["trajectory_id"],
                "ladder": job["ladder"],
                "experts": job["experts"],
                "language_count": job["language_count"],
                "job_role": job["job_role"],
                "parent_training_job_id": job["parent_training_job_id"],
                "attempt_count": len(job_attempts),
                "accounted_attempt_count": len(accounted),
                "missing_accounting_attempt_count": (
                    len(job_attempts) - len(accounted)
                ),
                "slurm_states_json": _json_cell(states),
                "allocated_gpu_type_counts_across_attempts_json": _json_cell(
                    dict(sorted(gpu_types.items()))
                ),
                "allocated_gpu_hours_including_retries": sum(
                    float(row.get("allocated_gpu_hours") or 0.0)
                    for row in job_allocations
                )
                if job_allocations
                else None,
                "allocated_cpu_hours_including_retries": sum(
                    float(row.get("allocated_cpus") or 0.0)
                    * float(row.get("elapsed_seconds") or 0.0)
                    / 3600.0
                    for row in job_allocations
                )
                if job_allocations
                else None,
                "first_submit_time_utc": min(
                    (
                        str(row["submit_time_utc"])
                        for row in job_allocations
                        if row.get("submit_time_utc")
                    ),
                    default=None,
                ),
                "first_start_time_utc": min(
                    (
                        str(row["start_time_utc"])
                        for row in job_allocations
                        if row.get("start_time_utc")
                    ),
                    default=None,
                ),
                "last_end_time_utc": max(
                    (
                        str(row["end_time_utc"])
                        for row in job_allocations
                        if row.get("end_time_utc")
                    ),
                    default=None,
                ),
                "total_scheduler_queue_wait_hours": sum(
                    float(row.get("scheduler_queue_wait_seconds") or 0.0) / 3600.0
                    for row in job_allocations
                )
                if job_allocations
                else None,
                "result_end_to_end_hours": float(job["end_to_end_seconds"]) / 3600.0,
                "mean_tokens_per_second": metric.get("mean_tokens_per_second"),
                "mean_model_tflops_per_gpu": metric.get("mean_model_tflops_per_gpu"),
                "mean_mfu_pct_of_configured_peak": metric.get(
                    "mean_mfu_pct_of_configured_peak"
                ),
                "mean_gpu_utilization_pct": metric.get("mean_gpu_utilization_pct"),
                "board_energy_estimate_kwh": metric.get("board_energy_estimate_kwh"),
                "board_energy_coverage_fraction": metric.get(
                    "board_energy_coverage_fraction"
                ),
                "configured_resource_json": _json_cell(job.get("resource")),
                "planned_wall_hours": job.get("predicted_wall_hours"),
                "compute_accounting_scope": (
                    "Allocated Slurm GPU-hours sum all observed attempts, "
                    "including retries. Board energy integrates observed GPU "
                    "board telemetry only and excludes facility overhead."
                ),
                "field_provenance_json": _json_cell(
                    {
                        "attempt_count": "derived",
                        "allocated_gpu_hours_including_retries": "derived",
                        "configured_resource_json": "configured",
                        "planned_wall_hours": "planned",
                        "result_end_to_end_hours": "derived",
                        "mean_tokens_per_second": "derived",
                        "board_energy_estimate_kwh": "derived",
                    }
                ),
                "provenance_class": "derived",
            }
        )
    return rows


def _runtime_parameter_rows(
    training_metrics: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    rows: list[dict[str, Any]] = []
    for row in training_metrics:
        if row.get("event_type") != "parameter_count":
            continue
        key = (
            row.get("training_job_id"),
            row.get("segment_id"),
            row.get("parameter_scope"),
            row.get("parameter_count"),
            row.get("tensor_model_parallel_rank"),
            row.get("pipeline_model_parallel_rank"),
        )
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                field: row.get(field)
                for field in (
                    "training_job_id",
                    "trajectory_id",
                    "ladder",
                    "experts",
                    "language_count",
                    "segment_id",
                    "segment_kind",
                    "parameter_scope",
                    "parameter_count",
                    "parameter_count_billions_reported",
                    "tensor_model_parallel_rank",
                    "pipeline_model_parallel_rank",
                    "source_path",
                    "source_line_number",
                    "provenance_class",
                )
            }
        )
    return rows


def _validity_and_qa_rows(
    *,
    validation: Any,
    initial_validity: Sequence[Mapping[str, Any]],
    slurm_report: Mapping[str, Any],
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    validity = [dict(row) for row in initial_validity]
    candidates_by_readout: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in validation.validation_candidates:
        candidates_by_readout[str(row["readout_id"])].append(row)
    for readout_id, candidates in sorted(candidates_by_readout.items()):
        if len(candidates) <= 1:
            continue
        validity.append(
            {
                "object_type": "validation_readout",
                "object_id": readout_id,
                "issue_type": "duplicate_evaluation_candidates",
                "severity": "information",
                "verdict": "valid_semantically_equivalent",
                "evidence_path": _json_cell(
                    [row["candidate_manifest_path"] for row in candidates]
                ),
                "details": (
                    f"{len(candidates)} valid candidates share the selected "
                    "checkpoint and sufficient-statistics identity."
                ),
                "provenance_class": "derived",
            }
        )
    qa: list[dict[str, Any]] = []

    def add(
        check_id: str,
        *,
        observed: Any,
        expected: Any,
        status: str,
        severity: str = "error",
        details: str = "",
    ) -> None:
        qa.append(
            {
                "check_id": check_id,
                "observed": observed,
                "expected": expected,
                "status": status,
                "severity": severity,
                "details": details,
                "checked_at_utc": _utc_now(),
                "provenance_class": "derived",
            }
        )

    readout_counts = Counter(str(row["ladder"]) for row in tables["readouts"])
    add(
        "canonical_readout_ladder_counts",
        observed=_json_cell(dict(sorted(readout_counts.items()))),
        expected=_json_cell(LADDER_COUNTS),
        status="pass" if dict(readout_counts) == LADDER_COUNTS else "fail",
    )
    exact_count_checks = {
        "independent_trajectory_count": (
            len(tables["trajectories"]),
            EXPECTED_COUNTS["trajectories"],
        ),
        "readout_count": (
            len(tables["readouts"]),
            EXPECTED_COUNTS["readouts"],
        ),
        "validation_language_count": (
            len(tables["validation_language"]),
            EXPECTED_COUNTS["validation_language"],
        ),
        "trained_language_exposure_count": (
            len(tables["data_exposure"]),
            EXPECTED_COUNTS["trained_language"],
        ),
        "production_training_job_count": (
            len(tables["training_jobs"]),
            464,
        ),
        "training_summary_job_count": (
            len(tables["training_summary"]),
            464,
        ),
        "corpus_language_count": (
            len(tables["corpus_languages"]),
            200,
        ),
    }
    for check_id, (observed, expected) in exact_count_checks.items():
        add(
            check_id,
            observed=observed,
            expected=expected,
            status="pass" if observed == expected else "fail",
        )
    role_counts = Counter(
        str(row["metric_role"]) for row in tables["validation_language"]
    )
    expected_roles = {
        "trained": EXPECTED_COUNTS["trained_language"],
        "zero_shot": EXPECTED_COUNTS["zero_shot_language"],
    }
    add(
        "validation_metric_role_counts",
        observed=_json_cell(dict(sorted(role_counts.items()))),
        expected=_json_cell(expected_roles),
        status="pass" if dict(role_counts) == expected_roles else "fail",
    )
    selected_candidates = sum(
        bool(row.get("selected")) for row in tables["validation_candidates"]
    )
    add(
        "one_selected_candidate_per_readout",
        observed=selected_candidates,
        expected=EXPECTED_COUNTS["readouts"],
        status=(
            "pass" if selected_candidates == EXPECTED_COUNTS["readouts"] else "fail"
        ),
    )
    training_ids = {str(row["training_job_id"]) for row in tables["training_jobs"]}
    summary_ids = {str(row["training_job_id"]) for row in tables["training_summary"]}
    add(
        "training_summary_key_coverage",
        observed=len(training_ids & summary_ids),
        expected=len(training_ids),
        status="pass" if training_ids == summary_ids else "fail",
    )
    missing_accounting = int(slurm_report.get("counts", {}).get("missing_attempts", 0))
    add(
        "slurm_accounting_completeness",
        observed=missing_accounting,
        expected=0,
        status="pass" if missing_accounting == 0 else "warning",
        severity="warning",
        details=(
            "Historical gaps are explicitly retained; a warning does not "
            "silently impute compute."
        ),
    )
    add(
        "independent_seed_replication",
        observed=1,
        expected="disclosed limitation",
        status="disclosed_limitation",
        severity="warning",
        details=(
            "Each trajectory has one configured model/data seed. Checkpoint "
            "and language observations are repeated measures, not replicates."
        ),
    )
    if any(row["status"] == "fail" for row in qa):
        failed = [row["check_id"] for row in qa if row["status"] == "fail"]
        raise Stage1ReleaseError("Release QA failed: " + ", ".join(failed))
    return validity, qa


def _validation_scope_rows(
    readouts: Sequence[Mapping[str, Any]],
    validation_language: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build and validate the explicit ladder-by-tier evaluation coverage matrix."""

    readout_by_id = {str(row["readout_id"]): row for row in readouts}
    observations: defaultdict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in validation_language:
        observations[str(row["readout_id"])].append(row)
    if set(observations) != set(readout_by_id):
        raise Stage1ReleaseError(
            "Validation-scope matrix does not cover exactly the canonical readouts"
        )
    cells: defaultdict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for readout_id, readout in sorted(readout_by_id.items()):
        rows = observations[readout_id]
        roles = Counter(str(row["metric_role"]) for row in rows)
        language_count = int(readout["language_count"])
        expected_trained = language_count
        expected_zero_shot = 199 if language_count == 1 else 0
        if roles != Counter(
            {"trained": expected_trained, "zero_shot": expected_zero_shot}
        ):
            raise Stage1ReleaseError(
                f"Unexpected validation scope for {readout_id}: {dict(roles)}"
            )
        cells[(str(readout["ladder"]), language_count)].append(
            {
                "readout_id": readout_id,
                "trained": roles["trained"],
                "zero_shot": roles["zero_shot"],
                "languages": {str(row["language"]) for row in rows},
            }
        )
    result: list[dict[str, Any]] = []
    for (ladder, language_count), members in sorted(cells.items()):
        trained_counts = {int(row["trained"]) for row in members}
        zero_shot_counts = {int(row["zero_shot"]) for row in members}
        if len(trained_counts) != 1 or len(zero_shot_counts) != 1:
            raise Stage1ReleaseError(
                f"Inconsistent validation scope in {ladder}/K{language_count}"
            )
        trained = next(iter(trained_counts))
        zero_shot = next(iter(zero_shot_counts))
        languages = set().union(*(row["languages"] for row in members))
        result.append(
            {
                "validation_scope_id": f"{ladder}:K{language_count}",
                "ladder": ladder,
                "language_count": language_count,
                "readout_count": len(members),
                "trained_languages_per_readout": trained,
                "zero_shot_languages_per_readout": zero_shot,
                "validation_languages_per_readout": trained + zero_shot,
                "trained_language_observations": trained * len(members),
                "zero_shot_language_observations": zero_shot * len(members),
                "unique_validation_languages": len(languages),
                "scope_status": (
                    "all_200_languages_trained_plus_zero_shot"
                    if language_count == 1
                    else "trained_tier_only_no_zero_shot"
                ),
                "provenance_class": "derived",
            }
        )
    if len(result) != 16:
        raise Stage1ReleaseError(
            f"Expected 16 A-D/K validation-scope cells, got {len(result)}"
        )
    return result


def _release_summary_rows(
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scope in ("A", "B", "C", "D", "ALL"):
        selected = (
            list(tables["readouts"])
            if scope == "ALL"
            else [row for row in tables["readouts"] if row["ladder"] == scope]
        )
        trajectory_ids = {str(row["trajectory_id"]) for row in selected}
        jobs = [
            row
            for row in tables["training_jobs"]
            if scope == "ALL" or row["ladder"] == scope
        ]
        compute = [
            row
            for row in tables["compute_summary"]
            if scope == "ALL" or row["ladder"] == scope
        ]
        language_rows = [
            row
            for row in tables["validation_language"]
            if scope == "ALL" or row["ladder"] == scope
        ]
        gpu_hours_values = [
            float(row["allocated_gpu_hours_including_retries"])
            for row in compute
            if row.get("allocated_gpu_hours_including_retries") is not None
        ]
        energy_values = [
            float(row["board_energy_estimate_kwh"])
            for row in compute
            if row.get("board_energy_estimate_kwh") is not None
        ]
        rows.append(
            {
                "scope": scope,
                "independent_trajectories": len(trajectory_ids),
                "checkpoint_readouts": len(selected),
                "production_training_jobs": len(jobs),
                "validation_language_observations": len(language_rows),
                "trained_language_observations": sum(
                    row.get("metric_role") == "trained" for row in language_rows
                ),
                "zero_shot_language_observations": sum(
                    row.get("metric_role") == "zero_shot" for row in language_rows
                ),
                "allocated_gpu_hours_including_retries": (
                    sum(gpu_hours_values) if gpu_hours_values else None
                ),
                "training_jobs_with_gpu_hour_accounting": len(gpu_hours_values),
                "gpu_board_energy_estimate_kwh": (
                    sum(energy_values) if energy_values else None
                ),
                "training_jobs_with_board_energy_estimate": len(energy_values),
                "statistical_unit_disclosure": (
                    "Trajectory is the independent experimental unit; "
                    "checkpoint and language rows are repeated measures."
                ),
                "provenance_class": "derived",
            }
        )
    return rows


def _write_parquet_tables(
    *,
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
    directory: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    pd, _ = _require_analysis_stack()
    directory.mkdir(parents=True, exist_ok=True)
    dataframes: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    empty_table_columns = {
        "validity_events": (
            "object_type",
            "object_id",
            "issue_type",
            "severity",
            "verdict",
            "evidence_path",
            "details",
            "provenance_class",
        ),
    }
    for name, records in tables.items():
        columnar = _columnar_records(list(records))
        frame = pd.DataFrame.from_records(
            columnar,
            columns=(empty_table_columns.get(name) if not columnar else None),
        )
        path = directory / f"{name}.parquet"
        frame.to_parquet(path, index=False, compression="zstd")
        reread = pd.read_parquet(path)
        if len(reread) != len(frame) or list(reread.columns) != list(frame.columns):
            raise Stage1ReleaseError(f"Parquet round-trip mismatch for {name}")
        dataframes[name] = frame
        metadata[name] = {
            "path": f"tables/{name}.parquet",
            "rows": len(frame),
            "columns": list(frame.columns),
            "column_dtypes": {
                str(column): str(dtype) for column, dtype in frame.dtypes.items()
            },
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
    for name in (
        "release_summary",
        "trajectories",
        "readouts",
        "validation_aggregates",
        "training_summary",
        "compute_summary",
        "qa_issues",
    ):
        frame = dataframes[name]
        frame.to_csv(directory / f"{name}.csv", index=False)
    return dataframes, metadata


def _fallback_catalog(dataframes: Mapping[str, Any]) -> dict[str, Any]:
    purposes = {
        "studies": "Frozen/configured study protocols by ladder.",
        "source_roots": "Primary and recovery run roots included in discovery.",
        "model_configs": "Architecture configurations; one row per ladder/E.",
        "trajectories": "Independent experimental units; one row per A-D/E/K.",
        "readouts": "Canonical checkpoint readouts; repeated within trajectory.",
        "validation_aggregates": "Reported aggregate/cohort validation metrics.",
        "validation_language": "Per-language validation sufficient statistics.",
        "validation_candidates": "All canonical and duplicate evaluation candidates.",
        "validation_artifacts": "Hash inventory for validation artifacts.",
        "validation_provenance": "Validation lineage edges.",
        "training_jobs": "Production trunk and branch execution jobs.",
        "training_configs": "Full resolved configuration snapshot per training job.",
        "training_segments": "Segment-level training execution lineage.",
        "training_metrics": "Parsed training iterations/parameters/memory/TFLOPS.",
        "runtime_parameters": "Deduplicated runtime parameter observations.",
        "training_summary": "Training and telemetry aggregates per execution job.",
        "gpu_samples": "Raw normalized nvidia-smi samples.",
        "training_artifacts": "Hash inventory for training logs/manifests/telemetry.",
        "dataset_release": "Corpus release contract and manifest identity.",
        "corpus_languages": "Per-language corpus selection and validation inventory.",
        "data_exposure": "Exact realized trained-language exposure per readout.",
        "routing_layers": "Per-language, per-layer MoE routing diagnostics.",
        "job_attempts": "Every discovered logical-to-Slurm attempt mapping.",
        "slurm_allocations": "Normalized allocated Slurm job/task records.",
        "compute_summary": "Attempt-aware compute and utilization summary per job.",
        "validity_events": "Exclusions, duplicates, recoveries, and validity verdicts.",
        "analysis_registry": "Existing protocol and analysis artifacts with hashes.",
        "qa_issues": "Machine-checkable release assertions and disclosures.",
        "release_summary": "Compact A-D and total release counts/compute.",
    }
    return {
        name: {
            "table": name,
            "purpose": purposes.get(name, "Canonical release table."),
            "rows": len(frame),
            "columns": [
                {
                    "name": str(column),
                    "dtype": str(frame.dtypes[column]),
                    "description": (
                        "Normalized field; see table purpose, README, and "
                        "source lineage columns."
                    ),
                }
                for column in frame.columns
            ],
        }
        for name, frame in dataframes.items()
    }


def _presentation_helpers() -> tuple[Any, Any, Any, Any] | None:
    try:
        from multilingual_megatron.experiments.thesis.stage1_ad_release_presentation import (
            build_neurips_checklist,
            build_table_catalog,
            render_readme,
            write_excel_workbook,
        )
    except ImportError:
        return None
    return (
        build_table_catalog,
        build_neurips_checklist,
        render_readme,
        write_excel_workbook,
    )


def _fallback_checklist(metadata: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "item": "Experimental details and reproducibility",
            "status": "satisfied",
            "evidence": "studies, model_configs, training_configs, trajectories",
        },
        {
            "item": "Compute resources and accounting",
            "status": (
                "satisfied"
                if metadata["missing_slurm_attempts"] == 0
                else "partial_with_explicit_missingness"
            ),
            "evidence": "job_attempts, slurm_allocations, compute_summary",
        },
        {
            "item": "Data and evaluation provenance",
            "status": "satisfied",
            "evidence": (
                "dataset_release, corpus_languages, data_exposure, "
                "validation_artifacts, validation_provenance"
            ),
        },
        {
            "item": "Independent replications and uncertainty",
            "status": "disclosed_limitation",
            "evidence": (
                "One configured seed per trajectory; checkpoints/languages "
                "are repeated measures."
            ),
        },
        {
            "item": "Limitations and exclusions",
            "status": "satisfied",
            "evidence": "validity_events, qa_issues, README",
        },
    ]


def _fallback_readme(
    metadata: Mapping[str, Any],
    catalog: Mapping[str, Any],
    checklist: Sequence[Mapping[str, Any]],
) -> str:
    table_lines = "\n".join(
        f"- `{name}`: {entry['rows']:,} rows — {entry['purpose']}"
        for name, entry in catalog.items()
    )
    checklist_lines = "\n".join(
        f"- **{row['item']}** — `{row['status']}`: {row['evidence']}"
        for row in checklist
    )
    return f"""# Stage 1 A–D central analytical release

Schema: `{SCHEMA}`

Built at `{metadata["built_at_utc"]}` from immutable, hash-recorded source
artifacts. Canonical data are the typed Parquet files under `tables/`; the
Excel workbook is a derived convenience view.

## Statistical interpretation

The independent experimental unit is one A–D × expert-count × language-count
trajectory (64 total). The 400 checkpoint readouts and 46,200 per-language
validation rows are repeated observations, not independent replications. Each
trajectory uses one configured model/data seed, so seed uncertainty is not
identified. Use within-trajectory methods or cluster inference by trajectory;
do not treat language or checkpoint rows as IID seeds.

Nominal token budgets identify planned ladder readouts. `actual_tokens` is the
observed checkpoint exposure and must be used for continuous compute/exposure
analysis. Trunk and branch jobs are preserved separately; shared trunks must
not be counted once per branch.

## Measurement boundaries

Slurm GPU-hours include every observed attempt, including retries. Missing
historical accounting is explicit rather than imputed. GPU energy is
trapezoidal integration of observed board power only; it excludes host,
network, storage, cooling, and facility overhead. MFU is absent where no
hardware-peak denominator was configured.

Validation selection retains every valid duplicate candidate and its semantic
sufficient-statistics identity. Trained and zero-shot languages are distinct
roles. The routing table is applicable only to sparse-MoE readouts.

## Tables

{table_lines}

## NeurIPS-style completeness

{checklist_lines}

## Recommended analysis entry points

Start with `tables/release_summary.parquet`, `tables/trajectories.parquet`,
`tables/readouts.parquet`, and `tables/validation_aggregates.parquet`. Join
fine-grained tables by `trajectory_id`, `readout_id`, `training_job_id`,
`attempt_uid`, and artifact hashes as appropriate. Consult
`data_dictionary.json`, `qa_report.json`, and `receipts/slurm_accounting.json`
before inferential analysis.
"""


def _write_fallback_excel(
    path: Path,
    dataframes: Mapping[str, Any],
    metadata: Mapping[str, Any],
    catalog: Mapping[str, Any],
    checklist: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    pd, _ = _require_analysis_stack()
    selections = {
        "Release": "release_summary",
        "QA": "qa_issues",
        "NeurIPS": None,
        "Studies": "studies",
        "Models": "model_configs",
        "Trajectories": "trajectories",
        "Readouts": "readouts",
        "ValidationAgg": "validation_aggregates",
        "ValidationLang": "validation_language",
        "TrainingSummary": "training_summary",
        "Compute": "compute_summary",
        "Attempts": "job_attempts",
        "Exposure": "data_exposure",
        "Validity": "validity_events",
        "Analyses": "analysis_registry",
    }
    written: dict[str, int] = {}
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet, table_name in selections.items():
            frame = (
                pd.DataFrame.from_records(list(checklist))
                if table_name is None
                else dataframes[table_name]
            )
            if len(frame) > 1_048_575:
                raise Stage1ReleaseError(f"Excel sheet {sheet} would be truncated")
            frame.to_excel(writer, sheet_name=sheet, index=False)
            worksheet = writer.book[sheet]
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            for cell in worksheet[1]:
                cell.font = cell.font.copy(bold=True)
            for column in worksheet.columns:
                letter = column[0].column_letter
                width = min(
                    55,
                    max(
                        10,
                        max(
                            len(str(cell.value)) if cell.value is not None else 0
                            for cell in column[:200]
                        )
                        + 2,
                    ),
                )
                worksheet.column_dimensions[letter].width = width
            written[sheet] = len(frame)
    return {
        "sheets": written,
        "canonical_source": "Parquet tables; workbook is derived.",
        "truncated": False,
    }


def _assert_catalog_contracts(catalog: Sequence[Mapping[str, Any]]) -> None:
    """Fail a release when any available table has a stale or invalid contract."""

    errors: list[str] = []
    available = [row for row in catalog if row.get("available") is True]
    names = [str(row.get("table_name")) for row in available]
    duplicate_names = sorted(
        name for name, count in Counter(names).items() if count != 1
    )
    if duplicate_names:
        errors.append(f"duplicate catalog entries: {duplicate_names}")
    for row in available:
        name = str(row.get("table_name"))
        if row.get("category") == "uncatalogued":
            errors.append(f"{name}: uncatalogued")
        if row.get("missing_key_columns"):
            errors.append(
                f"{name}: missing required columns {row['missing_key_columns']}"
            )
        if row.get("missing_primary_key_columns"):
            errors.append(
                f"{name}: missing primary-key columns "
                f"{row['missing_primary_key_columns']}"
            )
        if row.get("primary_key_valid") is not True:
            errors.append(
                f"{name}: invalid primary key; null rows="
                f"{row.get('primary_key_null_row_count')}, duplicate rows="
                f"{row.get('primary_key_duplicate_row_count')}"
            )
    if errors:
        raise Stage1ReleaseError(
            "Publication catalog contract validation failed: " + "; ".join(errors)
        )


def _snapshot_generation_code(
    repo_root: Path,
    release_dir: Path,
    extra_sources: Sequence[Path] = (),
) -> list[dict[str, Any]]:
    """Copy and hash the exact local generator and focused-test source bytes."""

    thesis_dir = repo_root / "src/multilingual_megatron/experiments/thesis"
    sources = {
        *thesis_dir.glob("stage1_ad_*.py"),
        *(repo_root / "tests").glob("test_stage1_ad_*.py"),
        repo_root / "scripts/build_stage1_ad_analysis_notebook.py",
        *(Path(path) for path in extra_sources),
    }
    inventory: list[dict[str, Any]] = []
    for source in sorted(path.resolve() for path in sources if path.is_file()):
        relative = source.relative_to(repo_root)
        destination = release_dir / "code" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        inventory.append(
            {
                "source_repo_path": str(relative),
                "release_snapshot_path": str(destination.relative_to(release_dir)),
                "size_bytes": destination.stat().st_size,
                "sha256": _sha256(destination),
            }
        )
    if not inventory:
        raise Stage1ReleaseError("No release-generation source files were found")
    return inventory


def _file_inventory(release_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(release_dir.rglob("*")):
        if not path.is_file() or path.name == "release_manifest.json":
            continue
        rows.append(
            {
                "path": str(path.relative_to(release_dir)),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    return rows


def _jointmoe_learning_rate_qa(
    *,
    studies: Sequence[Mapping[str, Any]],
    model_configs: Sequence[Mapping[str, Any]],
    training_jobs: Sequence[Mapping[str, Any]],
    training_metrics: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    modes = {str(row.get("learning_rate_mode")) for row in studies}
    prescriptions = {
        str(row.get("learning_rate_prescription_json")) for row in studies
    }
    if modes != {"prescribed_per_model_configuration"} or len(prescriptions) != 1:
        raise Stage1ReleaseError(
            "JointMoE release requires one per-model learning-rate prescription"
        )
    prescription = json.loads(next(iter(prescriptions)))
    expected_prescription = {
        "intercept": 8.39,
        "active_parameter_coefficient": -0.81,
        "expert_coefficient": -0.25,
        "constant_across_K": True,
        "parameter_count_basis": (
            "paper-style active non-embedding parameter count N_act_nonembed"
        ),
    }
    for key, expected in expected_prescription.items():
        if prescription.get(key) != expected:
            raise Stage1ReleaseError(
                f"JointMoE learning-rate prescription mismatch for {key}: "
                f"{prescription.get(key)!r} != {expected!r}"
            )

    model_by_cell: dict[tuple[str, int], Mapping[str, Any]] = {}
    for row in model_configs:
        key = (str(row["ladder"]), int(row["experts"]))
        if key in model_by_cell:
            raise Stage1ReleaseError(f"Duplicate model configuration for {key}")
        model_by_cell[key] = row
    expected_cells = {(ladder, experts) for ladder in "ABCD" for experts in (1, 4, 16, 32)}
    if set(model_by_cell) != expected_cells:
        raise Stage1ReleaseError(
            "JointMoE learning-rate audit expected the complete 16 model cells"
        )

    job_lrs: dict[tuple[str, int], set[float]] = defaultdict(set)
    job_counts: Counter[tuple[str, int]] = Counter()
    job_contracts: dict[str, tuple[str, float]] = {}
    for row in training_jobs:
        key = (str(row["ladder"]), int(row["experts"]))
        job_id = str(row["training_job_id"])
        value = row.get("peak_learning_rate")
        if key not in expected_cells or value is None:
            raise Stage1ReleaseError(
                f"Missing JointMoE peak learning rate for training job {job_id}"
            )
        learning_rate = float(value)
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise Stage1ReleaseError(
                f"Invalid JointMoE peak learning rate for {job_id}"
            )
        if job_id in job_contracts:
            raise Stage1ReleaseError(f"Duplicate JointMoE training job: {job_id}")
        job_contracts[job_id] = (str(row["trajectory_id"]), learning_rate)
        job_lrs[key].add(learning_rate)
        job_counts[key] += 1
    if set(job_lrs) != expected_cells:
        raise Stage1ReleaseError("Training jobs do not cover all JointMoE model cells")

    observed: dict[str, dict[str, Any]] = {}
    for ladder, experts in sorted(expected_cells):
        key = (ladder, experts)
        if len(job_lrs[key]) != 1:
            raise Stage1ReleaseError(
                f"Peak learning rate is not constant across K/jobs for {ladder}:E{experts}"
            )
        nonembedding = int(
            model_by_cell[key]["declared_active_nonembedding_parameters"]
        )
        expected_lr = math.exp(
            float(prescription["intercept"])
            + float(prescription["active_parameter_coefficient"])
            * math.log(nonembedding)
            + float(prescription["expert_coefficient"]) * math.log(experts)
        )
        configured_lr = next(iter(job_lrs[key]))
        if not math.isclose(configured_lr, expected_lr, rel_tol=1e-12, abs_tol=0.0):
            raise Stage1ReleaseError(
                f"Configured peak learning rate does not match JointMoE x1 for "
                f"{ladder}:E{experts}: {configured_lr} != {expected_lr}"
            )
        observed[f"{ladder}:E{experts}"] = {
            "declared_active_nonembedding_parameters": nonembedding,
            "experts": experts,
            "configured_peak_learning_rate": configured_lr,
            "jointmoe_x1_peak_learning_rate": expected_lr,
            "training_job_count": job_counts[key],
        }

    runtime_max_by_job: dict[str, float] = {}
    runtime_rows = 0
    for row in training_metrics:
        value = row.get("learning_rate")
        if value is None:
            continue
        job_id = str(row["training_job_id"])
        if job_id not in job_contracts:
            raise Stage1ReleaseError(
                f"Runtime learning-rate row references unknown job: {job_id}"
            )
        runtime_lr = float(value)
        if not math.isfinite(runtime_lr) or runtime_lr < 0.0:
            raise Stage1ReleaseError(
                f"Invalid runtime learning-rate observation for {job_id}: {runtime_lr}"
            )
        runtime_rows += 1
        runtime_max_by_job[job_id] = max(
            runtime_lr,
            runtime_max_by_job.get(job_id, -math.inf),
        )
    missing_runtime_jobs = sorted(set(job_contracts) - set(runtime_max_by_job))
    if missing_runtime_jobs:
        raise Stage1ReleaseError(
            "Missing runtime learning-rate observations for jobs: "
            + ", ".join(missing_runtime_jobs[:10])
        )

    job_peak_ratios: list[float] = []
    trajectory_runtime_max: dict[str, float] = {}
    trajectory_contract: dict[str, float] = {}
    for job_id, (trajectory_id, configured_lr) in job_contracts.items():
        runtime_max = runtime_max_by_job[job_id]
        ratio = runtime_max / configured_lr
        if ratio > 1.0 + 1e-6:
            raise Stage1ReleaseError(
                f"Runtime learning rate exceeds configured peak for {job_id}: "
                f"{runtime_max} > {configured_lr}"
            )
        job_peak_ratios.append(ratio)
        trajectory_runtime_max[trajectory_id] = max(
            runtime_max,
            trajectory_runtime_max.get(trajectory_id, -math.inf),
        )
        prior = trajectory_contract.setdefault(trajectory_id, configured_lr)
        if prior != configured_lr:
            raise Stage1ReleaseError(
                f"Trajectory has inconsistent configured peak LR: {trajectory_id}"
            )
    trajectory_peak_ratios = [
        trajectory_runtime_max[trajectory_id] / configured_lr
        for trajectory_id, configured_lr in trajectory_contract.items()
    ]
    if any(not math.isclose(ratio, 1.0, rel_tol=1e-5, abs_tol=0.0) for ratio in trajectory_peak_ratios):
        raise Stage1ReleaseError(
            "At least one trajectory did not reach its configured JointMoE peak LR"
        )
    return {
        "check_id": "jointmoe_x1_learning_rate_contract",
        "observed": observed,
        "expected": {
            "model_cells": 16,
            "formula": prescription["formula"],
            "constant_across_K": True,
            "multiplier": 1.0,
        },
        "status": "pass",
        "severity": "error",
        "details": (
            "All production trunk/branch jobs use the exact JointMoE x1 peak "
            "learning rate for their ladder/E cell, constant across K. Runtime "
            f"logs cover all {len(job_contracts)} jobs ({runtime_rows} LR rows); "
            "every trajectory reaches its configured peak within logging precision "
            f"(trajectory ratio range {min(trajectory_peak_ratios):.9f}-"
            f"{max(trajectory_peak_ratios):.9f}; job max ratio range "
            f"{min(job_peak_ratios):.9f}-{max(job_peak_ratios):.9f})."
        ),
        "checked_at_utc": _utc_now(),
        "provenance_class": "derived",
    }


def _jointmoe_scope_disclosures() -> list[dict[str, str]]:
    return [
        {
            "disclosure_id": "learning_rate_evidence_scope",
            "category": "hyperparameter selection",
            "severity": "limitation",
            "title": "Learning-rate confirmation is B-ladder evidence",
            "statement": (
                "JointMoE x1 is the equal-cell aggregate leader on the Otus H100 "
                "and Noctua2 A100 B-ladder confirmations. The original H100 "
                "preregistered gate remained inconclusive because x4 won the "
                "E1/K1 boundary cell."
            ),
            "analysis_consequence": (
                "Treat x1 as the study-wide prescription selected before this "
                "clean rerun, not as a per-cell, seed-general, compute-optimal, "
                "or universally optimal learning rate."
            ),
        },
        {
            "disclosure_id": "seed_confirmation_scope",
            "category": "statistical scope",
            "severity": "limitation",
            "title": "Additional seeds cover nine B-ladder cells",
            "statement": (
                "The B-ladder E={1,16,32} by K={1,12,200} robustness grid has "
                "two additional independent training seeds (108 readouts). The "
                "remaining primary A-D trajectories have one configured seed."
            ),
            "analysis_consequence": (
                "Report the seed sidecar as bounded robustness evidence and do "
                "not pool its readouts into the 64-trajectory scaling-law fit or "
                "claim full-grid seed-general inference."
            ),
        },
    ]


def build_release(
    *,
    repo_root: Path,
    output_dir: Path,
    slurm_missing_policy: str = "flag",
    build_spec: ReleaseBuildSpec | None = None,
    build_spec_path: Path | None = None,
) -> dict[str, Any]:
    """Build and seal the complete analytical release."""

    repo_root = repo_root.resolve()
    output_dir = output_dir.resolve()
    definition = historical_release_build_spec() if build_spec is None else build_spec
    release_name = definition.release_name
    if output_dir.exists():
        raise Stage1ReleaseError(
            f"Refusing to overwrite existing release: {output_dir}"
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    build_dir = output_dir.with_name(f".{output_dir.name}.building-{os.getpid()}")
    if build_dir.exists():
        raise Stage1ReleaseError(f"Stale build directory exists: {build_dir}")
    build_dir.mkdir(parents=True)
    receipts = build_dir / "receipts"
    receipts.mkdir(parents=True)

    built_at = _utc_now()
    primary_roots = _primary_roots(repo_root, definition.primary_root_names)
    if definition.cd_source == "direct_final_summaries":
        ledger_path = receipts / "direct_cd_final_summary_ledger.json"
        _write_json(
            ledger_path,
            build_direct_cd_ledger(
                cd_result_roots={
                    "C": primary_roots["C"],
                    "D": primary_roots["D"],
                }
            ),
        )
    else:
        if definition.cd_ledger is None:
            raise Stage1ReleaseError("cross-root source mode lacks a C/D ledger")
        ledger_path = (repo_root / definition.cd_ledger).resolve()
    corpus_manifest_path = (repo_root / definition.corpus_manifest).resolve()
    validation = build_stage1_ad_validation(
        ab_result_root=primary_roots["AB"],
        cd_ledger_path=ledger_path,
    )
    source_roots, run_roots = _source_registry(
        root=repo_root,
        primary_roots=primary_roots,
        ledger_path=ledger_path,
    )
    studies, ladder_specs = build_execution_spec_rows(
        repo_root=repo_root,
        primary_roots=primary_roots,
    )
    launch_provenance, execution_inputs, launch_qa = build_launch_provenance(
        repo_root=repo_root,
        primary_roots=primary_roots,
    )
    model_configs, trajectories = _model_and_trajectory_rows(
        readouts=validation.readouts,
        ladder_specs=ladder_specs,
    )
    training_jobs, initial_validity = _production_jobs(primary_roots)
    for row in training_jobs:
        row["field_provenance_json"] = _json_cell(
            {
                "status": "observed",
                "actual_end_tokens": "observed",
                "end_to_end_seconds": "observed",
                "training_manifest_path": "observed",
                "resource": "configured",
                "target_tokens": "configured",
                "peak_learning_rate": "configured",
                "predicted_wall_hours": "planned",
                "planned_gpu_tokens": "planned",
            }
        )
    production_graph = validate_production_graph(
        training_jobs,
        validation.readouts,
    )
    training_configs = _training_configuration_rows(training_jobs)
    training = build_training_tables(training_jobs)
    training_summary, hardware_contract = enrich_training_summaries(
        training_jobs,
        training["training_summary"],
        repo_root,
    )
    runtime_parameters = _runtime_parameter_rows(training["training_metrics"])
    model_configs = enrich_model_configs(model_configs, runtime_parameters)

    data_exposure = build_data_exposure_rows(
        validation=validation,
        corpus_manifest_path=corpus_manifest_path,
    )
    for row in data_exposure:
        exact = row.get("exact_unique_language_tokens_including_eod")
        row["unique_exposure_denominator_status"] = (
            "exact" if exact not in (None, 0) else "censored_lower_bound_not_used"
        )
        row["effective_exposure_passes_status"] = (
            "exact" if exact not in (None, 0) else "not_computable_from_lower_bound"
        )
    routing_layers = build_routing_rows(validation.validation_language)
    dataset_release, corpus_languages = _dataset_rows(corpus_manifest_path)
    language_dimensions = build_language_dimensions(repo_root, corpus_languages)
    validation_cohorts = list(
        build_validation_cohorts(validation.validation_aggregates)
    )
    aggregate_qa = reconstruct_and_verify_aggregates(
        validation.validation_language,
        validation.validation_aggregates,
    )
    identity_qa = validate_validation_identities(validation.validation_language)
    routing_qa = validate_routing_rows(routing_layers, model_configs)
    duplicate_routing_qa = validate_duplicate_candidate_routing(
        validation.validation_candidates
    )

    slurm_report = collect_slurm_accounting(
        run_roots,
        missing_policy=slurm_missing_policy,
    )
    _write_json(receipts / "slurm_accounting.json", slurm_report)
    _write_json(receipts / "production_graph_validation.json", production_graph)
    _write_json(
        receipts / "validation_qa_summaries.json",
        {
            "aggregate_reconstruction": aggregate_qa.summary,
            "validation_identity": identity_qa.summary,
            "routing_conservation": routing_qa.summary,
            "duplicate_candidate_routing": duplicate_routing_qa.summary,
        },
    )
    job_attempts, slurm_allocations = _flatten_slurm_report(slurm_report)
    job_attempts, slurm_allocations = classify_compute_records(
        attempts=job_attempts,
        allocations=slurm_allocations,
        validation_candidates=validation.validation_candidates,
    )
    physical_compute_categories = build_physical_compute_category_summary(
        attempts=job_attempts,
        allocations=slurm_allocations,
    )
    compute_summary = _compute_summary_rows(
        training_jobs=training_jobs,
        training_summary=training_summary,
        attempts=job_attempts,
        allocations=slurm_allocations,
    )
    compute_attribution = build_readout_compute_attribution(
        validation.readouts,
        training_jobs,
        training["training_segments"],
        training["training_metrics"],
        compute_summary,
    )
    tables: dict[str, list[dict[str, Any]]] = {
        "studies": studies,
        "source_roots": source_roots,
        "launch_provenance": launch_provenance,
        "execution_inputs": execution_inputs,
        "model_configs": model_configs,
        "trajectories": trajectories,
        "readouts": list(validation.readouts),
        "validation_aggregates": list(validation.validation_aggregates),
        "validation_language": list(validation.validation_language),
        "validation_scope": _validation_scope_rows(
            validation.readouts,
            validation.validation_language,
        ),
        "validation_cohorts": validation_cohorts,
        "validation_candidates": list(validation.validation_candidates),
        "validation_artifacts": list(validation.artifacts),
        "validation_provenance": list(validation.provenance),
        "training_jobs": training_jobs,
        "training_configs": training_configs,
        "training_segments": training["training_segments"],
        "training_metrics": training["training_metrics"],
        "runtime_parameters": runtime_parameters,
        "training_summary": training_summary,
        "gpu_samples": training["gpu_samples"],
        "training_artifacts": training["training_artifacts"],
        "production_artifact_verifications": [
            {**row, "provenance_class": "derived"}
            for row in production_graph["artifact_verifications"]
        ],
        "readout_training_bindings": [
            {**row, "provenance_class": "derived"}
            for row in production_graph["readout_bindings"]
        ],
        "hardware_contract": hardware_contract,
        "dataset_release": dataset_release,
        "corpus_languages": corpus_languages,
        "languages": list(language_dimensions.languages),
        "language_tier_membership": list(language_dimensions.memberships),
        "language_metadata_sources": list(language_dimensions.sources),
        "data_exposure": data_exposure,
        "routing_layers": routing_layers,
        "job_attempts": job_attempts,
        "slurm_allocations": slurm_allocations,
        "physical_compute_categories": physical_compute_categories,
        "compute_summary": compute_summary,
        **compute_attribution,
        "analysis_registry": (
            _jointmoe_analysis_registry(repo_root, definition)
            if definition.cd_source == "direct_final_summaries"
            else append_analysis_protocol_states(
                _analysis_registry(repo_root, definition.analysis_registry_paths)
            )
        ),
    }
    validity_events, qa_issues = _validity_and_qa_rows(
        validation=validation,
        initial_validity=initial_validity,
        slurm_report=slurm_report,
        tables=tables,
    )
    qa_issues.extend(launch_qa)
    qa_issues.extend(production_graph["checks"])
    qa_issues.extend(language_dimensions.qa)
    qa_issues.extend(aggregate_qa.checks)
    qa_issues.extend(identity_qa.checks)
    qa_issues.extend(routing_qa.checks)
    qa_issues.extend(duplicate_routing_qa.checks)
    if definition.cd_source == "direct_final_summaries":
        qa_issues.append(
            _jointmoe_learning_rate_qa(
                studies=studies,
                model_configs=model_configs,
                training_jobs=training_jobs,
                training_metrics=training["training_metrics"],
            )
        )
    tables["validity_events"] = validity_events
    qa_issues.extend(
        validate_release_relations(
            tables,
            expected_validation_candidate_count=(
                definition.expected_validation_candidate_count
            ),
            expected_duplicate_candidate_count=(
                definition.expected_duplicate_candidate_count
            ),
        )
    )
    for qa_row in qa_issues:
        for evidence_field in ("observed", "expected"):
            if evidence_field in qa_row:
                qa_row[evidence_field] = _canonical_qa_evidence_cell(
                    qa_row[evidence_field]
                )
    qa_issues = _assign_qa_issue_ids(qa_issues)
    tables["qa_issues"] = qa_issues
    tables["release_summary"] = _release_summary_rows(tables)

    dataframes, table_metadata = _write_parquet_tables(
        tables=tables,
        directory=build_dir / "tables",
    )
    release_state = (
        "analysis_ready"
        if slurm_report["counts"]["missing_attempts"] == 0
        else "analysis_ready_with_explicit_slurm_accounting_gaps"
    )
    jointmoe_release = definition.cd_source == "direct_final_summaries"
    analysis_status = (
        "jointmoe_x1_training_and_validation_complete_structured_fit_pending"
        if jointmoe_release
        else "pending_frozen_cd_m1_score_then_locked_ad_refit"
    )
    analysis_boundary = (
        "The 64-trajectory JointMoE-x1 A-D panel is complete and sealed. "
        "Primary model selection on the three frozen independent trajectory "
        "holdouts and the subsequent selected-law all-data refit remain pending."
        if jointmoe_release
        else (
            "The normalized release is ready for descriptive and protocol-"
            "respecting analysis. Frozen C/D M1 scoring and the subsequent "
            "declared A-D refit remain pending and must occur in that order."
        )
    )
    analysis_next_action = (
        "Run and audit M0, M1, and M2 on the three frozen independent "
        "trajectory holdouts; apply the paired one-standard-error selection "
        "rule; then refit only the selected law on all 64 trajectories."
        if jointmoe_release
        else (
            "Use the release descriptively until the frozen C/D M1 score is "
            "sealed, then perform the declared A-D refit."
        )
    )
    release_metadata = {
        "schema": SCHEMA,
        "release_name": release_name,
        "status": release_state,
        "built_at_utc": built_at,
        "source_snapshot_at_utc": slurm_report["collection"]["collected_at_utc"],
        "repo_root": str(repo_root),
        "path_portability": {
            "canonical_release_paths": "relative_to_release_root",
            "absolute_source_paths": "build_host_provenance_only",
            "portable_source_mapping": "tables/source_roots.parquet",
        },
        "independent_trajectories": len(trajectories),
        "checkpoint_readouts": len(validation.readouts),
        "validation_language_observations": len(validation.validation_language),
        "production_training_jobs": len(training_jobs),
        "missing_slurm_attempts": slurm_report["counts"]["missing_attempts"],
        "slurm_accounting_status": slurm_report["status"],
        "provenance_classes": list(PROVENANCE_CLASSES),
        "canonical_format": "Apache Parquet with Zstandard compression",
        "statistical_unit": "trajectory_id",
        "configured_seed_replicates_per_trajectory": 1,
        "scientific_scope": definition.scientific_scope,
        "confirmatory_analysis_status": analysis_status,
        "confirmatory_analysis_complete": False,
        "analysis_boundary": analysis_boundary,
        "analysis_next_action": analysis_next_action,
    }
    table_counts = {name: len(frame) for name, frame in dataframes.items()}
    missing_checkpoints = [
        row
        for row in production_graph["readout_bindings"]
        if row.get("checkpoint_iteration_exists_now") is False
    ]
    missing_checkpoints_by_ladder = dict(
        sorted(Counter(str(row["ladder"]) for row in missing_checkpoints).items())
    )
    disclosures = [
        {
            "disclosure_id": "analysis_ready_not_confirmatory_complete",
            "category": "analysis status",
            "severity": "important",
            "title": "Analysis-ready does not mean confirmatory-complete",
            "statement": analysis_boundary,
            "analysis_consequence": analysis_next_action,
        },
        *(_jointmoe_scope_disclosures() if jointmoe_release else []),
        {
            "disclosure_id": "validation_scope_by_tier",
            "category": "evaluation scope",
            "severity": "important",
            "title": "Zero-shot validation is available only for K1",
            "statement": (
                "Every K1 readout evaluates all 200 languages: one trained and "
                "199 zero-shot. K12, K50, and K200 readouts evaluate only their "
                "12, 50, or 200 trained languages and contain no zero-shot rows."
            ),
            "analysis_consequence": (
                "Use validation_scope before comparing tiers. Cross-tier "
                "zero-shot comparisons are unavailable; only K1 supports a "
                "trained-versus-zero-shot contrast."
            ),
        },
        {
            "disclosure_id": "checkpoint_preservation",
            "category": "artifact preservation",
            "severity": "important",
            "title": "Some historical checkpoint directories are absent now",
            "statement": (
                f"{len(missing_checkpoints)} of 400 readout checkpoint directories "
                "are not present in the current build-host filesystem "
                f"({missing_checkpoints_by_ladder}). Their selected evaluation "
                "reports, manifests, sufficient statistics, and hashes remain "
                "preserved in the release."
            ),
            "analysis_consequence": (
                "Existing outcomes remain analyzable, but checkpoint-level "
                "re-evaluation or new benchmarks for those readouts require "
                "checkpoint restoration or retraining. Current presence is not "
                "used as evidence that execution was valid."
            ),
        },
        {
            "disclosure_id": (
                "structured_holdout_fit_pending"
                if jointmoe_release
                else "confirmatory_sequence_pending"
            ),
            "category": "analysis status",
            "severity": "important",
            "title": (
                "Structured-holdout fitting is pending"
                if jointmoe_release
                else "Confirmatory sequence is pending"
            ),
            "statement": analysis_boundary,
            "analysis_consequence": (
                "Do not select a scaling-law form from all-data fit quality. "
                "Run the frozen holdouts first and keep terminal/random/seed "
                "views secondary."
                if jointmoe_release
                else (
                    "Treat current A-D summaries as descriptive; do not label "
                    "this release confirmatory-complete."
                )
            ),
        },
        {
            "disclosure_id": "physical_vs_attributed_compute",
            "category": "compute accounting",
            "severity": "important",
            "title": "Physical and attributed compute are distinct",
            "statement": (
                "Per-readout attribution includes the relevant shared trunk "
                "prefix, whereas physical totals count each training job and "
                "Slurm allocation once."
            ),
            "analysis_consequence": (
                "Never sum logical per-readout attribution to estimate total "
                "physical study compute."
            ),
        },
        {
            "disclosure_id": "legacy_language_metadata",
            "category": "data provenance",
            "severity": "important",
            "title": "Legacy language metadata is partial",
            "statement": (
                "Family, name, and resource metadata are joined only through "
                "a unique ISO-639-3 prefix; production scripts remain "
                "authoritative and unmatched values stay null."
            ),
            "analysis_consequence": (
                "Use the explicit join method and stale-script flag in language "
                "group analyses; do not impute the 20 unmatched languages."
            ),
        },
    ]
    helpers = _presentation_helpers()
    if helpers is None:
        catalog = _fallback_catalog(dataframes)
        checklist = _fallback_checklist(release_metadata)
        excel_metadata = _write_fallback_excel(
            build_dir / "stage1_abcd_data_workbook.xlsx",
            dataframes,
            release_metadata,
            catalog,
            checklist,
        )
        excel_metadata["path"] = "stage1_abcd_data_workbook.xlsx"
        readme = _fallback_readme(release_metadata, catalog, checklist)
        presentation_backend = "built_in_fallback"
    else:
        (
            build_table_catalog,
            build_neurips_checklist,
            render_readme,
            write_excel_workbook,
        ) = helpers
        catalog = build_table_catalog(dataframes)
        _assert_catalog_contracts(catalog)
        release_metadata["data_dictionary_contract_status"] = "pass"
        excel_metadata = write_excel_workbook(
            build_dir / "stage1_abcd_data_workbook.xlsx",
            dataframes,
            release_metadata,
            catalog=catalog,
            checklist=None,
            disclosures=disclosures,
        )
        excel_metadata["path"] = "stage1_abcd_data_workbook.xlsx"
        omissions = excel_metadata.get("omissions", [])
        checklist = build_neurips_checklist(
            release_metadata,
            table_counts=table_counts,
            disclosures=disclosures,
            excel_omissions=omissions,
        )
        readme = render_readme(
            release_metadata,
            catalog,
            checklist,
            table_counts=table_counts,
            disclosures=disclosures,
            excel_omissions=omissions,
        )
        presentation_backend = "stage1_ad_release_presentation"
    (build_dir / "README.md").write_text(readme, encoding="utf-8")
    _write_json(
        build_dir / "data_dictionary.json",
        {
            "schema": f"{SCHEMA}/data_dictionary",
            "generated_at_utc": _utc_now(),
            "tables": catalog,
        },
    )
    _write_json(
        build_dir / "neurips_checklist.json",
        {
            "schema": f"{SCHEMA}/neurips_checklist",
            "generated_at_utc": _utc_now(),
            "items": checklist,
        },
    )
    _write_json(
        build_dir / "qa_report.json",
        {
            "schema": f"{SCHEMA}/qa",
            "status": "pass",
            "generated_at_utc": _utc_now(),
            "checks": qa_issues,
        },
    )
    _write_json(
        build_dir / "excel_workbook_receipt.json",
        {
            "schema": f"{SCHEMA}/excel_workbook",
            **excel_metadata,
        },
    )

    generation_code_inventory = _snapshot_generation_code(
        repo_root,
        build_dir,
        () if build_spec_path is None else (build_spec_path,),
    )
    git_commit = _run_text(["git", "rev-parse", "HEAD"], cwd=repo_root)
    git_status = _run_text(["git", "status", "--porcelain=v1"], cwd=repo_root)
    manifest: dict[str, Any] = {
        **release_metadata,
        "status": release_state,
        "presentation_backend": presentation_backend,
        "source_contract": {
            "primary_run_roots": {
                key: str(value) for key, value in primary_roots.items()
            },
            "all_discovered_run_roots": [str(path) for path in run_roots],
            "cd_source": definition.cd_source,
            "cd_ledger_path": str(ledger_path),
            "cd_ledger_sha256": _sha256(ledger_path),
            "corpus_manifest_path": str(corpus_manifest_path),
            "corpus_manifest_sha256": _sha256(corpus_manifest_path),
            "seed_confirmation_summary_path": (
                None
                if definition.seed_confirmation_summary is None
                else str((repo_root / definition.seed_confirmation_summary).resolve())
            ),
            "seed_confirmation_summary_sha256": (
                None
                if definition.seed_confirmation_summary is None
                else _sha256((repo_root / definition.seed_confirmation_summary).resolve())
            ),
            "validation_candidate_contract": {
                "expected_candidates": (
                    definition.expected_validation_candidate_count
                ),
                "expected_duplicates_beyond_one_per_readout": (
                    definition.expected_duplicate_candidate_count
                ),
            },
        },
        "table_inventory": table_metadata,
        "release_build": {
            "entrypoint": (
                "multilingual_megatron.experiments.thesis.stage1_ad_release_builder"
            ),
            "repo_root_argument": ".",
            "output_argument": f"result_analysis/{release_name}",
            "build_spec_path": (
                None if build_spec_path is None else str(build_spec_path.resolve())
            ),
            "build_spec_sha256": (
                None if build_spec_path is None else _sha256(build_spec_path.resolve())
            ),
            "slurm_missing_policy": slurm_missing_policy,
            "command": (
                "PYTHONPATH=src:. python -m multilingual_megatron.experiments."
                "thesis.stage1_ad_release_builder "
                + (
                    ""
                    if build_spec_path is None
                    else f"--build-spec {build_spec_path} "
                )
                + "--output "
                f"result_analysis/{release_name} --slurm-missing-policy "
                f"{slurm_missing_policy}"
            ),
        },
        "generation_code_inventory": generation_code_inventory,
        "excel_workbook": excel_metadata,
        "slurm_accounting": {
            "status": slurm_report["status"],
            "counts": slurm_report["counts"],
            "collected_at_utc": slurm_report["collection"]["collected_at_utc"],
            "receipt": "receipts/slurm_accounting.json",
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "pandas": _safe_version("pandas"),
            "pyarrow": _safe_version("pyarrow"),
            "openpyxl": _safe_version("openpyxl"),
        },
        "git": {
            "commit": git_commit,
            "worktree_clean": git_status == "",
            "status_porcelain_sha256": (
                None
                if git_status is None
                else __import__("hashlib")
                .sha256(git_status.encode("utf-8"))
                .hexdigest()
            ),
            "disclosure": (
                "The manifest records the commit and a hash of dirty-state "
                "paths. Exact local release-generator and focused-test source "
                "bytes are copied under code/ and hash-sealed; unrelated user "
                "changes are not embedded."
            ),
        },
    }
    manifest["generated_file_inventory"] = _file_inventory(build_dir)
    manifest["manifest_integrity_sha256"] = (
        __import__("hashlib").sha256(_canonical_bytes(manifest)).hexdigest()
    )
    _write_json(build_dir / "release_manifest.json", manifest)
    build_dir.rename(output_dir)
    return {
        "release_dir": str(output_dir),
        "manifest": str(output_dir / "release_manifest.json"),
        "tables": {name: metadata["rows"] for name, metadata in table_metadata.items()},
        "slurm": slurm_report["counts"],
        "status": release_state,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the sealed Stage 1 A-D analytical release."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root (default: current directory).",
    )
    parser.add_argument(
        "--build-spec",
        type=Path,
        help="Versioned source binding for a non-historical release.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="New release directory; existing paths are never overwritten.",
    )
    parser.add_argument(
        "--slurm-missing-policy",
        choices=("error", "flag"),
        default="flag",
        help="Fail or explicitly flag historical sacct gaps.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    build_spec_path = None
    if args.build_spec is not None:
        build_spec_path = (
            args.build_spec.resolve()
            if args.build_spec.is_absolute()
            else (repo_root / args.build_spec).resolve()
        )
        build_spec = load_release_build_spec(build_spec_path)
    else:
        build_spec = historical_release_build_spec()
    output_argument = args.output or Path("result_analysis") / build_spec.release_name
    output = (
        output_argument.resolve()
        if output_argument.is_absolute()
        else (repo_root / output_argument).resolve()
    )
    result = build_release(
        repo_root=repo_root,
        output_dir=output,
        slurm_missing_policy=args.slurm_missing_policy,
        build_spec=build_spec,
        build_spec_path=build_spec_path,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
