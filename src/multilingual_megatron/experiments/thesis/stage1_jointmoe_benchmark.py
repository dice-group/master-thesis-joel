"""Prepare and summarize a profile-driven Stage-1 JointMoE benchmark campaign."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.experiments.thesis.stage1_benchmark import (
    METRICS_SCHEMA,
    BenchmarkProfile,
    _atomic_json,
    _load_json,
    _payload_sha256,
    _sha256_file,
    _verify_payload_hash,
    aggregate_scores,
    build_score_specs,
    freeze_requests,
)
from multilingual_megatron.experiments.thesis.stage1_benchmarking.campaign_profile import (
    BENCHMARK_ORDER,
    CampaignProfile,
    load_campaign_profile,
)
from multilingual_megatron.experiments.thesis.stage1_benchmarking.runtime_estimate import (
    write_runtime_estimate,
)
from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_lm_eval import (
    load_native_benchmark_score_spec,
)

PREPARATION_SCHEMA = "stage1_jointmoe_benchmark_preparation/v1"
REPORT_SCHEMA = "stage1_jointmoe_benchmark_report/v1"


def _pilot_profile(
    profile: CampaignProfile,
    request_set: str,
    models: Sequence[Mapping[str, Any]],
) -> BenchmarkProfile:
    if request_set not in {"english", "multilingual"}:
        raise ValueError(f"unknown request set: {request_set}")
    request_contract = profile.payload["request_sets"][request_set]
    sampling = request_contract["sampling"]
    benchmarks = request_contract["benchmarks"]
    request_pilot_id = request_contract["pilot_id"]

    checkpoints: list[dict[str, Any]] = []
    for model in models:
        experts = int(model["experts"])
        topology = profile.topology(model)
        _training_manifest, evaluation_spec, _run_id = profile.training_paths(model)
        checkpoints.append(
            {
                "id": model["id"],
                "active_parameters": int(model["active_parameters"]),
                "experts": experts,
                "languages": int(model["languages"]),
                "tokens_seen": int(model["tokens_seen"]),
                "evaluation_spec": str(evaluation_spec),
                "gpus": int(topology["nodes"]) * int(topology["gpus_per_node"]),
                "micro_batch_size": int(topology["micro_batch_size"]),
                "max_gpu_hours": float(topology["max_gpu_hours"]),
                "training_model_override_replacements": dict(
                    model["training_model_override_replacements"]
                ),
            }
        )
    payload = {
        "pilot_id": request_pilot_id,
        "request_manifest_pilot_id": request_pilot_id,
        "harness_commit": profile.payload["harness_commit"],
        "bridge_python": str(profile.bridge_python),
        "tokenizer": profile.payload["tokenizer"],
        "benchmarks": benchmarks,
        "checkpoints": checkpoints,
        "parity": profile.payload["parity"],
        "runtime": {"required_gpu_name_substring": "A40"},
    }
    return BenchmarkProfile(
        source_path=profile.source_path,
        source_sha256=profile.source_sha256,
        payload=payload,
        repo_root=profile.repo_root,
        harness_root=profile.harness_root,
        bridge_root=profile.bridge_root,
        output_root=profile.output_root,
        hf_home=profile.hf_home,
        seed=int(sampling["seed"]),
        examples_per_language=int(sampling["examples_per_language"]),
        shared_population=int(sampling["shared_population"]),
    )


def _format_override(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    if value is None:
        return "null"
    return str(value)


def _apply_a40_model_overrides(
    score_spec: dict[str, Any], replacements: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    overrides = list(score_spec["model_recipe"]["overrides"])
    receipt: dict[str, dict[str, Any]] = {}
    for field, value in replacements.items():
        prefix = f"model.{field}="
        indices = [index for index, item in enumerate(overrides) if item.startswith(prefix)]
        if len(indices) != 1:
            raise ValueError(f"expected one source override for {prefix}, got {len(indices)}")
        index = indices[0]
        old = overrides[index].split("=", 1)[1]
        new = _format_override(value)
        if old == new:
            raise ValueError(f"unnecessary A40 replacement for model.{field}")
        overrides[index] = prefix + new
        score_spec["model_recipe"]["expected_model"][field] = value
        receipt[field] = {
            "source_evaluation_value": old,
            "a40_evaluation_value": value,
        }
    score_spec["model_recipe"]["overrides"] = overrides
    return receipt


def prepare(profile_path: Path) -> Path:
    profile = load_campaign_profile(profile_path)
    profile.output_root.mkdir(parents=True, exist_ok=True)

    models_by_request_set = {
        request_set: [
            item
            for item in profile.payload["models"]
            if item["request_set"] == request_set
        ]
        for request_set in profile.payload["request_sets"]
    }
    request_manifests: dict[str, Path] = {}
    for request_set, models in models_by_request_set.items():
        if not models:
            continue
        request_manifests[request_set] = freeze_requests(
            _pilot_profile(profile, request_set, models),
            profile.request_manifest(request_set),
        )

    written_specs: list[Path] = []
    for request_set, models in models_by_request_set.items():
        if not models:
            continue
        pilot = _pilot_profile(profile, request_set, models)
        written_specs.extend(
            build_score_specs(
                pilot,
                request_manifests[request_set],
                profile.output_root / "specs" / request_set,
            )
        )

    prepared_models: list[dict[str, Any]] = []
    for model in profile.payload["models"]:
        model_id = str(model["id"])
        experts = int(model["experts"])
        request_set = profile.request_set_name(model_id)
        spec_path = profile.score_spec(model_id)
        if spec_path not in written_specs:
            raise RuntimeError(f"missing generated score spec for {model_id}")
        score_spec = copy.deepcopy(_load_json(spec_path, label=f"{model_id} score spec"))
        replacement_receipt = _apply_a40_model_overrides(
            score_spec, profile.topology(model)["a40_model_overrides"]
        )
        training_manifest, evaluation_spec, run_id = profile.training_paths(model)
        score_spec["source_training_manifest"] = {
            "path": str(training_manifest),
            "sha256": _sha256_file(training_manifest),
            "run_id": run_id,
        }
        score_spec["learning_rate_contract"] = {
            "name": "jointmoe_x1",
            "peak_lr": float(model["peak_lr"]),
            "formula": profile.payload["learning_rate_contract"]["formula"],
        }
        score_spec["request_set"] = request_set
        score_spec["model_recipe"]["a40_runtime_replacements"] = replacement_receipt
        score_spec.pop("spec_sha256", None)
        score_spec["spec_sha256"] = _payload_sha256(score_spec)
        _atomic_json(spec_path, score_spec)
        validated = load_native_benchmark_score_spec(spec_path)
        prepared_models.append(
            {
                "id": model_id,
                "ladder": str(model["ladder"]),
                "experts": experts,
                "languages": int(model["languages"]),
                "seed": int(model["seed"]),
                "trajectory_id": str(model["trajectory_id"]),
                "readout_id": str(model["readout_id"]),
                "source_cohort": str(model["source_cohort"]),
                "replication_role": str(model["replication_role"]),
                "timing_calibration": bool(model["timing_calibration"]),
                "request_set": request_set,
                "nominal_tokens": int(model["nominal_tokens"]),
                "training_manifest": {
                    "path": str(training_manifest),
                    "sha256": _sha256_file(training_manifest),
                },
                "evaluation_spec": {
                    "path": str(evaluation_spec),
                    "sha256": _sha256_file(evaluation_spec),
                },
                "evaluation_manifest": {
                    "path": str(model["evaluation_manifest"]),
                    "sha256": str(model["evaluation_manifest_sha256"]),
                },
                "score_spec": {
                    "path": str(spec_path),
                    "sha256": _sha256_file(spec_path),
                    "spec_sha256": score_spec["spec_sha256"],
                },
                "checkpoint": {
                    "path": str(validated.checkpoint_iteration_path),
                    "step": validated.checkpoint_step,
                    "tokens_seen": int(model["tokens_seen"]),
                },
                "active_parameters": int(model["active_parameters"]),
                "configured_total_parameters": int(model["configured_total_parameters"]),
                "peak_lr": float(model["peak_lr"]),
                "a40_topology": {
                    "nodes": int(profile.topology(model)["nodes"]),
                    "gpus_per_node": int(profile.topology(model)["gpus_per_node"]),
                    "world_size": validated.expected_world_size,
                    "micro_batch_size": int(profile.topology(model)["micro_batch_size"]),
                },
                "a40_runtime_replacements": replacement_receipt,
                "max_gpu_hours": validated.max_gpu_hours,
            }
        )

    request_receipts: dict[str, Any] = {}
    for request_set, manifest_path in request_manifests.items():
        manifest = _load_json(manifest_path, label=f"{request_set} request manifest")
        _verify_payload_hash(
            manifest, field="manifest_sha256", label=f"{request_set} request manifest"
        )
        request_receipts[request_set] = {
            "path": str(manifest_path),
            "sha256": _sha256_file(manifest_path),
            "manifest_sha256": manifest["manifest_sha256"],
            "requests": int(manifest["coverage"]["requests"]),
            "leaf_tasks": int(manifest["coverage"]["leaf_tasks"]),
            "languages": manifest["coverage"]["languages"],
        }

    receipt: dict[str, Any] = {
        "schema": PREPARATION_SCHEMA,
        "status": "validated_not_submitted",
        "campaign_id": profile.payload["campaign_id"],
        "profile": {"path": str(profile.source_path), "sha256": profile.source_sha256},
        "source_release": {
            "name": profile.payload["source"]["release_name"],
            "manifest": profile.payload["source"]["release_manifest"],
            "sha256": profile.payload["source"]["release_manifest_sha256"],
        },
        "source_artifacts": profile.payload["resolved_source_artifacts"],
        "selection": profile.payload["selection"],
        "learning_rate_contract": profile.payload["learning_rate_contract"],
        "request_sets": request_receipts,
        "models": prepared_models,
        "budget": profile.payload["budget"],
        "runtime_estimation": {
            **profile.payload["runtime_estimation"],
            "calibration_model_ids": list(profile.calibration_model_ids),
            "calibration_models": len(profile.calibration_model_ids),
            "remaining_models": len(profile.model_ids) - len(profile.calibration_model_ids),
        },
        "validity": profile.payload["validity"],
        "claim_boundary": profile.payload["claim_boundary"],
        "submitted": False,
    }
    receipt["receipt_sha256"] = _payload_sha256(receipt)
    receipt_path = profile.output_root / "preparation_receipt.json"
    _atomic_json(receipt_path, receipt)
    return receipt_path


def aggregate(profile_path: Path, model_id: str) -> Path:
    profile = load_campaign_profile(profile_path)
    model = profile.model(model_id)
    request_set = profile.request_set_name(model_id)
    pilot = _pilot_profile(profile, request_set, [model])
    return aggregate_scores(
        pilot,
        profile.request_manifest(request_set),
        profile.scores(model_id),
        profile.metrics_dir(model_id),
    )


def report(profile_path: Path) -> Path:
    profile = load_campaign_profile(profile_path)
    rows: list[dict[str, Any]] = []
    for model_id in profile.model_ids:
        metrics_path = profile.metrics_dir(model_id) / "metrics.json"
        metrics = _load_json(metrics_path, label=f"{model_id} metrics")
        if metrics.get("schema") != METRICS_SCHEMA or metrics.get("status") != "complete":
            raise ValueError(f"incomplete metrics for {model_id}")
        model = profile.model(model_id)
        rows.append(
            {
                "model_id": model_id,
                "ladder": str(model["ladder"]),
                "experts": int(model["experts"]),
                "languages": int(model["languages"]),
                "seed": int(model["seed"]),
                "trajectory_id": str(model["trajectory_id"]),
                "source_cohort": str(model["source_cohort"]),
                "replication_role": str(model["replication_role"]),
                "request_set": profile.request_set_name(model_id),
                "peak_lr": float(model["peak_lr"]),
                "metrics_path": str(metrics_path),
                "metrics_sha256": _sha256_file(metrics_path),
                "benchmarks": metrics["benchmarks"],
            }
        )
    payload: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "status": "complete",
        "campaign_id": profile.payload["campaign_id"],
        "profile": {"path": str(profile.source_path), "sha256": profile.source_sha256},
        "models": rows,
        "comparison_policy": {
            "within_k_across_e": (
                "compare only entries sharing the same frozen request manifest and "
                "independent training seed"
            ),
            "k1": (
                "English-only; do not compare its multilingual macro average to K>=12"
            ),
            "cross_k": (
                "report English and frozen common-language intersections before "
                "interpreting K scaling"
            ),
            "seed_scope": "seed-general inference is limited to the declared replicated B cohort",
        },
        "validity": profile.payload["validity"],
        "claim_boundary": profile.payload["claim_boundary"],
    }
    payload["report_sha256"] = _payload_sha256(payload)
    report_path = profile.output_root / "comparison_report.json"
    _atomic_json(report_path, payload)
    return report_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate")
    subparsers.add_parser("prepare")
    aggregate_parser = subparsers.add_parser("aggregate")
    aggregate_parser.add_argument("--model-id", required=True)
    subparsers.add_parser("estimate-runtime")
    subparsers.add_parser("report")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    profile_path = Path(args.profile)
    if args.command == "validate":
        output: Path = load_campaign_profile(profile_path).source_path
    elif args.command == "prepare":
        output = prepare(profile_path)
    elif args.command == "aggregate":
        output = aggregate(profile_path, args.model_id)
    elif args.command == "estimate-runtime":
        output = write_runtime_estimate(load_campaign_profile(profile_path))
    else:
        output = report(profile_path)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BENCHMARK_ORDER",
    "aggregate",
    "load_campaign_profile",
    "prepare",
    "report",
    "write_runtime_estimate",
]
