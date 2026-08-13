#!/usr/bin/env python3
"""Operate D-specific probes and promoted production with the sealed workflow."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.experiments.thesis import ab_v2_workflow as _base
from multilingual_megatron.experiments.thesis.d_v1_spec import validate_d_v1_spec


DEFAULT_SPEC = Path("configs/scaling_law/multilingual_moe_d_v1/study_spec.json")
DEFAULT_RUNTIME = Path(
    "configs/scaling_law/multilingual_moe_d_v1/workflow_runtime_probe_merlin_phase1.json"
)
DEFAULT_OUTPUT = Path("outputs/pipeline_runs/h100_d_v1_probe_merlin_phase1_20260723")
WORKFLOW_MODULE = "multilingual_megatron.experiments.thesis.d_v1_workflow"
D_LADDERS = ("D",)
D_MBS = {"D": {"1": 16, "4": 16, "16": 8, "32": 8}}
D_REQUIRED_SENTINELS = {
    ("early_correctness", "D", 1, 32),
    ("early_correctness", "D", 32, 32),
    ("mid_ramp", "D", 32, 64),
    ("plateau_memory_perf", "D", 4, 128),
    ("plateau_memory_perf", "D", 16, 128),
    ("plateau_memory_perf", "D", 32, 128),
    *{
        (f"long_gbs{global_batch_size}", "D", experts, global_batch_size)
        for experts in (1, 4, 16, 32)
        for global_batch_size in (32, 64, 128)
    },
}
D_LR_PROBES = (("D", 1, 1), ("D", 32, 200))
D_EP_RUNTIME_ENV = {
    "PROOF_BIND_LOCAL_RANK_CPUS": "socket",
    "PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS": "1",
}

_ORIGINAL_BUILD = _base.build_manifest
_ORIGINAL_VALIDATE = _base.validate_manifest
_ORIGINAL_ADD_JOB = _base._add_job
_ORIGINAL_JOB_ENV = _base._job_env
_ORIGINAL_TRAINING_OVERRIDES = _base._training_overrides
_ORIGINAL_PROFILE_PAYLOAD = _base._profile_payload
_ORIGINAL_EVALUATION_SPEC = _base.build_workflow_evaluation_spec
_ORIGINAL_VERIFY_THROUGHPUT = _base._verify_training_throughput_evidence
_PROMOTION_BUILD = False


def _replace_override(overrides: Sequence[str], value: str) -> list[str]:
    key = value.split("=", 1)[0]
    return [item for item in overrides if item.split("=", 1)[0] != key] + [value]


def _d_gpu_count(experts: int) -> int:
    if experts == 16:
        return 2
    if experts == 32:
        return 4
    return 1


def _d_add_job(
    jobs: list[dict[str, Any]],
    *,
    job_id: str,
    stage: str,
    action: str,
    resource: str,
    dependencies: Sequence[str] = (),
    array: str | None = None,
    arguments: Mapping[str, Any] | None = None,
    outputs: Sequence[Path | str] = (),
    gpu_tokens: int = 0,
) -> str:
    args = dict(arguments or {})
    if resource == "h100" and str(args.get("ladder", "")) == "D":
        gpu_count = _d_gpu_count(int(args.get("experts", 0) or 0))
        if gpu_count > 1:
            resource = f"h100_{gpu_count}"
    return _ORIGINAL_ADD_JOB(
        jobs,
        job_id=job_id,
        stage=stage,
        action=action,
        resource=resource,
        dependencies=dependencies,
        array=array,
        arguments=args,
        outputs=outputs,
        gpu_tokens=gpu_tokens,
    )


def _d_training_overrides(
    *,
    experts: int,
    peak_lr: float,
    model_seed: int,
    tokenizer_model: Path,
    dataset_random_seed: int | None = None,
) -> list[str]:
    overrides = _ORIGINAL_TRAINING_OVERRIDES(
        experts=experts,
        peak_lr=peak_lr,
        model_seed=model_seed,
        tokenizer_model=tokenizer_model,
        dataset_random_seed=dataset_random_seed,
    )
    overrides = _replace_override(overrides, "model.cuda_graph_impl=none")
    if experts in {16, 32}:
        ep = _d_gpu_count(experts)
        for value in (
            f"model.expert_model_parallel_size={ep}",
            "model.moe_token_dispatcher_type=alltoall",
            "model.overlap_moe_expert_parallel_comm=true",
            "model.delay_wgrad_compute=true",
            "optimizer.use_distributed_optimizer=true",
            "ddp.use_distributed_optimizer=true",
        ):
            overrides = _replace_override(overrides, value)
    if any("precision_aware" in item or "exp_avg_dtype" in item for item in overrides):
        raise _base.WorkflowError("D execution must retain ordinary FP32 AdamW moments")
    return overrides


def _d_job_env(
    manifest: Mapping[str, Any],
    job: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> dict[str, str]:
    env = _ORIGINAL_JOB_ENV(manifest, job, runtime)
    arguments = job.get("arguments", {})
    if (
        isinstance(arguments, Mapping)
        and str(arguments.get("ladder", "")) == "D"
        and int(arguments.get("experts", 0) or 0) in {16, 32}
    ):
        env.update(D_EP_RUNTIME_ENV)
    return env


def _d_profile_payload(**kwargs: Any) -> tuple[dict[str, Any], str]:
    config, run_id = _ORIGINAL_PROFILE_PAYLOAD(**kwargs)
    runtime = kwargs["runtime"]
    profile = config["profiles"][_base._workflow_profile_name(runtime)]
    training = profile["training"]
    experts = int(kwargs["experts"])
    nproc = _d_gpu_count(experts)
    training["nproc_per_node"] = nproc
    if nproc > 1:
        profile["runtime"]["env"].update(D_EP_RUNTIME_ENV)
    return config, run_id


def _d_evaluation_spec(**kwargs: Any) -> dict[str, Any]:
    spec = _ORIGINAL_EVALUATION_SPEC(**kwargs)
    experts = int(kwargs["arguments"]["experts"])
    if experts in {16, 32}:
        spec["model_recipe"]["expected_model"].update(
            {
                "expert_model_parallel_size": _d_gpu_count(experts),
                "moe_token_dispatcher_type": "alltoall",
            }
        )
    return spec


def _d_run_validation_job(
    manifest: Mapping[str, Any],
    job: Mapping[str, Any],
    paths: _base.Paths,
    runtime: Mapping[str, Any],
) -> None:
    args = dict(job["arguments"])
    training_result = _base._load_object(
        paths.jobs / str(args["training_job_id"]) / "result.json"
    )
    job_root = paths.jobs / str(job["job_id"])
    job_root.mkdir(parents=True, exist_ok=True)
    spec = _d_evaluation_spec(
        run_id=str(job["job_id"]),
        arguments=args,
        training_result=training_result,
        paths=paths,
        runtime=runtime,
        output_dir=job_root,
    )
    spec_path = job_root / "evaluation_spec.json"
    _base._atomic_json(spec_path, spec)
    _base._run(
        [
            "python",
            "-m",
            (
                "multilingual_megatron.pipeline.backends.megatron_bridge."
                "run_megatron_bridge_per_language_validation"
            ),
            "--bridge-root",
            str(_base._abs("external/Megatron-Bridge")),
            "--spec",
            str(spec_path),
            "--python-executable",
            str(runtime["bridge_python_executable"]),
            "--nproc-per-node",
            str(_d_gpu_count(int(args["experts"]))),
            "--preflight-cuda",
        ]
    )


def _parent_inputs(path: Path) -> list[Path]:
    inputs: list[Path] = []
    current = path.resolve()
    while True:
        raw = json.loads(current.read_text(encoding="utf-8"))
        inherited = raw.get("inherits")
        if inherited is None:
            return inputs
        if not isinstance(inherited, str) or not inherited.strip():
            raise _base.WorkflowError(f"invalid inherited runtime path in {current}")
        parent = Path(inherited)
        current = parent.resolve() if parent.is_absolute() else (current.parent / parent).resolve()
        if current in inputs:
            raise _base.WorkflowError("runtime inheritance cycle")
        inputs.append(current)


def _apply_production_waves(
    manifest: dict[str, Any], runtime: Mapping[str, Any]
) -> None:
    """Serialize D around two hash-gated storage-safe production waves."""

    jobs = manifest["jobs"]
    by_id = {str(row["job_id"]): row for row in jobs}
    wave_cells = {
        "d1": {
            (experts, k)
            for experts in (1, 4, 16)
            for k in (1, 12, 50, 200)
        }
        | {(32, 1)},
        "d2": {(32, 12), (32, 50), (32, 200)},
    }
    prior_prune: str | None = None
    wave_records: list[dict[str, Any]] = []
    for wave_name, cells in wave_cells.items():
        trunks = [
            row
            for row in jobs
            if str(row["job_id"]).startswith("prod_trunk_d_")
            and (int(row["arguments"]["experts"]), int(row["arguments"]["K"]))
            in cells
        ]
        if prior_prune is not None:
            for trunk in trunks:
                trunk["dependencies"] = [prior_prune]
        branches = [
            row
            for row in jobs
            if str(row["job_id"]).startswith("prod_branch_d_")
            and (int(row["arguments"]["experts"]), int(row["arguments"]["K"]))
            in cells
        ]
        evaluations = [
            row
            for row in jobs
            if str(row["job_id"]).startswith("prod_eval_d_")
            and (int(row["arguments"]["experts"]), int(row["arguments"]["K"]))
            in cells
        ]
        retained = [
            str(row["job_id"])
            for row in branches
            if int(row["arguments"]["D"]) == 32_000_000_000
        ]
        prune_sources = [str(row["job_id"]) for row in trunks] + [
            str(row["job_id"])
            for row in branches
            if str(row["job_id"]) not in retained
        ]
        summary_id = f"wave_summary_{wave_name}"
        summary_output = (
            Path(str(manifest["output_root"]))
            / "control"
            / "waves"
            / f"{wave_name}_summary.json"
        )
        _ORIGINAL_ADD_JOB(
            jobs,
            job_id=summary_id,
            stage="summary",
            action="final_summary",
            resource="cpu",
            dependencies=tuple(str(row["job_id"]) for row in evaluations),
            arguments={"evaluation_jobs": [str(row["job_id"]) for row in evaluations]},
            outputs=(summary_output,),
        )
        prune_id = f"retention_prune_{wave_name}"
        _ORIGINAL_ADD_JOB(
            jobs,
            job_id=prune_id,
            stage="retention",
            action="checkpoint_prune",
            resource="cpu",
            dependencies=(summary_id,),
            arguments={
                "source_jobs": prune_sources,
                "retained_jobs": retained,
                "evidence_jobs": [
                    summary_id,
                    *[str(row["job_id"]) for row in evaluations],
                ],
                "retention_scope": (
                    f"D {wave_name}: retain only the largest-D branch for each cell "
                    "before releasing the next storage wave"
                ),
            },
            outputs=(
                Path(str(manifest["output_root"]))
                / "control"
                / "prune"
                / f"{prune_id}.json",
            ),
        )
        prior_prune = prune_id
        wave_records.append(
            {
                "wave": wave_name,
                "cells": [
                    {"experts": experts, "K": k}
                    for experts, k in sorted(cells)
                ],
                "trunks": [str(row["job_id"]) for row in trunks],
                "branches": [str(row["job_id"]) for row in branches],
                "evaluations": [str(row["job_id"]) for row in evaluations],
                "summary": summary_id,
                "prune": prune_id,
                "retained_jobs": retained,
            }
        )

    final_prune = by_id["retention_prune_production_after_summary"]
    final_prune["dependencies"] = ["final_summary", str(prior_prune)]
    manifest["production_waves"] = wave_records

    storage = dict(manifest["storage_estimate"])
    per_checkpoint = {
        int(key.split("E", 1)[1]): int(value)
        for key, value in storage["per_checkpoint_bytes"].items()
    }
    checkpoint_counts = {
        int(key.split("E", 1)[1]): int(value["total"])
        for key, value in storage["production_checkpoint_counts_per_cell"].items()
    }
    retained_bytes = 0
    wave_storage: list[dict[str, Any]] = []
    for wave_name, cells in wave_cells.items():
        active_bytes = sum(
            checkpoint_counts[experts] * per_checkpoint[experts]
            for experts, _k in cells
        )
        peak_bytes = retained_bytes + active_bytes
        retained_after = retained_bytes + sum(
            per_checkpoint[experts] for experts, _k in cells
        )
        wave_storage.append(
            {
                "wave": wave_name,
                "retained_before_bytes": retained_bytes,
                "active_checkpoint_bytes": active_bytes,
                "checkpoint_peak_bytes": peak_bytes,
                "retained_after_bytes": retained_after,
            }
        )
        retained_bytes = retained_after
    production_peak = max(row["checkpoint_peak_bytes"] for row in wave_storage)
    checkpoint_peak = max(
        int(storage["phase_checkpoint_peak_bytes"]["sentinel"]),
        int(storage["phase_checkpoint_peak_bytes"]["lr_verification"]),
        production_peak,
    )
    storage["schema_version"] = 2
    storage["method"] = "two_wave_full_state_peak_with_hash_gated_pruning"
    storage["production_waves"] = wave_storage
    storage["phase_checkpoint_peak_bytes"] = {
        **storage["phase_checkpoint_peak_bytes"],
        "production": production_peak,
    }
    storage["checkpoint_peak_bytes"] = checkpoint_peak
    storage["required_available_bytes_at_preflight"] = (
        checkpoint_peak
        + int(storage["retained_data_and_other_artifacts_reserve_bytes"])
        + int(storage["required_post_allocation_free_headroom_bytes"])
    )
    manifest["storage_estimate"] = storage

    manifest["stage_counts"] = dict(
        sorted(Counter(str(row["stage"]) for row in jobs).items())
    )
    phase_jobs = {phase: [] for phase in _base.SUBMISSION_PHASES}
    phase_slots = {phase: 0 for phase in _base.SUBMISSION_PHASES}
    for row in jobs:
        phase = _base._submission_phase(row)
        phase_jobs[phase].append(str(row["job_id"]))
        phase_slots[phase] += _base._submit_slot_count(row)
    manifest["staged_submission"]["phase_jobs"] = phase_jobs
    manifest["staged_submission"]["phase_submit_slots"] = phase_slots
    _base._validate_dag(jobs)


def _reuse_promoted_preproduction_evidence(
    manifest: dict[str, Any], runtime: Mapping[str, Any]
) -> None:
    """Avoid rerunning probe phases already sealed by D runtime promotion.

    A production runtime is created only after the D-specific readiness and
    promotion receipts have verified the sentinel and fixed-LR implementation
    gates.  Production still performs its own storage, data-reuse, and Megatron
    reader preflight, but a second copy of the GPU probe phases would add no new
    evidence and unnecessarily delay the reservation-critical trunks.
    """

    jobs = list(manifest["jobs"])
    removed = {
        str(row["job_id"])
        for row in jobs
        if _base._submission_phase(row) in {"sentinel", "lr_verification"}
    }
    retained: list[dict[str, Any]] = []
    for original in jobs:
        job = dict(original)
        job_id = str(job["job_id"])
        if job_id in removed:
            continue
        removed_dependencies = removed.intersection(
            str(dependency) for dependency in job.get("dependencies", [])
        )
        if removed_dependencies:
            if (
                job_id.startswith("prod_trunk_")
                and removed_dependencies == {"fixed_lr_schedule_gate"}
            ):
                job["dependencies"] = ["data_megatron_reader_smoke"]
            else:
                raise _base.WorkflowError(
                    f"{job_id} unexpectedly depends on promoted probe jobs: "
                    + ", ".join(sorted(removed_dependencies))
                )
        retained.append(job)

    manifest["jobs"] = retained
    manifest["promoted_preproduction_evidence"] = {
        "contract": (
            "D-specific hash-bound runtime promotion replaces duplicate sentinel "
            "and fixed-LR implementation probes; production-local storage and data "
            "reader preflights remain mandatory"
        ),
        "promotion_receipt_path": str(
            Path(str(runtime["production_promotion_receipt_path"])).resolve()
        ),
        "reused_phases": ["sentinel", "lr_verification"],
        "removed_job_ids": sorted(removed),
        "production_entry_gate": "data_megatron_reader_smoke",
    }
    manifest["stage_counts"] = dict(
        sorted(Counter(str(row["stage"]) for row in retained).items())
    )
    manifest["role_counts"] = {
        "fixed_lr_schedule_probes": 0,
        "production_trunks": sum(
            str(row["job_id"]).startswith("prod_trunk_") for row in retained
        ),
        "production_branches": sum(
            str(row["job_id"]).startswith("prod_branch_") for row in retained
        ),
        "production_evaluations": sum(
            str(row["job_id"]).startswith("prod_eval_") for row in retained
        ),
    }
    phase_jobs = {phase: [] for phase in _base.SUBMISSION_PHASES}
    phase_slots = {phase: 0 for phase in _base.SUBMISSION_PHASES}
    for row in retained:
        phase = _base._submission_phase(row)
        phase_jobs[phase].append(str(row["job_id"]))
        phase_slots[phase] += _base._submit_slot_count(row)
    manifest["staged_submission"]["phase_jobs"] = phase_jobs
    manifest["staged_submission"]["phase_submit_slots"] = phase_slots

    paths = _base._paths_for_manifest(manifest)
    estimate = _base._gpu_estimate(retained, runtime, paths)
    manifest["gpu_hour_estimate"] = estimate
    manifest["walltime_contract"] = _base._apply_conservative_job_time_limits(
        retained, runtime, estimate
    )
    manifest["storage_estimate"] = _base._storage_estimate(retained, runtime)
    _base._validate_dag(retained)


def build_manifest(*, spec_path: Path, runtime_path: Path, output_root: Path) -> dict[str, Any]:
    runtime = _base._load_object(runtime_path)
    if runtime.get("probe_only_unmeasured") is not True and not _PROMOTION_BUILD:
        from multilingual_megatron.experiments.thesis.d_v1_readiness import (
            validate_runtime_promotion,
        )

        receipt_path = Path(str(runtime.get("production_promotion_receipt_path", "")))
        validate_runtime_promotion(
            runtime_path=runtime_path.resolve(), receipt_path=receipt_path.resolve()
        )
    if runtime.get("probe_only_unmeasured") is True:
        _base._verify_training_throughput_evidence = lambda _runtime: None
    try:
        manifest = _ORIGINAL_BUILD(
            spec_path=spec_path,
            runtime_path=runtime_path,
            output_root=output_root,
        )
    finally:
        _base._verify_training_throughput_evidence = _ORIGINAL_VERIFY_THROUGHPUT
    if runtime.get("probe_only_unmeasured") is True:
        jobs = [
            row
            for row in manifest["jobs"]
            if _base._submission_phase(row) != "production"
        ]
        manifest["jobs"] = jobs
        manifest["stage_counts"] = dict(
            sorted(Counter(str(row["stage"]) for row in jobs).items())
        )
        manifest["role_counts"] = {
            "fixed_lr_schedule_probes": sum(
                row["action"] == "fixed_lr_schedule_probe" for row in jobs
            ),
            "production_trunks": 0,
            "production_branches": 0,
            "production_evaluations": 0,
        }
        phase_jobs = {phase: [] for phase in _base.SUBMISSION_PHASES}
        phase_slots = {phase: 0 for phase in _base.SUBMISSION_PHASES}
        for row in jobs:
            phase = _base._submission_phase(row)
            phase_jobs[phase].append(str(row["job_id"]))
            phase_slots[phase] += _base._submit_slot_count(row)
        manifest["staged_submission"]["phase_jobs"] = phase_jobs
        manifest["staged_submission"]["phase_submit_slots"] = phase_slots
        paths = _base._paths_for_manifest(manifest)
        estimate = _base._gpu_estimate(jobs, runtime, paths)
        manifest["gpu_hour_estimate"] = estimate
        manifest["walltime_contract"] = _base._apply_conservative_job_time_limits(
            jobs, runtime, estimate
        )
        manifest["storage_estimate"] = _base._storage_estimate(jobs, runtime)
    else:
        _reuse_promoted_preproduction_evidence(manifest, runtime)
        _apply_production_waves(manifest, runtime)
    manifest["workflow_module"] = WORKFLOW_MODULE
    contract = dict(manifest["resolved_training_profile_contract"])
    contract.update(
        {
            "source": "configs/scaling_law/multilingual_moe_d_v1/study_spec.json",
            "cuda_graph_impl": "none",
            "d_execution": "E1/E4 EP1; E16 EP2; E32 EP4; all multi-rank paths use all-to-all",
            "optimizer_moments": "ordinary FP32 AdamW defaults",
            "probe_only_unmeasured": bool(runtime.get("probe_only_unmeasured")),
        }
    )
    manifest["resolved_training_profile_contract"] = contract
    fixed = dict(manifest["fixed_input_sha256"])
    for path in (
        Path(__file__),
        Path(__file__).with_name("d_v1_spec.py"),
        Path(__file__).with_name("d_v1_readiness.py"),
        *_parent_inputs(runtime_path),
    ):
        fixed[_base._rel_or_abs(path)] = _base._file_sha256(path)
    if runtime.get("probe_only_unmeasured") is not True:
        promotion = Path(str(runtime["production_promotion_receipt_path"]))
        fixed[_base._rel_or_abs(promotion)] = _base._file_sha256(promotion)
        evidence = runtime.get("performance_budget", {}).get(
            "training_throughput_evidence", {}
        )
        for descriptor in evidence.values():
            if isinstance(descriptor, Mapping) and descriptor.get("report"):
                report = Path(str(descriptor["report"]))
                fixed[_base._rel_or_abs(report)] = _base._file_sha256(report)
    manifest["fixed_input_sha256"] = dict(sorted(fixed.items()))
    manifest["production_generation_enabled"] = not bool(runtime.get("probe_only_unmeasured"))
    manifest["manifest_sha256"] = _base._payload_sha256(
        _base._manifest_without_hash(manifest)
    )
    return manifest


def validate_manifest(
    payload: Mapping[str, Any], *, verify_inputs: bool = True
) -> dict[str, Any]:
    if payload.get("study_id") != "multilingual_moe_d_v1":
        raise _base.WorkflowError("D workflow manifest has the wrong study_id")
    if payload.get("workflow_module") != WORKFLOW_MODULE:
        raise _base.WorkflowError("D workflow manifest must launch the D worker module")
    validate_d_v1_spec(repo_root=_base.REPO_ROOT, spec_path=Path(str(payload["spec_path"])))
    result = _ORIGINAL_VALIDATE(payload, verify_inputs=verify_inputs)
    runtime = _base._load_object(Path(str(payload["runtime_path"])))
    expected_dp = {"D": {"1": 1, "4": 1, "16": 2, "32": 4}}
    if runtime.get("training", {}).get("data_parallel_size_by_ladder_and_experts") != expected_dp:
        raise _base.WorkflowError("D must freeze DP=1/1/2/4 for E1/E4/E16/E32")
    if bool(runtime.get("probe_only_unmeasured")) == bool(
        payload.get("production_generation_enabled")
    ):
        raise _base.WorkflowError("D probe/production enablement binding is inconsistent")
    return result


def _activate() -> None:
    _base.DEFAULT_SPEC = DEFAULT_SPEC
    _base.DEFAULT_RUNTIME = DEFAULT_RUNTIME
    _base.DEFAULT_OUTPUT = DEFAULT_OUTPUT
    _base.LADDERS = D_LADDERS
    _base.EXPECTED_MICRO_BATCH_SIZE = D_MBS
    _base.REQUIRED_SENTINEL_PROBES = D_REQUIRED_SENTINELS
    _base.FIXED_LR_SCHEDULE_PROBE_CELLS = D_LR_PROBES
    _base.REQUIRED_TRAINING_ENV_KEYS = set(_base.REQUIRED_TRAINING_ENV_KEYS) | {
        "NCCL_GRAPH_REGISTER"
    }
    _base.validate_ab_v2_spec = validate_d_v1_spec
    _base._add_job = _d_add_job
    _base._job_env = _d_job_env
    _base._training_overrides = _d_training_overrides
    _base._profile_payload = _d_profile_payload
    _base._evaluation_model_overrides = lambda *, experts, model_seed, tokenizer_model: [
        override
        for override in _d_training_overrides(
            experts=experts,
            peak_lr=_base.FIXED_PEAK_LEARNING_RATE,
            model_seed=model_seed,
            tokenizer_model=tokenizer_model,
        )
        if override.startswith("model.") or override.startswith("mixed_precision=")
    ]
    _base.build_workflow_evaluation_spec = _d_evaluation_spec
    _base._run_validation_job = _d_run_validation_job
    _base.build_manifest = build_manifest
    _base.validate_manifest = validate_manifest


_activate()


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(argv if argv is not None else sys.argv[1:])
    if arguments and arguments[0] == "submit" and "--through-stage" in arguments:
        stage = arguments[arguments.index("--through-stage") + 1]
        manifest_path = Path(arguments[arguments.index("--manifest") + 1])
        manifest = _base._load_object(_base._abs(manifest_path))
        if stage == "production" and manifest.get("production_generation_enabled") is not True:
            print(
                "[ERROR] D production is blocked until D-specific probe evidence is promoted",
                file=sys.stderr,
            )
            return 2
    return _base.main(arguments)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_manifest", "main", "validate_manifest"]
