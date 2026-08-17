"""Plan, execute, and collect the isolated Stage-1 LR/seed campaign.

Each Slurm-array element owns one complete trajectory: a stable WSD trunk, its
cooldown branch, and the existing per-language validation.  The implementation
reuses the proven A/B-v2 training profiles without changing that frozen study.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.experiments.thesis.ab_v2.common import (
    Paths,
    WorkflowError,
    _abs,
    _atomic_json,
    _file_sha256,
    _load_object,
    _payload_sha256,
    _run,
)
from multilingual_megatron.experiments.thesis.ab_v2.estimates import (
    _canonical_batch_ramp_policy,
    _training_data_parallel_size,
)
from multilingual_megatron.experiments.thesis.ab_v2.gate_evaluation import (
    _cohort_metric_from_eval,
    _metric_from_eval,
    _validate_full_evaluation_artifacts,
)
from multilingual_megatron.experiments.thesis.ab_v2.training import (
    _branch_parent_for_horizon,
    _execute_training_role,
    build_workflow_evaluation_spec,
)
from multilingual_megatron.experiments.thesis.stage1_lr_seed.a100_tp2 import (
    accelerator_multiplier,
    execution_scope,
    nnodes,
    nproc_per_node,
    topology_for_runtime,
    validation_runtime_overrides,
)
from multilingual_megatron.pipeline.stages.training.batch_policy import (
    build_joint_moe_full_state_wsd_v2_plan,
)


SCHEMA = "stage1_lr_seed_campaign/v1"
DEFAULT_SPEC = Path("configs/scaling_law/stage1_lr_seed_v1/study_spec.json")
PHASES = ("screen", "full_horizon", "seed_confirmation")


def joint_moe_peak_lr(*, n_act_nonembed: int, experts: int, formula: Mapping[str, Any]) -> float:
    """Evaluate the frozen Joint-MoE natural-log LR prescription."""

    if n_act_nonembed <= 0 or experts <= 0:
        raise WorkflowError("Joint-MoE LR inputs must be positive")
    return math.exp(
        float(formula["intercept"])
        + float(formula["n_act_nonembed_exponent"]) * math.log(n_act_nonembed)
        + float(formula["expert_exponent"]) * math.log(experts)
    )


def _validate_spec(spec: Mapping[str, Any]) -> None:
    expected_axes = {"experts": [1, 16, 32], "language_counts": [1, 12, 200]}
    if spec.get("schema") != SCHEMA or int(spec.get("schema_version", 0)) != 1:
        raise WorkflowError(f"spec must use {SCHEMA}")
    if spec.get("architecture", {}).get("ladder") != "B":
        raise WorkflowError("LR campaign is frozen to architecture ladder B")
    if int(spec["architecture"].get("n_act", 0)) != 190_316_544:
        raise WorkflowError("architecture B full N_act drifted")
    if int(spec["architecture"].get("n_act_nonembed", 0)) != 92_012_544:
        raise WorkflowError("Joint-MoE formula must use B non-embedding N_act=92,012,544")
    if spec.get("axes") != expected_axes:
        raise WorkflowError(f"campaign axes must be exactly {expected_axes}")
    if int(spec["horizons_tokens"].get("screen", 0)) != 2_000_000_000:
        raise WorkflowError("screen horizon must remain 2B tokens")
    if int(spec["horizons_tokens"].get("full_horizon", 0)) != 16_000_000_000:
        raise WorkflowError("full horizon must remain 16B tokens")
    factors = [float(value) for value in spec["learning_rate_search"]["joint_moe_factors"]]
    if factors != [0.25, 0.5, 1.0, 2.0, 4.0]:
        raise WorkflowError("Joint-MoE factors must match Bjorck et al.: 0.25,0.5,1,2,4")
    if not math.isclose(
        float(spec["learning_rate_search"]["historical_fixed_control"]),
        2e-4,
        rel_tol=0.0,
        abs_tol=0.0,
    ):
        raise WorkflowError("historical fixed control must remain exactly 2e-4")
    if int(spec["seeds"].get("development", 0)) in {
        int(value) for value in spec["seeds"].get("confirmation", [])
    }:
        raise WorkflowError("confirmation seeds must be isolated from the development seed")
    if len(set(int(value) for value in spec["seeds"].get("confirmation", []))) != 3:
        raise WorkflowError("exactly three distinct fresh confirmation seeds are required")


def _validate_runtime(runtime: Mapping[str, Any]) -> str:
    """Require target-A100 evidence before a runnable manifest can be emitted."""

    topology = topology_for_runtime(runtime)
    campaign = runtime.get("lr_seed_campaign")
    if not isinstance(campaign, Mapping):
        raise WorkflowError("runtime lacks lr_seed_campaign A100 readiness contract")
    if str(campaign.get("hardware_class", "")).upper() != "A100":
        raise WorkflowError("runtime hardware_class must be A100")
    if int(campaign.get("gpu_memory_gb", 0)) not in {40, 80}:
        raise WorkflowError("runtime must record whether target A100s have 40 or 80 GB")
    if campaign.get("preflight_status") != "complete":
        raise WorkflowError("A100 preflight_status must be complete before planning")
    evidence = str(campaign.get("throughput_evidence", "")).strip()
    if not evidence or "REPLACE" in evidence.upper():
        raise WorkflowError("runtime must cite measured target-A100 throughput evidence")
    resource_key = str(campaign.get("resource", "")).strip()
    resources = runtime.get("resources")
    if not resource_key or not isinstance(resources, Mapping) or resource_key not in resources:
        raise WorkflowError("runtime lr_seed_campaign.resource is missing")
    resource = resources[resource_key]
    if not isinstance(resource, Mapping):
        raise WorkflowError("A100 resource profile must be an object")
    if "REPLACE" in json.dumps(resource, sort_keys=True).upper():
        raise WorkflowError("A100 resource profile still contains REPLACE placeholders")
    if topology is not None:
        if resource.get("gres") != "gpu:a100:4":
            raise WorkflowError("TP=4 campaign runtime must request exactly four A100s")
        if nproc_per_node(runtime) != 4 or nnodes(runtime) != 2 or accelerator_multiplier(runtime) != 8:
            raise WorkflowError("TP=4 x EP=2 campaign topology must use four ranks per node across two A100 nodes")
    bridge_python = str(runtime.get("bridge_python_executable", "")).strip()
    if not bridge_python or "REPLACE" in bridge_python.upper():
        raise WorkflowError("bridge_python_executable is not configured for the A100 cluster")
    expected_cells = {
        (gbs, experts) for gbs in (32, 64, 128) for experts in (1, 16, 32)
    }
    measured_cells = {
        (int(row["global_batch_size"]), int(row["experts"]))
        for row in campaign.get("measured_throughput_cells", [])
        if isinstance(row, Mapping)
    }
    validation_experts = sorted(
        int(value) for value in campaign.get("validated_evaluation_experts", [])
    )
    if validation_experts != [1, 16, 32]:
        raise WorkflowError("A100 validation smoke must cover E={1,16,32}")
    if measured_cells != expected_cells:
        raise WorkflowError("A100 preflight must cover E={1,16,32} at GBS={32,64,128}")
    matrix = runtime.get("training_throughput_tokens_per_second_by_global_batch_size")
    if not isinstance(matrix, Mapping):
        raise WorkflowError("runtime lacks A100 throughput matrix")
    for gbs, experts in expected_cells:
        try:
            rate = float(matrix[str(gbs)]["B"][str(experts)])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError(
                f"missing A100 throughput for B/E{experts}/GBS{gbs}"
            ) from exc
        if not math.isfinite(rate) or rate <= 0.0:
            raise WorkflowError(f"invalid A100 throughput for B/E{experts}/GBS{gbs}")
    return resource_key


def _policy_table(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    search = spec["learning_rate_search"]
    policies = [
        {
            "policy_id": f"jointmoe_x{int(round(float(factor) * 100)):03d}",
            "kind": "joint_moe_multiplier",
            "factor": float(factor),
        }
        for factor in search["joint_moe_factors"]
    ]
    policies.append(
        {
            "policy_id": "historical_fixed_2e-4",
            "kind": "historical_fixed",
            "peak_lr": float(search["historical_fixed_control"]),
        }
    )
    return policies


def _selected_policies(
    spec: Mapping[str, Any], *, phase: str, requested: Sequence[str] | None
) -> list[dict[str, Any]]:
    policies = _policy_table(spec)
    by_id = {str(row["policy_id"]): row for row in policies}
    if phase == "screen":
        if requested:
            raise WorkflowError("screen phase always evaluates all six frozen policies")
        return policies
    selected = [str(value) for value in (requested or []) if str(value)]
    unknown = sorted(set(selected) - set(by_id))
    if unknown:
        raise WorkflowError(f"unknown LR policies: {unknown}")
    if len(selected) != len(set(selected)):
        raise WorkflowError("selected LR policies must be unique")
    if phase == "full_horizon":
        if len(selected) != 3:
            raise WorkflowError("full_horizon requires exactly three predeclared policies")
        if "jointmoe_x100" not in selected:
            raise WorkflowError("full_horizon must retain exact Joint-MoE as an external anchor")
    elif phase == "seed_confirmation" and len(selected) != 1:
        raise WorkflowError("seed_confirmation requires exactly one frozen winning policy")
    return [by_id[value] for value in selected]


def _phase_seeds(spec: Mapping[str, Any], phase: str) -> list[int]:
    if phase == "seed_confirmation":
        return [int(value) for value in spec["seeds"]["confirmation"]]
    return [int(spec["seeds"]["development"])]


def _phase_horizon(spec: Mapping[str, Any], phase: str) -> int:
    return int(
        spec["horizons_tokens"]["screen" if phase == "screen" else "full_horizon"]
    )


def _peak_lr(spec: Mapping[str, Any], policy: Mapping[str, Any], experts: int) -> tuple[float, float | None]:
    if policy["kind"] == "historical_fixed":
        return float(policy["peak_lr"]), None
    base = joint_moe_peak_lr(
        n_act_nonembed=int(spec["architecture"]["n_act_nonembed"]),
        experts=experts,
        formula=spec["learning_rate_search"]["joint_moe_formula"],
    )
    return base * float(policy["factor"]), base


def _training_hours(
    runtime: Mapping[str, Any], *, experts: int, horizon: int
) -> float:
    dp = _training_data_parallel_size(runtime, ladder="B", experts=experts)
    policy = _canonical_batch_ramp_policy(horizons=[horizon], data_parallel_size=dp)
    plan = build_joint_moe_full_state_wsd_v2_plan(
        policy=policy,
        plateau_micro_batch_size=int(runtime["training"]["micro_batch_size"]["B"][str(experts)]),
        data_parallel_size=dp,
    )
    branch = next(row for row in plan["branches"] if int(row["target_tokens"]) == horizon)
    segments = [*plan["trunk"]["segments"], *branch["segments"]]
    matrix = runtime["training_throughput_tokens_per_second_by_global_batch_size"]
    seconds = 0.0
    for segment in segments:
        gbs = str(int(segment["global_batch_size"]))
        tokens = int(segment["actual_end_tokens"]) - int(segment["actual_start_tokens"])
        seconds += tokens / float(matrix[gbs]["B"][str(experts)])
    overhead = runtime.get("performance_budget", {})
    seconds += 2.0 * float(overhead.get("training_noncheckpoint_overhead_seconds_per_job", 0.0))
    seconds += len(segments) * float(overhead.get("checkpoint_overhead_seconds", {}).get("B", 0.0))
    return seconds / 3600.0


def _validation_language_count(k: int) -> int:
    """Return the frozen endpoint-validation coverage for one trajectory."""

    if k == 1:
        return 200
    if k in {12, 200}:
        return k
    raise WorkflowError(f"unsupported Stage-1 language tier K={k}")


def _validation_hours(runtime: Mapping[str, Any], *, experts: int, k: int) -> float:
    """Estimate endpoint validation from target-cluster receipts."""

    _ = experts  # The runtime timing budget is ladder-owned.
    budget = runtime.get("performance_budget", {})
    if not isinstance(budget, Mapping):
        raise WorkflowError("runtime performance_budget must be an object")
    setup = float(budget.get("evaluation_setup_seconds", {}).get("B", 0.0))
    residual = float(budget.get("evaluation_residual_seconds_per_language", {}).get("B", 0.0))
    if not all(math.isfinite(value) and value >= 0.0 for value in (setup, residual)):
        raise WorkflowError("A100 validation timing budget must be finite and non-negative")
    return (setup + _validation_language_count(k) * residual) / 3600.0


def _verify_data_root(data_root: Path) -> dict[str, str]:
    required = [
        "corpus/tokenizer/sp_unigram_64k/tokenizer.model",
        "corpus/tokenized/validation_megatron_data_manifest.json",
        "corpus/release_32b/corpus_manifest.json",
        *[
            f"corpus/tokenized/tiers/K{k}/megatron_data_manifest.json"
            for k in (1, 12, 200)
        ],
    ]
    hashes: dict[str, str] = {}
    for relative in required:
        path = data_root / relative
        if not path.is_file():
            raise WorkflowError(f"sealed Stage-1 data artifact is missing: {path}")
        hashes[relative] = _file_sha256(path)
    return hashes


def build_campaign_manifest(
    *,
    spec_path: Path,
    runtime_path: Path,
    output_root: Path,
    data_root: Path,
    phase: str,
    selected_policy_ids: Sequence[str] | None = None,
    verify_data: bool = True,
) -> dict[str, Any]:
    """Build a deterministic, reviewable task manifest without submitting it."""

    if phase not in PHASES:
        raise WorkflowError(f"phase must be one of {PHASES}")
    spec_path = spec_path.resolve()
    runtime_path = runtime_path.resolve()
    output_root = output_root.resolve()
    data_root = data_root.resolve()
    if output_root == data_root or output_root.is_relative_to(data_root):
        raise WorkflowError("campaign output_root must be outside the immutable data_root")
    spec = _load_object(spec_path)
    runtime = _load_object(runtime_path)
    _validate_spec(spec)
    resource_key = _validate_runtime(runtime)
    topology = topology_for_runtime(runtime)
    allocated_gpus = accelerator_multiplier(runtime)
    policies = _selected_policies(spec, phase=phase, requested=selected_policy_ids)
    seeds = _phase_seeds(spec, phase)
    horizon = _phase_horizon(spec, phase)
    data_hashes = _verify_data_root(data_root) if verify_data else {}
    hours_by_expert = {
        experts: _training_hours(runtime, experts=experts, horizon=horizon)
        * allocated_gpus
        for experts in spec["axes"]["experts"]
    }
    validation_hours_by_expert_and_k = {
        (int(experts), int(k)): _validation_hours(
            runtime, experts=int(experts), k=int(k)
        )
        * allocated_gpus
        for experts in spec["axes"]["experts"]
        for k in spec["axes"]["language_counts"]
    }

    tasks: list[dict[str, Any]] = []
    for experts in spec["axes"]["experts"]:
        for k in spec["axes"]["language_counts"]:
            for seed in seeds:
                for policy in policies:
                    peak_lr, base_lr = _peak_lr(spec, policy, int(experts))
                    policy_id = str(policy["policy_id"])
                    task_id = (
                        f"{phase}_b_e{int(experts):02d}_k{int(k):03d}_"
                        f"s{int(seed)}_{policy_id}"
                    )
                    training_hours = hours_by_expert[int(experts)]
                    validation_hours = validation_hours_by_expert_and_k[(int(experts), int(k))]
                    tasks.append(
                        {
                            "task_index": len(tasks),
                            "task_id": task_id,
                            "phase": phase,
                            "ladder": "B",
                            "experts": int(experts),
                            "K": int(k),
                            "model_seed": int(seed),
                            "dataset_random_seed": int(seed),
                            "policy_id": policy_id,
                            "policy_kind": str(policy["kind"]),
                            "joint_moe_base_lr": base_lr,
                            "lr_factor": policy.get("factor"),
                            "peak_lr": peak_lr,
                            "horizon_tokens": horizon,
                            "execution_topology": dict(topology) if topology else None,
                            "allocated_gpus": allocated_gpus,
                            "estimated_training_accelerator_hours": training_hours,
                            "estimated_validation_accelerator_hours": validation_hours,
                            "estimated_trajectory_accelerator_hours": training_hours + validation_hours,
                        }
                    )
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "schema_version": 1,
        "status": "planned_not_submitted",
        "phase": phase,
        "repo_root": str(_abs(".")),
        "spec": {
            "path": str(spec_path),
            "sha256": _file_sha256(spec_path),
            "resolved_payload_sha256": _payload_sha256(spec),
        },
        "runtime": {
            "path": str(runtime_path),
            "sha256": _file_sha256(runtime_path),
            "resolved_payload_sha256": _payload_sha256(runtime),
        },
        "output_root": str(output_root),
        "data_root": str(data_root),
        "data_artifact_sha256": data_hashes,
        "data_verification": "complete" if verify_data else "deferred_until_execution",
        "hardware": {
            "class": "A100",
            "memory_gb": int(runtime["lr_seed_campaign"]["gpu_memory_gb"]),
            "resource": resource_key,
            "execution_topology": dict(topology) if topology else None,
            "allocated_gpus": allocated_gpus,
            "throughput_evidence": str(
                runtime["lr_seed_campaign"]["throughput_evidence"]
            ),
        },
        "selected_policy_ids": [str(row["policy_id"]) for row in policies],
        "seeds": seeds,
        "horizon_tokens": horizon,
        "task_count": len(tasks),
        "estimated_training_accelerator_hours": sum(
            float(row["estimated_training_accelerator_hours"]) for row in tasks
        ),
        "estimated_validation_accelerator_hours": sum(
            float(row["estimated_validation_accelerator_hours"]) for row in tasks
        ),
        "estimated_total_accelerator_hours": sum(
            float(row["estimated_trajectory_accelerator_hours"]) for row in tasks
        ),
        "selection_is_automatic": False,
        "tasks": tasks,
    }
    manifest["manifest_sha256"] = _payload_sha256(manifest)
    return manifest


def _validate_manifest(manifest: Mapping[str, Any], *, verify_data: bool) -> None:
    if manifest.get("schema") != SCHEMA:
        raise WorkflowError(f"manifest must use {SCHEMA}")
    digest = manifest.get("manifest_sha256")
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if digest != _payload_sha256(unsigned):
        raise WorkflowError("campaign manifest checksum mismatch")
    for label in ("spec", "runtime"):
        source = manifest.get(label, {})
        path = Path(str(source.get("path", "")))
        if not path.is_file() or _file_sha256(path) != source.get("sha256"):
            raise WorkflowError(f"campaign {label} source drifted: {path}")
        if _payload_sha256(_load_object(path)) != source.get("resolved_payload_sha256"):
            raise WorkflowError(f"campaign {label} inherited payload drifted: {path}")
    runtime = _load_object(Path(str(manifest["runtime"]["path"])))
    _validate_runtime(runtime)
    topology = topology_for_runtime(runtime)
    expected_topology = dict(topology) if topology else None
    expected_gpus = accelerator_multiplier(runtime)
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != int(manifest.get("task_count", -1)):
        raise WorkflowError("campaign task count is invalid")
    if [int(row.get("task_index", -1)) for row in tasks] != list(range(len(tasks))):
        raise WorkflowError("campaign task indices are not contiguous")
    if len({str(row.get("task_id")) for row in tasks}) != len(tasks):
        raise WorkflowError("campaign task IDs are not unique")
    for task in tasks:
        if task.get("execution_topology") != expected_topology:
            raise WorkflowError("campaign task execution topology drifted from runtime")
        if int(task.get("allocated_gpus", 0)) != expected_gpus:
            raise WorkflowError("campaign task GPU allocation drifted from runtime")
    if verify_data:
        observed = _verify_data_root(Path(str(manifest["data_root"])))
        frozen = manifest.get("data_artifact_sha256", {})
        if frozen and observed != frozen:
            raise WorkflowError("sealed Stage-1 data artifact hashes drifted")


def _render_slurm(
    manifest_path: Path, manifest: Mapping[str, Any], runtime: Mapping[str, Any]
) -> str:
    resource_key = _validate_runtime(runtime)
    resource = runtime["resources"][resource_key]
    concurrency = int(runtime.get("lr_seed_campaign", {}).get("array_concurrency", 18))
    if concurrency <= 0:
        raise WorkflowError("array concurrency must be positive")
    logs = Path(str(manifest["output_root"])) / "slurm_logs"
    logs.mkdir(parents=True, exist_ok=True)
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name=lrseed-{manifest['phase']}",
        f"#SBATCH --partition={resource['partition']}",
        f"#SBATCH --gres={resource['gres']}",
        f"#SBATCH --cpus-per-task={int(resource['cpus_per_task'])}",
        f"#SBATCH --mem={resource['mem']}",
        f"#SBATCH --time={resource['time']}",
        f"#SBATCH --array=0-{int(manifest['task_count']) - 1}%{concurrency}",
        f"#SBATCH --output={logs}/%A_%a.out",
        f"#SBATCH --error={logs}/%A_%a.err",
    ]
    lines.extend(f"#SBATCH {flag}" for flag in resource.get("extra_sbatch_flags", []))
    lines.extend(
        [
            "",
            *([f"source {shlex.quote(str(resource['profile_init']))}"]
              if resource.get("profile_init") else []),
            f"source {shlex.quote(str(resource['module_init']))}",
            "module purge",
            *[f"module load {shlex.quote(str(module))}" for module in resource.get("modules", [])],
            f"source {shlex.quote(str(Path(str(resource['conda_base'])) / 'etc/profile.d/conda.sh'))}",
            f"conda activate {shlex.quote(str(resource['conda_env']))}",
            "set -euo pipefail",
            f"cd {shlex.quote(str(manifest['repo_root']))}",
            "export PYTHONPATH=src:.",
            "python -m multilingual_megatron.experiments.thesis.stage1_lr_seed.campaign run-task "
            f"--manifest {shlex.quote(str(manifest_path.resolve()))} "
            "--task-index \"${SLURM_ARRAY_TASK_ID}\"",
            "",
        ]
    )
    return "\n".join(lines)


def _read_complete_result(path: Path, task: Mapping[str, Any], *, role: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    result = _load_object(path)
    if (
        result.get("status") != "complete"
        or result.get("role") != role
        or result.get("task_id") != task["task_id"]
        or result.get("arguments") != _training_arguments(task)
        or not math.isclose(
            float(result.get("peak_lr", math.nan)),
            float(task["peak_lr"]),
            rel_tol=0.0,
            abs_tol=0.0,
        )
    ):
        raise WorkflowError(f"existing {role} result conflicts with task contract: {path}")
    return result


def _training_arguments(task: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "trajectory_id": task["task_id"],
        "purpose": "stage1_lr_seed_campaign",
        "ladder": "B",
        "experts": int(task["experts"]),
        "K": int(task["K"]),
        "D": int(task["horizon_tokens"]),
        "model_seed": int(task["model_seed"]),
        "dataset_random_seed": int(task["dataset_random_seed"]),
        "policy_id": task["policy_id"],
        "lr_factor": task.get("lr_factor"),
        "peak_lr": float(task["peak_lr"]),
    }


def _execute_task(manifest_path: Path, task_index: int) -> dict[str, Any]:
    manifest = _load_object(manifest_path)
    _validate_manifest(manifest, verify_data=True)
    tasks = manifest["tasks"]
    if task_index < 0 or task_index >= len(tasks):
        raise WorkflowError(f"task index {task_index} is outside 0..{len(tasks) - 1}")
    task = tasks[task_index]
    runtime = _load_object(Path(str(manifest["runtime"]["path"])))
    paths = Paths(
        root=Path(str(manifest["output_root"])),
        data_root=Path(str(manifest["data_root"])),
    )
    args = _training_arguments(task)
    trunk_id = f"{task['task_id']}__trunk"
    branch_id = f"{task['task_id']}__branch"
    eval_id = f"{task['task_id']}__eval"
    trunk_root = paths.jobs / trunk_id
    branch_root = paths.jobs / branch_id
    eval_root = paths.jobs / eval_id
    trunk_result_path = trunk_root / "result.json"
    branch_result_path = branch_root / "result.json"

    trunk = _read_complete_result(trunk_result_path, task, role="trunk")
    if trunk is None:
        trunk_root.mkdir(parents=True, exist_ok=True)
        with execution_scope(runtime):
            trunk = _execute_training_role(
                base={},
                runtime=runtime,
                paths=paths,
                job_root=trunk_root,
                ladder="B",
                experts=int(task["experts"]),
                k=int(task["K"]),
                horizons=[int(task["horizon_tokens"])],
                role="trunk",
                d_tokens=int(task["horizon_tokens"]),
                peak_lr=float(task["peak_lr"]),
                parent_checkpoint_root=None,
                model_seed=int(task["model_seed"]),
                dataset_random_seed=int(task["dataset_random_seed"]),
            )
        trunk.update({"task_id": task["task_id"], "peak_lr": task["peak_lr"], "arguments": args})
        _atomic_json(trunk_result_path, trunk)

    branch = _read_complete_result(branch_result_path, task, role="branch")
    if branch is None:
        branch_root.mkdir(parents=True, exist_ok=True)
        with execution_scope(runtime):
            branch = _execute_training_role(
                base={},
                runtime=runtime,
                paths=paths,
                job_root=branch_root,
                ladder="B",
                experts=int(task["experts"]),
                k=int(task["K"]),
                horizons=[int(task["horizon_tokens"])],
                role="branch",
                d_tokens=int(task["horizon_tokens"]),
                peak_lr=float(task["peak_lr"]),
                parent_checkpoint_root=_branch_parent_for_horizon(
                    trunk, int(task["horizon_tokens"])
                ),
                model_seed=int(task["model_seed"]),
                dataset_random_seed=int(task["dataset_random_seed"]),
            )
        branch.update({"task_id": task["task_id"], "peak_lr": task["peak_lr"], "arguments": args})
        _atomic_json(branch_result_path, branch)

    evaluation_manifest = eval_root / "evaluation_manifest.json"
    if not evaluation_manifest.is_file():
        eval_root.mkdir(parents=True, exist_ok=True)
        with execution_scope(runtime):
            spec = build_workflow_evaluation_spec(
                run_id=eval_id,
                arguments={**args, "training_job_id": branch_id},
                training_result=branch,
                paths=paths,
                runtime=runtime,
                output_dir=eval_root,
            )
        spec_path = eval_root / "evaluation_spec.json"
        _atomic_json(spec_path, spec)
        validation_environment = dict(os.environ)
        validation_environment.update(validation_runtime_overrides(runtime))
        _run(
            [
                "python",
                "-m",
                "multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_per_language_validation",
                "--bridge-root",
                str(_abs("external/Megatron-Bridge")),
                "--spec",
                str(spec_path),
                "--python-executable",
                str(runtime["bridge_python_executable"]),
                "--nproc-per-node",
                str(nproc_per_node(runtime)),
                "--nnodes",
                str(nnodes(runtime)),
                "--srun-arg=--gpus-per-task=4",
                "--preflight-cuda",
            ],
            env=validation_environment,
        )
    artifacts = _validate_full_evaluation_artifacts(evaluation_manifest)
    completion = {
        "schema": SCHEMA,
        "schema_version": 1,
        "status": "complete",
        "task": task,
        "trunk_result": str(trunk_result_path.resolve()),
        "branch_result": str(branch_result_path.resolve()),
        "evaluation_manifest": str(evaluation_manifest.resolve()),
        "evaluation_artifacts": artifacts,
        "primary_validation_loss": _metric_from_eval(evaluation_manifest),
        "english_common_cohort_loss": _cohort_metric_from_eval(evaluation_manifest, "english"),
    }
    completion["completion_sha256"] = _payload_sha256(completion)
    completion_path = paths.control / "tasks" / f"{task['task_id']}.json"
    _atomic_json(completion_path, completion)
    return {"task_id": task["task_id"], "status": "complete", "completion": str(completion_path)}


def _collect(manifest_path: Path) -> dict[str, Any]:
    manifest = _load_object(manifest_path)
    _validate_manifest(manifest, verify_data=False)
    root = Path(str(manifest["output_root"]))
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for task in manifest["tasks"]:
        path = root / "control" / "tasks" / f"{task['task_id']}.json"
        if not path.is_file():
            missing.append(str(task["task_id"]))
            continue
        payload = _load_object(path)
        digest = payload.get("completion_sha256")
        unsigned = {key: value for key, value in payload.items() if key != "completion_sha256"}
        if digest != _payload_sha256(unsigned) or payload.get("task") != task:
            raise WorkflowError(f"completion lineage mismatch: {path}")
        rows.append(
            {
                **task,
                "primary_validation_loss": float(payload["primary_validation_loss"]),
                "english_common_cohort_loss": float(payload["english_common_cohort_loss"]),
                "completion": str(path),
            }
        )

    cells: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cells[(int(row["experts"]), int(row["K"]), int(row["model_seed"]))].append(row)
    ranked_cells: dict[str, Any] = {}
    policy_ranks: dict[str, list[int]] = defaultdict(list)
    policy_regrets: dict[str, list[float]] = defaultdict(list)
    boundary_cells: list[str] = []
    for identity, candidates in sorted(cells.items()):
        ordered = sorted(candidates, key=lambda row: (row["primary_validation_loss"], row["peak_lr"]))
        best = float(ordered[0]["primary_validation_loss"])
        cell_id = f"E{identity[0]}/K{identity[1]}/seed{identity[2]}"
        ranked: list[dict[str, Any]] = []
        for rank, row in enumerate(ordered, start=1):
            policy_ranks[str(row["policy_id"])].append(rank)
            regret = float(row["primary_validation_loss"]) - best
            policy_regrets[str(row["policy_id"])].append(regret)
            ranked.append(
                {
                    "rank": rank,
                    "policy_id": row["policy_id"],
                    "peak_lr": row["peak_lr"],
                    "primary_validation_loss": row["primary_validation_loss"],
                    "loss_regret": regret,
                }
            )
        tested_rates = [float(row["peak_lr"]) for row in ordered]
        if float(ordered[0]["peak_lr"]) in {min(tested_rates), max(tested_rates)}:
            boundary_cells.append(cell_id)
        ranked_cells[cell_id] = ranked
    policy_summary = [
        {
            "policy_id": policy,
            "observed_cells": len(ranks),
            "wins": sum(rank == 1 for rank in ranks),
            "mean_rank": statistics.fmean(ranks),
            "worst_rank": max(ranks),
            "mean_loss_regret": statistics.fmean(policy_regrets[policy]),
        }
        for policy, ranks in policy_ranks.items()
    ]
    policy_summary.sort(key=lambda row: (row["mean_rank"], row["mean_loss_regret"], row["policy_id"]))
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "schema_version": 1,
        "status": "complete" if not missing else "incomplete",
        "phase": manifest["phase"],
        "expected_tasks": len(manifest["tasks"]),
        "completed_tasks": len(rows),
        "missing_task_ids": missing,
        "rows": rows,
        "cell_rankings": ranked_cells,
        "policy_summary": policy_summary,
        "boundary_best_cells": boundary_cells,
        "automatic_promotion": False,
        "decision_note": (
            "Use matched-cell validation rankings for supervisor selection. A boundary optimum, "
            "material E/K preference reversal, instability, or failed task requires refinement; "
            "do not auto-promote from this descriptive one-seed report."
        ),
    }
    report["report_sha256"] = _payload_sha256(report)
    output = root / "control" / f"{manifest['phase']}_collection.json"
    _atomic_json(output, report)
    return {"report": str(output), "status": report["status"], "completed": len(rows), "expected": len(manifest["tasks"])}


def _parse_policy_ids(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    return [value.strip() for value in raw.split(",") if value.strip()]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--phase", choices=PHASES, required=True)
    plan.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    plan.add_argument("--runtime", type=Path, required=True)
    plan.add_argument("--output-root", type=Path, required=True)
    plan.add_argument("--data-root", type=Path, required=True)
    plan.add_argument("--policies", help="comma-separated policy IDs; forbidden for screen")
    plan.add_argument("--skip-data-check", action="store_true")
    task = commands.add_parser("run-task")
    task.add_argument("--manifest", type=Path, required=True)
    task.add_argument("--task-index", type=int)
    collect = commands.add_parser("collect")
    collect.add_argument("--manifest", type=Path, required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("--manifest", type=Path, required=True)
    validate.add_argument("--skip-data-check", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "plan":
            manifest = build_campaign_manifest(
                spec_path=_abs(args.spec),
                runtime_path=_abs(args.runtime),
                output_root=args.output_root,
                data_root=args.data_root,
                phase=args.phase,
                selected_policy_ids=_parse_policy_ids(args.policies),
                verify_data=not args.skip_data_check,
            )
            root = Path(str(manifest["output_root"]))
            root.mkdir(parents=True, exist_ok=True)
            manifest_path = root / f"{args.phase}_manifest.json"
            _atomic_json(manifest_path, manifest)
            runtime = _load_object(Path(str(manifest["runtime"]["path"])))
            slurm_path = root / f"{args.phase}.sbatch"
            slurm_path.write_text(_render_slurm(manifest_path, manifest, runtime), encoding="utf-8")
            result = {
                "manifest": str(manifest_path),
                "slurm": str(slurm_path),
                "launch_command": f"sbatch {slurm_path}",
                "phase": args.phase,
                "tasks": manifest["task_count"],
                "estimated_training_accelerator_hours": manifest["estimated_training_accelerator_hours"],
                "estimated_validation_accelerator_hours": manifest["estimated_validation_accelerator_hours"],
                "estimated_total_accelerator_hours": manifest["estimated_total_accelerator_hours"],
                "submitted": False,
            }
        elif args.command == "run-task":
            task_index = args.task_index
            if task_index is None:
                if "SLURM_ARRAY_TASK_ID" not in os.environ:
                    raise WorkflowError("--task-index or SLURM_ARRAY_TASK_ID is required")
                task_index = int(os.environ["SLURM_ARRAY_TASK_ID"])
            result = _execute_task(args.manifest.resolve(), int(task_index))
        elif args.command == "collect":
            result = _collect(args.manifest.resolve())
        else:
            manifest = _load_object(args.manifest.resolve())
            _validate_manifest(manifest, verify_data=not args.skip_data_check)
            result = {
                "status": "valid",
                "phase": manifest["phase"],
                "tasks": manifest["task_count"],
            }
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result.get("status") != "incomplete" else 2
    except (OSError, ValueError, WorkflowError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
