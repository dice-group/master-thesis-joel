#!/usr/bin/env python3
"""Operate the C ladder using the sealed A/B-v2 workflow machinery.

The implementation deliberately reuses the audited corpus, WSD/checkpoint,
validation, and receipt code.  C adds only its 16x1024 architecture and an
explicit E32 EP2/all-to-all execution route.  It is a separate module so
workers cannot accidentally execute the A/B matrix after submission.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.experiments.thesis import ab_v2_workflow as _base
from multilingual_megatron.experiments.thesis.c_v1_spec import validate_c_v1_spec


DEFAULT_SPEC = Path("configs/scaling_law/multilingual_moe_c_v1/study_spec.json")
DEFAULT_RUNTIME = Path(
    "configs/scaling_law/multilingual_moe_c_v1/workflow_runtime_merlin_phase1.json"
)
DEFAULT_OUTPUT = Path("outputs/pipeline_runs/h100_c_v1_full_merlin_phase1_20260723")
WORKFLOW_MODULE = "multilingual_megatron.experiments.thesis.c_v1_workflow"
C_LADDERS = ("C",)
C_MBS = {"C": {"1": 16, "4": 32, "16": 16, "32": 8}}
C_SENTINELS = {
    ("early_correctness", "C", 1, 32),
    ("early_correctness", "C", 32, 32),
    ("plateau_memory_perf", "C", 4, 128),
    ("plateau_memory_perf", "C", 16, 128),
    ("plateau_memory_perf", "C", 32, 128),
    ("mid_ramp_ga2", "C", 32, 64),
}
C_LR_PROBES = (("C", 1, 1), ("C", 32, 200))
C_E32_RUNTIME_ENV = {
    # These settings are part of the measured two-H100 EP2/all-to-all path.
    # They are intentionally E32-only: applying socket binding to the
    # single-rank rows would needlessly change the already measured E1/E4/E16
    # execution contract.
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


def _replace_override(overrides: Sequence[str], value: str) -> list[str]:
    key = value.split("=", 1)[0]
    return [item for item in overrides if item.split("=", 1)[0] != key] + [value]


def _c_add_job(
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
    if (
        resource == "h100"
        and str(args.get("ladder", "")) == "C"
        and int(args.get("experts", 0) or 0) == 32
    ):
        resource = "h100_2"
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


def _c_training_overrides(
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
    # The controlled C preflight establishes this exact graph path for every
    # selected E value.  It is intentionally limited to the attention scope:
    # it changes execution capture only, not the model, routing, optimizer,
    # data, or learning-rate policy.
    for value in (
        "model.cuda_graph_impl=transformer_engine",
        "model.cuda_graph_scope=attn",
        "model.cuda_graph_warmup_steps=5",
        "model.use_te_activation_func=true",
        "model.use_te_rng_tracker=true",
        "rng.te_rng_tracker=true",
    ):
        overrides = _replace_override(overrides, value)
    if experts != 32:
        return overrides
    for value in (
        "model.expert_model_parallel_size=2",
        "model.moe_token_dispatcher_type=alltoall",
        "model.overlap_moe_expert_parallel_comm=true",
        "model.delay_wgrad_compute=true",
        "optimizer.use_distributed_optimizer=true",
        "ddp.use_distributed_optimizer=true",
    ):
        overrides = _replace_override(overrides, value)
    # Do not enable precision-aware/BF16 optimizer moments: C must retain the
    # same ordinary FP32 AdamW state semantics as A/B.
    if any("precision_aware" in item or "exp_avg_dtype" in item for item in overrides):
        raise _base.WorkflowError("C execution must not use precision-aware optimizer state")
    return overrides


def _c_job_env(
    manifest: Mapping[str, Any],
    job: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> dict[str, str]:
    """Add the measured EP2 runtime settings only to C/E32 Slurm jobs."""

    env = _ORIGINAL_JOB_ENV(manifest, job, runtime)
    arguments = job.get("arguments", {})
    if (
        isinstance(arguments, Mapping)
        and str(arguments.get("ladder", "")) == "C"
        and int(arguments.get("experts", 0) or 0) == 32
    ):
        env.update(C_E32_RUNTIME_ENV)
    return env


def _c_profile_payload(**kwargs: Any) -> tuple[dict[str, Any], str]:
    config, run_id = _ORIGINAL_PROFILE_PAYLOAD(**kwargs)
    runtime = kwargs["runtime"]
    profile_name = _base._workflow_profile_name(runtime)
    profile = config["profiles"][profile_name]
    training = profile["training"]
    experts = int(kwargs["experts"])
    if experts == 32:
        training["nproc_per_node"] = 2
        profile["runtime"]["env"].update(C_E32_RUNTIME_ENV)
    elif int(training["nproc_per_node"]) != 1:
        raise _base.WorkflowError("C E1/E4/E16 must remain single-GPU EP1")
    return config, run_id


def _c_evaluation_spec(**kwargs: Any) -> dict[str, Any]:
    spec = _ORIGINAL_EVALUATION_SPEC(**kwargs)
    experts = int(kwargs["arguments"]["experts"])
    if experts == 32:
        expected = spec["model_recipe"]["expected_model"]
        expected.update(
            {
                "expert_model_parallel_size": 2,
                "moe_token_dispatcher_type": "alltoall",
            }
        )
    return spec


def _c_run_validation_job(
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
    spec = _c_evaluation_spec(
        run_id=str(job["job_id"]),
        arguments=args,
        training_result=training_result,
        paths=paths,
        runtime=runtime,
        output_dir=job_root,
    )
    spec_path = job_root / "evaluation_spec.json"
    _base._atomic_json(spec_path, spec)
    nproc = 2 if int(args["experts"]) == 32 else 1
    _base._run(
        [
            "python",
            "-m",
            "multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_per_language_validation",
            "--bridge-root",
            str(_base._abs("external/Megatron-Bridge")),
            "--spec",
            str(spec_path),
            "--python-executable",
            str(runtime["bridge_python_executable"]),
            "--nproc-per-node",
            str(nproc),
            "--preflight-cuda",
        ]
    )


def _parent_inputs(path: Path) -> list[Path]:
    """Return config files reached through the explicit runtime inheritance chain."""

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


def build_manifest(*, spec_path: Path, runtime_path: Path, output_root: Path) -> dict[str, Any]:
    manifest = _ORIGINAL_BUILD(
        spec_path=spec_path, runtime_path=runtime_path, output_root=output_root
    )
    manifest["workflow_module"] = WORKFLOW_MODULE
    contract = dict(manifest["resolved_training_profile_contract"])
    contract["source"] = (
        "configs/scaling_law/multilingual_moe_c_v1/study_spec.json"
    )
    contract.update(
        {
            "cuda_graph_impl": "transformer_engine",
            "cuda_graph_scope": "attn",
            "cuda_graph_warmup_steps": 5,
            "nccl_graph_register": 0,
            "e32_execution": "EP2 all-to-all with overlap, delayed wgrad, and distributed optimizer",
            "e32_runtime_env": dict(C_E32_RUNTIME_ENV),
        }
    )
    manifest["resolved_training_profile_contract"] = contract
    fixed = dict(manifest["fixed_input_sha256"])
    for path in (
        Path(__file__),
        Path(__file__).with_name("c_v1_spec.py"),
        *_parent_inputs(runtime_path),
        Path(spec_path).resolve().parent.parent / "multilingual_moe_ab_v2" / "study_spec.json",
    ):
        fixed[_base._rel_or_abs(path)] = _base._file_sha256(path)
    manifest["fixed_input_sha256"] = dict(sorted(fixed.items()))
    manifest["manifest_sha256"] = _base._payload_sha256(
        _base._manifest_without_hash(manifest)
    )
    return manifest


def validate_manifest(payload: Mapping[str, Any], *, verify_inputs: bool = True) -> dict[str, Any]:
    if payload.get("study_id") != "multilingual_moe_c_v1":
        raise _base.WorkflowError("C workflow manifest has the wrong study_id")
    if payload.get("workflow_module") != WORKFLOW_MODULE:
        raise _base.WorkflowError("C workflow manifest must launch the C worker module")
    validate_c_v1_spec(repo_root=_base.REPO_ROOT, spec_path=Path(str(payload["spec_path"])))
    result = _ORIGINAL_VALIDATE(payload, verify_inputs=verify_inputs)
    runtime = _base._load_object(Path(str(payload["runtime_path"])))
    expected_dp = {"C": {"1": 1, "4": 1, "16": 1, "32": 2}}
    if runtime.get("training", {}).get("data_parallel_size_by_ladder_and_experts") != expected_dp:
        raise _base.WorkflowError("C must freeze DP=1 for E1/E4/E16 and DP=2 for E32 EP2")
    contract = payload.get("resolved_training_profile_contract", {})
    if not isinstance(contract, Mapping) or contract.get("cuda_graph_impl") != "transformer_engine":
        raise _base.WorkflowError("C manifest must freeze the verified CUDA-graph path")
    if contract.get("e32_runtime_env") != C_E32_RUNTIME_ENV:
        raise _base.WorkflowError("C manifest must freeze the measured E32 EP2 runtime environment")
    return result


def _activate() -> None:
    """Install C's narrow policy hooks into the reusable workflow module."""

    _base.DEFAULT_SPEC = DEFAULT_SPEC
    _base.DEFAULT_RUNTIME = DEFAULT_RUNTIME
    _base.DEFAULT_OUTPUT = DEFAULT_OUTPUT
    _base.LADDERS = C_LADDERS
    _base.EXPECTED_MICRO_BATCH_SIZE = C_MBS
    _base.REQUIRED_SENTINEL_PROBES = C_SENTINELS
    _base.FIXED_LR_SCHEDULE_PROBE_CELLS = C_LR_PROBES
    _base.REQUIRED_TRAINING_ENV_KEYS = set(_base.REQUIRED_TRAINING_ENV_KEYS) | {
        "NCCL_GRAPH_REGISTER"
    }
    _base.validate_ab_v2_spec = validate_c_v1_spec
    _base._add_job = _c_add_job
    _base._job_env = _c_job_env
    _base._training_overrides = _c_training_overrides
    _base._profile_payload = _c_profile_payload
    _base._evaluation_model_overrides = lambda *, experts, model_seed, tokenizer_model: [
        override
        for override in _c_training_overrides(
            experts=experts,
            peak_lr=_base.FIXED_PEAK_LEARNING_RATE,
            model_seed=model_seed,
            tokenizer_model=tokenizer_model,
        )
        if override.startswith("model.") or override.startswith("mixed_precision=")
    ]
    _base.build_workflow_evaluation_spec = _c_evaluation_spec
    _base._run_validation_job = _c_run_validation_job
    _base.build_manifest = build_manifest
    _base.validate_manifest = validate_manifest


_activate()


def main(argv: Sequence[str] | None = None) -> int:
    return _base.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_manifest", "main", "validate_manifest"]
