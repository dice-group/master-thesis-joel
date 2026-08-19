"""Runtime-only TP=4 x EP=2 adapter for the 40 GB A100 Stage-1 campaign.

The Stage-1 scientific design remains unchanged. This adapter uses two
four-A100 nodes: E=1 runs TP=4 with DP=2; E=16 and E=32 use TP=4 x EP=2 with
an expert-data-parallel degree of one and Megatron's all-to-all MoE dispatcher. It changes only placement and
communication, never the configured model, data, optimizer, seeds, or LR
semantics. Sequence-parallel activation sharding and the core functional
activation path retain the existing TP=4 checkpoint compatibility.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
from typing import Any, Iterator, Mapping

from multilingual_megatron.experiments.thesis.ab_v2.common import WorkflowError
from multilingual_megatron.experiments.thesis.ab_v2.policy import AB_POLICY
from multilingual_megatron.experiments.thesis.ab_v2.variant import (
    WorkflowVariant,
    variant_scope,
)


TP4_EP2_TOPOLOGY: dict[str, Any] = {
    "mode": "tensor_expert_parallel",
    "applies_to_experts": [1, 16, 32],
    "nproc_per_node": 4,
    "nnodes": 2,
    "world_size": 8,
    "tensor_model_parallel_size": 4,
    "pipeline_model_parallel_size": 1,
    "expert_model_parallel_size_by_experts": {"1": 1, "16": 2, "32": 2},
    # Bridge validates global batches against world/TP/PP before EP groups exist.
    "data_parallel_size_by_experts": {"1": 2, "16": 2, "32": 2},
    "expert_data_parallel_size_by_experts": {"1": 2, "16": 1, "32": 1},
    "moe_dispatcher_by_experts": {"1": "allgather", "16": "alltoall", "32": "alltoall"},
    "moe_te_activation_module": False,
    "sequence_parallel_by_experts": {"1": False, "16": True, "32": True},
}

# Preserve the public symbol for existing consumers while making its exact
# two-node/EP=2 contents explicit above.
TP4_TOPOLOGY = TP4_EP2_TOPOLOGY


def _replace_override(overrides: list[str], value: str) -> list[str]:
    key = value.split("=", 1)[0]
    return [item for item in overrides if item.split("=", 1)[0] != key] + [value]


def topology_for_runtime(runtime: Mapping[str, Any]) -> Mapping[str, Any] | None:
    campaign = runtime.get("lr_seed_campaign")
    if not isinstance(campaign, Mapping):
        raise WorkflowError("runtime lacks lr_seed_campaign execution contract")
    topology = campaign.get("execution_topology")
    if topology is None:
        return None
    if not isinstance(topology, Mapping) or dict(topology) != TP4_EP2_TOPOLOGY:
        raise WorkflowError("Stage-1 TP=4 x EP=2 runtime topology drifted from its exact contract")
    return topology


def tp4_enabled(runtime: Mapping[str, Any]) -> bool:
    return topology_for_runtime(runtime) is not None


def nproc_per_node(runtime: Mapping[str, Any]) -> int:
    return 4 if tp4_enabled(runtime) else 1


def nnodes(runtime: Mapping[str, Any]) -> int:
    return 2 if tp4_enabled(runtime) else 1


def accelerator_multiplier(runtime: Mapping[str, Any]) -> int:
    return nproc_per_node(runtime) * nnodes(runtime)


def validation_config_data_parallel_size() -> int:
    """Return the Bridge config-validation DP degree for the TP=4 route."""

    return (
        int(TP4_EP2_TOPOLOGY["world_size"])
        // int(TP4_EP2_TOPOLOGY["tensor_model_parallel_size"])
        // int(TP4_EP2_TOPOLOGY["pipeline_model_parallel_size"])
    )


def validation_runtime_overrides(runtime: Mapping[str, Any]) -> dict[str, str]:
    """Return the explicit two-node validation compatibility environment."""

    if not tp4_enabled(runtime):
        return {}
    return {
        # Validation imports the same Bridge/MCore checkpoint stack as
        # training. Keep the declared real optional-dependency guard in the
        # validation subprocess as well; otherwise the installed NVRx 0.4
        # package is imported without its metadata and MCore fails before the
        # checkpoint can be loaded.
        "PROOF_ENABLE_BRIDGE_OPTIONAL_DEP_SHIMS": "1",
        "PROOF_REQUIRE_REAL_MODELOPT": "1",
        "PROOF_ENABLE_TORCH_DCP_NO_DIST_COMPAT": "1",
        "PROOF_TORCH_DCP_NO_DIST_COMPAT_EXPECTED_WORLD_SIZE": str(
            accelerator_multiplier(runtime)
        ),
        "PROOF_ISOLATE_TRITON_CACHE": "1",
    }


def _tp4_training_overrides(
    overrides: list[str], *, experts: int, **_kwargs: Any
) -> list[str]:
    if experts not in {1, 16, 32}:
        raise WorkflowError("Stage-1 TP=4 x EP=2 execution supports exactly E=1,16,32")
    transformed = _replace_override(overrides, "model.tensor_model_parallel_size=4")
    if experts > 1:
        transformed = _replace_override(transformed, "model.expert_model_parallel_size=2")
        transformed = _replace_override(transformed, "model.moe_token_dispatcher_type=alltoall")
        transformed = _replace_override(transformed, "model.sequence_parallel=true")
        transformed = _replace_override(transformed, "model.use_te_activation_func=false")
    else:
        transformed = _replace_override(transformed, "model.expert_model_parallel_size=1")
        transformed = _replace_override(transformed, "model.sequence_parallel=false")
    return transformed


def _tp4_profile_transform(
    profile: dict[str, Any], *, experts: int, **_kwargs: Any
) -> dict[str, Any]:
    if experts not in {1, 16, 32}:
        raise WorkflowError("Stage-1 TP=4 x EP=2 profile received an unexpected expert count")
    if int(profile["training"]["nproc_per_node"]) != 4:
        raise WorkflowError("Stage-1 TP=4 x EP=2 profile must launch exactly four local ranks")
    profile["training"]["nnodes"] = 2
    micro_batch_size = int(profile["training"]["train"]["micro_batch_size"])
    validation_dp = validation_config_data_parallel_size()
    overrides = list(profile["training"]["overrides"])
    overrides = _replace_override(
        overrides, f"validation.eval_micro_batch_size={micro_batch_size}"
    )
    profile["training"]["overrides"] = _replace_override(
        overrides,
        f"validation.eval_global_batch_size={micro_batch_size * validation_dp}",
    )
    launch = dict(profile["training"].get("launch", {}))
    launch["srun_args"] = ["--gpus-per-task=4"]
    profile["training"]["launch"] = launch
    return profile


def _tp4_evaluation_spec(
    spec: dict[str, Any], *, arguments: Mapping[str, Any], **_kwargs: Any
) -> dict[str, Any]:
    if int(arguments["experts"]) not in {1, 16, 32}:
        raise WorkflowError("Stage-1 TP=4 x EP=2 evaluation received an unexpected expert count")
    experts = int(arguments["experts"])
    spec["model_recipe"]["expected_model"].update(
        {
            "tensor_model_parallel_size": 4,
            "pipeline_model_parallel_size": 1,
            "expert_model_parallel_size": 2 if experts > 1 else 1,
        }
    )
    if experts > 1:
        spec["model_recipe"]["expected_model"]["sequence_parallel"] = True
        spec["model_recipe"]["expected_model"]["moe_token_dispatcher_type"] = "alltoall"
    return spec


def _four_processes(experts: int) -> int:
    if experts not in {1, 16, 32}:
        raise WorkflowError("Stage-1 TP=4 x EP=2 execution supports exactly E=1,16,32")
    return 4


STAGE1_TP4_VARIANT = WorkflowVariant(
    identifier="stage1_lr_seed_a100_tp4_ep2",
    worker_module="multilingual_megatron.experiments.thesis.stage1_lr_seed.campaign",
    policy=AB_POLICY,
    training_overrides_transform=_tp4_training_overrides,
    profile_transform=_tp4_profile_transform,
    evaluation_spec_transform=_tp4_evaluation_spec,
    processes_for_experts=_four_processes,
    provenance_files=(
        Path(__file__),
        Path(__file__).parents[3] / "pipeline/backends/megatron_bridge/runtime_patches.py",
    ),
)


@contextmanager
def execution_scope(runtime: Mapping[str, Any]) -> Iterator[None]:
    if tp4_enabled(runtime):
        with variant_scope(STAGE1_TP4_VARIANT):
            yield
    else:
        yield


def _tp4_runtime_contract(
    controller: Any, runtime: Mapping[str, Any]
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    topology_for_runtime(runtime)
    campaign = runtime.get("lr_seed_campaign")
    if not isinstance(campaign, Mapping):
        raise WorkflowError("runtime lacks lr_seed_campaign preflight contract")
    if str(campaign.get("hardware_class", "")).upper() != "A100":
        raise WorkflowError("runtime hardware_class must be A100")
    if campaign.get("resource") != "a100":
        raise WorkflowError("Stage-1 TP=4 x EP=2 A100 preflight must use resource a100")
    if int(campaign.get("gpu_memory_gb", 0)) != 40:
        raise WorkflowError("Stage-1 TP=4 x EP=2 runtime must record 40 GB A100s")
    resources = runtime.get("resources")
    if not isinstance(resources, Mapping) or not isinstance(resources.get("a100"), Mapping):
        raise WorkflowError("runtime lacks A100 resource profile")
    resource = resources["a100"]
    expected_resource = {
        "partition": "gpu",
        "gres": "gpu:a100:4",
        "cpus_per_task": 128,
        "mem": "450G",
        "profile_init": "/etc/profile",
        "module_init": "/usr/share/lmod/lmod/init/bash",
        "conda_base": "/pc2/users/j/joeldag/miniconda3",
        "conda_env": "/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-stage1-lr-a100",
        "time": "08:00:00",
    }
    drift = {
        key: {"expected": expected, "observed": resource.get(key)}
        for key, expected in expected_resource.items()
        if resource.get(key) != expected
    }
    if drift:
        raise WorkflowError(f"Noctua2 A100 TP=4 x EP=2 resource drift: {drift}")
    flags = resource.get("extra_sbatch_flags")
    required_flags = {
        "--export=NIL",
        "--nodes=2",
        "--ntasks-per-node=1",
        "--account=hpc-prf-merlin",
    }
    if not isinstance(flags, list) or not required_flags.issubset(set(flags)):
        raise WorkflowError("TP=4 x EP=2 A100 resource must request two four-GPU nodes")
    if any("qos" in str(flag).lower() for flag in flags):
        raise WorkflowError("TP=4 x EP=2 A100 resource must not force a scheduler QoS")
    training = runtime.get("training")
    expected_dp = {"B": {"1": 2, "16": 2, "32": 2}}
    if not isinstance(training, Mapping) or training.get("data_parallel_size_by_ladder_and_experts") != expected_dp:
        raise WorkflowError("TP=4 x EP=2 runtime must record the exact per-expert DP degrees")
    expected_probe = {
        "ladder": controller.LADDER,
        "experts": list(controller.EXPERTS),
        "global_batch_sizes": list(controller.GLOBAL_BATCH_SIZES),
        "language_tier": controller.LANGUAGE_TIER,
        "model_seed": controller.MODEL_SEED,
        "dataset_random_seed": controller.MODEL_SEED,
        "peak_lr": controller.HISTORICAL_CONTROL_LR,
        "warmup_iterations": controller.WARMUP_ITERATIONS,
        "steady_state_iterations": controller.STEADY_STATE_ITERATIONS,
        "per_language_validation_smokes_at_gbs": 128,
    }
    if campaign.get("probe_contract") != expected_probe:
        raise WorkflowError("TP=4 x EP=2 A100 preflight probe contract drifted from the frozen plan")
    if int(campaign.get("array_concurrency", 0)) != 15:
        raise WorkflowError("TP=4 x EP=2 screen array concurrency must remain 15 tasks")
    if int(campaign.get("preflight_array_concurrency", 0)) != 1:
        raise WorkflowError("TP=4 x EP=2 bounded preflight must remain serial")
    if not 1.0 <= float(campaign.get("walltime_safety_factor", 0.0)) <= 2.0:
        raise WorkflowError("TP=4 x EP=2 A100 walltime safety factor must be between 1.0 and 2.0")
    bridge_python = Path(str(runtime.get("bridge_python_executable", "")))
    if bridge_python != Path(str(resource["conda_env"])) / "bin" / "python":
        raise WorkflowError("bridge_python_executable must be the dedicated TP=4 x EP=2 A100 environment")
    return campaign, resource


def _tp4_validation_smoke(
    controller: Any,
    *,
    runtime: Mapping[str, Any],
    output_root: Path,
    data_root: Path,
    cell: Mapping[str, Any],
    training: Mapping[str, Any],
) -> dict[str, Any]:
    job_root = controller._cell_job_root(output_root, cell) / "validation"
    paths = controller.Paths(root=output_root, data_root=data_root)
    arguments = {
        "ladder": controller.LADDER,
        "experts": int(cell["experts"]),
        "K": controller.LANGUAGE_TIER,
        "model_seed": controller.MODEL_SEED,
        "dataset_random_seed": controller.MODEL_SEED,
        "integration_languages": ["eng_Latn"],
    }
    training_result = {
        "final_checkpoint_root": training["final_checkpoint_root"],
        "final_checkpoint_step": training["final_checkpoint_step"],
        "arguments": arguments,
    }
    with execution_scope(runtime):
        spec = controller.build_workflow_evaluation_spec(
            run_id=f"a100_preflight_{controller._cell_execution_id(cell)}_english",
            arguments=arguments,
            training_result=training_result,
            paths=paths,
            runtime=runtime,
            output_dir=job_root,
        )
    spec_path = job_root / "evaluation_spec.json"
    controller._atomic_json(spec_path, spec)
    resolved_runtime_env = dict(controller._apply_runtime_environment(runtime))
    validation_overrides = validation_runtime_overrides(runtime)
    dcp_expected_world_size = validation_overrides[
        "PROOF_TORCH_DCP_NO_DIST_COMPAT_EXPECTED_WORLD_SIZE"
    ]
    resolved_runtime_env.update(validation_overrides)
    prior_validation_runtime = {
        key: os.environ.get(key) for key in validation_overrides
    }
    os.environ.update(validation_overrides)
    started = controller.time.perf_counter()
    try:
        controller._run(
            [
                str(runtime["bridge_python_executable"]),
                "-m",
                "multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_per_language_validation",
                "--bridge-root",
                str(controller._abs("external/Megatron-Bridge")),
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
            ]
        )
    finally:
        for key, prior_value in prior_validation_runtime.items():
            if prior_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prior_value
    evaluation_manifest = job_root / "evaluation_manifest.json"
    artifacts = controller._validate_full_evaluation_artifacts(evaluation_manifest)
    if artifacts.get("language_count") != 1:
        raise WorkflowError("A100 validation smoke must evaluate exactly English")
    launcher_path = job_root / "bridge_validation_launcher_result.json"
    launcher = controller._load_object(launcher_path)
    if launcher.get("status") != "complete":
        raise WorkflowError("A100 per-language validation launcher did not complete")
    if int(launcher.get("nproc_per_node", nproc_per_node(runtime))) != nproc_per_node(runtime):
        raise WorkflowError("A100 validation launcher local-rank topology drifted from TP=4 x EP=2 contract")
    if int(launcher.get("nnodes", nnodes(runtime))) != nnodes(runtime):
        raise WorkflowError("A100 validation launcher node topology drifted from TP=4 x EP=2 contract")
    return {
        "resolved_runtime_env": resolved_runtime_env,
        "status": "complete",
        "evaluation_spec": str(spec_path.resolve()),
        "evaluation_spec_sha256": controller._file_sha256(spec_path),
        "evaluation_manifest": str(evaluation_manifest.resolve()),
        "evaluation_artifacts": artifacts,
        "launcher_result": str(launcher_path.resolve()),
        "launcher_result_sha256": controller._file_sha256(launcher_path),
        "torch_dcp_no_dist_compat_expected_world_size": int(dcp_expected_world_size),
        "nnodes": nnodes(runtime),
        "world_size": accelerator_multiplier(runtime),
        "triton_cache_isolation": "per_local_rank_node_local",
        "runtime_seconds": float(launcher.get("runtime_seconds", controller.time.perf_counter() - started)),
    }


def install_preflight_adapter(controller: Any) -> None:
    """Install explicit TP=4 behavior only when its exact runtime flag is set."""

    if getattr(controller, "_stage1_tp4_adapter_installed", False):
        return
    original_runtime_contract = controller._runtime_contract
    original_training = controller._run_cell_training
    original_validation = controller._run_validation_smoke
    original_health = controller.run_environment_health
    original_record_health = controller.record_environment_health
    original_read_health = controller._read_environment_health
    original_build_manifest = controller.build_preflight_manifest
    original_screen_estimate = controller._screen_estimate

    def runtime_contract(runtime: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        return _tp4_runtime_contract(controller, runtime) if tp4_enabled(runtime) else original_runtime_contract(runtime)

    def build_manifest(*args: Any, **kwargs: Any) -> dict[str, Any]:
        manifest = original_build_manifest(*args, **kwargs)
        runtime_path = kwargs.get("runtime_path")
        if runtime_path is None:
            if not args:
                raise WorkflowError("preflight manifest requires a runtime_path")
            runtime_path = args[0]
        runtime = controller._load_object(Path(runtime_path))
        if not tp4_enabled(runtime):
            return manifest
        cells = []
        for raw_cell in manifest["cells"]:
            cell = dict(raw_cell)
            cell["execution_topology"] = dict(TP4_TOPOLOGY)
            cells.append(cell)
        amended = dict(manifest)
        amended["cells"] = cells
        return controller._refresh_manifest(amended)

    def training(*args: Any, **kwargs: Any) -> dict[str, Any]:
        runtime = kwargs["runtime"]
        with execution_scope(runtime):
            return original_training(*args, **kwargs)

    def validation(*args: Any, **kwargs: Any) -> dict[str, Any]:
        runtime = kwargs["runtime"]
        if not tp4_enabled(runtime):
            return original_validation(*args, **kwargs)
        return _tp4_validation_smoke(controller, **kwargs)

    def health(*args: Any, **kwargs: Any) -> dict[str, Any]:
        result = original_health(*args, **kwargs)
        runtime = controller._load_object(Path(kwargs["runtime_path"]).resolve())
        if not tp4_enabled(runtime):
            return result
        receipt_path = Path(str(result["receipt"])).resolve()
        receipt = controller._load_signed(receipt_path, field="receipt_sha256")
        details = receipt.get("details")
        observed = int(details.get("cuda_device_count", 0)) if isinstance(details, Mapping) else 0
        if observed == 4:
            return result
        failed = dict(receipt)
        failed["status"] = "failed"
        failed["errors"] = [*list(failed.get("errors", [])), f"TP=4 health expected exactly four CUDA devices, observed {observed}"]
        controller._atomic_json(receipt_path, controller._signed(failed, field="receipt_sha256"))
        raise WorkflowError("TP=4 A100 health did not expose exactly four CUDA devices")

    def record_health(*args: Any, **kwargs: Any) -> dict[str, Any]:
        runtime = controller._load_object(Path(kwargs["runtime_path"]).resolve())
        if tp4_enabled(runtime):
            receipt = controller._load_signed(Path(kwargs["receipt_path"]).resolve(), field="receipt_sha256")
            details = receipt.get("details")
            observed = int(details.get("cuda_device_count", 0)) if isinstance(details, Mapping) else 0
            if observed != 4:
                raise WorkflowError("TP=4 A100 health receipt must expose exactly four CUDA devices")
        return original_record_health(*args, **kwargs)

    def read_health(runtime: Mapping[str, Any]) -> dict[str, Any]:
        receipt = original_read_health(runtime)
        if not tp4_enabled(runtime):
            return receipt
        details = receipt.get("details")
        observed = int(details.get("cuda_device_count", 0)) if isinstance(details, Mapping) else 0
        if observed != 4:
            raise WorkflowError(
                "TP=4 A100 preflight requires a health receipt with exactly four CUDA devices"
            )
        return receipt

    def screen_estimate(runtime: Mapping[str, Any]) -> dict[str, float]:
        estimate = original_screen_estimate(runtime)
        multiplier = accelerator_multiplier(runtime)
        if multiplier == 1:
            return estimate
        return {key: float(value) * multiplier for key, value in estimate.items()}

    controller._runtime_contract = runtime_contract
    controller.build_preflight_manifest = build_manifest
    controller._run_cell_training = training
    controller._run_validation_smoke = validation
    controller.run_environment_health = health
    controller.record_environment_health = record_health
    controller._read_environment_health = read_health
    controller._screen_estimate = screen_estimate
    controller._stage1_tp4_adapter_installed = True
