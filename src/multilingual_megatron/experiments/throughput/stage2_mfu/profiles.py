"""Profile loading and fail-closed validation for Stage 2 MFU campaigns."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

SEMANTICALLY_FROZEN_KEYS = {
    "model.num_layers",
    "model.hidden_size",
    "model.ffn_hidden_size",
    "model.num_attention_heads",
    "model.num_query_groups",
    "model.kv_channels",
    "model.num_moe_experts",
    "model.moe_router_topk",
    "model.moe_router_pre_softmax",
    "model.moe_router_load_balancing_type",
    "model.moe_aux_loss_coeff",
    "model.moe_z_loss_coeff",
    "model.moe_router_dtype",
    "model.moe_expert_capacity_factor",
    "model.moe_pad_expert_input_to_capacity",
    "model.vocab_size",
    "mixed_precision",
    "optimizer.optimizer",
    "optimizer.adam_beta1",
    "optimizer.adam_beta2",
    "optimizer.adam_eps",
    "optimizer.weight_decay",
    "optimizer.use_precision_aware_optimizer",
    "optimizer.main_params_dtype",
    "optimizer.main_grads_dtype",
    "optimizer.exp_avg_dtype",
    "optimizer.exp_avg_sq_dtype",
    "tokenizer.tokenizer_type",
    "tokenizer.tokenizer_model",
    "tokenizer.vocab_size",
    "train.global_batch_size",
}

ARCHITECTURE_GEOMETRY_KEYS = {
    "model.num_layers",
    "model.hidden_size",
    "model.ffn_hidden_size",
    "model.moe_ffn_hidden_size",
    "model.num_attention_heads",
    "model.num_query_groups",
    "model.kv_channels",
    "model.num_moe_experts",
    "model.moe_router_topk",
    "model.vocab_size",
}


def _merge_profile_mapping(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge a focused campaign profile over a declared base."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _merge_profile_mapping(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _expand_phase_templates(profile: dict[str, Any]) -> dict[str, Any]:
    """Expand compact phase declarations without hiding their effective config."""

    templates = profile.pop("phase_templates", {})
    if not templates:
        return profile

    resolved_templates: dict[str, dict[str, Any]] = {}

    def resolve_template(name: str, stack: tuple[str, ...] = ()) -> dict[str, Any]:
        if name in resolved_templates:
            return copy.deepcopy(resolved_templates[name])
        if name not in templates:
            raise ValueError(f"unknown phase template: {name}")
        if name in stack:
            chain = " -> ".join((*stack, name))
            raise ValueError(f"cyclic phase template inheritance: {chain}")
        raw_template = copy.deepcopy(templates[name])
        parent_name = raw_template.pop("extends_phase", None)
        if parent_name is None:
            resolved = raw_template
        else:
            parent = resolve_template(str(parent_name), (*stack, name))
            resolved = _merge_profile_mapping(parent, raw_template)
        resolved_templates[name] = resolved
        return copy.deepcopy(resolved)

    phases: dict[str, Any] = {}
    for name, raw_phase in profile.get("phases", {}).items():
        phase = copy.deepcopy(raw_phase)
        template_name = phase.pop("extends_phase", None)
        if template_name is None:
            phases[name] = phase
            continue
        phases[name] = _merge_profile_mapping(resolve_template(str(template_name)), phase)
    profile["phases"] = phases
    return profile


def load_profile(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    base_reference = raw.pop("extends_profile", None)
    replace_sections = set(raw.pop("replace_sections", []))
    if base_reference:
        base_path = (path.parent / str(base_reference)).resolve()
        if base_path == path.resolve():
            raise ValueError("profile cannot extend itself")
        base = json.loads(base_path.read_text(encoding="utf-8"))
        if base.get("extends_profile"):
            raise ValueError("nested profile inheritance is not supported")
        for section in replace_sections:
            base.pop(section, None)
        profile = _merge_profile_mapping(base, raw)
        profile["derived_from_profile"] = str(base_path)
    else:
        if replace_sections:
            raise ValueError("replace_sections requires extends_profile")
        profile = raw
    profile = _expand_phase_templates(profile)
    profile["_profile_path"] = str(path.resolve())
    validate_profile(profile)
    return profile


def command_key_values(command: Sequence[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in command:
        if "=" in item and not item.startswith("--"):
            key, value = item.split("=", 1)
            result[key] = value
    return result


def template_payload(profile: dict[str, Any]) -> dict[str, Any]:
    """Return a training-command template from a receipt or focused profile.

    The original L26 campaign consumes the immutable command receipt emitted by
    its baseline run.  A new architecture has no such receipt before its first
    initialization gate, so its profile may instead provide a fully declared
    command and working directory.  This is deliberately a narrow extension:
    both forms normalize to the same payload used by validation and workers.
    """

    template_path = profile.get("template_command")
    if template_path:
        payload = json.loads(Path(template_path).read_text(encoding="utf-8"))
    else:
        payload = {
            "cwd": profile["training_cwd"],
            "cmd": profile["base_training_command"],
        }
    if not isinstance(payload.get("cmd"), list) or not payload.get("cwd"):
        raise ValueError("training template requires a command list and working directory")
    return payload


def is_topology_only_hybrid_pipe_layout(
    phase: Mapping[str, Any], *, expected: str, actual: str
) -> bool:
    """Allow only PP delimiters that preserve a frozen hybrid layer sequence.

    Hybrid Mamba models encode their physical pipeline segmentation in
    ``hybrid_layer_pattern`` rather than in the generic Transformer layout.
    A pipe is therefore a topology annotation, not a layer change, but it must
    be constrained tightly: no layer-symbol edits, no MTP suffix, PP>1, and no
    virtual pipeline parallelism (unsupported by the upstream Mamba provider).
    """

    overrides = phase.get("overrides", {})
    return (
        phase.get("topology_only_hybrid_pipe_layout") is True
        and "|" in actual
        and "/" not in actual
        and actual.replace("|", "") == expected
        and str(overrides.get("model.pipeline_model_parallel_size")) != "1"
        and str(overrides.get("model.virtual_pipeline_model_parallel_size")) == "null"
    )


def validate_profile(profile: dict[str, Any]) -> None:
    if profile.get("schema_version") != 2:
        raise ValueError("profile schema_version must be 2")
    slurm = profile["slurm"]
    if slurm.get("reservation") not in {None, "", "(null)"}:
        raise ValueError("the holder profile must not contain a reservation")
    for field in ("partition", "account"):
        if not str(slurm.get(field, "")).strip():
            raise ValueError(f"profile slurm.{field} must be explicit")
    expected_total_gpus = int(profile.get("required_total_gpus", 8))
    if expected_total_gpus not in {4, 8}:
        raise ValueError("required_total_gpus must be either four or eight H100 GPUs")
    if int(slurm["nodes"]) * int(slurm["gpus_per_node"]) != expected_total_gpus:
        raise ValueError(
            f"this campaign requires exactly {expected_total_gpus} H100 GPUs"
        )
    if float(profile["max_active_gpu_hours"]) > 40.0:
        raise ValueError("active GPU-hour envelope exceeds the approved 40 GPU-hours")
    if int(profile["diagnostic_schedule"]["lr_decay_iters"]) <= 0:
        raise ValueError("diagnostic lr_decay_iters must be positive")

    frozen = profile["frozen_contract"]
    default_expected = {
        "num_layers": 26,
        "hidden_size": 1664,
        "num_attention_heads": 26,
        "ffn_hidden_size": 4992,
        "num_experts": 32,
        "topk": 1,
        "seq_length": 2048,
        "global_batch_size": 128,
        "active_parameters": 1_148_878_848,
        "precision": "bf16_fp32_adam",
    }
    expected = profile.get("required_frozen_contract", default_expected)
    for key, value in expected.items():
        if frozen.get(key) != value:
            raise ValueError(f"frozen contract mismatch for {key}: {frozen.get(key)!r}")

    template = template_payload(profile)["cmd"]
    template_values = command_key_values(template)
    default_required_template = {
        "model.num_layers": "26",
        "model.hidden_size": "1664",
        "model.ffn_hidden_size": "4992",
        "model.num_attention_heads": "26",
        "model.num_moe_experts": "32",
        "model.moe_router_topk": "1",
        "train.global_batch_size": "128",
        "mixed_precision": "bf16_mixed",
        "optimizer.use_precision_aware_optimizer": "false",
        "optimizer.main_params_dtype": "fp32",
        "optimizer.main_grads_dtype": "fp32",
        "optimizer.exp_avg_dtype": "fp32",
        "optimizer.exp_avg_sq_dtype": "fp32",
    }
    required_template = profile.get("required_template_values", default_required_template)
    for key, value in required_template.items():
        if template_values.get(key) != value:
            raise ValueError(f"template violates frozen {key}={value}")

    frozen_keys = set(profile.get("semantically_frozen_keys", SEMANTICALLY_FROZEN_KEYS))
    frozen_values = {
        str(key): str(value)
        for key, value in profile.get("semantically_frozen_values", {}).items()
    }

    flexible = profile.get("flexible_search", {})
    flexible_enabled = bool(flexible.get("enabled"))
    allowed_variation_keys = set(flexible.get("allowed_variation_keys", []))
    allowed_semantic_classes = set(
        flexible.get("allowed_semantic_classes", ["strict_comparable", "throughput_first"])
    )
    if flexible_enabled and not ARCHITECTURE_GEOMETRY_KEYS.issubset(frozen_keys):
        missing = sorted(ARCHITECTURE_GEOMETRY_KEYS - frozen_keys)
        raise ValueError(f"flexible search must freeze architecture geometry: {missing}")

    for phase_name, phase in profile["phases"].items():
        if phase["kind"] not in {"train", "profile", "deepep_subgroup_preflight"}:
            raise ValueError(f"unsupported phase kind in {phase_name}")
        launch_mode = phase.get("launch_mode", "srun")
        if launch_mode not in {
            "srun",
            "ssh_extern",
            "ssh_extern_detached",
            "ssh_extern_gateway_detached",
        }:
            raise ValueError(f"unsupported launch mode in {phase_name}: {launch_mode}")
        if launch_mode in {
            "ssh_extern",
            "ssh_extern_detached",
            "ssh_extern_gateway_detached",
        }:
            if phase["kind"] not in {"train", "profile"}:
                raise ValueError(
                    f"extern launch mode only supports train or profile phases: {phase_name}"
                )
            if int(phase.get("local_ranks_per_node", 0)) != int(slurm["gpus_per_node"]):
                raise ValueError(
                    f"extern phase {phase_name} must use one local rank per allocated GPU"
                )
            if phase.get("cuda_visible_devices") != "0,1,2,3":
                raise ValueError(
                    f"extern phase {phase_name} must pin exactly the four local GPUs"
                )
            required_nccl = phase.get("requires_runtime_nccl_version")
            if required_nccl is not None and required_nccl != "2.30.7":
                raise ValueError(
                    f"extern phase {phase_name} has an unsupported required NCCL version"
                )
        for key in frozen_keys:
            expected_value = frozen_values.get(key, template_values.get(key))
            if key not in phase.get("overrides", {}):
                continue
            actual_value = str(phase["overrides"][key])
            if actual_value == expected_value:
                continue
            declared_variations = set(phase.get("declared_variations", []))
            if (
                flexible_enabled
                and key in allowed_variation_keys
                and key in declared_variations
                and phase.get("semantic_class") in allowed_semantic_classes
            ):
                continue
            if key == "model.hybrid_layer_pattern" and is_topology_only_hybrid_pipe_layout(
                phase, expected=expected_value, actual=actual_value
            ):
                continue
            raise ValueError(f"phase {phase_name} changes frozen setting {key}")
        if flexible_enabled:
            semantic_class = phase.get("semantic_class")
            if semantic_class not in allowed_semantic_classes:
                raise ValueError(f"phase {phase_name} needs a declared semantic_class")
            undeclared = {
                key
                for key in phase.get("declared_variations", [])
                if key not in allowed_variation_keys
            }
            if undeclared:
                raise ValueError(
                    f"phase {phase_name} declares unsupported variations: {sorted(undeclared)}"
                )
        if phase["kind"] == "profile" and not phase.get("throughput_evidence") is False:
            raise ValueError(f"profile phase {phase_name} must be marked throughput_evidence=false")
        if phase.get("requires_p2p_batch_sync_disabled_evidence") and phase.get(
            "overrides", {}
        ).get("model.batch_p2p_sync") != "false":
            raise ValueError(
                f"phase {phase_name} requires a false model.batch_p2p_sync override"
            )
        if phase.get("srun_overlap") and phase["kind"] != "deepep_subgroup_preflight":
            orphan_ids = phase.get("proven_orphan_step_ids", [])
            expected_prefix = f"{slurm['job_id']}."
            if not orphan_ids or len(orphan_ids) != len(set(orphan_ids)) or any(
                not str(item).startswith(expected_prefix) for item in orphan_ids
            ):
                raise ValueError(
                    f"overlap phase {phase_name} requires exact proven orphan step IDs"
                )
        if phase["kind"] == "deepep_subgroup_preflight":
            if phase.get("throughput_evidence") is not False:
                raise ValueError(
                    f"DeepEP preflight {phase_name} must be marked throughput_evidence=false"
                )
            script = Path(profile["repo_root"]) / str(phase.get("script", ""))
            if not script.is_file():
                raise ValueError(f"DeepEP preflight script does not exist: {script}")
            if phase.get("env", {}).get("EP_REUSE_NCCL_COMM") != "0":
                raise ValueError(f"DeepEP preflight {phase_name} must force EP_REUSE_NCCL_COMM=0")
            if int(phase.get("ntasks", 0)) != 8 or int(phase.get("ntasks_per_node", 0)) != 4:
                raise ValueError(f"DeepEP preflight {phase_name} requires eight ranks across two nodes")
            orphan_ids = phase.get("proven_orphan_step_ids", [])
            if phase.get("srun_overlap") is not True or not orphan_ids:
                raise ValueError(
                    f"DeepEP preflight {phase_name} requires an explicit orphan allowlist for overlap"
                )
            expected_prefix = f"{slurm['job_id']}."
            if len(orphan_ids) != len(set(orphan_ids)) or any(
                not str(item).startswith(expected_prefix) for item in orphan_ids
            ):
                raise ValueError(f"invalid proven orphan step IDs in {phase_name}")
