#!/usr/bin/env python3
"""Profiler-led Stage-2 Otus MFU optimization inside an existing allocation.

This module is deliberately conservative: it never submits or cancels Slurm
jobs, never edits Megatron-LM, and never promotes profiled timing as throughput
evidence.  It turns one existing two-node allocation into reproducible ``srun``
job steps, records receipts, and makes the next experiment depend on measured
critical-path exposure rather than a free-form knob sweep.
"""

from __future__ import annotations

import argparse
import csv
import copy
from contextlib import contextmanager
import datetime as dt
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import sqlite3
import statistics
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping, Sequence


ITER_RE = re.compile(
    r"iteration\s+(\d+)/\s*(\d+).*?elapsed time per iteration \(ms\):\s*([0-9.]+)"
    r".*?throughput per GPU \(TFLOP/s/GPU\):\s*([0-9.]+).*?lm loss:\s*([0-9.Ee+-]+)"
    r".*?grad norm:\s*([0-9.Ee+-]+).*?number of skipped iterations:\s*(\d+)"
    r".*?number of nan iterations:\s*(\d+)"
)
MEMORY_LINE_RE = re.compile(
    r"\[Rank\s+(\d+)\][^\n]*?memory \(GB\) \| (.*?)(?=\[Rank\s+\d+\]|\n|$)"
)
MEMORY_VALUE_RE = re.compile(r"([a-z0-9-]+):\s*([0-9.]+)", re.I)
DROP_RE = re.compile(
    r"\[moe_token_drop\].*?dropped_assignment_rate:\s*([0-9.]+).*?"
    r"tokens_with_zero_kept_experts:\s*([0-9.]+)",
    re.I,
)
FUSED_GUARD = "TEGroupedMLP with_fused_impl=True has_fused_forward=True"
MOE_ACT_RECOMPUTE_GUARD = "activation_recompute=True activation_recompute_api=True"
FUSED_MOE_ACT_CHECKPOINT_GUARD = (
    "[study_te_fused_moe_act] checkpoint_active=True with_fused_impl=True activation_recompute=True"
)
P2P_BATCH_SYNC_DISABLED_GUARD = (
    "[study_p2p_runtime] batch_p2p_comm=True batch_p2p_sync=False overlap_p2p_comm=False"
)
LAYERNORM_RECOMPUTE_GUARD = (
    "layernorm_recompute=True available_layernorm_paths_recomputed=True"
)
CUDA_GRAPH_CAPTURE_GUARD = "Start CUDA Graphs capture"
ERROR_MARKERS = (
    "out of memory",
    "traceback (most recent call last)",
    "childfailederror",
    "segmentation fault",
    "floatingpointerror",
)
MAX_STEP_COUNT_RE = re.compile(r"^MaxStepCount\s*=\s*(\d+)\s*$", re.MULTILINE)
NCCL_VERSION_RE = re.compile(r"NCCL version\s+(\d+\.\d+\.\d+)", re.I)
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


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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


def _load_profile_mapping(path: Path, *, stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Resolve focused profile inheritance before template expansion and validation."""

    path = path.resolve()
    if path in stack:
        chain = " -> ".join(str(item) for item in (*stack, path))
        raise ValueError(f"cyclic profile inheritance: {chain}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    base_reference = raw.pop("extends_profile", None)
    replace_sections = set(raw.pop("replace_sections", []))
    if base_reference:
        base_path = (path.parent / str(base_reference)).resolve()
        base = _load_profile_mapping(base_path, stack=(*stack, path))
        for section in replace_sections:
            base.pop(section, None)
        profile = _merge_profile_mapping(base, raw)
        profile["derived_from_profile"] = str(base_path)
    else:
        if replace_sections:
            raise ValueError("replace_sections requires extends_profile")
        profile = raw
    return profile


def load_profile(path: Path) -> dict[str, Any]:
    profile = _load_profile_mapping(path)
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
    reservation = slurm.get("reservation")
    holder_reservation = profile.get("holder", {}).get("reservation")
    if reservation not in {None, "", "(null)"}:
        if not isinstance(reservation, str) or not reservation.strip():
            raise ValueError("holder reservation must be a non-empty exact name")
        if holder_reservation != reservation:
            raise ValueError("holder reservation must match slurm.reservation exactly")
    elif holder_reservation not in {None, "", "(null)"}:
        raise ValueError("holder reservation requires an exact slurm.reservation")
    if slurm.get("partition") != "gpu_h100" or slurm.get("account") != "hpc-prf-merlin":
        raise ValueError("unexpected Otus partition or account")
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
        if phase["kind"] not in {
            "train",
            "profile",
            "deepep_subgroup_preflight",
            "ep4_dp2_topology_preflight",
            "dp2_collective_bandwidth_preflight",
        }:
            raise ValueError(f"unsupported phase kind in {phase_name}")
        model_authorization = phase.get("requires_explicit_full_model_authorization", False)
        if not isinstance(model_authorization, bool):
            raise ValueError(
                f"phase {phase_name} requires_explicit_full_model_authorization must be boolean"
            )
        if model_authorization and phase["kind"] not in {"train", "profile"}:
            raise ValueError(
                f"only train/profile phases may require explicit full-model authorization: {phase_name}"
            )
        unset_env = phase.get("unset_env", [])
        if not isinstance(unset_env, list) or any(
            not isinstance(key, str)
            or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) is None
            for key in unset_env
        ):
            raise ValueError(f"phase {phase_name} has an invalid unset_env declaration")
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
        node_subset = phase.get("node_subset")
        if node_subset is not None:
            if (
                not isinstance(node_subset, list)
                or not node_subset
                or not all(isinstance(node, str) and node for node in node_subset)
                or len(node_subset) != len(set(node_subset))
            ):
                raise ValueError(f"phase {phase_name} has an invalid node_subset")
            if len(node_subset) >= int(slurm["nodes"]):
                raise ValueError(
                    f"phase {phase_name} node_subset must be a strict subset of the holder"
                )
            if launch_mode != "srun" or phase["kind"] not in {"train", "profile"}:
                raise ValueError(
                    f"phase {phase_name} node_subset is only supported for srun train/profile phases"
                )
            if phase.get("measurement_scope") != "one_node_diagnostic":
                raise ValueError(
                    f"phase {phase_name} node_subset requires measurement_scope=one_node_diagnostic"
                )
            if int(phase.get("ntasks", len(node_subset))) != len(node_subset):
                raise ValueError(
                    f"phase {phase_name} node_subset must use exactly one task per selected node"
                )
            if int(phase.get("ntasks_per_node", 1)) != 1:
                raise ValueError(
                    f"phase {phase_name} node_subset must use one task per node"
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
        token_drop_policy = str(
            phase.get(
                "token_drop_policy",
                "zero" if phase.get("requires_drop_evidence") else "not_required",
            )
        )
        if token_drop_policy not in {"zero", "allow_measured", "not_required", "reference_zero"}:
            raise ValueError(
                f"phase {phase_name} has unsupported token_drop_policy: {token_drop_policy}"
            )
        if token_drop_policy == "reference_zero":
            reference_phase = phase.get("token_drop_reference_phase")
            if (
                phase["kind"] not in {"train", "profile"}
                or not isinstance(reference_phase, str)
                or not reference_phase
                or reference_phase == phase_name
                or reference_phase not in profile["phases"]
            ):
                raise ValueError(
                    f"phase {phase_name} reference_zero token-drop policy needs another phase"
                )
        if phase.get("requires_p2p_batch_sync_disabled_evidence") and phase.get(
            "overrides", {}
        ).get("model.batch_p2p_sync") != "false":
            raise ValueError(
                f"phase {phase_name} requires a false model.batch_p2p_sync override"
            )
        if phase.get("srun_overlap") and phase["kind"] not in {
            "deepep_subgroup_preflight",
            "ep4_dp2_topology_preflight",
            "dp2_collective_bandwidth_preflight",
        }:
            orphan_ids = phase.get("proven_orphan_step_ids", [])
            expected_prefix = f"{slurm['job_id']}."
            if not orphan_ids or len(orphan_ids) != len(set(orphan_ids)) or any(
                not str(item).startswith(expected_prefix) for item in orphan_ids
            ):
                raise ValueError(
                    f"overlap phase {phase_name} requires exact proven orphan step IDs"
                )
        if phase["kind"] in {
            "deepep_subgroup_preflight",
            "ep4_dp2_topology_preflight",
            "dp2_collective_bandwidth_preflight",
        }:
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
            if phase["kind"] == "ep4_dp2_topology_preflight":
                if phase.get("script") not in {
                    "scripts/qwen3_deepep_ep4_dp2_topology_preflight.py",
                    "scripts/qwen3_deepep_ep4_dp2_topology_preflight_v2.py",
                    "scripts/qwen3_deepep_ep4_dp2_topology_preflight_sm24_v3.py",
                }:
                    raise ValueError(
                        f"EP4/DP2 topology preflight {phase_name} must use the bounded topology script"
                    )
                if phase.get("env", {}).get("DEEPEP_USE_ELASTIC_COMPAT") != "1":
                    raise ValueError(
                        f"EP4/DP2 topology preflight {phase_name} must retain ElasticCompat"
                    )
                if phase.get("env", {}).get("NCCL_NET_GDR_LEVEL") != "LOC":
                    raise ValueError(
                        f"EP4/DP2 topology preflight {phase_name} must use the already passing LOC NCCL path"
                    )
                if phase.get("role") != "diagnostic_only_no_model_local_ep4_crossnode_dp2_topology_gate":
                    raise ValueError(
                        f"EP4/DP2 topology preflight {phase_name} must remain diagnostic-only"
                    )
                expected_deepep_num_sms = int(phase.get("expected_deepep_num_sms", 20))
                if expected_deepep_num_sms not in {20, 24}:
                    raise ValueError(
                        f"EP4/DP2 topology preflight {phase_name} has an unsupported DeepEP SM count"
                    )
                if phase.get("script").endswith("_sm24_v3.py") and (
                    expected_deepep_num_sms != 24
                    or phase.get("env", {}).get("QWEN_DEEPEP_NUM_SMS") != "24"
                ):
                    raise ValueError(
                        f"EP4/DP2 topology preflight {phase_name} must self-check DeepEP SM24"
                    )
                max_forward_abs_error = float(phase.get("max_forward_abs_error", 0.0))
                if not 0.0 <= max_forward_abs_error <= 0.03125:
                    raise ValueError(
                        f"EP4/DP2 topology preflight {phase_name} has an unsafe forward-error bound"
                    )
            elif phase["kind"] == "dp2_collective_bandwidth_preflight":
                expected_gdr_level = str(
                    phase.get("expected_nccl_net_gdr_level", "LOC")
                )
                expected_cross_nic = phase.get("expected_nccl_cross_nic")
                transport_variants = {
                    ("LOC", None): (
                        "diagnostic_only_no_model_mcore_distopt_dp2_collective_gate",
                        "scripts/qwen3_dp2_collective_bandwidth_preflight.py",
                    ),
                    ("PXB", None): (
                        "diagnostic_only_no_model_mcore_distopt_dp2_collective_gdr_pxb_comparison",
                        "scripts/qwen3_dp2_collective_bandwidth_preflight_v2.py",
                    ),
                    ("PIX", None): (
                        "diagnostic_only_no_model_mcore_distopt_dp2_collective_gdr_pix_comparison",
                        "scripts/qwen3_dp2_collective_bandwidth_preflight_v2.py",
                    ),
                    ("LOC", "0"): (
                        "diagnostic_only_no_model_mcore_distopt_dp2_collective_loc_crossnic0_comparison",
                        "scripts/qwen3_dp2_collective_bandwidth_preflight_v2.py",
                    ),
                }
                variant = (expected_gdr_level, expected_cross_nic)
                if variant not in transport_variants:
                    raise ValueError(
                        f"DP2 collective preflight {phase_name} has an unsupported transport variant"
                    )
                expected_role, expected_script = transport_variants[variant]
                if phase.get("script") != expected_script:
                    raise ValueError(
                        f"DP2 collective preflight {phase_name} must use the bounded collective script"
                    )
                if phase.get("env", {}).get("DEEPEP_USE_ELASTIC_COMPAT") != "1":
                    raise ValueError(
                        f"DP2 collective preflight {phase_name} must retain the validated runtime layer"
                    )
                if phase.get("env", {}).get("NCCL_NET_GDR_LEVEL") != expected_gdr_level:
                    raise ValueError(
                        f"DP2 collective preflight {phase_name} must use its declared NCCL GDR path"
                    )
                if (
                    phase.get("env", {}).get("QWEN_EXPECTED_NCCL_NET_GDR_LEVEL")
                    != expected_gdr_level
                ):
                    raise ValueError(
                        f"DP2 collective preflight {phase_name} must self-check its declared GDR path"
                    )
                if expected_cross_nic is not None and (
                    phase.get("env", {}).get("NCCL_CROSS_NIC") != expected_cross_nic
                    or phase.get("env", {}).get("QWEN_EXPECTED_NCCL_CROSS_NIC")
                    != expected_cross_nic
                ):
                    raise ValueError(
                        f"DP2 collective preflight {phase_name} must self-check its declared NCCL cross-NIC setting"
                    )
                if phase.get("role") != expected_role:
                    raise ValueError(
                        f"DP2 collective preflight {phase_name} must remain diagnostic-only"
                    )
                if int(phase.get("expected_bucket_parameters", 0)) != 40_000_000:
                    raise ValueError(
                        f"DP2 collective preflight {phase_name} must use MCore's 40M-parameter bucket"
                    )
            orphan_ids = phase.get("proven_orphan_step_ids", [])
            if phase.get("srun_overlap") is True:
                if not orphan_ids:
                    raise ValueError(
                        f"DeepEP preflight {phase_name} requires an explicit orphan allowlist for overlap"
                    )
                expected_prefix = f"{slurm['job_id']}."
                if len(orphan_ids) != len(set(orphan_ids)) or any(
                    not str(item).startswith(expected_prefix) for item in orphan_ids
                ):
                    raise ValueError(f"invalid proven orphan step IDs in {phase_name}")
            elif phase.get("requires_clean_holder") is not True:
                raise ValueError(
                    f"DeepEP preflight {phase_name} must either use overlap with proven orphan "
                    "steps or require an empty holder"
                )
            elif orphan_ids:
                raise ValueError(
                    f"clean-holder DeepEP preflight {phase_name} must not allowlist orphan steps"
                )


def run_checked(command: Sequence[str], *, cwd: Path | None = None) -> str:
    result = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"command failed ({result.returncode}): {shlex.join(command)}\n"
            f"stdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
        )
    return result.stdout


def parse_job_line(line: str) -> dict[str, str]:
    return dict(re.findall(r"(?:^|\s)([A-Za-z][A-Za-z0-9_/]*?)=(\S+)", line))


def summarize_step_budget(job_id: str, raw_job_ids: str, max_step_count: int) -> dict[str, Any]:
    """Summarize numeric Slurm steps without counting batch/extern records."""

    prefix = f"{job_id}."
    numeric_ids: list[int] = []
    for line in raw_job_ids.splitlines():
        value = line.strip().split("|", 1)[0]
        if not value.startswith(prefix):
            continue
        suffix = value[len(prefix) :]
        if suffix.isdigit():
            numeric_ids.append(int(suffix))
    highest = max(numeric_ids, default=-1)
    next_step_id = highest + 1
    return {
        "max_step_count": int(max_step_count),
        "numeric_step_records": len(set(numeric_ids)),
        "highest_numeric_step_id": highest if highest >= 0 else None,
        "next_step_id": next_step_id,
        "remaining_step_ids": max(0, int(max_step_count) - next_step_id),
        "exhausted": next_step_id >= int(max_step_count),
    }


def slurm_step_budget(profile: dict[str, Any], inventory_result: dict[str, Any]) -> dict[str, Any]:
    """Read the live controller limit and accounting high-water mark."""

    slurm = profile["slurm"]
    config = run_checked([slurm["scontrol_bin"], "show", "config"])
    match = MAX_STEP_COUNT_RE.search(config)
    if not match:
        raise RuntimeError("Slurm configuration did not report MaxStepCount")
    start_time = inventory_result.get("start_time")
    command = [
        slurm["sacct_bin"],
        "-j",
        str(slurm["job_id"]),
        "-n",
        "-P",
        "--format=JobIDRaw",
    ]
    if start_time:
        command.extend(["--starttime", str(start_time)])
    raw_job_ids = run_checked(command)
    result = summarize_step_budget(
        str(slurm["job_id"]), raw_job_ids, int(match.group(1))
    )
    result["minimum_remaining_steps_before_launch"] = int(
        slurm.get("minimum_remaining_steps_before_launch", 1)
    )
    return result


def gpu_status_command(profile: dict[str, Any], node: str) -> list[str]:
    """Build a PAM-adopted read-only GPU query that creates no Slurm step."""

    return [
        profile["slurm"]["ssh_bin"],
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        node,
        "nvidia-smi --query-gpu=name,pci.bus_id,index,uuid,utilization.gpu,memory.used,memory.total,power.draw,power.limit "
        "--format=csv,noheader,nounits",
    ]


def ssh_command(profile: dict[str, Any], node: str, remote_command: Sequence[str]) -> list[str]:
    """Return a non-interactive SSH command for an adopted allocation session."""

    return [
        profile["slurm"]["ssh_bin"],
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        node,
        shlex.join(remote_command),
    ]


def extern_preflight_command(profile: dict[str, Any], node: str) -> list[str]:
    """Probe SSH adoption and GPU idleness without creating a Slurm step."""

    shell = "; ".join(
        [
            "set -eo pipefail",
            "printf 'EXTERN_HOSTNAME=%s\\n' \"$(hostname -s)\"",
            "printf 'EXTERN_SLURM_JOB_ID=%s\\n' \"${SLURM_JOB_ID:-}\"",
            "printf 'EXTERN_CGROUPS_BEGIN\\n'",
            "cat /proc/self/cgroup",
            "printf 'EXTERN_CGROUPS_END\\n'",
            "printf 'EXTERN_GPU_COUNT=%s\\n' \"$(nvidia-smi -L | wc -l)\"",
            "extern_pids=\"$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null || true)\"",
            "extern_pid_count=\"$(printf '%s\\n' \"$extern_pids\" | sed '/^[[:space:]]*$/d' | wc -l)\"",
            "printf 'EXTERN_GPU_COMPUTE_PID_COUNT=%s\\n' \"$extern_pid_count\"",
            "printf 'EXTERN_GPU_COMPUTE_PIDS=%s\\n' \"$(printf '%s' \"$extern_pids\" | tr '\\n' ',')\"",
        ]
    )
    return ssh_command(profile, node, ["/bin/bash", "-lc", shell])


def parse_extern_preflight(
    output: str, *, expected_node: str, job_id: str, gpus_per_node: int
) -> dict[str, Any]:
    """Parse a fail-closed extern adoption probe receipt."""

    values: dict[str, str] = {}
    for line in output.splitlines():
        if line.startswith("EXTERN_") and "=" in line:
            key, value = line.split("=", 1)
            values[key] = value.strip()
    cgroup_match = re.search(
        r"EXTERN_CGROUPS_BEGIN\n(?P<cgroups>.*?)\nEXTERN_CGROUPS_END",
        output,
        re.DOTALL,
    )
    cgroups = cgroup_match.group("cgroups") if cgroup_match else ""
    try:
        gpu_count = int(values.get("EXTERN_GPU_COUNT", "-1"))
        compute_pid_count = int(values.get("EXTERN_GPU_COMPUTE_PID_COUNT", "-1"))
    except ValueError:
        gpu_count = compute_pid_count = -1
    expected_cgroup = f"job_{job_id}/step_extern"
    checks = {
        "hostname_matches": values.get("EXTERN_HOSTNAME") == expected_node,
        "slurm_job_matches": values.get("EXTERN_SLURM_JOB_ID") == job_id,
        "adopted_extern_cgroup": expected_cgroup in cgroups,
        "four_local_gpus_visible": gpu_count == gpus_per_node,
        "no_compute_processes": compute_pid_count == 0,
    }
    return {
        "node": expected_node,
        "valid": all(checks.values()),
        "checks": checks,
        "gpu_count": gpu_count,
        "compute_pid_count": compute_pid_count,
        "compute_pids": values.get("EXTERN_GPU_COMPUTE_PIDS", ""),
        "cgroups": cgroups.splitlines(),
        "raw_output": output,
    }


def extern_leader_command(
    profile: dict[str, Any],
    phase_name: str,
    phase: dict[str, Any],
    inv: dict[str, Any],
    *,
    node: str,
    node_rank: int,
    root: Path | None = None,
    detached: bool = False,
) -> tuple[list[str], list[str]]:
    """Build one of two tracked SSH leaders for a four-rank local torchrun.

    The worker is put in its own remote session.  Its PID/PGID is written to
    the phase receipt directory before it can reach training, so the local
    controller can safely terminate exactly that remote process group if the
    peer node fails.  Merely killing the local ``ssh`` client is insufficient
    on PAM-adopted nodes: its remote child can otherwise survive the lost SSH
    connection and retain all four GPUs. ``detached`` deliberately keeps the
    worker in Slurm's adopted extern cgroup while allowing the short local SSH
    client to return, for control planes that cannot remain alive for a full
    long measurement.
    """

    worker_args = [
        "_worker",
        "--profile",
        str(Path(profile["_profile_path"]).resolve()),
        "--phase",
        phase_name,
        "--master-addr",
        inv["master_addr"],
    ]
    worker_shell = setup_shell(profile, phase, worker_args)
    timeout_command = [
        "/usr/bin/env",
        f"SLURM_NODEID={node_rank}",
        f"CUDA_VISIBLE_DEVICES={phase['cuda_visible_devices']}",
        "/usr/bin/timeout",
        "--signal=TERM",
        "--kill-after=120s",
        f"{int(phase['timeout_seconds'])}s",
        "/bin/bash",
        "-lc",
        worker_shell,
    ]
    receipt_root = root if root is not None else phase_root(profile, phase_name)
    metadata_path = receipt_root / f"extern_remote_leader_{node}.env"
    timeout_shell = shlex.join(timeout_command)
    metadata_q = shlex.quote(str(metadata_path))
    phase_q = shlex.quote(phase_name)
    node_q = shlex.quote(node)
    job_q = shlex.quote(str(profile["slurm"]["job_id"]))
    if detached:
        log_q = shlex.quote(str(receipt_root / "logs" / f"extern_node_{node}.log"))
        wrapper = "\n".join(
            [
                "set -euo pipefail",
                f"metadata_path={metadata_q}",
                f"expected_phase={phase_q}",
                f"expected_node={node_q}",
                f"expected_job={job_q}",
                f"/usr/bin/setsid {timeout_shell} </dev/null >> {log_q} 2>&1 &",
                "worker_pid=$!",
                "worker_pgid=\"$(ps -o pgid= -p \"$worker_pid\" | tr -d '[:space:]')\"",
                "case \"$worker_pid\" in ''|*[!0-9]*) exit 70 ;; esac",
                "case \"$worker_pgid\" in ''|*[!0-9]*) exit 71 ;; esac",
                "metadata_tmp=\"${metadata_path}.tmp.$$\"",
                "printf 'remote_pid=%s\\nremote_pgid=%s\\nnode=%s\\nphase=%s\\njob_id=%s\\ncgroup=%s\\n' \"$worker_pid\" \"$worker_pgid\" \"$expected_node\" \"$expected_phase\" \"$expected_job\" \"$(tr '\\n' ',' </proc/self/cgroup)\" > \"$metadata_tmp\"",
                "mv -f \"$metadata_tmp\" \"$metadata_path\"",
                "exit 0",
            ]
        )
        remote = ["/bin/bash", "-lc", wrapper]
        return ssh_command(profile, node, remote), remote
    wrapper = "\n".join(
        [
            "set -euo pipefail",
            f"metadata_path={metadata_q}",
            f"expected_phase={phase_q}",
            f"expected_node={node_q}",
            f"expected_job={job_q}",
            "worker_pid=''",
            "worker_pgid=''",
            "terminate_worker() {",
            "  cleanup_status=\"$1\"",
            "  trap - EXIT HUP INT TERM",
            "  if [ -n \"${worker_pid:-}\" ] && kill -0 \"$worker_pid\" 2>/dev/null; then",
            "    current_pgid=\"$(ps -o pgid= -p \"$worker_pid\" | tr -d '[:space:]')\"",
            "    if [ \"$current_pgid\" = \"${worker_pgid:-}\" ] && [ \"$worker_pgid\" != \"$(ps -o pgid= -p $$ | tr -d '[:space:]')\" ]; then",
            "      kill -TERM -- \"-$worker_pgid\" 2>/dev/null || true",
            "      for _ in $(seq 1 20); do",
            "        kill -0 \"$worker_pid\" 2>/dev/null || break",
            "        sleep 1",
            "      done",
            "      if kill -0 \"$worker_pid\" 2>/dev/null; then",
            "        kill -KILL -- \"-$worker_pgid\" 2>/dev/null || true",
            "      fi",
            "    fi",
            "  fi",
            "  exit \"$cleanup_status\"",
            "}",
            "trap 'terminate_worker \"$?\"' EXIT",
            "trap 'terminate_worker 129' HUP",
            "trap 'terminate_worker 130' INT",
            "trap 'terminate_worker 143' TERM",
            f"/usr/bin/setsid {timeout_shell} &",
            "worker_pid=$!",
            "worker_pgid=\"$(ps -o pgid= -p \"$worker_pid\" | tr -d '[:space:]')\"",
            "case \"$worker_pid\" in ''|*[!0-9]*) exit 70 ;; esac",
            "case \"$worker_pgid\" in ''|*[!0-9]*) exit 71 ;; esac",
            "metadata_tmp=\"${metadata_path}.tmp.$$\"",
            "printf 'remote_pid=%s\\nremote_pgid=%s\\nnode=%s\\nphase=%s\\njob_id=%s\\ncgroup=%s\\n' \"$worker_pid\" \"$worker_pgid\" \"$expected_node\" \"$expected_phase\" \"$expected_job\" \"$(tr '\\n' ',' </proc/self/cgroup)\" > \"$metadata_tmp\"",
            "mv -f \"$metadata_tmp\" \"$metadata_path\"",
            "wait \"$worker_pid\"",
            "worker_status=$?",
            "trap - EXIT HUP INT TERM",
            "exit \"$worker_status\"",
        ]
    )
    remote = ["/bin/bash", "-lc", wrapper]
    return ssh_command(profile, node, remote), remote


def gpu_status(profile: dict[str, Any]) -> dict[str, Any]:
    """Query allocated GPUs through the existing extern cgroup, never srun."""

    inv = inventory(profile, reject_active_steps=False)
    nodes: dict[str, list[str]] = {}
    for node in inv["nodes"]:
        output = run_checked(gpu_status_command(profile, node))
        nodes[node] = [line for line in output.splitlines() if line.strip()]
    return {
        "timestamp": now(),
        "job_id": inv["job_id"],
        "state": inv["state"],
        "nodes": nodes,
        "launch_mechanism": "ssh_pam_slurm_adopt_read_only",
        "creates_slurm_step": False,
    }


def inventory(
    profile: dict[str, Any],
    *,
    reject_active_steps: bool = True,
    proven_orphan_step_ids: Sequence[str] = (),
) -> dict[str, Any]:
    slurm = profile["slurm"]
    job_id = str(slurm["job_id"])
    raw = run_checked([slurm["scontrol_bin"], "show", "job", job_id, "-o"]).strip()
    fields = parse_job_line(raw)
    if fields.get("JobState") != "RUNNING":
        raise RuntimeError(f"holder {job_id} is not RUNNING: {fields.get('JobState')}")
    if fields.get("Partition") != slurm["partition"]:
        raise RuntimeError(f"holder partition mismatch: {fields.get('Partition')}")
    if fields.get("Account") != slurm["account"]:
        raise RuntimeError(f"holder account mismatch: {fields.get('Account')}")
    if int(fields.get("NumNodes", "0")) != int(slurm["nodes"]):
        raise RuntimeError(f"holder node mismatch: {fields.get('NumNodes')}")
    expected_gpus = int(slurm["nodes"]) * int(slurm["gpus_per_node"])
    alloc = fields.get("AllocTRES", "")
    if f"gres/gpu:h100={expected_gpus}" not in alloc:
        raise RuntimeError(f"holder GPU mismatch: {alloc}")
    expected_reservation = slurm.get("reservation")
    actual_reservation = fields.get("Reservation", "(null)")
    if expected_reservation in {None, "", "(null)"}:
        if actual_reservation not in {"(null)", ""}:
            raise RuntimeError(f"unexpected holder reservation: {actual_reservation}")
    elif actual_reservation != expected_reservation:
        raise RuntimeError(
            "holder reservation mismatch: "
            f"expected {expected_reservation!r}, got {actual_reservation!r}"
        )

    nodes = run_checked([slurm["scontrol_bin"], "show", "hostnames", fields["NodeList"]]).split()
    step_query = [slurm["squeue_bin"], "--steps", "-j", job_id, "-h", "-o", "%i|%M|%N"]
    raw_steps = run_checked(step_query)
    active = [
        line
        for line in raw_steps.splitlines()
        if line and not line.split("|", 1)[0].endswith((".batch", ".extern"))
    ]
    orphan_ids = {str(item) for item in proven_orphan_step_ids}

    def split_active(lines: Sequence[str]) -> tuple[list[str], list[str]]:
        proven = [line for line in lines if line.split("|", 1)[0] in orphan_ids]
        unexpected = [line for line in lines if line.split("|", 1)[0] not in orphan_ids]
        return proven, unexpected

    proven_orphans, unexpected_active = split_active(active)
    # Short monitoring probes can still be tearing down when the first query
    # lands. Poll for at most 12 seconds at sub-second cadence: a persistent
    # experiment remains visible and is rejected, while a periodic one-second
    # probe cannot phase-lock with a coarse polling interval. The eventual
    # srun remains --exclusive, so a race after this check queues rather than
    # overlaps the experiment.
    for _ in range(48):
        if not unexpected_active or not reject_active_steps:
            break
        time.sleep(0.25)
        raw_steps = run_checked(step_query)
        active = [
            line
            for line in raw_steps.splitlines()
            if line and not line.split("|", 1)[0].endswith((".batch", ".extern"))
        ]
        proven_orphans, unexpected_active = split_active(active)
    if unexpected_active and reject_active_steps:
        raise RuntimeError(
            f"holder already has an active experiment step: {unexpected_active}"
        )
    missing_orphans = sorted(orphan_ids - {line.split("|", 1)[0] for line in proven_orphans})
    return {
        "timestamp": now(),
        "job_id": job_id,
        "state": fields["JobState"],
        "partition": fields.get("Partition"),
        "account": fields.get("Account"),
        "nodes": nodes,
        "master_addr": nodes[0],
        "alloc_tres": alloc,
        "start_time": fields.get("StartTime"),
        "end_time": fields.get("EndTime"),
        "time_limit": fields.get("TimeLimit"),
        "reservation": fields.get("Reservation", "(null)"),
        "active_experiment_steps": unexpected_active,
        "proven_orphan_step_records": proven_orphans,
        "missing_proven_orphan_step_ids": missing_orphans,
        "raw": raw,
    }


def merged_environment(profile: dict[str, Any], phase: dict[str, Any]) -> dict[str, str]:
    runtime = profile["runtime"]
    env_path = phase.get("conda_env", runtime["conda_env"])
    env = {str(k): str(v) for k, v in runtime.get("env", {}).items()}
    env.update({str(k): str(v) for k, v in phase.get("env", {}).items()})
    env["PATH"] = f"{env_path}/bin:{profile['slurm']['slurm_bin_dir']}:/usr/local/bin:/usr/bin:/bin"
    ld_library_path = [str(item) for item in phase.get("ld_library_path_prepend", [])]
    ld_library_path.append(f"{env_path}/lib")
    env["LD_LIBRARY_PATH"] = ":".join(ld_library_path)
    pythonpath = [str(item) for item in phase.get("pythonpath_prepend", [])]
    pythonpath.extend(str(item) for item in runtime["pythonpath"])
    env["PYTHONPATH"] = ":".join(pythonpath)
    return env


def setup_shell(profile: dict[str, Any], phase: dict[str, Any], worker_args: Sequence[str]) -> str:
    runtime = profile["runtime"]
    env_path = phase.get("conda_env", runtime["conda_env"])
    commands = [
        "set -eo pipefail",
        f"source {shlex.quote(runtime['module_init'])}",
        "module purge",
        "module load "
        + " ".join(shlex.quote(item) for item in phase.get("modules", runtime["modules"])),
        f"source {shlex.quote(runtime['conda_base'] + '/etc/profile.d/conda.sh')}",
        f"conda activate {shlex.quote(env_path)}",
    ]
    for key in phase.get("unset_env", []):
        commands.append(f"unset {key}")
    for key, value in sorted(merged_environment(profile, phase).items()):
        commands.append(f"export {key}={shlex.quote(value)}")
    module_path = Path(__file__).resolve()
    commands.append("exec " + shlex.join([f"{env_path}/bin/python", str(module_path), *worker_args]))
    return "; ".join(commands)


def phase_root(profile: dict[str, Any], phase_name: str) -> Path:
    return Path(profile["campaign_root"]) / phase_name


def execution_node_count(profile: dict[str, Any], phase: Mapping[str, Any]) -> int:
    """Return the explicit node count used by one bounded phase."""

    subset = phase.get("node_subset")
    return len(subset) if subset is not None else int(profile["slurm"]["nodes"])


def execution_gpu_count(profile: dict[str, Any], phase: Mapping[str, Any]) -> int:
    """Return the GPU denominator and budget footprint for one phase."""

    return execution_node_count(profile, phase) * int(profile["slurm"]["gpus_per_node"])


def execution_nodes(
    profile: dict[str, Any], phase: Mapping[str, Any], inv: Mapping[str, Any]
) -> list[str]:
    """Resolve a validated diagnostic subset against the live holder inventory."""

    subset = phase.get("node_subset")
    if subset is None:
        # A full-holder command needs only its validated master address and
        # configured node count.  Keeping this empty for synthetic/unit-test
        # inventories avoids fabricating hostnames; live inventory always
        # supplies the concrete list before an actual launch.
        return [str(node) for node in inv.get("nodes", [])]
    available = [str(node) for node in inv.get("nodes", [])]
    if not available:
        raise RuntimeError("node_subset requires the verified holder node inventory")
    selected = [str(node) for node in subset]
    unknown = [node for node in selected if node not in available]
    if unknown:
        raise RuntimeError(
            "phase node_subset is not allocated by the verified holder: " + ", ".join(unknown)
        )
    return selected


def step_command(
    profile: dict[str, Any],
    phase_name: str,
    phase: dict[str, Any],
    inv: dict[str, Any],
) -> list[str]:
    slurm = profile["slurm"]
    nodes = execution_nodes(profile, phase, inv)
    master_addr = nodes[0] if nodes else str(inv.get("master_addr", ""))
    if not master_addr:
        raise RuntimeError("step command requires a validated master address")
    node_count = len(nodes) if phase.get("node_subset") is not None else execution_node_count(profile, phase)
    logs = phase_root(profile, phase_name) / "logs"
    worker_args = [
        "_worker",
        "--profile",
        str(Path(profile["_profile_path"]).resolve()),
        "--phase",
        phase_name,
        "--master-addr",
        master_addr,
    ]
    shell = setup_shell(profile, phase, worker_args)
    ntasks = int(phase.get("ntasks", len(nodes)))
    ntasks_per_node = int(phase.get("ntasks_per_node", 1))
    cpus_per_task = int(phase.get("cpus_per_task", slurm["cpus_per_node"]))
    step_isolation = "--overlap" if phase.get("srun_overlap") else "--exclusive"
    command = [
        "/usr/bin/timeout",
        "--signal=TERM",
        "--kill-after=2m",
        f"{int(phase['timeout_seconds'])}s",
        slurm["srun_bin"],
        f"--jobid={slurm['job_id']}",
        step_isolation,
        f"--nodes={node_count}",
    ]
    if phase.get("node_subset") is not None:
        command.append(f"--nodelist={','.join(nodes)}")
    command.extend(
        [
            f"--ntasks={ntasks}",
        f"--ntasks-per-node={ntasks_per_node}",
        f"--cpus-per-task={cpus_per_task}",
        f"--gpus-per-node={slurm['gpus_per_node']}",
        "--kill-on-bad-exit=1",
        f"--output={logs}/node_%N_task_%t.log",
        "/bin/bash",
        "-lc",
        shell,
        ]
    )
    return command


def replace_keyed_arguments(command: Sequence[str], overrides: dict[str, str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in command:
        if "=" in item and not item.startswith("--"):
            key = item.split("=", 1)[0]
            if key in overrides:
                if key not in seen:
                    result.append(f"{key}={overrides[key]}")
                    seen.add(key)
                continue
        result.append(item)
    for key, value in overrides.items():
        if key not in seen:
            result.append(f"{key}={value}")
    return result


def training_command(
    profile: dict[str, Any], phase: dict[str, Any], master_addr: str, node_rank: str
) -> tuple[str, list[str]]:
    payload = template_payload(profile)
    template = payload["cmd"]
    try:
        python_index = template.index("python")
    except ValueError as exc:
        raise RuntimeError("template has no Python training command") from exc
    command = list(template[python_index:])
    command = [
        item
        for item in command
        if not item.startswith("profiling.use_nsys_profiler=")
        and not item.startswith("profiling.profile_step_")
        and not item.startswith("profiling.profile_ranks=")
        and not item.startswith("checkpoint.save=")
        and not item.startswith("checkpoint.save_interval=")
    ]
    key_overrides = {
        "train.train_iters": str(int(phase["train_iters"])),
        "validation.eval_interval": str(int(phase["train_iters"])),
        # Run length is measurement orchestration, not permission to change
        # the frozen optimization schedule between candidates.
        "scheduler.lr_decay_iters": str(
            int(profile["diagnostic_schedule"]["lr_decay_iters"])
        ),
        "logger.log_interval": str(int(phase["log_interval"])),
        "checkpoint.save": "null",
        "checkpoint.save_interval": "0",
        **{str(k): str(v) for k, v in phase.get("overrides", {}).items()},
    }
    command = replace_keyed_arguments(command, key_overrides)
    positional = {
        "--nnodes": str(execution_node_count(profile, phase)),
        "--master_addr": master_addr,
        "--master_port": str(phase["master_port"]),
        "--node_rank": node_rank,
    }
    for index, item in enumerate(command):
        for key, value in positional.items():
            if item.startswith(key + "="):
                command[index] = f"{key}={value}"
    return payload["cwd"], command


def nsys_command(profile: dict[str, Any], phase_name: str, command: Sequence[str]) -> list[str]:
    phase = profile["phases"][phase_name]
    nsys = phase.get("nsys_bin", profile["runtime"]["nsys_bin"])
    local_output = phase.get("nsys_local_output_prefix")
    output = (
        Path(str(local_output))
        if local_output
        else phase_root(profile, phase_name) / "nsys" / "profile_%h"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    capture_range = str(phase.get("nsys_capture_range", "cudaProfilerApi"))
    if capture_range not in {"cudaProfilerApi", "none"}:
        raise ValueError(f"unsupported Nsight capture range: {capture_range}")
    result = [
        nsys,
        "profile",
        "--sample=none",
        "--trace=cuda,nvtx,osrt",
        "--force-overwrite=true",
    ]
    cuda_event_trace = phase.get("nsys_cuda_event_trace")
    if cuda_event_trace is not None:
        if not isinstance(cuda_event_trace, bool):
            raise ValueError("nsys_cuda_event_trace must be a boolean")
        result.append(
            f"--cuda-event-trace={'true' if cuda_event_trace else 'false'}"
        )
    if capture_range == "cudaProfilerApi":
        result.extend(
            [
                "--capture-range=cudaProfilerApi",
                "--capture-range-end=stop",
            ]
        )
    result.extend(["--output", str(output), *command])
    return result


def worker(profile: dict[str, Any], phase_name: str, master_addr: str) -> int:
    phase = profile["phases"][phase_name]
    if phase["kind"] in {
        "deepep_subgroup_preflight",
        "ep4_dp2_topology_preflight",
        "dp2_collective_bandwidth_preflight",
    }:
        rank = os.environ["SLURM_PROCID"]
        local_rank = os.environ["SLURM_LOCALID"]
        os.environ.update(
            {
                "MASTER_ADDR": master_addr,
                "MASTER_PORT": str(phase["master_port"]),
                "RANK": rank,
                "WORLD_SIZE": os.environ["SLURM_NTASKS"],
                "LOCAL_RANK": local_rank,
            }
        )
        script = Path(profile["repo_root"]) / phase["script"]
        command = [sys.executable, str(script)]
        node = os.uname().nodename.split(".", 1)[0]
        json_dump(
            phase_root(profile, phase_name) / f"effective_command_{node}_rank_{rank}.json",
            {
                "cwd": profile["repo_root"],
                "command": command,
                "environment": merged_environment(profile, phase),
                "node": node,
                "rank": int(rank),
                "local_rank": int(local_rank),
                "timestamp": now(),
            },
        )
        return subprocess.run(command, cwd=profile["repo_root"], check=False).returncode

    node_rank = os.environ.get("SLURM_NODEID", os.environ.get("SLURM_PROCID", "0"))
    cwd, base_command = training_command(profile, phase, master_addr, node_rank)
    command = nsys_command(profile, phase_name, base_command) if phase["kind"] == "profile" else base_command
    root = phase_root(profile, phase_name)
    node = os.uname().nodename.split(".", 1)[0]
    json_dump(
        root / f"effective_command_{node}.json",
        {
            "cwd": cwd,
            "command": command,
            "base_training_command": base_command,
            "environment": merged_environment(profile, phase),
            "node": node,
            "node_rank": node_rank,
            "timestamp": now(),
        },
    )
    result = subprocess.run(command, cwd=cwd, check=False)
    local_output = phase.get("nsys_local_output_prefix")
    if phase["kind"] == "profile" and local_output:
        destination_root = root / "nsys"
        destination_root.mkdir(parents=True, exist_ok=True)
        source_prefix = str(local_output).replace("%h", node)
        copied: list[dict[str, Any]] = []
        for suffix in (".nsys-rep", ".qdrep"):
            source = Path(source_prefix + suffix)
            if not source.is_file():
                continue
            destination = destination_root / f"profile_{node}{suffix}"
            shutil.copy2(source, destination)
            copied.append(
                {
                    "source": str(source),
                    "destination": str(destination),
                    "bytes": destination.stat().st_size,
                }
            )
        json_dump(root / f"nsys_copy_receipt_{node}.json", {"reports": copied, "timestamp": now()})
    return result.returncode


def percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def parse_iteration_records(text: str, *, warmup_iters: int = 0) -> list[dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    for match in ITER_RE.finditer(text):
        iteration, total, elapsed_ms, reported_tflops, loss, grad, skipped, nan = match.groups()
        record = {
            "iteration": int(iteration),
            "total": int(total),
            "elapsed_ms": float(elapsed_ms),
            "reported_tflops_per_gpu": float(reported_tflops),
            "loss": float(loss),
            "grad_norm": float(grad),
            "skipped": int(skipped),
            "nan": int(nan),
        }
        if record["iteration"] >= warmup_iters:
            records[record["iteration"]] = record
    return [records[key] for key in sorted(records)]


def parse_memory(text: str) -> dict[str, Any]:
    per_rank: dict[int, dict[str, float]] = {}
    for match in MEMORY_LINE_RE.finditer(text):
        rank = int(match.group(1))
        values = {key.lower(): float(value) for key, value in MEMORY_VALUE_RE.findall(match.group(2))}
        prior = per_rank.setdefault(rank, {})
        for key, value in values.items():
            prior[key] = max(value, prior.get(key, float("-inf")))
    max_alloc = max(
        (values.get("mem-max-allocated-gigabytes", 0.0) for values in per_rank.values()),
        default=None,
    )
    max_reserved = max(
        (values.get("mem-max-reserved-gigabytes", 0.0) for values in per_rank.values()),
        default=None,
    )
    return {
        "per_rank": {str(rank): values for rank, values in sorted(per_rank.items())},
        "max_allocated_gib": max_alloc,
        "max_reserved_gib": max_reserved,
    }


def stable_plateau(
    records: Sequence[dict[str, Any]],
    *,
    log_interval: int,
    window_steps: int,
    window_count: int,
    max_spread_pct: float,
) -> dict[str, Any]:
    records_per_window = window_steps // log_interval
    need = records_per_window * window_count
    if records_per_window <= 0 or len(records) < need:
        return {"stable": False, "reason": f"need {need} post-warmup log records", "windows": []}
    tail = list(records[-need:])
    windows = []
    for index in range(window_count):
        chunk = tail[index * records_per_window : (index + 1) * records_per_window]
        windows.append(
            {
                "first_iteration": chunk[0]["iteration"],
                "last_iteration": chunk[-1]["iteration"],
                "median_step_ms": statistics.median(item["elapsed_ms"] for item in chunk),
            }
        )
    medians = [item["median_step_ms"] for item in windows]
    spread = (max(medians) - min(medians)) / statistics.mean(medians) * 100
    return {
        "stable": spread <= max_spread_pct,
        "spread_pct": spread,
        "max_spread_pct": max_spread_pct,
        "windows": windows,
    }


def summarize_records(profile: dict[str, Any], phase: dict[str, Any], records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {}
    elapsed = [item["elapsed_ms"] for item in records]
    median_ms = statistics.median(elapsed)
    mean_ms = statistics.mean(elapsed)
    effective_global_batch_size = int(
        phase.get("overrides", {}).get(
            "train.global_batch_size", profile["frozen_contract"]["global_batch_size"]
        )
    )
    total_tokens = effective_global_batch_size * int(profile["frozen_contract"]["seq_length"])
    tokens_per_second = total_tokens / (median_ms / 1000.0)
    logical_flops = 6.0 * int(profile["frozen_contract"]["active_parameters"]) * tokens_per_second
    denominator = (
        execution_gpu_count(profile, phase)
        * float(profile["peak_tflops_per_gpu"])
        * 1e12
    )
    return {
        "first_iteration": records[0]["iteration"],
        "last_iteration": records[-1]["iteration"],
        "records": len(records),
        "median_step_ms": median_ms,
        "mean_step_ms": mean_ms,
        "p90_step_ms": percentile(elapsed, 0.90),
        "p99_step_ms": percentile(elapsed, 0.99),
        "step_time_cv_pct": statistics.pstdev(elapsed) / mean_ms * 100 if len(elapsed) > 1 else 0.0,
        "aggregate_tokens_per_second": tokens_per_second,
        "logical_6n_mfu_pct": logical_flops / denominator * 100,
        "effective_gpu_count": execution_gpu_count(profile, phase),
        "reported_tflops_per_gpu_median": statistics.median(
            item["reported_tflops_per_gpu"] for item in records
        ),
    }


def summarize_phase(profile: dict[str, Any], phase_name: str) -> dict[str, Any]:
    phase = profile["phases"][phase_name]
    logs = sorted((phase_root(profile, phase_name) / "logs").glob("*.log"))
    text = "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in logs)
    if phase["kind"] == "dp2_collective_bandwidth_preflight":
        records = []
        for line in text.splitlines():
            if "QWEN_DP2_COLLECTIVE_" not in line:
                continue
            try:
                payload = json.loads(line[line.index("{") :])
            except (ValueError, json.JSONDecodeError):
                continue
            if payload.get("event") in {
                "QWEN_DP2_COLLECTIVE_PASS",
                "QWEN_DP2_COLLECTIVE_FAIL",
            }:
                records.append(payload)
        by_rank = {int(item["rank"]): item for item in records if "rank" in item}
        expected_ranks = int(phase["ntasks"])
        expected_rank_set = set(range(expected_ranks))
        expected_bucket_parameters = int(phase["expected_bucket_parameters"])
        expected_gdr_level = str(phase.get("expected_nccl_net_gdr_level", "LOC"))
        expected_cross_nic = phase.get("expected_nccl_cross_nic")
        expected_results = {
            ("reduce_scatter_tensor", "bfloat16"),
            ("all_gather_into_tensor", "bfloat16"),
            ("reduce_scatter_tensor", "float32"),
            ("all_gather_into_tensor", "float32"),
        }
        expected_payload_bytes = {
            "bfloat16": expected_bucket_parameters * 2,
            "float32": expected_bucket_parameters * 4,
        }
        error_markers = [marker for marker in ERROR_MARKERS if marker in text.lower()]

        def result_is_valid(item: dict[str, Any]) -> bool:
            try:
                dtype = str(item["dtype"])
                return (
                    (str(item["collective"]), dtype) in expected_results
                    and int(item["bucket_parameters"]) == expected_bucket_parameters
                    and int(item["bucket_payload_bytes"]) == expected_payload_bytes[dtype]
                    and int(item["iterations"]) == 8
                    and item["value_check"] is True
                    and math.isfinite(float(item["median_ms"]))
                    and math.isfinite(float(item["p90_ms"]))
                    and math.isfinite(float(item["algorithmic_gbps"]))
                    and float(item["median_ms"]) > 0.0
                    and float(item["p90_ms"]) > 0.0
                    and float(item["algorithmic_gbps"]) > 0.0
                )
            except (KeyError, TypeError, ValueError):
                return False

        per_record_ok = all(
            item.get("event") == "QWEN_DP2_COLLECTIVE_PASS"
            and int(item.get("bucket_parameters", 0)) == expected_bucket_parameters
            and int(item.get("warmup_iters", 0)) == 2
            and int(item.get("measure_iters", 0)) == 8
            and item.get("backend") == "nccl"
            # The immutable LOC v1 receipt predates the explicit marker; its
            # script hard-coded LOC.  Every newer comparison must emit its
            # declared marker, so a missing value cannot validate PXB.
            and item.get("nccl_net_gdr_level", "LOC") == expected_gdr_level
            and (
                expected_cross_nic is None
                or item.get("nccl_cross_nic") == expected_cross_nic
            )
            and item.get("dp_group_is_world") is False
            and int(item.get("dp_group_size", 0)) == 2
            and int(item.get("dp_group_rank", -1)) == rank // 4
            and item.get("dp_group_ranks") == [rank % 4, rank % 4 + 4]
            and int(item.get("runtime_nccl_version", 0)) == 23007
            and len(item.get("results", [])) == len(expected_results)
            and {
                (str(result.get("collective")), str(result.get("dtype")))
                for result in item.get("results", [])
            }
            == expected_results
            and all(result_is_valid(result) for result in item.get("results", []))
            for rank, item in by_rank.items()
        )
        valid = (
            len(records) == expected_ranks
            and set(by_rank) == expected_rank_set
            and per_record_ok
            and not error_markers
        )
        collective_summary = {}
        for collective, dtype in sorted(expected_results):
            matching = [
                result
                for record in by_rank.values()
                for result in record.get("results", [])
                if (result.get("collective"), result.get("dtype")) == (collective, dtype)
            ]
            if len(matching) == expected_ranks:
                collective_summary[f"{collective}:{dtype}"] = {
                    "median_of_rank_median_ms": statistics.median(
                        float(result["median_ms"]) for result in matching
                    ),
                    "max_rank_p90_ms": max(float(result["p90_ms"]) for result in matching),
                    "median_algorithmic_gbps": statistics.median(
                        float(result["algorithmic_gbps"]) for result in matching
                    ),
                }
        result = {
            "valid": valid,
            "throughput_evidence": False,
            "passing_ranks": sum(
                item.get("event") == "QWEN_DP2_COLLECTIVE_PASS" for item in records
            ),
            "expected_ranks": expected_ranks,
            "unique_ranks": sorted(by_rank),
            "cross_node_dp2_groups": [[0, 4], [1, 5], [2, 6], [3, 7]],
            "expected_bucket_parameters": expected_bucket_parameters,
            "expected_nccl_net_gdr_level": expected_gdr_level,
            "expected_nccl_cross_nic": expected_cross_nic,
            "collective_summary": collective_summary,
            "runtime_error_markers": error_markers,
            "records": records,
            "log_files": [str(path) for path in logs],
        }
        json_dump(phase_root(profile, phase_name) / "metrics.json", result)
        return result
    if phase["kind"] == "ep4_dp2_topology_preflight":
        records = []
        for line in text.splitlines():
            if "DEEPEP_EP4_DP2_TOPOLOGY_" not in line:
                continue
            try:
                payload = json.loads(line[line.index("{") :])
            except (ValueError, json.JSONDecodeError):
                continue
            if payload.get("event") in {
                "DEEPEP_EP4_DP2_TOPOLOGY_PASS",
                "DEEPEP_EP4_DP2_TOPOLOGY_FAIL",
            }:
                records.append(payload)
        by_rank = {int(item["rank"]): item for item in records}
        expected_ranks = int(phase["ntasks"])
        expected_rank_set = set(range(expected_ranks))
        expected_tokens_per_expert_sum = int(
            phase.get("expected_tokens_per_expert_sum", 128)
        )
        expected_deepep_num_sms = int(phase.get("expected_deepep_num_sms", 20))
        max_forward_abs_error = float(phase.get("max_forward_abs_error", 0.0))
        error_markers = [marker for marker in ERROR_MARKERS if marker in text.lower()]
        expected_topology = {
            "num_rdma_ranks": 1,
            "num_nvlink_ranks": 4,
            "num_scaleout_ranks": 1,
            "num_scaleup_ranks": 4,
        }
        per_record_ok = all(
            item.get("event") == "DEEPEP_EP4_DP2_TOPOLOGY_PASS"
            and item.get("ep_group_is_world") is False
            and int(item.get("ep_group_size", 0)) == 4
            and int(item.get("ep_group_rank", -1)) == rank % 4
            and item.get("ep_group_ranks")
            == list(range((rank // 4) * 4, (rank // 4 + 1) * 4))
            and item.get("dp_group_is_world") is False
            and int(item.get("dp_group_size", 0)) == 2
            and int(item.get("dp_group_rank", -1)) == rank // 4
            and item.get("dp_group_ranks") == [rank % 4, rank % 4 + 4]
            and item.get("ep_reuse_nccl_comm") == "0"
            and item.get("deepep_comm_managed") is True
            and item.get("buffer_class") == "ElasticCompatBuffer"
            and int(item.get("runtime_nccl_version", 0)) == 23007
            and int(item.get("deepep_num_sms", 0)) == expected_deepep_num_sms
            and all(
                int(item.get(key, 0)) == value
                for key, value in expected_topology.items()
            )
            and math.isfinite(float(item.get("forward_max_abs_error", math.inf)))
            and float(item.get("forward_max_abs_error", math.inf)) <= max_forward_abs_error
            and item.get("x_grad_finite") is True
            and item.get("router_grad_finite") is True
            and item.get("dp_all_reduce_ok") is True
            and item.get("probe_implementation")
            == phase.get("expected_probe_implementation", item.get("probe_implementation"))
            and int(item.get("tokens_per_expert_sum", 0))
            == expected_tokens_per_expert_sum
            for rank, item in by_rank.items()
        )
        valid = (
            len(records) == expected_ranks
            and set(by_rank) == expected_rank_set
            and per_record_ok
            and not error_markers
        )
        result = {
            "valid": valid,
            "throughput_evidence": False,
            "passing_ranks": sum(
                item.get("event") == "DEEPEP_EP4_DP2_TOPOLOGY_PASS" for item in records
            ),
            "expected_ranks": expected_ranks,
            "unique_ranks": sorted(by_rank),
            "local_ep4_groups": [[0, 1, 2, 3], [4, 5, 6, 7]],
            "cross_node_dp2_groups": [[0, 4], [1, 5], [2, 6], [3, 7]],
            "expected_tokens_per_expert_sum": expected_tokens_per_expert_sum,
            "expected_deepep_num_sms": expected_deepep_num_sms,
            "max_forward_abs_error": max_forward_abs_error,
            "runtime_error_markers": error_markers,
            "records": records,
            "log_files": [str(path) for path in logs],
        }
        json_dump(phase_root(profile, phase_name) / "metrics.json", result)
        return result
    if phase["kind"] == "deepep_subgroup_preflight":
        records = []
        for line in text.splitlines():
            if "DEEPEP_MCORE_SUBGROUP_" not in line:
                continue
            try:
                payload = json.loads(line[line.index("{") :])
            except (ValueError, json.JSONDecodeError):
                continue
            if payload.get("event") in {
                "DEEPEP_MCORE_SUBGROUP_PASS",
                "DEEPEP_MCORE_SUBGROUP_FAIL",
            }:
                records.append(payload)
        by_rank = {int(item["rank"]): item for item in records}
        expected_ranks = int(phase["ntasks"])
        expected_rank_set = set(range(expected_ranks))
        error_markers = [marker for marker in ERROR_MARKERS if marker in text.lower()]
        expected_tokens_per_expert_sum = int(
            phase.get("expected_tokens_per_expert_sum", 128)
        )
        per_record_ok = all(
            item.get("event") == "DEEPEP_MCORE_SUBGROUP_PASS"
            and item.get("group_is_world") is False
            and int(item.get("group_size", 0)) == expected_ranks
            and int(item.get("group_rank", -1)) == rank
            and item.get("ep_reuse_nccl_comm") == "0"
            and item.get("deepep_comm_managed") is True
            and item.get("buffer_class") == "ElasticCompatBuffer"
            and int(item.get("runtime_nccl_version", 0)) == 23007
            and int(item.get("num_rdma_ranks", 0)) == 2
            and int(item.get("num_nvlink_ranks", 0)) == 4
            and int(item.get("num_scaleout_ranks", 0)) == 2
            and int(item.get("num_scaleup_ranks", 0)) == 4
            and float(item.get("forward_max_abs_error", 1.0)) == 0.0
            and item.get("x_grad_finite") is True
            and item.get("router_grad_finite") is True
            and int(item.get("tokens_per_expert_sum", 0))
            == expected_tokens_per_expert_sum
            for rank, item in by_rank.items()
        )
        valid = (
            len(records) == expected_ranks
            and set(by_rank) == expected_rank_set
            and per_record_ok
            and not error_markers
        )
        result = {
            "valid": valid,
            "throughput_evidence": False,
            "passing_ranks": sum(
                item.get("event") == "DEEPEP_MCORE_SUBGROUP_PASS" for item in records
            ),
            "expected_ranks": expected_ranks,
            "unique_ranks": sorted(by_rank),
            "distinct_subgroup": bool(records)
            and all(item.get("group_is_world") is False for item in records),
            "managed_deepep_communicator": bool(records)
            and all(item.get("deepep_comm_managed") is True for item in records),
            "expected_tokens_per_expert_sum": expected_tokens_per_expert_sum,
            "runtime_error_markers": error_markers,
            "records": records,
            "log_files": [str(path) for path in logs],
        }
        json_dump(phase_root(profile, phase_name) / "metrics.json", result)
        return result

    records = parse_iteration_records(text, warmup_iters=int(phase.get("warmup_iters", 0)))
    all_records = parse_iteration_records(text)
    finite = bool(all_records) and all(
        math.isfinite(item["loss"]) and math.isfinite(item["grad_norm"]) for item in all_records
    )
    complete = bool(all_records) and all_records[-1]["iteration"] >= int(phase["train_iters"])
    clean = bool(all_records) and all(item["skipped"] == 0 and item["nan"] == 0 for item in all_records)
    lowered = text.lower()
    error_markers = [marker for marker in ERROR_MARKERS if marker in lowered]
    error_markers.extend(
        str(marker).lower()
        for marker in phase.get("forbidden_log_markers", [])
        if str(marker).lower() in lowered
    )
    expected_guards = int(profile["acceptance"]["expected_fused_guard_count"])
    guard_count = text.count(FUSED_GUARD)
    moe_act_guard_count = text.count(MOE_ACT_RECOMPUTE_GUARD)
    moe_act_guard_ok = (
        not phase.get("requires_moe_act_recompute_evidence")
        or moe_act_guard_count >= expected_guards
    )
    fused_moe_act_checkpoint_guard_count = text.count(FUSED_MOE_ACT_CHECKPOINT_GUARD)
    fused_moe_act_checkpoint_guard_ok = (
        not phase.get("requires_fused_moe_act_checkpoint_evidence")
        or fused_moe_act_checkpoint_guard_count >= expected_guards
    )
    p2p_batch_sync_guard_count = text.count(P2P_BATCH_SYNC_DISABLED_GUARD)
    expected_p2p_batch_sync_guards = int(phase.get("expected_p2p_batch_sync_guard_count", 1))
    p2p_batch_sync_guard_ok = (
        not phase.get("requires_p2p_batch_sync_disabled_evidence")
        or p2p_batch_sync_guard_count >= expected_p2p_batch_sync_guards
    )
    layernorm_guard_count = text.count(LAYERNORM_RECOMPUTE_GUARD)
    layernorm_guard_ok = (
        not phase.get("requires_layernorm_recompute_evidence")
        or layernorm_guard_count >= expected_guards
    )
    cuda_graph_capture_guard_count = text.count(CUDA_GRAPH_CAPTURE_GUARD)
    expected_cuda_graph_capture_guards = int(
        phase.get("expected_cuda_graph_capture_guard_count", 0)
    )
    cuda_graph_capture_guard_ok = (
        not phase.get("requires_cuda_graph_capture_evidence")
        or cuda_graph_capture_guard_count >= expected_cuda_graph_capture_guards
    )
    memory = parse_memory(text)
    drop_records = [(float(rate), float(zero)) for rate, zero in DROP_RE.findall(text)]
    drop_health = {
        "records": len(drop_records),
        "max_dropped_assignment_rate": max((item[0] for item in drop_records), default=None),
        "max_tokens_with_zero_kept_experts": max((item[1] for item in drop_records), default=None),
    }
    drop_policy = str(
        phase.get(
            "token_drop_policy",
            "zero" if phase.get("requires_drop_evidence") else "not_required",
        )
    )
    drop_reference: dict[str, Any] | None = None
    if drop_policy == "zero":
        drop_ok = (
            bool(drop_records)
            and drop_health["max_dropped_assignment_rate"] == 0.0
            and drop_health["max_tokens_with_zero_kept_experts"] == 0.0
        )
    elif drop_policy == "allow_measured":
        max_rate = float(phase.get("max_dropped_assignment_rate", 1.0))
        drop_ok = (
            bool(drop_records)
            and drop_health["max_dropped_assignment_rate"] is not None
            and drop_health["max_dropped_assignment_rate"] <= max_rate
            and drop_health["max_tokens_with_zero_kept_experts"] == 0.0
        )
    elif drop_policy == "reference_zero":
        reference_phase = str(phase.get("token_drop_reference_phase", ""))
        reference_path = phase_root(profile, reference_phase) / "metrics.json"
        reference_metrics: dict[str, Any] | None = None
        if reference_path.is_file():
            try:
                reference_metrics = json.loads(reference_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                reference_metrics = None
        reference_health = (
            reference_metrics.get("token_drop_health", {}) if reference_metrics else {}
        )
        drop_reference = {
            "phase": reference_phase,
            "metrics_path": str(reference_path),
            "available": reference_metrics is not None,
            "valid": bool(reference_metrics and reference_metrics.get("valid")),
            "token_drop_policy": (
                reference_metrics.get("token_drop_policy") if reference_metrics else None
            ),
            "token_drop_gate_passed": bool(
                reference_metrics and reference_metrics.get("token_drop_gate_passed")
            ),
            "records": reference_health.get("records"),
            "max_dropped_assignment_rate": reference_health.get("max_dropped_assignment_rate"),
            "max_tokens_with_zero_kept_experts": reference_health.get(
                "max_tokens_with_zero_kept_experts"
            ),
        }
        drop_ok = (
            drop_reference["available"]
            and drop_reference["valid"]
            and drop_reference["token_drop_policy"] == "zero"
            and drop_reference["token_drop_gate_passed"]
            and int(drop_reference["records"] or 0) > 0
            and drop_reference["max_dropped_assignment_rate"] == 0.0
            and drop_reference["max_tokens_with_zero_kept_experts"] == 0.0
        )
    elif drop_policy == "not_required":
        drop_ok = True
    else:
        raise ValueError(f"unsupported token_drop_policy: {drop_policy}")
    nccl_logs = sorted(phase_root(profile, phase_name).glob("nccl_*.log"))
    nccl_text = "\n".join(
        path.read_text(encoding="utf-8", errors="replace") for path in nccl_logs
    )
    nccl_versions = sorted(set(NCCL_VERSION_RE.findall(nccl_text)))
    required_nccl_version = phase.get("requires_runtime_nccl_version")
    required_nccl_records = int(phase.get("required_runtime_nccl_records", 1))
    nccl_record_count = len(NCCL_VERSION_RE.findall(nccl_text))
    nccl_runtime_ok = (
        not required_nccl_version
        or (
            str(required_nccl_version) in nccl_versions
            and nccl_record_count >= required_nccl_records
        )
    )
    gpu_capacity = float(profile["gpu_memory_gib"])
    headroom = (
        gpu_capacity - memory["max_reserved_gib"]
        if memory["max_reserved_gib"] is not None
        else None
    )
    plateau = stable_plateau(
        records,
        log_interval=int(phase["log_interval"]),
        window_steps=int(
            phase.get("plateau_window_steps", profile["acceptance"]["plateau_window_steps"])
        ),
        window_count=int(
            phase.get("plateau_window_count", profile["acceptance"]["plateau_window_count"])
        ),
        max_spread_pct=float(
            phase.get(
                "plateau_max_spread_pct",
                profile["acceptance"]["plateau_max_spread_pct"],
            )
        ),
    )
    accepted_steps = int(
        phase.get("accepted_window_steps", profile["acceptance"]["accepted_window_steps"])
    )
    accepted_records = max(1, accepted_steps // int(phase["log_interval"]))
    accepted = list(records[-accepted_records:])
    summary = summarize_records(profile, phase, accepted)
    plateau_ok = not phase.get("requires_stable_plateau") or bool(plateau.get("stable"))
    valid = (
        complete
        and finite
        and clean
        and not error_markers
        and guard_count >= expected_guards
        and moe_act_guard_ok
        and fused_moe_act_checkpoint_guard_ok
        and p2p_batch_sync_guard_ok
        and layernorm_guard_ok
        and cuda_graph_capture_guard_ok
        and drop_ok
        and nccl_runtime_ok
        and headroom is not None
        and headroom
        >= float(
            phase.get(
                "min_memory_headroom_gib",
                profile["acceptance"]["min_memory_headroom_gib"],
            )
        )
        and plateau_ok
    )
    result = {
        "valid": valid,
        "throughput_evidence": bool(phase.get("throughput_evidence", phase["kind"] == "train")),
        "complete": complete,
        "last_completed_iteration": all_records[-1]["iteration"] if all_records else None,
        "finite_loss_and_gradients": finite,
        "zero_skips_and_nans": clean,
        "runtime_error_markers": error_markers,
        "fused_grouped_mlp_guard_count": guard_count,
        "expected_fused_grouped_mlp_guard_count": expected_guards,
        "moe_act_recompute_guard_count": moe_act_guard_count,
        "moe_act_recompute_gate_passed": moe_act_guard_ok,
        "fused_moe_act_checkpoint_guard_count": fused_moe_act_checkpoint_guard_count,
        "fused_moe_act_checkpoint_gate_passed": fused_moe_act_checkpoint_guard_ok,
        "p2p_batch_sync_guard_count": p2p_batch_sync_guard_count,
        "expected_p2p_batch_sync_guard_count": expected_p2p_batch_sync_guards,
        "p2p_batch_sync_gate_passed": p2p_batch_sync_guard_ok,
        "layernorm_recompute_guard_count": layernorm_guard_count,
        "layernorm_recompute_gate_passed": layernorm_guard_ok,
        "cuda_graph_capture_guard_count": cuda_graph_capture_guard_count,
        "expected_cuda_graph_capture_guard_count": expected_cuda_graph_capture_guards,
        "cuda_graph_capture_gate_passed": cuda_graph_capture_guard_ok,
        "token_drop_health": drop_health,
        "token_drop_policy": drop_policy,
        "token_drop_gate_passed": drop_ok,
        "token_drop_reference": drop_reference,
        "runtime_nccl_versions": nccl_versions,
        "runtime_nccl_record_count": nccl_record_count,
        "required_runtime_nccl_version": required_nccl_version,
        "runtime_nccl_gate_passed": nccl_runtime_ok,
        "nccl_log_files": [str(path) for path in nccl_logs],
        "memory": memory,
        "memory_headroom_gib": headroom,
        "plateau": plateau,
        "stable_plateau_gate_passed": plateau_ok,
        "accepted_window": summary,
        "semantic_class": phase.get("semantic_class", "strict_comparable"),
        "declared_variations": phase.get("declared_variations", []),
        "effective_micro_batch_size": int(
            phase.get("overrides", {}).get("train.micro_batch_size", 1)
        ),
        "effective_global_batch_size": int(
            phase.get("overrides", {}).get(
                "train.global_batch_size", profile["frozen_contract"]["global_batch_size"]
            )
        ),
        "effective_precision": phase.get("overrides", {}).get(
            "mixed_precision", profile["semantically_frozen_values"].get("mixed_precision")
        ),
        "log_files": [str(path) for path in logs],
    }
    json_dump(phase_root(profile, phase_name) / "metrics.json", result)
    return result


def ledger_entries(profile: dict[str, Any]) -> list[dict[str, Any]]:
    path = Path(profile["campaign_root"]) / "campaign_ledger.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def used_gpu_hours(profile: dict[str, Any]) -> float:
    return sum(float(entry.get("active_gpu_hours", 0.0)) for entry in ledger_entries(profile))


def append_jsonl(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


def dependency_gate(profile: dict[str, Any], phase_name: str) -> None:
    phase = profile["phases"][phase_name]
    dependency = phase.get("depends_on")
    if not dependency:
        return
    path = phase_root(profile, dependency) / "metrics.json"
    if not path.exists():
        raise RuntimeError(f"phase {phase_name} requires completed {dependency}")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if not metrics.get("valid"):
        raise RuntimeError(f"phase {phase_name} blocked because {dependency} is unhealthy")
    if phase.get("requires_dependency_stable_plateau") and not metrics.get("plateau", {}).get(
        "stable"
    ):
        raise RuntimeError(f"phase {phase_name} blocked because {dependency} has no stable plateau")
    minimum_dependency_tps = phase.get("minimum_dependency_aggregate_tokens_per_second")
    dependency_tps = metrics.get("accepted_window", {}).get("aggregate_tokens_per_second")
    if minimum_dependency_tps is not None and (
        dependency_tps is None or float(dependency_tps) < float(minimum_dependency_tps)
    ):
        raise RuntimeError(
            f"phase {phase_name} blocked because {dependency} throughput "
            f"{dependency_tps} is below {minimum_dependency_tps}"
        )


def full_model_authorization_gate(profile: dict[str, Any], phase_name: str) -> None:
    """Keep a prepared full-model phase fail-closed until expressly enabled."""

    phase = profile["phases"][phase_name]
    if not phase.get("requires_explicit_full_model_authorization", False):
        return
    authorization = profile.get("launch_control", {}).get(
        "full_model_phase_authorization", {}
    )
    if not isinstance(authorization, Mapping) or authorization.get("state") != "authorized":
        raise RuntimeError(
            f"phase {phase_name} requires explicit full-model authorization; "
            "holder-only systems authorization is insufficient"
        )


def phase_run_condition(profile: dict[str, Any], phase_name: str) -> dict[str, Any]:
    """Evaluate an optional throughput gate for a deadline-aware campaign phase."""

    condition = profile["phases"][phase_name].get("run_condition")
    if not condition:
        return {"run": True, "reason": "unconditional"}
    baseline_name = str(condition["baseline_phase"])
    candidate_name = str(condition["candidate_phase"])
    operator = str(condition["operator"])
    threshold = float(condition["threshold_pct"])
    baseline_path = phase_root(profile, baseline_name) / "metrics.json"
    candidate_path = phase_root(profile, candidate_name) / "metrics.json"
    if not baseline_path.exists():
        return {"run": False, "reason": f"missing baseline metrics: {baseline_name}"}
    if not candidate_path.exists():
        candidate_valid = False
        improvement = None
    else:
        candidate_metrics = json.loads(candidate_path.read_text(encoding="utf-8"))
        candidate_valid = bool(candidate_metrics.get("valid"))
        candidate_tps = candidate_metrics.get("accepted_window", {}).get(
            "aggregate_tokens_per_second"
        )
        baseline_metrics = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline_tps = baseline_metrics.get("accepted_window", {}).get(
            "aggregate_tokens_per_second"
        )
        improvement = (
            (float(candidate_tps) / float(baseline_tps) - 1.0) * 100.0
            if candidate_tps and baseline_tps
            else None
        )
    if operator == "candidate_below_or_invalid":
        run = not candidate_valid or improvement is None or improvement < threshold
    elif operator == "candidate_at_least":
        run = candidate_valid and improvement is not None and improvement >= threshold
    else:
        raise ValueError(f"unsupported run-condition operator: {operator}")
    return {
        "run": run,
        "reason": operator,
        "baseline_phase": baseline_name,
        "candidate_phase": candidate_name,
        "candidate_valid": candidate_valid,
        "improvement_pct": improvement,
        "threshold_pct": threshold,
    }


@contextmanager
def extern_launch_lock(profile: dict[str, Any]) -> Iterable[None]:
    """Serialize the explicitly approved SSH/extern exception on this campaign."""

    path = Path(profile["campaign_root"]) / ".ssh_extern_launch.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another SSH/extern experiment is already active") from exc
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(json.dumps({"pid": os.getpid(), "timestamp": now()}) + "\n")
            handle.flush()
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def run_extern_preflight(
    profile: dict[str, Any], inv: dict[str, Any], root: Path
) -> list[dict[str, Any]]:
    """Assert both SSH leaders are Slurm-adopted and all allocation GPUs are idle."""

    checks: list[dict[str, Any]] = []
    for node in inv["nodes"]:
        command = extern_preflight_command(profile, node)
        result = subprocess.run(
            command,
            cwd=profile["repo_root"],
            text=True,
            capture_output=True,
            check=False,
            timeout=45,
        )
        output = result.stdout + result.stderr
        parsed = parse_extern_preflight(
            output,
            expected_node=node,
            job_id=str(profile["slurm"]["job_id"]),
            gpus_per_node=int(profile["slurm"]["gpus_per_node"]),
        )
        entry = {
            "command": command,
            "command_shell": shlex.join(command),
            "exit_code": result.returncode,
            **parsed,
        }
        json_dump(root / f"extern_preflight_{node}.json", entry)
        checks.append(entry)
    failures = [item["node"] for item in checks if item["exit_code"] or not item["valid"]]
    if failures:
        raise RuntimeError(f"SSH/extern preflight failed on {', '.join(failures)}")
    return checks


def read_extern_leader_metadata(
    entry: dict[str, Any], *, phase_name: str, job_id: str
) -> dict[str, Any] | None:
    """Read one atomically written remote-leader identity receipt, if present."""

    path = Path(entry["remote_metadata_file"])
    if not path.exists():
        return None
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    try:
        remote_pid = int(values.get("remote_pid", ""))
        remote_pgid = int(values.get("remote_pgid", ""))
    except ValueError:
        remote_pid = remote_pgid = -1
    expected_cgroup = f"job_{job_id}/step_extern"
    checks = {
        "positive_pid": remote_pid > 0,
        "positive_pgid": remote_pgid > 0,
        "node_matches": values.get("node") == entry["node"],
        "phase_matches": values.get("phase") == phase_name,
        "job_matches": values.get("job_id") == job_id,
        "adopted_extern_cgroup": expected_cgroup in values.get("cgroup", ""),
    }
    return {
        "path": str(path),
        "valid": all(checks.values()),
        "checks": checks,
        "remote_pid": remote_pid,
        "remote_pgid": remote_pgid,
        "raw": values,
    }


def await_extern_leader_metadata(
    processes: Sequence[tuple[dict[str, Any], subprocess.Popen[str], Any]],
    *,
    phase_name: str,
    job_id: str,
    wait_seconds: int = 30,
) -> str | None:
    """Require remote worker identities before allowing both leaders to train."""

    deadline = time.monotonic() + wait_seconds
    while True:
        missing: list[str] = []
        for entry, process, _ in processes:
            if "remote_metadata" in entry:
                continue
            metadata = read_extern_leader_metadata(
                entry, phase_name=phase_name, job_id=job_id
            )
            if metadata is None:
                if process.poll() is not None:
                    return (
                        f"remote leader {entry['node']} exited before publishing its "
                        "cleanup identity"
                    )
                missing.append(entry["node"])
                continue
            entry["remote_metadata"] = metadata
            if not metadata["valid"]:
                return f"remote leader {entry['node']} published an invalid cleanup identity"
        if not missing:
            return None
        if time.monotonic() >= deadline:
            return "remote leaders did not publish cleanup identities: " + ", ".join(missing)
        time.sleep(0.2)


def remote_leader_cleanup_command(
    profile: dict[str, Any], entry: dict[str, Any], phase_name: str
) -> list[str]:
    """Build a cgroup- and phase-verified remote process-group cleanup command."""

    metadata = entry["remote_metadata"]
    remote_pid = int(metadata["remote_pid"])
    remote_pgid = int(metadata["remote_pgid"])
    expected_cgroup = f"job_{profile['slurm']['job_id']}/step_extern"
    shell = "; ".join(
        [
            "set -euo pipefail",
            f"remote_pid={remote_pid}",
            f"remote_pgid={remote_pgid}",
            f"expected_cgroup={shlex.quote(expected_cgroup)}",
            f"expected_phase={shlex.quote(phase_name)}",
            "cleanup_pgid=\"$(ps -o pgid= -p $$ | tr -d '[:space:]')\"",
            "if [ \"$remote_pgid\" = \"$cleanup_pgid\" ]; then printf 'REMOTE_CLEANUP=refused_own_process_group\\n'; exit 47; fi",
            "if ! kill -0 \"$remote_pid\" 2>/dev/null; then printf 'REMOTE_CLEANUP=already_gone\\n'; exit 0; fi",
            "current_pgid=\"$(ps -o pgid= -p \"$remote_pid\" | tr -d '[:space:]')\"",
            "if [ \"$current_pgid\" != \"$remote_pgid\" ]; then printf 'REMOTE_CLEANUP=refused_pgid_mismatch\\n'; exit 42; fi",
            "if ! grep -Fq \"$expected_cgroup\" \"/proc/$remote_pid/cgroup\"; then printf 'REMOTE_CLEANUP=refused_cgroup_mismatch\\n'; exit 43; fi",
            "cmdline=\"$(tr '\\0' ' ' < \"/proc/$remote_pid/cmdline\")\"",
            "case \"$cmdline\" in *\"$expected_phase\"*) ;; *) printf 'REMOTE_CLEANUP=refused_phase_mismatch\\n'; exit 44 ;; esac",
            "kill -TERM -- \"-$remote_pgid\"",
            "printf 'REMOTE_CLEANUP=term_sent\\n'",
            "for _ in $(seq 1 20); do kill -0 \"$remote_pid\" 2>/dev/null || { printf 'REMOTE_CLEANUP=gone_after_term\\n'; exit 0; }; sleep 1; done",
            "current_pgid=\"$(ps -o pgid= -p \"$remote_pid\" | tr -d '[:space:]')\"",
            "if [ \"$current_pgid\" != \"$remote_pgid\" ] || ! grep -Fq \"$expected_cgroup\" \"/proc/$remote_pid/cgroup\"; then printf 'REMOTE_CLEANUP=refused_kill_revalidation\\n'; exit 45; fi",
            "cmdline=\"$(tr '\\0' ' ' < \"/proc/$remote_pid/cmdline\")\"",
            "case \"$cmdline\" in *\"$expected_phase\"*) ;; *) printf 'REMOTE_CLEANUP=refused_kill_phase_mismatch\\n'; exit 46 ;; esac",
            "kill -KILL -- \"-$remote_pgid\"",
            "printf 'REMOTE_CLEANUP=kill_sent\\n'",
        ]
    )
    return ssh_command(profile, entry["node"], ["/bin/bash", "-lc", shell])


def terminate_remote_leader(
    profile: dict[str, Any], entry: dict[str, Any], phase_name: str
) -> dict[str, Any]:
    """Terminate exactly one tracked remote worker group, preserving its receipt."""

    metadata = entry.get("remote_metadata")
    if not metadata or not metadata.get("valid"):
        return {
            "attempted": False,
            "reason": "no valid remote leader identity was published",
        }
    command = remote_leader_cleanup_command(profile, entry, phase_name)
    try:
        result = subprocess.run(
            command,
            cwd=profile["repo_root"],
            text=True,
            capture_output=True,
            check=False,
            timeout=50,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "attempted": True,
            "command": command,
            "command_shell": shlex.join(command),
            "exit_code": None,
            "output": (exc.stdout or "") + (exc.stderr or ""),
            "reason": "remote cleanup command timed out",
        }
    return {
        "attempted": True,
        "command": command,
        "command_shell": shlex.join(command),
        "exit_code": result.returncode,
        "output": result.stdout + result.stderr,
    }


def terminate_process_group(process: subprocess.Popen[str]) -> None:
    """Bounded teardown of one local SSH client process group."""

    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        process.wait(timeout=20)


def run_extern_leaders(
    profile: dict[str, Any], phase_name: str, phase: dict[str, Any], inv: dict[str, Any], root: Path
) -> dict[str, Any]:
    """Run two concurrent PAM-adopted node leaders without invoking Slurm steps."""

    logs = root / "logs"
    leaders: list[dict[str, Any]] = []
    processes: list[tuple[dict[str, Any], subprocess.Popen[str], Any]] = []
    start = time.monotonic()
    deadline = start + int(phase["timeout_seconds"]) + 150
    timeout_reason: str | None = None
    try:
        for node_rank, node in enumerate(inv["nodes"]):
            command, remote_command = extern_leader_command(
                profile,
                phase_name,
                phase,
                inv,
                node=node,
                node_rank=node_rank,
                root=root,
            )
            log_path = logs / f"extern_node_{node}.log"
            handle = log_path.open("w", encoding="utf-8")
            try:
                process = subprocess.Popen(
                    command,
                    cwd=profile["repo_root"],
                    text=True,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except Exception:
                handle.close()
                raise
            entry = {
                "node": node,
                "node_rank": node_rank,
                "command": command,
                "command_shell": shlex.join(command),
                "remote_command": remote_command,
                "remote_command_shell": shlex.join(remote_command),
                "log_file": str(log_path),
                "local_ssh_pid": process.pid,
                "remote_metadata_file": str(root / f"extern_remote_leader_{node}.env"),
            }
            leaders.append(entry)
            processes.append((entry, process, handle))

        timeout_reason = await_extern_leader_metadata(
            processes,
            phase_name=phase_name,
            job_id=str(profile["slurm"]["job_id"]),
        )
        while timeout_reason is None:
            return_codes = [process.poll() for _, process, _ in processes]
            failed = [
                (entry, code)
                for (entry, _, _), code in zip(processes, return_codes)
                if code not in {None, 0}
            ]
            if failed:
                timeout_reason = f"node leader failed: {failed[0][0]['node']} exit {failed[0][1]}"
                break
            if all(code == 0 for code in return_codes):
                break
            if time.monotonic() >= deadline:
                timeout_reason = "local SSH leader deadline exceeded"
                break
            time.sleep(0.5)
    except Exception as exc:
        timeout_reason = f"SSH/extern launcher exception: {type(exc).__name__}: {exc}"
    finally:
        needs_teardown = timeout_reason is not None or any(
            process.poll() is None for _, process, _ in processes
        )
        if needs_teardown:
            for entry, _, _ in processes:
                entry["remote_cleanup"] = terminate_remote_leader(
                    profile, entry, phase_name
                )
            for _, process, _ in processes:
                terminate_process_group(process)
        for entry, process, handle in processes:
            if process.poll() is None:
                terminate_process_group(process)
            entry["exit_code"] = process.returncode
            handle.close()
            log_path = Path(entry["log_file"])
            entry["log_tail"] = (
                log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
                if log_path.exists()
                else ""
            )
    elapsed = time.monotonic() - start
    exit_code = next(
        (int(entry["exit_code"]) for entry in leaders if entry.get("exit_code") not in {0, None}),
        124 if timeout_reason else 0,
    )
    return {
        "exit_code": exit_code,
        "elapsed_seconds": elapsed,
        "leaders": leaders,
        "failure_reason": timeout_reason,
    }


def run_extern_detached_leaders(
    profile: dict[str, Any], phase_name: str, phase: dict[str, Any], inv: dict[str, Any], root: Path
) -> dict[str, Any]:
    """Launch durable remote workers, then return without retaining local SSH clients."""

    leaders: list[dict[str, Any]] = []
    failure_reason: str | None = None
    for node_rank, node in enumerate(inv["nodes"]):
        command, remote_command = extern_leader_command(
            profile,
            phase_name,
            phase,
            inv,
            node=node,
            node_rank=node_rank,
            root=root,
            detached=True,
        )
        result = subprocess.run(
            command,
            cwd=profile["repo_root"],
            text=True,
            capture_output=True,
            check=False,
            timeout=50,
        )
        entry = {
            "node": node,
            "node_rank": node_rank,
            "command": command,
            "command_shell": shlex.join(command),
            "remote_command": remote_command,
            "remote_command_shell": shlex.join(remote_command),
            "launch_exit_code": result.returncode,
            "launch_output": (result.stdout + result.stderr)[-8000:],
            "remote_metadata_file": str(root / f"extern_remote_leader_{node}.env"),
        }
        leaders.append(entry)
        if result.returncode:
            failure_reason = f"detached node leader launch failed: {node} exit {result.returncode}"
            break
        metadata = read_extern_leader_metadata(
            entry, phase_name=phase_name, job_id=str(profile["slurm"]["job_id"])
        )
        entry["remote_metadata"] = metadata
        if metadata is None or not metadata["valid"]:
            failure_reason = f"detached node leader {node} did not publish a valid identity"
            break
    if failure_reason:
        for entry in leaders:
            entry["remote_cleanup"] = terminate_remote_leader(profile, entry, phase_name)
        return {"exit_code": 1, "leaders": leaders, "failure_reason": failure_reason}
    return {"exit_code": 0, "leaders": leaders, "failure_reason": None}


def gateway_detached_leader_command(
    profile: dict[str, Any],
    phase_name: str,
    phase: dict[str, Any],
    *,
    node: str,
    receipt_root: Path,
    compute_ssh_command: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Retain one adopted compute SSH leader from a durable login-node session.

    PAM cleans up a disconnected noninteractive compute-node session, including
    a locally ``setsid`` child.  The login node does not have that behaviour.
    A durable, bounded login-node SSH client therefore keeps the *foreground*
    compute-node session alive through the whole worker lifetime, without
    consuming a Slurm step or leaving the allocation cgroup.
    """

    gateway_host = str(profile["slurm"].get("extern_gateway_host", ""))
    if not gateway_host:
        raise ValueError("ssh_extern_gateway_detached requires slurm.extern_gateway_host")
    # The Otus PAM cleanup policy retains the long-lived interactive adopted
    # sessions but terminates an otherwise-live noninteractive SSH session
    # after a short grace period.  The gateway owns this PTY for the worker's
    # bounded lifetime; the actual training process still has stdin redirected
    # and remains in the allocation's extern cgroup.
    gateway_compute_command = [
        compute_ssh_command[0],
        "-tt",
        *compute_ssh_command[1:],
    ]
    gateway_metadata_path = receipt_root / f"extern_gateway_leader_{node}.env"
    gateway_log_path = receipt_root / "logs" / f"extern_gateway_{node}.log"
    gateway_timeout = int(phase["timeout_seconds"]) + 180
    wrapper = "\n".join(
        [
            "set -euo pipefail",
            f"metadata_path={shlex.quote(str(gateway_metadata_path))}",
            f"expected_phase={shlex.quote(phase_name)}",
            f"expected_node={shlex.quote(node)}",
            f"expected_job={shlex.quote(str(profile['slurm']['job_id']))}",
            (
                "/usr/bin/setsid /usr/bin/timeout --signal=TERM --kill-after=120s "
                f"{gateway_timeout}s {shlex.join(gateway_compute_command)} </dev/null "
                f">> {shlex.quote(str(gateway_log_path))} 2>&1 &"
            ),
            "gateway_pid=$!",
            "gateway_pgid=\"$(ps -o pgid= -p \"$gateway_pid\" | tr -d '[:space:]')\"",
            "case \"$gateway_pid\" in ''|*[!0-9]*) exit 70 ;; esac",
            "case \"$gateway_pgid\" in ''|*[!0-9]*) exit 71 ;; esac",
            "metadata_tmp=\"${metadata_path}.tmp.$$\"",
            (
                "printf 'gateway_pid=%s\\ngateway_pgid=%s\\ngateway_host=%s\\nnode=%s\\n"
                "phase=%s\\njob_id=%s\\n' \"$gateway_pid\" \"$gateway_pgid\" "
                "\"$(hostname -s)\" \"$expected_node\" \"$expected_phase\" \"$expected_job\" "
                "> \"$metadata_tmp\""
            ),
            "mv -f \"$metadata_tmp\" \"$metadata_path\"",
            "exit 0",
        ]
    )
    remote = ["/bin/bash", "-lc", wrapper]
    return ssh_command(profile, gateway_host, remote), remote


def read_gateway_leader_metadata(
    entry: dict[str, Any], *, phase_name: str, job_id: str, gateway_host: str
) -> dict[str, Any] | None:
    """Read and validate one durable login-node gateway identity receipt."""

    path = Path(entry["gateway_metadata_file"])
    if not path.exists():
        return None
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    try:
        gateway_pid = int(values.get("gateway_pid", ""))
        gateway_pgid = int(values.get("gateway_pgid", ""))
    except ValueError:
        gateway_pid = gateway_pgid = -1
    checks = {
        "positive_pid": gateway_pid > 0,
        "positive_pgid": gateway_pgid > 0,
        "gateway_matches": values.get("gateway_host") == gateway_host,
        "node_matches": values.get("node") == entry["node"],
        "phase_matches": values.get("phase") == phase_name,
        "job_matches": values.get("job_id") == job_id,
    }
    return {
        "path": str(path),
        "valid": all(checks.values()),
        "checks": checks,
        "gateway_pid": gateway_pid,
        "gateway_pgid": gateway_pgid,
        "raw": values,
    }


def terminate_gateway_leader(
    profile: dict[str, Any], entry: dict[str, Any], phase_name: str
) -> dict[str, Any]:
    """Fail-closed cleanup of exactly one durable gateway process group."""

    metadata = entry.get("gateway_metadata")
    if not metadata or not metadata.get("valid"):
        return {"attempted": False, "reason": "no valid gateway identity was published"}
    gateway_pid = int(metadata["gateway_pid"])
    gateway_pgid = int(metadata["gateway_pgid"])
    shell = "; ".join(
        [
            "set -euo pipefail",
            f"gateway_pid={gateway_pid}",
            f"gateway_pgid={gateway_pgid}",
            f"expected_phase={shlex.quote(phase_name)}",
            "if ! kill -0 \"$gateway_pid\" 2>/dev/null; then printf 'GATEWAY_CLEANUP=already_gone\\n'; exit 0; fi",
            "current_pgid=\"$(ps -o pgid= -p \"$gateway_pid\" | tr -d '[:space:]')\"",
            "if [ \"$current_pgid\" != \"$gateway_pgid\" ]; then printf 'GATEWAY_CLEANUP=refused_pgid_mismatch\\n'; exit 42; fi",
            "cmdline=\"$(tr '\\0' ' ' < \"/proc/$gateway_pid/cmdline\")\"",
            "case \"$cmdline\" in *\"$expected_phase\"*) ;; *) printf 'GATEWAY_CLEANUP=refused_phase_mismatch\\n'; exit 44 ;; esac",
            "kill -TERM -- \"-$gateway_pgid\"",
            "printf 'GATEWAY_CLEANUP=term_sent\\n'",
        ]
    )
    command = ssh_command(profile, str(profile["slurm"]["extern_gateway_host"]), ["/bin/bash", "-lc", shell])
    result = subprocess.run(
        command,
        cwd=profile["repo_root"],
        text=True,
        capture_output=True,
        check=False,
        timeout=50,
    )
    return {
        "attempted": True,
        "command": command,
        "command_shell": shlex.join(command),
        "exit_code": result.returncode,
        "output": result.stdout + result.stderr,
    }


def gateway_leader_is_alive(profile: dict[str, Any], entry: dict[str, Any]) -> bool:
    """Read a tracked login-node gateway state without consuming a Slurm step."""

    metadata = entry.get("gateway_metadata")
    if not metadata or not metadata.get("valid"):
        raise RuntimeError("gateway phase has no valid durable gateway identity")
    gateway_pid = int(metadata["gateway_pid"])
    shell = " ; ".join(
        [
            "set -euo pipefail",
            f"gateway_pid={gateway_pid}",
            "if ! kill -0 \"$gateway_pid\" 2>/dev/null; then printf 'GONE\\n'; exit 0; fi",
            "state=\"$(ps -o stat= -p \"$gateway_pid\" | tr -d '[:space:]')\"",
            "case \"$state\" in Z*|'') printf 'GONE\\n' ;; *) printf 'RUNNING\\n' ;; esac",
        ]
    )
    result = subprocess.run(
        ssh_command(
            profile,
            str(profile["slurm"]["extern_gateway_host"]),
            ["/bin/bash", "-lc", shell],
        ),
        cwd=profile["repo_root"],
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError("unable to query durable gateway worker")
    state = result.stdout.strip().splitlines()[-1:]
    if not state or state[0] not in {"RUNNING", "GONE"}:
        raise RuntimeError("unrecognized durable gateway worker state")
    return state[0] == "RUNNING"


def run_extern_gateway_detached_leaders(
    profile: dict[str, Any], phase_name: str, phase: dict[str, Any], inv: dict[str, Any], root: Path
) -> dict[str, Any]:
    """Launch two durable login-node gateways and verify their adopted workers."""

    gateway_host = str(profile["slurm"].get("extern_gateway_host", ""))
    if not gateway_host:
        raise ValueError("ssh_extern_gateway_detached requires slurm.extern_gateway_host")
    leaders: list[dict[str, Any]] = []
    failure_reason: str | None = None
    for node_rank, node in enumerate(inv["nodes"]):
        compute_command, compute_remote = extern_leader_command(
            profile, phase_name, phase, inv, node=node, node_rank=node_rank, root=root
        )
        command, gateway_remote = gateway_detached_leader_command(
            profile,
            phase_name,
            phase,
            node=node,
            receipt_root=root,
            compute_ssh_command=compute_command,
        )
        result = subprocess.run(
            command,
            cwd=profile["repo_root"],
            text=True,
            capture_output=True,
            check=False,
            timeout=50,
        )
        entry = {
            "node": node,
            "node_rank": node_rank,
            "gateway_host": gateway_host,
            "command": command,
            "command_shell": shlex.join(command),
            "gateway_remote_command": gateway_remote,
            "gateway_remote_command_shell": shlex.join(gateway_remote),
            "compute_ssh_command": compute_command,
            "compute_ssh_command_shell": shlex.join(compute_command),
            "remote_command": compute_remote,
            "remote_command_shell": shlex.join(compute_remote),
            "launch_exit_code": result.returncode,
            "launch_output": (result.stdout + result.stderr)[-8000:],
            "remote_metadata_file": str(root / f"extern_remote_leader_{node}.env"),
            "gateway_metadata_file": str(root / f"extern_gateway_leader_{node}.env"),
        }
        leaders.append(entry)
        if result.returncode:
            failure_reason = f"gateway leader launch failed: {node} exit {result.returncode}"
            break
        metadata = read_gateway_leader_metadata(
            entry, phase_name=phase_name, job_id=str(profile["slurm"]["job_id"]), gateway_host=gateway_host
        )
        entry["gateway_metadata"] = metadata
        if metadata is None or not metadata["valid"]:
            failure_reason = f"gateway leader {node} did not publish a valid identity"
            break
        deadline = time.monotonic() + 30
        while True:
            compute_metadata = read_extern_leader_metadata(
                entry, phase_name=phase_name, job_id=str(profile["slurm"]["job_id"])
            )
            if compute_metadata is not None:
                entry["remote_metadata"] = compute_metadata
                if not compute_metadata["valid"]:
                    failure_reason = f"gateway leader {node} published an invalid adopted worker identity"
                break
            if time.monotonic() >= deadline:
                failure_reason = f"gateway leader {node} did not publish an adopted worker identity"
                break
            time.sleep(0.2)
        if failure_reason:
            break
    if failure_reason:
        for entry in leaders:
            entry["gateway_cleanup"] = terminate_gateway_leader(profile, entry, phase_name)
        return {"exit_code": 1, "leaders": leaders, "failure_reason": failure_reason}
    return {"exit_code": 0, "leaders": leaders, "failure_reason": None}


def detached_remote_leader_is_alive(profile: dict[str, Any], entry: dict[str, Any]) -> bool:
    """Read the tracked remote PID state without creating a Slurm step."""

    metadata = entry.get("remote_metadata")
    if not metadata or not metadata.get("valid"):
        raise RuntimeError("detached phase has no valid remote worker identity")
    remote_pid = int(metadata["remote_pid"])
    shell = " ; ".join(
        [
            "set -euo pipefail",
            f"remote_pid={remote_pid}",
            "if ! kill -0 \"$remote_pid\" 2>/dev/null; then printf 'GONE\\n'; exit 0; fi",
            "state=\"$(ps -o stat= -p \"$remote_pid\" | tr -d '[:space:]')\"",
            "case \"$state\" in Z*|'') printf 'GONE\\n' ;; *) printf 'RUNNING\\n' ;; esac",
        ]
    )
    result = subprocess.run(
        ssh_command(profile, entry["node"], ["/bin/bash", "-lc", shell]),
        cwd=profile["repo_root"],
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError(f"unable to query detached worker on {entry['node']}")
    state = result.stdout.strip().splitlines()[-1:]
    if not state or state[0] not in {"RUNNING", "GONE"}:
        raise RuntimeError(f"unrecognized detached worker state on {entry['node']}")
    return state[0] == "RUNNING"


def run_phase(profile: dict[str, Any], phase_name: str, *, dry_run: bool = False) -> dict[str, Any]:
    if phase_name not in profile["phases"]:
        raise ValueError(f"unknown phase: {phase_name}")
    phase = profile["phases"][phase_name]
    launch_mode = phase.get("launch_mode", "srun")
    if not dry_run:
        full_model_authorization_gate(profile, phase_name)
        dependency_gate(profile, phase_name)
        condition = phase_run_condition(profile, phase_name)
        if not condition["run"]:
            raise RuntimeError(
                f"phase {phase_name} blocked by run condition: {json.dumps(condition, sort_keys=True)}"
            )
    inv = inventory(
        profile,
        proven_orphan_step_ids=phase.get("proven_orphan_step_ids", ()),
    )
    budget = slurm_step_budget(profile, inv)
    inv["step_budget"] = budget
    if (
        launch_mode == "srun"
        and not dry_run
        and budget["remaining_step_ids"]
        < budget["minimum_remaining_steps_before_launch"]
    ):
        raise RuntimeError(
            "Slurm step budget is unsafe for launch: "
            f"next_step_id={budget['next_step_id']}, "
            f"MaxStepCount={budget['max_step_count']}, "
            f"remaining={budget['remaining_step_ids']}. "
            "Do not monitor GPUs with `watch srun`; use the gpu-status action."
        )
    if launch_mode == "srun":
        command: Any = step_command(profile, phase_name, phase, inv)
        command_shell: Any = shlex.join(command)
        leader_plan: list[dict[str, Any]] = []
    else:
        leader_plan = []
        for node_rank, node in enumerate(inv["nodes"]):
            ssh, remote = extern_leader_command(
                profile,
                phase_name,
                phase,
                inv,
                node=node,
                node_rank=node_rank,
                detached=launch_mode == "ssh_extern_detached",
            )
            leader_plan.append(
                {
                    "node": node,
                    "node_rank": node_rank,
                    "ssh_command": ssh,
                    "ssh_command_shell": shlex.join(ssh),
                    "remote_command": remote,
                    "remote_command_shell": shlex.join(remote),
                }
            )
        command = [item["ssh_command"] for item in leader_plan]
        command_shell = [item["ssh_command_shell"] for item in leader_plan]
    active_gpu_count = execution_gpu_count(profile, phase)
    planned_gpu_hours = (
        active_gpu_count * int(phase["timeout_seconds"]) / 3600.0
    )
    if used_gpu_hours(profile) + planned_gpu_hours > float(profile["max_active_gpu_hours"]):
        raise RuntimeError("phase would exceed the approved active GPU-hour envelope")
    receipt: dict[str, Any] = {
        "phase": phase_name,
        "kind": phase["kind"],
        "launch_mode": launch_mode,
        "started_at": now(),
        "command": command,
        "command_shell": command_shell,
        "extern_leader_plan": leader_plan,
        "planned_gpu_hours": planned_gpu_hours,
        "effective_gpu_count": active_gpu_count,
        "node_subset": phase.get("node_subset"),
        "measurement_scope": phase.get("measurement_scope", "full_holder"),
        "throughput_evidence": bool(phase.get("throughput_evidence", phase["kind"] == "train")),
        "dry_run": dry_run,
        "inventory": inv,
    }
    if dry_run:
        return receipt

    root = phase_root(profile, phase_name)
    prior_receipt = root / "step_receipt.json"
    launch_receipt = root / "launch_receipt.json"
    if prior_receipt.exists() or launch_receipt.exists():
        raise RuntimeError(f"phase {phase_name} already has a receipt; unchanged retries are forbidden")
    (root / "logs").mkdir(parents=True, exist_ok=True)
    if phase["kind"] == "profile":
        (root / "nsys").mkdir(parents=True, exist_ok=True)
    json_dump(root / "effective_phase.json", phase)
    json_dump(root / "command_receipt.json", receipt)

    if launch_mode in {
        "ssh_extern",
        "ssh_extern_detached",
        "ssh_extern_gateway_detached",
    }:
        start = time.monotonic()
        try:
            with extern_launch_lock(profile):
                fresh_inv = inventory(
                    profile,
                    proven_orphan_step_ids=phase.get("proven_orphan_step_ids", ()),
                )
                fresh_budget = slurm_step_budget(profile, fresh_inv)
                fresh_inv["step_budget"] = fresh_budget
                receipt["inventory_before_launch"] = fresh_inv
                receipt["extern_preflight"] = run_extern_preflight(profile, fresh_inv, root)
                if launch_mode == "ssh_extern_gateway_detached":
                    outcome = run_extern_gateway_detached_leaders(
                        profile, phase_name, phase, fresh_inv, root
                    )
                elif launch_mode == "ssh_extern_detached":
                    outcome = run_extern_detached_leaders(
                        profile, phase_name, phase, fresh_inv, root
                    )
                else:
                    outcome = run_extern_leaders(profile, phase_name, phase, fresh_inv, root)
        except Exception as exc:  # Record a failed safety gate as a rejected setting.
            elapsed = time.monotonic() - start
            receipt.update(
                {
                    "ended_at": now(),
                    "elapsed_seconds": elapsed,
                    "active_gpu_hours": 0.0,
                    "exit_code": 1,
                    "launcher_error": str(exc),
                    "stdout_tail": "",
                    "stderr_tail": "",
                }
            )
        else:
            elapsed = outcome.get("elapsed_seconds", time.monotonic() - start)
            receipt.update(
                {
                    "ended_at": now(),
                    "elapsed_seconds": elapsed,
                    "active_gpu_hours": (
                        0.0
                        if launch_mode
                        in {"ssh_extern_detached", "ssh_extern_gateway_detached"}
                        else elapsed
                        * active_gpu_count
                        / 3600.0
                    ),
                    "exit_code": outcome["exit_code"],
                    "extern_leaders": outcome["leaders"],
                    "extern_failure_reason": outcome["failure_reason"],
                    "stdout_tail": "",
                    "stderr_tail": "",
                }
            )
            if (
                launch_mode in {"ssh_extern_detached", "ssh_extern_gateway_detached"}
                and not outcome["exit_code"]
            ):
                receipt["state"] = "launched"
                receipt["launched_at"] = receipt["ended_at"]
                json_dump(launch_receipt, receipt)
                json_dump(root / "command_receipt.json", receipt)
                return receipt
    else:
        start = time.monotonic()
        result = subprocess.run(
            command,
            cwd=profile["repo_root"],
            text=True,
            capture_output=True,
            check=False,
        )
        elapsed = time.monotonic() - start
        receipt.update(
            {
                "ended_at": now(),
                "elapsed_seconds": elapsed,
                "active_gpu_hours": elapsed
                * active_gpu_count
                / 3600.0,
                "exit_code": result.returncode,
                "stdout_tail": result.stdout[-8000:],
                "stderr_tail": result.stderr[-8000:],
            }
        )
    metrics = summarize_phase(profile, phase_name)
    receipt["metrics"] = metrics
    json_dump(root / "step_receipt.json", receipt)
    append_jsonl(Path(profile["campaign_root"]) / "campaign_ledger.jsonl", receipt)
    if receipt["exit_code"] or not metrics["valid"]:
        append_jsonl(
            Path(profile["campaign_root"]) / "rejected_settings.jsonl",
            {
                "timestamp": now(),
                "phase": phase_name,
                "reason": "nonzero exit" if receipt["exit_code"] else "health gate failed",
                "exit_code": receipt["exit_code"],
                "metrics": metrics,
                "overrides": phase.get("overrides", {}),
            },
        )
    return receipt


def finalize_extern_detached_phase(profile: dict[str, Any], phase_name: str) -> dict[str, Any]:
    """Finalize a detached external phase only after both tracked workers exit."""

    if phase_name not in profile["phases"]:
        raise ValueError(f"unknown phase: {phase_name}")
    phase = profile["phases"][phase_name]
    if phase.get("launch_mode") not in {
        "ssh_extern_detached",
        "ssh_extern_gateway_detached",
    }:
        raise ValueError(f"{phase_name} is not a detached SSH/extern phase")
    root = phase_root(profile, phase_name)
    launch_path = root / "launch_receipt.json"
    receipt_path = root / "step_receipt.json"
    if not launch_path.exists():
        raise RuntimeError(f"detached phase {phase_name} was not launched")
    if receipt_path.exists():
        raise RuntimeError(f"detached phase {phase_name} is already finalized")
    receipt = json.loads(launch_path.read_text(encoding="utf-8"))
    leaders = receipt.get("extern_leaders", [])
    if len(leaders) != int(profile["slurm"]["nodes"]):
        raise RuntimeError(f"detached phase {phase_name} has incomplete leader evidence")
    active_nodes = [
        entry["node"]
        for entry in leaders
        if (
            gateway_leader_is_alive(profile, entry)
            if phase.get("launch_mode") == "ssh_extern_gateway_detached"
            else detached_remote_leader_is_alive(profile, entry)
        )
    ]
    if active_nodes:
        raise RuntimeError(
            f"detached phase {phase_name} is still running on {', '.join(active_nodes)}"
        )
    ended_at = now()
    started_at = dt.datetime.fromisoformat(receipt["started_at"])
    elapsed_seconds = max(
        0.0, (dt.datetime.fromisoformat(ended_at) - started_at).total_seconds()
    )
    metrics = summarize_phase(profile, phase_name)
    receipt.update(
        {
            "state": "finalized",
            "ended_at": ended_at,
            "elapsed_seconds": elapsed_seconds,
            "active_gpu_hours": elapsed_seconds
            * int(profile["slurm"]["nodes"])
            * int(profile["slurm"]["gpus_per_node"])
            / 3600.0,
            "exit_code": 0 if metrics["valid"] else 1,
            "extern_failure_reason": None
            if metrics["valid"]
            else "detached workers exited without satisfying the evidence gate",
            "metrics": metrics,
        }
    )
    json_dump(receipt_path, receipt)
    json_dump(root / "command_receipt.json", receipt)
    append_jsonl(Path(profile["campaign_root"]) / "campaign_ledger.jsonl", receipt)
    if receipt["exit_code"]:
        append_jsonl(
            Path(profile["campaign_root"]) / "rejected_settings.jsonl",
            {
                "timestamp": now(),
                "phase": phase_name,
                "reason": "detached phase health gate failed",
                "exit_code": receipt["exit_code"],
                "metrics": metrics,
                "overrides": phase.get("overrides", {}),
            },
        )
    return receipt


Interval = tuple[int, int]


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    ordered = sorted((int(start), int(end)) for start, end in intervals if end > start)
    if not ordered:
        return []
    result = [ordered[0]]
    for start, end in ordered[1:]:
        prior_start, prior_end = result[-1]
        if start <= prior_end:
            result[-1] = (prior_start, max(prior_end, end))
        else:
            result.append((start, end))
    return result


def interval_length(intervals: Iterable[Interval]) -> int:
    return sum(end - start for start, end in merge_intervals(intervals))


def intersect_intervals(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    a = merge_intervals(left)
    b = merge_intervals(right)
    result: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])
        if end > start:
            result.append((start, end))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return result


def subtract_intervals(base: Iterable[Interval], remove: Iterable[Interval]) -> list[Interval]:
    base_merged = merge_intervals(base)
    remove_merged = merge_intervals(remove)
    result: list[Interval] = []
    remove_index = 0
    for start, end in base_merged:
        while remove_index < len(remove_merged) and remove_merged[remove_index][1] <= start:
            remove_index += 1
        cursor = start
        index = remove_index
        while index < len(remove_merged):
            cut_start, cut_end = remove_merged[index]
            if cut_end <= cursor:
                index += 1
                continue
            if cut_start >= end:
                break
            if cut_start > cursor:
                result.append((cursor, min(cut_start, end)))
            cursor = max(cursor, cut_end)
            if cursor >= end:
                break
            index += 1
        if cursor < end:
            result.append((cursor, end))
        remove_index = index
    return result


def classify_kernel(name: str) -> str:
    lower = name.lower()
    # DeepEP kernel signatures can contain NCCL-related template types even
    # though the top-level operation is the EP dispatcher.  Classify these
    # before the generic NCCL branch so profiles retain the actionable
    # dispatch/combine distinction.
    if "deep_ep::" in lower or "deepep::" in lower:
        if "combine" in lower:
            return "ep_deepep_combine"
        if "dispatch" in lower:
            return "ep_deepep_dispatch"
        return "ep_deepep_other"
    if "nccl" in lower:
        if "sendrecv" in lower or "send_recv" in lower or "p2p" in lower:
            return "nccl_sendrecv"
        if "allgather" in lower:
            return "nccl_allgather"
        if "reducescatter" in lower or "reduce_scatter" in lower:
            return "nccl_reduce_scatter"
        if "allreduce" in lower:
            return "nccl_allreduce"
        return "nccl_other"
    if any(token in lower for token in ("gemm", "cublas", "groupedlinear", "cutlass")):
        return "gemm"
    if any(token in lower for token in ("attention", "flash", "fmha")):
        return "attention"
    if "adam" in lower or "optimizer" in lower:
        return "optimizer"
    return "other_compute"


def table_exists(connection: sqlite3.Connection, table: str) -> bool:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return row is not None


def analyze_sqlite(path: Path) -> dict[str, Any]:
    connection = sqlite3.connect(str(path))
    try:
        if not table_exists(connection, "CUPTI_ACTIVITY_KIND_KERNEL"):
            raise ValueError(f"{path} has no CUDA kernel activity")
        query = """
            SELECT k.start, k.end, k.deviceId, COALESCE(s.value, '<unknown>')
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
            LEFT JOIN StringIds AS s ON s.id = k.demangledName
            ORDER BY k.deviceId, k.start
        """
        kernels = connection.execute(query).fetchall()
        by_device: dict[int, list[tuple[int, int, str]]] = {}
        for start, end, device, name in kernels:
            by_device.setdefault(int(device), []).append((int(start), int(end), str(name)))
        devices: dict[str, Any] = {}
        for device, rows in sorted(by_device.items()):
            capture_start = min(row[0] for row in rows)
            capture_end = max(row[1] for row in rows)
            capture = [(capture_start, capture_end)]
            by_class: dict[str, list[Interval]] = {}
            counts: dict[str, int] = {}
            for start, end, name in rows:
                category = classify_kernel(name)
                by_class.setdefault(category, []).append((start, end))
                counts[category] = counts.get(category, 0) + 1
            comm_categories = [
                key for key in by_class if key.startswith(("nccl_", "ep_"))
            ]
            compute_categories = [key for key in by_class if key not in comm_categories]
            comm = [interval for key in comm_categories for interval in by_class[key]]
            compute = [interval for key in compute_categories for interval in by_class[key]]
            busy = comm + compute
            exposed_by_class: dict[str, int] = {}
            for category in comm_categories:
                exposed_by_class[category] = interval_length(subtract_intervals(by_class[category], compute))
            duration = capture_end - capture_start
            compute_ns = interval_length(compute)
            comm_ns = interval_length(comm)
            exposed_comm_ns = interval_length(subtract_intervals(comm, compute))
            busy_ns = interval_length(busy)
            devices[str(device)] = {
                "capture_start_ns": capture_start,
                "capture_end_ns": capture_end,
                "capture_duration_ns": duration,
                "kernel_counts": counts,
                "compute_union_ns": compute_ns,
                "communication_union_ns": comm_ns,
                "communication_compute_overlap_ns": interval_length(intersect_intervals(comm, compute)),
                "exposed_communication_ns": exposed_comm_ns,
                "idle_ns": max(0, duration - busy_ns),
                "compute_pct": compute_ns / duration * 100,
                "exposed_communication_pct": exposed_comm_ns / duration * 100,
                "idle_pct": max(0, duration - busy_ns) / duration * 100,
                "exposed_communication_by_class_ns": exposed_by_class,
            }

        cpu_sync: dict[str, Any] = {"available": False}
        if table_exists(connection, "CUPTI_ACTIVITY_KIND_RUNTIME"):
            rows = connection.execute(
                """
                SELECT r.start, r.end, COALESCE(s.value, '<unknown>')
                FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
                LEFT JOIN StringIds AS s ON s.id = r.nameId
                WHERE s.value LIKE '%Synchronize%'
                """
            ).fetchall()
            sync_intervals = [(int(start), int(end)) for start, end, _ in rows]
            names: dict[str, int] = {}
            for _, _, name in rows:
                names[str(name)] = names.get(str(name), 0) + 1
            cpu_sync = {
                "available": True,
                "call_count": len(rows),
                "union_ns": interval_length(sync_intervals),
                "call_counts": names,
            }
        return {"path": str(path), "devices": devices, "cpu_synchronization": cpu_sync}
    finally:
        connection.close()


def export_nsys_reports(profile: dict[str, Any], phase_name: str) -> list[Path]:
    nsys_dir = phase_root(profile, phase_name) / "nsys"
    sqlite_paths = sorted(nsys_dir.glob("*.sqlite"))
    reports = sorted(nsys_dir.glob("*.nsys-rep"))
    # A report cannot be exported by an older Nsight Systems release.  Profile
    # phases may intentionally select a newer CUDA/Nsight module than the
    # profile-wide default, so export with the same binary that captured it.
    nsys = profile["phases"][phase_name].get(
        "nsys_bin", profile["runtime"]["nsys_bin"]
    )
    for report in reports:
        sqlite_path = report.with_suffix(".sqlite")
        if not sqlite_path.exists():
            run_checked(
                [nsys, "export", "--type=sqlite", "--force-overwrite=true", "--output", str(sqlite_path), str(report)]
            )
            sqlite_paths.append(sqlite_path)
    return sorted(set(sqlite_paths))


def select_bottleneck(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    devices = [device for report in reports for device in report["devices"].values()]
    if not devices:
        return {"bottleneck": "no_gpu_timeline", "reason": "no device timelines were exported"}
    averages = {
        "compute_pct": statistics.mean(item["compute_pct"] for item in devices),
        "exposed_communication_pct": statistics.mean(item["exposed_communication_pct"] for item in devices),
        "idle_pct": statistics.mean(item["idle_pct"] for item in devices),
    }
    exposed_classes: dict[str, int] = {}
    for item in devices:
        for key, value in item["exposed_communication_by_class_ns"].items():
            exposed_classes[key] = exposed_classes.get(key, 0) + int(value)
    largest_class = max(exposed_classes, key=exposed_classes.get) if exposed_classes else None
    if averages["exposed_communication_pct"] >= averages["idle_pct"] and averages["exposed_communication_pct"] >= 15:
        bottleneck = f"exposed_{largest_class or 'communication'}"
    elif averages["idle_pct"] >= 15:
        bottleneck = "host_or_pipeline_idle"
    else:
        bottleneck = "compute_kernel_efficiency"
    return {
        "bottleneck": bottleneck,
        "averages": averages,
        "largest_exposed_communication_class": largest_class,
        "exposed_communication_by_class_ns": exposed_classes,
        "note": "SendRecv includes both EP and pipeline P2P unless NVTX/timer evidence separates them.",
    }


def analyze_profile(profile: dict[str, Any], phase_name: str) -> dict[str, Any]:
    phase = profile["phases"][phase_name]
    if phase["kind"] != "profile":
        raise ValueError(f"{phase_name} is not a profile phase")
    paths = export_nsys_reports(profile, phase_name)
    reports = [analyze_sqlite(path) for path in paths]
    root = phase_root(profile, phase_name)
    receipt_path = root / "step_receipt.json"
    metrics_path = root / "metrics.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else {}
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    invalid_reasons: list[str] = []
    if not receipt_path.exists():
        invalid_reasons.append("missing_step_receipt")
    elif int(receipt.get("exit_code", 1)) != 0:
        invalid_reasons.append(f"nonzero_exit_code:{receipt.get('exit_code')}")
    if not metrics_path.exists():
        invalid_reasons.append("missing_metrics")
    else:
        if not metrics.get("complete", False):
            invalid_reasons.append("incomplete_training_phase")
        if not metrics.get("valid", False):
            invalid_reasons.append("invalid_training_phase")
        if metrics.get("runtime_error_markers"):
            invalid_reasons.append("runtime_error_markers")
    if not reports:
        invalid_reasons.append("missing_gpu_timeline")
    result = {
        "timestamp": now(),
        "phase": phase_name,
        "throughput_evidence": False,
        "analysis_valid": not invalid_reasons,
        "invalid_reasons": invalid_reasons,
        "reports": reports,
        "critical_path": (
            select_bottleneck(reports)
            if not invalid_reasons
            else {
                "bottleneck": "invalid_profile_capture",
                "reason": "Profiler diagnostics require a complete, healthy, zero-exit phase.",
            }
        ),
    }
    json_dump(root / "bottleneck_report.json", result)
    return result


def select_next(profile: dict[str, Any], phase_name: str) -> dict[str, Any]:
    path = phase_root(profile, phase_name) / "bottleneck_report.json"
    if not path.exists():
        raise RuntimeError(f"analyze {phase_name} before selecting a candidate")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report.get("analysis_valid", False):
        reasons = ", ".join(report.get("invalid_reasons", [])) or "unspecified"
        raise RuntimeError(f"profile analysis is invalid: {reasons}")
    bottleneck = report["critical_path"]["bottleneck"]
    candidates = profile["candidate_policy"]
    if bottleneck.startswith("exposed_nccl_sendrecv"):
        chosen = candidates["exposed_nccl_sendrecv"]
    elif bottleneck.startswith("exposed_nccl_allgather"):
        chosen = candidates["exposed_nccl_allgather"]
    elif bottleneck == "host_or_pipeline_idle":
        chosen = candidates["host_or_pipeline_idle"]
    else:
        chosen = candidates["compute_kernel_efficiency"]
    result = {
        "timestamp": now(),
        "source_profile": phase_name,
        "measured_bottleneck": bottleneck,
        "chosen_candidate": chosen,
        "rule": "one documented change; unprofiled A/B/A; retain only healthy median gain >=2%",
    }
    json_dump(Path(profile["campaign_root"]) / "next_candidate.json", result)
    return result


def campaign_status(profile: dict[str, Any]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for phase_name in profile["phases"]:
        metrics_path = phase_root(profile, phase_name) / "metrics.json"
        if metrics_path.exists():
            results[phase_name] = json.loads(metrics_path.read_text(encoding="utf-8"))
    best: dict[str, Any] | None = None
    for phase_name, metrics in results.items():
        if not metrics.get("valid") or not metrics.get("throughput_evidence"):
            continue
        window = metrics.get("accepted_window", {})
        if not window:
            continue
        if best is None or window["logical_6n_mfu_pct"] > best["logical_6n_mfu_pct"]:
            best = {"phase": phase_name, **window}
    comparisons: dict[str, Any] = {}
    protocol = profile.get("measurement_protocol", {})
    baseline_name = protocol.get("baseline_phase")
    baseline_metrics = results.get(str(baseline_name), {}) if baseline_name else {}
    baseline_window = baseline_metrics.get("accepted_window", {})
    baseline_tps = baseline_window.get("aggregate_tokens_per_second")
    for phase_name in protocol.get("candidate_phases", []):
        metrics = results.get(str(phase_name), {})
        window = metrics.get("accepted_window", {})
        candidate_tps = window.get("aggregate_tokens_per_second")
        improvement_pct = None
        if baseline_tps and candidate_tps:
            improvement_pct = (float(candidate_tps) / float(baseline_tps) - 1.0) * 100.0
        comparisons[str(phase_name)] = {
            "available": bool(window),
            "valid": bool(metrics.get("valid")),
            "aggregate_tokens_per_second": candidate_tps,
            "logical_6n_mfu_pct": window.get("logical_6n_mfu_pct"),
            "improvement_over_baseline_pct": improvement_pct,
            "promotion_eligible": bool(metrics.get("valid"))
            and bool(baseline_metrics.get("valid"))
            and improvement_pct is not None
            and improvement_pct >= float(profile["acceptance"]["min_improvement_pct"]),
        }
    return {
        "timestamp": now(),
        "active_gpu_hours_used": used_gpu_hours(profile),
        "active_gpu_hours_cap": profile["max_active_gpu_hours"],
        "best_unprofiled": best,
        "baseline_phase": baseline_name,
        "baseline_unprofiled": {
            "available": bool(baseline_window),
            "valid": bool(baseline_metrics.get("valid")),
            "aggregate_tokens_per_second": baseline_tps,
            "logical_6n_mfu_pct": baseline_window.get("logical_6n_mfu_pct"),
        },
        "unprofiled_comparisons": comparisons,
        "targets": profile["targets"],
        "phases": results,
    }


def dry_run_wave(profile: dict[str, Any], phases: Sequence[str]) -> dict[str, Any]:
    receipts = [run_phase(profile, phase, dry_run=True) for phase in phases]
    return {
        "job_count": 0,
        "job_step_count": sum(
            1 for item in receipts if item["launch_mode"] == "srun"
        ),
        "ssh_extern_leader_count": sum(
            len(item["extern_leader_plan"])
            for item in receipts
            if item["launch_mode"]
            in {"ssh_extern", "ssh_extern_detached", "ssh_extern_gateway_detached"}
        ),
        "maximum_gpu_hours": sum(item["planned_gpu_hours"] for item in receipts),
        "phases": receipts,
    }


def parse_timestamp(value: str) -> dt.datetime:
    parsed = dt.datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp needs an explicit UTC offset: {value}")
    return parsed


def production_forecast(
    profile: dict[str, Any],
    tokens_per_second: float,
    *,
    start_at: str | None = None,
    gpu_count: int | None = None,
) -> dict[str, Any]:
    production = profile.get("production", {})
    target_tokens = int(production.get("target_tokens", 70_000_000_000))
    gpu_count = int(gpu_count or profile["required_total_gpus"])
    derate = float(production.get("throughput_derate_fraction", 0.05))
    recovery_hours = float(production.get("recovery_buffer_hours", 6.0))
    conservative_tps = float(tokens_per_second) * (1.0 - derate)
    training_hours = target_tokens / conservative_tps / 3600.0
    measured_gpu_hours = target_tokens / float(tokens_per_second) / 3600.0 * gpu_count
    conservative_gpu_hours = training_hours * gpu_count
    maximum_gpu_hours_raw = production.get("maximum_gpu_hours_per_training")
    maximum_gpu_hours = (
        float(maximum_gpu_hours_raw) if maximum_gpu_hours_raw is not None else None
    )
    target_gpu_hours_raw = production.get("target_gpu_hours_per_training")
    target_gpu_hours = (
        float(target_gpu_hours_raw) if target_gpu_hours_raw is not None else maximum_gpu_hours
    )
    tokens_at_500_gpu_hours = (
        float(tokens_per_second) * (500.0 / gpu_count) * 3600.0
    )
    result: dict[str, Any] = {
        "target_tokens": target_tokens,
        "measured_tokens_per_second": float(tokens_per_second),
        "throughput_derate_fraction": derate,
        "conservative_tokens_per_second": conservative_tps,
        "measured_hours_to_target": target_tokens / float(tokens_per_second) / 3600.0,
        "conservative_hours_to_target": training_hours,
        "measured_gpu_hours_to_target": measured_gpu_hours,
        "conservative_gpu_hours_to_target": conservative_gpu_hours,
        "target_gpu_hours_per_training": target_gpu_hours,
        "maximum_gpu_hours_per_training": maximum_gpu_hours,
        "fits_target_gpu_hours": target_gpu_hours is None
        or conservative_gpu_hours <= target_gpu_hours,
        "fits_maximum_gpu_hours": maximum_gpu_hours is None
        or conservative_gpu_hours <= maximum_gpu_hours,
        "tokens_at_500_gpu_hours": tokens_at_500_gpu_hours,
        "gpu_hours_may_exceed_500": bool(production.get("allow_gpu_hours_above_500", True)),
    }
    end_value = production.get("reservation_end")
    start_value = start_at or production.get("forecast_start")
    if end_value and start_value:
        start = parse_timestamp(str(start_value))
        end = parse_timestamp(str(end_value))
        usable_hours = max(0.0, (end - start).total_seconds() / 3600.0 - recovery_hours)
        required_conservative_tps = (
            target_tokens / (usable_hours * 3600.0) if usable_hours > 0 else math.inf
        )
        required_measured_tps = required_conservative_tps / (1.0 - derate)
        result.update(
            {
                "forecast_start": start.isoformat(),
                "reservation_end": end.isoformat(),
                "recovery_buffer_hours": recovery_hours,
                "usable_training_hours": usable_hours,
                "required_measured_tokens_per_second": required_measured_tps,
                "fits_wallclock_reservation": training_hours <= usable_hours,
                "fits_reservation": training_hours <= usable_hours
                and (
                    maximum_gpu_hours is None
                    or conservative_gpu_hours <= maximum_gpu_hours
                ),
            }
        )
    return result


def scale_out_forecasts(
    profile: dict[str, Any], one_node_tokens_per_second: float
) -> list[dict[str, Any]]:
    """Project reservation fit without pretending scale-out has been measured."""
    production = profile.get("production", {})
    efficiencies = production.get("scale_out_efficiency_assumptions", {"1": 1.0})
    gpus_per_node = int(profile["required_total_gpus"])
    rows: list[dict[str, Any]] = []
    for raw_nodes, raw_efficiency in efficiencies.items():
        nodes = int(raw_nodes)
        efficiency = float(raw_efficiency)
        aggregate_tps = float(one_node_tokens_per_second) * nodes * efficiency
        forecast = production_forecast(
            profile,
            aggregate_tps,
            gpu_count=gpus_per_node * nodes,
        )
        rows.append(
            {
                "nodes": nodes,
                "gpus": gpus_per_node * nodes,
                "assumed_scale_efficiency": efficiency,
                "projected_tokens_per_second": aggregate_tps,
                "projected_hours_to_70b_derated": forecast.get(
                    "conservative_hours_to_target"
                ),
                "projected_gpu_hours_to_70b_derated": forecast.get(
                    "conservative_gpu_hours_to_target"
                ),
                "fits_wallclock_reservation": forecast.get(
                    "fits_wallclock_reservation"
                ),
                "fits_target_gpu_hours": forecast.get("fits_target_gpu_hours"),
                "fits_maximum_gpu_hours": forecast.get("fits_maximum_gpu_hours"),
                "fits_reservation": forecast.get("fits_reservation"),
                "evidence": "projection_requires_reservation_scale_gate",
            }
        )
    return sorted(rows, key=lambda row: int(row["nodes"]))


def production_readiness(profile: dict[str, Any]) -> dict[str, Any]:
    """Expose production blockers as explicit file gates in every report."""
    configured = profile.get("production", {}).get("readiness_artifacts", {})
    artifacts: dict[str, Any] = {}
    for name, raw_path in configured.items():
        path = Path(str(raw_path)).expanduser().resolve()
        artifacts[str(name)] = {"path": str(path), "exists": path.is_file()}
    blockers = [name for name, row in artifacts.items() if not row["exists"]]
    return {
        "ready": bool(artifacts) and not blockers,
        "blockers": blockers,
        "artifacts": artifacts,
    }


def campaign_rows(profile: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for phase_name, phase in profile["phases"].items():
        metrics_path = phase_root(profile, phase_name) / "metrics.json"
        if not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        window = metrics.get("accepted_window", {})
        tps = window.get("aggregate_tokens_per_second")
        forecast = production_forecast(profile, float(tps)) if tps else {}
        rows.append(
            {
                "phase": phase_name,
                "role": phase.get("role", ""),
                "semantic_class": phase.get("semantic_class", "strict_comparable"),
                "valid": bool(metrics.get("valid")),
                "throughput_evidence": bool(metrics.get("throughput_evidence")),
                "micro_batch_size": metrics.get("effective_micro_batch_size"),
                "global_batch_size": metrics.get("effective_global_batch_size"),
                "precision": metrics.get("effective_precision"),
                "tokens_per_second": tps,
                "logical_6n_mfu_pct": window.get("logical_6n_mfu_pct"),
                "median_step_ms": window.get("median_step_ms"),
                "memory_headroom_gib": metrics.get("memory_headroom_gib"),
                "dropped_assignment_rate": metrics.get("token_drop_health", {}).get(
                    "max_dropped_assignment_rate"
                ),
                "tokens_with_zero_kept_experts": metrics.get("token_drop_health", {}).get(
                    "max_tokens_with_zero_kept_experts"
                ),
                "hours_to_70b_derated": forecast.get("conservative_hours_to_target"),
                "gpu_hours_to_70b_derated": forecast.get("conservative_gpu_hours_to_target"),
                "fits_reservation": forecast.get("fits_reservation"),
                "declared_variations": ",".join(phase.get("declared_variations", [])),
            }
        )
    return sorted(
        rows,
        key=lambda row: float(row["tokens_per_second"] or 0.0),
        reverse=True,
    )


def confirmation_summaries(
    profile: dict[str, Any], rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    by_phase = {str(row["phase"]): row for row in rows}
    groups = profile.get("measurement_protocol", {}).get("confirmation_groups", {})
    result: dict[str, Any] = {}
    for name, spec in groups.items():
        baseline_name = str(spec["baseline_phase"])
        candidate_names = [str(value) for value in spec["candidate_phases"]]
        baseline = by_phase.get(baseline_name)
        candidates = [by_phase.get(phase_name) for phase_name in candidate_names]
        complete = bool(
            baseline
            and baseline.get("valid")
            and baseline.get("tokens_per_second")
            and all(
                row
                and row.get("valid")
                and row.get("throughput_evidence")
                and row.get("tokens_per_second")
                for row in candidates
            )
        )
        summary: dict[str, Any] = {
            "baseline_phase": baseline_name,
            "candidate_phases": candidate_names,
            "complete": complete,
            "promotion_eligible": False,
        }
        observed_values = [
            float(row["tokens_per_second"])
            for row in candidates
            if row
            and row.get("valid")
            and row.get("throughput_evidence")
            and row.get("tokens_per_second")
        ]
        summary["observed_candidate_tokens_per_second"] = observed_values
        summary["missing_candidate_phases"] = [
            phase_name
            for phase_name, row in zip(candidate_names, candidates)
            if not (
                row
                and row.get("valid")
                and row.get("throughput_evidence")
                and row.get("tokens_per_second")
            )
        ]
        if baseline and baseline.get("valid") and baseline.get("tokens_per_second"):
            baseline_tps = float(baseline["tokens_per_second"])
            min_improvement = float(spec.get("minimum_improvement_pct", 2.0))
            # Bound the best median still possible by treating every missing
            # repeat as infinitely fast.  If that optimistic bound misses the
            # threshold, further repeats cannot alter the rejection decision.
            optimistic = observed_values + [
                math.inf
            ] * (len(candidate_names) - len(observed_values))
            optimistic_median = statistics.median(optimistic) if optimistic else math.inf
            optimistic_improvement = (
                (optimistic_median / baseline_tps - 1.0) * 100.0
                if math.isfinite(optimistic_median)
                else math.inf
            )
            summary.update(
                {
                    "baseline_tokens_per_second": baseline_tps,
                    "minimum_improvement_pct": min_improvement,
                    "maximum_possible_median_tokens_per_second": (
                        optimistic_median if math.isfinite(optimistic_median) else None
                    ),
                    "maximum_possible_improvement_pct": (
                        optimistic_improvement
                        if math.isfinite(optimistic_improvement)
                        else None
                    ),
                    "promotion_impossible": optimistic_improvement < min_improvement,
                }
            )
        if complete:
            values = [float(row["tokens_per_second"]) for row in candidates if row]
            candidate_median = statistics.median(values)
            baseline_tps = float(baseline["tokens_per_second"])
            spread = (max(values) - min(values)) / candidate_median * 100.0
            improvement = (candidate_median / baseline_tps - 1.0) * 100.0
            max_spread = float(spec.get("maximum_repeat_spread_pct", 3.0))
            min_improvement = float(spec.get("minimum_improvement_pct", 2.0))
            summary.update(
                {
                    "baseline_tokens_per_second": baseline_tps,
                    "candidate_tokens_per_second": values,
                    "candidate_median_tokens_per_second": candidate_median,
                    "repeat_spread_pct": spread,
                    "improvement_over_baseline_pct": improvement,
                    "maximum_repeat_spread_pct": max_spread,
                    "minimum_improvement_pct": min_improvement,
                    "promotion_eligible": spread <= max_spread
                    and improvement >= min_improvement,
                }
            )
        result[str(name)] = summary
    return result


def write_campaign_report(profile: dict[str, Any]) -> dict[str, Any]:
    root = Path(profile["campaign_root"])
    root.mkdir(parents=True, exist_ok=True)
    rows = campaign_rows(profile)
    fieldnames = list(rows[0]) if rows else ["phase"]
    with (root / "leaderboard.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    valid = [
        row
        for row in rows
        if row["valid"] and row["throughput_evidence"] and row["tokens_per_second"]
    ]
    confirmations = confirmation_summaries(profile, rows)
    rejected_candidates = {
        phase_name
        for summary in confirmations.values()
        if not summary.get("promotion_eligible")
        and (summary.get("complete") or summary.get("promotion_impossible"))
        for phase_name in summary.get("candidate_phases", [])
    }
    decision_valid = [row for row in valid if row["phase"] not in rejected_candidates]
    strict = [row for row in decision_valid if row["semantic_class"] == "strict_comparable"]
    observed_best = valid[0] if valid else None
    best = decision_valid[0] if decision_valid else None
    best_strict = strict[0] if strict else None
    target = int(profile.get("production", {}).get("target_tokens", 70_000_000_000))
    scale_out = (
        scale_out_forecasts(profile, float(best["tokens_per_second"])) if best else []
    )
    smallest_projected_fit = next(
        (row for row in scale_out if row.get("fits_reservation")), None
    )
    decision = {
        "timestamp": now(),
        "best_any": best,
        "best_observed_unpromoted": observed_best if observed_best != best else None,
        "best_strict_comparable": best_strict,
        "provisional_one_node_production_eligible": bool(best and best.get("fits_reservation")),
        "scale_out_projections": scale_out,
        "smallest_projected_reservation_fit": smallest_projected_fit,
        "production_readiness": production_readiness(profile),
        "confirmation_summaries": confirmations,
        "eligibility_caveat": "Requires a second matched real-data confirmation, native-data gates, LR calibration, and manual approval.",
        "target_tokens": target,
        "rows": rows,
    }
    json_dump(root / "campaign_status.json", decision)
    lines = ["# Qwen one-node throughput decision", ""]
    if best:
        lines.extend(
            [
                f"- Fastest valid phase: `{best['phase']}` ({best['semantic_class']}).",
                f"- Throughput: {float(best['tokens_per_second']):,.2f} tokens/s.",
                f"- Logical MFU: {float(best['logical_6n_mfu_pct']):.3f}%.",
                f"- Derated 70B forecast: {float(best['hours_to_70b_derated']):.2f} hours / {float(best['gpu_hours_to_70b_derated']):.1f} H100 GPU-hours.",
                f"- Reservation fit at the declared start: **{'YES' if best['fits_reservation'] else 'NO'}**.",
            ]
        )
    else:
        lines.append("- No valid unprofiled throughput result is available.")
    if best_strict and best_strict is not best:
        lines.append(
            f"- Strict-comparable winner: `{best_strict['phase']}` at {float(best_strict['tokens_per_second']):,.2f} tokens/s."
        )
    if smallest_projected_fit:
        lines.append(
            "- Smallest projected reservation fit: "
            f"{smallest_projected_fit['nodes']} nodes / {smallest_projected_fit['gpus']} GPUs "
            f"at {float(smallest_projected_fit['assumed_scale_efficiency']) * 100:.0f}% assumed scale efficiency; "
            "this is a projection and must pass a reservation scale gate."
        )
    for name, confirmation in confirmations.items():
        if confirmation["complete"]:
            lines.append(
                f"- Confirmation `{name}`: {float(confirmation['candidate_median_tokens_per_second']):,.2f} tokens/s median, "
                f"{float(confirmation['repeat_spread_pct']):.2f}% spread, "
                f"{float(confirmation['improvement_over_baseline_pct']):+.2f}% versus baseline; "
                f"promotion **{'PASS' if confirmation['promotion_eligible'] else 'FAIL'}**."
            )
    lines.extend(
        [
            "- The 500 GPU-hour point is retained as a checkpoint; training may continue beyond it to reach the token target within the reservation.",
            "- Production readiness: "
            + (
                "READY"
                if decision["production_readiness"]["ready"]
                else "BLOCKED by "
                + ", ".join(decision["production_readiness"]["blockers"])
            )
            + ".",
            "- Long production remains manually gated.",
            "",
        ]
    )
    (root / "decision.md").write_text("\n".join(lines), encoding="utf-8")
    return decision


def expected_phase_seconds(phase: Mapping[str, Any]) -> int:
    if "expected_runtime_seconds" in phase:
        return int(phase["expected_runtime_seconds"])
    value = str(phase.get("expected_runtime_minutes", ""))
    numbers = [int(item) for item in re.findall(r"\d+", value)]
    if numbers:
        return max(numbers) * 60
    return min(int(phase["timeout_seconds"]), 900)


def run_campaign(
    profile: dict[str, Any], phases: Sequence[str], *, deadline: str | None = None
) -> dict[str, Any]:
    search = profile.get("search_window", {})
    deadline_value = deadline or search.get("deadline")
    if not deadline_value:
        raise ValueError("campaign requires --deadline or search_window.deadline")
    end = parse_timestamp(str(deadline_value))
    safety_seconds = int(search.get("safety_margin_seconds", 1200))
    outcomes: list[dict[str, Any]] = []
    for phase_name in phases:
        if phase_name not in profile["phases"]:
            raise ValueError(f"unknown phase: {phase_name}")
        root = phase_root(profile, phase_name)
        if (root / "step_receipt.json").exists():
            outcomes.append({"phase": phase_name, "state": "already_complete"})
            continue
        condition = phase_run_condition(profile, phase_name)
        if not condition["run"]:
            outcomes.append(
                {"phase": phase_name, "state": "skipped_condition", "condition": condition}
            )
            continue
        remaining = (end - dt.datetime.now(end.tzinfo)).total_seconds()
        expected = expected_phase_seconds(profile["phases"][phase_name])
        if remaining < expected + safety_seconds:
            outcomes.append(
                {
                    "phase": phase_name,
                    "state": "skipped_deadline",
                    "remaining_seconds": remaining,
                    "expected_seconds": expected,
                }
            )
            break
        try:
            receipt = run_phase(profile, phase_name)
        except Exception as exc:
            outcomes.append({"phase": phase_name, "state": "launcher_error", "error": str(exc)})
            continue
        outcomes.append(
            {
                "phase": phase_name,
                "state": "valid" if receipt.get("metrics", {}).get("valid") else "rejected",
                "exit_code": receipt.get("exit_code"),
            }
        )
        write_campaign_report(profile)
    return {
        "timestamp": now(),
        "deadline": end.isoformat(),
        "outcomes": outcomes,
        "report": write_campaign_report(profile),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    for name in (
        "inventory",
        "gpu-status",
        "dry-run",
        "run",
        "finalize-detached",
        "summarize",
        "analyze-profile",
        "select-next",
        "status",
        "campaign",
        "report",
        "_worker",
    ):
        sub = subparsers.add_parser(name)
        sub.add_argument("--profile", type=Path, required=True)
        if name in {"run", "finalize-detached", "summarize", "analyze-profile", "select-next", "_worker"}:
            sub.add_argument("--phase", required=True)
        if name == "dry-run":
            sub.add_argument("--phases", nargs="+", required=True)
        if name == "campaign":
            sub.add_argument("--phases", nargs="+", required=True)
            sub.add_argument("--deadline")
        if name == "_worker":
            sub.add_argument("--master-addr", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    profile = load_profile(args.profile.resolve())
    if args.action == "inventory":
        result = inventory(profile, reject_active_steps=False)
    elif args.action == "gpu-status":
        result = gpu_status(profile)
    elif args.action == "dry-run":
        result = dry_run_wave(profile, args.phases)
    elif args.action == "run":
        result = run_phase(profile, args.phase)
    elif args.action == "finalize-detached":
        result = finalize_extern_detached_phase(profile, args.phase)
    elif args.action == "summarize":
        result = summarize_phase(profile, args.phase)
    elif args.action == "analyze-profile":
        result = analyze_profile(profile, args.phase)
    elif args.action == "select-next":
        result = select_next(profile, args.phase)
    elif args.action == "status":
        result = campaign_status(profile)
    elif args.action == "campaign":
        result = run_campaign(profile, args.phases, deadline=args.deadline)
    elif args.action == "report":
        result = write_campaign_report(profile)
    else:
        raise SystemExit(worker(profile, args.phase, args.master_addr))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
