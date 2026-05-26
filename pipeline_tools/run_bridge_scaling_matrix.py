#!/usr/bin/env python3
"""Run sparse Bridge architecture scaling probes from a matrix config."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.runtime import _deep_merge, _load_pipeline_config, _resolve_profile
from pipeline_tools.scaling_registry import (
    ARCHITECTURE_FAMILIES,
    SCALE_SPECS,
    as_metadata_row,
    recipe_name,
    run_id as scaling_run_id,
)


FAILURE_PATTERNS = [
    ("cuda_launch", re.compile(r"Megatron requires CUDA|cuda_available[\"']?\s*:\s*false|cuda_device_count[\"']?\s*:\s*0|Driver/library version mismatch", re.IGNORECASE)),
    ("invalid_parallelism", re.compile(r"num_moe_experts.*must be divisible|expert.*parallel.*size.*not.*divide|experts.*not divisible by.*ranks|expert_model_parallel_size.*invalid|virtual_pipeline_model_parallel_size must be specified", re.IGNORECASE)),
    ("triton_cache", re.compile(r"FileNotFoundError.*(?:\.triton/cache|triton_cache)|_permute_kernel\.json|TRITON_CACHE_DIR", re.IGNORECASE)),
    ("oom", re.compile(r"out of memory|OUT_OF_MEMORY|torch\.OutOfMemoryError", re.IGNORECASE)),
    ("nccl", re.compile(r"NCCL error|NCCL WARN|DistBackendError|NCCL_ERROR|ncclInternalError|ncclInvalidArgument", re.IGNORECASE)),
    ("deepep_nvshmem_disabled", re.compile(r"NVSHMEM is disable during compilation|NVSHMEM is disabled during compilation", re.IGNORECASE)),
    ("deepep_unsupported_ep_ranks", re.compile(r"Unsupported number of EP ranks", re.IGNORECASE)),
    ("missing_kernel", re.compile(r"No module named 'scaled_masked_softmax_cuda'|missing.*kernel|DeepEP is not installed", re.IGNORECASE)),
    ("attention_backend", re.compile(r"No dot product attention backend is available", re.IGNORECASE)),
    ("config_error", re.compile(r"ConfigAttributeError|ValidationError|ValueError|KeyError", re.IGNORECASE)),
    ("timeout", re.compile(r"TIMEOUT|DUE TO TIME LIMIT", re.IGNORECASE)),
]


@dataclass(frozen=True)
class ProbeRow:
    stage: str
    family: str
    scale_label: str
    variant_label: str
    num_gpus: int
    num_nodes: int
    gpus_per_node: int
    nproc_per_node: int
    tensor_parallel: int
    pipeline_parallel: int
    context_parallel: int
    expert_parallel: int
    data_parallel: int
    expert_tensor_parallel: int
    expert_data_parallel: int
    global_batch_size: int
    micro_batch_size: int
    train_iters: int
    token_budget_tokens: int
    warmup_iters: int
    log_interval: int
    save_interval: int
    seq_length: int
    time_limit: str
    run_id: str
    extra_overrides: tuple[str, ...]
    extra_env: tuple[tuple[str, str], ...]
    extra_sbatch_flags: tuple[str, ...]
    preflight_cuda: bool
    srun_args: tuple[str, ...]
    nsys_profile: bool
    nsys_output_dir: str
    nsys_trace: tuple[str, ...]
    nsys_capture_range: str
    nsys_capture_range_end: str
    nsys_extra_args: tuple[str, ...]
    mfu_gate_pct: float
    peak_tflops_per_gpu: float
    accelerator_label: str


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise SystemExit(f"Matrix config must be a mapping: {path}")
    return payload


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _stage_config(matrix: dict[str, Any], stage: str) -> dict[str, Any]:
    stages = matrix.get("stages", {})
    if not isinstance(stages, dict) or stage not in stages:
        raise SystemExit(f"Matrix has no stage {stage!r}")
    cfg = stages[stage]
    if not isinstance(cfg, dict):
        raise SystemExit(f"Matrix stage {stage!r} must be a mapping")
    return cfg


def _gpu_layout(num_gpus: int, max_gpus_per_node: int) -> tuple[int, int, int]:
    if num_gpus < 1:
        raise ValueError("num_gpus must be positive")
    gpus_per_node = min(max_gpus_per_node, num_gpus)
    if num_gpus % gpus_per_node != 0:
        raise ValueError(f"num_gpus={num_gpus} is not divisible by gpus_per_node={gpus_per_node}")
    num_nodes = max(1, num_gpus // gpus_per_node)
    return num_nodes, gpus_per_node, gpus_per_node


def _micro_batch(matrix: dict[str, Any], family: str, scale_label: str, num_gpus: int, stage_cfg: dict[str, Any]) -> int:
    default = int(stage_cfg.get("micro_batch_size", matrix.get("defaults", {}).get("micro_batch_size", 1)))
    by_scale = matrix.get("micro_batch_by_scale", {})
    if isinstance(by_scale, dict) and scale_label in by_scale:
        default = int(by_scale[scale_label])
    by_family = matrix.get("micro_batch_by_family", {})
    if isinstance(by_family, dict) and family in by_family:
        value = by_family[family]
        if isinstance(value, dict):
            default = int(value.get(scale_label, value.get("default", default)))
        else:
            default = int(value)
    if num_gpus > 1:
        default = int(stage_cfg.get("multi_gpu_micro_batch_size", default))
    return max(1, default)


def _parallelism(matrix: dict[str, Any], family: str, scale_label: str, num_gpus: int) -> dict[str, int]:
    defaults = {
        "tp": min(num_gpus, 8) if num_gpus > 1 else 1,
        "pp": 1,
        "cp": 1,
        "ep": 1,
        "etp": 1,
    }
    if "moe" in family and num_gpus > 1:
        defaults["tp"] = max(1, min(2, num_gpus))
        defaults["ep"] = max(1, num_gpus // defaults["tp"])
    overrides = matrix.get("parallelism_overrides", {})
    if isinstance(overrides, dict):
        for key in (
            family,
            f"{family}:{num_gpus}",
            f"{family}:{scale_label}",
            f"{family}:{scale_label}:{num_gpus}",
        ):
            value = overrides.get(key)
            if isinstance(value, dict):
                defaults.update({str(k): int(v) for k, v in value.items()})
    return _finalize_parallelism(defaults, num_gpus=num_gpus)


def _finalize_parallelism(parallel: dict[str, int], *, num_gpus: int) -> dict[str, int]:
    for key in ("tp", "pp", "cp", "ep", "etp"):
        parallel[key] = max(1, int(parallel.get(key, 1)))
    attn_model_size = max(1, parallel["tp"] * parallel["pp"] * parallel["cp"])
    expert_model_size = max(1, parallel["etp"] * parallel["ep"] * parallel["pp"])
    parallel["dp"] = max(1, num_gpus // attn_model_size)
    parallel["edp"] = max(1, num_gpus // expert_model_size)
    return parallel


def _matches_filter(raw: dict[str, Any], key: str, value: str | int) -> bool:
    values = {str(item) for item in _as_list(raw.get(key, raw.get(f"{key}s", [])))}
    return not values or str(value) in values


def _variant_configs(stage_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    variants = stage_cfg.get("variants", [{}])
    if not isinstance(variants, list) or not variants:
        return [{}]
    return [variant for variant in variants if isinstance(variant, dict)]


def _variant_label(variant: dict[str, Any]) -> str:
    label = str(variant.get("label", "")).strip()
    if not label:
        return ""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_")


def _row_excluded(matrix: dict[str, Any], *, stage: str, family: str, scale_label: str, num_gpus: int) -> bool:
    exclusions = matrix.get("exclude_rows", [])
    if not isinstance(exclusions, list):
        return False
    for raw in exclusions:
        if not isinstance(raw, dict):
            continue
        stages = {str(item) for item in _as_list(raw.get("stage", raw.get("stages", [])))}
        families = {str(item) for item in _as_list(raw.get("family", raw.get("families", [])))}
        scales = {str(item) for item in _as_list(raw.get("scale", raw.get("scales", [])))}
        gpus = {int(item) for item in _as_list(raw.get("gpus", raw.get("num_gpus", [])))}
        if stages and stage not in stages:
            continue
        if families and family not in families:
            continue
        if scales and scale_label not in scales:
            continue
        if gpus and num_gpus not in gpus:
            continue
        return True
    return False


def _build_rows(matrix: dict[str, Any], stage: str, max_gpus: int) -> list[ProbeRow]:
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults", {}), dict) else {}
    stage_cfg = _stage_config(matrix, stage)
    families = [str(item) for item in _as_list(stage_cfg.get("families", matrix.get("families", list(ARCHITECTURE_FAMILIES))))]
    scales = [str(item) for item in _as_list(stage_cfg.get("scales", []))]
    gpu_counts = [int(item) for item in _as_list(stage_cfg.get("gpus", [1]))]
    gated_scales = {str(item) for item in _as_list(matrix.get("gated_scales", []))}
    max_gpus_per_node = int(stage_cfg.get("max_gpus_per_node", defaults.get("max_gpus_per_node", 8)))
    rows: list[ProbeRow] = []
    for family in families:
        if family not in ARCHITECTURE_FAMILIES:
            raise SystemExit(f"Unknown architecture family in matrix: {family}")
        for scale_label in scales:
            if scale_label not in SCALE_SPECS:
                raise SystemExit(f"Unknown scale label in matrix: {scale_label}")
            if scale_label in gated_scales and not bool(stage_cfg.get("allow_gated_scales", False)):
                continue
            for num_gpus in gpu_counts:
                if num_gpus > max_gpus:
                    continue
                if _row_excluded(matrix, stage=stage, family=family, scale_label=scale_label, num_gpus=num_gpus):
                    continue
                for variant in _variant_configs(stage_cfg):
                    if not _matches_filter(variant, "family", family):
                        continue
                    if not _matches_filter(variant, "scale", scale_label):
                        continue
                    if not _matches_filter(variant, "gpus", num_gpus):
                        continue
                    label = _variant_label(variant)
                    num_nodes, gpus_per_node, nproc_per_node = _gpu_layout(num_gpus, max_gpus_per_node)
                    parallel = _parallelism(matrix, family, scale_label, num_gpus)
                    variant_parallel = variant.get("parallelism")
                    if isinstance(variant_parallel, dict):
                        parallel.update({str(k): int(v) for k, v in variant_parallel.items()})
                        parallel = _finalize_parallelism(parallel, num_gpus=num_gpus)
                    seq_length = int(variant.get("seq_length", stage_cfg.get("seq_length", defaults.get("seq_length", 4096))))
                    global_batch_size = int(variant.get("global_batch_size", stage_cfg.get("global_batch_size", defaults.get("global_batch_size", 32))))
                    micro_batch_size = int(variant.get("micro_batch_size", _micro_batch(matrix, family, scale_label, num_gpus, stage_cfg)))
                    token_budget_tokens = int(
                        variant.get(
                            "token_budget_tokens",
                            stage_cfg.get("token_budget_tokens", defaults.get("token_budget_tokens", 0)),
                        )
                        or 0
                    )
                    if token_budget_tokens > 0:
                        train_iters = max(1, math.ceil(token_budget_tokens / max(1, global_batch_size * seq_length)))
                    else:
                        train_iters = int(variant.get("train_iters", stage_cfg.get("train_iters", defaults.get("train_iters", 50))))
                    warmup_iters = int(variant.get("warmup_iters", stage_cfg.get("warmup_iters", defaults.get("warmup_iters", 10))))
                    log_interval = int(variant.get("log_interval", stage_cfg.get("log_interval", defaults.get("log_interval", 5))))
                    save_interval = int(variant.get("save_interval", stage_cfg.get("save_interval", defaults.get("save_interval", 0))))
                    row_run_id = scaling_run_id(family, scale_label, num_gpus)
                    if label:
                        row_run_id = f"{row_run_id}_{label}"
                    launch_cfg = {}
                    for source in (defaults.get("launch", {}), stage_cfg.get("launch", {}), variant.get("launch", {})):
                        if isinstance(source, dict):
                            launch_cfg.update(source)
                    env_items: dict[str, str] = {}
                    for source in (variant.get("env", {}),):
                        if isinstance(source, dict):
                            env_items.update({str(k): str(v) for k, v in source.items()})
                    extra_sbatch_flags: list[str] = []
                    for source in (
                        defaults.get("extra_sbatch_flags", []),
                        stage_cfg.get("extra_sbatch_flags", []),
                        variant.get("extra_sbatch_flags", []),
                    ):
                        extra_sbatch_flags.extend(str(item) for item in _as_list(source) if str(item).strip())
                    mfu_gate_pct = float(variant.get("mfu_gate_pct", stage_cfg.get("mfu_gate_pct", defaults.get("mfu_gate_pct", 30.0))))
                    peak_tflops_per_gpu = float(variant.get("peak_tflops_per_gpu", stage_cfg.get("peak_tflops_per_gpu", defaults.get("peak_tflops_per_gpu", 312.0))))
                    accelerator_label = str(variant.get("accelerator_label", stage_cfg.get("accelerator_label", defaults.get("accelerator_label", "A100 BF16"))))
                    metadata = as_metadata_row(family, scale_label)
                    num_heads = int(metadata.get("num_attention_heads", 1) or 1)
                    num_experts = int(
                        metadata.get("qwen_moe_experts", 0)
                        or metadata.get("generic_moe_experts", 0)
                        or metadata.get("mla_experts", 0)
                        or metadata.get("glm_moe_experts", 0)
                        or metadata.get("nemotron_moe_experts", 0)
                        or 0
                    )
                    attn_model_size = max(1, parallel["tp"] * parallel["pp"] * parallel["cp"])
                    expert_model_size = max(1, parallel["etp"] * parallel["ep"] * parallel["pp"])
                    if attn_model_size > num_gpus or num_gpus % attn_model_size != 0:
                        continue
                    if expert_model_size > num_gpus or num_gpus % expert_model_size != 0:
                        continue
                    if num_heads % max(1, parallel["tp"]) != 0:
                        continue
                    if num_experts > 0 and parallel["ep"] > 1 and num_experts % parallel["ep"] != 0:
                        continue
                    denom = max(1, micro_batch_size * parallel["dp"])
                    if global_batch_size % denom != 0:
                        continue
                    rows.append(
                        ProbeRow(
                            stage=stage,
                            family=family,
                            scale_label=scale_label,
                            variant_label=label,
                            num_gpus=num_gpus,
                            num_nodes=num_nodes,
                            gpus_per_node=gpus_per_node,
                            nproc_per_node=nproc_per_node,
                            tensor_parallel=parallel["tp"],
                            pipeline_parallel=parallel["pp"],
                            context_parallel=parallel["cp"],
                            expert_parallel=parallel["ep"],
                            data_parallel=parallel["dp"],
                            expert_tensor_parallel=parallel["etp"],
                            expert_data_parallel=parallel["edp"],
                            global_batch_size=global_batch_size,
                            micro_batch_size=max(1, micro_batch_size),
                            train_iters=train_iters,
                            token_budget_tokens=token_budget_tokens,
                            warmup_iters=warmup_iters,
                            log_interval=log_interval,
                            save_interval=save_interval,
                            seq_length=seq_length,
                            time_limit=str(variant.get("time", stage_cfg.get("time", defaults.get("time", "01:00:00")))),
                            run_id=row_run_id,
                            extra_overrides=tuple(str(item) for item in variant.get("overrides", []) if str(item).strip()),
                            extra_env=tuple(env_items.items()),
                            extra_sbatch_flags=tuple(extra_sbatch_flags),
                            preflight_cuda=bool(launch_cfg.get("preflight_cuda", False)),
                            srun_args=tuple(str(item) for item in launch_cfg.get("srun_args", []) if str(item).strip()),
                            nsys_profile=bool(launch_cfg.get("nsys_profile", False)),
                            nsys_output_dir=str(launch_cfg.get("nsys_output_dir", "")).strip(),
                            nsys_trace=tuple(str(item) for item in _as_list(launch_cfg.get("nsys_trace", [])) if str(item).strip()),
                            nsys_capture_range=str(launch_cfg.get("nsys_capture_range", "")).strip(),
                            nsys_capture_range_end=str(launch_cfg.get("nsys_capture_range_end", "")).strip(),
                            nsys_extra_args=tuple(str(item) for item in _as_list(launch_cfg.get("nsys_extra_args", [])) if str(item).strip()),
                            mfu_gate_pct=mfu_gate_pct,
                            peak_tflops_per_gpu=peak_tflops_per_gpu,
                            accelerator_label=accelerator_label,
                        )
                    )
    return rows


def _stage_output_dir(profile: dict[str, Any], key: str, fallback: str) -> str:
    value = profile.get(key, {})
    if isinstance(value, dict) and str(value.get("output_dir", "")).strip():
        return str(value["output_dir"])
    return fallback


def _external_artifacts(matrix: dict[str, Any]) -> dict[str, str]:
    raw = matrix.get("external_artifacts", {})
    if not isinstance(raw, dict):
        return {}
    return {str(key): str(value) for key, value in raw.items() if str(value).strip()}


def _matrix_output_dir(matrix: dict[str, Any], key: str) -> str:
    artifacts = _external_artifacts(matrix)
    value = artifacts.get(key, "")
    return str(value).strip()


def _required_artifacts(matrix: dict[str, Any]) -> dict[str, Path]:
    required: dict[str, Path] = {}
    raw_required = matrix.get("required_artifacts", {})
    if isinstance(raw_required, dict):
        for label, value in raw_required.items():
            if str(value).strip():
                required[str(label)] = Path(str(value))
    artifacts = _external_artifacts(matrix)
    inferred = {
        "sampled_manifest": artifacts.get("sampled_manifest", ""),
        "tokenized_manifest": artifacts.get("tokenized_manifest", ""),
        "tokenizer_model": artifacts.get("tokenizer_model", ""),
    }
    for label, value in inferred.items():
        if str(value).strip():
            required.setdefault(label, Path(str(value)))
    return required


def _validate_matrix_artifacts(matrix: dict[str, Any], stage: str) -> None:
    if stage == "aggregate":
        return
    required = _required_artifacts(matrix)
    missing = [f"{label}: {path}" for label, path in required.items() if not path.exists()]
    if missing:
        detail = "\n  - ".join(missing)
        raise SystemExit(f"Missing required matrix artifacts; refusing to launch rows:\n  - {detail}")

    checks = matrix.get("artifact_checks", {})
    if not isinstance(checks, dict):
        return
    manifest_path = required.get("tokenized_manifest")
    if manifest_path is None:
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid tokenized manifest JSON: {manifest_path}") from exc
    expected_tokenizer_type = str(checks.get("tokenizer_type", "")).strip()
    if expected_tokenizer_type and str(manifest.get("tokenizer_type", "")).strip() != expected_tokenizer_type:
        raise SystemExit(
            f"Tokenized manifest {manifest_path} has tokenizer_type={manifest.get('tokenizer_type')!r}; "
            f"expected {expected_tokenizer_type!r}"
        )
    expected_vocab = checks.get("vocab_size")
    if expected_vocab not in (None, ""):
        observed_vocab = manifest.get("vocab_size")
        if observed_vocab not in (None, "") and int(observed_vocab) != int(expected_vocab):
            raise SystemExit(
                f"Tokenized manifest {manifest_path} has vocab_size={observed_vocab!r}; "
                f"expected {int(expected_vocab)}"
            )
    expected_model = str(checks.get("tokenizer_model", "")).strip()
    if expected_model and str(manifest.get("tokenizer_model", "")).strip() != expected_model:
        raise SystemExit(
            f"Tokenized manifest {manifest_path} has tokenizer_model={manifest.get('tokenizer_model')!r}; "
            f"expected {expected_model!r}"
        )


def _base_training_overrides(profile: dict[str, Any]) -> list[str]:
    training = profile.get("training", {})
    overrides = training.get("overrides", []) if isinstance(training, dict) else []
    return [str(item) for item in overrides] if isinstance(overrides, list) else []


def _has_override_key(overrides: list[str], key: str) -> bool:
    prefix = f"{key}="
    return any(str(item).strip().startswith(prefix) for item in overrides)


def _render_row_template(value: str, *, row_root: Path) -> str:
    return str(value).replace("{row_root}", str(row_root))


def _gres_with_count(base_gres: str, gpus_per_node: int) -> str:
    parts = base_gres.split(":")
    if len(parts) >= 3 and parts[0] == "gpu":
        return ":".join([*parts[:-1], str(gpus_per_node)])
    if len(parts) == 2 and parts[0] == "gpu":
        return f"{base_gres}:{gpus_per_node}"
    return base_gres or f"gpu:{gpus_per_node}"


def _resource_override(base_profile: dict[str, Any], row: ProbeRow) -> dict[str, Any]:
    executor = dict(base_profile.get("executor", {})) if isinstance(base_profile.get("executor", {}), dict) else {}
    extra_flags = [str(item) for item in executor.get("extra_sbatch_flags", []) if str(item).strip()]
    extra_flags = [flag for flag in extra_flags if not flag.startswith("--nodes") and not flag.startswith("--ntasks")]
    extra_flags.extend(row.extra_sbatch_flags)
    extra_flags.append(f"--nodes={row.num_nodes}")
    if row.num_nodes > 1:
        extra_flags.append("--ntasks-per-node=1")
    base_gres = str(executor.get("gres", "")).strip()
    executor.update(
        {
            "gres": _gres_with_count(base_gres, row.gpus_per_node),
            "time": row.time_limit,
            "extra_sbatch_flags": extra_flags,
        }
    )
    return executor


def _materialize_config(
    *,
    config_path: Path,
    base_profile_name: str,
    output_root: Path,
    matrix: dict[str, Any],
    row: ProbeRow,
) -> tuple[Path, str, Path]:
    config = _load_pipeline_config(config_path)
    base_profile = _resolve_profile(config, base_profile_name)
    row_root = _row_root(output_root, row)
    profile_name = f"scaling_{row.stage}_{row.family}_{row.scale_label}_g{row.num_gpus}"
    metadata = as_metadata_row(row.family, row.scale_label)
    family_cfg = ARCHITECTURE_FAMILIES[row.family]
    tokenizer_by_family = matrix.get("tokenizer_id_by_family", {})
    tokenizer_id = str(family_cfg["tokenizer_id"])
    if isinstance(tokenizer_by_family, dict):
        tokenizer_id = str(tokenizer_by_family.get(row.family, tokenizer_id))
    runtime_env = {}
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults", {}), dict) else {}
    if isinstance(defaults.get("env", {}), dict):
        runtime_env.update({str(k): str(v) for k, v in defaults["env"].items()})
    stage_cfg = _stage_config(matrix, row.stage)
    stage_env = stage_cfg.get("env", {})
    if isinstance(stage_env, dict):
        runtime_env.update({str(k): str(v) for k, v in stage_env.items()})
    runtime_env.update(
        {key: _render_row_template(value, row_root=row_root) for key, value in dict(row.extra_env).items()}
    )

    training_overrides = _base_training_overrides(base_profile)
    training_overrides.extend(
        _render_row_template(str(item), row_root=row_root)
        for item in defaults.get("overrides", [])
        if str(item).strip()
    )
    training_overrides.extend(
        _render_row_template(str(item), row_root=row_root)
        for item in stage_cfg.get("overrides", [])
        if str(item).strip()
    )
    training_overrides.extend(_render_row_template(item, row_root=row_root) for item in row.extra_overrides)

    parallel_overrides = [
        f"model.tensor_model_parallel_size={row.tensor_parallel}",
        f"model.pipeline_model_parallel_size={row.pipeline_parallel}",
        f"model.context_parallel_size={row.context_parallel}",
    ]
    if "moe" in row.family or row.expert_parallel > 1:
        parallel_overrides.append(f"model.expert_model_parallel_size={row.expert_parallel}")
        parallel_overrides.append(f"model.expert_tensor_parallel_size={row.expert_tensor_parallel}")
    if row.expert_parallel > 1 and not _has_override_key(training_overrides, "model.moe_token_dispatcher_type"):
        parallel_overrides.append("model.moe_token_dispatcher_type=alltoall")
    if (row.tensor_parallel > 1 or row.expert_parallel > 1) and not _has_override_key(training_overrides, "model.sequence_parallel"):
        parallel_overrides.append("model.sequence_parallel=true")
    training_overrides.extend(parallel_overrides)
    if row.save_interval <= 0:
        training_overrides.append("checkpoint.save_interval=0")

    run_cfg = {
        "id": row.run_id,
        "kind": "megatron_bridge",
        "backend": "megatron_bridge",
        "recipe": recipe_name(row.family, row.scale_label),
        "tokenizer_id": tokenizer_id,
        "train": {
            "micro_batch_size": row.micro_batch_size,
        },
    }
    profile_override = {
        "output_root": str(row_root),
        "logs_dir": str(row_root / "logs"),
        "executor": _resource_override(base_profile, row),
        "runtime": {"env": runtime_env},
        "sample": {
            "output_dir": _matrix_output_dir(matrix, "sample_output_dir")
            or _stage_output_dir(base_profile, "sample", str(row_root / "sampled")),
        },
        "tokenizer_training": {
            "output_dir": _matrix_output_dir(matrix, "tokenizer_training_output_dir")
            or _stage_output_dir(base_profile, "tokenizer_training", str(row_root / "tokenizers")),
        },
        "tokenization": {
            "output_dir": _matrix_output_dir(matrix, "tokenization_output_dir")
            or _stage_output_dir(base_profile, "tokenization", str(row_root / "tokenized_megatron")),
        },
        "training": {
            "output_dir": str(row_root / "runs"),
            "seq_length": row.seq_length,
            "nproc_per_node": row.nproc_per_node,
            "nnodes": row.num_nodes,
            "train": {
                "train_iters": row.train_iters,
                "global_batch_size": row.global_batch_size,
                "micro_batch_size": row.micro_batch_size,
                "log_interval": row.log_interval,
                "save_interval": row.save_interval,
                "token_budget_tokens": row.token_budget_tokens or "",
            },
            "eval": {
                "eval_interval": row.train_iters,
                "eval_iters": 0,
            },
            "overrides": training_overrides,
            "launch": {
                "preflight_cuda": row.preflight_cuda,
                "srun_args": list(row.srun_args),
                "nsys_profile": row.nsys_profile,
                "nsys_output_dir": _render_row_template(row.nsys_output_dir, row_root=row_root),
                "nsys_trace": list(row.nsys_trace),
                "nsys_capture_range": row.nsys_capture_range,
                "nsys_capture_range_end": row.nsys_capture_range_end,
                "nsys_extra_args": list(row.nsys_extra_args),
            },
            "runs": [run_cfg],
        },
        "benchmark": {
            "output_dir": str(row_root / "benchmarks"),
        },
        "summary": {
            "summary_csv": str(row_root / "summary.csv"),
            "gate_json": str(row_root / "gate.json"),
        },
    }
    resolved_profile = _deep_merge(base_profile, profile_override)
    resolved_profile["training"]["runs"] = [run_cfg]
    sweep_config = {
        "schema_version": config.get("schema_version", 1),
        "defaults": {},
        "profiles": {profile_name: resolved_profile},
    }
    row_root.mkdir(parents=True, exist_ok=True)
    (row_root / "probe_metadata.json").write_text(
        json.dumps({"row": row.__dict__, "model": metadata}, indent=2) + "\n",
        encoding="utf-8",
    )
    config_out = row_root / "scaling_config.json"
    config_out.write_text(json.dumps(sweep_config, indent=2) + "\n", encoding="utf-8")
    return config_out, profile_name, row_root


def _row_root(output_root: Path, row: ProbeRow) -> Path:
    row_root = output_root / row.stage / row.family / row.scale_label / f"g{row.num_gpus}"
    if row.variant_label:
        row_root = row_root / row.variant_label
    return row_root


def _run_pipeline(
    *,
    config_path: Path,
    profile_name: str,
    row: ProbeRow,
    row_root: Path,
    dry_run: bool,
    force: bool,
    submit_chain: bool,
) -> int:
    cmd = [
        sys.executable,
        "-m",
        "pipeline.run",
        "--config",
        str(config_path),
        "--profile",
        profile_name,
        "--start-at",
        "train",
        "--stop-after",
        "train",
        "--run-id",
        row.run_id,
    ]
    if dry_run:
        cmd.append("--dry-run")
    if force:
        cmd.extend(["--force-stage", "train"])
    if submit_chain:
        cmd.append("--submit-chain")
    driver_log = row_root / "scaling_driver.log"
    with driver_log.open("a", encoding="utf-8") as handle:
        handle.write(f"[{dt.datetime.now(dt.timezone.utc).isoformat()}] [CMD] {' '.join(cmd)}\n")
        handle.flush()
        proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=handle, stderr=subprocess.STDOUT, check=False)
        handle.write(f"[EXIT] {proc.returncode}\n")
    return int(proc.returncode)


def _summarize(row: ProbeRow, row_root: Path) -> dict[str, str]:
    out_csv = row_root / "throughput.csv"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "pipeline_tools" / "summarize_bridge_throughput.py"),
        "--logs-root",
        str(row_root / "logs"),
        "--seq-length",
        str(row.seq_length),
        "--warmup-iters",
        str(row.warmup_iters),
        "--peak-tflops-per-gpu",
        str(row.peak_tflops_per_gpu),
        "--output-csv",
        str(out_csv),
    ]
    subprocess.run(cmd, check=False, cwd=REPO_ROOT)
    if not out_csv.exists():
        return {}
    with out_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows[0] if rows else {}


def _classify_failure(row_root: Path, exit_code: int, metrics: dict[str, str]) -> str:
    if exit_code == 0 and metrics:
        return "ok"
    text_parts: list[str] = []
    for path in row_root.glob("**/*.log"):
        try:
            text_parts.append(path.read_text(encoding="utf-8", errors="replace")[-20000:])
        except OSError:
            pass
    for path in row_root.glob("**/*.jsonl"):
        try:
            text_parts.append(path.read_text(encoding="utf-8", errors="replace")[-20000:])
        except OSError:
            pass
    text = "\n".join(text_parts)
    for label, pattern in FAILURE_PATTERNS:
        if pattern.search(text):
            return label
    if exit_code == 0:
        return "no_metrics"
    return "failed"


def _write_result(row: ProbeRow, row_root: Path, exit_code: int, metrics: dict[str, str]) -> dict[str, Any]:
    metadata = as_metadata_row(row.family, row.scale_label)
    raw_status = _classify_failure(row_root, exit_code, metrics)
    num_experts = int(
        metadata.get("qwen_moe_experts", 0)
        or metadata.get("generic_moe_experts", 0)
        or metadata.get("mla_experts", 0)
        or metadata.get("glm_moe_experts", 0)
        or metadata.get("nemotron_moe_experts", 0)
    )
    if num_experts > 0 and row.expert_parallel > 1 and num_experts % row.expert_parallel != 0:
        raw_status = "invalid_parallelism"
    result: dict[str, Any] = {
        **metadata,
        "run_id": row.run_id,
        "stage": row.stage,
        "variant_label": row.variant_label,
        "num_gpus": row.num_gpus,
        "num_nodes": row.num_nodes,
        "gpus_per_node": row.gpus_per_node,
        "nproc_per_node": row.nproc_per_node,
        "tp": row.tensor_parallel,
        "pp": row.pipeline_parallel,
        "cp": row.context_parallel,
        "ep": row.expert_parallel,
        "dp": row.data_parallel,
        "etp": row.expert_tensor_parallel,
        "edp": row.expert_data_parallel,
        "global_batch_size": row.global_batch_size,
        "micro_batch_size": row.micro_batch_size,
        "train_iters": row.train_iters,
        "warmup_iters": row.warmup_iters,
        "seq_length": row.seq_length,
        "exit_code": exit_code,
        "status": raw_status,
        "row_root": str(row_root),
    }
    result.update(metrics)
    result["mfu_gate_pct"] = row.mfu_gate_pct
    result["peak_tflops_per_gpu"] = row.peak_tflops_per_gpu
    result["accelerator_label"] = row.accelerator_label
    try:
        mfu_pct = float(result.get("mean_mfu_pct_of_peak", "") or 0.0)
    except ValueError:
        mfu_pct = 0.0
    result["promotion_status"] = "promote" if result["status"] == "ok" and mfu_pct >= row.mfu_gate_pct else "hold"
    for budget in (12_000_000_000, 100_000_000_000):
        key = f"estimated_{budget // 1_000_000_000}b_gpu_hours"
        try:
            tok_s = float(result.get("median_tokens_per_second", "") or 0)
        except ValueError:
            tok_s = 0.0
        result[key] = round((budget / tok_s) * row.num_gpus / 3600.0, 3) if tok_s > 0 else ""
    (row_root / "probe_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _collect_results(output_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(output_root.glob("**/probe_result.json")):
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return rows


def _collect_existing_rows(output_root: Path, rows: list[ProbeRow], *, parallelism: int = 1) -> list[dict[str, Any]]:
    """Refresh probe_result.json from already-submitted row logs without resubmitting."""

    def collect_row(row: ProbeRow) -> dict[str, Any]:
        row_root = _row_root(output_root, row)
        row_root.mkdir(parents=True, exist_ok=True)
        metrics = _summarize(row, row_root)
        return _write_result(row, row_root, exit_code=0, metrics=metrics)

    if parallelism <= 1:
        return [collect_row(row) for row in rows]

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, parallelism)) as pool:
        futures = [pool.submit(collect_row, row) for row in rows]
        for future in as_completed(futures):
            results.append(future.result())
    return results


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    if not fieldnames:
        fieldnames = ["run_id"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(output_root: Path) -> None:
    rows = _collect_results(output_root)
    aggregate_root = output_root / "analysis"
    _write_csv(aggregate_root / "all_probe_results.csv", rows)
    one_gpu = [row for row in rows if int(row.get("num_gpus", 0) or 0) == 1]
    _write_csv(aggregate_root / "model_size_throughput_matrix.csv", one_gpu)
    _write_csv(aggregate_root / "gpu_scaling_matrix.csv", rows)
    estimates = [
        {
            "run_id": row.get("run_id", ""),
            "family": row.get("family", ""),
            "variant_label": row.get("variant_label", ""),
            "scale_label": row.get("scale_label", ""),
            "num_gpus": row.get("num_gpus", ""),
            "median_tokens_per_second": row.get("median_tokens_per_second", ""),
            "estimated_12b_gpu_hours": row.get("estimated_12b_gpu_hours", ""),
            "estimated_100b_gpu_hours": row.get("estimated_100b_gpu_hours", ""),
            "status": row.get("status", ""),
        }
        for row in rows
    ]
    _write_csv(aggregate_root / "training_time_estimates.csv", estimates)
    _write_promotion_report(aggregate_root / "promotion_report.md", rows)
    _write_charts(aggregate_root, rows)



def _report_gate(rows: list[dict[str, Any]]) -> str:
    for row in rows:
        gate = row.get("mfu_gate_pct", "")
        accelerator = row.get("accelerator_label", "")
        peak = row.get("peak_tflops_per_gpu", "")
        if gate and accelerator:
            suffix = f" peak ({peak} TFLOP/s/GPU)" if peak else " peak"
            return f"{gate}% of {accelerator}{suffix}"
    return "30.0% of A100 BF16 peak"

def _write_promotion_report(path: Path, rows: list[dict[str, Any]]) -> None:
    non_diag_rows = [row for row in rows if "launch_diag" not in str(row.get("stage", ""))]
    ok_rows = [row for row in non_diag_rows if row.get("status") == "ok"]
    ok_rows.sort(key=lambda row: float(row.get("estimated_12b_gpu_hours", "") or 1e30))
    promoted = [
        row
        for row in ok_rows
        if str(row.get("promotion_status", "")) == "promote"
        or float(row.get("mean_mfu_pct_of_peak", "") or 0.0) >= float(row.get("mfu_gate_pct", 30.0) or 30.0)
    ]
    promoted.sort(key=lambda row: float(row.get("mean_mfu_pct_of_peak", "") or 0.0), reverse=True)
    lines = [
        "# Throughput Scaling Promotion Report",
        "",
        f"Generated rows: {len(rows)} (excluding {len(rows) - len(non_diag_rows)} launch_diag)",
        f"Passing rows: {len(ok_rows)}",
        f"MFU promotion gate: {_report_gate(rows)}",
        f"Promoted rows: {len(promoted)}",
        "",
        "## MFU Gate Passes",
        "",
        "| family | scale | GPUs | MFU % | TFLOP/s/GPU | tok/s | est 12B GPU-h |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if promoted:
        for row in promoted[:20]:
            lines.append(
                "| {family} | {scale}{variant} | {gpus} | {mfu} | {tflops} | {tok_s} | {hours} |".format(
                    family=row.get("family", ""),
                    scale=row.get("scale_label", ""),
                    variant=f" ({row.get('variant_label')})" if row.get("variant_label") else "",
                    gpus=row.get("num_gpus", ""),
                    mfu=row.get("mean_mfu_pct_of_peak", ""),
                    tflops=row.get("mean_model_tflops_per_gpu", ""),
                    tok_s=row.get("median_tokens_per_second", ""),
                    hours=row.get("estimated_12b_gpu_hours", ""),
                )
            )
    else:
        lines.append("| none |  |  |  |  |  |  |")
    lines.extend([
        "",
        "## Fastest 12B Estimates",
        "",
        "| family | scale | variant | GPUs | tok/s | est 12B GPU-h | status |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ])
    for row in ok_rows[:20]:
        lines.append(
            "| {family} | {scale} | {variant} | {gpus} | {tok_s} | {hours} | {status} |".format(
                family=row.get("family", ""),
                scale=row.get("scale_label", ""),
                variant=row.get("variant_label", ""),
                gpus=row.get("num_gpus", ""),
                tok_s=row.get("median_tokens_per_second", ""),
                hours=row.get("estimated_12b_gpu_hours", ""),
                status=row.get("status", ""),
            )
        )
    lines.extend(["", "## Family Status", ""])
    lines.extend([
        "| family | status | best scale | variant | GPUs | MFU % | blocker | next action |",
        "| --- | --- | --- | --- | ---: | ---: | --- | --- |",
    ])
    for family in sorted({str(row.get("family", "")) for row in rows if str(row.get("family", "")).strip()}):
        fam_rows = [row for row in rows if row.get("family") == family]
        fam_ok = [row for row in fam_rows if row.get("status") == "ok"]
        best = max(fam_ok, key=lambda row: float(row.get("mean_mfu_pct_of_peak", "") or 0.0), default={})
        best_mfu = float(best.get("mean_mfu_pct_of_peak", "") or 0.0) if best else 0.0
        blockers: dict[str, int] = {}
        for row in fam_rows:
            status = str(row.get("status", ""))
            if status != "ok":
                blockers[status] = blockers.get(status, 0) + 1
        blocker = max(blockers, key=blockers.get) if blockers else ""
        gate = float(best.get("mfu_gate_pct", 30.0) or 30.0) if best else 30.0
        if best_mfu >= gate:
            status = "promote"
            action = "real-data confirmation"
        elif best_mfu >= 25.0:
            status = "tune"
            action = "focused MFU sweep"
        elif fam_ok:
            status = "diagnostic"
            action = "keep small-scale only"
        else:
            status = "blocked"
            action = "fix blocker before tuning"
        lines.append(
            "| {family} | {status} | {scale} | {variant} | {gpus} | {mfu} | {blocker} | {action} |".format(
                family=family,
                status=status,
                scale=best.get("scale_label", ""),
                variant=best.get("variant_label", ""),
                gpus=best.get("num_gpus", ""),
                mfu=best.get("mean_mfu_pct_of_peak", ""),
                blocker=blocker,
                action=action,
            )
        )
    failures: dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", ""))
        if status != "ok":
            failures[status] = failures.get(status, 0) + 1
    lines.extend(["", "## Failure Counts", ""])
    if failures:
        for status, count in sorted(failures.items()):
            lines.append(f"- `{status}`: {count}")
    else:
        lines.append("- none")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_charts(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        (output_dir / "chart_warning.txt").write_text(
            "matplotlib is not available; CSV and Markdown outputs were still generated.\n",
            encoding="utf-8",
        )
        return
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    if not ok_rows:
        return

    def _float(row: dict[str, Any], key: str) -> float:
        try:
            return float(row.get(key, "") or 0.0)
        except ValueError:
            return 0.0

    one_gpu = [row for row in ok_rows if int(row.get("num_gpus", 0) or 0) == 1]
    if one_gpu:
        plt.figure(figsize=(10, 6))
        for family in sorted({str(row.get("family", "")) for row in one_gpu}):
            fam_rows = [row for row in one_gpu if row.get("family") == family]
            fam_rows.sort(key=lambda row: _float(row, "estimated_active_params"))
            plt.plot(
                [_float(row, "estimated_active_params") / 1e9 for row in fam_rows],
                [_float(row, "median_tokens_per_second") for row in fam_rows],
                marker="o",
                label=family,
            )
        plt.xlabel("Estimated active parameters (B)")
        plt.ylabel("Median tokens/s")
        plt.legend(fontsize="small")
        plt.tight_layout()
        plt.savefig(output_dir / "throughput_by_model_size.png", dpi=160)
        plt.close()

        plt.figure(figsize=(10, 6))
        for family in sorted({str(row.get("family", "")) for row in one_gpu}):
            fam_rows = [row for row in one_gpu if row.get("family") == family]
            fam_rows.sort(key=lambda row: _float(row, "estimated_total_params"))
            plt.plot(
                [_float(row, "estimated_total_params") / 1e9 for row in fam_rows],
                [_float(row, "max_allocated_gb") for row in fam_rows],
                marker="o",
                label=family,
            )
        plt.xlabel("Estimated total parameters (B)")
        plt.ylabel("Max allocated GB")
        plt.legend(fontsize="small")
        plt.tight_layout()
        plt.savefig(output_dir / "memory_by_model_size.png", dpi=160)
        plt.close()

    baselines = {
        (row.get("family"), row.get("scale_label")): _float(row, "median_tokens_per_second")
        for row in ok_rows
        if int(row.get("num_gpus", 0) or 0) == 1 and _float(row, "median_tokens_per_second") > 0
    }
    scaling_rows = [
        row
        for row in ok_rows
        if (row.get("family"), row.get("scale_label")) in baselines
        and int(row.get("num_gpus", 0) or 0) > 0
    ]
    if scaling_rows:
        plt.figure(figsize=(10, 6))
        for family in sorted({str(row.get("family", "")) for row in scaling_rows}):
            fam_rows = [row for row in scaling_rows if row.get("family") == family]
            fam_rows.sort(key=lambda row: int(row.get("num_gpus", 0) or 0))
            xs = [int(row.get("num_gpus", 0) or 0) for row in fam_rows]
            ys = []
            for row in fam_rows:
                base = baselines[(row.get("family"), row.get("scale_label"))]
                ys.append((_float(row, "median_tokens_per_second") / base) / max(1, int(row.get("num_gpus", 1))))
            plt.plot(xs, ys, marker="o", label=family)
        plt.xlabel("GPUs")
        plt.ylabel("Strong-scaling efficiency")
        plt.legend(fontsize="small")
        plt.tight_layout()
        plt.savefig(output_dir / "gpu_scaling_efficiency.png", dpi=160)
        plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline"))
    parser.add_argument("--base-profile", required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--max-gpus", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--parallelism", type=int, default=1)
    parser.add_argument("--families", default="", help="Comma-separated architecture families to include.")
    parser.add_argument("--scales", default="", help="Comma-separated scale labels to include.")
    parser.add_argument("--gpus", default="", help="Comma-separated GPU counts to include.")
    parser.add_argument("--variants", default="", help="Comma-separated variant labels to include.")
    parser.add_argument(
        "--rerun-status",
        action="append",
        default=[],
        help="Rerun existing rows whose probe_result.json status matches this value. May be comma-separated or repeated.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--collect-existing",
        action="store_true",
        help="Refresh probe_result.json/CSV summaries from existing row logs without launching pipeline.run.",
    )
    parser.add_argument(
        "--submit-chain",
        action="store_true",
        help="Submit row train jobs via pipeline.run --submit-chain and do not wait for completion.",
    )
    parser.add_argument("--stop-on-failure", action="store_true")
    args = parser.parse_args()

    output_root = args.output_root if args.output_root.is_absolute() else REPO_ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    if args.stage == "aggregate":
        _aggregate(output_root)
        print(f"[OK] analysis={output_root / 'analysis'}")
        return 0

    matrix_path = args.matrix if args.matrix.is_absolute() else REPO_ROOT / args.matrix
    config_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    matrix = _load_yaml(matrix_path)
    _validate_matrix_artifacts(matrix, args.stage)
    rows = _build_rows(matrix, args.stage, max_gpus=max(1, int(args.max_gpus)))

    def _csv_filter(raw: str) -> set[str]:
        return {item.strip() for item in str(raw).split(",") if item.strip()}

    families = _csv_filter(args.families)
    scales = _csv_filter(args.scales)
    variants = _csv_filter(args.variants)
    gpu_filter = {int(item) for item in _csv_filter(args.gpus)}
    if families:
        rows = [row for row in rows if row.family in families]
    if scales:
        rows = [row for row in rows if row.scale_label in scales]
    if gpu_filter:
        rows = [row for row in rows if row.num_gpus in gpu_filter]
    if variants:
        rows = [row for row in rows if row.variant_label in variants]
    if args.limit > 0:
        rows = rows[: args.limit]
    manifest_path = output_root / f"{args.stage}_planned_rows.csv"
    _write_csv(manifest_path, [as_metadata_row(row.family, row.scale_label) | row.__dict__ for row in rows])
    print(f"[PLAN] rows={len(rows)} manifest={manifest_path}")

    if args.collect_existing:
        results = _collect_existing_rows(output_root, rows, parallelism=max(1, int(args.parallelism)))
        for result in sorted(results, key=lambda item: str(item.get("run_id", ""))):
            print(
                f"[COLLECT] {result.get('run_id', '')} "
                f"status={result.get('status', '')} "
                f"mfu={result.get('mean_mfu_pct_of_peak', '')}"
            )
        _aggregate(output_root)
        print(f"[OK] analysis={output_root / 'analysis'}")
        return 0

    rerun_statuses = {
        status.strip()
        for raw in args.rerun_status
        for status in str(raw).split(",")
        if status.strip()
    }

    def run_row(row: ProbeRow) -> tuple[ProbeRow, dict[str, Any]]:
        config_out, profile_name, row_root = _materialize_config(
            config_path=config_path,
            base_profile_name=args.base_profile,
            output_root=output_root,
            matrix=matrix,
            row=row,
        )
        existing = row_root / "probe_result.json"
        if existing.exists() and not args.force:
            existing_result = json.loads(existing.read_text(encoding="utf-8"))
            if str(existing_result.get("status", "")) not in rerun_statuses:
                return row, existing_result
        print(f"[RUN] stage={row.stage} run={row.run_id} gpus={row.num_gpus} config={config_out}")
        exit_code = _run_pipeline(
            config_path=config_out,
            profile_name=profile_name,
            row=row,
            row_root=row_root,
            dry_run=args.dry_run,
            force=args.force,
            submit_chain=args.submit_chain,
        )
        metrics = _summarize(row, row_root) if not args.dry_run else {}
        result = _write_result(row, row_root, exit_code, metrics)
        return row, result

    parallelism = max(1, int(args.parallelism))
    if parallelism == 1:
        for row in rows:
            row, result = run_row(row)
            print(f"[RESULT] {row.run_id} status={result['status']} exit={result.get('exit_code', '')}")
            _aggregate(output_root)
            if int(result.get("exit_code", 0) or 0) != 0 and args.stop_on_failure:
                return int(result.get("exit_code", 1) or 1)
    else:
        with ThreadPoolExecutor(max_workers=parallelism) as pool:
            futures = [pool.submit(run_row, row) for row in rows]
            for future in as_completed(futures):
                row, result = future.result()
                print(f"[RESULT] {row.run_id} status={result['status']} exit={result.get('exit_code', '')}")
                _aggregate(output_root)
                if int(result.get("exit_code", 0) or 0) != 0 and args.stop_on_failure:
                    return int(result.get("exit_code", 1) or 1)
    _aggregate(output_root)
    print(f"[OK] analysis={output_root / 'analysis'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
