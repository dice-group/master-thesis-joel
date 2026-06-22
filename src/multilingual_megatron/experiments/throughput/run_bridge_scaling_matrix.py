#!/usr/bin/env python3
"""Run sparse Bridge architecture scaling probes from a matrix config."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from multilingual_megatron.repo import find_repo_root

REPO_ROOT = find_repo_root(Path(__file__))
SRC_ROOT = REPO_ROOT / "src"
for _path in (str(SRC_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from multilingual_megatron.pipeline.runtime import _deep_merge, _load_pipeline_config, _resolve_profile
from multilingual_megatron.pipeline.backends.megatron_bridge.scaling_registry import (
    ARCHITECTURE_FAMILIES,
    SCALE_SPECS,
    as_metadata_row,
    recipe_name,
    run_id as scaling_run_id,
)


def _pipeline_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{SRC_ROOT}:{REPO_ROOT}:{env.get('PYTHONPATH', '')}"
    return env


FAILURE_PATTERNS = [
    ("cuda_launch", re.compile(r"Megatron requires CUDA|cuda_available[\"']?\s*:\s*false|cuda_device_count[\"']?\s*:\s*0|Driver/library version mismatch", re.IGNORECASE)),
    ("cuda_runtime_mismatch", re.compile(r"bad_cuda13_runtime|libcudart\.so\.13|CUDA/13[^\\n]*libcudart|libcudart[^\\n]*CUDA/13", re.IGNORECASE)),
    ("invalid_parallelism", re.compile(r"num_moe_experts.*must be divisible|expert.*parallel.*size.*not.*divide|experts.*not divisible by.*ranks|expert_model_parallel_size.*invalid|virtual_pipeline_model_parallel_size must be specified", re.IGNORECASE)),
    ("triton_cache", re.compile(r"FileNotFoundError.*(?:\.triton/cache|triton_cache)|_permute_kernel\.json|TRITON_CACHE_DIR", re.IGNORECASE)),
    ("nccl", re.compile(r"NCCL error|NCCL WARN|DistBackendError|NCCL_ERROR|ncclInternalError|ncclInvalidArgument", re.IGNORECASE)),
    ("oom", re.compile(r"out of memory|OUT_OF_MEMORY|torch\.OutOfMemoryError", re.IGNORECASE)),
    ("deepep_nvshmem_disabled", re.compile(r"NVSHMEM is disable during compilation|NVSHMEM is disabled during compilation", re.IGNORECASE)),
    ("deepep_unsupported_ep_ranks", re.compile(r"Unsupported number of EP ranks", re.IGNORECASE)),
    ("missing_kernel", re.compile(r"No module named 'scaled_masked_softmax_cuda'|missing.*kernel|DeepEP is not installed", re.IGNORECASE)),
    ("attention_backend", re.compile(r"No dot product attention backend is available", re.IGNORECASE)),
    ("config_error", re.compile(r"ConfigAttributeError|ValidationError|ValueError|KeyError", re.IGNORECASE)),
    ("timeout", re.compile(r"TIMEOUT|DUE TO TIME LIMIT", re.IGNORECASE)),
]
SLURM_END_RE = re.compile(r"\[SLURM_END\].*?exit_code=(?P<exit>\d+)")


@dataclass(frozen=True)
class ProbeRow:
    stage: str
    family: str
    scale_label: str
    variant_label: str
    num_experts: int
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
    warmup_iters: int
    log_interval: int
    eval_interval: int
    eval_iters: int
    seq_length: int
    token_budget_tokens: int
    save_interval: int
    time_limit: str
    run_id: str
    tokenizer_id: str
    extra_overrides: tuple[str, ...]
    extra_env: tuple[tuple[str, str | None], ...]
    extra_sbatch_flags: tuple[str, ...]
    preflight_cuda: bool
    srun_args: tuple[str, ...]
    nsys_profile: bool
    nsys_bin: str
    nsys_output_dir: str
    nsys_trace: tuple[str, ...]
    nsys_capture_range: str
    nsys_capture_range_end: str
    nsys_extra_args: tuple[str, ...]
    training_calibration: dict[str, Any] | None = None
    batch_autotune_group: str = ""
    batch_autotune_kind: str = ""
    batch_autotune_target_mfu_pct: float = 0.0
    batch_autotune_promotion_mfu_pct: float = 0.0
    batch_autotune_max_reserved_gb: float = 0.0
    batch_autotune_throughput_tolerance_pct: float = 0.0
    pipeline_start_at: str = "train"
    pipeline_stop_after: str = "train"


@dataclass(frozen=True)
class PromotionPlan:
    source_row: ProbeRow
    row: ProbeRow
    selection: dict[str, Any]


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
    if num_gpus % attn_model_size != 0:
        raise SystemExit(
            f"Invalid parallelism for {num_gpus} GPUs: "
            f"tp*pp*cp={attn_model_size} does not divide world size"
        )
    expert_model_size = max(1, parallel["etp"] * parallel["ep"] * parallel["pp"])
    if num_gpus % expert_model_size != 0:
        raise SystemExit(
            f"Invalid expert parallelism for {num_gpus} GPUs: "
            f"etp*ep*pp={expert_model_size} does not divide world size"
        )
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


def _scale_cfg_value(cfg: dict[str, Any], key: str, scale_label: str, default: Any = None) -> Any:
    by_scale = cfg.get(f"{key}_by_scale", {})
    if isinstance(by_scale, dict) and scale_label in by_scale:
        return by_scale[scale_label]
    return cfg.get(key, default)


def _first_scale_cfg_value(
    *,
    key: str,
    scale_label: str,
    sources: tuple[dict[str, Any], ...],
    default: Any = None,
) -> Any:
    for cfg in sources:
        value = _scale_cfg_value(cfg, key, scale_label, None)
        if value is not None:
            return value
    return default


def _positive_int_value(value: Any, default: int = 0) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _steps_for_tokens(tokens: int, *, global_batch_size: int, seq_length: int) -> int:
    if tokens <= 0:
        return 0
    tokens_per_step = max(1, int(global_batch_size) * int(seq_length))
    return max(1, (int(tokens) + tokens_per_step - 1) // tokens_per_step)


def _doubling_candidates(start: int, maximum: int) -> list[int]:
    values: list[int] = []
    current = max(1, int(start))
    maximum = max(current, int(maximum))
    while current <= maximum:
        values.append(current)
        current *= 2
    return values


def _batch_autotune_variants(
    *,
    defaults: dict[str, Any],
    stage_cfg: dict[str, Any],
    variant: dict[str, Any],
    family: str,
    scale_label: str,
) -> list[dict[str, Any]]:
    cfg = stage_cfg.get("batch_autotune", {})
    if not isinstance(cfg, dict) or not bool(cfg.get("enabled", False)):
        return [variant]

    base_label = _variant_label(variant) or f"{family}_{scale_label}"
    base_gbs = int(variant.get("global_batch_size", stage_cfg.get("global_batch_size", defaults.get("global_batch_size", 32))))
    base_mbs = int(variant.get("micro_batch_size", stage_cfg.get("micro_batch_size", defaults.get("micro_batch_size", 1))))
    target_mfu = float(cfg.get("target_mfu_pct", stage_cfg.get("mfu_gate_pct", defaults.get("mfu_gate_pct", 30.0))))
    promotion_mfu = float(cfg.get("promotion_mfu_pct", max(35.0, target_mfu)))
    max_reserved = float(cfg.get("max_reserved_gb", 0.0) or 0.0)
    throughput_tolerance = float(cfg.get("throughput_tolerance_pct", 2.0))
    group = str(variant.get("batch_autotune_group", base_label)).strip() or base_label

    raw_candidates = variant.get(
        "batch_autotune_micro_batch_sizes",
        variant.get("candidate_micro_batch_sizes"),
    )
    if raw_candidates is None:
        raw_candidates = _scale_cfg_value(cfg, "candidate_micro_batch_sizes", scale_label)
    raw_candidates_configured = raw_candidates is not None
    if raw_candidates is None:
        maximum = int(_scale_cfg_value(cfg, "max_micro_batch_size", scale_label, base_gbs))
        raw_candidates = _doubling_candidates(base_mbs, maximum)
    raw_candidate_values = {int(item) for item in _as_list(raw_candidates) if int(item) > 0}
    candidate_order = str(cfg.get("candidate_order", "ascending")).strip().lower()
    candidates = sorted(raw_candidate_values, reverse=candidate_order in {"descending", "high_to_low", "highest_first"})
    if bool(cfg.get("require_divides_global_batch", True)):
        candidates = [mbs for mbs in candidates if mbs <= base_gbs and base_gbs % mbs == 0]
    if not bool(cfg.get("include_smaller_than_base", False)):
        candidates = [mbs for mbs in candidates if mbs >= base_mbs]

    expanded: list[dict[str, Any]] = []
    raw_pairs = _scale_cfg_value(cfg, "candidate_batch_pairs", scale_label, [])
    pair_rows: list[tuple[int, int]] = []
    for raw_pair in _as_list(raw_pairs):
        if isinstance(raw_pair, dict):
            gbs = int(raw_pair.get("global_batch_size", raw_pair.get("gbs", 0)) or 0)
            mbs = int(raw_pair.get("micro_batch_size", raw_pair.get("mbs", 0)) or 0)
        else:
            values = _as_list(raw_pair)
            if len(values) < 2:
                continue
            gbs = int(values[0])
            mbs = int(values[1])
        if gbs > 0 and mbs > 0:
            pair_rows.append((gbs, mbs))
    if pair_rows:
        pair_rows = sorted(set(pair_rows), key=lambda item: (item[1], item[0]), reverse=candidate_order in {"descending", "high_to_low", "highest_first"})
        for gbs, mbs in pair_rows:
            if bool(cfg.get("require_divides_global_batch", True)) and (mbs > gbs or gbs % mbs != 0):
                continue
            if not bool(cfg.get("include_smaller_than_base", False)) and mbs < base_mbs:
                continue
            row = dict(variant)
            row["global_batch_size"] = gbs
            row["micro_batch_size"] = mbs
            row["label"] = f"{base_label}_gbs{gbs}_mbs{mbs}_batch"
            row["_batch_autotune_group"] = group
            row["_batch_autotune_kind"] = "fixed_pairs"
            row["_batch_autotune_target_mfu_pct"] = target_mfu
            row["_batch_autotune_promotion_mfu_pct"] = promotion_mfu
            row["_batch_autotune_max_reserved_gb"] = max_reserved
            row["_batch_autotune_throughput_tolerance_pct"] = throughput_tolerance
            expanded.append(row)
        if not raw_candidates_configured:
            candidates = []

    for mbs in candidates:
        row = dict(variant)
        row["global_batch_size"] = base_gbs
        row["micro_batch_size"] = mbs
        row["label"] = f"{base_label}_gbs{base_gbs}_mbs{mbs}_batch"
        row["_batch_autotune_group"] = group
        row["_batch_autotune_kind"] = "fixed_gbs"
        row["_batch_autotune_target_mfu_pct"] = target_mfu
        row["_batch_autotune_promotion_mfu_pct"] = promotion_mfu
        row["_batch_autotune_max_reserved_gb"] = max_reserved
        row["_batch_autotune_throughput_tolerance_pct"] = throughput_tolerance
        expanded.append(row)

    ceiling_cfg = cfg.get("hardware_ceiling", {})
    if isinstance(ceiling_cfg, dict) and bool(ceiling_cfg.get("enabled", False)):
        raw_gbs_values = _scale_cfg_value(ceiling_cfg, "global_batch_sizes", scale_label, [])
        max_ceiling_mbs = int(_scale_cfg_value(ceiling_cfg, "max_micro_batch_size", scale_label, base_gbs))
        for gbs in sorted({int(item) for item in _as_list(raw_gbs_values) if int(item) > 0}):
            mbs = gbs if bool(ceiling_cfg.get("micro_batch_equals_global_batch", True)) else min(gbs, max_ceiling_mbs)
            if mbs > max_ceiling_mbs:
                continue
            row = dict(variant)
            row["global_batch_size"] = gbs
            row["micro_batch_size"] = mbs
            row["label"] = f"{base_label}_gbs{gbs}_mbs{mbs}_ceiling"
            row["_batch_autotune_group"] = group
            row["_batch_autotune_kind"] = "hardware_ceiling"
            row["_batch_autotune_target_mfu_pct"] = target_mfu
            row["_batch_autotune_promotion_mfu_pct"] = promotion_mfu
            row["_batch_autotune_max_reserved_gb"] = max_reserved
            row["_batch_autotune_throughput_tolerance_pct"] = throughput_tolerance
            expanded.append(row)

    return expanded or [variant]


def _override_value(overrides: list[Any], key: str) -> str | None:
    prefix = f"{key}="
    for item in reversed(overrides):
        raw = str(item).strip()
        if raw.startswith(prefix):
            return raw.removeprefix(prefix).strip().strip("\"'")
    return None


def _metadata_num_experts(metadata: dict[str, Any]) -> int:
    if "moe" not in str(metadata.get("family", "")):
        return 0
    return int(
        metadata.get("qwen_moe_experts", 0)
        or metadata.get("generic_moe_experts", 0)
        or metadata.get("mla_experts", 0)
        or metadata.get("thesis_num_experts", 0)
        or metadata.get("thesis_default_experts", 0)
    )


def _effective_num_experts(metadata: dict[str, Any], overrides: list[Any]) -> int:
    if str(metadata.get("family", "")) == "thesis_dense":
        return 1
    raw = _override_value(overrides, "model.num_moe_experts")
    if raw:
        try:
            return int(raw)
        except ValueError:
            raise SystemExit(f"model.num_moe_experts override must be an integer, got {raw!r}") from None
    return _metadata_num_experts(metadata)


def _positive_int_override(overrides: list[Any], key: str) -> int | None:
    raw = _override_value(overrides, key)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise SystemExit(f"{key} override must be a positive integer, got {raw!r}") from None
    if value < 1:
        raise SystemExit(f"{key} override must be a positive integer, got {raw!r}")
    return value


def _metadata_with_row_experts(metadata: dict[str, Any], num_experts: int) -> dict[str, Any]:
    row = dict(metadata)
    if row.get("family") == "thesis_switch_moe" and num_experts > 0:
        hidden = int(row["hidden_size"])
        layers = int(row["num_layers"])
        vocab_size = int(row.get("vocab_size", 64_000))
        embedding = vocab_size * hidden
        row["thesis_num_experts"] = num_experts
        row["estimated_active_params"] = 2 * embedding + 13 * layers * hidden * hidden
        row["estimated_total_params"] = 2 * embedding + (4 + 9 * num_experts) * layers * hidden * hidden
    return row


def _family_scoped_overrides(cfg: dict[str, Any], family: str) -> list[Any]:
    items = list(_as_list(cfg.get("overrides", [])))
    by_family = cfg.get("overrides_by_family", {})
    if isinstance(by_family, dict):
        items.extend(_as_list(by_family.get(family, [])))
    return items


def _render_templates(value: Any, *, row_root: Path, row: ProbeRow) -> Any:
    if isinstance(value, str):
        return (
            value.replace("{row_root}", str(row_root))
            .replace("{run_id}", row.run_id)
            .replace("{stage}", row.stage)
            .replace("{family}", row.family)
            .replace("{scale_label}", row.scale_label)
            .replace("{variant_label}", row.variant_label)
        )
    if isinstance(value, list):
        return [_render_templates(item, row_root=row_root, row=row) for item in value]
    if isinstance(value, dict):
        return {str(key): _render_templates(item, row_root=row_root, row=row) for key, item in value.items()}
    return value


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
    default_max_gpus_per_node = int(stage_cfg.get("max_gpus_per_node", defaults.get("max_gpus_per_node", 8)))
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
                for base_variant in _variant_configs(stage_cfg):
                    if not _matches_filter(base_variant, "family", family):
                        continue
                    if not _matches_filter(base_variant, "scale", scale_label):
                        continue
                    if not _matches_filter(base_variant, "gpus", num_gpus):
                        continue
                    for variant in _batch_autotune_variants(
                        defaults=defaults,
                        stage_cfg=stage_cfg,
                        variant=base_variant,
                        family=family,
                        scale_label=scale_label,
                    ):
                        label = _variant_label(variant)
                        variant_max_gpus_per_node = int(variant.get("max_gpus_per_node", default_max_gpus_per_node))
                        num_nodes, gpus_per_node, nproc_per_node = _gpu_layout(num_gpus, variant_max_gpus_per_node)
                        parallel = _parallelism(matrix, family, scale_label, num_gpus)
                        variant_parallel = variant.get("parallelism")
                        if isinstance(variant_parallel, dict):
                            parallel.update({str(k): int(v) for k, v in variant_parallel.items()})
                            parallel = _finalize_parallelism(parallel, num_gpus=num_gpus)
                        metadata = as_metadata_row(family, scale_label)
                        expert_overrides: list[Any] = []
                        for source in (
                            _family_scoped_overrides(defaults, family),
                            _family_scoped_overrides(stage_cfg, family),
                            _family_scoped_overrides(variant, family),
                        ):
                            expert_overrides.extend(_as_list(source))
                        num_experts = _effective_num_experts(metadata, expert_overrides)
                        if (
                            num_experts > 0
                            and parallel["ep"] > 1
                            and num_experts % parallel["ep"] != 0
                        ):
                            raise SystemExit(
                                f"Invalid expert parallelism for {family} {scale_label} on {num_gpus} GPUs: "
                                f"num_experts={num_experts} is not divisible by ep={parallel['ep']}"
                            )
                        distopt_instances = _positive_int_override(expert_overrides, "ddp.num_distributed_optimizer_instances")
                        if distopt_instances and parallel["edp"] % distopt_instances != 0:
                            raise SystemExit(
                                f"Invalid distributed optimizer instances for {family} {scale_label} on {num_gpus} GPUs: "
                                f"expert_data_parallel_size={parallel['edp']} is not divisible by "
                                f"ddp.num_distributed_optimizer_instances={distopt_instances}"
                            )
                        train_iters = int(variant.get("train_iters", stage_cfg.get("train_iters", defaults.get("train_iters", 50))))
                        warmup_iters = int(variant.get("warmup_iters", stage_cfg.get("warmup_iters", defaults.get("warmup_iters", 10))))
                        log_interval = int(variant.get("log_interval", stage_cfg.get("log_interval", defaults.get("log_interval", 5))))
                        eval_interval = int(variant.get("eval_interval", stage_cfg.get("eval_interval", train_iters)))
                        eval_iters = int(variant.get("eval_iters", stage_cfg.get("eval_iters", 0)))
                        seq_length = int(variant.get("seq_length", stage_cfg.get("seq_length", defaults.get("seq_length", 4096))))
                        global_batch_size = int(variant.get("global_batch_size", stage_cfg.get("global_batch_size", defaults.get("global_batch_size", 32))))
                        micro_batch_size = max(
                            1,
                            int(
                                variant.get(
                                    "micro_batch_size",
                                    stage_cfg.get(
                                        "micro_batch_size",
                                        _micro_batch(matrix, family, scale_label, num_gpus, stage_cfg),
                                    ),
                                )
                            ),
                        )
                        token_budget_tokens = _positive_int_value(
                            _first_scale_cfg_value(
                                key="token_budget_tokens",
                                scale_label=scale_label,
                                sources=(variant, stage_cfg, defaults),
                            )
                        )
                        if token_budget_tokens > 0:
                            train_iters = _steps_for_tokens(
                                token_budget_tokens,
                                global_batch_size=global_batch_size,
                                seq_length=seq_length,
                            )
                            if "eval_interval" not in variant and "eval_interval" not in stage_cfg:
                                eval_interval = train_iters
                        save_interval = _positive_int_value(
                            _first_scale_cfg_value(
                                key="save_interval",
                                scale_label=scale_label,
                                sources=(variant, stage_cfg, defaults),
                            )
                        )
                        save_interval_tokens = _positive_int_value(
                            _first_scale_cfg_value(
                                key="save_interval_tokens",
                                scale_label=scale_label,
                                sources=(variant, stage_cfg, defaults),
                            )
                        )
                        if save_interval <= 0 and save_interval_tokens > 0:
                            save_interval = _steps_for_tokens(
                                save_interval_tokens,
                                global_batch_size=global_batch_size,
                                seq_length=seq_length,
                            )
                        microbatch_divisor = micro_batch_size * parallel["dp"]
                        if global_batch_size % microbatch_divisor != 0:
                            if str(variant.get("_batch_autotune_group", "")).strip():
                                continue
                            raise SystemExit(
                                f"Invalid batch shape for {family} {scale_label} on {num_gpus} GPUs: "
                                f"global_batch_size={global_batch_size} must be divisible by "
                                f"micro_batch_size*data_parallel={micro_batch_size}*{parallel['dp']}"
                            )
                        row_run_id = scaling_run_id(family, scale_label, num_gpus)
                        if label:
                            row_run_id = f"{row_run_id}_{label}"
                        tokenizer_by_family: dict[str, Any] = {}
                        for source in (matrix.get("tokenizer_id_by_family", {}), stage_cfg.get("tokenizer_id_by_family", {})):
                            if isinstance(source, dict):
                                tokenizer_by_family.update(source)
                        tokenizer_id = str(
                            variant.get(
                                "tokenizer_id",
                                tokenizer_by_family.get(family, ARCHITECTURE_FAMILIES[family]["tokenizer_id"]),
                            )
                        ).strip()
                        launch_cfg = {}
                        for source in (defaults.get("launch", {}), stage_cfg.get("launch", {}), variant.get("launch", {})):
                            if isinstance(source, dict):
                                launch_cfg.update(source)
                        pipeline_start_at = str(
                            variant.get("pipeline_start_at", stage_cfg.get("pipeline_start_at", defaults.get("pipeline_start_at", "train")))
                        ).strip() or "train"
                        pipeline_stop_after = str(
                            variant.get("pipeline_stop_after", stage_cfg.get("pipeline_stop_after", defaults.get("pipeline_stop_after", "train")))
                        ).strip() or "train"
                        env_items: dict[str, str | None] = {}
                        for source in (variant.get("env", {}),):
                            if isinstance(source, dict):
                                env_items.update({str(k): None if v is None else str(v) for k, v in source.items()})
                        variant_calibration = variant.get("training_calibration", {})
                        if variant_calibration and not isinstance(variant_calibration, dict):
                            raise SystemExit(f"Variant training_calibration must be a mapping: {stage}/{label}")
                        extra_sbatch_flags: list[str] = []
                        for source in (
                            defaults.get("extra_sbatch_flags", []),
                            stage_cfg.get("extra_sbatch_flags", []),
                            variant.get("extra_sbatch_flags", []),
                        ):
                            extra_sbatch_flags.extend(str(item) for item in _as_list(source) if str(item).strip())
                        rows.append(
                            ProbeRow(
                                stage=stage,
                                family=family,
                                scale_label=scale_label,
                                variant_label=label,
                                num_experts=num_experts,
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
                                micro_batch_size=micro_batch_size,
                                train_iters=train_iters,
                                warmup_iters=warmup_iters,
                                log_interval=log_interval,
                                eval_interval=eval_interval,
                                eval_iters=eval_iters,
                                seq_length=seq_length,
                                token_budget_tokens=token_budget_tokens,
                                save_interval=save_interval,
                                time_limit=str(variant.get("time", stage_cfg.get("time", defaults.get("time", "01:00:00")))),
                                run_id=row_run_id,
                                tokenizer_id=tokenizer_id,
                                extra_overrides=tuple(
                                    str(item)
                                    for item in _family_scoped_overrides(variant, family)
                                    if str(item).strip()
                                ),
                                extra_env=tuple(env_items.items()),
                                extra_sbatch_flags=tuple(extra_sbatch_flags),
                                preflight_cuda=bool(launch_cfg.get("preflight_cuda", False)),
                                srun_args=tuple(str(item) for item in launch_cfg.get("srun_args", []) if str(item).strip()),
                                nsys_profile=bool(launch_cfg.get("nsys_profile", False)),
                                nsys_bin=str(launch_cfg.get("nsys_bin", "")).strip(),
                                nsys_output_dir=str(launch_cfg.get("nsys_output_dir", "")).strip(),
                                nsys_trace=tuple(str(item) for item in _as_list(launch_cfg.get("nsys_trace", [])) if str(item).strip()),
                                nsys_capture_range=str(launch_cfg.get("nsys_capture_range", "")).strip(),
                                nsys_capture_range_end=str(launch_cfg.get("nsys_capture_range_end", "")).strip(),
                                nsys_extra_args=tuple(str(item) for item in _as_list(launch_cfg.get("nsys_extra_args", [])) if str(item).strip()),
                                training_calibration=_deep_merge({}, variant_calibration) if isinstance(variant_calibration, dict) else {},
                                batch_autotune_group=str(variant.get("_batch_autotune_group", "")).strip(),
                                batch_autotune_kind=str(variant.get("_batch_autotune_kind", "")).strip(),
                                batch_autotune_target_mfu_pct=float(variant.get("_batch_autotune_target_mfu_pct", 0.0) or 0.0),
                                batch_autotune_promotion_mfu_pct=float(variant.get("_batch_autotune_promotion_mfu_pct", 0.0) or 0.0),
                                batch_autotune_max_reserved_gb=float(variant.get("_batch_autotune_max_reserved_gb", 0.0) or 0.0),
                                batch_autotune_throughput_tolerance_pct=float(variant.get("_batch_autotune_throughput_tolerance_pct", 0.0) or 0.0),
                                pipeline_start_at=pipeline_start_at,
                                pipeline_stop_after=pipeline_stop_after,
                            )
                        )
    if bool(stage_cfg.get("variant_ordered", False)) and not bool(stage_cfg.get("batch_autotune", {}).get("enabled", False)):
        variant_order = {
            _variant_label(variant): index
            for index, variant in enumerate(_variant_configs(stage_cfg))
        }
        rows.sort(key=lambda row: variant_order.get(row.variant_label, len(variant_order)))
    return rows


def _stage_output_dir(profile: dict[str, Any], key: str, fallback: str) -> str:
    value = profile.get(key, {})
    if isinstance(value, dict) and str(value.get("output_dir", "")).strip():
        return str(value["output_dir"])
    return fallback


def _external_artifacts(matrix: dict[str, Any], stage_cfg: dict[str, Any] | None = None) -> dict[str, str]:
    raw = matrix.get("external_artifacts", {})
    artifacts = {str(key): str(value) for key, value in raw.items() if str(value).strip()} if isinstance(raw, dict) else {}
    if stage_cfg is not None:
        stage_raw = stage_cfg.get("external_artifacts", {})
        if isinstance(stage_raw, dict):
            artifacts.update({str(key): str(value) for key, value in stage_raw.items() if str(value).strip()})
    return artifacts


def _matrix_output_dir(matrix: dict[str, Any], key: str, stage_cfg: dict[str, Any] | None = None) -> str:
    return _external_artifacts(matrix, stage_cfg).get(key, "").strip()


def _base_training_overrides(profile: dict[str, Any]) -> list[str]:
    training = profile.get("training", {})
    overrides = training.get("overrides", []) if isinstance(training, dict) else []
    return [str(item) for item in overrides] if isinstance(overrides, list) else []


def _has_override_key(overrides: list[str], key: str) -> bool:
    prefix = f"{key}="
    return any(str(item).strip().startswith(prefix) for item in overrides)


def _override_key(item: str) -> str:
    return str(item).strip().split("=", 1)[0].strip()


def _filter_overrides_for_family(overrides: list[str], family: str) -> list[str]:
    if family != "thesis_dense":
        return overrides
    blocked_prefixes = (
        "model.moe_",
        "model.expert_",
    )
    blocked_exact = {
        "model.num_moe_experts",
        "model.overlap_moe_expert_parallel_comm",
        "model.delay_wgrad_compute",
    }
    filtered: list[str] = []
    for item in overrides:
        key = _override_key(item)
        if key in blocked_exact or any(key.startswith(prefix) for prefix in blocked_prefixes):
            continue
        filtered.append(item)
    return filtered


def _render_row_template(value: str, *, row_root: Path) -> str:
    return str(value).replace("{row_root}", str(row_root))


def _apply_env_overrides(env: dict[str, str], source: Any, *, row_root: Path | None = None) -> None:
    if not isinstance(source, dict):
        return
    for raw_key, raw_value in source.items():
        key = str(raw_key)
        if raw_value is None:
            env.pop(key, None)
            continue
        value = str(raw_value)
        if row_root is not None:
            value = _render_row_template(value, row_root=row_root)
        if key in {"PYTHON_EXEC", "BRIDGE_TRAIN_PYTHON"}:
            path_value = Path(value)
            if not path_value.is_absolute() and (REPO_ROOT / path_value).exists():
                value = str(REPO_ROOT / path_value)
        env[key] = value


def _matrix_training_calibration_cfg(
    *,
    defaults: dict[str, Any],
    stage_cfg: dict[str, Any],
    row_calibration: dict[str, Any] | None = None,
    scale_label: str,
    peak_tflops_per_gpu: float,
) -> dict[str, Any]:
    calibration: dict[str, Any] = {}
    for source in (
        defaults.get("training_calibration", {}),
        stage_cfg.get("training_calibration", {}),
        row_calibration or {},
    ):
        if isinstance(source, dict):
            calibration = _deep_merge(calibration, source)
    if not calibration:
        return {}
    for key in ("candidate_batch_pairs", "candidate_micro_batch_sizes"):
        by_scale = calibration.pop(f"{key}_by_scale", None)
        if isinstance(by_scale, dict) and scale_label in by_scale:
            calibration[key] = by_scale[scale_label]
    if "peak_tflops_per_gpu" not in calibration and peak_tflops_per_gpu > 0:
        calibration["peak_tflops_per_gpu"] = peak_tflops_per_gpu
    return calibration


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
    extra_flags = [
        flag
        for flag in extra_flags
        if not flag.startswith("--nodes")
        and not flag.startswith("--ntasks")
        and not flag.startswith("--ntasks-per-node")
    ]
    extra_flags.extend(row.extra_sbatch_flags)
    extra_flags.append(f"--nodes={row.num_nodes}")
    extra_flags.append("--ntasks-per-node=1")
    base_gres = str(executor.get("gres", "")).strip()
    executor.update(
        {
            "gres": _gres_with_count(base_gres, row.gpus_per_node),
            "time": row.time_limit,
            "extra_sbatch_flags": extra_flags,
        }
    )
    executor_type = str(executor.get("type", "")).strip().lower()
    visible_devices = str(executor.get("cuda_visible_devices", "")).strip()
    if row.gpus_per_node > 0 and (not visible_devices or executor_type == "local"):
        executor["cuda_visible_devices"] = ",".join(str(idx) for idx in range(row.gpus_per_node))
    return executor


def _row_root(output_root: Path, row: ProbeRow) -> Path:
    row_root = output_root / row.stage / row.family / row.scale_label / f"g{row.num_gpus}"
    if row.variant_label:
        row_root = row_root / row.variant_label
    return row_root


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
    metadata = _metadata_with_row_experts(as_metadata_row(row.family, row.scale_label), row.num_experts)
    family_cfg = ARCHITECTURE_FAMILIES[row.family]
    stage_cfg = _stage_config(matrix, row.stage)
    tokenizer_by_family: dict[str, Any] = {}
    for source in (matrix.get("tokenizer_id_by_family", {}), stage_cfg.get("tokenizer_id_by_family", {})):
        if isinstance(source, dict):
            tokenizer_by_family.update(source)
    tokenizer_id = str(family_cfg["tokenizer_id"])
    tokenizer_id = str(tokenizer_by_family.get(row.family, tokenizer_id))
    tokenizer_id = row.tokenizer_id or tokenizer_id
    runtime_env = {}
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults", {}), dict) else {}
    _apply_env_overrides(runtime_env, defaults.get("env", {}))
    _apply_env_overrides(runtime_env, stage_cfg.get("env", {}))
    _apply_env_overrides(runtime_env, dict(row.extra_env), row_root=row_root)
    runtime_env.setdefault("PROOF_HARDWARE_DIR", str(row_root / "hardware"))
    runtime_env.setdefault("PROOF_RUN_PROFILE_MODE", "nsys" if row.nsys_profile else "none")
    training_python = str(runtime_env.get("BRIDGE_TRAIN_PYTHON") or runtime_env.get("PYTHON_EXEC") or "").strip()
    executor_cfg = _resource_override(base_profile, row)
    conda_env = str(runtime_env.get("CONDA_PREFIX") or runtime_env.get("CONDA_DEFAULT_ENV") or "").strip()
    if conda_env:
        executor_cfg["conda_env"] = conda_env

    training_overrides = _base_training_overrides(base_profile)
    training_overrides.extend(
        _render_row_template(str(item), row_root=row_root)
        for item in _family_scoped_overrides(defaults, row.family)
        if str(item).strip()
    )
    training_overrides.extend(
        _render_row_template(str(item), row_root=row_root)
        for item in _family_scoped_overrides(stage_cfg, row.family)
        if str(item).strip()
    )
    training_overrides.extend(_render_row_template(item, row_root=row_root) for item in row.extra_overrides)
    training_overrides = _filter_overrides_for_family(training_overrides, row.family)
    if row.save_interval > 0:
        train_run_root = row_root / "runs" / row.run_id
        training_overrides.extend(
            [
                f"checkpoint.save={train_run_root / 'checkpoints'}",
                f"checkpoint.save_interval={row.save_interval}",
                # In current MCore, the synchronous torch_dist save path still
                # creates an async request and auto-selects NVRx when the package
                # imports. The A40 env has an incompatible NVRx API, so force the
                # stable MCore async implementation for checkpointed production runs.
                "checkpoint.async_save=true",
                "checkpoint.async_strategy=mcore",
            ]
        )
    if any(item.strip() == "profiling.use_pytorch_profiler=true" for item in training_overrides) and not _has_override_key(
        training_overrides, "logger.tensorboard_dir"
    ):
        training_overrides.append(f"logger.tensorboard_dir={row_root / 'tensorboard'}")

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
    if (
        row.tensor_parallel > 1 or row.expert_parallel > 1
    ) and not _has_override_key(training_overrides, "model.sequence_parallel"):
        parallel_overrides.append("model.sequence_parallel=true")
    training_overrides.extend(parallel_overrides)

    run_cfg = {
        "id": row.run_id,
        "kind": "megatron_bridge",
        "backend": "megatron_bridge",
        "recipe": recipe_name(row.family, row.scale_label),
        "tokenizer_id": tokenizer_id,
        "scaling": {
            "stage": row.stage,
            "family": row.family,
            "scale_label": row.scale_label,
            "variant_label": row.variant_label,
            "num_experts": row.num_experts,
            "num_gpus": row.num_gpus,
            "token_budget_tokens": row.token_budget_tokens,
            "save_interval": row.save_interval,
        },
        "train": {
            "micro_batch_size": row.micro_batch_size,
        },
    }
    training_cfg: dict[str, Any] = {
        "output_dir": str(row_root / "runs"),
        "seq_length": row.seq_length,
        "nproc_per_node": row.nproc_per_node,
        "nnodes": row.num_nodes,
        "train": {
            "train_iters": row.train_iters,
            "global_batch_size": row.global_batch_size,
            "micro_batch_size": row.micro_batch_size,
            "log_interval": row.log_interval,
            "token_budget_tokens": row.token_budget_tokens or "",
        },
        "eval": {
            "eval_interval": row.eval_interval,
            "eval_iters": row.eval_iters,
        },
        "overrides": training_overrides,
        "launch": {
            "preflight_cuda": row.preflight_cuda,
            "srun_args": list(row.srun_args),
            "nsys_profile": row.nsys_profile,
            "nsys_bin": row.nsys_bin,
            "nsys_output_dir": _render_row_template(row.nsys_output_dir, row_root=row_root),
            "nsys_trace": list(row.nsys_trace),
            "nsys_capture_range": row.nsys_capture_range,
            "nsys_capture_range_end": row.nsys_capture_range_end,
            "nsys_extra_args": list(row.nsys_extra_args),
        },
        "runs": [run_cfg],
    }
    if row.save_interval > 0:
        training_cfg["train"]["save_interval"] = row.save_interval
        training_cfg["train"]["save_interval_iters"] = row.save_interval
    calibration_cfg = _matrix_training_calibration_cfg(
        defaults=defaults,
        stage_cfg=stage_cfg,
        row_calibration=row.training_calibration,
        scale_label=row.scale_label,
        peak_tflops_per_gpu=_peak_tflops_per_gpu(matrix, row.stage),
    )
    if calibration_cfg:
        training_cfg["calibration"] = calibration_cfg
    measurement_metadata = _hardware_metadata(matrix, row.stage)
    training_cfg["measurement"] = {
        **measurement_metadata,
        "profile_mode": "nsys" if row.nsys_profile else "none",
        "hardware_dir": str(row_root / "hardware"),
    }
    for key in ("data_manifest", "megatron_data_manifest", "data_manifest_max_prefixes", "max_data_manifest_prefixes"):
        value = stage_cfg.get(key, defaults.get(key))
        if value is None or str(value).strip() == "":
            continue
        training_cfg[key] = _render_row_template(str(value), row_root=row_root)
    if training_python:
        training_cfg["python_executable"] = training_python

    profile_override = {
        "output_root": str(row_root),
        "logs_dir": str(row_root / "logs"),
        "executor": executor_cfg,
        "runtime": {"env": runtime_env},
        "sample": {
            "output_dir": _matrix_output_dir(matrix, "sample_output_dir", stage_cfg)
            or _stage_output_dir(base_profile, "sample", str(row_root / "sampled")),
        },
        "tokenizer_training": {
            "output_dir": _matrix_output_dir(matrix, "tokenizer_training_output_dir", stage_cfg)
            or _stage_output_dir(base_profile, "tokenizer_training", str(row_root / "tokenizers")),
        },
        "tokenization": {
            "output_dir": _matrix_output_dir(matrix, "tokenization_output_dir", stage_cfg)
            or _stage_output_dir(base_profile, "tokenization", str(row_root / "tokenized_megatron")),
        },
        "training": training_cfg,
        "benchmark": {
            "output_dir": str(row_root / "benchmarks"),
        },
        "summary": {
            "summary_csv": str(row_root / "summary.csv"),
            "gate_json": str(row_root / "gate.json"),
        },
    }
    raw_profile_overrides = stage_cfg.get("profile_overrides", {})
    if isinstance(raw_profile_overrides, dict) and raw_profile_overrides:
        profile_override = _deep_merge(
            profile_override,
            _render_templates(raw_profile_overrides, row_root=row_root, row=row),
        )
    resolved_profile = _deep_merge(base_profile, profile_override)
    resolved_runtime = resolved_profile.setdefault("runtime", {}).setdefault("env", {})
    if isinstance(resolved_runtime, dict):
        _apply_env_overrides(resolved_runtime, defaults.get("env", {}))
        _apply_env_overrides(resolved_runtime, stage_cfg.get("env", {}))
        _apply_env_overrides(resolved_runtime, dict(row.extra_env), row_root=row_root)
    resolved_profile["training"]["runs"] = [run_cfg]
    sweep_config = {
        "schema_version": config.get("schema_version", 1),
        "defaults": {},
        "profiles": {profile_name: resolved_profile},
    }
    row_root.mkdir(parents=True, exist_ok=True)
    (row_root / "probe_metadata.json").write_text(
        json.dumps({"row": row.__dict__, "model": metadata, "measurement": measurement_metadata}, indent=2) + "\n",
        encoding="utf-8",
    )
    config_out = row_root / "scaling_config.json"
    config_out.write_text(json.dumps(sweep_config, indent=2) + "\n", encoding="utf-8")
    _write_config_diff_artifact(row_root)
    return config_out, profile_name, row_root


def _run_pipeline(
    *,
    config_path: Path,
    profile_name: str,
    row: ProbeRow,
    row_root: Path,
    dry_run: bool,
    force: bool,
    submit_only: bool,
) -> int:
    cmd = [
        sys.executable,
        "-m",
        "multilingual_megatron.pipeline",
        "--config",
        str(config_path),
        "--profile",
        profile_name,
        "--start-at",
        row.pipeline_start_at,
        "--stop-after",
        row.pipeline_stop_after,
        "--run-id",
        row.run_id,
    ]
    if submit_only:
        cmd.append("--submit-chain")
    if dry_run:
        cmd.append("--dry-run")
    if force:
        cmd.extend(["--force-stage", row.pipeline_start_at])
    driver_log = row_root / "scaling_driver.log"
    with driver_log.open("a", encoding="utf-8") as handle:
        handle.write(f"[{dt.datetime.now(dt.timezone.utc).isoformat()}] [CMD] {' '.join(cmd)}\n")
        if row.nsys_profile and not dry_run and not _row_nsys_bin(row):
            handle.write(
                "[NSYS_PREFLIGHT_FAIL] nsys_profile=true but no nsys binary was found. "
                "Set launch.nsys_bin, NSYS_BIN, or PATH before launching this profiled row.\n"
            )
            handle.write("[EXIT] 2\n")
            return 2
        handle.flush()
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            env=_pipeline_env(),
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
        handle.write(f"[EXIT] {proc.returncode}\n")
    return int(proc.returncode)


def _hardware_label(matrix: dict[str, Any]) -> str:
    value = str(matrix.get("hardware", "")).strip()
    if value:
        return value
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults", {}), dict) else {}
    return str(defaults.get("accelerator_label", defaults.get("hardware", ""))).strip()


def _stage_defaults(matrix: dict[str, Any], stage: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults", {}), dict) else {}
    stage_cfg = _stage_config(matrix, stage) if stage else {}
    return defaults, stage_cfg


def _stage_metadata_value(matrix: dict[str, Any], stage: str | None, key: str, default: Any = "") -> Any:
    defaults, stage_cfg = _stage_defaults(matrix, stage)
    if key in stage_cfg:
        return stage_cfg[key]
    return defaults.get(key, matrix.get(key, default))


def _hardware_metadata(matrix: dict[str, Any], stage: str | None = None) -> dict[str, Any]:
    return {
        "accelerator_label": str(
            _stage_metadata_value(matrix, stage, "accelerator_label", _hardware_label(matrix))
        ).strip(),
        "peak_tflops_per_gpu": _peak_tflops_per_gpu(matrix, stage),
        "peak_tflops_basis": str(
            _stage_metadata_value(matrix, stage, "peak_tflops_basis", "unknown")
        ).strip(),
        "sparsity_enabled": bool(_stage_metadata_value(matrix, stage, "sparsity_enabled", False)),
    }


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _hash_file(path: Path) -> str:
    if not path.exists():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_sha() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else ""


def _git_dirty_state() -> str:
    completed = subprocess.run(
        ["git", "status", "--short"],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return "unknown"
    return "dirty" if completed.stdout.strip() else "clean"


def _override_value_or_default(overrides: list[str], key: str, default: str = "") -> str:
    prefix = f"{key}="
    for item in reversed(overrides):
        text = str(item).strip()
        if text.startswith(prefix):
            return text.split("=", 1)[1].strip()
    return default


def _write_config_diff_artifact(row_root: Path) -> None:
    config_path = row_root / "scaling_config.json"
    if not config_path.exists():
        return
    analysis_dir = row_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        ["git", "diff", "--no-index", "--", "/dev/null", str(config_path)],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    (analysis_dir / "config_diff.patch").write_text(completed.stdout or "", encoding="utf-8")


def _write_row_run_summary(row_root: Path, result: dict[str, Any]) -> None:
    analysis_dir = row_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    summary_keys = [
        "run_id",
        "family",
        "scale_label",
        "variant_label",
        "status",
        "profile_mode",
        "accelerator_label",
        "peak_tflops_per_gpu",
        "peak_tflops_basis",
        "sparsity_enabled",
        "global_batch_size",
        "micro_batch_size",
        "grad_accum_steps",
        "effective_global_batch_size",
        "effective_micro_batch_size",
        "effective_grad_accum_steps",
        "median_tokens_per_second_per_gpu",
        "megatron_model_tflops_per_gpu",
        "megatron_mfu_pct_of_peak",
        "proposal_model_tflops_per_gpu",
        "proposal_mfu_pct_of_peak",
        "step_time_p50_ms",
        "step_time_p95_ms",
        "max_allocated_gb",
        "max_reserved_gb",
        "mean_power_w",
        "mean_gpu_util_pct",
        "loss_finite",
        "latest_loss",
        "config_hash",
        "flags_hash",
        "data_fixture_hash",
        "tokenizer_hash",
        "fairness_hash",
        "hardware_probe_status",
        "nvidia_smi_q",
        "nvidia_smi_topo",
        "row_root",
    ]
    payload = {key: result.get(key, "") for key in summary_keys}
    payload["full_result_path"] = str(row_root / "probe_result.json")
    (analysis_dir / "run_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

def _peak_tflops_per_gpu(matrix: dict[str, Any], stage: str | None = None) -> float:
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults", {}), dict) else {}
    raw = matrix.get("peak_tflops_per_gpu", defaults.get("peak_tflops_per_gpu", 312.0))
    if stage:
        stage_cfg = _stage_config(matrix, stage)
        raw = stage_cfg.get("peak_tflops_per_gpu", raw)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 312.0


def _mfu_gate_pct(matrix: dict[str, Any], stage: str | None = None) -> float:
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults", {}), dict) else {}
    raw = matrix.get("mfu_gate_pct", defaults.get("mfu_gate_pct", 30.0))
    if stage:
        stage_cfg = _stage_config(matrix, stage)
        raw = stage_cfg.get("mfu_gate_pct", raw)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 30.0


def _projection_token_budget_tokens(matrix: dict[str, Any], stage: str, scale_label: str) -> int:
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults", {}), dict) else {}
    stage_cfg = _stage_config(matrix, stage)
    return _positive_int_value(
        _first_scale_cfg_value(
            key="projection_token_budget_tokens",
            scale_label=scale_label,
            sources=(stage_cfg, defaults),
            default=_first_scale_cfg_value(
                key="token_budget_tokens",
                scale_label=scale_label,
                sources=(stage_cfg, defaults),
            ),
        )
    )


def _row_nsys_bin(row: ProbeRow) -> str:
    if row.nsys_bin:
        return row.nsys_bin
    env = dict(row.extra_env)
    raw_env_bin = env.get("NSYS_BIN", "")
    env_bin = "" if raw_env_bin is None else str(raw_env_bin).strip()
    if env_bin:
        return env_bin
    process_env_bin = str(os.environ.get("NSYS_BIN", "")).strip()
    if process_env_bin:
        return process_env_bin
    return shutil.which("nsys") or ""


def _latest_nsys_report(row_root: Path, *, run_id: str = "") -> Path | None:
    if run_id:
        run_root = row_root / "runs" / run_id
        final_reports = [
            path
            for path in run_root.glob("**/*.nsys-rep")
            if "calibration" not in path.relative_to(run_root).parts
        ] if run_root.exists() else []
        if final_reports:
            return max(final_reports, key=lambda path: path.stat().st_mtime)
    reports = list(row_root.glob("**/*.nsys-rep"))
    if not reports:
        return None
    return max(reports, key=lambda path: path.stat().st_mtime)


def _nsys_stats_outputs(output_dir: Path, report_name: str) -> list[Path]:
    candidates = [
        output_dir / f"{report_name}.csv",
        output_dir / f"{report_name}_{report_name}.csv",
    ]
    candidates.extend(sorted(output_dir.glob(f"{report_name}*.csv")))
    out: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        if path.exists() and path not in seen:
            seen.add(path)
            out.append(path)
    return out


def _run_nsys_stats(nsys_bin: str, report: Path, output_dir: Path, report_name: str) -> Path | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_base = output_dir / report_name
    cmd = [
        nsys_bin,
        "stats",
        "--force-overwrite=true",
        "--report",
        report_name,
        "--format",
        "csv",
        "--output",
        str(output_base),
        str(report),
    ]
    completed = subprocess.run(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    (output_dir / f"{report_name}.log").write_text(completed.stdout or "", encoding="utf-8")
    if completed.returncode != 0:
        return None
    outputs = _nsys_stats_outputs(output_dir, report_name)
    return outputs[0] if outputs else None


def _summarize_nsys(row: ProbeRow, row_root: Path) -> dict[str, str]:
    if not row.nsys_profile:
        return {}
    summary: dict[str, str] = {"nsys_status": "missing_report"}
    report = _latest_nsys_report(row_root, run_id=row.run_id)
    if report is None:
        return summary
    summary["nsys_report_path"] = str(report)
    nsys_bin = _row_nsys_bin(row)
    if not nsys_bin:
        summary["nsys_status"] = "missing_nsys"
        return summary

    output_dir = row_root / "analysis" / "nsys"
    exported: dict[str, Path] = {}
    for report_name in ("cuda_gpu_kern_sum", "cuda_api_sum", "nvtx_sum"):
        csv_path = _run_nsys_stats(nsys_bin, report, output_dir, report_name)
        if csv_path is not None:
            exported[report_name] = csv_path
            summary[f"nsys_{report_name}_csv"] = str(csv_path)
    kernel_csv = exported.get("cuda_gpu_kern_sum")
    if kernel_csv is None:
        summary["nsys_status"] = "stats_failed"
        summary["nsys_summary_dir"] = str(output_dir)
        return summary

    summarize_cmd = [
        sys.executable,
        "-m",
        "multilingual_megatron.pipeline.stages.sampling.tools.summarize_nsys_moe_profile",
        "--kernel-csv",
        str(kernel_csv),
        "--output-dir",
        str(output_dir),
    ]
    completed = subprocess.run(
        summarize_cmd,
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    (output_dir / "phase_classifier.log").write_text(completed.stdout or "", encoding="utf-8")
    summary["nsys_summary_dir"] = str(output_dir)
    phase_json = output_dir / "phase_summary.json"
    if completed.returncode != 0 or not phase_json.exists():
        summary["nsys_status"] = "phase_summary_failed"
        return summary

    try:
        payload = json.loads(phase_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        payload = {}
    phases = payload.get("phases", [])
    if isinstance(phases, list) and phases:
        top = phases[0]
        if isinstance(top, dict):
            summary["nsys_top_phase"] = str(top.get("phase", ""))
            summary["nsys_top_phase_pct"] = str(top.get("time_pct", ""))
        for phase in phases:
            if not isinstance(phase, dict):
                continue
            name = str(phase.get("phase", "")).strip()
            if name in {"communication", "dispatch_permute", "attention", "expert_gemm", "te_gemm", "optimizer"}:
                summary[f"nsys_phase_{name}_pct"] = str(phase.get("time_pct", ""))
    recommendations = payload.get("recommendations", [])
    if isinstance(recommendations, list):
        summary["nsys_recommendations"] = " | ".join(str(item) for item in recommendations[:3])
    summary["nsys_status"] = "ok"
    return summary


def _summarize(row: ProbeRow, row_root: Path, *, peak_tflops_per_gpu: float) -> dict[str, str]:
    out_csv = row_root / "throughput.csv"
    cmd = [
        sys.executable,
        "-m",
        "multilingual_megatron.experiments.throughput.summarize_bridge_throughput",
        "--logs-root",
        str(row_root / "logs"),
        "--seq-length",
        str(row.seq_length),
        "--warmup-iters",
        str(row.warmup_iters),
        "--peak-tflops-per-gpu",
        str(peak_tflops_per_gpu),
        "--output-csv",
        str(out_csv),
    ]
    subprocess.run(cmd, check=False, cwd=REPO_ROOT)
    if not out_csv.exists():
        return _summarize_nsys(row, row_root)
    with out_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    metrics = rows[0] if rows else {}
    metrics.update(_summarize_nsys(row, row_root))
    return metrics


def _latest_slurm_log(row_root: Path) -> Path | None:
    logs: list[Path] = []
    attempts_root = row_root / "logs" / "attempts"
    if attempts_root.exists():
        logs.extend(attempts_root.glob("*/stages/train/*/train.slurm.log"))
        logs.extend(attempts_root.glob("*/chain/slurm/chain_train.*.slurm.log"))

    slurm_root = row_root / "logs" / "chain" / "slurm"
    if slurm_root.exists():
        logs.extend(slurm_root.glob("chain_train.*.slurm.log"))
    if not logs:
        return None
    return max(logs, key=lambda path: path.stat().st_mtime)


def _slurm_exit_code(row_root: Path) -> int | None:
    latest = _latest_slurm_log(row_root)
    if latest is None:
        return None
    try:
        text = latest.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    matches = list(SLURM_END_RE.finditer(text))
    if not matches:
        return None
    return int(matches[-1].group("exit"))


def _classify_failure(row_root: Path, exit_code: int, metrics: dict[str, str]) -> str:
    if metrics.get("submission_mode") == "submit_only" and exit_code == 0:
        return "submitted"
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


def _read_training_calibration_summary(row: ProbeRow, row_root: Path) -> dict[str, Any]:
    run_root = row_root / "runs" / row.run_id
    manifest_path = run_root / "training_calibration.json"
    if not manifest_path.exists():
        return {}
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {
            "training_calibration_manifest": str(manifest_path),
            "training_calibration_status": "invalid_json",
        }
    settings = payload.get("settings", {}) if isinstance(payload.get("settings", {}), dict) else {}
    candidates = payload.get("candidates", []) if isinstance(payload.get("candidates", []), list) else []
    selected = payload.get("selected_candidate", {}) if isinstance(payload.get("selected_candidate", {}), dict) else {}
    selectable = [item for item in candidates if isinstance(item, dict) and item.get("selectable")]
    out: dict[str, Any] = {
        "training_calibration_manifest": str(manifest_path),
        "training_calibration_tsv": str(run_root / "training_calibration.tsv"),
        "training_calibration_status": "selected" if selected else "no_selection",
        "calibration_selection_strategy": settings.get("selection_strategy", ""),
        "calibration_profile_probes": settings.get("profile_probes", ""),
        "calibration_probe_train_iters": settings.get("probe_train_iters", ""),
        "calibration_warmup_iters": settings.get("warmup_iters", ""),
        "calibration_memory_headroom_fraction": settings.get("memory_headroom_fraction", ""),
        "calibration_candidate_count": len(candidates),
        "calibration_selectable_count": len(selectable),
        "calibration_oom_count": sum(1 for item in candidates if isinstance(item, dict) and item.get("status") == "oom"),
        "calibration_failed_count": sum(1 for item in candidates if isinstance(item, dict) and item.get("status") == "failed"),
    }
    if selected:
        out.update(
            {
                "selected_candidate_id": selected.get("candidate_id", ""),
                "selected_global_batch_size": selected.get("global_batch_size", ""),
                "selected_micro_batch_size": selected.get("micro_batch_size", ""),
                "calibration_selection_metric_name": selected.get("selection_metric_name", selected.get("metric_name", "")),
                "calibration_selection_metric_value": selected.get("selection_metric_value", selected.get("metric_value", "")),
                "calibration_selection_rationale": selected.get("selection_rationale", ""),
                "calibration_selected_median_tokens_per_second": selected.get("median_tokens_per_second", ""),
                "calibration_selected_mean_mfu_pct_of_peak": selected.get("mean_mfu_pct_of_peak", ""),
                "calibration_selected_max_allocated_gb": selected.get("max_allocated_gb", ""),
                "calibration_selected_max_reserved_gb": selected.get("max_reserved_gb", ""),
                "calibration_selected_memory_headroom_fraction": selected.get("memory_headroom_fraction", ""),
                "calibration_selected_output_dir": selected.get("output_dir", ""),
                "calibration_selected_log_path": selected.get("log_path", ""),
            }
        )
    return out


def _write_result(
    row: ProbeRow,
    row_root: Path,
    exit_code: int,
    metrics: dict[str, str],
    matrix: dict[str, Any],
    *,
    peak_tflops_per_gpu: float,
) -> dict[str, Any]:
    metadata = as_metadata_row(row.family, row.scale_label)
    metadata = _metadata_with_row_experts(metadata, row.num_experts)
    rendered_config_path = row_root / "scaling_config.json"
    rendered_config: dict[str, Any] = {}
    if rendered_config_path.exists():
        try:
            rendered_config = json.loads(rendered_config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            rendered_config = {}
    rendered_profile: dict[str, Any] = {}
    profiles = rendered_config.get("profiles", {}) if isinstance(rendered_config, dict) else {}
    if isinstance(profiles, dict) and profiles:
        first_profile = next(iter(profiles.values()))
        rendered_profile = first_profile if isinstance(first_profile, dict) else {}
    rendered_training = rendered_profile.get("training", {}) if isinstance(rendered_profile.get("training", {}), dict) else {}
    rendered_runtime = rendered_profile.get("runtime", {}) if isinstance(rendered_profile.get("runtime", {}), dict) else {}
    rendered_env = rendered_runtime.get("env", {}) if isinstance(rendered_runtime.get("env", {}), dict) else {}
    rendered_launch = rendered_training.get("launch", {}) if isinstance(rendered_training.get("launch", {}), dict) else {}
    rendered_overrides = [
        str(item)
        for item in rendered_training.get("overrides", [])
        if str(item).strip()
    ] if isinstance(rendered_training.get("overrides", []), list) else []
    hardware_meta = _hardware_metadata(matrix, row.stage)
    raw_status = _classify_failure(row_root, exit_code, metrics)
    if row.num_experts > 0 and row.expert_parallel > 1 and row.num_experts % row.expert_parallel != 0:
        raw_status = "invalid_parallelism"
    result: dict[str, Any] = {
        **metadata,
        "run_id": row.run_id,
        "tokenizer_id": row.tokenizer_id,
        "hardware": hardware_meta["accelerator_label"],
        "accelerator_label": hardware_meta["accelerator_label"],
        "peak_tflops_per_gpu": peak_tflops_per_gpu,
        "peak_tflops_basis": hardware_meta["peak_tflops_basis"],
        "sparsity_enabled": hardware_meta["sparsity_enabled"],
        "stage": row.stage,
        "variant_label": row.variant_label,
        "num_experts": row.num_experts,
        "num_gpus": row.num_gpus,
        "num_nodes": row.num_nodes,
        "gpus_per_node": row.gpus_per_node,
        "nproc_per_node": row.nproc_per_node,
        "tp": row.tensor_parallel,
        "pp": row.pipeline_parallel,
        "cp": row.context_parallel,
        "ep": row.expert_parallel,
        "etp": row.expert_tensor_parallel,
        "dp": row.data_parallel,
        "edp": row.expert_data_parallel,
        "global_batch_size": row.global_batch_size,
        "micro_batch_size": row.micro_batch_size,
        "train_iters": row.train_iters,
        "token_budget_tokens": row.token_budget_tokens,
        "save_interval": row.save_interval,
        "warmup_iters": row.warmup_iters,
        "seq_length": row.seq_length,
        "token_budget_tokens": row.token_budget_tokens,
        "save_interval": row.save_interval,
        "mfu_peak_tflops_per_gpu": peak_tflops_per_gpu,
        "profile_mode": "nsys" if row.nsys_profile else "none",
        "batch_autotune_group": row.batch_autotune_group,
        "batch_autotune_kind": row.batch_autotune_kind,
        "batch_autotune_target_mfu_pct": row.batch_autotune_target_mfu_pct,
        "batch_autotune_promotion_mfu_pct": row.batch_autotune_promotion_mfu_pct,
        "batch_autotune_max_reserved_gb": row.batch_autotune_max_reserved_gb,
        "batch_autotune_throughput_tolerance_pct": row.batch_autotune_throughput_tolerance_pct,
        "exit_code": exit_code,
        "status": raw_status,
        "row_root": str(row_root),
    }
    result.update(metrics)
    result["step_time_p50_ms"] = result.get("step_time_p50_ms", result.get("median_step_ms", ""))
    result["step_time_p95_ms"] = result.get("step_time_p95_ms", "")
    result["tokens_per_gpu_per_second"] = result.get("median_tokens_per_second_per_gpu", "")
    result["tflops_per_gpu"] = result.get("mean_model_tflops_per_gpu", "")
    result["mfu"] = result.get("mean_mfu_pct_of_peak", "")
    calibration_summary = _read_training_calibration_summary(row, row_root)
    result.update(calibration_summary)
    result["effective_global_batch_size"] = result.get("selected_global_batch_size") or row.global_batch_size
    result["effective_micro_batch_size"] = result.get("selected_micro_batch_size") or row.micro_batch_size
    configured_divisor = max(1, row.micro_batch_size * row.data_parallel)
    result["grad_accum_steps"] = row.global_batch_size // configured_divisor if row.global_batch_size % configured_divisor == 0 else ""
    try:
        effective_gbs = int(result.get("effective_global_batch_size", 0) or 0)
        effective_mbs = int(result.get("effective_micro_batch_size", 0) or 0)
    except (TypeError, ValueError):
        effective_gbs = 0
        effective_mbs = 0
    effective_divisor = max(1, effective_mbs * row.data_parallel)
    result["effective_grad_accum_steps"] = (
        effective_gbs // effective_divisor
        if effective_gbs > 0 and effective_mbs > 0 and effective_gbs % effective_divisor == 0
        else ""
    )
    try:
        median_tokens_per_second = float(result.get("median_tokens_per_second", "") or 0)
    except (TypeError, ValueError):
        median_tokens_per_second = 0.0
    result["median_tokens_per_second_per_gpu"] = (
        round(median_tokens_per_second / row.num_gpus, 2) if median_tokens_per_second > 0 else ""
    )
    result["tokens_per_gpu_per_second"] = result["median_tokens_per_second_per_gpu"]
    result["mfu_gate_pct"] = _mfu_gate_pct(matrix, row.stage)
    active_params = int(metadata.get("estimated_active_params", 0) or 0)
    median_tokens_per_second_per_gpu = (
        median_tokens_per_second / row.num_gpus
        if median_tokens_per_second > 0 and row.num_gpus > 0
        else 0.0
    )
    result["proposal_active_params"] = active_params or ""
    result["proposal_mfu_formula"] = "6*active_params*tokens_per_second_per_gpu/peak_flops_per_gpu"
    if active_params > 0 and median_tokens_per_second_per_gpu > 0 and peak_tflops_per_gpu > 0:
        proposal_tflops = 6.0 * active_params * median_tokens_per_second_per_gpu / 1e12
        proposal_mfu_pct = 100.0 * proposal_tflops / peak_tflops_per_gpu
        gate_tokens_per_second_per_gpu = (
            result["mfu_gate_pct"] / 100.0 * peak_tflops_per_gpu * 1e12 / (6.0 * active_params)
        )
        result["proposal_model_tflops_per_gpu"] = round(proposal_tflops, 2)
        result["proposal_mfu_pct_of_peak"] = round(proposal_mfu_pct, 2)
        result["proposal_mfu_gate_tokens_per_second_per_gpu"] = round(gate_tokens_per_second_per_gpu, 2)
        result["proposal_mfu_gap_to_gate_factor"] = round(
            gate_tokens_per_second_per_gpu / median_tokens_per_second_per_gpu,
            3,
        )
    else:
        result["proposal_model_tflops_per_gpu"] = ""
        result["proposal_mfu_pct_of_peak"] = ""
        result["proposal_mfu_gate_tokens_per_second_per_gpu"] = ""
        result["proposal_mfu_gap_to_gate_factor"] = ""
    result["megatron_model_tflops_per_gpu"] = result.get("mean_model_tflops_per_gpu", "")
    result["megatron_mfu_pct_of_peak"] = result.get("mean_mfu_pct_of_peak", "")
    result["tflops_per_gpu"] = result.get("megatron_model_tflops_per_gpu", result.get("tflops_per_gpu", ""))
    result["mfu"] = result.get("megatron_mfu_pct_of_peak", result.get("mfu", ""))
    result["promotion_mfu_pct_of_peak"] = result.get("proposal_mfu_pct_of_peak", result.get("mean_mfu_pct_of_peak", ""))
    try:
        mfu_pct = float(result.get("promotion_mfu_pct_of_peak", "") or 0.0)
    except (TypeError, ValueError):
        mfu_pct = 0.0
    result["promotion_status"] = "promote" if result["status"] == "ok" and mfu_pct >= result["mfu_gate_pct"] else "hold"
    projection_budget = _projection_token_budget_tokens(matrix, row.stage, row.scale_label)
    result["projection_token_budget_tokens"] = projection_budget or ""
    if projection_budget > 0 and median_tokens_per_second > 0:
        wall_hours = projection_budget / median_tokens_per_second / 3600.0
        result["projected_wall_hours"] = round(wall_hours, 2)
        result["projected_gpu_hours"] = round(wall_hours * row.num_gpus, 2)
    for budget, key in (
        (5_500_000_000, "estimated_5_5b_gpu_hours"),
        (12_000_000_000, "estimated_12b_gpu_hours"),
        (100_000_000_000, "estimated_100b_gpu_hours"),
    ):
        try:
            tok_s = float(result.get("median_tokens_per_second", "") or 0)
        except (TypeError, ValueError):
            tok_s = 0.0
        result[key] = round((budget / tok_s) * row.num_gpus / 3600.0, 3) if tok_s > 0 else ""
        if key == "estimated_5_5b_gpu_hours":
            result["estimated_5_5b_wall_hours"] = round((budget / tok_s) / 3600.0, 3) if tok_s > 0 else ""
    artifact_basis = {
        "sample_output_dir": rendered_profile.get("sample", {}).get("output_dir", "") if isinstance(rendered_profile.get("sample", {}), dict) else "",
        "tokenizer_training_output_dir": (
            rendered_profile.get("tokenizer_training", {}).get("output_dir", "")
            if isinstance(rendered_profile.get("tokenizer_training", {}), dict)
            else ""
        ),
        "tokenization_output_dir": (
            rendered_profile.get("tokenization", {}).get("output_dir", "")
            if isinstance(rendered_profile.get("tokenization", {}), dict)
            else ""
        ),
        "data_manifest": rendered_training.get("data_manifest", rendered_training.get("megatron_data_manifest", "")),
    }
    precision = _override_value_or_default(rendered_overrides, "mixed_precision", "unknown")
    fairness_metadata = {
        "architecture": row.family,
        "scale_label": row.scale_label,
        "tokenizer_id": row.tokenizer_id,
        "seq_length": row.seq_length,
        "active_parameter_target": metadata.get("estimated_active_params", ""),
        "total_parameter_estimate": metadata.get("estimated_total_params", ""),
        "precision": precision,
        "num_gpus": row.num_gpus,
        "tp": row.tensor_parallel,
        "pp": row.pipeline_parallel,
        "cp": row.context_parallel,
        "ep": row.expert_parallel,
        "etp": row.expert_tensor_parallel,
        "dp": row.data_parallel,
        "profile_mode": result.get("profile_mode", ""),
        "data_artifact_basis": artifact_basis,
    }
    hardware_dir = row_root / "hardware"
    nvidia_smi_q = hardware_dir / "nvidia_smi_q.txt"
    nvidia_smi_topo = hardware_dir / "nvidia_smi_topo.txt"
    result.update(
        {
            "config_git_sha": _git_sha(),
            "git_dirty_state": _git_dirty_state(),
            "config_path": str(rendered_config_path),
            "config_hash": _hash_file(rendered_config_path),
            "flags_hash": _sha256_text(json.dumps({"overrides": rendered_overrides, "env": rendered_env, "launch": rendered_launch}, sort_keys=True)),
            "data_fixture_hash": _sha256_text(json.dumps(artifact_basis, sort_keys=True)),
            "data_fixture_hash_basis": "sample/tokenizer/tokenization/data_manifest paths",
            "tokenizer_hash": _sha256_text(str(row.tokenizer_id)),
            "tokenizer_hash_basis": "tokenizer_id",
            "fairness_hash": _sha256_text(json.dumps(fairness_metadata, sort_keys=True)),
            "fairness_metadata_json": json.dumps(fairness_metadata, sort_keys=True),
            "precision": precision,
            "active_parameter_target": metadata.get("estimated_active_params", ""),
            "hardware_dir": str(hardware_dir),
            "nvidia_smi_query": str(hardware_dir / "nvidia_smi_query.csv"),
            "nvidia_smi_q": str(nvidia_smi_q),
            "nvidia_smi_topo": str(nvidia_smi_topo),
            "torch_cuda_properties": str(hardware_dir / "torch_cuda_properties.txt"),
            "hardware_probe_status": "captured" if nvidia_smi_q.exists() and nvidia_smi_topo.exists() else "missing",
        }
    )
    (row_root / "probe_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _write_row_run_summary(row_root, result)
    return result


def _collect_results(output_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(output_root.glob("**/probe_result.json")):
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return rows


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


def _float_value(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, "") or default)
    except (TypeError, ValueError):
        return default


def _promotion_mfu_pct(row: dict[str, Any]) -> float:
    return _float_value(row, "promotion_mfu_pct_of_peak", _float_value(row, "mean_mfu_pct_of_peak"))


def _promotion_tflops_per_gpu(row: dict[str, Any]) -> float:
    return _float_value(
        row,
        "proposal_model_tflops_per_gpu",
        _float_value(row, "mean_model_tflops_per_gpu"),
    )


def _mfu_field_value(row: dict[str, Any], key: str) -> Any:
    if key == "promotion_mfu_pct_of_peak":
        value = row.get("promotion_mfu_pct_of_peak", "")
        return value if value != "" else row.get("mean_mfu_pct_of_peak", "")
    if key == "promotion_model_tflops_per_gpu":
        value = row.get("proposal_model_tflops_per_gpu", "")
        return value if value != "" else row.get("mean_model_tflops_per_gpu", "")
    return row.get(key, "")


def _write_mfu_rankings(aggregate_root: Path, rows: list[dict[str, Any]]) -> None:
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    ranked = sorted(
        ok_rows,
        key=lambda row: (
            _promotion_mfu_pct(row),
            _float_value(row, "median_tokens_per_second_per_gpu"),
        ),
        reverse=True,
    )
    _write_csv(aggregate_root / "mfu_ranked_results.csv", ranked)

    best_by_family_scale: list[dict[str, Any]] = []
    groups = sorted({(str(row.get("family", "")), str(row.get("scale_label", ""))) for row in ok_rows})
    for family, scale_label in groups:
        group = [row for row in ok_rows if row.get("family") == family and row.get("scale_label") == scale_label]
        if not group:
            continue
        best_by_family_scale.append(
            max(
                group,
                key=lambda row: (
                    _promotion_mfu_pct(row),
                    _float_value(row, "median_tokens_per_second_per_gpu"),
                ),
            )
        )
    _write_csv(aggregate_root / "best_by_family_scale.csv", best_by_family_scale)


def _architecture_calibration_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if not str(row.get("training_calibration_manifest", "")).strip():
            continue
        out.append(
            {
                "run_id": row.get("run_id", ""),
                "family": row.get("family", ""),
                "scale_label": row.get("scale_label", ""),
                "variant_label": row.get("variant_label", ""),
                "status": row.get("status", ""),
                "num_gpus": row.get("num_gpus", ""),
                "tp": row.get("tp", ""),
                "pp": row.get("pp", ""),
                "cp": row.get("cp", ""),
                "ep": row.get("ep", ""),
                "etp": row.get("etp", ""),
                "configured_global_batch_size": row.get("global_batch_size", ""),
                "configured_micro_batch_size": row.get("micro_batch_size", ""),
                "selected_global_batch_size": row.get("selected_global_batch_size", ""),
                "selected_micro_batch_size": row.get("selected_micro_batch_size", ""),
                "effective_global_batch_size": row.get("effective_global_batch_size", ""),
                "effective_micro_batch_size": row.get("effective_micro_batch_size", ""),
                "calibration_selection_strategy": row.get("calibration_selection_strategy", ""),
                "calibration_selection_metric_name": row.get("calibration_selection_metric_name", ""),
                "calibration_selection_metric_value": row.get("calibration_selection_metric_value", ""),
                "calibration_selection_rationale": row.get("calibration_selection_rationale", ""),
                "calibration_candidate_count": row.get("calibration_candidate_count", ""),
                "calibration_selectable_count": row.get("calibration_selectable_count", ""),
                "calibration_oom_count": row.get("calibration_oom_count", ""),
                "calibration_failed_count": row.get("calibration_failed_count", ""),
                "calibration_selected_median_tokens_per_second": row.get("calibration_selected_median_tokens_per_second", ""),
                "calibration_selected_mean_mfu_pct_of_peak": row.get("calibration_selected_mean_mfu_pct_of_peak", ""),
                "calibration_selected_max_allocated_gb": row.get("calibration_selected_max_allocated_gb", ""),
                "calibration_selected_max_reserved_gb": row.get("calibration_selected_max_reserved_gb", ""),
                "median_tokens_per_second": row.get("median_tokens_per_second", ""),
                "median_tokens_per_second_per_gpu": row.get("median_tokens_per_second_per_gpu", ""),
                "mean_model_tflops_per_gpu": row.get("mean_model_tflops_per_gpu", ""),
                "mean_mfu_pct_of_peak": row.get("mean_mfu_pct_of_peak", ""),
                "proposal_model_tflops_per_gpu": row.get("proposal_model_tflops_per_gpu", ""),
                "proposal_mfu_pct_of_peak": row.get("proposal_mfu_pct_of_peak", ""),
                "max_allocated_gb": row.get("max_allocated_gb", ""),
                "max_reserved_gb": row.get("max_reserved_gb", ""),
                "calibration_memory_headroom_fraction": row.get("calibration_memory_headroom_fraction", ""),
                "nsys_status": row.get("nsys_status", ""),
                "nsys_top_phase": row.get("nsys_top_phase", ""),
                "nsys_top_phase_pct": row.get("nsys_top_phase_pct", ""),
                "nsys_phase_communication_pct": row.get("nsys_phase_communication_pct", ""),
                "nsys_phase_dispatch_permute_pct": row.get("nsys_phase_dispatch_permute_pct", ""),
                "nsys_phase_attention_pct": row.get("nsys_phase_attention_pct", ""),
                "nsys_phase_expert_gemm_pct": row.get("nsys_phase_expert_gemm_pct", ""),
                "nsys_phase_te_gemm_pct": row.get("nsys_phase_te_gemm_pct", ""),
                "nsys_phase_optimizer_pct": row.get("nsys_phase_optimizer_pct", ""),
                "nsys_report_path": row.get("nsys_report_path", ""),
                "nsys_summary_dir": row.get("nsys_summary_dir", ""),
                "nsys_recommendations": row.get("nsys_recommendations", ""),
                "training_calibration_manifest": row.get("training_calibration_manifest", ""),
                "training_calibration_tsv": row.get("training_calibration_tsv", ""),
                "calibration_selected_output_dir": row.get("calibration_selected_output_dir", ""),
                "row_root": row.get("row_root", ""),
            }
        )
    out.sort(
        key=lambda row: (
            str(row.get("family", "")),
            -_float_value(row, "median_tokens_per_second_per_gpu"),
            -_float_value(row, "mean_mfu_pct_of_peak"),
        )
    )
    return out


def _write_architecture_calibration_summary(aggregate_root: Path, rows: list[dict[str, Any]]) -> None:
    summary_rows = _architecture_calibration_rows(rows)
    if not summary_rows:
        return
    _write_csv(aggregate_root / "architecture_calibration_summary.csv", summary_rows)
    (aggregate_root / "architecture_calibration_summary.json").write_text(
        json.dumps(summary_rows, indent=2) + "\n",
        encoding="utf-8",
    )
    best_rows: dict[str, dict[str, Any]] = {}
    for row in summary_rows:
        if row.get("status") != "ok":
            continue
        family = str(row.get("family", ""))
        current = best_rows.get(family)
        if current is None or (
            _float_value(row, "median_tokens_per_second_per_gpu"),
            _float_value(row, "mean_mfu_pct_of_peak"),
        ) > (
            _float_value(current, "median_tokens_per_second_per_gpu"),
            _float_value(current, "mean_mfu_pct_of_peak"),
        ):
            best_rows[family] = row
    lines = [
        "# Architecture Calibration Summary",
        "",
        "| family | selected GBS/MBS | tok/s/GPU | MFU % | top Nsight phase | top phase % | status |",
        "| --- | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    for family in sorted(best_rows):
        row = best_rows[family]
        lines.append(
            "| {family} | {gbs}/{mbs} | {tok} | {mfu} | {phase} | {phase_pct} | {status} |".format(
                family=family,
                gbs=row.get("selected_global_batch_size", row.get("effective_global_batch_size", "")),
                mbs=row.get("selected_micro_batch_size", row.get("effective_micro_batch_size", "")),
                tok=row.get("median_tokens_per_second_per_gpu", ""),
                mfu=row.get("mean_mfu_pct_of_peak", row.get("proposal_mfu_pct_of_peak", "")),
                phase=row.get("nsys_top_phase", ""),
                phase_pct=row.get("nsys_top_phase_pct", ""),
                status=row.get("status", ""),
            )
        )
    lines.extend(
        [
            "",
            "Full candidate, manifest, and profiler paths are in `architecture_calibration_summary.csv`.",
        ]
    )
    (aggregate_root / "architecture_calibration_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _row_float(row: dict[str, Any], key: str) -> float:
    return _float_value(row, key)


def _write_batch_autotune_selection(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    def select_with_tolerance(candidates: list[dict[str, Any]], tolerance_pct: float) -> dict[str, Any]:
        best = max(candidates, key=lambda row: _row_float(row, "median_tokens_per_second"))
        best_tok_s = _row_float(best, "median_tokens_per_second")
        floor = best_tok_s * max(0.0, 1.0 - tolerance_pct / 100.0)
        near_best = [
            row for row in candidates
            if _row_float(row, "median_tokens_per_second") >= floor
        ]
        return min(
            near_best,
            key=lambda row: (
                -int(row.get("micro_batch_size", 0) or 0),
                -_promotion_mfu_pct(row),
                _row_float(row, "max_reserved_gb"),
            ),
        )

    autotune_rows: list[dict[str, Any]] = []
    for row in rows:
        group = str(row.get("batch_autotune_group", "")).strip()
        kind = str(row.get("batch_autotune_kind", "")).strip()
        variant = str(row.get("variant_label", "")).strip()
        if not group and "batch_autotune" in str(row.get("stage", "")) and "_gbs" in variant:
            group = variant.split("_gbs", 1)[0]
            kind = "hardware_ceiling" if variant.endswith("_ceiling") else "fixed_gbs"
        if group:
            copy = dict(row)
            copy["batch_autotune_group"] = group
            copy["batch_autotune_kind"] = kind or "fixed_gbs"
            autotune_rows.append(copy)
    if not autotune_rows:
        return

    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in autotune_rows:
        key = (
            row.get("stage", ""),
            row.get("family", ""),
            row.get("scale_label", ""),
            row.get("batch_autotune_group", ""),
            row.get("batch_autotune_kind", ""),
            row.get("num_experts", ""),
            row.get("num_gpus", ""),
            row.get("tp", ""),
            row.get("pp", ""),
            row.get("cp", ""),
            row.get("ep", ""),
            row.get("etp", ""),
        )
        groups.setdefault(key, []).append(row)

    selected: list[dict[str, Any]] = []
    for key, group_rows in sorted(groups.items()):
        ok_rows = [row for row in group_rows if row.get("status") == "ok"]
        target = max((_row_float(row, "batch_autotune_target_mfu_pct") for row in group_rows), default=0.0)
        if target <= 0:
            target = 30.0
        promotion = max((_row_float(row, "batch_autotune_promotion_mfu_pct") for row in group_rows), default=0.0)
        if promotion <= 0:
            promotion = 35.0
        max_reserved = max((_row_float(row, "batch_autotune_max_reserved_gb") for row in group_rows), default=0.0)
        if max_reserved <= 0:
            max_reserved = 72.0
        throughput_tolerance = max((_row_float(row, "batch_autotune_throughput_tolerance_pct") for row in group_rows), default=0.0)
        if throughput_tolerance <= 0:
            throughput_tolerance = 2.0
        stable_rows = [
            row for row in ok_rows
            if max_reserved <= 0 or _row_float(row, "max_reserved_gb") <= max_reserved
        ]
        passing_rows = [
            row for row in stable_rows
            if _promotion_mfu_pct(row) >= target
        ]
        if passing_rows:
            winner = select_with_tolerance(passing_rows, throughput_tolerance)
            decision = "selected_target_pass"
        elif stable_rows:
            winner = select_with_tolerance(stable_rows, throughput_tolerance)
            decision = "selected_best_stable_below_target"
        elif ok_rows:
            winner = select_with_tolerance(ok_rows, throughput_tolerance)
            decision = "selected_best_ok_memory_risky"
        else:
            winner = max(
                group_rows,
                key=lambda row: int(row.get("micro_batch_size", 0) or 0),
            )
            decision = "blocked_no_successful_batch"

        selected_mfu = _promotion_mfu_pct(winner)
        meets_target = selected_mfu >= target
        meets_promotion = selected_mfu >= promotion
        memory_risky = _row_float(winner, "max_reserved_gb") > max_reserved
        if winner.get("status") != "ok":
            next_action = "fix_failed_batch_candidates"
        elif memory_risky:
            next_action = "memory_tune_or_reduce_mbs"
        elif not meets_target:
            next_action = "retune_batch_or_profile_kernels"
        elif not meets_promotion:
            next_action = "nsight_then_kernel_or_batch_retune"
        else:
            next_action = "promote_for_validation"

        selected.append({
            "decision": decision,
            "stage": key[0],
            "family": key[1],
            "scale_label": key[2],
            "batch_autotune_group": key[3],
            "batch_autotune_kind": key[4],
            "num_experts": key[5],
            "num_gpus": key[6],
            "target_mfu_pct": target,
            "promotion_mfu_pct": promotion,
            "max_reserved_gb_gate": max_reserved or "",
            "throughput_tolerance_pct": throughput_tolerance,
            "selected_variant_label": winner.get("variant_label", ""),
            "selected_global_batch_size": winner.get("global_batch_size", ""),
            "selected_micro_batch_size": winner.get("micro_batch_size", ""),
            "selected_gradient_accumulation": (
                int(winner.get("global_batch_size", 0) or 0) // max(1, int(winner.get("micro_batch_size", 1) or 1))
            ),
            "selected_mfu_pct": _mfu_field_value(winner, "promotion_mfu_pct_of_peak"),
            "selected_megatron_mfu_pct": winner.get("megatron_mfu_pct_of_peak", winner.get("mean_mfu_pct_of_peak", "")),
            "selected_median_tokens_per_second": winner.get("median_tokens_per_second", ""),
            "selected_median_step_ms": winner.get("median_step_ms", ""),
            "selected_max_reserved_gb": winner.get("max_reserved_gb", ""),
            "selected_status": winner.get("status", ""),
            "selected_meets_target": str(meets_target).lower(),
            "selected_meets_promotion": str(meets_promotion).lower(),
            "selected_memory_risky": str(memory_risky).lower(),
            "next_action": next_action,
            "oom_count": sum(1 for row in group_rows if row.get("status") == "oom"),
            "failed_count": sum(1 for row in group_rows if row.get("status") not in {"ok", "oom"}),
        })

    _write_csv(output_dir / "batch_autotune_selection.csv", selected)
    lines = [
        "# Batch Autotune Selection",
        "",
        "| family | scale | group | kind | selected GBS | selected MBS | GA | MFU % | tok/s | decision | next action |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in selected:
        lines.append(
            "| {family} | {scale} | {group} | {kind} | {gbs} | {mbs} | {ga} | {mfu} | {tok_s} | {decision} | {next_action} |".format(
                family=row["family"],
                scale=row["scale_label"],
                group=row["batch_autotune_group"],
                kind=row["batch_autotune_kind"],
                gbs=row["selected_global_batch_size"],
                mbs=row["selected_micro_batch_size"],
                ga=row["selected_gradient_accumulation"],
                mfu=row["selected_mfu_pct"],
                tok_s=row["selected_median_tokens_per_second"],
                decision=row["decision"],
                next_action=row["next_action"],
            )
        )
    (output_dir / "batch_autotune_selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _truthy_text(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _int_field(row: dict[str, Any], key: str, default: int = 0) -> int:
    try:
        return int(str(row.get(key, "")).strip())
    except (TypeError, ValueError):
        return default


def _selection_is_promotable(
    selection: dict[str, Any],
    *,
    require_target: bool,
    require_promotion: bool,
) -> bool:
    if str(selection.get("selected_status", "")).strip() not in {"ok", "selectable"}:
        return False
    if _truthy_text(selection.get("selected_memory_risky", "")):
        return False
    if require_target and not _truthy_text(selection.get("selected_meets_target", "")):
        return False
    if require_promotion and not _truthy_text(selection.get("selected_meets_promotion", "")):
        return False
    return True


def _source_row_for_selection(source_rows: list[ProbeRow], selection: dict[str, Any]) -> ProbeRow:
    selected_variant = str(selection.get("selected_variant_label", "")).strip()
    if not selected_variant:
        raise SystemExit("batch_autotune_selection.csv row is missing selected_variant_label")
    matches = [
        row
        for row in source_rows
        if row.stage == str(selection.get("stage", "")).strip()
        and row.family == str(selection.get("family", "")).strip()
        and row.scale_label == str(selection.get("scale_label", "")).strip()
        and row.variant_label == selected_variant
        and row.num_experts == _int_field(selection, "num_experts", row.num_experts)
        and row.num_gpus == _int_field(selection, "num_gpus", row.num_gpus)
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SystemExit(
            "Could not match selected batch-autotune row back to a source ProbeRow: "
            f"stage={selection.get('stage')} variant={selected_variant}"
        )
    raise SystemExit(
        "Selected batch-autotune row is ambiguous; add a more specific selection key: "
        f"stage={selection.get('stage')} variant={selected_variant}"
    )


def _stage_launch_cfg(defaults: dict[str, Any], stage_cfg: dict[str, Any]) -> dict[str, Any]:
    launch_cfg: dict[str, Any] = {}
    for source in (defaults.get("launch", {}), stage_cfg.get("launch", {})):
        if isinstance(source, dict):
            launch_cfg.update(source)
    return launch_cfg


def _dedupe_ordered(values: list[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return tuple(out)


def _promotion_variant_label(selection: dict[str, Any], source_row: ProbeRow, *, suffix: str) -> str:
    group = str(selection.get("batch_autotune_group", "")).strip() or source_row.variant_label
    selected_gbs = _int_field(selection, "selected_global_batch_size", source_row.global_batch_size)
    selected_mbs = _int_field(selection, "selected_micro_batch_size", source_row.micro_batch_size)
    suffix_text = re.sub(r"[^A-Za-z0-9_.-]+", "_", suffix.strip()).strip("_")
    parts = [group]
    if suffix_text:
        parts.append(suffix_text)
    parts.append(f"gbs{selected_gbs}")
    parts.append(f"mbs{selected_mbs}")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", "_".join(parts)).strip("_")


def _promoted_selection_plans(
    *,
    matrix: dict[str, Any],
    source_rows: list[ProbeRow],
    selections: list[dict[str, Any]],
    promotion_stage: str,
    label_suffix: str,
    require_target: bool,
    require_promotion: bool,
) -> list[PromotionPlan]:
    if not promotion_stage.strip():
        raise SystemExit("--promotion-stage is required with --promote-selected")
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults", {}), dict) else {}
    target_stage_cfg = _stage_config(matrix, promotion_stage)
    launch_cfg = _stage_launch_cfg(defaults, target_stage_cfg)

    plans: list[PromotionPlan] = []
    for selection in selections:
        if not _selection_is_promotable(
            selection,
            require_target=require_target,
            require_promotion=require_promotion,
        ):
            continue
        source_row = _source_row_for_selection(source_rows, selection)
        selected_gbs = _int_field(selection, "selected_global_batch_size", source_row.global_batch_size)
        selected_mbs = _int_field(selection, "selected_micro_batch_size", source_row.micro_batch_size)
        divisor = selected_mbs * source_row.data_parallel
        if divisor <= 0 or selected_gbs % divisor != 0:
            raise SystemExit(
                "Selected batch shape is not divisible by micro_batch_size*data_parallel: "
                f"gbs={selected_gbs}, mbs={selected_mbs}, dp={source_row.data_parallel}"
            )

        extra_flags = list(source_row.extra_sbatch_flags)
        for item in _as_list(target_stage_cfg.get("extra_sbatch_flags", [])):
            extra_flags.append(str(item))
        target_seq_length = int(target_stage_cfg.get("seq_length", source_row.seq_length))
        target_token_budget = _positive_int_value(
            _first_scale_cfg_value(
                key="token_budget_tokens",
                scale_label=source_row.scale_label,
                sources=(target_stage_cfg, defaults),
                default=source_row.token_budget_tokens,
            )
        )
        target_train_iters = int(target_stage_cfg.get("train_iters", source_row.train_iters))
        if target_token_budget > 0:
            target_train_iters = _steps_for_tokens(
                target_token_budget,
                global_batch_size=selected_gbs,
                seq_length=target_seq_length,
            )
        target_save_interval = _positive_int_value(
            _first_scale_cfg_value(
                key="save_interval",
                scale_label=source_row.scale_label,
                sources=(target_stage_cfg, defaults),
                default=source_row.save_interval,
            )
        )
        target_save_interval_tokens = _positive_int_value(
            _first_scale_cfg_value(
                key="save_interval_tokens",
                scale_label=source_row.scale_label,
                sources=(target_stage_cfg, defaults),
            )
        )
        if target_save_interval <= 0 and target_save_interval_tokens > 0:
            target_save_interval = _steps_for_tokens(
                target_save_interval_tokens,
                global_batch_size=selected_gbs,
                seq_length=target_seq_length,
            )
        label = _promotion_variant_label(selection, source_row, suffix=label_suffix)
        promoted = replace(
            source_row,
            stage=promotion_stage,
            variant_label=label,
            run_id=f"{scaling_run_id(source_row.family, source_row.scale_label, source_row.num_gpus)}_{label}",
            global_batch_size=selected_gbs,
            micro_batch_size=selected_mbs,
            train_iters=target_train_iters,
            warmup_iters=int(target_stage_cfg.get("warmup_iters", source_row.warmup_iters)),
            log_interval=int(target_stage_cfg.get("log_interval", source_row.log_interval)),
            eval_interval=int(target_stage_cfg.get("eval_interval", target_train_iters)),
            eval_iters=int(target_stage_cfg.get("eval_iters", source_row.eval_iters)),
            seq_length=target_seq_length,
            token_budget_tokens=target_token_budget,
            save_interval=target_save_interval,
            time_limit=str(target_stage_cfg.get("time", source_row.time_limit)),
            extra_sbatch_flags=_dedupe_ordered(extra_flags),
            preflight_cuda=bool(launch_cfg.get("preflight_cuda", source_row.preflight_cuda)),
            srun_args=tuple(str(item) for item in launch_cfg.get("srun_args", source_row.srun_args) if str(item).strip()),
            nsys_profile=bool(launch_cfg.get("nsys_profile", source_row.nsys_profile)),
            nsys_bin=str(launch_cfg.get("nsys_bin", source_row.nsys_bin)).strip(),
            nsys_output_dir=str(launch_cfg.get("nsys_output_dir", source_row.nsys_output_dir)).strip(),
            nsys_trace=tuple(str(item) for item in _as_list(launch_cfg.get("nsys_trace", source_row.nsys_trace)) if str(item).strip()),
            nsys_extra_args=tuple(str(item) for item in _as_list(launch_cfg.get("nsys_extra_args", source_row.nsys_extra_args)) if str(item).strip()),
            batch_autotune_group="",
            batch_autotune_kind="",
            batch_autotune_target_mfu_pct=0.0,
            batch_autotune_promotion_mfu_pct=0.0,
            batch_autotune_max_reserved_gb=0.0,
            batch_autotune_throughput_tolerance_pct=0.0,
            pipeline_start_at=str(target_stage_cfg.get("pipeline_start_at", source_row.pipeline_start_at)).strip()
            or source_row.pipeline_start_at,
            pipeline_stop_after=str(target_stage_cfg.get("pipeline_stop_after", source_row.pipeline_stop_after)).strip()
            or source_row.pipeline_stop_after,
        )
        plans.append(PromotionPlan(source_row=source_row, row=promoted, selection=dict(selection)))
    return plans


def _promotion_manifest_row(plan: PromotionPlan, *, row_root: Path, config_path: Path | None, status: str, exit_code: int | str) -> dict[str, Any]:
    row = plan.row
    selection = plan.selection
    return {
        "source_stage": plan.source_row.stage,
        "promotion_stage": row.stage,
        "family": row.family,
        "scale_label": row.scale_label,
        "num_experts": row.num_experts,
        "num_gpus": row.num_gpus,
        "source_variant_label": plan.source_row.variant_label,
        "selected_variant_label": selection.get("selected_variant_label", ""),
        "promoted_variant_label": row.variant_label,
        "run_id": row.run_id,
        "global_batch_size": row.global_batch_size,
        "micro_batch_size": row.micro_batch_size,
        "train_iters": row.train_iters,
        "token_budget_tokens": row.token_budget_tokens,
        "save_interval": row.save_interval,
        "warmup_iters": row.warmup_iters,
        "selected_mfu_pct": selection.get("selected_mfu_pct", ""),
        "selected_median_tokens_per_second": selection.get("selected_median_tokens_per_second", ""),
        "selected_max_reserved_gb": selection.get("selected_max_reserved_gb", ""),
        "selection_decision": selection.get("decision", ""),
        "selection_next_action": selection.get("next_action", ""),
        "row_root": str(row_root),
        "config_path": str(config_path) if config_path is not None else "",
        "status": status,
        "exit_code": exit_code,
    }


def _write_promotion_outputs(
    *,
    output_root: Path,
    promotion_stage: str,
    selection_path: Path,
    manifest_rows: list[dict[str, Any]],
) -> None:
    analysis_root = output_root / "analysis"
    _write_csv(analysis_root / f"{promotion_stage}_selected_production_runs.csv", manifest_rows)
    payload = {
        "schema_version": 1,
        "kind": "selected_production_runs",
        "selection_path": str(selection_path),
        "promotion_stage": promotion_stage,
        "runs": manifest_rows,
    }
    (analysis_root / f"{promotion_stage}_selected_production_runs.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )


def _promote_selected_rows(
    *,
    config_path: Path,
    base_profile_name: str,
    matrix: dict[str, Any],
    source_rows: list[ProbeRow],
    output_root: Path,
    promotion_output_root: Path,
    promotion_stage: str,
    label_suffix: str,
    require_target: bool,
    require_promotion: bool,
    promotion_groups: set[str],
    promotion_limit: int,
    dry_run: bool,
    force: bool,
    submit_only: bool,
    parallelism: int,
) -> int:
    _aggregate(output_root)
    selection_path = output_root / "analysis" / "batch_autotune_selection.csv"
    selections = _read_csv_rows(selection_path)
    if not selections:
        raise SystemExit(f"No batch-autotune selections found at {selection_path}")
    if promotion_groups:
        selections = [
            selection
            for selection in selections
            if str(selection.get("batch_autotune_group", "")).strip() in promotion_groups
        ]
        if not selections:
            raise SystemExit(f"No selected rows matched --promotion-group filters: {sorted(promotion_groups)}")
    plans = _promoted_selection_plans(
        matrix=matrix,
        source_rows=source_rows,
        selections=selections,
        promotion_stage=promotion_stage,
        label_suffix=label_suffix,
        require_target=require_target,
        require_promotion=require_promotion,
    )
    if not plans:
        raise SystemExit(
            "No selected rows were eligible for promotion. "
            "Check selected_status, selected_memory_risky, and target/promotion gates."
        )
    if promotion_limit > 0:
        plans = plans[:promotion_limit]

    manifest_rows: list[dict[str, Any]] = []

    def run_promotion(plan: PromotionPlan) -> dict[str, Any]:
        row = plan.row
        config_out, profile_name, row_root = _materialize_config(
            config_path=config_path,
            base_profile_name=base_profile_name,
            output_root=promotion_output_root,
            matrix=matrix,
            row=row,
        )
        existing = row_root / "probe_result.json"
        if existing.exists() and not force:
            try:
                existing_result = json.loads(existing.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                existing_result = {}
            status = str(existing_result.get("status", "existing"))
            exit_code: int | str = existing_result.get("exit_code", "")
            return _promotion_manifest_row(plan, row_root=row_root, config_path=config_out, status=status, exit_code=exit_code)

        print(f"[PROMOTE] stage={row.stage} run={row.run_id} gpus={row.num_gpus} config={config_out}")
        peak_tflops_per_gpu = _peak_tflops_per_gpu(matrix, row.stage)
        exit_code = _run_pipeline(
            config_path=config_out,
            profile_name=profile_name,
            row=row,
            row_root=row_root,
            dry_run=dry_run,
            force=force,
            submit_only=submit_only,
        )
        if dry_run:
            result = {
                "run_id": row.run_id,
                "stage": row.stage,
                "family": row.family,
                "scale_label": row.scale_label,
                "variant_label": row.variant_label,
                "num_gpus": row.num_gpus,
                "exit_code": exit_code,
                "status": "dry_run",
                "row_root": str(row_root),
            }
            (row_root / "probe_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            status = "dry_run"
        else:
            metrics = {"submission_mode": "submit_only"} if submit_only else _summarize(
                row,
                row_root,
                peak_tflops_per_gpu=peak_tflops_per_gpu,
            )
            result = _write_result(row, row_root, exit_code, metrics, matrix, peak_tflops_per_gpu=peak_tflops_per_gpu)
            status = str(result.get("status", ""))
        return _promotion_manifest_row(plan, row_root=row_root, config_path=config_out, status=status, exit_code=exit_code)

    if parallelism == 1:
        for plan in plans:
            manifest_rows.append(run_promotion(plan))
    else:
        with ThreadPoolExecutor(max_workers=parallelism) as pool:
            futures = [pool.submit(run_promotion, plan) for plan in plans]
            for future in as_completed(futures):
                manifest_rows.append(future.result())
    manifest_rows.sort(key=lambda row: str(row.get("run_id", "")))
    _write_promotion_outputs(
        output_root=promotion_output_root,
        promotion_stage=promotion_stage,
        selection_path=selection_path,
        manifest_rows=manifest_rows,
    )
    _aggregate(promotion_output_root)
    print(
        f"[PROMOTE_OK] selected={len(plans)} "
        f"manifest={promotion_output_root / 'analysis' / f'{promotion_stage}_selected_production_runs.csv'}"
    )
    return 0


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
            "median_tokens_per_second_per_gpu": row.get("median_tokens_per_second_per_gpu", ""),
            "proposal_mfu_pct_of_peak": row.get("proposal_mfu_pct_of_peak", ""),
            "promotion_mfu_pct_of_peak": _mfu_field_value(row, "promotion_mfu_pct_of_peak"),
            "proposal_mfu_gap_to_gate_factor": row.get("proposal_mfu_gap_to_gate_factor", ""),
            "megatron_mfu_pct_of_peak": row.get("megatron_mfu_pct_of_peak", row.get("mean_mfu_pct_of_peak", "")),
            "estimated_5_5b_wall_hours": row.get("estimated_5_5b_wall_hours", ""),
            "estimated_5_5b_gpu_hours": row.get("estimated_5_5b_gpu_hours", ""),
            "estimated_12b_gpu_hours": row.get("estimated_12b_gpu_hours", ""),
            "estimated_100b_gpu_hours": row.get("estimated_100b_gpu_hours", ""),
            "status": row.get("status", ""),
        }
        for row in rows
    ]
    _write_csv(aggregate_root / "training_time_estimates.csv", estimates)
    profile_rows = [
        {
            "run_id": row.get("run_id", ""),
            "family": row.get("family", ""),
            "scale_label": row.get("scale_label", ""),
            "variant_label": row.get("variant_label", ""),
            "num_experts": row.get("num_experts", ""),
            "num_gpus": row.get("num_gpus", ""),
            "global_batch_size": row.get("global_batch_size", ""),
            "micro_batch_size": row.get("micro_batch_size", ""),
            "mean_mfu_pct_of_peak": row.get("mean_mfu_pct_of_peak", ""),
            "median_tokens_per_second": row.get("median_tokens_per_second", ""),
            "max_reserved_gb": row.get("max_reserved_gb", ""),
            "projection_token_budget_tokens": row.get("projection_token_budget_tokens", ""),
            "projected_wall_hours": row.get("projected_wall_hours", ""),
            "projected_gpu_hours": row.get("projected_gpu_hours", ""),
            "nsys_status": row.get("nsys_status", ""),
            "nsys_top_phase": row.get("nsys_top_phase", ""),
            "nsys_top_phase_pct": row.get("nsys_top_phase_pct", ""),
            "nsys_phase_communication_pct": row.get("nsys_phase_communication_pct", ""),
            "nsys_phase_dispatch_permute_pct": row.get("nsys_phase_dispatch_permute_pct", ""),
            "nsys_phase_attention_pct": row.get("nsys_phase_attention_pct", ""),
            "nsys_phase_expert_gemm_pct": row.get("nsys_phase_expert_gemm_pct", ""),
            "nsys_phase_te_gemm_pct": row.get("nsys_phase_te_gemm_pct", ""),
            "nsys_phase_optimizer_pct": row.get("nsys_phase_optimizer_pct", ""),
            "nsys_report_path": row.get("nsys_report_path", ""),
            "nsys_summary_dir": row.get("nsys_summary_dir", ""),
            "nsys_recommendations": row.get("nsys_recommendations", ""),
            "status": row.get("status", ""),
        }
        for row in rows
        if str(row.get("nsys_status", "")).strip()
        or str(row.get("projection_token_budget_tokens", "")).strip()
    ]
    _write_csv(aggregate_root / "a40_ab_ladder_profile_summary.csv", profile_rows)
    _write_mfu_rankings(aggregate_root, rows)
    _write_architecture_calibration_summary(aggregate_root, rows)
    _write_batch_autotune_selection(aggregate_root, rows)
    _write_promotion_report(aggregate_root / "promotion_report.md", rows)
    _write_charts(aggregate_root, rows)


def _write_promotion_report(path: Path, rows: list[dict[str, Any]]) -> None:
    non_diag_rows = [row for row in rows if str(row.get("stage", "")) != "launch_diag"]
    ok_rows = [row for row in non_diag_rows if row.get("status") == "ok"]
    ok_rows.sort(key=lambda row: float(row.get("estimated_12b_gpu_hours", "") or 1e30))
    promoted = [
        row
        for row in ok_rows
        if str(row.get("promotion_status", "")) == "promote"
        or _promotion_mfu_pct(row) >= float(row.get("mfu_gate_pct", "") or 30.0)
    ]
    promoted.sort(key=_promotion_mfu_pct, reverse=True)
    hardware_labels = sorted({str(row.get("hardware", "")).strip() for row in rows if str(row.get("hardware", "")).strip()})
    hardware_text = ", ".join(hardware_labels) if hardware_labels else "unspecified"
    peak_values = sorted({str(row.get("peak_tflops_per_gpu", "")).strip() for row in rows if str(row.get("peak_tflops_per_gpu", "")).strip()})
    peak_text = ", ".join(peak_values) if peak_values else "312.0"
    gate_values = sorted({str(row.get("mfu_gate_pct", "")).strip() for row in rows if str(row.get("mfu_gate_pct", "")).strip()})
    gate_text = ", ".join(gate_values) if gate_values else "30.0"
    lines = [
        "# Throughput Scaling Promotion Report",
        "",
        f"Generated rows: {len(rows)} (excluding {len(rows) - len(non_diag_rows)} launch_diag)",
        f"Passing rows: {len(ok_rows)}",
        f"Hardware: {hardware_text}",
        f"MFU denominator TFLOP/s/GPU: {peak_text}",
        f"MFU promotion gate: {gate_text}% of configured hardware peak",
        "Promotion MFU formula: 6 * estimated_active_params * tokens/s/GPU / peak_flops",
        f"Promoted rows: {len(promoted)}",
        "",
        "## MFU Gate Passes",
        "",
        "| family | scale | GPUs | proposal MFU % | proposal TFLOP/s/GPU | Megatron TFLOP/s/GPU | tok/s | est 12B GPU-h |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if promoted:
        for row in promoted[:20]:
            lines.append(
                "| {family} | {scale}{variant} | {gpus} | {mfu} | {proposal_tflops} | {megatron_tflops} | {tok_s} | {hours} |".format(
                    family=row.get("family", ""),
                    scale=row.get("scale_label", ""),
                    variant=f" ({row.get('variant_label')})" if row.get("variant_label") else "",
                    gpus=row.get("num_gpus", ""),
                    mfu=_mfu_field_value(row, "promotion_mfu_pct_of_peak"),
                    proposal_tflops=_mfu_field_value(row, "promotion_model_tflops_per_gpu"),
                    megatron_tflops=row.get("megatron_model_tflops_per_gpu", row.get("mean_model_tflops_per_gpu", "")),
                    tok_s=row.get("median_tokens_per_second", ""),
                    hours=row.get("estimated_12b_gpu_hours", ""),
                )
            )
    else:
        lines.append("| none |  |  |  |  |  |  |  |")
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
        "| family | status | best scale | variant | GPUs | proposal MFU % | blocker | next action |",
        "| --- | --- | --- | --- | ---: | ---: | --- | --- |",
    ])
    for family in sorted({str(row.get("family", "")) for row in rows if str(row.get("family", "")).strip()}):
        fam_rows = [row for row in rows if row.get("family") == family]
        fam_ok = [row for row in fam_rows if row.get("status") == "ok"]
        best = max(fam_ok, key=_promotion_mfu_pct, default={})
        best_mfu = _promotion_mfu_pct(best) if best else 0.0
        blockers: dict[str, int] = {}
        for row in fam_rows:
            status = str(row.get("status", ""))
            if status != "ok":
                blockers[status] = blockers.get(status, 0) + 1
        blocker = max(blockers, key=blockers.get) if blockers else ""
        gate = float(best.get("mfu_gate_pct", "") or 30.0) if best else 30.0
        tune_gate = max(0.0, gate - 5.0)
        if best_mfu >= gate:
            status = "promote"
            action = "real-data confirmation"
        elif best_mfu >= tune_gate:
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
                mfu=_mfu_field_value(best, "promotion_mfu_pct_of_peak"),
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
    parser.add_argument(
        "--rerun-status",
        action="append",
        default=[],
        help="Rerun existing rows whose probe_result.json status matches this value. May be comma-separated or repeated.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--submit-only",
        action="store_true",
        help="Submit generated row jobs with pipeline.run --submit-chain and do not poll for completion.",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Do not launch jobs; resummarize existing row logs and rewrite probe_result.json/analysis.",
    )
    parser.add_argument(
        "--promote-selected",
        action="store_true",
        help=(
            "Read analysis/batch_autotune_selection.csv for --stage, materialize fixed selected rows "
            "under --promotion-stage, and run or submit those locked production rows."
        ),
    )
    parser.add_argument(
        "--promotion-stage",
        default="",
        help="Matrix stage whose stage-level settings should be used for promoted locked production rows.",
    )
    parser.add_argument(
        "--promotion-output-root",
        type=Path,
        default=None,
        help="Output root for promoted rows. Defaults to --output-root.",
    )
    parser.add_argument(
        "--promotion-label-suffix",
        default="locked",
        help="Suffix added to promoted variant labels, e.g. group_locked_gbs128_mbs16.",
    )
    parser.add_argument(
        "--promotion-group",
        action="append",
        default=[],
        help=(
            "Only promote selected rows whose batch_autotune_group matches this value. "
            "May be comma-separated or repeated."
        ),
    )
    parser.add_argument(
        "--promotion-limit",
        type=int,
        default=0,
        help="Promote at most this many selected rows after filtering. 0 means no limit.",
    )
    parser.add_argument(
        "--promotion-require-target",
        action="store_true",
        help="Only promote selections that met their target MFU gate.",
    )
    parser.add_argument(
        "--promotion-require-promotion",
        action="store_true",
        help="Only promote selections that met their stricter promotion MFU gate.",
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
    rows = _build_rows(matrix, args.stage, max_gpus=max(1, int(args.max_gpus)))
    if args.limit > 0 and not args.promote_selected:
        rows = rows[: args.limit]
    manifest_path = output_root / f"{args.stage}_planned_rows.csv"
    _write_csv(
        manifest_path,
        [
            _metadata_with_row_experts(as_metadata_row(row.family, row.scale_label), row.num_experts) | row.__dict__
            for row in rows
        ],
    )
    print(f"[PLAN] rows={len(rows)} manifest={manifest_path}")

    if args.promote_selected:
        promotion_output_root = args.promotion_output_root or output_root
        if not promotion_output_root.is_absolute():
            promotion_output_root = REPO_ROOT / promotion_output_root
        promotion_output_root.mkdir(parents=True, exist_ok=True)
        return _promote_selected_rows(
            config_path=config_path,
            base_profile_name=args.base_profile,
            matrix=matrix,
            source_rows=rows,
            output_root=output_root,
            promotion_output_root=promotion_output_root,
            promotion_stage=str(args.promotion_stage).strip(),
            label_suffix=str(args.promotion_label_suffix),
            require_target=bool(args.promotion_require_target),
            require_promotion=bool(args.promotion_require_promotion),
            promotion_groups={
                group.strip()
                for raw in args.promotion_group
                for group in str(raw).split(",")
                if group.strip()
            },
            promotion_limit=max(0, int(args.promotion_limit)),
            dry_run=bool(args.dry_run),
            force=bool(args.force),
            submit_only=bool(args.submit_only),
            parallelism=max(1, int(args.parallelism)),
        )

    rerun_statuses = {
        status.strip()
        for raw in args.rerun_status
        for status in str(raw).split(",")
        if status.strip()
    }

    def run_row(row: ProbeRow) -> tuple[ProbeRow, dict[str, Any]]:
        if args.collect_only:
            row_root = _row_root(output_root, row)
            row_root.mkdir(parents=True, exist_ok=True)
            existing = row_root / "probe_result.json"
            existing_result: dict[str, Any] = {}
            if existing.exists():
                existing_result = json.loads(existing.read_text(encoding="utf-8"))
            peak_tflops_per_gpu = _peak_tflops_per_gpu(matrix, row.stage)
            metrics = _summarize(row, row_root, peak_tflops_per_gpu=peak_tflops_per_gpu)
            slurm_exit = _slurm_exit_code(row_root)
            if slurm_exit is None and not metrics and existing_result.get("status") == "submitted":
                return row, existing_result
            if slurm_exit is not None:
                exit_code = slurm_exit
            elif metrics:
                exit_code = 0
            else:
                exit_code = int(existing_result.get("exit_code", 1) or 1)
            result = _write_result(row, row_root, exit_code, metrics, matrix, peak_tflops_per_gpu=peak_tflops_per_gpu)
            return row, result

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
        peak_tflops_per_gpu = _peak_tflops_per_gpu(matrix, row.stage)
        exit_code = _run_pipeline(
            config_path=config_out,
            profile_name=profile_name,
            row=row,
            row_root=row_root,
            dry_run=args.dry_run,
            force=args.force,
            submit_only=args.submit_only,
        )
        if args.dry_run:
            result = {
                "run_id": row.run_id,
                "stage": row.stage,
                "family": row.family,
                "scale_label": row.scale_label,
                "variant_label": row.variant_label,
                "num_gpus": row.num_gpus,
                "exit_code": exit_code,
                "status": "dry_run",
                "row_root": str(row_root),
            }
            (row_root / "probe_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            return row, result
        if args.submit_only:
            metrics = {"submission_mode": "submit_only"}
        else:
            metrics = _summarize(row, row_root, peak_tflops_per_gpu=peak_tflops_per_gpu)
        result = _write_result(row, row_root, exit_code, metrics, matrix, peak_tflops_per_gpu=peak_tflops_per_gpu)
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
