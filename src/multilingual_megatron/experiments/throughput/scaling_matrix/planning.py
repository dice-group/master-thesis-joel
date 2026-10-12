"""Matrix schema, row planning, topology, and batch-autotune expansion."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from multilingual_megatron.pipeline.backends.megatron_bridge.scaling_registry import (
    ARCHITECTURE_FAMILIES,
    SCALE_SPECS,
    as_metadata_row,
    run_id as scaling_run_id,
)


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
    extra_overrides: tuple[str, ...]
    extra_env: tuple[tuple[str, str | None], ...]
    extra_sbatch_flags: tuple[str, ...]
    preflight_cuda: bool
    srun_args: tuple[str, ...]
    nsys_profile: bool
    nsys_bin: str
    nsys_output_dir: str
    nsys_trace: tuple[str, ...]
    nsys_extra_args: tuple[str, ...]
    throughput_window_size: int = 0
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
        or metadata.get("scaling_num_experts", 0)
        or metadata.get("scaling_default_experts", 0)
    )


def _effective_num_experts(metadata: dict[str, Any], overrides: list[Any]) -> int:
    if str(metadata.get("family", "")) == "scaling_dense":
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
    if row.get("family") == "scaling_switch_moe" and num_experts > 0:
        hidden = int(row["hidden_size"])
        layers = int(row["num_layers"])
        vocab_size = int(row.get("vocab_size", 64_000))
        embedding = vocab_size * hidden
        row["scaling_num_experts"] = num_experts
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
                        throughput_window_size = 0
                        for source in (defaults.get("env", {}), stage_cfg.get("env", {}), variant.get("env", {})):
                            if isinstance(source, dict) and source.get("BRIDGE_THROUGHPUT_WINDOW_SIZE") not in (None, ""):
                                try:
                                    throughput_window_size = int(str(source.get("BRIDGE_THROUGHPUT_WINDOW_SIZE")).strip())
                                except ValueError:
                                    throughput_window_size = 0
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
                                nsys_extra_args=tuple(str(item) for item in _as_list(launch_cfg.get("nsys_extra_args", [])) if str(item).strip()),
                                throughput_window_size=throughput_window_size,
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
