"""Scaling-row config materialization and pipeline execution."""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from multilingual_megatron.repo import find_repo_root
from multilingual_megatron.pipeline.runtime import (
    _deep_merge,
    _load_pipeline_config,
    _resolve_profile,
)
from multilingual_megatron.pipeline.backends.megatron_bridge.scaling_registry import (
    ARCHITECTURE_FAMILIES,
    as_metadata_row,
    recipe_name,
)
from multilingual_megatron.experiments.throughput.scaling_matrix.planning import (
    ProbeRow,
    _family_scoped_overrides,
    _metadata_with_row_experts,
    _render_templates,
    _stage_config,
)
from multilingual_megatron.experiments.throughput.scaling_matrix.results import (
    _peak_tflops_per_gpu,
    _row_nsys_bin,
)

REPO_ROOT = find_repo_root(Path(__file__))
SRC_ROOT = REPO_ROOT / "src"

def _pipeline_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{SRC_ROOT}:{REPO_ROOT}:{env.get('PYTHONPATH', '')}"
    return env

def _stage_output_dir(profile: dict[str, Any], key: str, fallback: str) -> str:
    value = profile.get(key, {})
    if isinstance(value, dict) and str(value.get("output_dir", "")).strip():
        return str(value["output_dir"])
    return fallback


def _base_training_overrides(profile: dict[str, Any]) -> list[str]:
    training = profile.get("training", {})
    overrides = training.get("overrides", []) if isinstance(training, dict) else []
    return [str(item) for item in overrides] if isinstance(overrides, list) else []


def _has_override_key(overrides: list[str], key: str) -> bool:
    prefix = f"{key}="
    return any(str(item).strip().startswith(prefix) for item in overrides)


def _override_key(item: str) -> str:
    return str(item).strip().split("=", 1)[0].strip()


def _dedupe_overrides_keep_last(overrides: list[str]) -> list[str]:
    """Resolve inherited recipe overrides deterministically.

    Matrices intentionally append study-owned values after a broad base
    profile.  Megatron reads the first duplicate in a few validation paths, so
    leaving both values can silently revive a stale base setting.  Retaining
    the last declaration makes the materialized profile match the matrix's
    explicit override precedence.
    """

    last_index = {
        _override_key(item): index
        for index, item in enumerate(overrides)
        if "=" in str(item)
    }
    return [
        item
        for index, item in enumerate(overrides)
        if "=" not in str(item) or last_index.get(_override_key(item)) == index
    ]


def _filter_overrides_for_family(overrides: list[str], family: str) -> list[str]:
    if family != "scaling_dense":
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
    scale_label: str,
    peak_tflops_per_gpu: float,
) -> dict[str, Any]:
    calibration: dict[str, Any] = {}
    for source in (defaults.get("training_calibration", {}), stage_cfg.get("training_calibration", {})):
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
    if base_gres.strip() == "gpu":
        return f"gpu:{gpus_per_node}"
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
    runtime_env = {}
    defaults = matrix.get("defaults", {}) if isinstance(matrix.get("defaults", {}), dict) else {}
    _apply_env_overrides(runtime_env, defaults.get("env", {}), row_root=row_root)
    _apply_env_overrides(runtime_env, stage_cfg.get("env", {}), row_root=row_root)
    _apply_env_overrides(runtime_env, dict(row.extra_env), row_root=row_root)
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
    training_overrides = _dedupe_overrides_keep_last(training_overrides)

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
        scale_label=row.scale_label,
        peak_tflops_per_gpu=_peak_tflops_per_gpu(matrix, row.stage),
    )
    if calibration_cfg:
        training_cfg["calibration"] = calibration_cfg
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
            "output_dir": _stage_output_dir(base_profile, "sample", str(row_root / "sampled")),
        },
        "tokenizer_training": {
            "output_dir": _stage_output_dir(base_profile, "tokenizer_training", str(row_root / "tokenizers")),
        },
        "tokenization": {
            "output_dir": _stage_output_dir(base_profile, "tokenization", str(row_root / "tokenized_megatron")),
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
    # A stage may add cluster-specific executor settings (modules, an absolute
    # environment, export policy).  Reapply the row layout afterwards so that
    # those settings cannot accidentally reset the requested GPU count or the
    # Slurm node/task flags for a multi-GPU probe.
    resolved_profile["executor"] = _resource_override(resolved_profile, row)
    resolved_runtime = resolved_profile.setdefault("runtime", {}).setdefault("env", {})
    if isinstance(resolved_runtime, dict):
        _apply_env_overrides(resolved_runtime, defaults.get("env", {}), row_root=row_root)
        _apply_env_overrides(resolved_runtime, stage_cfg.get("env", {}), row_root=row_root)
        _apply_env_overrides(resolved_runtime, dict(row.extra_env), row_root=row_root)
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
