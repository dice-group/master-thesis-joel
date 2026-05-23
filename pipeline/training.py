#!/usr/bin/env python3
"""Megatron Bridge training command helpers."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from .runtime import _abs, _build_run_label, _deep_merge
from .tokenizer_manifest import resolve_tokenized_entry

if TYPE_CHECKING:
    from .context import PipelineContext
    from .executor import Executor


_BRIDGE_BACKENDS = {"megatron_bridge", "bridge"}


def _as_positive_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    parsed = int(value)
    return parsed if parsed > 0 else None


def _resolve_train_iters(*, train: dict[str, Any], common: dict[str, Any], global_batch_size: int, seq_length: int) -> int:
    token_budget = _as_positive_int(
        train.get(
            "token_budget_tokens",
            train.get("token_budget", common.get("token_budget_tokens", common.get("token_budget"))),
        )
    )
    if token_budget is not None:
        tokens_per_iter = max(1, int(global_batch_size) * int(seq_length))
        return max(1, (token_budget + tokens_per_iter - 1) // tokens_per_iter)
    return int(train.get("train_iters", train.get("max_steps", common.get("train_iters", 10))) or 10)


def _is_bridge_backend(common: dict[str, Any], run_cfg: dict[str, Any]) -> bool:
    backend = str(run_cfg.get("backend", common.get("backend", "megatron_bridge"))).strip().lower()
    return backend in _BRIDGE_BACKENDS


def _bridge_training_cmd(
    *,
    repo_root: Path,
    env: dict[str, str],
    output_dir: Path,
    run_cfg: dict[str, Any],
    common: dict[str, Any],
    tokenized_path: Path,
) -> tuple[list[str], dict[str, str]]:
    env = dict(env)
    bridge_root = _abs(repo_root, str(common.get("bridge_root", "external/Megatron-Bridge")))
    train = _deep_merge(common.get("train", {}), run_cfg.get("train", {}))
    eval_cfg = _deep_merge(common.get("eval", {}), run_cfg.get("eval", {}))

    recipe = str(run_cfg.get("recipe", common.get("recipe", "vanilla_gpt_pretrain_config")))
    dataset = str(run_cfg.get("dataset", common.get("dataset", "llm-pretrain")))
    nproc_per_node = int(run_cfg.get("nproc_per_node", common.get("nproc_per_node", 1)))
    nnodes = int(run_cfg.get("nnodes", common.get("nnodes", 1)))
    seq_length = int(run_cfg.get("seq_length", common.get("seq_length", train.get("seq_length", 512))))
    global_batch_size = int(train.get("global_batch_size", train.get("global_batch", 4)))
    micro_batch_size = int(train.get("micro_batch_size", train.get("micro_batch", 1)))
    train_iters = _resolve_train_iters(
        train=train,
        common=common,
        global_batch_size=global_batch_size,
        seq_length=seq_length,
    )
    eval_interval = int(eval_cfg.get("eval_interval", eval_cfg.get("eval_steps", max(1, train_iters))))
    eval_iters = int(eval_cfg.get("eval_iters", 1))
    log_interval = int(train.get("log_interval", train.get("logging_steps", 1)))

    cmd = [
        "python",
        str(repo_root / "pipeline_tools" / "run_megatron_bridge_training.py"),
        "--bridge-root",
        str(bridge_root),
        "--output-dir",
        str(output_dir),
        "--recipe",
        recipe,
        "--dataset",
        dataset,
        "--nproc-per-node",
        str(nproc_per_node),
        "--nnodes",
        str(nnodes),
        "--seq-length",
        str(seq_length),
        "--train-iters",
        str(train_iters),
        "--eval-interval",
        str(eval_interval),
        "--eval-iters",
        str(eval_iters),
        "--global-batch-size",
        str(global_batch_size),
        "--micro-batch-size",
        str(micro_batch_size),
        "--log-interval",
        str(log_interval),
        "--launcher",
        str(run_cfg.get("launcher", common.get("launcher", "uv"))),
        "--python-executable",
        str(run_cfg.get("python_executable", common.get("python_executable", "python"))),
    ]
    save_interval = _as_positive_int(
        train.get(
            "save_interval",
            train.get(
                "save_interval_iters",
                common.get("save_interval", common.get("save_interval_iters")),
            ),
        )
    )
    if save_interval is not None:
        cmd.extend(["--save-interval", str(save_interval)])
    launch_cfg = _deep_merge(common.get("launch", {}), run_cfg.get("launch", {}))
    if bool(launch_cfg.get("preflight_cuda", False)):
        cmd.append("--preflight-cuda")
    if bool(launch_cfg.get("nsys_profile", False)):
        cmd.append("--nsys-profile")
        nsys_output_dir = str(launch_cfg.get("nsys_output_dir", "")).strip()
        if nsys_output_dir:
            cmd.extend(["--nsys-output-dir", nsys_output_dir])
        nsys_trace = launch_cfg.get("nsys_trace", [])
        if isinstance(nsys_trace, list) and nsys_trace:
            cmd.extend(["--nsys-trace", ",".join(str(item) for item in nsys_trace if str(item).strip())])
        elif str(nsys_trace).strip():
            cmd.extend(["--nsys-trace", str(nsys_trace).strip()])
        nsys_capture_range = str(launch_cfg.get("nsys_capture_range", "")).strip()
        if nsys_capture_range:
            cmd.extend(["--nsys-capture-range", nsys_capture_range])
        nsys_capture_range_end = str(launch_cfg.get("nsys_capture_range_end", "")).strip()
        if nsys_capture_range_end:
            cmd.extend(["--nsys-capture-range-end", nsys_capture_range_end])
        nsys_extra_args = launch_cfg.get("nsys_extra_args", [])
        if isinstance(nsys_extra_args, list):
            for item in nsys_extra_args:
                if str(item).strip():
                    cmd.append(f"--nsys-extra-arg={item}")
    srun_args = launch_cfg.get("srun_args", [])
    if isinstance(srun_args, list):
        for item in srun_args:
            if str(item).strip():
                cmd.append(f"--srun-arg={item}")

    hf_path = str(run_cfg.get("hf_path", common.get("hf_path", ""))).strip()
    if hf_path:
        cmd.extend(["--hf-path", hf_path])

    tokenized_entry = resolve_tokenized_entry(tokenized_path, common, run_cfg)
    if dataset == "llm-pretrain":
        data_manifest = tokenized_path / "megatron_data_manifest.json"
        if tokenized_entry is not None:
            data_manifest = Path(str(tokenized_entry["data_manifest"]))
        cmd.extend(["--data-manifest", str(data_manifest)])

    for source in (common.get("overrides", []), run_cfg.get("overrides", [])):
        if isinstance(source, list):
            for override in source:
                cmd.extend(["--extra-override", str(override)])

    if tokenized_entry is not None:
        tokenizer_type = str(tokenized_entry.get("tokenizer_type", "HuggingFaceTokenizer"))
        tokenizer_model = str(tokenized_entry.get("tokenizer_model", ""))
        trust_remote_code = bool(tokenized_entry.get("trust_remote_code", False))
        vocab_size = int(tokenized_entry.get("vocab_size", 0) or 0)
        if not tokenizer_model:
            raise SystemExit(f"Tokenized manifest entry for run {run_cfg.get('id', '')} is missing tokenizer_model")
        cmd.extend(["--extra-override", f"tokenizer.tokenizer_type={tokenizer_type}"])
        cmd.extend(["--extra-override", f"tokenizer.tokenizer_model={tokenizer_model}"])
        if trust_remote_code:
            cmd.extend(["--extra-override", "+tokenizer.hf_tokenizer_kwargs.trust_remote_code=true"])
        if vocab_size > 0:
            cmd.extend(["--extra-override", f"tokenizer.vocab_size={vocab_size}"])
            cmd.extend(["--extra-override", f"model.vocab_size={vocab_size}"])

    extra_env = _deep_merge(common.get("env", {}), run_cfg.get("env", {}))
    if isinstance(extra_env, dict):
        for key, value in extra_env.items():
            env[str(key)] = str(value)
    return cmd, env


def describe_run_tokenization(
    *,
    tokenized_path: Path,
    run_cfg: dict[str, Any],
    common: dict[str, Any],
) -> dict[str, Any] | None:
    return resolve_tokenized_entry(tokenized_path, common, run_cfg)


def build_training_cmd(
    *,
    repo_root: Path,
    env: dict[str, str],
    output_dir: Path,
    run_cfg: dict[str, Any],
    common: dict[str, Any],
    language_map_path: Path,
    tokenized_path: Path,
    run_name: str,
) -> tuple[list[str], dict[str, str]]:
    """Build a Megatron Bridge training command without executing it."""
    del language_map_path, run_name
    if not _is_bridge_backend(common, run_cfg):
        kind = str(run_cfg.get("kind", ""))
        raise SystemExit(f"Unsupported training backend/kind in this repo: {kind!r}")
    return _bridge_training_cmd(
        repo_root=repo_root,
        env=env,
        output_dir=output_dir,
        run_cfg=run_cfg,
        common=common,
        tokenized_path=tokenized_path,
    )


def resolve_training_stage_config(ctx: "PipelineContext") -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    train_cfg_for_stage = dict(ctx.train_cfg)
    runs = [dict(run) for run in train_cfg_for_stage.get("runs", [])]
    if not runs and bool(train_cfg_for_stage.get("enabled", True)):
        raise SystemExit("training.enabled=true requires at least one entry in training.runs")
    for run in runs:
        if not _is_bridge_backend(train_cfg_for_stage, run):
            kind = str(run.get("kind", ""))
            raise SystemExit(f"Unsupported training run for Megatron study: {kind!r}")
    return train_cfg_for_stage, str(train_cfg_for_stage.get("recipe", "")), runs


def describe_training_run(
    ctx: "PipelineContext",
    *,
    run: dict[str, Any],
    train_cfg_for_stage: dict[str, Any],
) -> tuple[str, str, Path, Path]:
    run_id = str(run["id"])
    run_name_label = _build_run_label(ctx.base_run_label, run, default_num_experts=1)
    output_dir = ctx.train_root / run_id
    log_dir = ctx.logs_root / "train_runs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{run_name_label}.train.log"
    return run_id, run_name_label, output_dir, log_path


def run_training_variant(
    *,
    repo_root: Path,
    env: dict[str, str],
    output_dir: Path,
    run_cfg: dict[str, Any],
    common: dict[str, Any],
    language_map_path: Path,
    tokenized_path: Path,
    run_name: str,
    log_path: Path,
    dry_run: bool,
    executor: "Executor",
) -> None:
    cmd, run_env = build_training_cmd(
        repo_root=repo_root,
        env=env,
        output_dir=output_dir,
        run_cfg=run_cfg,
        common=common,
        language_map_path=language_map_path,
        tokenized_path=tokenized_path,
        run_name=run_name,
    )
    executor.run(cmd, run_env, dry_run, log_path)
