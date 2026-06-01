from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..runtime import (
    _load_json,
    _run_stage_cmd,
    _save_stage_state,
    _should_skip_stage,
    _stage_log_path,
    _stage_signature,
)
from ...context import PipelineContext
from ...tokenizer_manifest import tokenizer_manifest_path


def _tokenizer_specs(ctx: PipelineContext) -> list[dict[str, Any]]:
    cfg = ctx.tokenizer_cfg
    specs = cfg.get("tokenizers", [])
    if not isinstance(specs, list) or not specs:
        return [
            {
                "id": "default",
                "base_model": str(ctx.tokenize_cfg.get("model_name", "")).strip(),
                "vocab_size": int(cfg.get("vocab_size", 32000)),
            }
        ]

    resolved: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(specs):
        if not isinstance(raw, dict):
            raise SystemExit(f"tokenizer_training.tokenizers[{index}] must be an object")
        tokenizer_id = str(raw.get("id", "")).strip()
        if not tokenizer_id:
            raise SystemExit(f"tokenizer_training.tokenizers[{index}].id must be set")
        if tokenizer_id in seen:
            raise SystemExit(f"duplicate tokenizer id in tokenizer_training.tokenizers: {tokenizer_id}")
        seen.add(tokenizer_id)
        spec = dict(raw)
        spec["id"] = tokenizer_id
        spec.setdefault("vocab_size", int(cfg.get("vocab_size", 32000)))
        spec.setdefault("mode", str(cfg.get("mode", "train_bpe")).strip() or "train_bpe")
        if str(spec["mode"]) in {"train_new", "copy_base"}:
            spec.setdefault("base_model", str(cfg.get("base_model", ctx.tokenize_cfg.get("model_name", ""))).strip())
        resolved.append(spec)
    return resolved


def _read_training_result(path: Path) -> dict[str, Any]:
    result_path = path / "tokenizer_training_result.json"
    if not result_path.exists():
        raise SystemExit(f"tokenizer_train: missing tokenizer result: {result_path}")
    return _load_json(result_path)


def _result_matches_request(
    result: dict[str, Any],
    *,
    mode: str,
    requested_vocab_size: int,
    text_key: str,
    max_samples: int,
    max_sample_fraction: float,
    spec: dict[str, Any],
    cfg: dict[str, Any],
) -> bool:
    expected_max_samples = max_samples if max_samples > 0 else None
    expected_max_sample_fraction = max_sample_fraction if max_sample_fraction > 0.0 else None
    if str(result.get("mode", "")) != mode:
        return False
    if int(result.get("requested_vocab_size", 0) or 0) != requested_vocab_size:
        return False
    if str(result.get("text_key", "")) != text_key:
        return False
    if result.get("max_samples") != expected_max_samples:
        return False
    if result.get("max_sample_fraction") != expected_max_sample_fraction:
        return False
    for key in ("normalizer", "pre_tokenizer", "unk_token", "bos_token", "eos_token", "pad_token"):
        expected = spec.get(key, cfg.get(key))
        if expected is not None and str(result.get(key, expected)) != str(expected):
            return False
    tokenizer_model = str(result.get("tokenizer_model", result.get("output_dir", ""))).strip()
    return bool(tokenizer_model) and Path(tokenizer_model).exists()


def stage_tokenizer_train(ctx: PipelineContext) -> None:
    if "tokenizer_train" not in ctx.active_stages or not bool(ctx.tokenizer_cfg.get("enabled", False)):
        return

    cfg = ctx.tokenizer_cfg
    specs = _tokenizer_specs(ctx)
    manifest_path = tokenizer_manifest_path(ctx)
    signature = _stage_signature(
        {
            "stage": "tokenizer_train",
            "cfg": cfg,
            "sample_manifest": str(ctx.sampled_manifest),
            "sample_shard_dir": str(ctx.sample_shard_dir),
        }
    )
    if _should_skip_stage(
        state_path=ctx.state_path,
        stage="tokenizer_train",
        signature=signature,
        expected_artifacts=[manifest_path],
        force_stages=ctx.force_stages,
        dry_run=ctx.args.dry_run,
    ):
        ctx.logger.info("[SKIP] tokenizer_train stage (cache hit)")
        return

    text_key = str(cfg.get("text_key", "text")).strip() or "text"
    max_samples = int(cfg.get("max_samples", 0) or 0)
    max_sample_fraction = float(cfg.get("max_sample_fraction", 0.0) or 0.0)
    local_files_only = bool(cfg.get("local_files_only", False))
    trust_remote_code = bool(cfg.get("trust_remote_code", False))
    default_fallback = str(cfg.get("fallback_base_model", "")).strip()
    default_allow_fallback = bool(cfg.get("allow_fallback", False))
    scratch_modes = {"train_bpe", "train_unigram"}

    trained: dict[str, Any] = {}
    pending_jobs: list[tuple[list[str], dict[str, str], Path]] = []
    pending_records: list[dict[str, Any]] = []
    parallel_jobs = bool(cfg.get("parallel_slurm_jobs", False))

    def _record_manifest_entry(record: dict[str, Any], result: dict[str, Any]) -> None:
        tokenizer_id = str(record["tokenizer_id"])
        mode = str(record["mode"])
        base_model = str(record["base_model"])
        fallback = str(record["fallback"])
        allow_fallback = bool(record["allow_fallback"])
        spec = record["spec"]
        special_tokens = record["special_tokens"]
        resolved_base_model = str(result.get("resolved_base_model", base_model)).strip()
        used_fallback = bool(result.get("used_fallback", False))
        if mode not in scratch_modes and (used_fallback or resolved_base_model != base_model) and not allow_fallback:
            raise SystemExit(
                f"tokenizer '{tokenizer_id}' resolved to '{resolved_base_model}' "
                f"instead of configured base_model '{base_model}'. "
                "Set allow_fallback=true only for explicit plumbing smokes."
            )
        requested_vocab_size = int(record["requested_vocab_size"])
        actual_vocab_size = int(result.get("vocab_size", requested_vocab_size))
        model_vocab_size = int(spec.get("model_vocab_size", cfg.get("model_vocab_size", requested_vocab_size)))
        trained[tokenizer_id] = {
            "id": tokenizer_id,
            "path": str(Path(str(result.get("tokenizer_model", ctx.tokenizers_dir / tokenizer_id))).resolve()),
            "tokenizer_type": str(
                spec.get(
                    "tokenizer_type",
                    result.get("tokenizer_type", ctx.tokenize_cfg.get("tokenizer_type", "HuggingFaceTokenizer")),
                )
            ),
            "family": str(spec.get("family", "")),
            "mode": mode,
            "normalizer": str(result.get("normalizer", spec.get("normalizer", cfg.get("normalizer", "")))),
            "pre_tokenizer": str(result.get("pre_tokenizer", spec.get("pre_tokenizer", cfg.get("pre_tokenizer", "")))),
            "special_tokens": result.get("special_tokens", special_tokens if isinstance(special_tokens, list) else []),
            "base_model": base_model,
            "resolved_base_model": resolved_base_model,
            "fallback_base_model": fallback,
            "allow_fallback": allow_fallback,
            "used_fallback": used_fallback,
            "trust_remote_code": bool(record["tokenizer_trust_remote_code"]),
            "requested_vocab_size": requested_vocab_size,
            "actual_vocab_size": actual_vocab_size,
            "vocab_size": model_vocab_size,
            "text_key": text_key,
            "max_samples": int(record["spec_max_samples"]) if int(record["spec_max_samples"]) > 0 else None,
            "max_sample_fraction": (
                float(record["spec_max_sample_fraction"])
                if float(record["spec_max_sample_fraction"]) > 0.0
                else None
            ),
        }

    for spec in specs:
        tokenizer_id = str(spec["id"])
        output_dir = ctx.tokenizers_dir / tokenizer_id
        mode = str(spec.get("mode", cfg.get("mode", "train_bpe"))).strip() or "train_bpe"
        base_model = str(spec.get("base_model", "")).strip()
        if mode not in scratch_modes and not base_model:
            raise SystemExit(f"tokenizer '{tokenizer_id}' is missing base_model")
        spec_max_samples = int(spec.get("max_samples", max_samples) or 0)
        spec_max_sample_fraction = float(spec.get("max_sample_fraction", max_sample_fraction) or 0.0)
        if spec_max_samples > 0 and spec_max_sample_fraction > 0.0:
            raise SystemExit(
                f"tokenizer '{tokenizer_id}' sets both max_samples and max_sample_fraction; choose one"
            )
        requested_vocab_size = int(spec.get("vocab_size", cfg.get("vocab_size", 32000)))
        fallback = str(spec.get("fallback_base_model", default_fallback)).strip()
        allow_fallback = bool(spec.get("allow_fallback", default_allow_fallback))
        tokenizer_trust_remote_code = trust_remote_code or bool(spec.get("trust_remote_code", False))
        special_tokens = spec.get("special_tokens", cfg.get("special_tokens", []))
        if isinstance(special_tokens, str):
            special_tokens = [item.strip() for item in special_tokens.split(",") if item.strip()]
        record = {
            "tokenizer_id": tokenizer_id,
            "mode": mode,
            "base_model": base_model,
            "fallback": fallback,
            "allow_fallback": allow_fallback,
            "spec": spec,
            "special_tokens": special_tokens,
            "requested_vocab_size": requested_vocab_size,
            "spec_max_samples": spec_max_samples,
            "spec_max_sample_fraction": spec_max_sample_fraction,
            "tokenizer_trust_remote_code": tokenizer_trust_remote_code,
        }

        result: dict[str, Any] | None = None
        result_path = output_dir / "tokenizer_training_result.json"
        if not ctx.args.dry_run and result_path.exists():
            result = _read_training_result(output_dir)
            if _result_matches_request(
                result,
                mode=mode,
                requested_vocab_size=requested_vocab_size,
                text_key=text_key,
                max_samples=spec_max_samples,
                max_sample_fraction=spec_max_sample_fraction,
                spec=spec,
                cfg=cfg,
            ):
                ctx.logger.info("[SKIP] tokenizer_train.%s (existing artifact)", tokenizer_id)
            else:
                result = None

        if result is None:
            python_executable = str(cfg.get("python_executable", "python3")).strip() or "python3"
            cmd = [
                python_executable,
                str(ctx.repo_root / "pipeline_tools" / "train_hf_tokenizer.py"),
                "--input-dir",
                str(ctx.sample_shard_dir),
                "--output-dir",
                str(output_dir),
                "--mode",
                mode,
                "--vocab-size",
                str(requested_vocab_size),
                "--text-key",
                text_key,
                "--max-samples",
                str(spec_max_samples),
            ]
            if spec_max_sample_fraction > 0.0:
                cmd.extend(["--max-sample-fraction", str(spec_max_sample_fraction)])
            if base_model:
                cmd.extend(["--base-model", base_model])
            for option_name, cli_name in (
                ("normalizer", "--normalizer"),
                ("pre_tokenizer", "--pre-tokenizer"),
                ("unk_token", "--unk-token"),
                ("bos_token", "--bos-token"),
                ("eos_token", "--eos-token"),
                ("pad_token", "--pad-token"),
            ):
                value = spec.get(option_name, cfg.get(option_name))
                if value is not None:
                    cmd.extend([cli_name, str(value)])
            min_frequency = spec.get("min_frequency", cfg.get("min_frequency"))
            if min_frequency is not None:
                cmd.extend(["--min-frequency", str(int(min_frequency))])
            if isinstance(special_tokens, list):
                for token in special_tokens:
                    if str(token).strip():
                        cmd.extend(["--special-token", str(token).strip()])
            if fallback and allow_fallback:
                cmd.extend(["--fallback-base-model", fallback])
            if tokenizer_trust_remote_code:
                cmd.append("--trust-remote-code")
            if local_files_only or bool(spec.get("local_files_only", False)):
                cmd.append("--local-files-only")
            if parallel_jobs:
                pending_jobs.append(
                    (cmd, ctx.env, _stage_log_path(ctx.logs_root, ctx.env, "tokenizer_train", tokenizer_id))
                )
                pending_records.append(record)
                continue
            else:
                _run_stage_cmd(
                    cmd=cmd,
                    env=ctx.env,
                    dry_run=ctx.args.dry_run,
                    logs_root=ctx.logs_root,
                    stage="tokenizer_train",
                    suffix=tokenizer_id,
                    executor=ctx.executor,
                )
                if not ctx.args.dry_run:
                    result = _read_training_result(output_dir)

        if not ctx.args.dry_run and result is not None:
            _record_manifest_entry(record, result)

    if pending_jobs:
        ctx.executor.run_batch(pending_jobs, ctx.args.dry_run)
        if not ctx.args.dry_run:
            for record in pending_records:
                result = _read_training_result(ctx.tokenizers_dir / str(record["tokenizer_id"]))
                _record_manifest_entry(record, result)

    if not ctx.args.dry_run:
        manifest = {
            "schema_version": 1,
            "stage": "tokenizer_train",
            "sample_shard_dir": str(ctx.sample_shard_dir.resolve()),
            "tokenizers": trained,
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _save_stage_state(ctx.state_path, "tokenizer_train", signature, [str(manifest_path)])
    ctx.logger.info("[OK] tokenizer_manifest=%s", manifest_path)
