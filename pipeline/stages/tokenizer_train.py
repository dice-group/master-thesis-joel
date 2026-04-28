from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .runtime import (
    _load_json,
    _run_stage_cmd,
    _save_stage_state,
    _should_skip_stage,
    _stage_signature,
)
from ..context import PipelineContext
from ..tokenizer_manifest import tokenizer_manifest_path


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
    local_files_only = bool(cfg.get("local_files_only", False))
    trust_remote_code = bool(cfg.get("trust_remote_code", False))
    default_fallback = str(cfg.get("fallback_base_model", "")).strip()
    default_allow_fallback = bool(cfg.get("allow_fallback", False))
    scratch_modes = {"train_bpe", "train_unigram"}

    trained: dict[str, Any] = {}
    for spec in specs:
        tokenizer_id = str(spec["id"])
        output_dir = ctx.tokenizers_dir / tokenizer_id
        mode = str(spec.get("mode", cfg.get("mode", "train_bpe"))).strip() or "train_bpe"
        base_model = str(spec.get("base_model", "")).strip()
        if mode not in scratch_modes and not base_model:
            raise SystemExit(f"tokenizer '{tokenizer_id}' is missing base_model")
        fallback = str(spec.get("fallback_base_model", default_fallback)).strip()
        allow_fallback = bool(spec.get("allow_fallback", default_allow_fallback))
        tokenizer_trust_remote_code = trust_remote_code or bool(spec.get("trust_remote_code", False))
        cmd = [
            "python3",
            str(ctx.repo_root / "pipeline_tools" / "train_hf_tokenizer.py"),
            "--input-dir",
            str(ctx.sample_shard_dir),
            "--output-dir",
            str(output_dir),
            "--mode",
            mode,
            "--vocab-size",
            str(int(spec.get("vocab_size", cfg.get("vocab_size", 32000)))),
            "--text-key",
            text_key,
            "--max-samples",
            str(max_samples),
        ]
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
        special_tokens = spec.get("special_tokens", cfg.get("special_tokens", []))
        if isinstance(special_tokens, str):
            special_tokens = [item.strip() for item in special_tokens.split(",") if item.strip()]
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
            resolved_base_model = str(result.get("resolved_base_model", base_model)).strip()
            used_fallback = bool(result.get("used_fallback", False))
            if mode not in scratch_modes and (used_fallback or resolved_base_model != base_model) and not allow_fallback:
                raise SystemExit(
                    f"tokenizer '{tokenizer_id}' resolved to '{resolved_base_model}' "
                    f"instead of configured base_model '{base_model}'. "
                    "Set allow_fallback=true only for explicit plumbing smokes."
                )
            requested_vocab_size = int(spec.get("vocab_size", cfg.get("vocab_size", 32000)))
            actual_vocab_size = int(result.get("vocab_size", requested_vocab_size))
            model_vocab_size = int(spec.get("model_vocab_size", cfg.get("model_vocab_size", requested_vocab_size)))
            trained[tokenizer_id] = {
                "id": tokenizer_id,
                "path": str(output_dir.resolve()),
                "tokenizer_type": str(spec.get("tokenizer_type", ctx.tokenize_cfg.get("tokenizer_type", "HuggingFaceTokenizer"))),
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
                "trust_remote_code": tokenizer_trust_remote_code,
                "requested_vocab_size": requested_vocab_size,
                "actual_vocab_size": actual_vocab_size,
                "vocab_size": model_vocab_size,
                "text_key": text_key,
                "max_samples": max_samples if max_samples > 0 else None,
            }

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
