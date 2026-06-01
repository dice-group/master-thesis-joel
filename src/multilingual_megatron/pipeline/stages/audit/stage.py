from __future__ import annotations

from pathlib import Path

from ..runtime import (
    _dump_json,
    _load_json,
    _save_stage_state,
    _should_skip_stage,
    _stage_signature,
)
from ...context import PipelineContext
from ...tokenizer_manifest import load_tokenized_manifest_index


def _prefix_path(prefix: str, suffix: str) -> Path:
    path = Path(f"{prefix}{suffix}")
    return path


def _audit_megatron_manifest(manifest_path: Path) -> dict[str, object]:
    if not manifest_path.exists():
        raise SystemExit(f"audit: missing Megatron data manifest: {manifest_path}")
    manifest = _load_json(manifest_path)
    if manifest.get("format") != "megatron_gpt":
        raise SystemExit(f"audit: unsupported manifest format: {manifest.get('format')!r}")

    prefixes = [str(item) for item in manifest.get("prefixes", []) if str(item).strip()]
    missing: list[str] = []
    for prefix in prefixes:
        for suffix in (".bin", ".idx"):
            candidate = _prefix_path(prefix, suffix)
            if not candidate.exists():
                missing.append(str(candidate))

    payload = {
        "stage": "audit",
        "backend": "megatron_gpt",
        "pass": not missing,
        "manifest": str(manifest_path),
        "languages": manifest.get("languages", []),
        "num_prefixes": len(prefixes),
        "documents_per_language": manifest.get("documents_per_language", {}),
        "missing_files": missing,
    }
    if missing:
        raise SystemExit(f"audit: missing Megatron bin/idx files: {missing[:5]}")
    return payload


def _audit_megatron_gpt(ctx: PipelineContext) -> dict[str, object]:
    index = load_tokenized_manifest_index(ctx.tokenized_dir)
    if index is None:
        if ctx.args.dry_run and not (ctx.tokenized_dir / "megatron_data_manifest.json").exists():
            return {
                "stage": "audit",
                "backend": "megatron_gpt",
                "pass": True,
                "dry_run": True,
                "manifest": str(ctx.tokenized_dir / "megatron_data_manifest.json"),
            }
        return _audit_megatron_manifest(ctx.tokenized_dir / "megatron_data_manifest.json")

    tokenizers = index.get("tokenizers", {})
    if not isinstance(tokenizers, dict) or not tokenizers:
        raise SystemExit(f"audit: invalid tokenized manifest index under {ctx.tokenized_dir}")

    tokenizer_payloads: dict[str, object] = {}
    for tokenizer_id, entry in sorted(tokenizers.items()):
        if not isinstance(entry, dict):
            raise SystemExit(f"audit: invalid tokenized manifest entry for {tokenizer_id}")
        data_manifest = Path(str(entry.get("data_manifest", "")))
        tokenizer_payloads[str(tokenizer_id)] = {
            **_audit_megatron_manifest(data_manifest),
            "tokenizer_model": entry.get("tokenizer_model", ""),
            "vocab_size": entry.get("vocab_size", 0),
        }

    return {
        "stage": "audit",
        "backend": "megatron_gpt",
        "pass": True,
        "manifest_index": str(ctx.tokenized_dir / "tokenized_manifests.json"),
        "tokenizer_count": len(tokenizer_payloads),
        "tokenizers": tokenizer_payloads,
    }


def stage_audit(ctx: PipelineContext) -> None:
    if "audit" not in ctx.active_stages or not bool(ctx.audit_cfg.get("enabled", True)):
        return

    backend = str(ctx.tokenize_cfg.get("backend", "megatron_gpt")).strip().lower()
    if backend != "megatron_gpt":
        raise SystemExit(f"audit: unsupported tokenization backend in this repo: {backend!r}")

    audit_path = ctx.output_root / "audit" / "tokenization_audit.json"
    signature = _stage_signature(
        {
            "stage": "audit",
            "cfg": ctx.audit_cfg,
            "tokenizer_training_cfg": ctx.tokenizer_cfg,
            "tokenized_dir": str(ctx.tokenized_dir),
            "backend": backend,
        }
    )
    if _should_skip_stage(
        state_path=ctx.state_path,
        stage="audit",
        signature=signature,
        expected_artifacts=[audit_path],
        force_stages=ctx.force_stages,
        dry_run=ctx.args.dry_run,
    ):
        ctx.logger.info("[SKIP] audit stage (cache hit)")
        return

    payload = _audit_megatron_gpt(ctx)
    if not ctx.args.dry_run:
        _dump_json(audit_path, payload)
        _save_stage_state(ctx.state_path, "audit", signature, [str(audit_path)])
    ctx.logger.info("[OK] tokenization_audit=%s", audit_path)
