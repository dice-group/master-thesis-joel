#!/usr/bin/env python3
"""Lightweight repo config validator for CI and local preflight."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from multilingual_megatron.repo import find_repo_root


def _require_path(path: Path, errors: list[str]) -> None:
    if not path.exists():
        errors.append(f"missing path: {path}")


def _require_json_object(path: Path, errors: list[str]) -> None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - direct diagnostics path
        errors.append(f"invalid json ({path}): {exc}")
        return
    if not isinstance(payload, dict) or not payload:
        errors.append(f"expected non-empty JSON object: {path}")


def _validate_pipeline_config(repo_root: Path, errors: list[str]) -> None:
    config_path = repo_root / "configs" / "pipeline"
    if not config_path.exists():
        errors.append(f"missing path: {config_path}")
        return

    src_root = repo_root / "src"
    for path in (str(src_root), str(repo_root)):
        if path not in sys.path:
            sys.path.insert(0, path)

    try:
        from multilingual_megatron.pipeline.config_validator import (  # pylint: disable=import-outside-toplevel
            validate_proof_pipeline_config_file,
        )
    except Exception as exc:  # pragma: no cover - defensive fallback
        errors.append(f"failed loading pipeline config validator: {exc}")
        return

    for err in validate_proof_pipeline_config_file(config_path):
        errors.append(f"pipeline config: {err}")


def main() -> int:
    repo_root = find_repo_root(Path(__file__))
    errors: list[str] = []

    must_exist = [
        repo_root / "AGENTS.md",
        repo_root / "README.md",
        repo_root / "docs" / "engineering_contract.md",
        repo_root / "docs" / "multilingual_corpus_strategy.md",
        repo_root / "docs" / "pipeline_smoke_runbook.md",
        repo_root / "configs" / "pipeline",
        repo_root / "configs" / "pipeline" / "schema.json",
        repo_root / "configs" / "language_groupings" / "bridge_smoke_4lang.json",
        repo_root / "configs" / "data_sources" / "fineweb2-language-distribution.csv",
        repo_root / "configs" / "lm_eval" / "lm_eval_tasks_10_langs_smoke.txt",
        repo_root / "outputs" / "sample_data" / "fixtures" / "multilingual_4lang",
        repo_root / "src" / "multilingual_megatron" / "pipeline",
        repo_root / "src" / "multilingual_megatron" / "pipeline" / "stages",
        repo_root / "src" / "multilingual_megatron" / "pipeline" / "backends" / "megatron_bridge",
        repo_root / "external" / "Megatron-Bridge",
        repo_root / "external" / "lm-evaluation-harness",
        repo_root / "external" / "research" / "research-vault",
    ]

    for path in must_exist:
        _require_path(path, errors)

    for tier_file in [
        repo_root / "configs" / "language_groupings" / "12_languages_grouping.json",
        repo_root / "configs" / "language_groupings" / "72_languages_grouping.json",
        repo_root / "configs" / "language_groupings" / "200_languages_grouping.json",
    ]:
        if tier_file.exists():
            _require_json_object(tier_file, errors)

    _validate_pipeline_config(repo_root, errors)

    if errors:
        print("[FAIL] Repo config validation failed:")
        for err in errors:
            print(f" - {err}")
        return 1

    print("[OK] Repo config validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
