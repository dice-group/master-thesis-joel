#!/usr/bin/env python3
"""Build the per-language HQ-first source plan for the L200 corpus tier."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _repo_path(repo_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repo_root / path


def _load_language_map(path: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    payload = _load_json(path)
    languages: list[str] = []
    metadata: dict[str, dict[str, str]] = {}
    for group in payload.values():
        if not isinstance(group, dict):
            continue
        for language in group.get("languages", []):
            if isinstance(language, str) and language.strip():
                languages.append(language.strip())
        raw_meta = group.get("metadata", {})
        if isinstance(raw_meta, dict):
            for language, item in raw_meta.items():
                if isinstance(language, str) and isinstance(item, dict):
                    metadata[language] = {str(k): str(v) for k, v in item.items()}
    unique = sorted(set(languages))
    if not unique:
        raise ValueError(f"No languages found in language map: {path}")
    return unique, metadata


def _source_configs(inventory: dict[str, Any]) -> dict[str, dict[str, Any]]:
    sources = inventory.get("sources")
    if not isinstance(sources, dict):
        raise ValueError("source inventory must contain object key 'sources'")
    return {str(key): value for key, value in sources.items() if isinstance(value, dict)}


def _validate_source_ids(policy: dict[str, Any], sources: dict[str, dict[str, Any]]) -> None:
    found: set[str] = set()
    for key in ("global_capability_sources", "per_language_hq_sources", "known_non_l200_sources"):
        items = policy.get(key, [])
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict) and item.get("source_id"):
                found.add(str(item["source_id"]))
    fallback = str(policy.get("fallback_source_id", "")).strip()
    if fallback:
        found.add(fallback)
    missing = sorted(found - set(sources))
    if missing:
        raise ValueError(f"Policy references source IDs missing from inventory: {missing}")


def _as_int(value: Any) -> int:
    try:
        if value in (None, "", "-"):
            return 0
        return int(float(str(value).replace(",", "")))
    except (TypeError, ValueError):
        return 0


def _load_fallback_availability(repo_root: Path, fallback_cfg: dict[str, Any]) -> dict[str, dict[str, int]]:
    raw_path = fallback_cfg.get("availability_file")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return {}
    path = _repo_path(repo_root, raw_path)
    if not path.exists():
        return {}

    language_column = str(fallback_cfg.get("availability_language_column", "subset")).strip() or "subset"
    documents_column = str(fallback_cfg.get("availability_documents_column", "documents")).strip() or "documents"
    tokens_column = str(fallback_cfg.get("availability_tokens_column", "words")).strip() or "words"
    split_column = str(fallback_cfg.get("availability_split_column", "split")).strip()
    split_value = str(fallback_cfg.get("availability_split", "")).strip()

    out: dict[str, dict[str, int]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if split_value and split_column and str(row.get(split_column, "")).strip() != split_value:
                continue
            language = str(row.get(language_column, "")).strip()
            if not language:
                continue
            out[language] = {
                "documents": _as_int(row.get(documents_column)),
                "tokens": _as_int(row.get(tokens_column)),
            }
    return out


def _is_post_training(entry: dict[str, Any]) -> bool:
    category = str(entry.get("category", "")).lower()
    stage = str(entry.get("stage", "")).lower()
    source_id = str(entry.get("source_id", "")).lower()
    return "post_training" in category or "post_training" in stage or "_sft_" in source_id


def _write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "language",
        "name",
        "family",
        "resource_availability",
        "base_hq_source_ids",
        "post_training_source_ids",
        "selected_base_source_ids",
        "fallback_source_id",
        "uses_fallback_as_primary",
        "fineweb2_train_documents",
        "fineweb2_train_tokens_or_words",
        "discovery_source_ids",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def main() -> int:
    parser = argparse.ArgumentParser(description="Build L200 HQ-first source plan.")
    parser.add_argument("--source-inventory", default="configs/data_sources/source_inventory.json")
    parser.add_argument("--source-policy", default="configs/data_sources/l200_hq_source_policy.json")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-tsv", required=True)
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    inventory_path = _repo_path(repo_root, args.source_inventory)
    policy_path = _repo_path(repo_root, args.source_policy)
    inventory = _load_json(inventory_path)
    policy = _load_json(policy_path)
    sources = _source_configs(inventory)
    _validate_source_ids(policy, sources)

    language_map_path = _repo_path(repo_root, str(policy.get("language_map_path", "")))
    languages, metadata = _load_language_map(language_map_path)
    fallback_source_id = str(policy.get("fallback_source_id", "fineweb2")).strip() or "fineweb2"
    fallback_availability = _load_fallback_availability(repo_root, sources[fallback_source_id])

    exact_entries: list[dict[str, Any]] = []
    discovery_entries: list[dict[str, Any]] = []
    for item in policy.get("per_language_hq_sources", []):
        if not isinstance(item, dict) or not item.get("source_id"):
            continue
        if item.get("coverage_mode") == "discover_per_language":
            discovery_entries.append(item)
        else:
            exact_entries.append(item)
    discovery_ids = ",".join(str(item["source_id"]) for item in discovery_entries)

    rows: list[dict[str, Any]] = []
    fallback_primary = 0
    for language in languages:
        exact_for_language = [
            item
            for item in exact_entries
            if language in {str(value) for value in item.get("languages", []) if isinstance(value, str)}
        ]
        base_sources = [str(item["source_id"]) for item in exact_for_language if not _is_post_training(item)]
        post_sources = [str(item["source_id"]) for item in exact_for_language if _is_post_training(item)]
        uses_fallback = not base_sources
        if uses_fallback:
            fallback_primary += 1
        selected_base = base_sources if base_sources else [fallback_source_id]
        availability = fallback_availability.get(language, {})
        lang_meta = metadata.get(language, {})
        rows.append(
            {
                "language": language,
                "name": lang_meta.get("name", ""),
                "family": lang_meta.get("family", ""),
                "resource_availability": lang_meta.get("resource_availability", ""),
                "base_hq_source_ids": ",".join(base_sources),
                "post_training_source_ids": ",".join(post_sources),
                "selected_base_source_ids": ",".join(selected_base),
                "fallback_source_id": fallback_source_id,
                "uses_fallback_as_primary": str(uses_fallback).lower(),
                "fineweb2_train_documents": availability.get("documents", 0),
                "fineweb2_train_tokens_or_words": availability.get("tokens", 0),
                "discovery_source_ids": discovery_ids,
            }
        )

    output_json = _repo_path(repo_root, args.output_json)
    output_tsv = _repo_path(repo_root, args.output_tsv)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "source_inventory": str(inventory_path),
        "source_policy": str(policy_path),
        "language_map": str(language_map_path),
        "fallback_source_id": fallback_source_id,
        "global_capability_sources": policy.get("global_capability_sources", []),
        "known_non_l200_sources": policy.get("known_non_l200_sources", []),
        "rows": rows,
        "summary": {
            "languages": len(rows),
            "languages_with_exact_base_hq_source": len(rows) - fallback_primary,
            "languages_using_fineweb2_as_primary_fallback": fallback_primary,
            "languages_missing_fineweb2_fallback": len(
                [row for row in rows if int(row["fineweb2_train_documents"] or 0) <= 0]
            ),
            "discovery_source_ids": [str(item["source_id"]) for item in discovery_entries],
        },
    }
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_tsv(output_tsv, rows)
    print(f"[OK] output_json={output_json}")
    print(f"[OK] output_tsv={output_tsv}")
    print(f"[OK] languages={len(rows)} exact_base_hq={len(rows) - fallback_primary} fallback_primary={fallback_primary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
