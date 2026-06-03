#!/usr/bin/env python3
"""Build an HQ/STEM-first multilingual token-budget sampling plan."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _repo_path(repo_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repo_root / path


def _as_int(value: Any, default: int = 0) -> int:
    try:
        if value in (None, "", "-"):
            return default
        return int(float(str(value).replace(",", "")))
    except (TypeError, ValueError):
        return default


def _first_present(row: dict[str, Any], names: list[str], default: Any = "") -> Any:
    for name in names:
        if name and name in row and row[name] not in (None, ""):
            return row[name]
    return default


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


def _load_languages(repo_root: Path, config: dict[str, Any]) -> tuple[list[str], dict[str, dict[str, str]], Path]:
    language_cfg = config.get("language_set", {})
    if not isinstance(language_cfg, dict):
        raise ValueError("config.language_set must be an object")
    language_map = _repo_path(repo_root, str(language_cfg.get("base_language_map", "")))
    languages, metadata = _load_language_map(language_map)
    for item in language_cfg.get("extra_languages", []):
        if not isinstance(item, dict):
            continue
        language = str(item.get("language", "")).strip()
        if not language:
            continue
        languages.append(language)
        metadata[language] = {
            "name": str(item.get("name", "")),
            "family": str(item.get("family", "")),
            "resource_availability": str(item.get("resource_availability", "")),
        }
    return sorted(set(languages)), metadata, language_map


def _source_configs(inventory: dict[str, Any]) -> dict[str, dict[str, Any]]:
    sources = inventory.get("sources")
    if not isinstance(sources, dict):
        raise ValueError("source inventory must contain object key 'sources'")
    return {str(key): value for key, value in sources.items() if isinstance(value, dict)}


def _is_post_training(source_id: str, cfg: dict[str, Any], policy_entry: dict[str, Any] | None = None) -> bool:
    fields = [
        source_id,
        str(cfg.get("role", "")),
        str(cfg.get("domain", "")),
        str(cfg.get("intended_stage", "")),
        str(cfg.get("quality_tier", "")),
    ]
    if policy_entry:
        fields.extend([str(policy_entry.get("category", "")), str(policy_entry.get("stage", ""))])
    haystack = " ".join(fields).lower()
    return "post_training" in haystack or "sft" in haystack or "instruction" in haystack or "dpo" in haystack


def _is_stem_or_reasoning(source_id: str, cfg: dict[str, Any], policy_entry: dict[str, Any]) -> bool:
    haystack = " ".join(
        [
            source_id,
            str(cfg.get("role", "")),
            str(cfg.get("domain", "")),
            str(cfg.get("intended_stage", "")),
            str(cfg.get("quality_tier", "")),
            str(policy_entry.get("category", "")),
        ]
    ).lower()
    return any(token in haystack for token in ("stem", "math", "code", "reason", "specialized", "science"))


def _availability_file_rows(repo_root: Path, source_id: str, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    raw_path = cfg.get("availability_file") or cfg.get("availability")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return []
    path = _repo_path(repo_root, raw_path)
    if not path.exists():
        return []

    raw_rows: list[dict[str, Any]]
    if path.suffix == ".json":
        payload = _load_json(path)
        items = payload.get("rows", payload.get("data", []))
        raw_rows = [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []
    else:
        delimiter = "\t" if path.suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8", newline="") as handle:
            raw_rows = [dict(row) for row in csv.DictReader(handle, delimiter=delimiter)]

    language_column = str(cfg.get("availability_language_column", cfg.get("language_column", ""))).strip()
    documents_column = str(cfg.get("availability_documents_column", "documents")).strip() or "documents"
    chars_column = str(cfg.get("availability_chars_column", "")).strip()
    tokens_column = str(cfg.get("availability_tokens_column", "tokens")).strip() or "tokens"
    words_column = str(cfg.get("availability_words_column", "")).strip()
    bytes_column = str(cfg.get("availability_bytes_column", "available_bytes")).strip()
    source_id_column = str(cfg.get("availability_source_id_column", "source_id")).strip()
    split_column = str(cfg.get("availability_split_column", "split")).strip()
    split_value = str(cfg.get("availability_split", "")).strip()

    rows: list[dict[str, Any]] = []
    for raw in raw_rows:
        if source_id_column and source_id_column in raw:
            row_source_id = str(raw.get(source_id_column, "")).strip()
            if row_source_id and row_source_id != source_id:
                continue
        if split_value and split_column and str(raw.get(split_column, "")).strip() != split_value:
            continue
        language = (
            str(raw.get(language_column, "")).strip()
            if language_column
            else str(_first_present(raw, ["language", "lang", "subset", "language_code"])).strip()
        )
        if not language:
            continue
        rows.append(
            {
                "source_id": source_id,
                "language": language,
                "available_documents": _as_int(_first_present(raw, [documents_column, "documents", "doc_count", "count"])),
                "available_chars": _as_int(_first_present(raw, [chars_column, "chars", "characters"], 0)) if chars_column else 0,
                "available_tokens": _as_int(_first_present(raw, [tokens_column, "tokens", "num_tokens", "words"], 0)),
                "available_words": _as_int(_first_present(raw, [words_column, "words", "word_count"], 0)),
                "available_bytes": _as_int(_first_present(raw, [bytes_column, "bytes", "size_bytes"], 0)) if bytes_column else 0,
                "availability_source": str(path),
            }
        )
    return rows


def _shared_availability_file_rows(repo_root: Path, raw_path: str, source_ids: set[str]) -> list[dict[str, Any]]:
    path = _repo_path(repo_root, raw_path)
    if not path.exists():
        return []
    if path.suffix == ".json":
        payload = _load_json(path)
        items = payload.get("rows", payload.get("data", []))
        raw_rows = [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []
    else:
        delimiter = "\t" if path.suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8", newline="") as handle:
            raw_rows = [dict(row) for row in csv.DictReader(handle, delimiter=delimiter)]

    rows: list[dict[str, Any]] = []
    for raw in raw_rows:
        source_id = str(raw.get("source_id", "")).strip()
        language = str(raw.get("language", raw.get("lang", raw.get("subset", "")))).strip()
        if not source_id or source_id not in source_ids or not language:
            continue
        rows.append(
            {
                "source_id": source_id,
                "language": language,
                "available_documents": _as_int(_first_present(raw, ["available_documents", "documents", "doc_count", "count"])),
                "available_chars": _as_int(_first_present(raw, ["available_chars", "chars", "characters"], 0)),
                "available_tokens": _as_int(_first_present(raw, ["available_tokens", "tokens", "num_tokens"], 0)),
                "available_words": _as_int(_first_present(raw, ["available_words", "words", "word_count"], 0)),
                "available_bytes": _as_int(_first_present(raw, ["available_bytes", "bytes", "size_bytes"], 0)),
                "availability_source": str(path),
            }
        )
    return rows


def _manual_availability(source_id: str, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    raw = cfg.get("manual_availability", cfg.get("availability_rows"))
    if not isinstance(raw, list):
        return []
    rows: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        language = str(item.get("language", "")).strip()
        if not language:
            continue
        rows.append(
            {
                "source_id": source_id,
                "language": language,
                "available_documents": _as_int(item.get("available_documents", item.get("documents", 0))),
                "available_chars": _as_int(item.get("available_chars", item.get("chars", 0))),
                "available_tokens": _as_int(item.get("available_tokens", item.get("tokens", 0))),
                "available_words": _as_int(item.get("available_words", item.get("words", 0))),
                "available_bytes": _as_int(item.get("available_bytes", item.get("bytes", 0))),
                "availability_source": "manual",
            }
        )
    return rows


def _availability_index(
    repo_root: Path,
    sources: dict[str, dict[str, Any]],
    source_ids: set[str],
    shared_availability_files: list[Any] | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_path in shared_availability_files or []:
        if isinstance(raw_path, str) and raw_path.strip():
            rows.extend(_shared_availability_file_rows(repo_root, raw_path, source_ids))
    for source_id in sorted(source_ids):
        cfg = sources.get(source_id)
        if not cfg:
            continue
        manual = _manual_availability(source_id, cfg)
        rows.extend(manual if manual else _availability_file_rows(repo_root, source_id, cfg))
    return {(str(row["source_id"]), str(row["language"])): row for row in rows}


def _accepted_policy_entries(
    *,
    policy: dict[str, Any],
    sources: dict[str, dict[str, Any]],
    selection_cfg: dict[str, Any],
    languages: list[str],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    accepted_statuses = {str(item) for item in selection_cfg.get("accepted_source_statuses", ["planned"])}
    accepted_stages = {str(item) for item in selection_cfg.get("accepted_intended_stages", [])}
    candidate_statuses = {str(item) for item in selection_cfg.get("candidate_statuses", ["research_candidate"])}
    exclude_post_training = bool(selection_cfg.get("exclude_post_training", True))
    language_set = set(languages)
    accepted: dict[str, list[dict[str, Any]]] = {language: [] for language in languages}
    audit_only: list[dict[str, Any]] = []

    for entry in policy.get("per_language_hq_sources", []):
        if not isinstance(entry, dict):
            continue
        source_id = str(entry.get("source_id", "")).strip()
        if not source_id:
            continue
        cfg = sources.get(source_id, {})
        stage = str(cfg.get("intended_stage", ""))
        status = str(cfg.get("status", ""))
        is_post = _is_post_training(source_id, cfg, entry)
        is_candidate = status in candidate_statuses or entry.get("coverage_mode") == "discover_per_language"
        exact_languages = sorted({str(item) for item in entry.get("languages", []) if isinstance(item, str)} & language_set)
        if exclude_post_training and is_post:
            audit_only.append({"source_id": source_id, "reason": "excluded_post_training", "languages": exact_languages})
            continue
        if is_candidate or status not in accepted_statuses or (accepted_stages and stage not in accepted_stages):
            audit_only.append({"source_id": source_id, "reason": "candidate_or_not_accepted", "languages": exact_languages})
            continue
        for language in exact_languages:
            source_class = "hq_stem" if _is_stem_or_reasoning(source_id, cfg, entry) else "hq_reference"
            accepted[language].append(
                {
                    "source_id": source_id,
                    "priority": int(entry.get("priority", 9999) or 9999),
                    "source_class": source_class,
                    "category": str(entry.get("category", "")),
                }
            )

    for language in accepted:
        accepted[language] = sorted(
            accepted[language],
            key=lambda item: (0 if item["source_class"] == "hq_stem" else 1, int(item["priority"]), str(item["source_id"])),
        )
    return accepted, audit_only


def _candidate_audit_rows(repo_root: Path, paths: list[Any], languages: list[str]) -> list[dict[str, Any]]:
    language_set = set(languages)
    rows: list[dict[str, Any]] = []
    for raw_path in paths:
        path = _repo_path(repo_root, str(raw_path))
        if not path.exists():
            continue
        payload = _load_json(path)
        for row in payload.get("rows", []):
            if not isinstance(row, dict):
                continue
            if "language_id" in row:
                mapped = [str(row["language_id"])]
                source_ids = [item.strip() for item in str(row.get("source_ids", "")).split(",") if item.strip()]
            else:
                mapped = [item.strip() for item in str(row.get("l200_mapping", "")).split(",") if item.strip()]
                source_ids = [str(row.get("source_id", "")).strip()]
            mapped = [language for language in mapped if language in language_set]
            if not mapped:
                continue
            for source_id in source_ids:
                if source_id:
                    rows.append(
                        {
                            "source_id": source_id,
                            "languages": mapped,
                            "stage": str(row.get("stage", "")),
                            "status": str(row.get("status", row.get("recommendation", ""))),
                            "reason": "candidate_audit_only",
                        }
                    )
    return rows


def _allocate_with_bounds(
    *,
    total: int,
    keys: list[str],
    weights: dict[str, float],
    lower: dict[str, int],
    upper: dict[str, int],
) -> dict[str, int]:
    if not keys:
        return {}
    capped_total = min(total, sum(max(0, upper[key]) for key in keys))
    lower_sum = sum(max(0, lower[key]) for key in keys)
    if lower_sum > capped_total:
        raise ValueError(f"minimum allocation {lower_sum} exceeds available target {capped_total}")

    allocation = {key: float(max(0, lower[key])) for key in keys}
    remaining = float(capped_total - lower_sum)
    active = {key for key in keys if upper[key] > lower[key]}

    while remaining > 1e-6 and active:
        weight_sum = sum(max(0.0, weights.get(key, 0.0)) for key in active)
        if weight_sum <= 0.0:
            weight_sum = float(len(active))
            active_weights = {key: 1.0 for key in active}
        else:
            active_weights = {key: max(0.0, weights.get(key, 0.0)) for key in active}
        capped: list[str] = []
        for key in list(active):
            proposed = allocation[key] + remaining * active_weights[key] / weight_sum
            if proposed >= upper[key]:
                capped.append(key)
        if not capped:
            for key in active:
                allocation[key] += remaining * active_weights[key] / weight_sum
            remaining = 0.0
            break
        used = 0.0
        for key in capped:
            add = float(upper[key]) - allocation[key]
            allocation[key] = float(upper[key])
            used += add
            active.remove(key)
        remaining -= used

    out = {key: min(int(math.floor(allocation[key])), upper[key]) for key in keys}
    leftover = capped_total - sum(out.values())
    order = sorted(keys, key=lambda key: (allocation[key] - math.floor(allocation[key]), key), reverse=True)
    while leftover > 0:
        progressed = False
        for key in order:
            if out[key] < upper[key]:
                out[key] += 1
                leftover -= 1
                progressed = True
                if leftover == 0:
                    break
        if not progressed:
            break
    return out


def _availability_estimate(row: dict[str, Any], language_policy: dict[str, Any]) -> dict[str, Any]:
    exact_tokens = _as_int(row.get("available_tokens", 0))
    chars = _as_int(row.get("available_chars", 0))
    words = _as_int(row.get("available_words", 0))
    bytes_ = _as_int(row.get("available_bytes", 0))
    documents = _as_int(row.get("available_documents", 0))
    chars_per_word = float(language_policy.get("chars_per_word", 5.0) or 5.0)
    chars_per_token = float(language_policy.get("chars_per_estimated_token", 4.0) or 4.0)
    bytes_per_token = float(language_policy.get("bytes_per_estimated_token", chars_per_token) or chars_per_token)
    if chars_per_word <= 0.0:
        chars_per_word = 5.0
    if chars_per_token <= 0.0:
        chars_per_token = 4.0
    if bytes_per_token <= 0.0:
        bytes_per_token = chars_per_token

    proxy = str(language_policy.get("availability_proxy", "chars")).strip()
    if proxy == "exact_tokens" and exact_tokens > 0:
        estimated_tokens = exact_tokens
        proxy_unit = "exact_tokens"
        proxy_count = exact_tokens
    elif chars > 0:
        estimated_tokens = int(math.floor(chars / chars_per_token))
        proxy_unit = "chars"
        proxy_count = chars
    elif words > 0:
        estimated_chars = int(math.floor(words * chars_per_word))
        estimated_tokens = int(math.floor(estimated_chars / chars_per_token))
        proxy_unit = "words_to_chars"
        proxy_count = words
    elif exact_tokens > 0:
        estimated_tokens = exact_tokens
        proxy_unit = "metadata_tokens"
        proxy_count = exact_tokens
    elif bytes_ > 0:
        estimated_tokens = int(math.floor(bytes_ / bytes_per_token))
        proxy_unit = "bytes"
        proxy_count = bytes_
    else:
        estimated_tokens = 0
        proxy_unit = "missing"
        proxy_count = 0
    return {
        "estimated_tokens": max(0, estimated_tokens),
        "proxy_unit": proxy_unit,
        "proxy_count": proxy_count,
        "available_documents": documents,
        "available_chars": chars,
        "available_words": words,
        "available_tokens": exact_tokens,
        "available_bytes": bytes_,
    }


def _source_availability_estimate(
    availability: dict[tuple[str, str], dict[str, Any]],
    source_id: str,
    language: str,
    language_policy: dict[str, Any],
) -> dict[str, Any]:
    return _availability_estimate(availability.get((source_id, language), {}), language_policy)


def build_plan(repo_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    inventory_path = _repo_path(repo_root, str(config.get("source_inventory", "")))
    policy_path = _repo_path(repo_root, str(config.get("source_policy", "")))
    inventory = _load_json(inventory_path)
    policy = _load_json(policy_path)
    sources = _source_configs(inventory)
    languages, metadata, language_map = _load_languages(repo_root, config)

    selection_cfg = config.get("source_selection", {})
    if not isinstance(selection_cfg, dict):
        selection_cfg = {}
    fallback_source_id = str(selection_cfg.get("fallback_source_id", policy.get("fallback_source_id", "fineweb2"))).strip()
    if fallback_source_id not in sources:
        raise ValueError(f"Unknown fallback source: {fallback_source_id}")

    accepted, policy_audit_only = _accepted_policy_entries(
        policy=policy,
        sources=sources,
        selection_cfg=selection_cfg,
        languages=languages,
    )
    accepted_source_ids = {entry["source_id"] for entries in accepted.values() for entry in entries}
    shared_availability_files = config.get("source_availability_files", [])
    if not isinstance(shared_availability_files, list):
        shared_availability_files = []
    availability = _availability_index(
        repo_root,
        sources,
        accepted_source_ids | {fallback_source_id},
        shared_availability_files=shared_availability_files,
    )

    language_policy = config.get("language_policy", {})
    if not isinstance(language_policy, dict):
        language_policy = {}

    available_by_language: dict[str, int] = {}
    for language in languages:
        total = _source_availability_estimate(availability, fallback_source_id, language, language_policy)["estimated_tokens"]
        for entry in accepted[language]:
            total += _source_availability_estimate(availability, str(entry["source_id"]), language, language_policy)[
                "estimated_tokens"
            ]
        available_by_language[language] = total

    target_cfg = config.get("target", {})
    if not isinstance(target_cfg, dict):
        raise ValueError("config.target must be an object")
    total_tokens = int(target_cfg.get("total_tokens", 0) or 0)
    if total_tokens <= 0:
        raise ValueError("target.total_tokens must be positive")
    floor = int(target_cfg.get("min_tokens_per_language", 0) or 0)
    max_share = float(target_cfg.get("max_language_share", 1.0) or 1.0)
    cap = int(math.floor(total_tokens * max_share)) if max_share > 0 else total_tokens

    alpha = float(language_policy.get("alpha", 0.3) or 0.3)
    weights = {language: math.pow(float(max(1, available_by_language[language])), alpha) for language in languages}
    sampling_cfg = config.get("sampling", {})
    if not isinstance(sampling_cfg, dict):
        sampling_cfg = {}
    allow_upsample = bool(sampling_cfg.get("allow_upsample", False))
    max_repeat_factor = float(sampling_cfg.get("max_repeat_factor", 1.0) or 1.0)
    if not allow_upsample:
        max_repeat_factor = 1.0
    if max_repeat_factor < 1.0:
        max_repeat_factor = 1.0
    max_hq_stem_share = float(selection_cfg.get("max_hq_stem_share_per_language", 1.0) or 1.0)
    max_hq_stem_share = min(1.0, max(0.0, max_hq_stem_share))
    upper = {
        language: max(0, min(cap, int(math.floor(available_by_language[language] * max_repeat_factor))))
        for language in languages
    }
    lower = {language: min(floor, upper[language]) for language in languages}
    quotas = _allocate_with_bounds(total=total_tokens, keys=languages, weights=weights, lower=lower, upper=upper)

    plan_rows: list[dict[str, Any]] = []
    language_rows: list[dict[str, Any]] = []
    for language in languages:
        remaining = quotas[language]
        hq_allocated = 0
        hq_metadata_gap_source_ids: list[str] = []
        hq_candidates: list[dict[str, Any]] = []
        for entry in accepted[language]:
            source_id = str(entry["source_id"])
            cfg = sources[source_id]
            estimate = _source_availability_estimate(availability, source_id, language, language_policy)
            estimated_tokens = int(estimate["estimated_tokens"])
            if estimated_tokens <= 0:
                hq_metadata_gap_source_ids.append(source_id)
                plan_rows.append(
                    {
                        "language": language,
                        "source_id": source_id,
                        "source_class": entry["source_class"],
                        "domain": str(cfg.get("domain", "")),
                        "intended_stage": str(cfg.get("intended_stage", "")),
                        "priority": int(entry["priority"]),
                        "target_estimated_tokens": 0,
                        "available_estimated_tokens": 0,
                        "repeat_factor": 0.0,
                        **estimate,
                        "status": "metadata_gap",
                        "reason": "accepted_source_without_availability_proxy",
                    }
                )
                continue
            hq_candidates.append(
                {
                    "entry": entry,
                    "cfg": cfg,
                    "estimate": estimate,
                    "estimated_tokens": estimated_tokens,
                    "max_take": int(math.floor(estimated_tokens * max_repeat_factor)),
                }
            )

        hq_takes: dict[int, int] = {}
        if hq_candidates and remaining > 0:
            stem_budget_cap = int(math.floor(quotas[language] * max_hq_stem_share))

            def allocate_group(indexes: list[int], budget: int) -> dict[int, int]:
                if not indexes or budget <= 0:
                    return {}
                keys = [str(idx) for idx in indexes]
                local_upper = {str(idx): int(hq_candidates[idx]["max_take"]) for idx in indexes}
                if sum(local_upper.values()) <= 0:
                    return {}
                local_weights = {
                    str(idx): 1.0 / float(max(1, int(hq_candidates[idx]["entry"]["priority"]))) for idx in indexes
                }
                return {
                    int(key): value
                    for key, value in _allocate_with_bounds(
                        total=min(budget, sum(local_upper.values())),
                        keys=keys,
                        weights=local_weights,
                        lower={key: 0 for key in keys},
                        upper=local_upper,
                    ).items()
                }

            stem_indexes = [
                idx for idx, item in enumerate(hq_candidates) if str(item["entry"]["source_class"]) == "hq_stem"
            ]
            reference_indexes = [
                idx for idx, item in enumerate(hq_candidates) if str(item["entry"]["source_class"]) != "hq_stem"
            ]
            stem_takes = allocate_group(stem_indexes, min(remaining, stem_budget_cap))
            hq_takes.update(stem_takes)
            remaining -= sum(stem_takes.values())
            reference_takes = allocate_group(reference_indexes, remaining)
            hq_takes.update(reference_takes)
            remaining -= sum(reference_takes.values())
            hq_allocated = sum(hq_takes.values())

        for idx, item in enumerate(hq_candidates):
            entry = item["entry"]
            cfg = item["cfg"]
            estimate = item["estimate"]
            estimated_tokens = int(item["estimated_tokens"])
            source_id = str(entry["source_id"])
            take = int(hq_takes.get(idx, 0))
            plan_rows.append(
                {
                    "language": language,
                    "source_id": source_id,
                    "source_class": entry["source_class"],
                    "domain": str(cfg.get("domain", "")),
                    "intended_stage": str(cfg.get("intended_stage", "")),
                    "priority": int(entry["priority"]),
                    "target_estimated_tokens": take,
                    "available_estimated_tokens": estimated_tokens,
                    "repeat_factor": round(take / estimated_tokens, 6) if estimated_tokens > 0 else 0.0,
                    **estimate,
                    "status": "allocated" if take > 0 else "not_needed",
                    "reason": "hq_first",
                }
            )

        fallback_estimate = _source_availability_estimate(availability, fallback_source_id, language, language_policy)
        fallback_available = int(fallback_estimate["estimated_tokens"])
        fallback_max_take = int(math.floor(fallback_available * max_repeat_factor))
        fallback_needed = remaining
        fallback_take = min(remaining, fallback_max_take)
        remaining -= fallback_take
        fallback_cfg = sources[fallback_source_id]
        plan_rows.append(
            {
                "language": language,
                "source_id": fallback_source_id,
                "source_class": "fineweb2_fallback",
                "domain": str(fallback_cfg.get("domain", "")),
                "intended_stage": str(fallback_cfg.get("intended_stage", "")),
                "priority": 999999,
                "target_estimated_tokens": fallback_take,
                "available_estimated_tokens": fallback_available,
                "repeat_factor": round(fallback_take / fallback_available, 6) if fallback_available > 0 else 0.0,
                **fallback_estimate,
                "status": "allocated" if fallback_take > 0 else ("not_needed" if fallback_needed <= 0 else "missing"),
                "reason": "fallback_fill" if fallback_take > 0 else ("filled_by_hq" if fallback_needed <= 0 else "fallback_missing"),
            }
        )

        hq_stem_take = sum(
            int(row["target_estimated_tokens"])
            for row in plan_rows
            if row["language"] == language and row["source_class"] == "hq_stem"
        )
        hq_reference_take = sum(
            int(row["target_estimated_tokens"])
            for row in plan_rows
            if row["language"] == language and row["source_class"] == "hq_reference"
        )
        language_rows.append(
            {
                "language": language,
                "name": metadata.get(language, {}).get("name", ""),
                "family": metadata.get(language, {}).get("family", ""),
                "resource_availability": metadata.get(language, {}).get("resource_availability", ""),
                "available_estimated_tokens_for_quota": available_by_language[language],
                "quota_estimated_tokens": quotas[language],
                "floor_estimated_tokens": floor,
                "cap_estimated_tokens": cap,
                "below_floor_due_to_availability": quotas[language] < floor,
                "hq_allocated_estimated_tokens": hq_allocated,
                "hq_stem_allocated_estimated_tokens": hq_stem_take,
                "hq_reference_allocated_estimated_tokens": hq_reference_take,
                "hq_stem_share_of_language_quota": round(hq_stem_take / quotas[language], 6)
                if quotas[language] > 0
                else 0.0,
                "max_hq_stem_share_per_language": max_hq_stem_share,
                "fineweb2_fallback_estimated_tokens": fallback_take,
                "unfilled_estimated_tokens": remaining,
                "language_repeat_factor": round(quotas[language] / available_by_language[language], 6)
                if available_by_language[language] > 0
                else 0.0,
                "hq_metadata_gap_source_ids": hq_metadata_gap_source_ids,
                "accepted_hq_source_ids": [str(entry["source_id"]) for entry in accepted[language]],
            }
        )

    candidate_rows = _candidate_audit_rows(
        repo_root,
        selection_cfg.get("candidate_audit_paths", []) if isinstance(selection_cfg.get("candidate_audit_paths", []), list) else [],
        languages,
    )
    audit_only_sources = sorted(
        {
            str(row.get("source_id", ""))
            for row in [*policy_audit_only, *candidate_rows]
            if str(row.get("source_id", "")).strip()
            and str(row.get("source_id", "")).strip() not in accepted_source_ids
        }
    )
    planned_tokens = sum(int(row["target_estimated_tokens"]) for row in plan_rows)
    hq_tokens = sum(int(row["target_estimated_tokens"]) for row in plan_rows if str(row["source_class"]).startswith("hq_"))
    hq_stem_tokens = sum(int(row["target_estimated_tokens"]) for row in plan_rows if row["source_class"] == "hq_stem")
    hq_reference_tokens = sum(
        int(row["target_estimated_tokens"]) for row in plan_rows if row["source_class"] == "hq_reference"
    )
    fallback_tokens = sum(int(row["target_estimated_tokens"]) for row in plan_rows if row["source_id"] == fallback_source_id)
    unfilled_tokens = sum(int(row["unfilled_estimated_tokens"]) for row in language_rows)
    return {
        "schema_version": 1,
        "blend_id": str(config.get("blend_id", "hq_first_token_plan")),
        "source_inventory": str(inventory_path),
        "source_policy": str(policy_path),
        "language_map": str(language_map),
        "languages": languages,
        "target": {
            "unit": "tokens",
            "token_count_type": "estimated_from_availability_proxy",
            "availability_proxy": str(language_policy.get("availability_proxy", "chars")),
            "chars_per_estimated_token": float(language_policy.get("chars_per_estimated_token", 4.0) or 4.0),
            "chars_per_word": float(language_policy.get("chars_per_word", 5.0) or 5.0),
            "bytes_per_estimated_token": float(language_policy.get("bytes_per_estimated_token", 4.0) or 4.0),
            "total_tokens": total_tokens,
            "planned_estimated_tokens": planned_tokens,
            "min_estimated_tokens_per_language": floor,
            "max_estimated_tokens_per_language": cap,
            "alpha": alpha,
            "allow_upsample": allow_upsample,
            "max_repeat_factor": max_repeat_factor,
            "max_hq_stem_share_per_language": max_hq_stem_share,
        },
        "language_quotas": language_rows,
        "plan": plan_rows,
        "audit_only_candidates": candidate_rows,
        "policy_audit_only_sources": policy_audit_only,
        "summary": {
            "languages": len(languages),
            "target_total_tokens": total_tokens,
            "planned_estimated_tokens": planned_tokens,
            "unfilled_estimated_tokens": unfilled_tokens,
            "hq_allocated_estimated_tokens": hq_tokens,
            "hq_stem_allocated_estimated_tokens": hq_stem_tokens,
            "hq_reference_allocated_estimated_tokens": hq_reference_tokens,
            "fineweb2_fallback_estimated_tokens": fallback_tokens,
            "languages_below_floor_due_to_availability": len(
                [row for row in language_rows if row["below_floor_due_to_availability"]]
            ),
            "languages_with_hq_metadata_gaps": len([row for row in language_rows if row["hq_metadata_gap_source_ids"]]),
            "audit_only_candidate_sources": audit_only_sources,
        },
    }


def _write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "language",
        "source_id",
        "source_class",
        "domain",
        "intended_stage",
        "priority",
        "target_estimated_tokens",
        "available_estimated_tokens",
        "repeat_factor",
        "proxy_unit",
        "proxy_count",
        "available_documents",
        "available_chars",
        "available_words",
        "available_tokens",
        "available_bytes",
        "status",
        "reason",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _write_language_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "language",
        "name",
        "family",
        "resource_availability",
        "available_estimated_tokens_for_quota",
        "quota_estimated_tokens",
        "floor_estimated_tokens",
        "cap_estimated_tokens",
        "below_floor_due_to_availability",
        "language_repeat_factor",
        "hq_allocated_estimated_tokens",
        "hq_stem_allocated_estimated_tokens",
        "hq_reference_allocated_estimated_tokens",
        "hq_stem_share_of_language_quota",
        "max_hq_stem_share_per_language",
        "fineweb2_fallback_estimated_tokens",
        "unfilled_estimated_tokens",
        "accepted_hq_source_ids",
        "hq_metadata_gap_source_ids",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: ",".join(row.get(field, [])) if isinstance(row.get(field), list) else row.get(field, "")
                    for field in fields
                }
            )


def _write_candidate_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["source_id", "languages", "stage", "status", "reason"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: ",".join(row.get(field, [])) if isinstance(row.get(field), list) else row.get(field, "")
                    for field in fields
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build HQ/STEM-first token sampling plan.")
    parser.add_argument("--config", default="configs/corpus_blends/l201_hq_stem_alpha03_10b.json")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-plan-tsv", required=True)
    parser.add_argument("--output-language-tsv", required=True)
    parser.add_argument("--output-candidate-tsv", required=True)
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    config_path = _repo_path(repo_root, args.config)
    config = _load_json(config_path)
    manifest = build_plan(repo_root, config)
    manifest["corpus_blend"] = str(config_path)

    output_json = _repo_path(repo_root, args.output_json)
    output_tsv = _repo_path(repo_root, args.output_plan_tsv)
    output_language_tsv = _repo_path(repo_root, args.output_language_tsv)
    output_candidate_tsv = _repo_path(repo_root, args.output_candidate_tsv)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_tsv(output_tsv, manifest["plan"])
    _write_language_tsv(output_language_tsv, manifest["language_quotas"])
    _write_candidate_tsv(output_candidate_tsv, [*manifest["policy_audit_only_sources"], *manifest["audit_only_candidates"]])
    print(f"[OK] hq_first_token_plan={output_json}")
    print(f"[OK] plan_tsv={output_tsv}")
    print(f"[OK] language_tsv={output_language_tsv}")
    print(f"[OK] candidate_tsv={output_candidate_tsv}")
    print(
        "[OK] "
        f"languages={manifest['summary']['languages']} "
        f"planned_estimated_tokens={manifest['summary']['planned_estimated_tokens']} "
        f"hq_estimated_tokens={manifest['summary']['hq_allocated_estimated_tokens']} "
        f"fineweb2_estimated_tokens={manifest['summary']['fineweb2_fallback_estimated_tokens']} "
        f"unfilled_estimated_tokens={manifest['summary']['unfilled_estimated_tokens']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
