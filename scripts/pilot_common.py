#!/usr/bin/env python3
"""Shared helpers for the multilingual MoE pilot artifact generators."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_LANGUAGE_GROUPINGS = {
    12: REPO_ROOT / "configs/pg_language_groupings/12_languages_grouping.json",
    72: REPO_ROOT / "configs/pg_language_groupings/72_languages_grouping.json",
    200: REPO_ROOT / "configs/pg_language_groupings/200_languages_grouping.json",
}
DEFAULT_FINEWEB_DISTRIBUTION = REPO_ROOT / "data_prep/base_data/fineweb2-language-distribution.csv"

TOKENIZER_ID = "multilingual_sp_unigram_64k_k200_s03"
TOKENIZER_VOCAB_SIZE = 64_000
TOKENIZER_MODEL_PATH = "outputs/pipeline_runs/multilingual_moe_pilot/shared_tokenizer/tokenizers/multilingual_sp_unigram_64k_k200_s03/tokenizer.model"
SEQUENCE_LENGTH = 2048
FULL_TOKENS = 16_000_000_000
SMOKE_TOKENS = 50_000_000
INITIAL_TOKENS = 500_000_000
FULL_CHECKPOINTS = [500_000_000, 1_000_000_000, 2_000_000_000, 4_000_000_000, 8_000_000_000, 16_000_000_000]
INITIAL_CHECKPOINTS = [50_000_000, 100_000_000, 250_000_000, 500_000_000]
SMOKE_CHECKPOINTS = [10_000_000, 25_000_000, 50_000_000]

N_ACT_TARGETS = [60_000_000, 150_000_000]
ARCH_TARGETS = [60_000_000, 150_000_000, 400_000_000]
LANGUAGE_COUNTS = [12, 72, 200]
EXPANSION_RATES = [1, 8, 16, 32]
TOPKS = [1, 2, 4]


def relpath(path: Path | str) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except Exception:
        return str(p)


def mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    mkdir(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    mkdir(path.parent)
    if fieldnames is None:
        keys: list[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def flatten_language_grouping(path: Path) -> list[dict[str, Any]]:
    grouping = read_json(path)
    out: list[dict[str, Any]] = []
    for group_id, group_payload in grouping.items():
        languages = group_payload.get("languages", [])
        metadata = group_payload.get("metadata", {})
        for language in languages:
            meta = metadata.get(language, {})
            out.append(
                {
                    "language": language,
                    "group_id": str(group_id),
                    "name": meta.get("name", ""),
                    "family": meta.get("family", ""),
                    "resource_availability": meta.get("resource_availability", ""),
                    "subset": meta.get("subset", language),
                }
            )
    seen = set()
    deduped = []
    for item in out:
        language = item["language"]
        if language in seen:
            continue
        seen.add(language)
        deduped.append(item)
    return deduped


def load_fineweb_unique_tokens(path: Path = DEFAULT_FINEWEB_DISTRIBUTION) -> dict[str, dict[str, Any]]:
    rows = read_csv(path)
    by_language: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("split") != "train":
            continue
        language = str(row.get("subset", "")).strip()
        if not language or language.endswith("_removed"):
            continue
        words_raw = str(row.get("words", "")).strip()
        docs_raw = str(row.get("documents", "")).strip()
        bytes_raw = str(row.get("utf8_bytes", "")).strip()
        try:
            words = int(float(words_raw)) if words_raw not in {"", "-"} else 0
        except ValueError:
            words = 0
        try:
            documents = int(float(docs_raw)) if docs_raw not in {"", "-"} else 0
        except ValueError:
            documents = 0
        try:
            utf8_bytes = int(float(bytes_raw)) if bytes_raw not in {"", "-"} else 0
        except ValueError:
            utf8_bytes = 0
        # FineWeb2 reports words, not exact tokenizer tokens. Use words as the
        # stable unique-token proxy for this first planning pass.
        by_language[language] = {
            "U_l": max(words, 0),
            "documents": documents,
            "utf8_bytes": utf8_bytes,
            "name": row.get("name", ""),
            "family": row.get("family", ""),
            "resource_availability": row.get("resource_availability", ""),
        }
    return by_language


def parse_int_list(raw: str | list[int]) -> list[int]:
    if isinstance(raw, list):
        return [int(item) for item in raw]
    return [int(item) for item in str(raw).replace(",", " ").split() if item.strip()]


def target_label(n_act: int) -> str:
    if n_act % 1_000_000 == 0:
        return f"{n_act // 1_000_000:03d}m"
    return str(n_act)


def run_id(n_act: int, language_count: int, expansion_rate: int, topk: int) -> str:
    return f"n{target_label(n_act)}_k{language_count:03d}_r{expansion_rate:02d}_top{topk}"


def is_selected_full(n_act: int, language_count: int, expansion_rate: int, topk: int) -> bool:
    main = n_act in N_ACT_TARGETS and language_count in LANGUAGE_COUNTS and expansion_rate in EXPANSION_RATES and topk == 1
    ablation = (
        n_act == 150_000_000
        and language_count in {72, 200}
        and expansion_rate in {16, 32}
        and topk in {2, 4}
    )
    return main or ablation


def is_smoke(n_act: int, language_count: int, expansion_rate: int, topk: int) -> bool:
    return n_act == 60_000_000 and language_count == 200 and expansion_rate in EXPANSION_RATES and topk == 1


def is_initial(n_act: int, language_count: int, expansion_rate: int, topk: int) -> bool:
    return n_act in N_ACT_TARGETS and language_count in {12, 200} and expansion_rate in {1, 16} and topk == 1


def constant_active_expert_hidden(d_ff: int, topk: int) -> int:
    return int(math.ceil(int(d_ff) / max(1, int(topk))))


def physical_experts(expansion_rate: int, topk: int) -> int:
    if int(expansion_rate) <= 1:
        return 0
    return int(expansion_rate) * int(topk)


def theoretical_flops(n_act: int, tokens: int) -> float:
    return 6.0 * float(n_act) * float(tokens)
