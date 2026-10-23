#!/usr/bin/env python3
"""Select the nested Stage 3 K500 FineWeb2 language set.

K500 keeps the frozen thesis K200 map as an exact ordered prefix and extends it
with the same availability policy that selected K200's non-ATLAS languages:
one script per ISO-639-3 language (highest train word count), ranked by train
documents, then train words, then subset identifier. Every input is pinned by
SHA-256 and the selection writes a versioned-v2 language map plus a
per-language inventory used for resource tiers and evaluation flags.

Run from the repository root:

    PYTHONPATH=src:. python -m multilingual_megatron.experiments.stage3.language_selection \
        --config configs/stage3/data/k500_selection_v1.json
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from multilingual_megatron.contracts.ab_v2 import language_set_sha256
from multilingual_megatron.pipeline.stages.sampling.fineweb_v2_policy import sha256_file

SCHEMA_VERSION = 1
TOOL_ID = "stage3_fw2_language_selection_v1"
INVENTORY_COLUMNS = (
    "order",
    "language",
    "cohort",
    "iso639_3",
    "script",
    "name",
    "family",
    "train_documents",
    "train_words",
    "train_utf8_bytes",
    "bible_ratio",
    "wiki_ratio",
    "resource_tier",
    "bible_dominant",
    "rehydration_weights_present",
    "glotcc_parquet_bytes",
    "madlad_clean_gz_bytes",
)


@dataclass(frozen=True)
class SubsetRow:
    subset: str
    code: str
    script: str
    name: str
    family: str
    documents: int
    words: int
    utf8_bytes: int
    bible_ratio: float | None
    wiki_ratio: float | None


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _verify_sha(path: Path, expected: str, label: str) -> None:
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"{label} hash mismatch for {path}: {observed} != {expected}")


def _int(value: str) -> int | None:
    value = value.strip()
    return None if value in ("", "-") else int(float(value))


def _ratio(value: str) -> float | None:
    value = value.strip()
    return None if value in ("", "-") else float(value)


def load_train_subsets(inventory_path: Path) -> dict[str, SubsetRow]:
    """Return released FineWeb2 train subsets keyed by subset identifier."""

    rows: dict[str, SubsetRow] = {}
    with inventory_path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            subset = raw["subset"]
            if raw["split"] != "train" or subset.endswith("_removed"):
                continue
            documents = _int(raw["documents"])
            words = _int(raw["words"])
            utf8_bytes = _int(raw["utf8_bytes"])
            if documents is None or words is None or utf8_bytes is None:
                continue
            rows[subset] = SubsetRow(
                subset=subset,
                code=raw["code"],
                script=raw["script"],
                name=raw["name"],
                family=raw["family"],
                documents=documents,
                words=words,
                utf8_bytes=utf8_bytes,
                bible_ratio=_ratio(raw["bible_ratio"]),
                wiki_ratio=_ratio(raw["wiki_ratio"]),
            )
    if not rows:
        raise ValueError(f"No train subsets found in {inventory_path}")
    return rows


def load_base_languages(base_map_path: Path) -> tuple[list[str], dict[str, Any]]:
    payload = _load_json(base_map_path)
    groups = [key for key in payload if str(key).isdigit()]
    if int(payload.get("schema_version", 0)) < 2 or groups != ["0"]:
        raise ValueError(f"Base map must be a single-group v2 map: {base_map_path}")
    languages = [str(language) for language in payload["0"]["languages"]]
    if language_set_sha256(languages) != payload.get("language_set_sha256"):
        raise ValueError(f"Base map language_set_sha256 does not match: {base_map_path}")
    return languages, payload


def select_additions(
    *,
    subsets: Mapping[str, SubsetRow],
    base_languages: Sequence[str],
    count: int,
    min_documents: int,
    excluded_prefixes: Sequence[str],
    acquirable: Callable[[str], bool],
) -> list[SubsetRow]:
    """Apply the K200 availability policy to the languages outside the base set.

    ``acquirable`` drops subsets the fail-closed FineWeb2 v2 bootstrap cannot
    read (no pinned rehydration weights) before script choice and ranking.
    """

    base_codes = {language.split("_", 1)[0] for language in base_languages}
    best_script: dict[str, SubsetRow] = {}
    for row in subsets.values():
        if row.subset in base_languages or row.code in base_codes:
            continue
        if any(row.subset.startswith(prefix) for prefix in excluded_prefixes):
            continue
        if not acquirable(row.subset):
            continue
        current = best_script.get(row.code)
        if current is None or (row.words, row.subset) > (current.words, current.subset):
            best_script[row.code] = row
    ranked = sorted(
        (row for row in best_script.values() if row.documents >= min_documents),
        key=lambda row: (-row.documents, -row.words, row.subset),
    )
    if len(ranked) < count:
        raise ValueError(f"Only {len(ranked)} eligible languages for {count} additions")
    return ranked[:count]


def resource_tier(utf8_bytes: int | None, thresholds: Mapping[str, float]) -> str:
    if utf8_bytes is None:
        return "unknown"
    for tier in ("high", "mid", "low"):
        if utf8_bytes >= float(thresholds[tier]):
            return tier
    return "very_low"


def build_selection(config_path: Path, repo_root: Path) -> dict[str, Any]:
    config = _load_json(config_path)
    if int(config.get("schema_version", 0)) != SCHEMA_VERSION:
        raise ValueError(f"Unsupported selection config schema: {config_path}")

    def resolve(key: str) -> Path:
        return repo_root / config[key]

    lock = _load_json(resolve("source_lock"))
    inventory_path = resolve("source_inventory")
    weights_path = resolve("rehydration_weights")
    non_english = lock["non_english_corpus"]
    _verify_sha(inventory_path, non_english["language_inventory"]["sha256"], "Inventory")
    _verify_sha(weights_path, non_english["rehydration"]["weights_sha256"], "Rehydration weights")
    base_map_path = resolve("base_language_map")
    _verify_sha(base_map_path, config["base_language_map_sha256"], "Base map")
    tail_sizes_path = resolve("tail_source_sizes")
    _verify_sha(tail_sizes_path, config["tail_source_sizes_sha256"], "Tail source sizes")

    subsets = load_train_subsets(inventory_path)
    base_languages, base_payload = load_base_languages(base_map_path)
    weights = _load_json(weights_path)
    tail_sizes = _load_json(tail_sizes_path)
    glotcc = tail_sizes["glotcc"]["parquet_bytes"]
    madlad = tail_sizes["madlad"]["clean_gz_bytes"]

    overrides = non_english["rehydration"].get("identity_overrides", {})
    target = int(config["target_language_count"])
    eligibility = config["eligibility"]
    additions = select_additions(
        subsets=subsets,
        base_languages=base_languages,
        count=target - len(base_languages),
        min_documents=int(eligibility["min_documents"]),
        excluded_prefixes=tuple(eligibility["excluded_prefixes"]),
        acquirable=lambda subset: subset in weights or subset in overrides,
    )
    languages = base_languages + [row.subset for row in additions]
    if len(languages) != target or len(set(languages)) != target:
        raise ValueError("K500 selection is not a unique ordered set of the target size")

    tiers = config["resource_tier_min_utf8_bytes"]
    bible_threshold = float(config["bible_dominant_min_ratio"])
    inventory: list[dict[str, Any]] = []
    for order, language in enumerate(languages):
        row = subsets.get(language)
        code, script = language.split("_", 1)
        bible = row.bible_ratio if row else None
        inventory.append(
            {
                "order": order,
                "language": language,
                "cohort": "k200" if order < len(base_languages) else "k500_addition",
                "iso639_3": code,
                "script": script,
                "name": row.name if row else "",
                "family": row.family if row else "",
                "train_documents": row.documents if row else "",
                "train_words": row.words if row else "",
                "train_utf8_bytes": row.utf8_bytes if row else "",
                "bible_ratio": "" if bible is None else bible,
                "wiki_ratio": "" if row is None or row.wiki_ratio is None else row.wiki_ratio,
                "resource_tier": resource_tier(row.utf8_bytes if row else None, tiers),
                "bible_dominant": bible is not None and bible >= bible_threshold,
                "rehydration_weights_present": language in weights or language in overrides,
                "glotcc_parquet_bytes": int(glotcc.get(language.replace("_", "-"), 0)),
                "madlad_clean_gz_bytes": int(madlad.get(code, 0)),
            }
        )
    # K200 is frozen (English comes from FineWeb without rehydration weights).
    missing_weights = [
        r["language"]
        for r in inventory
        if r["cohort"] == "k500_addition" and not r["rehydration_weights_present"]
    ]
    if missing_weights:
        raise ValueError("Added languages lack rehydration weights: " + ", ".join(missing_weights))

    language_map = {
        "schema_version": 2,
        "language_set_id": config["selection_id"],
        "language_set_sha256": language_set_sha256(languages),
        "0": {
            "group": "k500",
            "languages": languages,
            "metadata": base_payload["0"].get("metadata", {}),
            "selection_policy": {
                "definition": (
                    "Exact ordered thesis K200 prefix plus the next "
                    f"{len(additions)} FineWeb2 languages under the K200 availability rank"
                ),
                "base_language_map": config["base_language_map"],
                "base_language_set_sha256": base_payload["language_set_sha256"],
                "availability_rank": "train documents descending, then train words descending, then subset identifier",
                "language_unit": "ISO-639-3 language not already represented in K200",
                "script_policy": "retain only the highest-word-count script per ISO language before ranking",
                "excluded_prefixes": list(eligibility["excluded_prefixes"]),
                "min_documents": int(eligibility["min_documents"]),
                "acquisition_requirement": "pinned FineWeb2 rehydration weights or explicit source-lock identity override",
                "observed_added_language_document_floor": additions[-1].documents,
                "selection_config": config_path.relative_to(repo_root).as_posix(),
                "tool_id": TOOL_ID,
            },
        },
    }
    return {"language_map": language_map, "inventory": inventory, "config": config}


def _inventory_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=INVENTORY_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def write_outputs(result: Mapping[str, Any], repo_root: Path, *, check: bool) -> dict[str, str]:
    config = result["config"]
    outputs = {
        config["output_language_map"]: json.dumps(result["language_map"], indent=2) + "\n",
        config["output_inventory"]: _inventory_csv(result["inventory"]),
    }
    for relative, content in outputs.items():
        path = repo_root / relative
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                raise ValueError(f"Committed output differs from regenerated selection: {relative}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    return {relative: sha256_file(repo_root / relative) for relative in outputs}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Regenerate in memory and fail if committed outputs differ.",
    )
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root)
    result = build_selection(repo_root / args.config, repo_root)
    hashes = write_outputs(result, repo_root, check=args.check)
    print(json.dumps({"language_set_sha256": result["language_map"]["language_set_sha256"], "outputs": hashes}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
