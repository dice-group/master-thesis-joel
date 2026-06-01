#!/usr/bin/env python3
"""Build availability rows for accepted HQ/pretraining sources.

The output is intentionally a planning/audit artifact.  Rows from public
Hugging Face repository metadata use file sizes as a conservative proxy, while
rows from dataset cards use the reported token counts already documented in the
source inventory.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi


FINEWEB2_HQ_REPO = "epfml/FineWeb2-HQ"
OCCIGLOT_REPO = "occiglot/occiglot-fineweb-v1.0"
OPENCSG_CHINESE_EDU_REPO = "opencsg/Fineweb-Edu-Chinese-V2.2"

OCCIGLOT_LANGUAGE_MAP = {
    "cs": "ces_Latn",
    "de": "deu_Latn",
    "el": "ell_Grek",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "it": "ita_Latn",
    "nl": "nld_Latn",
    "pl": "pol_Latn",
    "pt": "por_Latn",
    "sk": "slk_Latn",
}

REPORTED_TOKEN_ROWS = [
    {
        "source_id": "arabicweb24",
        "language": "arb_Arab",
        "available_tokens": 28_000_000_000,
        "availability_basis": "dataset_card_reported_tokens_lower_bound",
        "notes": "Dataset card reports more than 28B cleaned/deduplicated Arabic web tokens.",
    },
    {
        "source_id": "fineweb_edu",
        "language": "eng_Latn",
        "available_tokens": 1_300_000_000_000,
        "availability_basis": "dataset_card_reported_tokens",
        "notes": "FineWeb-Edu score>=3 release reports 1.3T tokens.",
    },
    {
        "source_id": "nemotron_cc_v2",
        "language": "eng_Latn",
        "available_tokens": 6_600_000_000_000,
        "availability_basis": "dataset_card_reported_tokens",
        "notes": "Nemotron-CC-v2 reported English HQ web token count.",
    },
    {
        "source_id": "nemotron_cc_v2_1",
        "language": "eng_Latn",
        "available_tokens": 2_500_000_000_000,
        "availability_basis": "dataset_card_reported_tokens",
        "notes": "Nemotron-CC-v2.1 reported new English token count.",
    },
    {
        "source_id": "nemotron_cc_math_v1",
        "language": "eng_Latn",
        "available_tokens": 133_000_000_000,
        "availability_basis": "dataset_card_reported_tokens",
        "notes": "Nemotron-CC-Math-v1 reported 133B-token math pretraining dataset.",
    },
    {
        "source_id": "nemotron_pretraining_specialized_v1",
        "language": "eng_Latn",
        "available_tokens": 270_700_000_000,
        "availability_basis": "dataset_card_reported_tokens",
        "notes": "Specialized v1 inventory reports 270.7B tokens across specialized subsets.",
    },
    {
        "source_id": "swallow_math_v2",
        "language": "eng_Latn",
        "available_tokens": 32_000_000_000,
        "availability_basis": "dataset_card_reported_tokens",
        "notes": "SwallowMath-v2 reports 32B Llama-3 tokens.",
    },
    {
        "source_id": "finemath",
        "language": "eng_Latn",
        "available_tokens": 34_000_000_000,
        "available_documents": 21_400_000,
        "availability_basis": "dataset_card_reported_tokens",
        "notes": "FineMath-3+ reports 34B tokens and 21.4M documents.",
    },
    {
        "source_id": "openwebmath",
        "language": "eng_Latn",
        "available_tokens": 14_700_000_000,
        "available_documents": 6_315_233,
        "availability_basis": "dataset_card_reported_tokens",
        "notes": "OpenWebMath reports 6.3M documents and about 14.7B tokens.",
    },
]


def _repo_path(repo_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repo_root / path


def _parquet_sizes_by_first_path_component(api: HfApi, repo_id: str) -> dict[str, int]:
    info = api.dataset_info(repo_id, files_metadata=True)
    sizes: dict[str, int] = defaultdict(int)
    for item in info.siblings or []:
        filename = item.rfilename
        if not filename.endswith((".parquet", ".arrow")) or "/" not in filename:
            continue
        size = int(getattr(item, "size", 0) or 0)
        sizes[filename.split("/", 1)[0]] += size
    return dict(sizes)


def _occiglot_sizes(api: HfApi) -> dict[str, int]:
    info = api.dataset_info(OCCIGLOT_REPO, files_metadata=True)
    sizes: dict[str, int] = defaultdict(int)
    for item in info.siblings or []:
        filename = item.rfilename
        if not filename.endswith(".parquet"):
            continue
        parts = filename.split("/")
        if len(parts) < 4 or parts[:2] != ["data", "filtered"]:
            continue
        language = OCCIGLOT_LANGUAGE_MAP.get(parts[2])
        if language:
            sizes[language] += int(getattr(item, "size", 0) or 0)
    return dict(sizes)


def _availability_row(
    *,
    source_id: str,
    language: str,
    repo_id: str,
    available_bytes: int,
    availability_basis: str,
    notes: str,
) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "language": language,
        "available_documents": 0,
        "available_chars": 0,
        "available_words": 0,
        "available_tokens": 0,
        "available_bytes": int(available_bytes),
        "availability_basis": availability_basis,
        "availability_repo": repo_id,
        "notes": notes,
    }


def build_rows() -> list[dict[str, Any]]:
    api = HfApi()
    rows: list[dict[str, Any]] = []

    for language, size in sorted(_parquet_sizes_by_first_path_component(api, FINEWEB2_HQ_REPO).items()):
        rows.append(
            _availability_row(
                source_id="fineweb2_hq",
                language=language,
                repo_id=FINEWEB2_HQ_REPO,
                available_bytes=size,
                availability_basis="hf_repo_parquet_bytes_by_language",
                notes="Public repo file-size proxy; replace with exact tokenizer counts after materialization.",
            )
        )

    for language, size in sorted(_occiglot_sizes(api).items()):
        rows.append(
            _availability_row(
                source_id="occiglot_fineweb_v1",
                language=language,
                repo_id=OCCIGLOT_REPO,
                available_bytes=size,
                availability_basis="hf_repo_parquet_bytes_by_language",
                notes="Public repo file-size proxy over data/filtered language partitions.",
            )
        )

    opencsg_bytes = sum(_parquet_sizes_by_first_path_component(api, OPENCSG_CHINESE_EDU_REPO).values())
    rows.append(
        _availability_row(
            source_id="opencsg_fineweb_edu_chinese_v2_2",
            language="cmn_Hani",
            repo_id=OPENCSG_CHINESE_EDU_REPO,
            available_bytes=opencsg_bytes,
            availability_basis="hf_repo_parquet_bytes_total",
            notes="Chinese-only public repo file-size proxy; license gate still applies before training.",
        )
    )

    rows.append(
        {
            "source_id": "baai_cci3_hq",
            "language": "cmn_Hani",
            "available_documents": 0,
            "available_chars": 500_000_000_000,
            "available_words": 0,
            "available_tokens": 0,
            "available_bytes": 0,
            "availability_basis": "dataset_card_reported_500gb_chars_proxy",
            "availability_repo": "BAAI/CCI3-HQ",
            "notes": "Inventory records a high-quality 500GB Chinese subset; use as char proxy until exact counts are exported.",
        }
    )

    for row in REPORTED_TOKEN_ROWS:
        normalized = {
            "available_documents": 0,
            "available_chars": 0,
            "available_words": 0,
            "available_bytes": 0,
            "availability_repo": "",
            **row,
        }
        rows.append(normalized)

    return sorted(rows, key=lambda row: (str(row["source_id"]), str(row["language"])))


def _write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "source_id",
        "language",
        "available_documents",
        "available_chars",
        "available_words",
        "available_tokens",
        "available_bytes",
        "availability_basis",
        "availability_repo",
        "notes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def main() -> int:
    parser = argparse.ArgumentParser(description="Build accepted HQ source availability rows.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-json", default="data_prep/source_availability/hq_source_availability.json")
    parser.add_argument("--output-tsv", default="data_prep/source_availability/hq_source_availability.tsv")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    rows = build_rows()
    payload = {
        "schema_version": 1,
        "description": "Accepted HQ/pretraining source availability for L201 planning. Token rows are reported by dataset cards; byte rows are conservative public Hugging Face repository file-size proxies.",
        "rows": rows,
        "summary": {
            "rows": len(rows),
            "sources": len({str(row["source_id"]) for row in rows}),
            "languages": len({str(row["language"]) for row in rows}),
            "reported_token_sources": len({str(row["source_id"]) for row in rows if int(row.get("available_tokens", 0) or 0) > 0}),
            "byte_proxy_sources": len({str(row["source_id"]) for row in rows if int(row.get("available_bytes", 0) or 0) > 0}),
        },
    }
    output_json = _repo_path(repo_root, args.output_json)
    output_tsv = _repo_path(repo_root, args.output_tsv)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_tsv(output_tsv, rows)
    print(f"[OK] availability_json={output_json}")
    print(f"[OK] availability_tsv={output_tsv}")
    print(
        "[OK] "
        f"rows={payload['summary']['rows']} "
        f"sources={payload['summary']['sources']} "
        f"languages={payload['summary']['languages']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
