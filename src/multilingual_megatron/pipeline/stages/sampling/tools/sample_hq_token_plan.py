#!/usr/bin/env python3
"""Materialize a bounded sample from an HQ-first token plan."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterable


OCCIGLOT_TO_L201 = {
    "ces_Latn": "cs",
    "deu_Latn": "de",
    "ell_Grek": "el",
    "spa_Latn": "es",
    "fra_Latn": "fr",
    "ita_Latn": "it",
    "nld_Latn": "nl",
    "pol_Latn": "pl",
    "por_Latn": "pt",
    "slk_Latn": "sk",
}


_DEFAULT_PRIORITY = 999999
_FINEWEB2_FALLBACK_SOURCE_CLASS = "fineweb2_fallback"


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _repo_path(repo_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repo_root / path


def _load_dataset_stream(source_id: str, language: str):
    from datasets import load_dataset

    if source_id == "fineweb2":
        pattern = f"hf://datasets/HuggingFaceFW/fineweb-2/data/{language}/train/*.parquet"
        return load_dataset("parquet", data_files={"train": pattern}, split="train", streaming=True)
    if source_id == "fineweb2_hq":
        pattern = f"hf://datasets/epfml/FineWeb2-HQ/{language}/*.parquet"
        return load_dataset("parquet", data_files={"train": pattern}, split="train", streaming=True)
    if source_id == "occiglot_fineweb_v1":
        occiglot_lang = OCCIGLOT_TO_L201.get(language)
        if not occiglot_lang:
            raise ValueError(f"Occiglot language mapping missing for {language}")
        pattern = f"hf://datasets/occiglot/occiglot-fineweb-v1.0/data/filtered/{occiglot_lang}/**/*.parquet"
        return load_dataset("parquet", data_files={"train": pattern}, split="train", streaming=True)
    if source_id == "opencsg_fineweb_edu_chinese_v2_2":
        pattern = "hf://datasets/opencsg/Fineweb-Edu-Chinese-V2.2/2_3/*.parquet"
        return load_dataset("parquet", data_files={"train": pattern}, split="train", streaming=True)
    if source_id == "arabicweb24":
        return load_dataset("lightonai/ArabicWeb24", split="train", streaming=True)
    if source_id == "baai_cci3_hq":
        return load_dataset("BAAI/CCI3-HQ", split="train", streaming=True)
    if source_id == "fineweb_edu":
        return load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    if source_id == "nemotron_cc_math_v1":
        return load_dataset("nvidia/Nemotron-CC-Math-v1", "4plus", split="train", streaming=True)
    if source_id == "nemotron_cc_v2":
        pattern = "hf://datasets/nvidia/Nemotron-CC-v2/High-Quality/*.parquet"
        return load_dataset("parquet", data_files={"train": pattern}, split="train", streaming=True)
    if source_id == "nemotron_cc_v2_1":
        pattern = "hf://datasets/nvidia/Nemotron-CC-v2.1/High-Quality/*.parquet"
        return load_dataset("parquet", data_files={"train": pattern}, split="train", streaming=True)
    if source_id == "finemath":
        return load_dataset("HuggingFaceTB/finemath", "finemath-3plus", split="train", streaming=True)
    if source_id == "openwebmath":
        return load_dataset("open-web-math/open-web-math", split="train", streaming=True)
    if source_id == "swallow_math_v2":
        return load_dataset("tokyotech-llm/swallow-math-v2", "swallow-math-v2-textbook", split="train", streaming=True)
    if source_id == "nemotron_pretraining_specialized_v1":
        return load_dataset(
            "nvidia/Nemotron-Pretraining-Specialized-v1",
            "Nemotron-Pretraining-Math-Textbooks",
            split="train",
            streaming=True,
        )
    raise NotImplementedError(f"No sampling adapter for source_id={source_id}")


def _is_transient_dataset_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in ("500 server error", "502 bad gateway", "503 service unavailable", "504 gateway"))


def _load_dataset_stream_with_retries(source_id: str, language: str, attempts: int, sleep_seconds: float):
    last_error: Exception | None = None
    for attempt in range(max(1, attempts)):
        try:
            return _load_dataset_stream(source_id, language)
        except Exception as exc:
            last_error = exc
            if attempt + 1 >= max(1, attempts) or not _is_transient_dataset_error(exc):
                raise
            time.sleep(max(0.0, sleep_seconds))
    assert last_error is not None
    raise last_error


def _is_pending_gated_access(exc: Exception) -> bool:
    message = str(exc).lower()
    return (
        "awaiting a review" in message
        or "cannot access gated repo" in message
        or "403 client error" in message
        or "gatedrepoerror" in type(exc).__name__.lower()
    )


def _extract_text(example: dict[str, Any]) -> str:
    for key in ("text", "content", "markdown", "document"):
        value = example.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _estimate_tokens(text: str, example: dict[str, Any], chars_per_token: float) -> int:
    token_count = example.get("token_count")
    if isinstance(token_count, (int, float)) and token_count > 0:
        return int(token_count)
    if isinstance(token_count, str) and token_count.strip():
        try:
            parsed = int(float(token_count))
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return max(1, int(math.ceil(len(text) / chars_per_token)))


def _stable_doc_id(source_id: str, language: str, example: dict[str, Any], text: str) -> str:
    for key in ("id", "uuid", "url"):
        value = example.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    digest = hashlib.sha1(f"{source_id}\n{language}\n{text[:1000]}".encode("utf-8")).hexdigest()
    return digest


def _scale_rows(plan: dict[str, Any], total_estimated_tokens: int, min_row_tokens: int) -> list[dict[str, Any]]:
    plan_total = int(plan.get("summary", {}).get("planned_estimated_tokens", 0) or 0)
    if plan_total <= 0:
        raise ValueError("plan summary has no planned_estimated_tokens")
    scale = float(total_estimated_tokens) / float(plan_total)
    rows: list[dict[str, Any]] = []
    for row in plan.get("plan", []):
        if not isinstance(row, dict):
            continue
        source_id = str(row.get("source_id", "")).strip()
        language = str(row.get("language", "")).strip()
        planned = int(row.get("target_estimated_tokens", 0) or 0)
        if not source_id or not language or planned <= 0:
            continue
        target = int(round(planned * scale))
        if target <= 0 and min_row_tokens > 0:
            target = min_row_tokens
        if target <= 0:
            continue
        out = dict(row)
        out["sample_target_estimated_tokens"] = target
        rows.append(out)
    return rows


def _priority_value(row: dict[str, Any]) -> int:
    value = row.get("priority", _DEFAULT_PRIORITY)
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return _DEFAULT_PRIORITY


def _sampling_priority_key(row: dict[str, Any]) -> tuple[int, int]:
    source_class = str(row.get("source_class", ""))
    fallback_rank = 1 if source_class == _FINEWEB2_FALLBACK_SOURCE_CLASS else 0
    return (fallback_rank, _priority_value(row))


def _order_rows_for_sampling(rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Order rows for global-dedup sampling while preserving tier diversity.

    Lower numeric priority wins. FineWeb2 fallback rows are always sampled after
    HQ and other non-fallback rows, so overlapping fallback text cannot claim
    seen_hashes before a higher-quality source. Python's stable sort preserves
    the seeded shuffle order within equivalent priority tiers.
    """
    ordered = list(rows)
    rng.shuffle(ordered)
    ordered.sort(key=_sampling_priority_key)
    return ordered


def _write_jsonl_row(handle, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "language",
        "source_id",
        "source_class",
        "target_estimated_tokens",
        "emitted_estimated_tokens",
        "emitted_documents",
        "upsampled_estimated_tokens",
        "upsampled_documents",
        "scanned_documents",
        "dedup_dropped_documents",
        "status",
        "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample a bounded corpus from an HQ-first token plan.")
    parser.add_argument("--plan-json", required=True)
    parser.add_argument("--source-inventory", default="configs/data_sources/source_inventory.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--total-estimated-tokens", type=int, default=1_000_000)
    parser.add_argument("--min-row-estimated-tokens", type=int, default=0)
    parser.add_argument("--chars-per-estimated-token", type=float, default=4.0)
    parser.add_argument("--max-documents-per-row", type=int, default=500)
    parser.add_argument("--max-scan-documents-per-row", type=int, default=5000)
    parser.add_argument("--allow-row-upsampling", action="store_true")
    parser.add_argument("--max-upsample-cache-documents", type=int, default=1_000_000)
    parser.add_argument("--max-upsample-cache-estimated-tokens", type=int, default=250_000_000)
    parser.add_argument("--include-gated", action="store_true")
    parser.add_argument("--dataset-load-retries", type=int, default=3)
    parser.add_argument("--dataset-load-retry-sleep-seconds", type=float, default=5.0)
    parser.add_argument("--languages", default="", help="Optional comma-separated language filter for debugging.")
    parser.add_argument("--source-ids", default="", help="Optional comma-separated source-id filter for debugging.")
    parser.add_argument("--max-plan-rows", type=int, default=0, help="Optional cap on sampled positive plan rows.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    plan_path = _repo_path(repo_root, args.plan_json)
    inventory_path = _repo_path(repo_root, args.source_inventory)
    output_dir = _repo_path(repo_root, args.output_dir)
    plan = _load_json(plan_path)
    inventory = _load_json(inventory_path)
    sources = inventory.get("sources", {})
    if not isinstance(sources, dict):
        raise ValueError("source inventory must contain object key 'sources'")
    if output_dir.exists():
        if not args.force:
            raise SystemExit(f"Output directory exists; pass --force to replace: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = _scale_rows(plan, args.total_estimated_tokens, args.min_row_estimated_tokens)
    language_filter = {item.strip() for item in args.languages.split(",") if item.strip()}
    source_filter = {item.strip() for item in args.source_ids.split(",") if item.strip()}
    if language_filter:
        rows = [row for row in rows if str(row.get("language", "")) in language_filter]
    if source_filter:
        rows = [row for row in rows if str(row.get("source_id", "")) in source_filter]
    rng = random.Random(args.seed)
    rows = _order_rows_for_sampling(rows, rng)
    if args.max_plan_rows > 0:
        rows = rows[: args.max_plan_rows]

    seen_hashes: set[str] = set()
    report_rows: list[dict[str, Any]] = []
    data_files_by_language: dict[str, Path] = {}
    handles: dict[str, Any] = {}

    try:
        for row in rows:
            language = str(row["language"])
            source_id = str(row["source_id"])
            source_cfg = sources.get(source_id, {})
            source_type = str(source_cfg.get("type", ""))
            target = int(row["sample_target_estimated_tokens"])
            status = "ok"
            error = ""
            emitted_tokens = 0
            emitted_docs = 0
            upsampled_tokens = 0
            upsampled_docs = 0
            scanned_docs = 0
            dedup_dropped = 0
            stream_exhausted = True
            row_cache: list[dict[str, Any]] = []
            row_cache_tokens = 0
            repeat_factor = float(row.get("repeat_factor", 0.0) or 0.0)
            cache_for_upsampling = args.allow_row_upsampling and repeat_factor > 1.0

            if source_type.endswith("_gated") and not args.include_gated:
                report_rows.append(
                    {
                        "language": language,
                        "source_id": source_id,
                        "source_class": row.get("source_class", ""),
                        "target_estimated_tokens": target,
                        "emitted_estimated_tokens": 0,
                        "emitted_documents": 0,
                        "upsampled_estimated_tokens": 0,
                        "upsampled_documents": 0,
                        "scanned_documents": 0,
                        "dedup_dropped_documents": 0,
                        "status": "skipped_gated",
                        "error": "pass --include-gated after access is configured",
                    }
                )
                continue

            try:
                stream = _load_dataset_stream_with_retries(
                    source_id,
                    language,
                    attempts=args.dataset_load_retries,
                    sleep_seconds=args.dataset_load_retry_sleep_seconds,
                )
                for example in stream:
                    scanned_docs += 1
                    if scanned_docs > args.max_scan_documents_per_row:
                        status = "shortfall_scan_limit" if emitted_tokens < target else "ok"
                        stream_exhausted = False
                        break
                    if not isinstance(example, dict):
                        continue
                    text = _extract_text(example)
                    if not text:
                        continue
                    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
                    if digest in seen_hashes:
                        dedup_dropped += 1
                        continue
                    seen_hashes.add(digest)
                    estimated_tokens = _estimate_tokens(text, example, args.chars_per_estimated_token)
                    record = {
                        "language": language,
                        "text": text,
                        "source_id": source_id,
                        "source_class": row.get("source_class", ""),
                        "source_domain": row.get("domain", source_cfg.get("domain", "")),
                        "source_role": source_cfg.get("role", ""),
                        "source_document_id": _stable_doc_id(source_id, language, example, text),
                        "estimated_tokens": estimated_tokens,
                        "plan_target_estimated_tokens": int(row.get("target_estimated_tokens", 0) or 0),
                        "sample_target_estimated_tokens": target,
                        "corpus_blend": plan.get("blend_id", ""),
                    }
                    lang_dir = output_dir / language
                    lang_dir.mkdir(parents=True, exist_ok=True)
                    shard = data_files_by_language.setdefault(language, lang_dir / "part_000.jsonl")
                    if language not in handles:
                        handles[language] = shard.open("w", encoding="utf-8")
                    _write_jsonl_row(handles[language], record)
                    if (
                        cache_for_upsampling
                        and len(row_cache) < args.max_upsample_cache_documents
                        and row_cache_tokens + estimated_tokens <= args.max_upsample_cache_estimated_tokens
                    ):
                        row_cache.append(record)
                        row_cache_tokens += estimated_tokens
                    emitted_tokens += estimated_tokens
                    emitted_docs += 1
                    if emitted_tokens >= target or emitted_docs >= args.max_documents_per_row:
                        stream_exhausted = False
                        break
                if emitted_tokens < target and stream_exhausted and cache_for_upsampling and row_cache:
                    repeat_index = 1
                    cursor = 0
                    while emitted_tokens < target:
                        base = row_cache[cursor % len(row_cache)]
                        repeated = dict(base)
                        repeated["upsampled"] = True
                        repeated["upsample_repeat_index"] = repeat_index
                        repeated["source_document_id"] = f"{base['source_document_id']}#repeat-{repeat_index}"
                        _write_jsonl_row(handles[language], repeated)
                        emitted_tokens += int(repeated["estimated_tokens"])
                        emitted_docs += 1
                        upsampled_tokens += int(repeated["estimated_tokens"])
                        upsampled_docs += 1
                        cursor += 1
                        if cursor % len(row_cache) == 0:
                            repeat_index += 1
                if emitted_docs <= 0:
                    status = "empty"
                elif emitted_tokens < target and status == "ok":
                    status = "shortfall"
            except Exception as exc:
                status = "gated_access_pending" if _is_pending_gated_access(exc) else "error"
                error = f"{type(exc).__name__}: {exc}"

            report_rows.append(
                {
                    "language": language,
                    "source_id": source_id,
                    "source_class": row.get("source_class", ""),
                    "target_estimated_tokens": target,
                    "emitted_estimated_tokens": emitted_tokens,
                    "emitted_documents": emitted_docs,
                    "upsampled_estimated_tokens": upsampled_tokens,
                    "upsampled_documents": upsampled_docs,
                    "scanned_documents": scanned_docs,
                    "dedup_dropped_documents": dedup_dropped,
                    "status": status,
                    "error": error,
                }
            )
    finally:
        for handle in handles.values():
            handle.close()

    report_path = output_dir / "sampling_report.tsv"
    _write_report(report_path, report_rows)
    data_files = [str(path.resolve()) for _language, path in sorted(data_files_by_language.items())]
    emitted_by_status: dict[str, int] = {}
    for row in report_rows:
        emitted_by_status[str(row["status"])] = emitted_by_status.get(str(row["status"]), 0) + 1
    manifest = {
        "schema_version": 1,
        "source_type": "hq_token_plan_sample",
        "plan_json": str(plan_path),
        "source_inventory": str(inventory_path),
        "output_dir": str(output_dir.resolve()),
        "requested_total_estimated_tokens": args.total_estimated_tokens,
        "emitted_estimated_tokens": sum(int(row["emitted_estimated_tokens"]) for row in report_rows),
        "emitted_documents": sum(int(row["emitted_documents"]) for row in report_rows),
        "languages": sorted(data_files_by_language),
        "data_files": data_files,
        "sampling_report_tsv": str(report_path.resolve()),
        "status_counts": emitted_by_status,
        "seed": args.seed,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[OK] output_dir={output_dir}")
    print(f"[OK] manifest={manifest_path}")
    print(f"[OK] report={report_path}")
    print(f"[OK] emitted_documents={manifest['emitted_documents']} emitted_estimated_tokens={manifest['emitted_estimated_tokens']}")
    print(f"[OK] status_counts={json.dumps(emitted_by_status, sort_keys=True)}")
    sys.stdout.flush()
    sys.stderr.flush()
    # datasets/pyarrow can leave background finalizers that abort during Python
    # shutdown in this environment.  All artifacts are written by this point.
    os._exit(0)


if __name__ == "__main__":
    main()
