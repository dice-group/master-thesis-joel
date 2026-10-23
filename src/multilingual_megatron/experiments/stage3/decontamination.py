#!/usr/bin/env python3
"""Benchmark decontamination index and scanner for Stage 3 corpora.

Benchmarks (FLORES+ dev/devtest, Belebele passages and questions) are
normalized (NFKC, casefold, whitespace collapsed) and every window of
``window_chars`` code points is hashed into a sorted uint64 index. Character
windows work for scripts without spaces. Shorter ``dense_window_chars``
windows are added wherever at least ``dense_min_fraction`` of the window is
Han or Kana, because short Chinese or Japanese benchmark sentences fall below
the default window, also inside otherwise non-CJK documents. Alphabetic and
abugida scripts keep only the long window, since short windows there match
stock phrases. Windows of different lengths never collide by construction because
each length is hashed with its own seed. A document is flagged when at least
``min_matching_windows`` of its windows, sampled every ``scan_stride``
characters, occur in the index. Both sides of every language
are covered because each benchmark language file is indexed.

    PYTHONPATH=src:. python -m multilingual_megatron.experiments.stage3.decontamination \
        build --config configs/stage3/data/decontamination_v1.json
    PYTHONPATH=src:. python -m multilingual_megatron.experiments.stage3.decontamination \
        scan --config configs/stage3/data/decontamination_v1.json --jsonl a.jsonl [...] --report r.json

Per-language release scan (one Slurm array task per language-map index, then
one summary):

    ... decontamination scan-release --config ... --language-map ... \
        --release-root <bootstrap root> --language-index $SLURM_ARRAY_TASK_ID
    ... decontamination summarize --config ... --language-map ... --release-root <bootstrap root>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

TOOL_ID = "stage3_benchmark_decontamination_v1"
_BASE = np.uint64(0x100000001B3)
_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _WS.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def _mix(values: np.ndarray) -> np.ndarray:
    """SplitMix64 finalizer so polynomial hashes spread over the full range."""

    z = values.copy()
    z ^= z >> np.uint64(30)
    z *= np.uint64(0xBF58476D1CE4E5B9)
    z ^= z >> np.uint64(27)
    z *= np.uint64(0x94D049BB133111EB)
    z ^= z >> np.uint64(31)
    return z


_DENSE_RANGES = ((0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2FFFF))


def _codes(text: str) -> np.ndarray:
    return np.frombuffer(normalize(text).encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)


def _dense_mask(codes: np.ndarray) -> np.ndarray:
    dense = np.zeros(codes.size, dtype=bool)
    for low, high in _DENSE_RANGES:
        dense |= (codes >= low) & (codes <= high)
    return dense


def _hash_windows(
    codes: np.ndarray, window: int, stride: int, starts: np.ndarray | None = None
) -> np.ndarray:
    if codes.size < window:
        return np.empty(0, dtype=np.uint64)
    if starts is None:
        starts = np.arange(0, codes.size - window + 1, stride)
    acc = np.full(len(starts), window, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for offset in range(window):
            acc = acc * _BASE + codes[starts + offset]
        return _mix(acc)


def window_hashes(text: str, window: int, stride: int = 1) -> np.ndarray:
    """Hash normalized ``window``-character windows starting every ``stride``."""

    return _hash_windows(_codes(text), window, stride)


def text_hashes(text: str, config: Mapping[str, Any], stride: int = 1) -> np.ndarray:
    """All index/scan windows for one text under the configured window policy."""

    codes = _codes(text)
    hashes = [_hash_windows(codes, int(config["window_chars"]), stride)]
    short = int(config["dense_window_chars"])
    if codes.size >= short:
        dense = np.concatenate(([0], np.cumsum(_dense_mask(codes))))
        counts = dense[short:] - dense[:-short]
        starts = np.arange(0, codes.size - short + 1, stride)
        starts = starts[counts[starts] >= float(config["dense_min_fraction"]) * short]
        if starts.size:
            hashes.append(_hash_windows(codes, short, stride, starts))
    return np.concatenate(hashes)


def _benchmark_segments(config: Mapping[str, Any]) -> Iterator[tuple[str, str, str, str]]:
    """Yield (benchmark, file, field, text) for every indexed benchmark segment."""

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    for source in config["benchmarks"]:
        info = api.dataset_info(source["dataset"], revision=source["revision"])
        files = sorted(
            s.rfilename
            for s in info.siblings
            if any(s.rfilename.startswith(prefix) for prefix in source["path_prefixes"])
            and s.rfilename.endswith(".jsonl")
        )
        if not files:
            raise ValueError(f"No benchmark files for {source['dataset']}")
        for name in files:
            path = hf_hub_download(
                source["dataset"], name, repo_type="dataset", revision=source["revision"]
            )
            seen: set[str] = set()
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line)
                    for field in source["text_fields"]:
                        text = record.get(field)
                        if isinstance(text, str) and text not in seen:
                            seen.add(text)
                            yield source["name"], name, field, text


def build_index(config: Mapping[str, Any], output_dir: Path) -> dict[str, Any]:
    chunks: list[np.ndarray] = []
    segments: Counter[str] = Counter()
    short_segments: Counter[str] = Counter()
    files: Counter[str] = Counter()
    seen_files: set[tuple[str, str]] = set()
    for benchmark, name, _field, text in _benchmark_segments(config):
        if (benchmark, name) not in seen_files:
            seen_files.add((benchmark, name))
            files[benchmark] += 1
        hashes = text_hashes(text, config)
        if hashes.size:
            chunks.append(hashes)
            segments[benchmark] += 1
        else:
            short_segments[benchmark] += 1
    index = np.unique(np.concatenate(chunks)) if chunks else np.empty(0, dtype=np.uint64)
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "window_hashes.npy"
    np.save(index_path, index)
    manifest = {
        "schema_version": 1,
        "tool_id": TOOL_ID,
        **_policy(config),
        "normalization": "NFKC, casefold, whitespace runs collapsed to one space, stripped",
        "hash": "polynomial base 0x100000001B3 mod 2^64 over code points, seeded with the window length, SplitMix64 finalizer",
        "benchmarks": [dict(source) for source in config["benchmarks"]],
        "files_per_benchmark": dict(files),
        "indexed_segments": dict(segments),
        "segments_shorter_than_window": dict(short_segments),
        "unique_window_hashes": int(index.size),
        "index_file": index_path.name,
        "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_index(output_dir: Path) -> tuple[np.ndarray, dict[str, Any]]:
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    index_path = output_dir / manifest["index_file"]
    if hashlib.sha256(index_path.read_bytes()).hexdigest() != manifest["index_sha256"]:
        raise ValueError(f"Decontamination index hash mismatch: {index_path}")
    return np.load(index_path), manifest


def _policy(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: config[key]
        for key in ("window_chars", "dense_window_chars", "dense_min_fraction")
    }


def matching_windows(text: str, index: np.ndarray, config: Mapping[str, Any], stride: int) -> int:
    hashes = text_hashes(text, config, stride)
    if not hashes.size or not index.size:
        return 0
    positions = np.searchsorted(index, hashes)
    positions[positions == index.size] = 0
    return int(np.count_nonzero(index[positions] == hashes))


def scan_jsonl(
    paths: Iterable[Path], index: np.ndarray, config: Mapping[str, Any]
) -> dict[str, Any]:
    stride = int(config["scan_stride"])
    threshold = int(config["min_matching_windows"])
    documents: Counter[str] = Counter()
    flagged: Counter[str] = Counter()
    flagged_ids: list[dict[str, Any]] = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                language = str(record.get("language", path.parent.name))
                documents[language] += 1
                hits = matching_windows(record["text"], index, config, stride)
                if hits >= threshold:
                    flagged[language] += 1
                    flagged_ids.append(
                        {"language": language, "id": record.get("document_id", record.get("id")), "matching_windows": hits}
                    )
    return {
        "tool_id": TOOL_ID,
        **_policy(config),
        "scan_stride": stride,
        "min_matching_windows": threshold,
        "documents": sum(documents.values()),
        "flagged_documents": sum(flagged.values()),
        "per_language": {
            language: {"documents": documents[language], "flagged": flagged[language]}
            for language in sorted(documents)
        },
        "flagged": flagged_ids,
    }


RELEASE_FILES = ("train.jsonl", "validation_reserve.jsonl")


def _release_languages(language_map: Path) -> tuple[str, ...]:
    from multilingual_megatron.pipeline.stages.sampling.tools.fineweb_v2_bootstrap.artifacts import (
        _load_languages,
    )

    return _load_languages(language_map)


def scan_release_language(
    config: Mapping[str, Any], release_root: Path, language: str, index: np.ndarray, index_sha256: str
) -> Path:
    paths = [release_root / language / name for name in RELEASE_FILES]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Release files missing: " + ", ".join(missing))
    report = scan_jsonl(paths, index, config)
    report["index_sha256"] = index_sha256
    report["files"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    output = release_root / "decontamination" / f"{language}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return output


def summarize_release(
    config: Mapping[str, Any], release_root: Path, languages: Sequence[str], index_sha256: str
) -> dict[str, Any]:
    per_language: dict[str, dict[str, int]] = {}
    for language in languages:
        report = json.loads((release_root / "decontamination" / f"{language}.json").read_text(encoding="utf-8"))
        if report["index_sha256"] != index_sha256:
            raise ValueError(f"{language} was scanned with a different index")
        for name in RELEASE_FILES:
            if hashlib.sha256((release_root / language / name).read_bytes()).hexdigest() != report["files"][name]:
                raise ValueError(f"{language}/{name} changed after scanning")
        per_language[language] = {
            "documents": int(report["documents"]),
            "flagged": int(report["flagged_documents"]),
        }
    summary = {
        "tool_id": TOOL_ID,
        "index_sha256": index_sha256,
        **_policy(config),
        "scan_stride": int(config["scan_stride"]),
        "min_matching_windows": int(config["min_matching_windows"]),
        "languages": len(per_language),
        "documents": sum(v["documents"] for v in per_language.values()),
        "flagged_documents": sum(v["flagged"] for v in per_language.values()),
        "languages_with_flags": sorted(k for k, v in per_language.items() if v["flagged"]),
        "per_language": per_language,
    }
    output = release_root / "decontamination" / "summary.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--config", required=True)
    scan = sub.add_parser("scan")
    scan.add_argument("--config", required=True)
    scan.add_argument("--jsonl", nargs="+", required=True)
    scan.add_argument("--report", required=True)
    for name in ("scan-release", "summarize"):
        release = sub.add_parser(name)
        release.add_argument("--config", required=True)
        release.add_argument("--language-map", required=True)
        release.add_argument("--release-root", required=True)
        if name == "scan-release":
            release.add_argument("--language-index", type=int, default=-1,
                                 help="Language-map index; negative reads SLURM_ARRAY_TASK_ID.")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    index_dir = Path(config["index_dir"])
    if args.command == "build":
        manifest = build_index(config, index_dir)
        print(json.dumps({k: v for k, v in manifest.items() if k != "benchmarks"}, indent=2))
        return 0
    index, manifest = load_index(index_dir)
    if args.command in ("scan-release", "summarize"):
        languages = _release_languages(Path(args.language_map))
        release_root = Path(args.release_root)
        if args.command == "summarize":
            summary = summarize_release(config, release_root, languages, manifest["index_sha256"])
            print(json.dumps({k: summary[k] for k in ("languages", "documents", "flagged_documents")}, indent=2))
            return 0
        position = args.language_index
        if position < 0:
            import os

            position = int(os.environ["SLURM_ARRAY_TASK_ID"])
        output = scan_release_language(config, release_root, languages[position], index, manifest["index_sha256"])
        print(output)
        return 0
    report = scan_jsonl([Path(p) for p in args.jsonl], index, config)
    report["index_sha256"] = manifest["index_sha256"]
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("documents", "flagged_documents")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
