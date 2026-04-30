#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Preprocess multilingual JSONL shards into Megatron GPT bin/idx prefixes.

This is the bridge between the copied multilingual sampling pipeline and
Megatron Bridge's GPTDatasetConfig contract. It keeps one data prefix per
language so the training stage can build explicit per-language blends.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return path.open("r", encoding="utf-8", errors="ignore")


def _extract_language(path: Path, shard_root: Path, obj: object | None) -> str:
    if isinstance(obj, dict):
        for key in ("language", "lang", "subset"):
            value = obj.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    rel = path.relative_to(shard_root)
    if len(rel.parts) > 1:
        # FineWeb-style samples are stored as samples/<lang>/00000.jsonl.gz.
        # Use the parent directory as the language, not the container name.
        return rel.parts[-2]
    name = path.name
    for suffix in (".jsonl.gz", ".jsonl"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def _iter_jsonl(path: Path, shard_root: Path) -> Iterable[tuple[str, str]]:
    with _open_text(path) as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            obj: object | None = None
            text = raw
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict):
                value = obj.get("text")
                if not isinstance(value, str) or not value.strip():
                    continue
                text = value
            language = _extract_language(path, shard_root, obj)
            yield language, text


def _discover_jsonl(shard_root: Path) -> list[Path]:
    paths = sorted(shard_root.rglob("*.jsonl"))
    paths.extend(sorted(shard_root.rglob("*.jsonl.gz")))
    return paths


def _write_language_inputs(shard_root: Path, work_dir: Path) -> dict[str, dict[str, object]]:
    grouped_paths: dict[str, Path] = {}
    counts: dict[str, int] = defaultdict(int)
    source_files: dict[str, set[str]] = defaultdict(set)
    for source in _discover_jsonl(shard_root):
        for language, text in _iter_jsonl(source, shard_root):
            safe_language = language.replace("/", "_")
            target = grouped_paths.setdefault(safe_language, work_dir / f"{safe_language}.jsonl")
            with target.open("a", encoding="utf-8") as out:
                out.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            counts[safe_language] += 1
            source_files[safe_language].add(str(source))

    return {
        language: {
            "input": str(grouped_paths[language]),
            "documents": counts[language],
            "source_files": sorted(source_files[language]),
        }
        for language in sorted(grouped_paths)
    }


def _weights(languages: list[str], docs: dict[str, int], policy: str) -> list[float] | None:
    if policy == "none":
        return None
    if policy == "equal":
        return [1.0 for _ in languages]
    if policy == "proportional_documents":
        return [float(max(1, docs[language])) for language in languages]
    raise ValueError(f"Unsupported blend weight policy: {policy}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge-root", required=True)
    parser.add_argument("--shard-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tokenizer-type", default="HuggingFaceTokenizer")
    parser.add_argument("--tokenizer-model", required=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--append-eod", action="store_true")
    parser.add_argument("--log-interval", type=int, default=1000)
    parser.add_argument("--launcher", choices=["python", "uv"], default="python")
    parser.add_argument("--python-executable", default=sys.executable)
    parser.add_argument(
        "--blend-weight-policy",
        choices=["equal", "proportional_documents", "none"],
        default="equal",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    bridge_root = Path(args.bridge_root).resolve()
    shard_root = Path(args.shard_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    preprocess = bridge_root / "3rdparty" / "Megatron-LM" / "tools" / "preprocess_data.py"
    if not preprocess.exists():
        raise SystemExit(f"Missing Megatron preprocess script: {preprocess}")
    if not shard_root.exists():
        raise SystemExit(f"Missing shard directory: {shard_root}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "megatron_data_manifest.json"
    if args.force and output_dir.exists():
        for child in output_dir.glob("*"):
            if child.is_file() and child.name != manifest_path.name:
                child.unlink()
            elif child.is_dir() and child.name == "_work":
                shutil.rmtree(child)

    work_dir = output_dir / "_work"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    language_inputs = _write_language_inputs(shard_root, work_dir)
    if not language_inputs:
        raise SystemExit(f"No JSONL documents found under {shard_root}")

    prefixes: list[str] = []
    docs: dict[str, int] = {}
    with tempfile.TemporaryDirectory(prefix="megatron_preprocess_") as tmp:
        tmp_path = Path(tmp)
        for language, info in language_inputs.items():
            output_prefix = output_dir / language
            final_prefix = f"{output_prefix}_text_document"
            docs[language] = int(info["documents"])
            if not ((Path(final_prefix + ".bin")).exists() and (Path(final_prefix + ".idx")).exists()):
                if args.launcher == "uv":
                    cmd = ["uv", "run", "--no-sync", "python", str(preprocess)]
                else:
                    cmd = [str(args.python_executable), str(preprocess)]
                cmd.extend(
                    [
                        "--input",
                        str(info["input"]),
                        "--output-prefix",
                        str(output_prefix),
                        "--tokenizer-type",
                        str(args.tokenizer_type),
                        "--tokenizer-model",
                        str(args.tokenizer_model),
                        "--workers",
                        str(int(args.workers)),
                        "--log-interval",
                        str(int(args.log_interval)),
                    ]
                )
                if args.trust_remote_code:
                    cmd.append("--trust-remote-code")
                if args.append_eod:
                    cmd.append("--append-eod")
                env = dict(os.environ)
                env["TMPDIR"] = str(tmp_path)
                env["TMP"] = str(tmp_path)
                env["TEMP"] = str(tmp_path)
                env["PYTHONPATH"] = (
                    f"{bridge_root / '3rdparty' / 'Megatron-LM'}:"
                    f"{bridge_root / 'src'}:"
                    f"{env.get('PYTHONPATH', '')}"
                )
                subprocess.run(cmd, check=True, cwd=str(bridge_root), env=env)
            prefixes.append(final_prefix)

    languages = sorted(language_inputs)
    prefix_by_language = {language: str(output_dir / f"{language}_text_document") for language in languages}
    weights = _weights(languages, docs, str(args.blend_weight_policy))
    manifest = {
        "format": "megatron_gpt",
        "tokenizer_type": args.tokenizer_type,
        "tokenizer_model": args.tokenizer_model,
        "trust_remote_code": bool(args.trust_remote_code),
        "blend_weight_policy": args.blend_weight_policy,
        "languages": languages,
        "prefixes": [prefix_by_language[language] for language in languages],
        "weights": weights,
        "documents_per_language": docs,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output_dir / "dataset_info.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output_dir / "state.json").write_text(json.dumps({"stage": "tokenize", "pass": True}, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
