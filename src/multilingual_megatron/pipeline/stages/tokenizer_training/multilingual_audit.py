"""Validate native tokenizers on fixed language prefixes and Megatron inputs."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import struct
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tokenizers import Tokenizer

from multilingual_megatron.contracts.hashing import canonical_json_sha256, sha256_file

if TYPE_CHECKING:
    from .native_bpe import NativeBpeRecipe


def require_multilingual_audit(
    audit: dict[str, Any] | None,
    *,
    manifest_sha256: str,
    tokenizer_sha256: str,
    corpus_manifest_sha256: str | None = None,
    expected_languages: int = 200,
) -> None:
    """Check the input identities and complete population of a saved report."""
    if not isinstance(audit, dict):
        raise ValueError("missing multilingual tokenizer audit")
    unsigned = {k: v for k, v in audit.items() if k != "report_sha256"}
    languages = audit.get("languages", {})
    if (
        audit.get("schema") != "native_tokenizer_multilingual_audit/v1"
        or audit.get("report_sha256") != canonical_json_sha256(unsigned)
        or audit.get("pass") is not True
        or audit.get("validation_manifest_sha256") != manifest_sha256
        or audit.get("tokenizer_sha256") != tokenizer_sha256
        or audit.get("language_count") != expected_languages
        or not isinstance(languages, dict)
        or len(languages) != expected_languages
        or audit.get("megatron_preprocessing", {}).get("pass") is not True
        or any(
            not isinstance(row, dict)
            or row.get("documents", 0) <= 0
            or row.get("tokens", 0) <= 0
            or row.get("unknown_tokens") != 0
            or row.get("roundtrip_exact") is not True
            for row in languages.values()
        )
    ):
        raise ValueError("multilingual tokenizer audit is incomplete or its identity changed")
    if corpus_manifest_sha256 is not None and audit.get("corpus_manifest_sha256") != corpus_manifest_sha256:
        raise ValueError("multilingual tokenizer audit uses a different corpus")


def _megatron_smoke(
    tokenizer_path: Path, recipe: NativeBpeRecipe, script: Path, texts: list[str]
) -> dict[str, Any]:
    """Exercise the same preprocessing entrypoint used by the corpus workers."""
    from ..tokenization.fineweb_v2_presplit import _audit_index

    work = tokenizer_path.parent / "megatron_preprocessing_check"
    work.mkdir(exist_ok=False)
    source = work / "documents.jsonl"
    source.write_text("".join(json.dumps({"text": text}, ensure_ascii=False) + "\n" for text in texts), encoding="utf-8")
    output = work / "sample"
    command = [
        sys.executable, "-m", "multilingual_megatron.pipeline.stages.tokenization.tools.run_megatron_preprocess",
        "--script", str(script), "--input", str(source), "--output-prefix", str(output),
        "--tokenizer-type", "HuggingFaceTokenizer", "--tokenizer-model", str(tokenizer_path.parent),
        "--workers", "1", "--partitions", "1", "--append-eod",
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(script.parent.parent), env.get("PYTHONPATH", "")])
    with (work / "preprocess.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    prefix = Path(str(output) + "_text_document")
    index = _audit_index(prefix)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    expected = [tokenizer.encode(text, add_special_tokens=False).ids + [recipe.eod_id] for text in texts]
    dtype = {4: "i", 8: "H"}.get(index["dtype_code"])
    if dtype is None:
        raise ValueError("unexpected token dtype in Megatron preprocessing check")
    actual = [value[0] for value in struct.iter_unpack("<" + dtype, Path(str(prefix) + ".bin").read_bytes())]
    with Path(str(prefix) + ".idx").open("rb") as handle:
        handle.seek(34)
        lengths = [v[0] for v in struct.iter_unpack("<i", handle.read(4 * index["sequences"]))]
        handle.seek(8 * index["sequences"], 1)
        documents = [v[0] for v in struct.iter_unpack("<q", handle.read(8 * (index["documents"] + 1)))]
    if (
        index["documents"] != len(texts)
        or lengths != [len(ids) for ids in expected]
        or documents != list(range(len(texts) + 1))
        or actual != list(itertools.chain.from_iterable(expected))
    ):
        raise ValueError("Megatron preprocessing changed tokens, EOD or document boundaries")
    return {"pass": True, **index, "script_sha256": sha256_file(script), "input_sha256": sha256_file(source)}


def audit_multilingual_behavior(
    tokenizer_path: Path,
    *,
    recipe: NativeBpeRecipe,
    manifest_path: Path,
    manifest_sha256: str,
    preprocess_script: Path,
    expected_languages: int = 200,
) -> dict[str, Any]:
    """Read original text at the already selected validation document prefixes.

    The existing selection stores NFC copies. Reconstruct their hashes to prove
    document membership, but feed the original text to each native tokenizer.
    Validation documents never enter BPE training or vocabulary selection.
    """
    from transformers import AutoTokenizer

    if sha256_file(manifest_path) != manifest_sha256:
        raise ValueError("multilingual validation manifest SHA-256 mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("selection_policy") != "first_complete_documents_in_frozen_source_order" or manifest.get("normalization") != "NFC":
        raise ValueError("unsupported multilingual validation selection")
    entries = manifest.get("languages", {})
    if not isinstance(entries, dict) or len(entries) != expected_languages:
        raise ValueError(f"multilingual audit requires exactly {expected_languages} languages")
    source = manifest["source"]
    for key in ("corpus_manifest", "validation_prefix_inputs"):
        if sha256_file(Path(source[key])) != source[key + "_sha256"]:
            raise ValueError(f"validation {key} SHA-256 mismatch")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    hf = AutoTokenizer.from_pretrained(str(tokenizer_path.parent), local_files_only=True, trust_remote_code=False)
    if len(hf) != recipe.tokenizer_vocab_size or hf.eos_token_id != recipe.eod_id:
        raise ValueError("Hugging Face vocabulary/EOD differs from the native tokenizer")
    unk_id = tokenizer.token_to_id(recipe.unk_token) if recipe.unk_token else None

    def check(text: str) -> list[int]:
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        expected = unicodedata.normalize("NFC", text) if recipe.normalizer == "nfc" else text
        if tokenizer.decode(ids, skip_special_tokens=False) != expected:
            raise ValueError("native tokenizer round-trip mismatch")
        if (text and not ids) or any(i < 0 or i >= recipe.tokenizer_vocab_size for i in ids):
            raise ValueError("native tokenizer emitted empty or out-of-range IDs")
        if unk_id is not None and unk_id in ids:
            raise ValueError("native tokenizer emitted an unknown token")
        return ids

    edge_texts = ["cafe\u0301 Å A\u030a हिन्दी العربية ไทย 中文 123456789", "👩🏽‍💻\t  a\r\n\n b  ", recipe.eod_token]
    added = json.loads(tokenizer_path.read_text(encoding="utf-8"))["added_tokens"]
    for entry in added:
        if tokenizer.encode(entry["content"], add_special_tokens=False).ids != [entry["id"]]:
            raise ValueError("reserved token does not encode to its declared ID")
    edge_texts.append(added[-1]["content"])
    for text in edge_texts:
        ids = check(text)
        if hf.encode(text, add_special_tokens=False) != ids or hf.encode(text) != ids:
            raise ValueError("Hugging Face changed IDs or inserted automatic special tokens")

    languages: dict[str, Any] = {}
    for language, entry in sorted(entries.items()):
        count = int(entry["selected_documents"])
        if count <= 0 or int(entry["last_source_record_index"]) != count - 1:
            raise ValueError(f"invalid validation prefix for {language}")
        source_path = Path(entry["source_jsonl"])
        if sha256_file(source_path) != entry["source_jsonl_sha256"]:
            raise ValueError(f"validation source SHA-256 mismatch for {language}")
        selected_hash = hashlib.sha256()
        raw_hash = hashlib.sha256()
        documents = tokens = characters = utf8_bytes = 0
        with source_path.open("r", encoding="utf-8") as handle:
            for line in itertools.islice(handle, count):
                text = json.loads(line)[entry.get("text_key", "text")]
                if not isinstance(text, str):
                    raise ValueError(f"non-string validation text for {language}")
                selected_hash.update((json.dumps({"text": unicodedata.normalize("NFC", text)}, ensure_ascii=False) + "\n").encode("utf-8"))
                raw_hash.update((json.dumps({"text": text}, ensure_ascii=False) + "\n").encode("utf-8"))
                ids = check(text)
                if documents == 0 and hf.encode(text, add_special_tokens=False) != ids:
                    raise ValueError(f"Hugging Face tokenization differs for {language}")
                documents += 1
                tokens += len(ids)
                characters += len(text)
                utf8_bytes += len(text.encode("utf-8"))
        if documents != count or selected_hash.hexdigest() != entry["selected_jsonl_sha256"] or min(tokens, characters, utf8_bytes) <= 0:
            raise ValueError(f"validation prefix membership/count mismatch for {language}")
        languages[language] = {
            "documents": documents, "tokens": tokens, "characters": characters, "utf8_bytes": utf8_bytes,
            "tokens_per_character": tokens / characters, "tokens_per_utf8_byte": tokens / utf8_bytes,
            "unknown_tokens": 0, "roundtrip_exact": True,
            "source_sha256": entry["source_jsonl_sha256"], "raw_prefix_sha256": raw_hash.hexdigest(),
        }
        print(f"[multilingual audit] {language}: {documents} documents; {tokens / utf8_bytes:.4f} tokens/byte", flush=True)
    report = {
        "schema": "native_tokenizer_multilingual_audit/v1", "pass": True,
        "validation_manifest_path": str(manifest_path), "validation_manifest_sha256": manifest_sha256,
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "corpus_manifest_sha256": source["corpus_manifest_sha256"],
        "input_text": "original_without_additional_normalization", "language_count": len(languages),
        "languages": languages, "edge_cases": len(edge_texts), "reserved_ids_checked": len(added),
        "megatron_preprocessing": _megatron_smoke(tokenizer_path, recipe, preprocess_script, edge_texts),
    }
    report["report_sha256"] = canonical_json_sha256(report)
    require_multilingual_audit(report, manifest_sha256=manifest_sha256, tokenizer_sha256=report["tokenizer_sha256"], expected_languages=expected_languages)
    return report
