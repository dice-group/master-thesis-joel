"""Frozen native BPE reconstructions for Stage 2 architecture recipes."""

from __future__ import annotations

import hashlib
import itertools
import json
import resource
import time
import unicodedata
from importlib.metadata import version
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers, trainers

from .sentencepiece_v2 import inspect_sentence_jsonl, iter_sentence_jsonl


QWEN3_BASE = "qwen3_30b_a3b_base"
NEMOTRON3_SUPER_BASE = "nemotron3_super_base"
DEEPSEEK_V3_BASE = "deepseek_v3_base"


@dataclass(frozen=True, slots=True)
class NativeBpeRecipe:
    name: str
    authority_sha256: str
    model_vocab_size: int
    tokenizer_vocab_size: int
    added_token_count: int
    model_padding_vocab_size: int
    normalizer: str
    split_regex: str
    pretrim_offsets: bool
    post_add_prefix_space: bool
    decoder_add_prefix_space: bool
    decoder_trim_offsets: bool
    ignore_merges: bool
    eod_token: str
    eod_id: int
    bos_token: str | None
    eos_token: str
    pad_token: str
    unk_token: str | None
    model_special_token_count: int


RECIPES: dict[str, NativeBpeRecipe] = {
    QWEN3_BASE: NativeBpeRecipe(
        name=QWEN3_BASE,
        authority_sha256="c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        model_vocab_size=151_643,
        tokenizer_vocab_size=151_665,
        added_token_count=22,
        model_padding_vocab_size=151_936,
        normalizer="nfc",
        split_regex=(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
            r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        ),
        pretrim_offsets=False,
        post_add_prefix_space=False,
        decoder_add_prefix_space=False,
        decoder_trim_offsets=False,
        ignore_merges=False,
        eod_token="<|endoftext|>",
        eod_id=151_643,
        bos_token=None,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token=None,
        model_special_token_count=0,
    ),
    NEMOTRON3_SUPER_BASE: NativeBpeRecipe(
        name=NEMOTRON3_SUPER_BASE,
        authority_sha256="623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
        model_vocab_size=131_072,
        tokenizer_vocab_size=131_072,
        added_token_count=1_000,
        model_padding_vocab_size=131_072,
        normalizer="none",
        split_regex=(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*"
            r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?"
            r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
            r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        ),
        pretrim_offsets=True,
        post_add_prefix_space=True,
        decoder_add_prefix_space=True,
        decoder_trim_offsets=True,
        ignore_merges=True,
        eod_token="</s>",
        eod_id=2,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<unk>",
        unk_token="<unk>",
        model_special_token_count=1_000,
    ),
    DEEPSEEK_V3_BASE: NativeBpeRecipe(
        name=DEEPSEEK_V3_BASE,
        authority_sha256="621ac2e32d0dba658404412318818aaa8ce8cda492e59830109d8da6b517fb41",
        model_vocab_size=128_000,
        tokenizer_vocab_size=128_815,
        added_token_count=818,
        model_padding_vocab_size=129_280,
        normalizer="none",
        split_regex=(
            r'''[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|'''
            r"[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|"
            r"\s*[\r\n]+|\s+(?!\S)|\s+"
        ).replace(r"\r", "\r").replace(r"\n", "\n"),
        pretrim_offsets=True,
        post_add_prefix_space=True,
        decoder_add_prefix_space=True,
        decoder_trim_offsets=True,
        ignore_merges=False,
        eod_token="<｜end▁of▁sentence｜>",
        eod_id=1,
        bos_token="<｜begin▁of▁sentence｜>",
        eos_token="<｜end▁of▁sentence｜>",
        pad_token="<｜▁pad▁｜>",
        unk_token=None,
        model_special_token_count=3,
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(payload: Any) -> str:
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def _added_token(entry: dict[str, Any]) -> AddedToken:
    return AddedToken(
        str(entry["content"]),
        single_word=bool(entry.get("single_word", False)),
        lstrip=bool(entry.get("lstrip", False)),
        rstrip=bool(entry.get("rstrip", False)),
        normalized=bool(entry.get("normalized", True)),
        special=bool(entry.get("special", False)),
    )


def _restore_trainer_serialization(
    payload: dict[str, Any], recipe: NativeBpeRecipe, added: list[dict[str, Any]]
) -> None:
    """Restore authority fields normalized by the tokenizers trainer."""

    payload["added_tokens"] = added
    if recipe.name == QWEN3_BASE:
        payload["model"]["continuing_subword_prefix"] = ""
        payload["model"]["end_of_word_suffix"] = ""


def _expected_graph(recipe: NativeBpeRecipe) -> dict[str, Any]:
    graph = {
        "normalizer": {"type": "NFC"} if recipe.normalizer == "nfc" else None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": recipe.split_regex},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": recipe.pretrim_offsets,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": recipe.post_add_prefix_space,
            "trim_offsets": False,
            "use_regex": recipe.post_add_prefix_space,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": recipe.decoder_add_prefix_space,
            "trim_offsets": recipe.decoder_trim_offsets,
            "use_regex": recipe.decoder_add_prefix_space,
        },
    }
    if recipe.name == DEEPSEEK_V3_BASE:
        graph["normalizer"] = {"type": "Sequence", "normalizers": []}
        graph["pre_tokenizer"]["pretokenizers"][:0] = [
            {"type": "Split", "pattern": {"Regex": pattern},
             "behavior": "Isolated", "invert": False}
            for pattern in (r"\p{N}{1,3}", "[一-龥぀-ゟ゠-ヿ]+")
        ]
    return graph


def inspect_authority(path: Path, *, recipe_name: str) -> tuple[NativeBpeRecipe, dict[str, Any]]:
    """Fail closed unless ``path`` is the pinned published tokenizer graph."""

    recipe = RECIPES.get(recipe_name)
    if recipe is None:
        raise SystemExit(f"unsupported native BPE recipe: {recipe_name}")
    path = path.resolve()
    if not path.is_file():
        raise SystemExit(f"native BPE authority does not exist: {path}")
    actual_sha256 = _sha256(path)
    if actual_sha256 != recipe.authority_sha256:
        raise SystemExit(
            f"native BPE authority SHA-256 mismatch for {recipe_name}: "
            f"expected {recipe.authority_sha256}, got {actual_sha256}"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    added = payload.get("added_tokens")
    model = payload.get("model")
    if not isinstance(added, list) or not isinstance(model, dict):
        raise SystemExit(f"invalid native BPE authority structure: {path}")
    graph = _expected_graph(recipe)
    mismatches: list[str] = []
    for key, expected in graph.items():
        if payload.get(key) != expected:
            mismatches.append(key)
    expected_model = {
        "type": "BPE",
        "dropout": None,
        "unk_token": None,
        "continuing_subword_prefix": "" if recipe.name == QWEN3_BASE else None,
        "end_of_word_suffix": "" if recipe.name == QWEN3_BASE else None,
        "fuse_unk": False,
        "byte_fallback": False,
    }
    for key, expected in expected_model.items():
        if model.get(key) != expected:
            mismatches.append(f"model.{key}")
    if bool(model.get("ignore_merges")) != recipe.ignore_merges:
        mismatches.append("model.ignore_merges")
    if len(model.get("vocab", {})) != recipe.model_vocab_size:
        mismatches.append("model.vocab")
    if len(added) != recipe.added_token_count:
        mismatches.append("added_tokens")
    ids = [int(item.get("id", -1)) for item in added]
    expected_ids = list(range(recipe.model_special_token_count)) + list(range(
        recipe.model_vocab_size,
        recipe.model_vocab_size + recipe.added_token_count - recipe.model_special_token_count,
    ))
    if ids != expected_ids:
        mismatches.append("added_token_ids")
    if any(model.get("vocab", {}).get(item["content"]) != item["id"]
           for item in added[:recipe.model_special_token_count]):
        mismatches.append("model_special_token_ids")
    by_content = {str(item.get("content")): int(item.get("id", -1)) for item in added}
    if by_content.get(recipe.eod_token) != recipe.eod_id:
        mismatches.append("eod_token")
    if mismatches:
        raise SystemExit(f"native BPE authority mismatch for {recipe_name}: {', '.join(mismatches)}")
    return recipe, payload

def _write_hf_metadata(output_dir: Path, recipe: NativeBpeRecipe, added: list[dict[str, Any]]) -> None:
    special = [item["content"] for item in added if item.get("special")]
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "clean_up_tokenization_spaces": False,
        "model_max_length": 1_000_000_000_000_000_000_000_000_000_000,
        "bos_token": recipe.bos_token,
        "eos_token": recipe.eos_token,
        "pad_token": recipe.pad_token,
        "unk_token": recipe.unk_token,
        "additional_special_tokens": [
            token
            for token in special
            if token not in {recipe.bos_token, recipe.eos_token, recipe.pad_token, recipe.unk_token}
        ],
        "native_bpe_recipe": recipe.name,
        "model_padding_vocab_size": recipe.model_padding_vocab_size,
    }
    special_map = {
        key: value
        for key, value in {
            "bos_token": recipe.bos_token,
            "eos_token": recipe.eos_token,
            "pad_token": recipe.pad_token,
            "unk_token": recipe.unk_token,
        }.items()
        if value is not None
    }
    (output_dir / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "special_tokens_map.json").write_text(
        json.dumps(special_map, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def audit_trained_tokenizer(path: Path, *, recipe_name: str, authority: dict[str, Any]) -> dict[str, Any]:
    recipe = RECIPES[recipe_name]
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key, expected in _expected_graph(recipe).items():
        if payload.get(key) != expected:
            raise SystemExit(f"trained native BPE {key} differs from authority")
    if payload.get("added_tokens") != authority.get("added_tokens"):
        raise SystemExit("trained native BPE added-token table differs from authority")
    model = payload.get("model", {})
    if len(model.get("vocab", {})) != recipe.model_vocab_size:
        raise SystemExit("trained native BPE model vocabulary size mismatch")
    if any(model["vocab"].get(item["content"]) != item["id"]
           for item in authority["added_tokens"][:recipe.model_special_token_count]):
        raise SystemExit("trained native BPE reserved model IDs differ from authority")
    expected_model = {
        "dropout": None,
        "unk_token": None,
        "continuing_subword_prefix": "" if recipe.name == QWEN3_BASE else None,
        "end_of_word_suffix": "" if recipe.name == QWEN3_BASE else None,
        "fuse_unk": False,
        "byte_fallback": False,
        "ignore_merges": recipe.ignore_merges,
    }
    if any(model.get(key) != value for key, value in expected_model.items()):
        raise SystemExit("trained native BPE model settings differ from authority")
    tokenizer = Tokenizer.from_file(str(path))
    if tokenizer.get_vocab_size(with_added_tokens=True) != recipe.tokenizer_vocab_size:
        raise SystemExit("trained native BPE tokenizer vocabulary size mismatch")
    if tokenizer.token_to_id(recipe.eod_token) != recipe.eod_id:
        raise SystemExit("trained native BPE EOD id mismatch")
    return {
        "schema": "stage2_native_bpe/v1",
        "recipe": recipe.name,
        "tokenizer_json_sha256": _sha256(path),
        "effective_config_sha256": _canonical_hash(
            {
                "graph": _expected_graph(recipe),
                "added_tokens": authority["added_tokens"],
                "model": {
                    "vocab_size": recipe.model_vocab_size,
                    "dropout": model.get("dropout"),
                    "unk_token": model.get("unk_token"),
                    "fuse_unk": model.get("fuse_unk"),
                    "byte_fallback": model.get("byte_fallback"),
                    "ignore_merges": bool(model.get("ignore_merges")),
                },
                "eod_token": recipe.eod_token,
                "eod_id": recipe.eod_id,
                "min_frequency": 2,
                "initial_alphabet": "byte_level",
            }
        ),
        "model_vocab_size": recipe.model_vocab_size,
        "tokenizer_vocab_size": recipe.tokenizer_vocab_size,
        "model_padding_vocab_size": recipe.model_padding_vocab_size,
        "added_token_count": recipe.added_token_count,
        "eod_token": recipe.eod_token,
        "eod_id": recipe.eod_id,
    }


def audit_corpus_behavior(
    tokenizer_path: Path,
    *,
    recipe_name: str,
    sentence_jsonl: Path,
    text_key: str,
    max_sentences: int = 10_000,
) -> dict[str, Any]:
    """Measure deterministic tokenization behavior on a frozen corpus prefix."""

    recipe = RECIPES[recipe_name]
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eod_ids = tokenizer.encode(recipe.eod_token).ids
    if eod_ids != [recipe.eod_id]:
        raise SystemExit(f"native BPE EOD encoding mismatch: {eod_ids}")
    unk_id = tokenizer.token_to_id(recipe.unk_token) if recipe.unk_token else None
    sentences = tokens = characters = utf8_bytes = unknown_tokens = 0
    for text in itertools.islice(
        iter_sentence_jsonl(sentence_jsonl, text_key=text_key),
        max_sentences,
    ):
        encoding = tokenizer.encode(text)
        expected = unicodedata.normalize("NFC", text) if recipe.normalizer == "nfc" else text
        decoded = tokenizer.decode(encoding.ids, skip_special_tokens=False)
        if decoded != expected:
            raise SystemExit(f"native BPE round-trip mismatch at audited sentence {sentences + 1}")
        sentences += 1
        tokens += len(encoding.ids)
        characters += len(expected)
        utf8_bytes += len(expected.encode("utf-8"))
        if unk_id is not None:
            unknown_tokens += sum(token_id == unk_id for token_id in encoding.ids)
    if sentences == 0 or tokens == 0:
        raise SystemExit("native BPE behavior audit received no non-empty tokenized sentences")
    if unknown_tokens:
        raise SystemExit(f"native BPE emitted {unknown_tokens} unknown tokens in behavior audit")
    return {
        "sentence_prefix_count": sentences,
        "token_count": tokens,
        "character_count": characters,
        "utf8_byte_count": utf8_bytes,
        "tokens_per_character": tokens / characters,
        "tokens_per_utf8_byte": tokens / utf8_bytes,
        "unknown_token_count": unknown_tokens,
        "roundtrip": "exact_after_declared_normalization",
        "eod_token": recipe.eod_token,
        "eod_id": recipe.eod_id,
    }


def train_native_bpe(
    *,
    recipe_name: str,
    authority_path: Path,
    sentence_jsonl: Path,
    sentence_sha256: str,
    expected_sentence_count: int,
    text_key: str,
    output_dir: Path,
    num_threads: int,
    max_samples: int = 0,
    validation_manifest_path: Path | None = None,
    validation_manifest_sha256: str = "",
    megatron_preprocess_script: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Retrain a native graph on the frozen corpus without copying its vocabulary."""

    started = time.monotonic()
    if any((validation_manifest_path, validation_manifest_sha256, megatron_preprocess_script)) and not all((validation_manifest_path, validation_manifest_sha256, megatron_preprocess_script)):
        raise ValueError("multilingual validation requires manifest, hash and preprocessing script")
    recipe, authority = inspect_authority(authority_path, recipe_name=recipe_name)
    print("[native BPE] verifying the complete sentence corpus", flush=True)
    source = inspect_sentence_jsonl(
        sentence_jsonl,
        text_key=text_key,
        expected_sha256=sentence_sha256,
        expected_sentence_count=expected_sentence_count,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = output_dir / "tokenizer.json"
    if tokenizer_path.exists():
        raise SystemExit(f"refusing to overwrite native tokenizer artifact: {tokenizer_path}")

    tokenizer = Tokenizer.from_file(str(authority_path))
    model_kwargs: dict[str, Any] = {
        "unk_token": None,
        "fuse_unk": False,
        "byte_fallback": False,
        "ignore_merges": recipe.ignore_merges,
    }
    if recipe.name == QWEN3_BASE:
        model_kwargs.update(continuing_subword_prefix="", end_of_word_suffix="")
    tokenizer.model = models.BPE(**model_kwargs)
    added = authority["added_tokens"]
    trainer_tokens = [_added_token(item) for item in added[:recipe.model_special_token_count]]
    trainer = trainers.BpeTrainer(
        vocab_size=recipe.model_vocab_size,
        min_frequency=2,
        show_progress=True,
        special_tokens=trainer_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    texts: Iterable[str] = iter_sentence_jsonl(sentence_jsonl, text_key=text_key)
    if max_samples > 0:
        texts = itertools.islice(texts, max_samples)
    print(f"[native BPE] training on {max_samples or expected_sentence_count:,} sentences", flush=True)
    tokenizer.train_from_iterator(texts, trainer=trainer, length=max_samples or expected_sentence_count)
    tokenizer.save(str(tokenizer_path))

    # Restore authority metadata normalized by the trainer.
    payload = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    _restore_trainer_serialization(payload, recipe, added)
    tokenizer_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    effective = audit_trained_tokenizer(tokenizer_path, recipe_name=recipe_name, authority=authority)
    behavior = audit_corpus_behavior(
        tokenizer_path,
        recipe_name=recipe_name,
        sentence_jsonl=sentence_jsonl,
        text_key=text_key,
    )
    _write_hf_metadata(output_dir, recipe, added)
    multilingual = None
    if validation_manifest_path is not None:
        from .multilingual_audit import audit_multilingual_behavior

        assert megatron_preprocess_script is not None
        multilingual = audit_multilingual_behavior(
            tokenizer_path, recipe=recipe, manifest_path=validation_manifest_path,
            manifest_sha256=validation_manifest_sha256, preprocess_script=megatron_preprocess_script,
        )
    details = {
        "enabled": True,
        "recipe": recipe.name,
        "source_artifact": source,
        "authority": {
            "path": str(authority_path.resolve()),
            "sha256": recipe.authority_sha256,
        },
        "effective_config": effective,
        "behavior_audit": behavior,
        "tokenizer_json_sha256": effective["tokenizer_json_sha256"],
        "effective_config_sha256": effective["effective_config_sha256"],
        "pilot_max_samples": max_samples or None,
        "num_threads": max(1, int(num_threads)),
        "reconstruction_choices": {
            "min_frequency": 2,
            "initial_alphabet": "byte_level",
            "sampling": False,
            "dropout": None,
        },
    }
    if multilingual is not None:
        details["multilingual_audit"] = multilingual
        details["runtime"] = {
            "elapsed_seconds": time.monotonic() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "tokenizers_version": version("tokenizers"), "transformers_version": version("transformers"),
        }
    return recipe.tokenizer_vocab_size, details


__all__ = [
    "NEMOTRON3_SUPER_BASE",
    "QWEN3_BASE",
    "RECIPES",
    "audit_corpus_behavior",
    "audit_trained_tokenizer",
    "inspect_authority",
    "train_native_bpe",
]
