#!/usr/bin/env python3
"""Train a Hugging Face-compatible tokenizer from sampled JSONL shards.

The pipeline uses this as the tokenizer-training bridge before Megatron GPT
preprocessing. It intentionally reads the same sampled document shards that are
later converted to Megatron bin/idx prefixes, so tokenizer provenance stays tied
to the exact sampled corpus release.

The default study path trains tokenizer recipes from scratch. Legacy modes that
copy or retrain from an existing Hugging Face tokenizer are kept only for
explicit compatibility tests.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
from pathlib import Path
from typing import Iterable

from tqdm import tqdm
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return path.open("r", encoding="utf-8", errors="ignore")


def _discover_jsonl(input_dir: Path) -> list[Path]:
    paths = sorted(input_dir.rglob("*.jsonl"))
    paths.extend(sorted(input_dir.rglob("*.jsonl.gz")))
    return paths


def _extract_text(raw: str, text_key: str) -> str:
    text = ""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        obj = None
    if isinstance(obj, dict):
        value = obj.get(text_key)
        if isinstance(value, str):
            text = value.strip()
    else:
        text = raw
    return text


def _count_texts(path: Path, text_key: str) -> int:
    count = 0
    with _open_text(path) as handle:
        for line in handle:
            raw = line.strip()
            if raw and _extract_text(raw, text_key):
                count += 1
    return count


def _iter_texts(
    input_dir: Path,
    text_key: str,
    max_samples: int | None,
    sample_fraction: float | None,
) -> Iterable[str]:
    seen = 0
    for path in _discover_jsonl(input_dir):
        per_file_remaining: int | None = None
        if sample_fraction is not None:
            total = _count_texts(path, text_key)
            per_file_remaining = max(1, math.ceil(total * sample_fraction)) if total > 0 else 0
        with _open_text(path) as handle:
            for line in handle:
                if per_file_remaining is not None and per_file_remaining <= 0:
                    break
                raw = line.strip()
                if not raw:
                    continue
                text = _extract_text(raw, text_key)
                if not text:
                    continue
                yield text
                if per_file_remaining is not None:
                    per_file_remaining -= 1
                seen += 1
                if max_samples is not None and seen >= max_samples:
                    return


def _iter_text_segments(
    input_dir: Path,
    text_key: str,
    max_samples: int | None,
    sample_fraction: float | None,
    *,
    max_chars: int,
) -> Iterable[str]:
    for text in _iter_texts(input_dir, text_key, max_samples, sample_fraction):
        if len(text) <= max_chars:
            yield text
            continue
        for start in range(0, len(text), max_chars):
            segment = text[start : start + max_chars].strip()
            if segment:
                yield segment


def _load_base_tokenizer(
    *,
    base_model: str,
    fallback_base_model: str,
    trust_remote_code: bool,
    local_files_only: bool,
) -> tuple[object, str, bool]:
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            base_model,
            use_fast=True,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        return tokenizer, base_model, False
    except Exception:
        if not fallback_base_model or fallback_base_model == base_model:
            raise
    tokenizer = AutoTokenizer.from_pretrained(
        fallback_base_model,
        use_fast=True,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
    )
    return tokenizer, fallback_base_model, True


def _special_tokens(args: argparse.Namespace) -> list[str]:
    tokens = []
    for value in (args.unk_token, args.bos_token, args.eos_token, args.pad_token):
        if value and value not in tokens:
            tokens.append(value)
    for value in args.special_token or []:
        if value and value not in tokens:
            tokens.append(value)
    return tokens


def _normalizer(kind: str):
    if kind == "none":
        return None
    if kind == "nfkc":
        return normalizers.NFKC()
    if kind == "nfc":
        return normalizers.NFC()
    raise SystemExit(f"Unsupported tokenizer normalizer: {kind}")


def _configure_pretokenizer(tokenizer: Tokenizer, kind: str) -> None:
    if kind == "byte_level":
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        return
    if kind == "metaspace":
        tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
        tokenizer.decoder = decoders.Metaspace()
        return
    if kind == "whitespace":
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        return
    raise SystemExit(f"Unsupported tokenizer pre_tokenizer: {kind}")


def _sentencepiece_normalizer(kind: str) -> str:
    if kind == "none":
        return "identity"
    if kind == "nfkc":
        return "nfkc"
    if kind == "nfc":
        raise SystemExit("SentencePiece tokenizer training does not support normalizer=nfc")
    raise SystemExit(f"Unsupported tokenizer normalizer: {kind}")


def _train_sentencepiece_unigram(args: argparse.Namespace, input_dir: Path, output_dir: Path) -> tuple[int, Path]:
    try:
        import sentencepiece as spm
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "mode=train_unigram requires sentencepiece. Install it in the pipeline environment."
        ) from exc

    if str(args.pre_tokenizer) != "metaspace":
        raise SystemExit("mode=train_unigram expects --pre-tokenizer metaspace")

    max_samples = int(args.max_samples)
    max_samples_value = max_samples if max_samples > 0 else None
    sample_fraction = float(args.max_sample_fraction)
    sample_fraction_value = sample_fraction if sample_fraction > 0.0 else None
    model_prefix = output_dir / "tokenizer"
    model_path = output_dir / "tokenizer.model"
    special_tokens = _special_tokens(args)
    user_defined_symbols = [
        token
        for token in (args.special_token or [])
        if token and token not in {args.unk_token, args.bos_token, args.eos_token, args.pad_token}
    ]

    texts = iter(
        tqdm(
            _iter_text_segments(
                input_dir,
                str(args.text_key),
                max_samples_value,
                sample_fraction_value,
                max_chars=60000,
            ),
            desc="tokenizer_train",
            unit="segments",
        )
    )
    spm.SentencePieceTrainer.train(
        sentence_iterator=texts,
        model_prefix=str(model_prefix),
        model_type="unigram",
        vocab_size=int(args.vocab_size),
        character_coverage=0.99995,
        input_sentence_size=0,
        shuffle_input_sentence=True,
        hard_vocab_limit=False,
        train_extremely_large_corpus=True,
        max_sentence_length=262144,
        num_threads=max(1, int(args.num_threads)),
        normalization_rule_name=_sentencepiece_normalizer(str(args.normalizer)),
        unk_piece=str(args.unk_token),
        bos_piece=str(args.bos_token),
        eos_piece=str(args.eos_token),
        pad_piece=str(args.pad_token),
        unk_id=0 if args.unk_token else -1,
        bos_id=1 if args.bos_token else -1,
        eos_id=2 if args.eos_token else -1,
        pad_id=3 if args.pad_token else -1,
        user_defined_symbols=user_defined_symbols,
    )
    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    tokenizer_config = {
        "tokenizer_type": "SentencePieceTokenizer",
        "model_type": "unigram",
        "normalizer": str(args.normalizer),
        "pre_tokenizer": str(args.pre_tokenizer),
        "special_tokens": special_tokens,
    }
    (output_dir / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return int(processor.get_piece_size()), model_path


def _train_scratch_tokenizer(args: argparse.Namespace, input_dir: Path, output_dir: Path) -> tuple[int, Path]:
    max_samples = int(args.max_samples)
    max_samples_value = max_samples if max_samples > 0 else None
    sample_fraction = float(args.max_sample_fraction)
    sample_fraction_value = sample_fraction if sample_fraction > 0.0 else None
    norm = _normalizer(str(args.normalizer))
    special_tokens = _special_tokens(args)

    if args.mode == "train_bpe":
        tokenizer = Tokenizer(models.BPE(unk_token=args.unk_token))
        if norm is not None:
            tokenizer.normalizer = norm
        _configure_pretokenizer(tokenizer, str(args.pre_tokenizer))
        initial_alphabet = pre_tokenizers.ByteLevel.alphabet() if str(args.pre_tokenizer) == "byte_level" else []
        trainer = trainers.BpeTrainer(
            vocab_size=int(args.vocab_size),
            min_frequency=int(args.min_frequency),
            special_tokens=special_tokens,
            initial_alphabet=initial_alphabet,
        )
    elif args.mode == "train_unigram":
        return _train_sentencepiece_unigram(args, input_dir, output_dir)
    else:
        raise SystemExit(f"Unsupported scratch tokenizer mode: {args.mode}")

    texts = _iter_texts(input_dir, str(args.text_key), max_samples_value, sample_fraction_value)
    tokenizer.train_from_iterator(tqdm(texts, desc="tokenizer_train", unit="docs"), trainer=trainer)
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token=args.unk_token,
        bos_token=args.bos_token,
        eos_token=args.eos_token,
        pad_token=args.pad_token,
        additional_special_tokens=[t for t in (args.special_token or []) if t not in {args.unk_token, args.bos_token, args.eos_token, args.pad_token}],
    )
    hf_tokenizer.save_pretrained(output_dir)
    return int(len(hf_tokenizer)), output_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-model", default="")
    parser.add_argument("--fallback-base-model", default="")
    parser.add_argument("--mode", choices=["train_bpe", "train_unigram", "train_new", "copy_base"], default="train_bpe")
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--text-key", default="text")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-sample-fraction", type=float, default=0.0)
    parser.add_argument("--normalizer", choices=["none", "nfkc", "nfc"], default="nfkc")
    parser.add_argument("--pre-tokenizer", choices=["byte_level", "metaspace", "whitespace"], default="byte_level")
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--unk-token", default="<unk>")
    parser.add_argument("--bos-token", default="<s>")
    parser.add_argument("--eos-token", default="</s>")
    parser.add_argument("--pad-token", default="<pad>")
    parser.add_argument("--special-token", action="append", default=[])
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--num-threads", type=int, default=1)
    args = parser.parse_args()
    args.num_threads = max(1, int(args.num_threads))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    os.environ["RAYON_NUM_THREADS"] = str(args.num_threads)

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not input_dir.is_dir():
        raise SystemExit(f"tokenizer_train: missing input directory: {input_dir}")
    jsonl_paths = _discover_jsonl(input_dir)
    if not jsonl_paths:
        raise SystemExit(f"tokenizer_train: no .jsonl or .jsonl.gz files found under {input_dir}")

    max_samples = int(args.max_samples)
    max_sample_fraction = float(args.max_sample_fraction)
    if max_sample_fraction < 0.0 or max_sample_fraction > 1.0:
        raise SystemExit("--max-sample-fraction must be in [0.0, 1.0]")
    max_samples_value = max_samples if max_samples > 0 else None
    max_sample_fraction_value = max_sample_fraction if max_sample_fraction > 0.0 else None
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_base_model = ""
    used_fallback = False
    tokenizer_model_path = output_dir
    actual_vocab_size = int(args.vocab_size)
    output_tokenizer_type = "HuggingFaceTokenizer"
    if args.mode in {"train_bpe", "train_unigram"}:
        actual_vocab_size, tokenizer_model_path = _train_scratch_tokenizer(args, input_dir, output_dir)
        if args.mode == "train_bpe":
            saved_tokenizer = AutoTokenizer.from_pretrained(output_dir, use_fast=True)
            actual_vocab_size = int(len(saved_tokenizer))
        else:
            output_tokenizer_type = "SentencePieceTokenizer"
    else:
        if not str(args.base_model).strip():
            raise SystemExit(f"mode={args.mode} requires --base-model")
        base_tokenizer, resolved_base_model, used_fallback = _load_base_tokenizer(
            base_model=str(args.base_model),
            fallback_base_model=str(args.fallback_base_model).strip(),
            trust_remote_code=bool(args.trust_remote_code),
            local_files_only=bool(args.local_files_only),
        )
        if args.mode == "copy_base":
            base_tokenizer.save_pretrained(output_dir)
        else:
            if not hasattr(base_tokenizer, "train_new_from_iterator"):
                raise SystemExit(
                    f"Tokenizer class {base_tokenizer.__class__.__name__} does not support "
                    "train_new_from_iterator. Use a scratch mode or mode=copy_base only for "
                    "explicit compatibility tests."
                )
            texts = _iter_texts(input_dir, str(args.text_key), max_samples_value, max_sample_fraction_value)
            new_tokenizer = base_tokenizer.train_new_from_iterator(
                tqdm(texts, desc="tokenizer_train", unit="docs"),
                vocab_size=int(args.vocab_size),
            )
            new_tokenizer.save_pretrained(output_dir)
        saved_tokenizer = AutoTokenizer.from_pretrained(
            output_dir,
            use_fast=True,
            trust_remote_code=bool(args.trust_remote_code),
        )
        actual_vocab_size = int(len(saved_tokenizer))
    result = {
        "schema_version": 1,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "tokenizer_model": str(tokenizer_model_path),
        "tokenizer_type": output_tokenizer_type,
        "base_model": str(args.base_model),
        "resolved_base_model": resolved_base_model,
        "fallback_base_model": str(args.fallback_base_model).strip(),
        "used_fallback": used_fallback,
        "mode": str(args.mode),
        "normalizer": str(args.normalizer),
        "pre_tokenizer": str(args.pre_tokenizer),
        "min_frequency": int(args.min_frequency),
        "special_tokens": _special_tokens(args),
        "requested_vocab_size": int(args.vocab_size),
        "vocab_size": actual_vocab_size,
        "text_key": str(args.text_key),
        "max_samples": max_samples_value,
        "max_sample_fraction": max_sample_fraction_value,
        "source_files": [str(path) for path in jsonl_paths],
        "num_threads": int(args.num_threads),
    }
    (output_dir / "tokenizer_training_result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] trained tokenizer at {tokenizer_model_path} vocab_size={actual_vocab_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
