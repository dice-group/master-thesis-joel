"""Stage 3 P1 tokenizer arms: classical vs parity-aware byte-level BPE on K500.

Steps (each writes under ``output_root`` and records input hashes):

- ``premiums``: per-language byte premiums (UTF-8 bytes per English byte for
  the same content) from FLORES+ dev, then Bible validation verses calibrated
  to the FLORES scale, then the same-script median.
- ``count``: alpha-sampled, decontaminated K500 train documents, pre-tokenized
  and counted per language.
- ``sample-text``: the same sample as text lines, for the SentencePiece arm.
- ``train --arm``: learn merges with :mod:`.parity_bpe` and export a Hugging
  Face ``tokenizer.json``, or train a SentencePiece Unigram model.
- ``evaluate``: intrinsic metrics for the arms and reference tokenizers on
  FLORES+ devtest (parallel) and held-out validation documents.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import statistics
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Iterator

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

from . import parity_bpe

# Letters keep their combining marks and ZWNJ/ZWJ, so abugida syllables and
# Persian/Indic joiners are never split by the pre-tokenizer. Digits are single.
SPLIT_PATTERN = (
    r"[^\r\n\p{L}\p{M}\p{N}\x{200C}\x{200D}]?[\p{L}\p{M}\x{200C}\x{200D}]+"
    r"|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def pre_tokenizer() -> pre_tokenizers.PreTokenizer:
    return pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_jsonl(path: Path) -> Iterator[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_config(path: Path, repo_root: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    config["_path"] = str(path)
    config["_repo_root"] = str(repo_root)
    return config


def _resolve(config: dict, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else Path(config["_repo_root"]) / p


def _output_root(config: dict) -> Path:
    return _resolve(config, config["output_root"])


def _languages(config: dict) -> list[str]:
    path = _resolve(config, config["language_map"]["path"])
    if _sha256_file(path) != config["language_map"]["sha256"]:
        raise ValueError(f"language map hash mismatch: {path}")
    return json.loads(path.read_text(encoding="utf-8"))["0"]["languages"]


def _inventory(config: dict) -> dict[str, dict]:
    path = _resolve(config, config["inventory"]["path"])
    if _sha256_file(path) != config["inventory"]["sha256"]:
        raise ValueError(f"inventory hash mismatch: {path}")
    with path.open(encoding="utf-8") as f:
        return {row["language"]: row for row in csv.DictReader(f)}


# ---------------------------------------------------------------- premiums


def _script_of(language: str) -> str:
    return language.split("_", 1)[1]


def _flores_texts(spec: dict, split: str, code: str) -> list[str] | None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        path = hf_hub_download(spec["dataset"], f"{split}/{code}.jsonl", repo_type="dataset", revision=spec["revision"])
    except EntryNotFoundError:
        return None
    rows = list(_read_jsonl(Path(path)))
    rows.sort(key=lambda r: r["id"])
    return [r["text"] for r in rows]


def _bible_pairs(spec: dict, iso: str) -> list[tuple[str, str]] | None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        path = hf_hub_download(spec["dataset"], f"data/eng-{iso}/{spec['split']}.json", repo_type="dataset", revision=spec["revision"])
    except EntryNotFoundError:
        return None
    return [(r["eng"], r[iso]) for r in _read_jsonl(Path(path)) if r.get("eng") and r.get(iso)]


def _bible_premium(spec: dict, language: str) -> float | None:
    """Bytes ratio over verse-aligned Bible pairs, or None when the alignment is unreliable.

    Partial Bibles often pair a single English verse with a whole passage, which
    inflates the ratio several-fold; a wide spread of per-verse ratios flags them.
    """
    iso, script = language.split("_", 1)
    pairs = _bible_pairs(spec, iso)
    if not pairs or len(pairs) < spec["min_verses"]:
        return None
    if not _dominant_script_matches((p[1] for p in pairs), script):
        return None
    ratios = statistics.quantiles([len(t.encode()) / len(e.encode()) for e, t in pairs], n=10)
    if ratios[-1] / ratios[0] > spec["max_p90_p10_spread"]:
        return None
    return sum(len(t.encode()) for _, t in pairs) / sum(len(e.encode()) for e, _ in pairs)


def _dominant_script_matches(texts: Iterable[str], script: str, min_fraction: float = 0.8) -> bool:
    import regex

    pattern = regex.compile(rf"\p{{sc={'Hani' if script == 'Jpan' else script}}}")
    letters = matched = 0
    for text in texts:
        for ch in text:
            if ch.isalpha():
                letters += 1
                matched += bool(pattern.match(ch))
    return letters > 0 and matched / letters >= min_fraction


def _flores_code(config: dict, language: str) -> str:
    return config["premiums"].get("flores_aliases", {}).get(language, language)


def estimate_premiums(config: dict) -> dict:
    languages = _languages(config)
    spec = config["premiums"]
    eng = sum(len(t.encode()) for t in _flores_texts(spec["flores"], "dev", "eng_Latn"))
    flores: dict[str, float] = {}
    bible: dict[str, float] = {}
    for language in languages:
        texts = _flores_texts(spec["flores"], "dev", _flores_code(config, language))
        if texts is not None:
            flores[language] = sum(len(t.encode()) for t in texts) / eng
            continue
        ratio = _bible_premium(spec["bible"], language)
        if ratio is not None:
            bible[language] = ratio

    # Calibrate Bible ratios to the FLORES scale on languages that have both.
    offsets = []
    for language in flores:
        ratio = _bible_premium(spec["bible"], language)
        if ratio is not None:
            offsets.append(math.log(flores[language]) - math.log(ratio))
    offset = statistics.median(offsets) if offsets else 0.0
    estimated = {**flores, **{k: v * math.exp(offset) for k, v in bible.items()}}

    by_script: dict[str, list[float]] = {}
    for language, value in estimated.items():
        by_script.setdefault(_script_of(language), []).append(value)
    overall = statistics.median(estimated.values())
    premiums = {}
    for language in languages:
        if language in flores:
            premiums[language] = {"premium": flores[language], "source": "flores_dev"}
        elif language in bible:
            premiums[language] = {"premium": estimated[language], "source": "bible_calibrated"}
        elif _script_of(language) in by_script:
            premiums[language] = {"premium": statistics.median(by_script[_script_of(language)]), "source": "script_median"}
        else:
            premiums[language] = {"premium": overall, "source": "overall_median"}
    result = {
        "schema_version": 1,
        "config_sha256": _sha256_file(Path(config["_path"])),
        "flores_dev_eng_bytes": eng,
        "bible_to_flores_log_offset": offset,
        "bible_calibration_languages": len(offsets),
        "bible_calibration_log_offset_iqr": _iqr(offsets),
        "source_counts": _count(p["source"] for p in premiums.values()),
        "languages": premiums,
    }
    _write_json(_output_root(config) / "premiums.json", result)
    return result


def _iqr(values: list[float]) -> list[float] | None:
    if len(values) < 4:
        return None
    q = statistics.quantiles(values, n=4)
    return [q[0], q[2]]


def _count(items: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        out[item] = out.get(item, 0) + 1
    return dict(sorted(out.items()))


# ---------------------------------------------------------------- sampling


def _available_bytes(config: dict, language: str) -> int:
    """Train-side UTF-8 bytes, estimated from the document share (used only as the water-filling cap)."""
    report = json.loads((_resolve(config, config["corpus_root"]) / language / "bootstrap_report.json").read_text())
    counts = report["counts"]
    return int(counts["unique_source_utf8_bytes"] * counts["unique_train_documents"] / counts["unique_source_documents"])


def _english_bytes(config: dict) -> int:
    """FineWeb English bytes from the source-lock word count and the calibration bytes/word."""
    lock = json.loads(_resolve(config, config["source_lock"]).read_text(encoding="utf-8"))
    words = lock["english_corpus"]["availability"]["reported_words"]
    cal_bytes = cal_words = 0
    for row in _read_jsonl(_resolve(config, config["corpus_root"]) / "eng_Latn" / "calibration.jsonl"):
        cal_bytes += len(row["text"].encode())
        cal_words += len(row["text"].split())
    return int(words * cal_bytes / cal_words)


def sample_budgets(weights_bytes: dict[str, int], available: dict[str, int], total: int, alpha: float) -> dict[str, int]:
    """Alpha-sampled byte budgets, water-filled so capped languages release share."""
    budget: dict[str, int] = {}
    open_langs = set(weights_bytes)
    remaining = total
    while open_langs:
        weight = {l: weights_bytes[l] ** alpha for l in open_langs}
        norm = sum(weight.values())
        capped = {l for l in open_langs if remaining * weight[l] / norm >= available[l]}
        if not capped:
            for l in open_langs:
                budget[l] = int(remaining * weight[l] / norm)
            break
        for l in capped:
            budget[l] = available[l]
            remaining -= available[l]
        open_langs -= capped
    return dict(sorted(budget.items()))


def _flagged_ids(config: dict, language: str) -> set[str]:
    path = _resolve(config, config["decontamination"]["reports_dir"]) / f"{language}.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["index_sha256"] != config["decontamination"]["index_sha256"]:
        raise ValueError(f"{path}: decontamination index mismatch")
    return {f["id"] for f in report["flagged"]}


def _iter_train_documents(config: dict, language: str) -> Iterator[dict]:
    # train.jsonl holds each unique train document once (rehydration is a multiplier field).
    seen: set[str] = set()
    for row in _read_jsonl(_resolve(config, config["corpus_root"]) / language / "train.jsonl"):
        if row["document_id"] not in seen:
            seen.add(row["document_id"])
            yield row


def _sample_documents(config: dict, language: str, budget: int, stats: dict) -> Iterator[str]:
    """NFC texts of the language's tokenizer sample; shared by every arm."""
    flagged = _flagged_ids(config, language)
    ids = hashlib.sha256()
    used = documents = dropped = 0
    for row in _iter_train_documents(config, language):
        if used >= budget:
            break
        if row["document_id"] in flagged:
            dropped += 1
            continue
        text = unicodedata.normalize("NFC", row["text"])
        used += len(text.encode())
        documents += 1
        ids.update(row["document_id"].encode() + b"\n")
        yield text
    stats.update(
        utf8_bytes=used, documents=documents, decontamination_dropped=dropped, document_ids_sha256=ids.hexdigest()
    )


def count_language(config: dict, language: str, budget: int) -> dict:
    out_path = _output_root(config) / "counts" / f"{language}.json.gz"
    pre = pre_tokenizer()
    words: dict[str, int] = {}
    stats: dict = {}
    for text in _sample_documents(config, language, budget, stats):
        for piece, _ in pre.pre_tokenize_str(text):
            words[piece] = words.get(piece, 0) + 1
    meta = {"language": language, "budget_utf8_bytes": budget, **stats, "word_types": len(words)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump({**meta, "words": words}, f, ensure_ascii=False)
    tmp.replace(out_path)
    return {**meta, "sha256": _sha256_file(out_path)}


def _count_worker(args: tuple[dict, str, int]) -> dict:
    return count_language(*args)


def count_all(config: dict, workers: int) -> dict:
    languages = _languages(config)
    inventory = _inventory(config)
    weights = {}
    for language in languages:
        raw = inventory[language]["train_utf8_bytes"]
        weights[language] = int(raw) if raw else _english_bytes(config)
    available = {l: _available_bytes(config, l) for l in languages}
    sampling = config["sampling"]
    budgets = sample_budgets(weights, available, sampling["total_utf8_bytes"], sampling["alpha"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_count_worker, [(config, l, budgets[l]) for l in languages], chunksize=1))
    manifest = {
        "schema_version": 1,
        "config_sha256": _sha256_file(Path(config["_path"])),
        "split_pattern": SPLIT_PATTERN,
        "normalizer": "NFC",
        "sampling": sampling,
        "weights_utf8_bytes": weights,
        "languages": {r["language"]: r for r in results},
        "total_utf8_bytes": sum(r["utf8_bytes"] for r in results),
        "total_word_types": sum(r["word_types"] for r in results),
    }
    _write_json(_output_root(config) / "counts" / "manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------- training


def _load_counts(config: dict) -> tuple[list[parity_bpe.LanguageCounts], dict]:
    root = _output_root(config)
    manifest = json.loads((root / "counts" / "manifest.json").read_text(encoding="utf-8"))
    premiums = json.loads((root / "premiums.json").read_text(encoding="utf-8"))["languages"]
    out = []
    for language in _languages(config):
        meta = manifest["languages"][language]
        path = root / "counts" / f"{language}.json.gz"
        if _sha256_file(path) != meta["sha256"]:
            raise ValueError(f"{path}: counts changed after the manifest was written")
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        out.append(
            parity_bpe.LanguageCounts(
                language=language,
                words=data["words"],
                utf8_bytes=data["utf8_bytes"],
                byte_premium=premiums[language]["premium"],
            )
        )
    return out, manifest


def build_tokenizer(merges: list[tuple[str, str]], special_tokens: list[str]) -> Tokenizer:
    vocab = {s: i for i, s in enumerate(parity_bpe.byte_alphabet())}
    for a, b in merges:
        vocab[a + b] = len(vocab)
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=list(merges), fuse_unk=False, byte_fallback=False))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizer()
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(special_tokens)
    return tokenizer


def _dump_language_text(args: tuple[dict, str, dict]) -> dict:
    config, language, meta = args
    path = _output_root(config) / "sp_sample" / f"{language}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    lines = 0
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for text in _sample_documents(config, language, meta["budget_utf8_bytes"], stats):
            for line in text.split("\n"):
                if line.strip():
                    f.write(line + "\n")
                    lines += 1
    if stats["document_ids_sha256"] != meta["document_ids_sha256"]:
        raise ValueError(f"{language}: SentencePiece sample differs from the counted sample")
    tmp.replace(path)
    return {"language": language, "lines": lines, "utf8_bytes": stats["utf8_bytes"], "path": str(path)}


def dump_sample_text(config: dict, workers: int) -> dict:
    """Write the counted sample as text lines, verified against the counts manifest."""
    manifest = json.loads((_output_root(config) / "counts" / "manifest.json").read_text(encoding="utf-8"))
    jobs = [(config, l, manifest["languages"][l]) for l in _languages(config)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_dump_language_text, jobs, chunksize=1))
    out = {
        "counts_manifest_sha256": _sha256_file(_output_root(config) / "counts" / "manifest.json"),
        "lines": sum(r["lines"] for r in results),
        "utf8_bytes": sum(r["utf8_bytes"] for r in results),
        "languages": {r["language"]: r for r in results},
    }
    _write_json(_output_root(config) / "sp_sample" / "manifest.json", out)
    return out


def train_sentencepiece_arm(config: dict, arm_name: str) -> dict:
    """Unigram LM tokenizer on the same sample (one line per paragraph), with byte fallback.

    Text is NFC-normalized at sampling time and SentencePiece normalization is
    off (``identity``, whitespace kept), so all arms see identical input. A
    uniform line subsample bounds trainer memory.
    """
    import sentencepiece as spm

    arm = config["arms"][arm_name]
    tok = config["tokenizer"]
    sample = json.loads((_output_root(config) / "sp_sample" / "manifest.json").read_text(encoding="utf-8"))
    fraction = min(1.0, arm["max_train_utf8_bytes"] / sample["utf8_bytes"])
    input_sentence_size = int(sample["lines"] * fraction) if fraction < 1.0 else 0
    out_dir = _output_root(config) / "tokenizers" / arm_name
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    options = {
        "model_type": "unigram",
        "vocab_size": tok["vocab_size"],
        "character_coverage": arm["character_coverage"],
        "byte_fallback": True,
        "split_digits": True,
        "normalization_rule_name": "identity",
        "remove_extra_whitespaces": False,
        "allow_whitespace_only_pieces": True,
        "max_sentence_length": arm["max_sentence_length"],
        "input_sentence_size": input_sentence_size,
        "shuffle_input_sentence": True,
        "train_extremely_large_corpus": True,
        "seed_sentencepiece_size": arm["seed_sentencepiece_size"],
        # Megatron's SentencePiece wrapper uses eos_id as the end-of-document
        # token, so <|endoftext|> (the HF arms' EOD) is the SentencePiece EOS.
        "unk_id": 0,
        "eos_id": 1,
        "eos_piece": "<|endoftext|>",
        "pad_id": 2,
        "pad_piece": "<|pad|>",
        "bos_id": 3,
        "bos_piece": "<|bos|>",
        "user_defined_symbols": [
            *(t for t in tok["special_tokens"] if t not in ("<|endoftext|>", "<|pad|>", "<|bos|>")),
            "\n",
        ],
        "num_threads": int(os.environ.get("SLURM_CPUS_PER_TASK", "32")),
    }
    spm.SentencePieceTrainer.train(
        input=[r["path"] for r in sample["languages"].values()],
        model_prefix=str(out_dir / "tokenizer"),
        **options,
    )
    path = out_dir / "tokenizer.model"
    report = {
        "schema_version": 1,
        "arm": arm_name,
        "arm_config": arm,
        "tokenizer_config": tok,
        "sentencepiece_options": options,
        "sample_manifest_sha256": _sha256_file(_output_root(config) / "sp_sample" / "manifest.json"),
        "sample_lines": sample["lines"],
        "sample_utf8_bytes": sample["utf8_bytes"],
        "train_line_fraction": fraction,
        "vocab_size": spm.SentencePieceProcessor(model_file=str(path)).get_piece_size(),
        "seconds": round(time.time() - start, 1),
        "tokenizer_sha256": _sha256_file(path),
    }
    _write_json(out_dir / "training_report.json", report)
    return report


def train_arm(config: dict, arm_name: str) -> dict:
    arm = config["arms"][arm_name]
    if arm.get("type") == "sentencepiece_unigram":
        return train_sentencepiece_arm(config, arm_name)
    tok = config["tokenizer"]
    num_merges = tok["vocab_size"] - 256 - len(tok["special_tokens"])
    num_global = int(round(arm["global_fraction"] * num_merges))
    languages, manifest = _load_counts(config)
    start = time.time()

    def progress(done: int, total: int) -> None:
        if done % 5000 == 0 or done == total:
            print(f"[{arm_name}] {done}/{total} merges, {time.time() - start:.0f}s", flush=True)

    result = parity_bpe.train(languages, num_merges, num_global=num_global, min_frequency=tok["min_frequency"], progress=progress)
    out_dir = _output_root(config) / "tokenizers" / arm_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = build_tokenizer(result.merges, tok["special_tokens"])
    tokenizer.save(str(out_dir / "tokenizer.json"))
    names = [l.language for l in languages]
    picks = _count(names[i] for i in result.selected_language if i >= 0)
    report = {
        "schema_version": 1,
        "arm": arm_name,
        "arm_config": arm,
        "tokenizer_config": tok,
        "counts_manifest_sha256": _sha256_file(_output_root(config) / "counts" / "manifest.json"),
        "premiums_sha256": _sha256_file(_output_root(config) / "premiums.json"),
        "num_merges_requested": num_merges,
        "num_merges_learned": len(result.merges),
        "num_global": num_global,
        "stop_reason": result.stop_reason,
        "vocab_size": tokenizer.get_vocab_size(),
        "seconds": round(time.time() - start, 1),
        "parity_picks_per_language": picks,
        "train_sample_bytes_per_token": {
            l.language: l.utf8_bytes / result.final_tokens[l.language] for l in languages
        },
        "tokenizer_sha256": _sha256_file(out_dir / "tokenizer.json"),
    }
    _write_json(out_dir / "training_report.json", report)
    return report


# ---------------------------------------------------------------- evaluation


class _Encoder:
    """Token counter over an HF tokenizer.json or a SentencePiece model."""

    def __init__(self, path: Path):
        self.path = path
        if path.suffix == ".model":
            import sentencepiece as spm

            self._sp = spm.SentencePieceProcessor(model_file=str(path))
            self._hf = None
        else:
            self._hf = Tokenizer.from_file(str(path))
            self._sp = None

    def count(self, texts: list[str]) -> int:
        if self._sp is not None:
            return sum(len(ids) for ids in self._sp.encode([unicodedata.normalize("NFC", t) for t in texts]))
        return sum(len(e.ids) for e in self._hf.encode_batch(texts, add_special_tokens=False))

    def vocab_size(self) -> int:
        return self._sp.get_piece_size() if self._sp is not None else self._hf.get_vocab_size()


def _heldout_texts(config: dict, language: str, max_bytes: int) -> list[str]:
    texts, used = [], 0
    for row in _read_jsonl(_resolve(config, config["corpus_root"]) / language / "validation_reserve.jsonl"):
        if used >= max_bytes:
            break
        texts.append(row["text"])
        used += len(row["text"].encode())
    return texts


def _tokenizer_paths(config: dict) -> dict[str, Path]:
    root = _output_root(config) / "tokenizers"
    paths = {
        arm: root / arm / ("tokenizer.model" if spec.get("type") == "sentencepiece_unigram" else "tokenizer.json")
        for arm, spec in config["arms"].items()
    }
    for name, ref in config["evaluation"]["reference_tokenizers"].items():
        path = _resolve(config, ref["path"])
        if path.exists() and _sha256_file(path) == ref["sha256"]:
            paths[name] = path
        else:
            print(f"skipping reference tokenizer {name}: missing or hash mismatch", flush=True)
    return paths


def evaluate(config: dict) -> dict:
    languages = _languages(config)
    inventory = _inventory(config)
    premiums = json.loads((_output_root(config) / "premiums.json").read_text(encoding="utf-8"))["languages"]
    ev = config["evaluation"]
    spec = config["premiums"]["flores"]
    flores = {}
    for language in ["eng_Latn", *languages]:
        texts = _flores_texts(spec, "devtest", _flores_code(config, language))
        if texts is not None:
            flores[language] = texts
    heldout = {l: _heldout_texts(config, l, ev["heldout_utf8_bytes_per_language"]) for l in languages}
    rows = []
    summary: dict[str, dict] = {}
    for name, path in _tokenizer_paths(config).items():
        enc = _Encoder(path)
        eng_tokens = enc.count(flores["eng_Latn"])
        parity = {}
        for language in languages:
            if language in flores:
                parity[language] = enc.count(flores[language]) / eng_tokens
        cost = {}
        for language in languages:
            texts = heldout[language]
            n_bytes = sum(len(t.encode()) for t in texts)
            n_tokens = enc.count(texts)
            cost[language] = n_tokens / (n_bytes / premiums[language]["premium"])
            rows.append(
                {
                    "tokenizer": name,
                    "language": language,
                    "cohort": inventory[language]["cohort"],
                    "tier": inventory[language]["resource_tier"],
                    "script": _script_of(language),
                    "heldout_bytes": n_bytes,
                    "heldout_tokens": n_tokens,
                    "heldout_bytes_per_token": n_bytes / n_tokens,
                    "content_cost": cost[language],
                    "flores_parity": parity.get(language),
                }
            )
        summary[name] = {
            "vocab_size": enc.vocab_size(),
            "flores_languages": len(parity),
            "flores_parity_gini": parity_bpe.gini(list(parity.values())),
            "flores_parity_geomean": parity_bpe.geometric_mean(list(parity.values())),
            "flores_parity_max": max(parity.values()),
            "flores_parity_p90": statistics.quantiles(parity.values(), n=10)[-1],
            "heldout_content_cost_gini": parity_bpe.gini(list(cost.values())),
            "heldout_bytes_per_token_total": sum(r["heldout_bytes"] for r in rows if r["tokenizer"] == name)
            / sum(r["heldout_tokens"] for r in rows if r["tokenizer"] == name),
            "by_group": _group_summary([r for r in rows if r["tokenizer"] == name]),
        }
        print(f"[evaluate] {name}: {json.dumps({k: v for k, v in summary[name].items() if k != 'by_group'})}", flush=True)
    out = _output_root(config) / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_language.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "schema_version": 1,
        "config_sha256": _sha256_file(Path(config["_path"])),
        "tokenizers": {name: str(path) for name, path in _tokenizer_paths(config).items()},
        "tokenizer_sha256": {name: _sha256_file(path) for name, path in _tokenizer_paths(config).items()},
        "per_language_csv_sha256": _sha256_file(out / "per_language.csv"),
        "summary": summary,
    }
    _write_json(out / "summary.json", result)
    return result


def _group_summary(rows: list[dict]) -> dict:
    """Equal-language geometric means of content cost and FLORES parity per tier, cohort and script."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        for key in (f"tier={r['tier']}", f"cohort={r['cohort']}", f"script={r['script']}"):
            groups.setdefault(key, []).append(r)
    out = {}
    for key, members in sorted(groups.items()):
        parity = [m["flores_parity"] for m in members if m["flores_parity"] is not None]
        out[key] = {
            "languages": len(members),
            "content_cost_geomean": parity_bpe.geometric_mean([m["content_cost"] for m in members]),
            "bytes_per_token_geomean": parity_bpe.geometric_mean([m["heldout_bytes_per_token"] for m in members]),
            "flores_parity_geomean": parity_bpe.geometric_mean(parity) if parity else None,
            "flores_languages": len(parity),
        }
    return out


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("premiums")
    count = sub.add_parser("count")
    count.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    sample = sub.add_parser("sample-text")
    sample.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    train = sub.add_parser("train")
    train.add_argument("--arm", required=True)
    sub.add_parser("evaluate")
    args = parser.parse_args(argv)
    config = load_config(args.config, Path.cwd())
    if args.command == "premiums":
        r = estimate_premiums(config)
        print(json.dumps({k: v for k, v in r.items() if k != "languages"}, indent=2))
    elif args.command == "count":
        m = count_all(config, args.workers)
        print(json.dumps({k: m[k] for k in ("total_utf8_bytes", "total_word_types")}))
    elif args.command == "sample-text":
        m = dump_sample_text(config, args.workers)
        print(json.dumps({k: m[k] for k in ("lines", "utf8_bytes")}))
    elif args.command == "train":
        r = train_arm(config, args.arm)
        print(json.dumps({k: r.get(k) for k in ("arm", "num_merges_learned", "stop_reason", "vocab_size", "seconds")}))
    elif args.command == "evaluate":
        evaluate(config)


if __name__ == "__main__":
    main()
