"""Byte-level BPE trainer with classical and parity-aware merge selection.

Parity-aware BPE (Foroutan et al., arXiv 2508.04796) picks, at each merge,
the language whose text is currently worst compressed and takes that
language's most frequent pair. This trainer uses the paper's ratio variant on
each language's own training text: a language's cost is its current token
count divided by its content size, ``utf8_bytes / byte_premium``, so all
languages are steered even without parallel text. With ``num_global`` equal
to the number of merges it is classical BPE, so both tokenizer arms share one
implementation and tie-break.

The reference implementation keeps a dense per-language count array for every
word and scans all pairs on every merge, which does not scale to 500
languages. Here counts are sparse per language and each language keeps a lazy
max-heap. :func:`train` runs the merge loop in a small C++ extension
(``parity_bpe_core.cpp``, compiled on first use); :func:`train_reference` is
the same algorithm in Python and is the test oracle for it.
"""

from __future__ import annotations

import hashlib
import heapq
import importlib.util
import math
import os
import subprocess
import sysconfig
from array import array
from collections import defaultdict
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from tokenizers import pre_tokenizers

_SHIFT = 21  # symbol ids stay below 2**21


def byte_alphabet() -> list[str]:
    """The 256 GPT-2 byte symbols in byte order."""
    return sorted(pre_tokenizers.ByteLevel.alphabet(), key=_byte_value)


def _byte_value(symbol: str) -> int:
    return _BYTE_OF[symbol]


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_UNICODE_OF = _bytes_to_unicode()
_BYTE_OF = {c: b for b, c in _UNICODE_OF.items()}


@dataclass(frozen=True, slots=True)
class LanguageCounts:
    """Pre-tokenized word counts for one language (byte-level mapped words)."""

    language: str
    words: Mapping[str, int]
    utf8_bytes: int
    byte_premium: float = 1.0


@dataclass(slots=True)
class TrainResult:
    merges: list[tuple[str, str]]
    selected_language: list[int]  # -1 for a global merge
    final_tokens: dict[str, int]
    initial_tokens: dict[str, int]
    stop_reason: str


class _Heap:
    """Lazy max-heap over pair keys for one count table."""

    __slots__ = ("counts", "heap")

    def __init__(self, counts: dict[int, int]):
        self.counts = counts
        self.heap = [(-c, k) for k, c in counts.items() if c > 0]
        heapq.heapify(self.heap)

    def push(self, key: int) -> None:
        count = self.counts.get(key, 0)
        if count > 0:
            heapq.heappush(self.heap, (-count, key))

    def top(self) -> tuple[int, int] | None:
        heap = self.heap
        while heap:
            neg, key = heap[0]
            current = self.counts.get(key, 0)
            if current == -neg:
                return key, current
            heapq.heappop(heap)
            if current > 0:
                heapq.heappush(heap, (-current, key))
        return None


def _pairs(symbols: Sequence[int]):
    return [(symbols[i] << _SHIFT) | symbols[i + 1] for i in range(len(symbols) - 1)]


def _merge(symbols: list[int], a: int, b: int, new: int) -> list[int]:
    out = []
    i = 0
    n = len(symbols)
    while i < n:
        if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
            out.append(new)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


def train_reference(
    languages: Sequence[LanguageCounts],
    num_merges: int,
    *,
    num_global: int,
    min_frequency: int = 2,
    progress: Callable[[int, int], None] | None = None,
) -> TrainResult:
    """Learn ``num_merges`` merges; the first ``num_global`` use summed counts."""
    alphabet = byte_alphabet()
    symbol_id = {s: i for i, s in enumerate(alphabet)}
    vocab = list(alphabet)
    n_lang = len(languages)

    # Word table: one entry per distinct word, sparse per-language counts.
    word_index: dict[str, int] = {}
    words: list[list[int]] = []
    word_langs: list[list[tuple[int, int]]] = []
    for li, lang in enumerate(languages):
        for word, count in lang.words.items():
            if count <= 0 or not word:
                continue
            wi = word_index.get(word)
            if wi is None:
                wi = word_index[word] = len(words)
                words.append([symbol_id[ch] for ch in word])
                word_langs.append([])
            word_langs[wi].append((li, count))
    del word_index

    lang_stats: list[dict[int, int]] = [defaultdict(int) for _ in range(n_lang)]
    global_stats: dict[int, int] = defaultdict(int)
    where: dict[int, set[int]] = defaultdict(set)
    tokens = [0] * n_lang
    for wi, symbols in enumerate(words):
        pairs = _pairs(symbols)
        total = 0
        for li, count in word_langs[wi]:
            tokens[li] += count * len(symbols)
            total += count
            stats = lang_stats[li]
            for p in pairs:
                stats[p] += count
        for p in pairs:
            global_stats[p] += total
            where[p].add(wi)
    initial_tokens = list(tokens)
    content = [lang.utf8_bytes / lang.byte_premium for lang in languages]
    if any(c <= 0 for c in content):
        raise ValueError("every language needs positive utf8_bytes and byte_premium")

    lang_heaps = [_Heap(s) for s in lang_stats]
    global_heap = _Heap(global_stats)
    exhausted = [False] * n_lang
    merges: list[tuple[str, str]] = []
    selected: list[int] = []
    stop_reason = "num_merges"

    for step in range(num_merges):
        if step < num_global:
            chosen = -1
            top = global_heap.top()
        else:
            chosen, top = _worst_language(tokens, content, lang_heaps, exhausted, min_frequency)
        if top is None or top[1] < min_frequency:
            stop_reason = "min_frequency"
            break
        key = top[0]
        a, b = key >> _SHIFT, key & ((1 << _SHIFT) - 1)
        new = len(vocab)
        vocab.append(vocab[a] + vocab[b])
        merges.append((vocab[a], vocab[b]))
        selected.append(chosen)

        touched: set[int] = set()
        touched_lang: dict[int, set[int]] = defaultdict(set)
        for wi in list(where.pop(key, ())):
            old = words[wi]
            merged = _merge(old, a, b, new)
            if len(merged) == len(old):
                continue
            old_pairs = _pairs(old)
            new_pairs = _pairs(merged)
            words[wi] = merged
            shrink = len(old) - len(merged)
            total = 0
            for li, count in word_langs[wi]:
                tokens[li] -= count * shrink
                total += count
                stats = lang_stats[li]
                for p in old_pairs:
                    stats[p] -= count
                for p in new_pairs:
                    stats[p] += count
                touched_lang[li].update(new_pairs)
            for p in old_pairs:
                global_stats[p] -= total
                touched.add(p)
            for p in new_pairs:
                global_stats[p] += total
                where[p].add(wi)
                touched.add(p)
        for p in touched:
            global_heap.push(p)
        for li, pairs in touched_lang.items():
            for p in pairs:
                lang_heaps[li].push(p)
        for stats in lang_stats:
            stats.pop(key, None)
        global_stats.pop(key, None)
        if progress is not None:
            progress(step + 1, num_merges)

    names = [lang.language for lang in languages]
    return TrainResult(
        merges=merges,
        selected_language=selected,
        final_tokens=dict(zip(names, tokens)),
        initial_tokens=dict(zip(names, initial_tokens)),
        stop_reason=stop_reason,
    )


def _worst_language(tokens, content, heaps, exhausted, min_frequency):
    order = sorted((i for i in range(len(tokens)) if not exhausted[i]), key=lambda i: (-tokens[i] / content[i], i))
    for li in order:
        top = heaps[li].top()
        if top is not None and top[1] >= min_frequency:
            return li, top
        exhausted[li] = True
    return -1, None


def _load_core():
    source = Path(__file__).with_name("parity_bpe_core.cpp")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    build_dir = Path(os.environ.get("MMS_BUILD_DIR", Path.home() / ".cache" / "multilingual_megatron"))
    target = build_dir / f"_parity_bpe_core_{digest}{sysconfig.get_config_var('EXT_SUFFIX')}"
    if not target.exists():
        import pybind11

        build_dir.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{pybind11.get_include()}",
             f"-I{sysconfig.get_paths()['include']}", str(source), "-o", str(tmp)],
            check=True,
        )
        tmp.replace(target)
    spec = importlib.util.spec_from_file_location("_parity_bpe_core", target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _flatten(languages: Sequence[LanguageCounts]):
    """Distinct words as byte-id arrays plus per-word (language, count) entries in CSR form."""
    import numpy as np

    to_latin1 = str.maketrans({c: chr(b) for c, b in _BYTE_OF.items()})
    index: dict[str, int] = {}
    chunks: list[bytes] = []
    lengths = array("q")
    entry_word, entry_lang, entry_count = array("q"), array("i"), array("q")
    for li, lang in enumerate(languages):
        for word, count in lang.words.items():
            if count <= 0 or not word:
                continue
            wi = index.get(word)
            if wi is None:
                wi = index[word] = len(lengths)
                raw = word.translate(to_latin1).encode("latin-1")
                chunks.append(raw)
                lengths.append(len(raw))
            entry_word.append(wi)
            entry_lang.append(li)
            entry_count.append(count)
    del index
    symbols = np.frombuffer(b"".join(chunks), dtype=np.uint8).astype(np.int32)
    del chunks
    word_offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(np.frombuffer(lengths, dtype=np.int64), out=word_offsets[1:])
    words = np.frombuffer(entry_word, dtype=np.int64)
    order = np.argsort(words, kind="stable")
    lang_offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(np.bincount(words, minlength=len(lengths)), out=lang_offsets[1:])
    lang_ids = np.frombuffer(entry_lang, dtype=np.int32)[order]
    lang_counts = np.frombuffer(entry_count, dtype=np.int64)[order]
    return symbols, word_offsets, lang_offsets, np.ascontiguousarray(lang_ids), np.ascontiguousarray(lang_counts)


def train(
    languages: Sequence[LanguageCounts],
    num_merges: int,
    *,
    num_global: int,
    min_frequency: int = 2,
    progress: Callable[[int, int], None] | None = None,
) -> TrainResult:
    """Learn ``num_merges`` merges; the first ``num_global`` use summed counts."""
    import numpy as np

    content = np.array([lang.utf8_bytes / lang.byte_premium for lang in languages], dtype=np.float64)
    if (content <= 0).any():
        raise ValueError("every language needs positive utf8_bytes and byte_premium")
    core = _load_core()
    out = core.train(*_flatten(languages), content, num_merges, num_global, min_frequency, 256, progress)
    vocab = byte_alphabet()
    merges = []
    for a, b in zip(out["merge_a"], out["merge_b"]):
        merges.append((vocab[a], vocab[b]))
        vocab.append(vocab[a] + vocab[b])
    names = [lang.language for lang in languages]
    return TrainResult(
        merges=merges,
        selected_language=list(out["selected"]),
        final_tokens={n: int(t) for n, t in zip(names, out["tokens"])},
        initial_tokens={n: int(t) for n, t in zip(names, out["initial_tokens"])},
        stop_reason=out["stop_reason"],
    )


def gini(values: Sequence[float]) -> float:
    """Gini coefficient of non-negative values (0 = perfect parity)."""
    xs = sorted(values)
    n = len(xs)
    if n == 0 or sum(xs) == 0:
        return 0.0
    cum = sum((i + 1) * x for i, x in enumerate(xs))
    return (2 * cum) / (n * sum(xs)) - (n + 1) / n


def geometric_mean(values: Sequence[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))
