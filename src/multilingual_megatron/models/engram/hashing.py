"""Engram n-gram hashing on token ids, on device, with document resets and script namespaces.

For every position ``t`` and order ``n`` the key is the suffix n-gram
``tokens[t-n+1 .. t]``. Positions whose n-gram would cross a document start
(the token after an EOD) or the sequence start are invalid and must read a
zero vector. Each of ``heads`` hash functions maps a key to a row of its own
prime-sized table.

Script namespaces: the hash is salted with the script of the n-gram's last
token, so head-language n-grams collide with tail n-grams only at random,
never systematically. Scripts come from a token -> script table built once
from the tokenizer vocabulary (:func:`token_scripts`).

Hashing is computed on the full sequence before any context-parallel split.
Arithmetic is int64 with wraparound, which is deterministic on CPU and GPU.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Callable, Sequence

import torch

# Odd 63-bit multipliers (from splitmix64), one per head and per n-gram slot.
_MIX = (
    0x1B873593BF58476D,
    0x2545F4914F6CDD1D,
    0x5851F42D4C957F2D,
    0x14057B7EF767814F,
    0x3C6EF372FE94F82B,
    0x27D4EB2F165667C5,
    0x165667B19E3779F9,
    0x61C8864680B583EB,
)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    f = 3
    while f * f <= n:
        if n % f == 0:
            return False
        f += 2
    return True


def table_primes(rows: int, heads: int, vocab_size: int) -> list[int]:
    """Distinct primes just below ``rows``, each coprime with and not near a multiple of the vocab size."""
    out: list[int] = []
    candidate = rows - 1
    while len(out) < heads:
        near_multiple = min(candidate % vocab_size, vocab_size - candidate % vocab_size) < 64
        if is_prime(candidate) and vocab_size % candidate and not near_multiple:
            out.append(candidate)
        candidate -= 1
    return out


@dataclass(frozen=True)
class HashSpec:
    orders: tuple[int, ...]  # n-gram orders, e.g. (2, 3)
    heads: int  # hash heads per order
    rows_per_head: int  # target rows per head table (rounded down to a prime)
    vocab_size: int
    eod_token_id: int
    script_namespaces: bool = True

    def primes(self) -> dict[int, list[int]]:
        return {n: table_primes(self.rows_per_head - 7919 * i, self.heads, self.vocab_size) for i, n in enumerate(self.orders)}


def _mix(x: torch.Tensor, multiplier: int) -> torch.Tensor:
    x = x * _signed(multiplier)
    return x ^ (x >> 31)


def _signed(value: int) -> int:
    value &= (1 << 64) - 1
    return value - (1 << 64) if value >= 1 << 63 else value


def document_positions(tokens: torch.Tensor, eod_token_id: int) -> torch.Tensor:
    """Position of each token inside its document (0 at sequence start and after every EOD)."""
    seq = tokens.shape[-1]
    idx = torch.arange(seq, device=tokens.device).expand_as(tokens)
    starts = torch.zeros_like(tokens, dtype=torch.bool)
    starts[..., 0] = True
    starts[..., 1:] = tokens[..., :-1] == eod_token_id
    last_start = torch.where(starts, idx, torch.zeros_like(idx)).cummax(dim=-1).values
    return idx - last_start


def hash_ngrams(tokens: torch.Tensor, spec: HashSpec, scripts: torch.Tensor | None = None) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Row indices ``[B, T, heads]`` and a validity mask ``[B, T]`` per n-gram order.

    ``scripts`` is the int64 token -> script-id table (required with namespaces).
    """
    tokens = tokens.long()
    pos = document_positions(tokens, spec.eod_token_id)
    primes = spec.primes()
    namespace = None
    if spec.script_namespaces:
        if scripts is None:
            raise ValueError("script namespaces need a token -> script table")
        namespace = scripts.to(tokens.device)[tokens]
    out = {}
    for n in spec.orders:
        valid = pos >= n - 1
        # Shifted copies: gram[..., j] is the token j steps back (wrapped values are masked by ``valid``).
        grams = [torch.roll(tokens, shifts=j, dims=-1) for j in range(n)]
        heads = []
        for h in range(spec.heads):
            key = torch.full_like(tokens, _signed(0x9E3779B97F4A7C15 + n))
            for j, g in enumerate(grams):
                key = _mix(key ^ (g + 1), _MIX[(h + j) % len(_MIX)])
            if namespace is not None:
                key = _mix(key ^ (namespace + 1), _MIX[(h + 5) % len(_MIX)])
            heads.append(torch.remainder(key, primes[n][h]))
        rows = torch.stack(heads, dim=-1)
        out[n] = (torch.where(valid.unsqueeze(-1), rows, torch.zeros_like(rows)), valid)
    return out


# ---------------------------------------------------------------- token scripts


def _char_script(ch: str) -> str | None:
    """Coarse Unicode script from the character name (stdlib only); None for non-letters."""
    if not (ch.isalpha() or unicodedata.category(ch).startswith("M")):
        return None
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return None
    for prefix in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL"):
        if name.startswith(prefix):
            return "Han" if prefix == "CJK" else prefix.title()
    return name.split(" ", 1)[0].title()


def token_scripts(decode: Callable[[int], str], vocab_size: int) -> tuple[torch.Tensor, list[str]]:
    """Token -> script id (0 = no letters / mixed-none), by majority over the token's letters."""
    names = ["Common"]
    ids: dict[str, int] = {"Common": 0}
    table = torch.zeros(vocab_size, dtype=torch.long)
    for token in range(vocab_size):
        counts: dict[str, int] = {}
        for ch in decode(token):
            s = _char_script(ch)
            if s:
                counts[s] = counts.get(s, 0) + 1
        if counts:
            best = max(sorted(counts), key=counts.get)
            if best not in ids:
                ids[best] = len(names)
                names.append(best)
            table[token] = ids[best]
    return table, names


def collision_rate(rows: Sequence[torch.Tensor], valid: torch.Tensor, keys: torch.Tensor) -> float:
    """Fraction of distinct valid keys sharing all heads' rows with another key (diagnostic)."""
    k = keys[valid]
    r = torch.stack([x[valid] for x in rows], dim=-1)
    uniq_keys = torch.unique(k).numel()
    uniq_rows = torch.unique(r, dim=0).shape[0]
    return 1.0 - uniq_rows / max(uniq_keys, 1)
