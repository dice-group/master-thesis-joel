"""Compatibility exports for the tokenizer-training stage implementation."""

from . import tokenizer_train_stage as _impl
from .tokenizer_train_stage import stage_tokenizer_train

globals().update({name: getattr(_impl, name) for name in dir(_impl) if not name.startswith("__")})


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))


__all__ = ["stage_tokenizer_train"]
