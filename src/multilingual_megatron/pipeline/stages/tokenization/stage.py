"""Compatibility exports for the tokenization stage implementation."""

from . import tokenize_stage as _impl
from .tokenize_stage import _stage_tokenize_megatron_array, _stage_tokenize_megatron_multi, stage_tokenize

globals().update({name: getattr(_impl, name) for name in dir(_impl) if not name.startswith("__")})


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))


__all__ = ["_stage_tokenize_megatron_array", "_stage_tokenize_megatron_multi", "stage_tokenize"]
