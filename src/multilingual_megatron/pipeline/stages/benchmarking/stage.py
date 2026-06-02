"""Compatibility exports for the benchmark stage implementation."""

from importlib import import_module

from .benchmark_stage import stage_benchmark

_impl = import_module(f"{__package__}.benchmark_stage")
globals().update({name: getattr(_impl, name) for name in dir(_impl) if not name.startswith("__")})


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))


__all__ = ["stage_benchmark"]
