"""Compatibility exports for the sampling stage implementation."""

from . import sample_stage as _impl
from .sample_stage import _maybe_run_hq_source_plan, stage_sample

globals().update({name: getattr(_impl, name) for name in dir(_impl) if not name.startswith("__")})


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))


__all__ = ["_maybe_run_hq_source_plan", "stage_sample"]
