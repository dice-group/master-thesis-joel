"""Compatibility exports for the summary stage implementation."""

from . import summary_stage as _impl
from .summary_stage import SUMMARY_DEFAULT_PRIMARY_METRIC, SummaryStage, stage, stage_summary

globals().update({name: getattr(_impl, name) for name in dir(_impl) if not name.startswith("__")})


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))


__all__ = ["SUMMARY_DEFAULT_PRIMARY_METRIC", "SummaryStage", "stage", "stage_summary"]
