"""Compatibility exports for the audit stage implementation."""

from . import audit_stage as _impl
from .audit_stage import stage_audit

globals().update({name: getattr(_impl, name) for name in dir(_impl) if not name.startswith("__")})


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))


__all__ = ["stage_audit"]
