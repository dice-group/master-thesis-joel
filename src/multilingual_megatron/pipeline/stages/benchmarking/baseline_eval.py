"""Compatibility exports for the baseline-eval stage implementation."""

from importlib import import_module

from .baseline_eval_stage import build_baseline_eval_command, stage_baseline_eval

_impl = import_module(f"{__package__}.baseline_eval_stage")
globals().update({name: getattr(_impl, name) for name in dir(_impl) if not name.startswith("__")})


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))


__all__ = ["build_baseline_eval_command", "stage_baseline_eval"]
