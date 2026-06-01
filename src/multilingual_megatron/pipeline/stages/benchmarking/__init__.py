"""Benchmarking and baseline-evaluation stage package."""

from ...types import FunctionStage
from .baseline_eval import stage_baseline_eval
from .stage import stage_benchmark

benchmark_stage = FunctionStage("benchmark", stage_benchmark, enabled_key="benchmark_cfg")
baseline_eval_stage = FunctionStage("baseline_eval", stage_baseline_eval, enabled_key="baseline_eval_cfg")

__all__ = ["baseline_eval_stage", "benchmark_stage"]
