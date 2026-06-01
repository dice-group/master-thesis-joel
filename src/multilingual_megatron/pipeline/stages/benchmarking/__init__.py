"""Benchmarking and baseline-evaluation stage package."""

from pipeline.stages.baseline_eval import stage_baseline_eval
from pipeline.stages.benchmark import stage_benchmark

from ...types import FunctionStage

benchmark_stage = FunctionStage("benchmark", stage_benchmark, enabled_key="benchmark_cfg")
baseline_eval_stage = FunctionStage("baseline_eval", stage_baseline_eval, enabled_key="baseline_eval_cfg")

__all__ = ["baseline_eval_stage", "benchmark_stage"]
