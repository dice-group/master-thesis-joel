#!/usr/bin/env python3
"""Training/eval stage handler registry for multilingual pretraining pipeline."""

from __future__ import annotations

from .stages.baseline_eval import stage_baseline_eval
from .stages.benchmark import stage_benchmark
from .stages.summary import stage_summary
from .stages.train import stage_train


MODEL_STAGE_HANDLERS = {
    "train": stage_train,
    "benchmark": stage_benchmark,
    "summary": stage_summary,
    "baseline_eval": stage_baseline_eval,
}
