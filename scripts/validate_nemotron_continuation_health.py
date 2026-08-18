#!/usr/bin/env python3
"""Fail closed on the short replay gate before a long Nemotron rebranch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from multilingual_megatron.pipeline.stages.training.metrics import parse_training_log_metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-end-step", required=True, type=int)
    parser.add_argument("--expected-consumed-samples", required=True, type=int)
    parser.add_argument("--seq-length", default=8192, type=int)
    parser.add_argument("--minimum-loss-lines", default=8, type=int)
    args = parser.parse_args()

    metrics = parse_training_log_metrics(
        args.log,
        seq_length=int(args.seq_length),
        warmup_iters=0,
        window_size=0,
    )
    failures: list[str] = []
    if not metrics.get("finite_loss_and_gradients"):
        failures.append("nonfinite_or_missing_loss_or_gradient_metrics")
    if int(metrics.get("lm_loss_lines", 0)) < int(args.minimum_loss_lines):
        failures.append("insufficient_loss_observations")
    if int(metrics.get("max_skipped_iterations", -1)) != 0:
        failures.append("skipped_iterations_nonzero_or_missing")
    if int(metrics.get("max_nan_iterations", -1)) != 0:
        failures.append("nan_iterations_nonzero_or_missing")
    if int(metrics.get("drop_metric_lines", 0)) <= 0:
        failures.append("missing_moe_token_drop_metrics")
    if float(metrics.get("max_dropped_assignment_rate", -1.0)) != 0.0:
        failures.append("routed_assignment_drop_nonzero_or_missing")
    if float(metrics.get("max_tokens_with_zero_kept_experts", -1.0)) != 0.0:
        failures.append("routed_tokens_with_zero_kept_experts_nonzero_or_missing")
    if int(metrics.get("last_iteration", -1)) != int(args.expected_end_step):
        failures.append("unexpected_last_iteration")
    if int(metrics.get("last_consumed_samples", -1)) != int(args.expected_consumed_samples):
        failures.append("unexpected_consumed_sample_cursor")

    payload = {
        "schema_version": 1,
        "kind": "nemotron_continuation_replay_health",
        "log": str(args.log.resolve()),
        "expected_end_step": int(args.expected_end_step),
        "expected_consumed_samples": int(args.expected_consumed_samples),
        "metrics": metrics,
        "healthy": not failures,
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit("replay health gate failed: " + ", ".join(failures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
