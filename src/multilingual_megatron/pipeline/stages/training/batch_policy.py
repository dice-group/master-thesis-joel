from __future__ import annotations

import math
from typing import Any


DEFAULT_STAGE1_BATCH_SCHEDULE = (
    {"start_tokens": 0, "end_tokens": 500_000_000, "global_batch_size": 32},
    {"start_tokens": 500_000_000, "end_tokens": 1_000_000_000, "global_batch_size": 64},
    {"start_tokens": 1_000_000_000, "end_tokens": 0, "global_batch_size": 128},
)


def _as_bool(value: Any, default: bool = False) -> bool:
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _as_positive_int(value: Any, default: int = 0) -> int:
    if value in (None, ""):
        return default
    parsed = int(value)
    return parsed if parsed > 0 else default


def _ceil_div(numerator: int, denominator: int) -> int:
    return (int(numerator) + int(denominator) - 1) // int(denominator)


def resolve_batch_policy(train: dict[str, Any], *, seq_length: int) -> dict[str, Any] | None:
    raw = train.get("batch_policy", {})
    if not isinstance(raw, dict) or not _as_bool(raw.get("enabled", False), False):
        return None

    mode = str(raw.get("mode", "token_ramp")).strip().lower() or "token_ramp"
    if mode != "token_ramp":
        raise SystemExit(f"training.train.batch_policy.mode must be 'token_ramp' (got {mode!r})")

    schedule_raw = raw.get("schedule", DEFAULT_STAGE1_BATCH_SCHEDULE)
    if not isinstance(schedule_raw, (list, tuple)) or not schedule_raw:
        raise SystemExit("training.train.batch_policy.schedule must contain at least one segment")

    schedule: list[dict[str, int]] = []
    for index, item in enumerate(schedule_raw):
        if not isinstance(item, dict):
            raise SystemExit(f"training.train.batch_policy.schedule[{index}] must be an object")
        start_tokens = int(item.get("start_tokens", 0) or 0)
        end_tokens = int(item.get("end_tokens", 0) or 0)
        global_batch_size = _as_positive_int(
            item.get("global_batch_size", item.get("global_batch_sequences")),
            0,
        )
        if global_batch_size <= 0:
            raise SystemExit(f"training.train.batch_policy.schedule[{index}].global_batch_size must be positive")
        if start_tokens < 0 or end_tokens < 0:
            raise SystemExit(f"training.train.batch_policy.schedule[{index}] token bounds must be non-negative")
        schedule.append(
            {
                "start_tokens": start_tokens,
                "end_tokens": end_tokens,
                "global_batch_size": global_batch_size,
            }
        )

    schedule.sort(key=lambda item: int(item["start_tokens"]))
    if schedule[0]["start_tokens"] != 0:
        raise SystemExit("training.train.batch_policy.schedule must start at token position 0")
    for previous, current in zip(schedule, schedule[1:]):
        if int(previous["end_tokens"]) != int(current["start_tokens"]):
            raise SystemExit("training.train.batch_policy.schedule must be contiguous")
        if int(previous["end_tokens"]) <= int(previous["start_tokens"]):
            raise SystemExit("non-final batch-policy segments must have end_tokens > start_tokens")
    if int(schedule[-1]["end_tokens"]) not in {0} and int(schedule[-1]["end_tokens"]) <= int(schedule[-1]["start_tokens"]):
        raise SystemExit("final batch-policy segment must be open-ended or have end_tokens > start_tokens")

    target_gbs = _as_positive_int(raw.get("target_global_batch_size"), int(schedule[-1]["global_batch_size"]))
    if target_gbs != int(schedule[-1]["global_batch_size"]):
        raise SystemExit("training.train.batch_policy.target_global_batch_size must match the final schedule GBS")

    return {
        "enabled": True,
        "mode": mode,
        "target_global_batch_size": target_gbs,
        "seq_length": int(seq_length),
        "mbs_policy": str(raw.get("mbs_policy", "cap_per_segment")).strip() or "cap_per_segment",
        "data_parallel_size": _as_positive_int(raw.get("data_parallel_size"), 1),
        "warmup_tokens": _as_positive_int(raw.get("warmup_tokens"), _as_positive_int(train.get("warmup_tokens"), 0)),
        "schedule": schedule,
    }


def batch_policy_target_global_batch_size(policy: dict[str, Any] | None, fallback: int) -> int:
    if not policy:
        return int(fallback)
    return int(policy.get("target_global_batch_size", fallback) or fallback)


def derive_segment_micro_batch_size(
    *,
    plateau_micro_batch_size: int,
    global_batch_size: int,
    data_parallel_size: int = 1,
) -> int:
    maximum = min(int(plateau_micro_batch_size), max(1, int(global_batch_size) // max(1, int(data_parallel_size))))
    divisor = max(1, int(data_parallel_size))
    for candidate in range(maximum, 0, -1):
        if int(global_batch_size) % (candidate * divisor) == 0:
            return candidate
    return 1


def materialize_batch_segments(
    *,
    policy: dict[str, Any],
    total_tokens: int,
    plateau_micro_batch_size: int,
    data_parallel_size: int | None = None,
) -> list[dict[str, Any]]:
    seq_length = int(policy["seq_length"])
    dp_size = int(data_parallel_size or policy.get("data_parallel_size", 1) or 1)
    segments: list[dict[str, Any]] = []
    cumulative_start_step = 0
    actual_start_tokens = 0
    for index, item in enumerate(policy["schedule"]):
        target_start = int(item["start_tokens"])
        if int(total_tokens) <= target_start:
            continue
        raw_end = int(item["end_tokens"])
        target_end = int(total_tokens) if raw_end == 0 else min(int(total_tokens), raw_end)
        if target_end <= target_start:
            continue
        gbs = int(item["global_batch_size"])
        mbs = derive_segment_micro_batch_size(
            plateau_micro_batch_size=plateau_micro_batch_size,
            global_batch_size=gbs,
            data_parallel_size=dp_size,
        )
        tokens_per_step = gbs * seq_length
        segment_tokens = target_end - target_start
        segment_iters = _ceil_div(segment_tokens, tokens_per_step)
        cumulative_end_step = cumulative_start_step + segment_iters
        actual_end_tokens = actual_start_tokens + segment_iters * tokens_per_step
        segments.append(
            {
                "segment_index": len(segments),
                "schedule_index": index,
                "target_start_tokens": target_start,
                "target_end_tokens": target_end,
                "segment_target_tokens": segment_tokens,
                "actual_start_tokens": actual_start_tokens,
                "actual_end_tokens": actual_end_tokens,
                "global_batch_size": gbs,
                "micro_batch_size": mbs,
                "data_parallel_size": dp_size,
                "seq_length": seq_length,
                "tokens_per_step": tokens_per_step,
                "segment_train_iters": segment_iters,
                "cumulative_start_step": cumulative_start_step,
                "cumulative_end_step": cumulative_end_step,
            }
        )
        cumulative_start_step = cumulative_end_step
        actual_start_tokens = actual_end_tokens
        if target_end >= int(total_tokens):
            break
    if not segments:
        raise SystemExit("training.train.batch_policy produced no training segments")
    return segments


def cumulative_step_for_tokens(segments: list[dict[str, Any]], target_tokens: int) -> int:
    if target_tokens <= 0:
        return 0
    for segment in segments:
        start = int(segment["target_start_tokens"])
        end = int(segment["target_end_tokens"])
        if int(target_tokens) <= end:
            local_tokens = max(0, int(target_tokens) - start)
            return int(segment["cumulative_start_step"]) + _ceil_div(local_tokens, int(segment["tokens_per_step"]))
    return int(segments[-1]["cumulative_end_step"])


def tokens_for_cumulative_step(segments: list[dict[str, Any]], step: int) -> int:
    if step <= 0:
        return 0
    for segment in segments:
        if int(step) <= int(segment["cumulative_end_step"]):
            local_steps = max(0, int(step) - int(segment["cumulative_start_step"]))
            return int(segment["actual_start_tokens"]) + local_steps * int(segment["tokens_per_step"])
    return int(segments[-1]["actual_end_tokens"])


def segment_for_token_position(segments: list[dict[str, Any]], target_tokens: int) -> dict[str, Any]:
    for segment in segments:
        if int(target_tokens) <= int(segment["target_end_tokens"]):
            return segment
    return segments[-1]


def segment_for_cumulative_step(segments: list[dict[str, Any]], step: int) -> dict[str, Any]:
    for segment in segments:
        if int(step) <= int(segment["cumulative_end_step"]):
            return segment
    return segments[-1]


def scheduler_iter_for_tokens(*, tokens: int, global_batch_size: int, seq_length: int) -> int:
    if int(tokens) <= 0:
        return 0
    samples = _ceil_div(int(tokens), int(seq_length))
    return max(1, _ceil_div(samples, int(global_batch_size)))


def actual_tokens_from_segments(segments: list[dict[str, Any]]) -> int:
    return int(segments[-1]["actual_end_tokens"]) if segments else 0


def final_cumulative_step(segments: list[dict[str, Any]]) -> int:
    return int(segments[-1]["cumulative_end_step"]) if segments else 0

