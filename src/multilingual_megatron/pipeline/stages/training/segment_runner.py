from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any


TRAINING_RUN_MANIFEST_NAME = "training_run_manifest.json"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _run_segment(segment: dict[str, Any], *, env: dict[str, str], cwd: str | None) -> dict[str, Any]:
    cmd = [str(item) for item in segment["cmd"]]
    log_path = Path(str(segment["log_path"]))
    output_dir = Path(str(segment["output_dir"]))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"[SEGMENT] start index={segment['segment_index']} cmd={' '.join(cmd)}\n")
        handle.flush()
        completed = subprocess.run(cmd, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT)
        handle.write(f"[SEGMENT] end index={segment['segment_index']} return_code={completed.returncode}\n")
    status = "complete" if completed.returncode == 0 and (output_dir / ".training_complete").exists() else "failed"
    return {
        "segment_index": int(segment["segment_index"]),
        "status": status,
        "return_code": int(completed.returncode),
        "runtime_seconds": time.time() - started,
        "output_dir": str(output_dir.resolve()),
        "log_path": str(log_path.resolve()),
        "training_complete": (output_dir / ".training_complete").exists(),
        "train_results": str((output_dir / "train_results.json").resolve()),
        "trainer_state": str((output_dir / "trainer_state.json").resolve()),
        "checkpoint_root": str((output_dir / "checkpoints").resolve()),
        "cumulative_end_step": int(segment["cumulative_end_step"]),
        "actual_end_tokens": int(segment["actual_end_tokens"]),
    }


def _latest_checkpoint_path(checkpoint_root: Path, step: int) -> Path:
    candidates = [
        checkpoint_root / f"iter_{step:07d}",
        checkpoint_root / f"iter_{step:010d}",
        checkpoint_root / f"iter_{step}",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _parent_manifest_metadata(plan: dict[str, Any], final_result: dict[str, Any], final_step: int) -> dict[str, Any]:
    policy = plan.get("policy", {})
    segments = plan.get("segments", [])
    if not isinstance(policy, dict):
        policy = {}
    if not isinstance(segments, list):
        segments = []
    seq_length = int(policy.get("seq_length", final_result.get("seq_length", 2048)) or 2048)
    return {
        "segmented_training": True,
        "seq_length": seq_length,
        "train_iters": int(final_step),
        "global_batch_size": int(policy.get("target_global_batch_size", plan.get("global_batch_size", 1)) or 1),
        "micro_batch_size": int(plan.get("plateau_micro_batch_size", final_result.get("micro_batch_size", 1)) or 1),
        "expected_tokens": int(plan.get("expected_tokens", 0) or 0),
        "target_token_budget_tokens": int(plan.get("target_token_budget_tokens", 0) or 0),
        "batch_policy": {
            "mode": policy.get("mode", "token_ramp"),
            "target_global_batch_size": int(policy.get("target_global_batch_size", 0) or 0),
            "mbs_policy": policy.get("mbs_policy", ""),
            "schedule": policy.get("schedule", []),
        },
        "segments": [
            {
                key: value
                for key, value in segment.items()
                if key
                in {
                    "segment_index",
                    "target_start_tokens",
                    "target_end_tokens",
                    "actual_start_tokens",
                    "actual_end_tokens",
                    "global_batch_size",
                    "micro_batch_size",
                    "tokens_per_step",
                    "segment_train_iters",
                    "cumulative_start_step",
                    "cumulative_end_step",
                    "output_dir",
                    "log_path",
                }
            }
            for segment in segments
            if isinstance(segment, dict)
        ],
        "final_checkpoint_root": str(Path(str(final_result["checkpoint_root"])).resolve()),
        "final_checkpoint_step": int(final_step),
    }


def _write_parent_artifacts(*, output_dir: Path, plan: dict[str, Any], results: list[dict[str, Any]], runtime: float) -> None:
    segments = list(plan["segments"])
    final_segment = segments[-1]
    final_result = results[-1]
    final_output_dir = Path(str(final_result["output_dir"]))
    final_step = int(final_segment["cumulative_end_step"])
    final_checkpoint = _latest_checkpoint_path(Path(str(final_result["checkpoint_root"])), final_step)

    final_train_results = _load_json(final_output_dir / "train_results.json")
    final_trainer_state = _load_json(final_output_dir / "trainer_state.json")
    metadata = _parent_manifest_metadata(plan, final_result, final_step)
    segment_summary = {
        "schema_version": 1,
        "kind": "segmented_training_results",
        "status": "complete",
        "segments": results,
        "final_checkpoint_root": str(Path(str(final_result["checkpoint_root"])).resolve()),
        "final_checkpoint_path": str(final_checkpoint.resolve()) if final_checkpoint.exists() else str(final_checkpoint),
        "final_checkpoint_exists": final_checkpoint.exists(),
        "final_checkpoint_step": final_step,
        "expected_tokens": int(plan["expected_tokens"]),
        "target_token_budget_tokens": int(plan["target_token_budget_tokens"]),
        "runtime_seconds": runtime,
    }
    _dump_json(output_dir / "segment_results.json", segment_summary)

    final_train_results.update(
        {
            "status": "complete",
            "segmented_training": True,
            "segment_results": str((output_dir / "segment_results.json").resolve()),
            "num_input_tokens_seen": int(plan["expected_tokens"]),
            "target_token_budget_tokens": int(plan["target_token_budget_tokens"]),
            "final_checkpoint_root": segment_summary["final_checkpoint_root"],
            "final_checkpoint_path": segment_summary["final_checkpoint_path"],
            "final_checkpoint_step": final_step,
        }
    )
    _dump_json(output_dir / "train_results.json", final_train_results)

    final_trainer_state.update(
        {
            "status": "complete",
            "segmented_training": True,
            "global_step": final_step,
            "segment_results": str((output_dir / "segment_results.json").resolve()),
        }
    )
    _dump_json(output_dir / "trainer_state.json", final_trainer_state)
    _dump_json(
        output_dir / TRAINING_RUN_MANIFEST_NAME,
        {
            "schema_version": 1,
            "stage": "train",
            "run_id": str(plan.get("run_id", "")),
            "run_name": str(plan.get("run_name", "")),
            "status": "complete",
            "output_dir": str(output_dir.resolve()),
            "metadata": metadata,
            "artifacts": {
                "train_results": str((output_dir / "train_results.json").resolve()),
                "trainer_state": str((output_dir / "trainer_state.json").resolve()),
                "training_complete": str((output_dir / ".training_complete").resolve()),
                "segment_results": str((output_dir / "segment_results.json").resolve()),
                "command_plan": str((output_dir / "training_command_plan.json").resolve()),
            },
        },
    )
    (output_dir / ".training_complete").write_text("ok\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment-plan", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-iters", type=int, default=0)
    parser.add_argument("--global-batch-size", type=int, default=0)
    parser.add_argument("--micro-batch-size", type=int, default=0)
    parser.add_argument("--seq-length", type=int, default=0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = Path(args.segment_plan).resolve()
    plan = _load_json(plan_path)
    if not plan or not isinstance(plan.get("segments"), list):
        raise SystemExit(f"Invalid segmented training plan: {plan_path}")

    env = dict(os.environ)
    cwd = str(plan.get("cwd", "")).strip() or None
    started = time.time()
    results: list[dict[str, Any]] = []
    for segment in plan["segments"]:
        result = _run_segment(segment, env=env, cwd=cwd)
        results.append(result)
        _dump_json(output_dir / "segment_results.partial.json", {"schema_version": 1, "segments": results})
        if result["status"] != "complete":
            _dump_json(
                output_dir / "segment_results.json",
                {
                    "schema_version": 1,
                    "kind": "segmented_training_results",
                    "status": "failed",
                    "segments": results,
                    "failed_segment_index": result["segment_index"],
                    "runtime_seconds": time.time() - started,
                },
            )
            raise SystemExit(int(result["return_code"]) or 1)

    _write_parent_artifacts(output_dir=output_dir, plan=plan, results=results, runtime=time.time() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
