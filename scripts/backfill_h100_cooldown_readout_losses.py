from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from multilingual_megatron.pipeline.stages.cooldown_readout.cooldown_readout_stage import (
    COOLDOWN_MANIFEST,
    COOLDOWN_MANIFEST_CSV,
    COOLDOWN_PLAN,
    COOLDOWN_PLAN_CSV,
    FIT_OBSERVATIONS_CSV,
    _metric_from_readout_artifacts,
    _write_csv,
)


DEFAULT_RUN_ROOT = Path("outputs/pipeline_runs/h100_ab_ladder_full_production_20260628")


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _infer_k(path: Path) -> int | str:
    match = re.search(r"/k(\d{3})/", f"/{path.as_posix()}/")
    if match:
        return int(match.group(1))
    return ""


def _observation_rows(rows: list[dict[str, Any]], *, k_value: int | str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        scale_label = row.get("scale_label", "")
        out.append(
            {
                "K": k_value,
                "E": row.get("num_experts", ""),
                "ladder": "A" if scale_label == "scaling_a" else ("B" if scale_label == "scaling_b" else ""),
                "family": row.get("family", ""),
                "scale_label": scale_label,
                "D_checkpoint": row.get("checkpoint_tokens", ""),
                "D_checkpoint_target": row.get("target_checkpoint_tokens", ""),
                "checkpoint_step": row.get("checkpoint_step", ""),
                "checkpoint_resolution": row.get("checkpoint_resolution", ""),
                "checkpoint_token_delta": row.get("checkpoint_token_delta", ""),
                "cooldown_tokens": row.get("cooldown_tokens", ""),
                "loss": row.get("loss", ""),
                "loss_source": row.get("loss_source", ""),
                "loss_source_path": row.get("loss_source_path", ""),
                "loss_source_line": row.get("loss_source_line", ""),
                "source_run_id": row.get("base_run_id", ""),
                "readout_run_id": row.get("readout_run_id", ""),
                "checkpoint_path": row.get("checkpoint_path", ""),
                "status": row.get("status", ""),
                "failure_reason": row.get("failure_reason", ""),
            }
        )
    return out


def _row_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row.get("readout_run_id", "")), str(row.get("target_checkpoint_tokens", "")))


def _apply_metric(row: dict[str, Any]) -> bool:
    if str(row.get("status", "")) != "complete" or not _blank(row.get("loss", "")):
        return False
    output_dir = Path(str(row.get("output_dir", "")))
    if not output_dir.exists():
        return False
    log_path_raw = str(row.get("log_path", "")).strip()
    log_path = Path(log_path_raw) if log_path_raw else None
    metric = _metric_from_readout_artifacts(output_dir, log_path)
    if metric.get("loss") is None:
        return False
    row["loss"] = metric["loss"]
    row["loss_source"] = metric.get("source", "")
    row["loss_source_path"] = metric.get("source_path", "")
    row["loss_source_line"] = metric.get("source_line", "")
    return True


def backfill_manifest(manifest_path: Path) -> dict[str, Any]:
    payload = _load_json(manifest_path)
    rows = [row for row in payload.get("rows", []) if isinstance(row, dict)]
    before_blank = sum(1 for row in rows if str(row.get("status", "")) == "complete" and _blank(row.get("loss", "")))
    filled = 0
    for row in rows:
        if _apply_metric(row):
            filled += 1

    payload["rows"] = rows
    _dump_json(manifest_path, payload)
    _write_csv(manifest_path.with_name(COOLDOWN_MANIFEST_CSV), rows)

    plan_path = manifest_path.with_name(COOLDOWN_PLAN)
    plan_payload = _load_json(plan_path)
    plan_rows = [row for row in plan_payload.get("rows", []) if isinstance(row, dict)]
    by_key = {_row_key(row): row for row in rows}
    for row in plan_rows:
        source = by_key.get(_row_key(row))
        if not source:
            continue
        for key in ("loss", "loss_source", "loss_source_path", "loss_source_line"):
            if key in source:
                row[key] = source[key]
    if plan_rows:
        plan_payload["rows"] = plan_rows
        _dump_json(plan_path, plan_payload)
        _write_csv(plan_path.with_name(COOLDOWN_PLAN_CSV), plan_rows)

    _write_csv(manifest_path.with_name(FIT_OBSERVATIONS_CSV), _observation_rows(rows, k_value=_infer_k(manifest_path)))
    after_blank = sum(1 for row in rows if str(row.get("status", "")) == "complete" and _blank(row.get("loss", "")))
    return {
        "manifest": str(manifest_path),
        "rows": len(rows),
        "complete_rows": sum(1 for row in rows if str(row.get("status", "")) == "complete"),
        "blank_complete_before": before_blank,
        "filled": filled,
        "blank_complete_after": after_blank,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args()

    run_root = args.run_root
    manifests = sorted(run_root.glob(f"**/cooldown_readouts/{COOLDOWN_MANIFEST}"))
    summaries = [backfill_manifest(path) for path in manifests]
    totals = {
        "run_root": str(run_root),
        "manifests": len(summaries),
        "rows": sum(item["rows"] for item in summaries),
        "complete_rows": sum(item["complete_rows"] for item in summaries),
        "filled": sum(item["filled"] for item in summaries),
        "blank_complete_before": sum(item["blank_complete_before"] for item in summaries),
        "blank_complete_after": sum(item["blank_complete_after"] for item in summaries),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "details": summaries,
    }
    summary_path = args.summary or run_root / "analysis" / "cooldown_readout_loss_backfill.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    _dump_json(summary_path, totals)
    print(json.dumps({key: value for key, value in totals.items() if key != "details"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
