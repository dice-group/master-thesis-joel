#!/usr/bin/env python3
"""Write a compact readiness report for the local proof sweep."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _latest_by_run(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    latest: dict[str, dict[str, str]] = {}
    for row in rows:
        run_id = row.get("run_id", "")
        if run_id:
            latest[run_id] = row
    return latest


def _true(value: Any) -> bool:
    return str(value).lower() == "true"


def _state(manifest_row: dict[str, str], status: dict[str, str] | None) -> str:
    if not status:
        return "not_started"
    if status.get("state") == "running":
        return "running"
    if _true(status.get("passed_gate")):
        return "passed"
    if status.get("exit_code") not in {"", None, "0"}:
        return "failed"
    return "not_started"


def _fmt(value: str | None, digits: int = 3) -> str:
    if value in {None, ""}:
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except ValueError:
        return str(value)


def _report_rows(manifest: list[dict[str, str]], status: list[dict[str, str]], metrics: list[dict[str, str]]) -> list[dict[str, str]]:
    latest_status = _latest_by_run(status)
    latest_metrics = _latest_by_run(metrics)
    rows: list[dict[str, str]] = []
    for row in manifest:
        if row.get("phase") != "health_50m":
            continue
        if row.get("N_act_target") != "150000000":
            continue
        if int(row.get("R", "1")) <= 1:
            continue
        status_row = latest_status.get(row["run_id"])
        metric_row = latest_metrics.get(row["run_id"], {})
        rows.append(
            {
                "run_id": row["run_id"],
                "state": _state(row, status_row),
                "K": row["K"],
                "R": row["R"],
                "k": row["k"],
                "exit_code": (status_row or {}).get("exit_code", ""),
                "worker": (status_row or {}).get("worker_id", ""),
                "gpu": (status_row or {}).get("gpu", ""),
                "tokens": (status_row or {}).get("num_input_tokens_seen", ""),
                "loss": _fmt(metric_row.get("tail5_loss")),
                "tok_s": _fmt(metric_row.get("tail5_tokens_per_second"), digits=0),
                "mfu_pct": _fmt(metric_row.get("tail5_mfu_pct"), digits=2),
                "load_loss": _fmt(metric_row.get("tail5_load_balancing_loss")),
                "log_path": (status_row or {}).get("log_path", metric_row.get("log_path", "")),
            }
        )
    rows.sort(key=lambda item: (int(item["K"]), int(item["R"]), int(item["k"])))
    return rows


def _write_markdown(rows: list[dict[str, str]], output: Path) -> None:
    counts = {state: sum(1 for row in rows if row["state"] == state) for state in ["passed", "running", "failed", "not_started"]}
    lines = [
        "# 150M MoE Local Proof Readiness",
        "",
        "Readiness means the `health_50m` run reaches 50M tokens, writes a checkpoint, has finite loss/no skipped iterations, and logs MoE load metrics.",
        "",
        "## Summary",
        "",
        f"- Planned 150M MoE health runs: {len(rows)}",
        f"- Passed: {counts['passed']}",
        f"- Running: {counts['running']}",
        f"- Failed: {counts['failed']}",
        f"- Not started: {counts['not_started']}",
        "",
        "## Runs",
        "",
        "| state | K | R | top-k | loss | tok/s | MFU % | load loss | worker | GPU | run |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {state} | {K} | {R} | {k} | {loss} | {tok_s} | {mfu_pct} | {load_loss} | {worker} | {gpu} | `{run_id}` |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Failure Handling",
            "",
            "- Retry OOM-only failures with lower micro-batch before changing architecture.",
            "- Current default fallback for 150M R32 is micro-batch 2 because micro-batch 4 OOMed on the 64k-vocabulary fused loss buffer.",
            "- If micro-batch 2 still OOMs, disable fused cross entropy only for the affected R32 config and rerun that config.",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("runs/local_proof_manifest.csv"))
    parser.add_argument("--status", type=Path, default=Path("reports/local_proof/local_proof_run_status.csv"))
    parser.add_argument("--metrics", type=Path, default=Path("reports/local_proof/local_proof_metrics.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/local_proof/150m_moe_readiness.md"))
    args = parser.parse_args()

    rows = _report_rows(
        _read_csv(REPO_ROOT / args.manifest),
        _read_csv(REPO_ROOT / args.status),
        _read_csv(REPO_ROOT / args.metrics),
    )
    _write_markdown(rows, REPO_ROOT / args.output)
    print(f"Wrote {REPO_ROOT / args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
