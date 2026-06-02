#!/usr/bin/env python3
"""Gate and print/launch pilot training commands."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from pilot_common import read_csv

REPO_ROOT = Path(__file__).resolve().parents[1]


def _bool(raw: str) -> bool:
    return str(raw).strip().lower() in {"1", "true", "yes", "y"}


def _gate(phase: str) -> list[str]:
    required = [
        Path("docs/experiment_rationale.md"),
        Path("configs/run_manifests/manifest_pilot.csv"),
        Path("reports/parameter_matching.csv"),
        Path("reports/compute_estimates.csv"),
        Path("reports/throughput_benchmarks.csv"),
    ]
    errors = [f"missing required artifact: {path}" for path in required if not path.exists()]
    throughput_rows = read_csv(Path("reports/throughput_benchmarks.csv")) if Path("reports/throughput_benchmarks.csv").exists() else []
    if phase == "full" and any(row.get("status") != "measured_from_artifact" for row in throughput_rows):
        errors.append("full launch is blocked until representative throughput rows are measured")
    return errors


def _pipeline_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}:{env.get('PYTHONPATH', '')}"
    return env


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("configs/run_manifests/manifest_pilot.csv"))
    parser.add_argument("--only-launch-selected", default="true")
    parser.add_argument("--phase", choices=["smoke", "initial", "full"], default="smoke")
    parser.add_argument("--execute", action="store_true", help="Run commands instead of printing them.")
    args = parser.parse_args()

    errors = _gate(args.phase)
    if errors:
        print("Launch gate failed:")
        for error in errors:
            print(f"- {error}")
        return 1

    flag = {"smoke": "launch_smoke", "initial": "launch_initial", "full": "launch_full"}[args.phase]
    rows = [row for row in read_csv(args.manifest) if _bool(row.get(flag, ""))]
    if _bool(args.only_launch_selected):
        rows = [row for row in rows if _bool(row.get(flag, ""))]
    commands = [
        [
            sys.executable,
            "-m",
            "multilingual_megatron.pipeline",
            "--config",
            row["config_path"],
            "--profile",
            row["profile"],
            "--start-at",
            "sample",
            "--stop-after",
            "summary",
        ]
        for row in rows
    ]
    print(f"Prepared {len(commands)} {args.phase} command(s).")
    for cmd in commands:
        print(" ".join(cmd))
    if args.execute:
        for cmd in commands:
            subprocess.run(cmd, cwd=REPO_ROOT, env=_pipeline_env(), check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
