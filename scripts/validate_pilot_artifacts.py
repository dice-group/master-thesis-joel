#!/usr/bin/env python3
"""Sanity-check generated pilot artifacts before any launch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pilot_common import read_csv


def _require(path: Path, errors: list[str]) -> None:
    if not path.exists():
        errors.append(f"missing: {path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("configs/run_manifests/manifest_pilot.csv"))
    parser.add_argument("--parameter-matching", type=Path, default=Path("reports/parameter_matching.csv"))
    parser.add_argument("--throughput", type=Path, default=Path("reports/throughput_benchmarks.csv"))
    parser.add_argument("--compute", type=Path, default=Path("reports/compute_estimates.csv"))
    args = parser.parse_args()

    errors: list[str] = []
    for path in (
        Path("docs/experiment_rationale.md"),
        Path("docs/experiment_definitions_and_decisions.md"),
        args.manifest,
        args.parameter_matching,
        args.throughput,
        args.compute,
        Path("data/language_mixtures/K12_s03.json"),
        Path("data/language_mixtures/K72_s03.json"),
        Path("data/language_mixtures/K200_s03.json"),
    ):
        _require(path, errors)

    if args.manifest.exists():
        rows = read_csv(args.manifest)
        if len(rows) != 60:
            errors.append(f"manifest should have 60 rows, found {len(rows)}")
        counts = {
            "launch_full": sum(row.get("launch_full") == "true" for row in rows),
            "launch_initial": sum(row.get("launch_initial") == "true" for row in rows),
            "launch_smoke": sum(row.get("launch_smoke") == "true" for row in rows),
        }
        if counts["launch_full"] != 32:
            errors.append(f"launch_full should be 32, found {counts['launch_full']}")
        if counts["launch_initial"] != 8:
            errors.append(f"launch_initial should be 8, found {counts['launch_initial']}")
        if counts["launch_smoke"] != 4:
            errors.append(f"launch_smoke should be 4, found {counts['launch_smoke']}")
        for row in rows:
            config_path = Path(row["config_path"])
            if not config_path.exists():
                errors.append(f"missing config: {config_path}")
                continue
            try:
                payload = json.loads(config_path.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"invalid json {config_path}: {exc}")
                continue
            if row["profile"] not in payload.get("profiles", {}):
                errors.append(f"profile {row['profile']} missing in {config_path}")

    if args.parameter_matching.exists():
        selected = [row for row in read_csv(args.parameter_matching) if row.get("selected_for_generation") == "True"]
        if len(selected) != 3:
            errors.append(f"parameter matching should select 3 architectures, found {len(selected)}")
        for row in selected:
            if row.get("status") not in {"within_3pct", "within_5pct_relaxed"}:
                errors.append(f"selected architecture has bad status: {row}")

    if errors:
        print("Pilot artifact validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print("Pilot artifact validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
