#!/usr/bin/env python3
"""Generate planning PNG plots for the multilingual MoE pilot."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pilot_common import read_csv, write_csv


def _save_bar(path: Path, *, title: str, labels: list[str], values: list[float], ylabel: str) -> None:
    width = max(7.0, min(16.0, 0.36 * max(1, len(labels))))
    plt.figure(figsize=(width, 4.8))
    plt.bar(labels, values, color="#2563eb")
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=170)
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("configs/run_manifests/manifest_pilot.csv"))
    parser.add_argument("--language-summary", type=Path, default=Path("reports/language_mixture_summary.csv"))
    parser.add_argument("--compute", type=Path, default=Path("reports/compute_estimates.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/plots"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_csv(args.manifest)
    compute = read_csv(args.compute) if args.compute.exists() else []

    selection_counts = []
    for launch_col in ("launch_smoke", "launch_initial", "launch_full"):
        selected = [row for row in manifest if str(row.get(launch_col, "")).lower() == "true"]
        selection_counts.append({"selection": launch_col, "runs": len(selected)})
    write_csv(args.output_dir / "pilot_selection_counts.csv", selection_counts)

    counts = {}
    for row in manifest:
        if str(row.get("launch_full", "")).lower() != "true":
            continue
        key = (int(row["N_act_target"]), int(row["K"]))
        counts[key] = counts.get(key, 0) + 1
    _save_bar(
        args.output_dir / "selected_full_runs_by_scale_language.png",
        title="Selected full runs by scale and language count",
        labels=[f"{n // 1_000_000}M/K{k}" for n, k in counts],
        values=[float(counts[key]) for key in counts],
        ylabel="selected full runs",
    )

    if compute:
        by_scale = {}
        for row in compute:
            if str(row.get("launch_full", "")).lower() != "true":
                continue
            label = f"{int(row['N_act_target']) // 1_000_000}M"
            by_scale[label] = by_scale.get(label, 0.0) + float(row["C_theory"]) / 1e18
        _save_bar(
            args.output_dir / "selected_full_compute_by_scale.png",
            title="Selected full theoretical compute by scale",
            labels=list(by_scale),
            values=list(by_scale.values()),
            ylabel="EFLOPs",
        )

    if args.language_summary.exists():
        language_rows = read_csv(args.language_summary)
        k200 = [row for row in language_rows if row["K"] == "200"]
        k200.sort(key=lambda row: float(row["r_l_16B"] or 0), reverse=True)
        top = k200[:30]
        _save_bar(
            args.output_dir / "k200_top_repetition_16b.png",
            title="K200 highest repetition ratios at 16B tokens",
            labels=[row["language"] for row in top],
            values=[float(row["r_l_16B"] or 0) for row in top],
            ylabel="repetition ratio",
        )

    print(f"Wrote planning PNG plots to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
