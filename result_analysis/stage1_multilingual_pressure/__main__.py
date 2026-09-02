"""Create the Stage 1 multilingual-pressure result bundle."""

from __future__ import annotations

import argparse
from pathlib import Path

from .allocation import (
    allocation_contrasts,
    interpolate_fixed_compute,
    select_allocation_pairs,
    write_allocation_tables,
)
from .derive import (
    COVERAGE_CONTRASTS,
    expert_gain,
    isoflop_coverage_cost,
    load_primary,
    load_seed_sidecar,
    matched_pressure,
    summarize,
    validate_primary_support,
    write_tables,
)
from .plot import (
    save_allocation_figure,
    save_coverage_contrasts,
    save_expert_gain_by_coverage,
    save_isoflop_coverage_cost,
    save_primary_figures,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("result_analysis/stage1_multilingual_pressure/outputs"),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    output = (root / args.output).resolve()

    frame = load_primary(root)
    primary = matched_pressure(frame)
    validate_primary_support(primary)
    by_ladder, summary = summarize(primary)
    seed = load_seed_sidecar(root)
    write_tables(
        output,
        primary,
        by_ladder,
        summary,
        seed,
        source_grid_trajectories=frame.trajectory_id.nunique(),
    )
    save_primary_figures(output, by_ladder, summary, seed)

    coverage_contrasts = {
        pair: summarize(matched_pressure(frame, *pair))
        for pair in COVERAGE_CONTRASTS
    }
    save_coverage_contrasts(output, coverage_contrasts)

    shared_languages = set(frame.loc[frame.K.eq(12), "language"])
    english = set(frame.loc[frame.K.eq(1), "language"])
    save_expert_gain_by_coverage(
        output,
        expert_gain(frame, shared_languages, (12, 50, 200)),
        expert_gain(frame, english, (1, 12, 50, 200)),
    )
    save_isoflop_coverage_cost(output, isoflop_coverage_cost(frame))

    pairs = select_allocation_pairs(frame)
    fixed = interpolate_fixed_compute(frame)
    allocation = allocation_contrasts(fixed, pairs)
    write_allocation_tables(output, pairs, fixed, allocation)
    save_allocation_figure(output, allocation)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
