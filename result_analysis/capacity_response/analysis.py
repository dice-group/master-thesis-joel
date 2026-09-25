"""Compute coverage gaps and gap reductions from observed losses."""
from .matched_exposure import coverage_gap, summarize


def analyze(rows, *, reference_coverage, target_coverage,
            expected_expert_counts=None, reference_expert_count=None):
    """Return matched points, size-level coverage gaps and an equal-size summary."""
    points = coverage_gap(rows, reference_coverage, target_coverage)
    by_size, summary = summarize(points, expected_expert_counts, reference_expert_count)
    return {"matched_points": points, "by_size": by_size, "summary": summary}


def run(evidence, output):
    """Reproduce the reported comparisons and export their tables and figures."""
    from .reproduce import run as reproduce
    return reproduce(evidence, output)
