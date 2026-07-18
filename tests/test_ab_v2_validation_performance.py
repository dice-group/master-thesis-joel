from __future__ import annotations

import json
from pathlib import Path

from multilingual_megatron.experiments.thesis.ab_v2_validation_performance import (
    _numerical_comparison,
)


def _manifest(path: Path, *, tokens: int = 100, raw_nll: float = 2.5, nll_sum: float = 250.0) -> dict:
    payload = {
        "language": "eng_Latn",
        "token_count": tokens,
        "raw_nll": raw_nll,
        "nll_sum": nll_sum,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return {"languages": {"eng_Latn": {"path": str(path)}}}


def test_validation_microbatch_comparison_accepts_identical_loss(tmp_path: Path) -> None:
    baseline = _manifest(tmp_path / "baseline.json")
    candidate = _manifest(tmp_path / "candidate.json")

    result = _numerical_comparison(
        baseline=baseline,
        candidate=candidate,
        language="eng_Latn",
        contract={"raw_nll_abs_tolerance": 1e-6, "nll_sum_relative_tolerance": 1e-8},
    )

    assert result["pass"] is True
    assert result["token_count_match"] is True


def test_validation_microbatch_comparison_rejects_loss_or_token_drift(tmp_path: Path) -> None:
    baseline = _manifest(tmp_path / "baseline.json")
    candidate = _manifest(tmp_path / "candidate.json", tokens=99, raw_nll=2.50001)

    result = _numerical_comparison(
        baseline=baseline,
        candidate=candidate,
        language="eng_Latn",
        contract={"raw_nll_abs_tolerance": 1e-6, "nll_sum_relative_tolerance": 1e-8},
    )

    assert result["pass"] is False
    assert result["token_count_match"] is False
    assert result["raw_nll_pass"] is False
