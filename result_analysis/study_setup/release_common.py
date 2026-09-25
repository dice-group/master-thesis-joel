"""Shared errors, hashes, JSON conversion, and table loading."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Sequence

from multilingual_megatron.experiments.thesis.stage1_scaling_fit import Stage1FitError


class DeepAnalysisError(Stage1FitError):
    """Raised when the release cannot support a defensible analysis."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


IMPLEMENTATION_DIGEST_ALGORITHM = "stage1-analysis-python-sources/v1"


IMPLEMENTATION_SOURCE_PATHS = (
    "result_analysis/capacity_response/release_contrasts.py",
    "result_analysis/routing_analysis/release_diagnostics.py",
    "result_analysis/scaling_law_fit/release_diagnostics.py",
    "result_analysis/scaling_law_fit/release_repetition.py",
    "result_analysis/study_setup/deep_analysis.py",
    "result_analysis/study_setup/release_claims.py",
    "result_analysis/study_setup/release_common.py",
    "result_analysis/study_setup/release_constants.py",
    "result_analysis/study_setup/release_data.py",
    "result_analysis/study_setup/release_presentation.py",
    "result_analysis/study_setup/release_systems.py",
    "src/multilingual_megatron/experiments/thesis/stage1_scaling_fit.py",
    "src/multilingual_megatron/experiments/thesis/stage1_thesis_fit.py",
)

def _implementation_inventory(root: Path | None = None) -> dict[str, Path]:
    """Return relocated analysis sources and their existing fit dependencies."""
    repo = (root or Path(__file__).resolve().parents[2]).resolve()
    paths = {relative: repo / relative for relative in IMPLEMENTATION_SOURCE_PATHS}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise DeepAnalysisError(
            "Stage 1 analysis implementation is incomplete: " + ", ".join(missing)
        )
    return paths


def _implementation_file_sha256(root: Path | None = None) -> dict[str, str]:
    """Hash every source file that can change the deep-analysis result."""

    return {
        relative: _sha256(path)
        for relative, path in _implementation_inventory(root).items()
    }


def _implementation_sha256(root: Path | None = None) -> str:
    """Hash canonical source names and bytes into one cache-invalidation seal."""

    digest = hashlib.sha256()
    digest.update(IMPLEMENTATION_DIGEST_ALGORITHM.encode("utf-8") + b"\0")
    for relative, path in _implementation_inventory(root).items():
        payload = path.read_bytes()
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update(str(len(payload)).encode("ascii") + b"\0")
        digest.update(payload)
        digest.update(b"\0")
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    """Convert numpy/pandas scalar values into stable JSON values."""

    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if hasattr(value, "item"):
        return _jsonable(value.item())
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


def _table_path(release_dir: Path, name: str) -> Path:
    path = release_dir / "tables" / f"{name}.parquet"
    if not path.is_file():
        raise DeepAnalysisError(f"Missing release table: {path}")
    return path


def _read_table(
    release_dir: Path, name: str, columns: Sequence[str] | None = None
):
    import pandas as pd

    return pd.read_parquet(_table_path(release_dir, name), columns=columns)
