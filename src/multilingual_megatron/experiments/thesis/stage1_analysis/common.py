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


def _implementation_inventory(root: Path | None = None) -> dict[str, Path]:
    """Return the complete, canonically named Stage 1 analysis source surface."""

    thesis_dir = (root or Path(__file__).resolve().parents[1]).resolve()
    facade = thesis_dir / "stage1_deep_analysis.py"
    analysis_dir = thesis_dir / "stage1_analysis"
    required_dependencies = (
        thesis_dir / "stage1_scaling_fit.py",
        thesis_dir / "stage1_thesis_fit.py",
    )
    paths = [facade, *required_dependencies, *sorted(analysis_dir.rglob("*.py"))]
    missing = [path for path in paths[:3] if not path.is_file()]
    if missing or not analysis_dir.is_dir() or len(paths) == 3:
        details = ", ".join(str(path) for path in missing) or str(analysis_dir)
        raise DeepAnalysisError(
            f"Stage 1 analysis implementation is incomplete: {details}"
        )
    return {
        path.relative_to(thesis_dir).as_posix(): path
        for path in paths
    }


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
