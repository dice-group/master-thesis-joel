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
