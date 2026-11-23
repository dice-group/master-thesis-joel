"""Validate and load observed Stage 1 release rows without fitting a law."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from multilingual_megatron.experiments.studies.stage1_release.exposure import Stage1DataError

@dataclass(frozen=True)
class FitRow:
    trajectory_id: str
    checkpoint_id: str
    ladder: str
    experts: int
    language_count: int
    active_parameters: float
    total_tokens: float
    language: str
    adjusted_loss: float
    raw_nll: float
    self_exposure_tokens: float
    active_parameters_nonembed: float | None = None
    exact_unique_tokens: float | None = None
    unique_tokens_lower_bound: float | None = None


@dataclass(frozen=True)
class FitDataset:
    rows: tuple[FitRow, ...]
    source_paths: dict[str, str]
    source_sha256: dict[str, str]
    cache_sha256: dict[str, str]

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_release_dataset(
    release_root: Path,
    *,
    ladders: Sequence[str] = ("A", "B", "C", "D"),
) -> FitDataset:
    """Load fit rows from the validated central A--D Parquet release."""

    import numpy as np
    import pandas as pd

    tables = release_root / "tables"
    paths = {
        name: tables / f"{name}.parquet"
        for name in ("readouts", "validation_language", "data_exposure", "model_configs")
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise Stage1DataError("Missing release tables:\n" + "\n".join(missing))

    requested = tuple(str(value) for value in ladders)
    if not requested or len(requested) != len(set(requested)):
        raise Stage1DataError("Requested ladders must be unique and non-empty")

    readouts = pd.read_parquet(
        paths["readouts"],
        columns=[
            "readout_id",
            "trajectory_id",
            "ladder",
            "experts",
            "language_count",
            "actual_tokens",
            "trained_language_count",
            "primary_metric_name",
            "provenance_class",
        ],
    )
    readouts = readouts.loc[readouts["ladder"].isin(requested)].copy()
    if set(readouts["ladder"]) != set(requested):
        raise Stage1DataError(
            f"Requested ladders {sorted(requested)}, found {sorted(set(readouts['ladder']))}"
        )
    if not readouts["readout_id"].is_unique:
        raise Stage1DataError("Release readout IDs are not unique")
    if not readouts["primary_metric_name"].eq(
        "trained_equal_language_atlas_tao_unigram_adjusted_loss"
    ).all():
        raise Stage1DataError("Release primary validation metric changed")
    if not readouts["provenance_class"].eq("observed").all():
        raise Stage1DataError("Non-observed readout entered the fit release")

    readout_ids = set(readouts["readout_id"])
    validation = pd.read_parquet(
        paths["validation_language"],
        columns=[
            "readout_id",
            "trajectory_id",
            "ladder",
            "experts",
            "language_count",
            "actual_tokens",
            "language",
            "metric_role",
            "raw_nll",
            "atlas_tao_unigram_adjusted_loss",
            "provenance_class",
        ],
    )
    validation = validation.loc[
        validation["readout_id"].isin(readout_ids)
        & validation["metric_role"].eq("trained")
    ].copy()
    exposure = pd.read_parquet(
        paths["data_exposure"],
        columns=[
            "readout_id",
            "language",
            "metric_role",
            "realized_self_exposure_tokens",
            "exact_unique_language_tokens_including_eod",
            "unique_language_tokens_lower_bound_including_eod",
            "provenance_class",
        ],
    )
    exposure = exposure.loc[
        exposure["readout_id"].isin(readout_ids)
        & exposure["metric_role"].eq("trained")
    ].copy()
    key = ["readout_id", "language"]
    if validation.duplicated(key).any() or exposure.duplicated(key).any():
        raise Stage1DataError("Duplicate trained-language rows in the release")
    if set(validation["readout_id"]) != readout_ids or set(exposure["readout_id"]) != readout_ids:
        raise Stage1DataError("Validation/exposure tables do not cover every readout")
    if not validation["provenance_class"].eq("observed").all():
        raise Stage1DataError("Non-observed language validation entered the fit")
    if not exposure["provenance_class"].eq("observed").all():
        raise Stage1DataError("Non-observed language exposure entered the fit")

    counts = validation.groupby("readout_id", observed=True).size()
    expected_counts = readouts.set_index("readout_id")["trained_language_count"]
    if not counts.reindex(expected_counts.index).eq(expected_counts).all():
        raise Stage1DataError("Trained-language row counts disagree with readout metadata")

    joined = validation.merge(
        exposure.drop(columns=["metric_role", "provenance_class"]),
        on=key,
        how="inner",
        validate="one_to_one",
    )
    models = pd.read_parquet(
        paths["model_configs"],
        columns=[
            "ladder",
            "experts",
            "declared_active_parameters",
            "declared_active_nonembedding_parameters",
        ],
    )
    models = models.loc[models["ladder"].isin(requested)].copy()
    if models.duplicated(["ladder", "experts"]).any():
        raise Stage1DataError("Model configuration keys are not unique")
    joined = joined.merge(
        models,
        on=["ladder", "experts"],
        how="left",
        validate="many_to_one",
    )
    numeric = [
        "actual_tokens",
        "raw_nll",
        "atlas_tao_unigram_adjusted_loss",
        "realized_self_exposure_tokens",
        "declared_active_parameters",
        "declared_active_nonembedding_parameters",
    ]
    if joined[numeric].isna().any().any() or not np.isfinite(
        joined[numeric].to_numpy(dtype=float)
    ).all():
        raise Stage1DataError("Release fit inputs contain missing or non-finite values")
    if (joined["realized_self_exposure_tokens"] <= 0).any():
        raise Stage1DataError("Release contains non-positive realized language exposure")

    joined = joined.sort_values(
        ["ladder", "experts", "language_count", "actual_tokens", "language"]
    )

    def optional_float(value: Any) -> float | None:
        return None if pd.isna(value) else float(value)

    rows = tuple(
        FitRow(
            trajectory_id=str(item.trajectory_id),
            checkpoint_id=str(item.readout_id),
            ladder=str(item.ladder),
            experts=int(item.experts),
            language_count=int(item.language_count),
            active_parameters=float(item.declared_active_parameters),
            active_parameters_nonembed=float(item.declared_active_nonembedding_parameters),
            total_tokens=float(item.actual_tokens),
            language=str(item.language),
            adjusted_loss=float(item.atlas_tao_unigram_adjusted_loss),
            raw_nll=float(item.raw_nll),
            self_exposure_tokens=float(item.realized_self_exposure_tokens),
            exact_unique_tokens=optional_float(
                item.exact_unique_language_tokens_including_eod
            ),
            unique_tokens_lower_bound=optional_float(
                item.unique_language_tokens_lower_bound_including_eod
            ),
        )
        for item in joined.itertuples(index=False)
    )
    return FitDataset(
        rows=rows,
        source_paths={name: str(path.resolve()) for name, path in paths.items()},
        source_sha256={name: _sha256(path) for name, path in paths.items()},
        cache_sha256={},
    )
