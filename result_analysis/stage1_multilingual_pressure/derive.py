"""Derive the Stage 1 matched-exposure results from sealed tables."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


EXPERTS = (1, 4, 16, 32)
COVERAGE_CONTRASTS = ((1, 12), (1, 50), (1, 200), (12, 50), (12, 200), (50, 200))
RELEASE = Path("result_analysis/stage1_abcd_jointmoe_x1_v1")
RELEASE_MANIFEST_SHA256 = "807b2476ff15c71f1164b92b4c8c12136c7ca9f610ce85acc24ea4a99723e806"
RELEASE_INTEGRITY_ID = "50a54525dae4f3102d0ff6811c52b38b74a82d9c5d5759c8891f1bf9c63ffc81"
SEED_SIDECAR = Path(__file__).resolve().parent / "reference_data/seed_attenuation_by_seed.csv"
SEED_SIDECAR_SHA256 = "20da102777a37095b572786094f7fa20f9774ee35b631356edd7a2ffe28c1000"


def sha256_file(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _release_manifest(root: Path) -> dict[str, Any]:
    path = root / RELEASE / "release_manifest.json"
    if sha256_file(path) != RELEASE_MANIFEST_SHA256:
        raise ValueError(f"unexpected release manifest: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("manifest_integrity_sha256") != RELEASE_INTEGRITY_ID:
        raise ValueError(f"unexpected release identity: {path}")
    return manifest


def load_release_table(root: Path, name: str, columns: Sequence[str]) -> pd.DataFrame:
    """Load one manifest-verified table from the sealed release."""
    manifest = _release_manifest(root)
    entry = manifest["table_inventory"][name]
    path = root / RELEASE / entry["path"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"hash mismatch for sealed table: {path}")
    frame = pd.read_parquet(path, columns=list(columns))
    if len(frame) != entry["rows"]:
        raise ValueError(f"row-count mismatch for sealed table: {path}")
    return frame


def load_primary(root: Path) -> pd.DataFrame:
    """Load trained-language loss, exposure, and model geometry."""
    validation = load_release_table(
        root,
        "validation_language",
        (
            "trajectory_id",
            "readout_id",
            "ladder",
            "experts",
            "language_count",
            "actual_tokens",
            "language",
            "metric_role",
            "raw_nll",
            "atlas_tao_unigram_adjusted_loss",
        ),
    ).query("metric_role == 'trained'")
    exposure = load_release_table(
        root,
        "data_exposure",
        ("trajectory_id", "readout_id", "language", "realized_self_exposure_tokens"),
    )
    configs = load_release_table(
        root,
        "model_configs",
        (
            "ladder",
            "experts",
            "declared_active_parameters",
            "configured_design_total_parameters",
        ),
    ).rename(
        columns={
            "experts": "E",
            "declared_active_parameters": "N_act",
            "configured_design_total_parameters": "N_total",
        }
    )

    frame = (
        validation.merge(
            exposure,
            on=["trajectory_id", "readout_id", "language"],
            validate="one_to_one",
        )
        .rename(
            columns={
                "experts": "E",
                "language_count": "K",
                "actual_tokens": "D_total",
                "realized_self_exposure_tokens": "D_t",
                "atlas_tao_unigram_adjusted_loss": "adjusted_loss",
            }
        )
        .merge(configs, on=["ladder", "E"], validate="many_to_one")
    )
    frame["R"] = frame.N_total / frame.N_act
    numeric = ["D_total", "D_t", "raw_nll", "adjusted_loss", "N_act", "N_total", "R"]
    if len(frame) != 26_300 or frame.trajectory_id.nunique() != 64:
        raise ValueError("unexpected Stage 1 trained-language inventory")
    if frame.readout_id.nunique() != 400:
        raise ValueError("unexpected Stage 1 readout inventory")
    if (
        not np.isfinite(frame[numeric].to_numpy(float)).all()
        or not (frame[["D_total", "D_t"]] > 0).all().all()
    ):
        raise ValueError("non-finite or non-positive Stage 1 inputs")
    return frame


def matched_pressure(
    frame: pd.DataFrame,
    reference_k: int = 12,
    target_k: int = 200,
) -> pd.DataFrame:
    """Compare target losses with same-language reference losses at matched D_t.

    Reference loss is linearly interpolated in log target exposure. Target
    points outside observed reference support are omitted; no extrapolation or
    fitted loss law is used.
    """
    if reference_k >= target_k:
        raise ValueError("reference_k must be smaller than target_k")

    keys = ["ladder", "E", "language"]
    references: dict[tuple[object, ...], pd.DataFrame] = {}
    for key, group in frame.loc[frame.K.eq(reference_k)].groupby(keys, observed=True):
        curve = group.sort_values("D_t")
        if curve.D_t.duplicated().any() or not curve.D_t.is_monotonic_increasing:
            raise ValueError(f"invalid reference exposure curve: {key}")
        references[key] = curve

    rows: list[dict[str, object]] = []
    for row in frame.loc[frame.K.eq(target_k)].itertuples(index=False):
        reference = references.get((row.ladder, row.E, row.language))
        if reference is None or not reference.D_t.min() <= row.D_t <= reference.D_t.max():
            continue
        log_reference_exposure = np.log(reference.D_t.to_numpy(float))
        log_target_exposure = np.log(float(row.D_t))
        adjusted_baseline = np.interp(
            log_target_exposure,
            log_reference_exposure,
            reference.adjusted_loss.to_numpy(float),
        )
        raw_baseline = np.interp(
            log_target_exposure,
            log_reference_exposure,
            reference.raw_nll.to_numpy(float),
        )
        pressure = float(row.adjusted_loss - adjusted_baseline)
        raw_pressure = float(row.raw_nll - raw_baseline)
        if not np.isclose(pressure, raw_pressure, atol=2e-12):
            raise ValueError("adjusted and raw matched-exposure contrasts disagree")
        reference_trajectories = reference.trajectory_id.unique()
        if len(reference_trajectories) != 1:
            raise ValueError("reference curve crosses trajectories")
        rows.append(
            {
                "ladder": row.ladder,
                "N_act": row.N_act,
                "E": row.E,
                "language": row.language,
                "reference_K": reference_k,
                "target_K": target_k,
                "reference_trajectory_id": reference_trajectories[0],
                "target_trajectory_id": row.trajectory_id,
                "target_readout_id": row.readout_id,
                "D_total": row.D_total,
                "D_t": row.D_t,
                "reference_loss": adjusted_baseline,
                "target_loss": row.adjusted_loss,
                "pressure": pressure,
            }
        )

    columns = (
        "ladder",
        "N_act",
        "E",
        "language",
        "reference_K",
        "target_K",
        "reference_trajectory_id",
        "target_trajectory_id",
        "target_readout_id",
        "D_total",
        "D_t",
        "reference_loss",
        "target_loss",
        "pressure",
    )
    matched = pd.DataFrame.from_records(rows, columns=columns)
    if matched.empty:
        raise ValueError(f"no matched K{reference_k}-to-K{target_k} support")
    return matched.sort_values(["ladder", "E", "language", "D_t"]).reset_index(drop=True)


def validate_primary_support(points: pd.DataFrame) -> None:
    """Check the frozen K12-to-K200 support without testing its outcome."""
    expected = {expert: 204 for expert in EXPERTS}
    if len(points) != 816 or points.groupby("E").size().to_dict() != expected:
        raise ValueError("unexpected K12-to-K200 matched-exposure support")
    if points.ladder.nunique() != 4 or points.language.nunique() != 12:
        raise ValueError("unexpected primary ladder or language support")
    trajectories = set(points.reference_trajectory_id) | set(points.target_trajectory_id)
    if len(trajectories) != 32:
        raise ValueError("unexpected primary source-trajectory support")


def summarize(
    points: pd.DataFrame,
    expected_experts: Sequence[int] | None = EXPERTS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average nested rows within active-size ladders, then ladders equally."""
    by_ladder = (
        points.groupby(["ladder", "N_act", "E"], as_index=False, observed=True)
        .pressure.mean()
        .sort_values(["E", "N_act"])
    )
    summary = (
        by_ladder.groupby("E", as_index=False, observed=True)
        .pressure.mean()
        .sort_values("E")
    )
    if expected_experts is not None and tuple(summary.E) != tuple(expected_experts):
        raise ValueError("missing expected expert configuration")
    return by_ladder, summary


def expert_gain(frame: pd.DataFrame, languages: set[str], coverages: Sequence[int]) -> pd.DataFrame:
    """Return descriptive E1-minus-E32 gains for one fixed language cohort."""
    selected = frame.loc[frame.language.isin(languages) & frame.K.isin(coverages)]
    losses = (
        selected.groupby(["ladder", "K", "E", "D_total"], observed=True)
        .adjusted_loss.mean()
        .unstack("E")
    )
    if 1 not in losses or 32 not in losses:
        raise ValueError("missing E1 or E32 support")
    gains = (losses[1] - losses[32]).rename("gain").reset_index()
    active_sizes = selected.groupby("ladder", observed=True).N_act.median().rename("N_act")
    return gains.merge(active_sizes, on="ladder", validate="many_to_one")


def isoflop_coverage_cost(
    frame: pd.DataFrame,
    budgets: Sequence[float] = (2.0, 4.0),
) -> pd.DataFrame:
    """Interpolate common-language K50/K200 loss differences at fixed FLOPs."""
    languages = set(frame.loc[frame.K.eq(12), "language"])
    observed = (
        frame.loc[frame.language.isin(languages) & frame.K.isin((12, 50, 200))]
        .groupby(["ladder", "E", "K", "D_total", "N_act"], as_index=False, observed=True)
        .adjusted_loss.mean()
    )
    observed["F_EFLOPs"] = (
        6.0 * observed.N_act.astype(float) * observed.D_total.astype(float) / 1e18
    )
    rows: list[dict[str, object]] = []
    for (ladder, expert, coverage, n_act), curve in observed.groupby(
        ["ladder", "E", "K", "N_act"], observed=True
    ):
        curve = curve.sort_values("F_EFLOPs")
        for budget in budgets:
            if curve.F_EFLOPs.min() <= budget <= curve.F_EFLOPs.max():
                rows.append(
                    {
                        "ladder": ladder,
                        "N_act": n_act,
                        "E": expert,
                        "K": coverage,
                        "F_EFLOPs": budget,
                        "loss": np.interp(
                            np.log(budget),
                            np.log(curve.F_EFLOPs),
                            curve.adjusted_loss,
                        ),
                    }
                )
    fixed = pd.DataFrame(rows)
    config_count = observed[["ladder", "E", "N_act"]].drop_duplicates().shape[0]
    pivot = fixed.pivot(
        index=["ladder", "N_act", "E", "F_EFLOPs"],
        columns="K",
        values="loss",
    )
    if len(pivot) != config_count * len(budgets) or pivot[[12, 50, 200]].isna().any().any():
        raise ValueError("incomplete shared IsoFLOP support")
    costs = pivot.assign(K50=lambda x: x[50] - x[12], K200=lambda x: x[200] - x[12])
    return (
        costs[["K50", "K200"]]
        .rename_axis(columns="comparison")
        .stack()
        .rename("cost")
        .reset_index()
    )


def load_seed_sidecar(root: Path) -> pd.DataFrame:
    """Load the frozen confirmation shipped with this analysis.

    ``root`` remains accepted for caller compatibility; the fixed-hash sidecar
    is independent of the separately supplied primary-release location.
    """
    path = SEED_SIDECAR
    if sha256_file(path) != SEED_SIDECAR_SHA256:
        raise ValueError(f"unexpected seed sidecar: {path}")
    seed = pd.read_csv(path)
    required = {"seed", "E1_pressure", "E16_pressure", "E32_pressure", "relative_attenuation"}
    if not required.issubset(seed.columns) or len(seed) != 3 or seed.seed.nunique() != 3:
        raise ValueError(f"unexpected seed inventory: {path}")
    expected = 1 - seed.E32_pressure / seed.E1_pressure
    if not np.allclose(seed.relative_attenuation, expected, atol=1e-12):
        raise ValueError(f"inconsistent seed-derived quantities: {path}")
    return seed.sort_values("seed").reset_index(drop=True)


def write_tables(
    output: Path,
    points: pd.DataFrame,
    by_ladder: pd.DataFrame,
    summary: pd.DataFrame,
    seed: pd.DataFrame,
    source_grid_trajectories: int,
) -> None:
    """Write regenerable results while leaving sealed inputs immutable."""
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    points.to_csv(tables / "pressure_points.csv", index=False)
    by_ladder.to_csv(tables / "pressure_by_ladder.csv", index=False)
    summary.to_csv(tables / "pressure_summary.csv", index=False)
    seed.to_csv(tables / "seed_attenuation.csv", index=False)

    pressure = summary.set_index("E").pressure
    source_trajectories = set(points.reference_trajectory_id) | set(points.target_trajectory_id)
    headline = {
        "E1_pressure": float(pressure.loc[1]),
        "E32_pressure": float(pressure.loc[32]),
        "relative_attenuation": float(1 - pressure.loc[32] / pressure.loc[1]),
        "matched_nested_rows": len(points),
        "primary_source_trajectories": len(source_trajectories),
        "outer_active_size_summaries": points.ladder.nunique(),
        "source_grid_trajectories": source_grid_trajectories,
        "release_manifest_sha256": RELEASE_MANIFEST_SHA256,
        "seed_sidecar_sha256": SEED_SIDECAR_SHA256,
    }
    (tables / "headline.json").write_text(
        json.dumps(headline, indent=2) + "\n",
        encoding="utf-8",
    )
