"""Paths and loaders for the tracked result packages.

Every analysis reads only these packages, so a fresh clone reproduces all results on a CPU:

- ``stage1_data_v1``: the Stage 1 grid (losses, fits, benchmarks, routing counts, training jobs).
- ``thesis_data_v1``: Stage 2 results and aggregated Stage 1 benchmark and routing summaries.
- ``stage1_jointmoe_token_contrast_v1``: the refit of JointMoE with tokens per language.
- the paper supplement: coefficients and held-out predictions of the selected scaling law.
"""
from functools import cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STAGE1 = ROOT / "result_analysis/stage1_data_v1"
SUMMARIES = ROOT / "result_analysis/thesis_data_v1"
JOINTMOE_DT = ROOT / "result_analysis/stage1_jointmoe_token_contrast_v1"
SUPPLEMENT = ROOT / "external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/supplement"
OUTPUT = ROOT / "outputs/multilingual_moe"

E_VALUES, K_VALUES, LADDERS = (1, 4, 16, 32), (1, 12, 50, 200), ("A", "B", "C", "D")


@cache
def stage1(name, columns=None):
    """One table of the Stage 1 package, e.g. ``stage1("main_grid")``."""
    return pd.read_parquet(STAGE1 / f"{name}.parquet", columns=list(columns) if columns else None)


@cache
def summaries(name):
    """One table of the summary package, e.g. ``summaries("stage2_benchmarks")``."""
    return pd.read_parquet(SUMMARIES / f"{name}.parquet")


@cache
def trained_losses():
    """Validation loss of every trained language at every main-grid endpoint (26,300 rows).

    ``adjusted_loss`` is the unigram-normalized loss L_t, ``D_t`` the training tokens of the
    language, ``nominal_tokens`` the planned training length and ``F = 6 N D`` the compute."""
    rows = stage1("main_grid").query("metric_role == 'trained'").copy()
    rows["F"] = 6.0 * rows.N_act * rows.D_total
    return rows


@cache
def endpoint_means():
    """Mean loss over the trained languages per endpoint, each language weighted equally (400 rows)."""
    keys = ["readout_id", "trajectory_id", "ladder", "E", "K", "N_act", "N_total", "nominal_tokens", "D_total", "F"]
    means = trained_losses().groupby(keys, as_index=False).adjusted_loss.mean()
    assert len(means) == 400
    return means.rename(columns={"adjusted_loss": "loss"})


@cache
def languages():
    return stage1("languages").set_index("language")


def language_set(k):
    """Sorted languages of the nested set with k languages (k in 1, 12, 50, 200)."""
    table = languages()
    return sorted(table.index[table[f"in_k{k}"]])


def language_names(codes):
    """English names; the corpus metadata lacks a name for a few languages such as cmn_Hani."""
    table = languages()
    names = table.name.fillna(table.index.to_series().map({"cmn_Hani": "Chinese"})).fillna(table.index.to_series())
    return names.loc[list(codes)]


@cache
def sampling_shares():
    """Mean share D_t / D_total of every language in every language set, indexed by (K, language)."""
    rows = trained_losses()
    return (rows.D_t / rows.D_total).groupby([rows.K, rows.language]).mean()
