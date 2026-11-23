"""The cost of adding languages, measured at equal training tokens per language.

The cost of expanding from K_a to K_b languages is the loss change of a language at the same
number of its own training tokens D_t:  Delta L_t = L_t(K_b) - L_t(K_a).
For every K_b endpoint, the K_a loss of the same language and configuration is interpolated
in log D_t; points outside the K_a range are skipped. Averages first pool languages and
endpoints within a model size, then weight the four sizes equally.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

from result_analysis.multilingual_moe.data import language_set, sampling_shares

EXPANSIONS = ((12, 50), (50, 200), (12, 200))


def interpolate(x, y, query, method="log-linear"):
    if method == "pchip":
        return float(PchipInterpolator(np.log(x), y)(np.log(query)))
    if method == "linear":
        return float(np.interp(query, x, y))
    return float(np.interp(np.log(query), np.log(x), y))


def matched_gaps(rows, ka, kb, languages=None, method="log-linear"):
    """Delta L_t for every K_b endpoint and every language of the K_a set (one row each)."""
    rows = rows[rows.language.isin(set(language_set(ka) if languages is None else languages))]
    keys = ["ladder", "E", "language"]
    reference = {key: curve.sort_values("D_t") for key, curve in rows[rows.K == ka].groupby(keys)}
    target = rows[rows.K == kb].copy()
    gaps = []
    for row in target.itertuples(index=False):
        curve = reference.get((row.ladder, row.E, row.language))
        inside = curve is not None and curve.D_t.min() <= row.D_t <= curve.D_t.max()
        gaps.append(row.adjusted_loss - interpolate(curve.D_t.values, curve.adjusted_loss.values, row.D_t, method)
                    if inside else np.nan)
    target["gap"] = gaps
    return target.dropna(subset=["gap"])


def average_cost(points):
    """Mean cost per number of experts: over languages and endpoints per size, then over sizes."""
    return points.groupby(["E", "ladder"]).gap.mean().groupby("E").mean()


def endpoint_curves(points):
    """Mean cost over languages for every K_b endpoint."""
    return (points.groupby(["ladder", "E", "nominal_tokens"], as_index=False)
            .agg(F=("F", "first"), N_act=("N_act", "first"), gap=("gap", "mean")))


def compute_ratio(ka, kb):
    """Compute needed at K_b to give the K_a languages their K_a tokens: 1 / their share at K_b."""
    return 1 / sampling_shares().loc[kb].reindex(language_set(ka)).sum()
