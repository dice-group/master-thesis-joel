"""Smoothed learning curves: loss of each language as a function of training tokens.

Each language's losses over the endpoints of one run are fitted with a monotone cubic
B-spline in log tokens (``result_analysis.learning_curves``). The smoothing penalty is the
value selected by cross-validation in the paper's fitting policy.
"""
import numpy as np

from result_analysis.learning_curves import LearningCurve
from result_analysis.multilingual_moe.data import trained_losses

PENALTY = 10 ** -6.25          # 5.62e-7


class RunCurves:
    """Smoothed per-language losses of one run (ladder, E, K) against total training tokens."""

    def __init__(self, ladder, experts, k, languages):
        rows = trained_losses().query("ladder == @ladder and E == @experts and K == @k and language in @languages")
        table = rows.pivot(index="D_total", columns="language", values="adjusted_loss")[list(languages)]
        self.tokens = table.index.to_numpy(float)
        self.N_act = float(rows.N_act.iloc[0])
        self.languages = list(languages)
        fits = [LearningCurve.fit(self.tokens, table[l].to_numpy(), PENALTY) for l in self.languages]
        self.curve = LearningCurve(self.tokens, table.mean(axis=1).to_numpy(), PENALTY,
                                   np.stack([f.coefficients for f in fits], axis=1))

    def losses(self, tokens):
        """Per-language losses, shape (len(tokens), languages)."""
        return np.atleast_2d(self.curve(np.atleast_1d(np.asarray(tokens, float))))

    def mean(self, tokens):
        return self.losses(tokens).mean(axis=1)

    def compute_range(self):
        return 6 * self.N_act * self.tokens[0], 6 * self.N_act * self.tokens[-1]
