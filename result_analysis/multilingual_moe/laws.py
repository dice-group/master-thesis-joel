"""The selected scaling law: the repetition-aware joint law (``RN12-stored-common-K``).

L_t = L_inf,t + A_t E^delta K^phi(E) N^-(alpha(E) + gamma_N g(K))
              + B_t E^omega K^psi(E) N^zeta D_eff,t^-beta(E)

with 12 shared and 3 per-language coefficients. Coefficients are the certified fits of the
paper supplement: ``all_grid`` (all 400 endpoints) and one fit per held-out configuration.
Predictions use the independent equation oracle of the fitting code.
"""
from functools import cache
import json

from multilingual_megatron.experiments.thesis.stage1_fit.coverage_laws.replay import predict as replay

from result_analysis.multilingual_moe.data import SUPPLEMENT

NAME = "RN12-stored-common-K"
HOLDOUTS = ("largest_N_act", "E32", "K200_common_languages")
COEFFICIENTS = ["alpha_e1", "alpha_e32", "beta_e1", "beta_e32", "delta", "omega", "phi_e1", "phi_e32",
                "psi_e1", "psi_e32", "gamma_n", "eta_family", "eta_script", "gamma_other", "zeta",
                "lambda_repetition", "rho", "kappa", "chi"]


@cache
def fit(fold="all_grid"):
    """Coefficients of one certified fit as {coordinates, language_coefficients}."""
    fits = json.loads((SUPPLEMENT / "selected_law_coefficients.json").read_text())
    assert fits["model"] == NAME
    record = next(f for f in fits["fits"] if f["fold"] == fold)
    return dict(coordinates=[record["parameters"][k] for k in COEFFICIENTS],
                language_coefficients=record["language_coefficients"])


def predict(rows, fold="all_grid"):
    """Predicted unigram-normalized loss for rows with N_act, N_total, E, K, D_t, U_t and language."""
    return replay(NAME, fit(fold), rows)
