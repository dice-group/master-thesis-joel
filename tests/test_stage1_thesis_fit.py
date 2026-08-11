from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from multilingual_megatron.experiments.thesis.stage1_scaling_fit import FitRow  # noqa: E402
from multilingual_megatron.experiments.thesis.stage1_holdout_validation import (  # noqa: E402
    audit_structured_splits,
    trajectory_cluster_bootstrap,
)
from multilingual_megatron.experiments.thesis.stage1_thesis_fit import (  # noqa: E402
    effective_exponents,
    fit_candidate,
    predict,
)


def _synthetic_rows() -> list[FitRow]:
    rows: list[FitRow] = []
    language_coefficients = {
        "eng_Latn": (-4.8, 0.55, 0.35),
        "deu_Latn": (-4.2, 0.70, 0.25),
    }
    parameters = {
        "alpha_0": 0.28,
        "alpha_1": 0.015,
        "beta_0": 0.22,
        "beta_1": -0.01,
        "delta": -0.08,
        "omega": -0.03,
        "phi_0": 0.06,
        "phi_1": -0.012,
        "psi_0": -0.04,
        "psi_1": 0.008,
    }
    for ladder, active in (
        ("A", 100_000_000.0),
        ("B", 200_000_000.0),
        ("C", 350_000_000.0),
        ("D", 600_000_000.0),
    ):
        for experts in (1, 4, 16, 32):
            log_e = __import__("math").log(experts)
            alpha = parameters["alpha_0"] + parameters["alpha_1"] * log_e
            beta = parameters["beta_0"] + parameters["beta_1"] * log_e
            phi = parameters["phi_0"] + parameters["phi_1"] * log_e
            psi = parameters["psi_0"] + parameters["psi_1"] * log_e
            for language_count in (1, 12, 50, 200):
                for total_tokens in (0.5e9, 1e9, 2e9, 4e9):
                    for language, (floor, a_value, b_value) in language_coefficients.items():
                        exposure = total_tokens / language_count
                        capacity = (
                            experts**parameters["delta"]
                            * language_count**phi
                            / (active / 1e8) ** alpha
                        )
                        data = (
                            experts**parameters["omega"]
                            * language_count**psi
                            / (exposure / 1e9) ** beta
                        )
                        loss = floor + a_value * capacity + b_value * data
                        rows.append(
                            FitRow(
                                trajectory_id=f"{ladder}:E{experts}:K{language_count}",
                                checkpoint_id=(
                                    f"{ladder}-E{experts}-K{language_count}-D{total_tokens}"
                                ),
                                ladder=ladder,
                                experts=experts,
                                language_count=language_count,
                                active_parameters=active,
                                active_parameters_nonembed=0.8 * active,
                                total_tokens=total_tokens,
                                language=language,
                                adjusted_loss=loss,
                                raw_nll=loss + 8.0,
                                self_exposure_tokens=exposure,
                            )
                        )
    return rows


class Stage1ThesisFitTest(unittest.TestCase):
    def test_full_thesis_law_fits_language_specific_coefficients(self) -> None:
        rows = _synthetic_rows()
        fit = fit_candidate(
            "thesis_full_interactions",
            rows,
            starts=3,
            seed=17,
            max_nfev=1_000,
        )

        self.assertTrue(fit["optimizer_success"])
        self.assertLess(fit["metrics"]["weighted_rmse"], 1e-6)
        self.assertEqual(fit["coefficient_active_sets"]["A_and_B"], 2)
        for coefficients in fit["language_coefficients"].values():
            self.assertGreater(coefficients["A"], 0)
            self.assertGreater(coefficients["B"], 0)

    def test_predictions_and_effective_exponents_are_finite(self) -> None:
        rows = _synthetic_rows()
        fit = fit_candidate(
            "thesis_main_effects",
            rows,
            starts=2,
            seed=3,
            max_nfev=500,
        )
        predictions = predict(fit, rows)
        exponents = effective_exponents(fit["parameters"])

        self.assertEqual(len(predictions), len(rows))
        self.assertEqual(set(exponents), {"E1", "E4", "E16", "E32"})
        self.assertGreater(min(item["alpha"] for item in exponents.values()), 0)
        self.assertGreater(min(item["beta"] for item in exponents.values()), 0)

    def test_huber_sensitivity_downweights_an_outlying_observation(self) -> None:
        clean = _synthetic_rows()
        contaminated = list(clean)
        contaminated[-1] = replace(
            contaminated[-1],
            adjusted_loss=contaminated[-1].adjusted_loss + 5.0,
        )
        ols = fit_candidate(
            "thesis_main_effects",
            contaminated,
            starts=2,
            seed=5,
            max_nfev=500,
        )
        huber = fit_candidate(
            "thesis_main_effects",
            contaminated,
            starts=2,
            seed=5,
            max_nfev=500,
            objective="huber",
            huber_scale=0.05,
        )
        ols_error = sum(
            (predicted - row.adjusted_loss) ** 2
            for predicted, row in zip(predict(ols, clean), clean)
        )
        huber_error = sum(
            (predicted - row.adjusted_loss) ** 2
            for predicted, row in zip(predict(huber, clean), clean)
        )

        self.assertEqual(huber["objective"], "huber")
        self.assertEqual(huber["huber_scale"], 0.05)
        self.assertIsNone(ols["huber_scale"])
        self.assertLess(huber_error, ols_error)

    def test_split_audit_distinguishes_independent_and_horizon_views(self) -> None:
        audit = audit_structured_splits(_synthetic_rows())

        self.assertEqual(audit["largest_ladder_D"]["trajectory_overlap"], 0)
        self.assertEqual(audit["E32"]["trajectory_overlap"], 0)
        self.assertEqual(
            audit["terminal_tokens"]["role"],
            "dependent_within_trajectory_horizon_diagnostic",
        )
        self.assertEqual(
            audit["terminal_tokens"]["trajectory_overlap"],
            audit["terminal_tokens"]["test_trajectories"],
        )

    def test_paired_trajectory_bootstrap_is_deterministic(self) -> None:
        values = {
            "thesis_main_effects": {
                "axis_a": {"t1": 0.01, "t2": 0.04},
                "axis_b": {"t1": 0.09, "t2": 0.16},
            },
            "thesis_full_interactions": {
                "axis_a": {"t1": 0.0121, "t2": 0.0441},
                "axis_b": {"t1": 0.1024, "t2": 0.1764},
            },
        }
        first = trajectory_cluster_bootstrap(values, replicates=100, seed=17)
        second = trajectory_cluster_bootstrap(values, replicates=100, seed=17)

        self.assertEqual(first, second)
        interval = first["paired_full_minus_main_intervals"]["mean"]
        self.assertGreater(interval["median"], 0)
        self.assertLessEqual(interval["lower_95"], interval["upper_95"])


if __name__ == "__main__":
    unittest.main()
