"""Scientific guards for frozen prediction transfer and additive cohort scoring."""
import unittest

import numpy as np
import pandas as pd

from multilingual_megatron.experiments.thesis.stage1_saturation import frozen as f


def seed_fixture():
    fit = pd.DataFrame([{
        "trajectory_id": "B:E32:K2", "readout_id": "primary", "language": language,
        "ladder": "B", "E": 32, "K": 2, "D_total": 100., "D_t": exposure,
        "N_act": 100., "N_act_nonembedding": 80., "model_seed": 1234,
        "adjusted_loss": -2., "raw_nll": 3., "unigram_nll": 5.,
        "validation_token_count": 10, "D_family": 100. - exposure, "D_script": 0., "D_other": 0.,
    } for language, exposure in (("a", 40.), ("b", 60.))])
    seeds = fit.drop(columns=["N_act", "N_act_nonembedding", "D_family", "D_script", "D_other"]).copy()
    seeds["model_seed"], seeds["trajectory_id"], seeds["readout_id"] = 5678, "seed-trajectory", "seed-readout"
    seeds["metric_role"], seeds["target_token_ids_sha256"], seeds["unigram_counts_sha256"] = "trained", "tokens", "unigram"
    validation = pd.DataFrame([{"readout_id": "primary", "language": language,
                                "target_token_ids_sha256": "tokens", "unigram_counts_sha256": "unigram",
                                "token_count": 10} for language in ("a", "b")])
    return fit, seeds, validation


class FrozenSeedTest(unittest.TestCase):
    def test_transfers_features_without_replacing_seed_outcomes(self):
        fit, seeds, validation = seed_fixture()
        seeds["adjusted_loss"], seeds["raw_nll"] = -1.9, 3.1
        rows = f.join_seed_features(fit, seeds, validation)
        np.testing.assert_array_equal(rows.adjusted_loss, [-1.9, -1.9])
        np.testing.assert_array_equal(rows.primary_adjusted_loss, [-2., -2.])
        np.testing.assert_array_equal(rows.D_family, [60., 40.])
        self.assertEqual(set(rows.trajectory_id), {"seed-trajectory"})
        self.assertEqual(set(rows.primary_trajectory_id), {"B:E32:K2"})

    def test_target_exposure_mismatch_fails_before_prediction(self):
        fit, seeds, validation = seed_fixture()
        seeds.loc[0, "D_t"] += 1
        with self.assertRaisesRegex(ValueError, "D_t mismatch"):
            f.join_seed_features(fit, seeds, validation)

    def test_scored_token_hash_mismatch_fails(self):
        fit, seeds, validation = seed_fixture()
        validation.loc[1, "target_token_ids_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "validation identity"):
            f.join_seed_features(fit, seeds, validation)

    def test_zero_shot_does_not_enter_positive_exposure_transfer(self):
        fit, seeds, validation = seed_fixture()
        zero = seeds.iloc[[0]].assign(language="untrained", metric_role="zero_shot", D_t=0.)
        rows = f.join_seed_features(fit, pd.concat([seeds, zero], ignore_index=True), validation)
        self.assertEqual(len(rows), 2)
        self.assertTrue((rows.D_t > 0).all())

    def test_duplicate_seed_row_fails(self):
        fit, seeds, validation = seed_fixture()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            f.join_seed_features(fit, pd.concat([seeds, seeds.iloc[[0]]]), validation)


class WeightingTest(unittest.TestCase):
    def test_trajectory_means_do_not_count_readouts_as_replications(self):
        rows = pd.DataFrame({"trajectory_id": ["a", "b", "b", "b"], "readout_id": ["1", "2", "3", "4"],
                             "language": ["x", "y", "y", "y"], "prediction": [2., 0., 0., 0.], "adjusted_loss": [0.]*4})
        actual = f.balanced_metrics(rows)
        self.assertAlmostEqual(actual["rmse"], np.sqrt(2.))
        self.assertEqual(actual["trajectories"], 2)

    def test_mse_contributions_add_but_cohort_rmse_does_not(self):
        rows = pd.DataFrame({"model": ["m"]*4, "trajectory_id": ["a", "a", "b", "b"],
                             "readout_id": ["1", "1", "2", "2"], "language": ["x", "y", "x", "y"],
                             "prediction": [1., 3., 1., 3.], "adjusted_loss": [0.]*4})
        result = f.cohort_metrics(rows, {"x"}).set_index("cohort")
        self.assertAlmostEqual(result.loc["common12", "mse_contribution"], .5)
        self.assertAlmostEqual(result.loc["added38", "mse_contribution"], 4.5)
        self.assertAlmostEqual(result.loc["all50", "mse_contribution"], 5.)
        self.assertAlmostEqual(result.loc["all50", "rmse"], np.sqrt(5.))

    def test_constant_K_is_not_identified_by_varying_size_and_data(self):
        records = []
        for language, tiers in (("incumbent", [12, 50]), ("additional", [50])):
            for k in tiers:
                for n in [100., 200.]:
                    for d in [10., 20.]:
                        records.append({"language": language, "K": k, "N_act": n, "D_t": d,
                                        "trajectory_id": f"{k}-{n}"})
        fit = pd.DataFrame(records)
        fold = {"membership": {"train_trajectory_ids": list(fit.trajectory_id.unique())}}
        result = f.language_support(fit, fold, {"incumbent"}, {"incumbent", "additional"}).set_index("language")
        self.assertTrue(result.loc["additional", "local_breadth_exponents_confounded_with_amplitudes"])
        self.assertEqual(result.loc["additional", "log_feature_rank_of_4"], 3)
        self.assertFalse(result.loc["incumbent", "local_breadth_exponents_confounded_with_amplitudes"])
        self.assertEqual(result.loc["incumbent", "log_feature_rank_of_4"], 4)


if __name__ == "__main__":
    unittest.main()
