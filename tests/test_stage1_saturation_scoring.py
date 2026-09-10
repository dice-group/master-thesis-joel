import unittest
import numpy as np
import pandas as pd

from multilingual_megatron.experiments.thesis.stage1_saturation.scoring import paired_pressure, rmse_changes


class DiagnosticPairingTest(unittest.TestCase):
    def test_pairs_parent_and_cell_before_computing_signed_change(self):
        frame = pd.DataFrame({"fold": ["a", "b", "b", "a"],
            "model": ["M5-ND", "M5-ND-tied", "M5-ND", "M5-ND-tied"],
            "rmse": [.1, .31, .3, .08]})
        result = rmse_changes(frame, ["fold"]).set_index("fold")
        self.assertEqual(result.parent_model.tolist(), ["M5-ND", "M5-ND"])
        np.testing.assert_allclose(result.delta_rmse, [-.02, .01])

    def test_duplicate_diagnostic_cells_are_rejected(self):
        frame = pd.DataFrame({"fold": ["a", "a", "a"],
            "model": ["M5-ND", "M5-ND", "M5-ND-tied"], "rmse": [.1, .2, .1]})
        with self.assertRaises(ValueError):
            rmse_changes(frame, ["fold"])

    def test_missing_pair_is_not_fabricated(self):
        frame = pd.DataFrame({"fold": ["a"], "model": ["M5-ND"], "rmse": [.1]})
        with self.assertRaises(ValueError):
            rmse_changes(frame, ["fold"])


class PressureTest(unittest.TestCase):
    def fixture(self):
        k = np.array([12, 12, 200, 200])
        d = np.array([1., 4., 2., 8.])
        return pd.DataFrame({"ladder": ["B"]*4, "E": [32]*4, "language": ["a"]*4,
            "K": k, "D_t": d, "D_total": k*d, "D_family": [0.]*4,
            "D_script": [0.]*4, "D_other": (k-1)*d,
            "adjusted_loss": -np.log(d)+.1*np.log(k),
            "trajectory_id": ["reference", "reference", "target", "target"],
            "readout_id": ["r1", "r2", "r3", "r4"]})

    def test_matches_realized_exposure_and_does_not_extrapolate(self):
        def predict(name, selected, rows):
            np.testing.assert_allclose(rows[["D_t", "D_family", "D_script", "D_other"]].sum(axis=1), rows.D_total)
            return -np.log(rows.D_t)+.1*np.log(rows.K)
        result = paired_pressure(self.fixture(), {}, predict, 12)
        self.assertEqual(result.readout_id.tolist(), ["r3"])
        self.assertAlmostEqual(result.observed_pressure.iloc[0], .1*np.log(200/12))
        self.assertAlmostEqual(result.pressure_error.iloc[0], 0.)

    def test_unsupported_language_is_not_fabricated(self):
        rows = self.fixture()
        rows.loc[rows.K.eq(200), "language"] = "newcomer"
        result = paired_pressure(rows, {}, lambda *args: None, 12)
        self.assertTrue(result.empty)
