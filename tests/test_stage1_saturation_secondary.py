import unittest
import numpy as np
import pandas as pd

from multilingual_megatron.experiments.thesis.stage1_saturation.secondary import support_and_slopes


class SupportTest(unittest.TestCase):
    def test_censored_supply_never_becomes_an_effective_pass(self):
        rows = pd.DataFrame({"trajectory_id": ["A"]*4+["B"]*4, "language": ["a"]*8,
            "ladder": ["A"]*8, "experts": [1]*8, "language_count": [200]*8,
            "effective_exposure_passes": [.25, .5, 1., 2.]+[np.nan]*4,
            "adjusted_loss": [2., 1., .8, .6]*2})
        support, slopes = support_and_slopes(rows)
        self.assertEqual(support.eligible.tolist(), [True, False])
        self.assertEqual(len(slopes), 1)
        self.assertAlmostEqual(slopes.pre_slope_nats_per_doubling.iloc[0], -1.)
        self.assertAlmostEqual(slopes.post_slope_nats_per_doubling.iloc[0], -.2)

    def test_one_sided_support_is_not_a_saturation_comparison(self):
        rows = pd.DataFrame({"trajectory_id": ["A"]*4, "language": ["a"]*4,
            "ladder": ["A"]*4, "experts": [1]*4, "language_count": [200]*4,
            "effective_exposure_passes": [1., 2., 4., 8.], "adjusted_loss": [2., 1., .8, .6]})
        support, slopes = support_and_slopes(rows)
        self.assertFalse(support.eligible.iloc[0])
        self.assertTrue(slopes.empty)
