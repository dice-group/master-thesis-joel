"""Headline numbers of the multilingual MoE study reproduce from the tracked result packages."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from result_analysis.multilingual_moe.capacity_allocation import measured_crossover  # noqa: E402
from result_analysis.multilingual_moe.coverage_cost.matched_tokens import average_cost, matched_gaps  # noqa: E402
from result_analysis.multilingual_moe.data import endpoint_means, trained_losses  # noqa: E402
from result_analysis.multilingual_moe.loss_scaling import law_accuracy  # noqa: E402


class HeadlineNumbers(unittest.TestCase):
    def test_grid_size(self):
        self.assertEqual(len(trained_losses()), 26_300)
        self.assertEqual(len(endpoint_means()), 400)

    def test_law_accuracy_table(self):
        table = law_accuracy.score_table()
        ours = table.loc["RN12-stored-common-K"]
        self.assertEqual(ours[["largest_N_act", "E32", "K200_common_languages", "mean", "larger"]].round(5).tolist(),
                         [0.02921, 0.02576, 0.04461, 0.03319, 0.17298])
        self.assertAlmostEqual(100 * (1 - ours["mean"] / table.loc["JointMoE-Dt", "mean"]), 28.1, delta=.05)

    def test_experts_reduce_the_cost_of_adding_languages(self):
        cost = average_cost(matched_gaps(trained_losses(), 12, 200))
        self.assertAlmostEqual(100 * (1 - cost[32] / cost[1]), 83.0, delta=.05)

    def test_measured_allocation_crossover(self):
        crossover = {k: measured_crossover.crossover(*measured_crossover.pair(k)) for k in (12, 200)}
        self.assertAlmostEqual(crossover[12] / 1e18, 1.70, delta=.005)
        self.assertAlmostEqual(crossover[200] / crossover[12], 1.62, delta=.005)


if __name__ == "__main__":
    unittest.main()
