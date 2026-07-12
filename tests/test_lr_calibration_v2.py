from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


from multilingual_megatron.experiments.thesis.lr_calibration_v2 import (  # noqa: E402
    CALIBRATION_TOKENS,
    MULTIPLIERS,
    PRIMARY_METRIC,
    calibration_manifest,
    calibration_runs,
    joint_moe_base_lr,
    select_multiplier,
    validate_held_out_gate,
    verify_selection_hash,
)


class LRCalibrationV2Test(unittest.TestCase):
    def test_joint_rule_decreases_with_model_and_expert_count(self) -> None:
        a_e1 = joint_moe_base_lr(n_nonembed=27_262_976, experts=1)
        a_e16 = joint_moe_base_lr(n_nonembed=27_262_976, experts=16)
        b_e1 = joint_moe_base_lr(n_nonembed=92_012_544, experts=1)
        self.assertGreater(a_e1, a_e16)
        self.assertGreater(a_e1, b_e1)
        self.assertAlmostEqual(a_e1, 0.004177499066856098)

    def test_manifest_has_24_runs_and_frozen_budgets_roles(self) -> None:
        runs = calibration_runs()
        manifest = calibration_manifest()
        self.assertEqual(len(runs), 24)
        self.assertEqual(len({run.run_id for run in runs}), 24)
        self.assertEqual({run.token_budget for run in runs if run.ladder == "A"}, {CALIBRATION_TOKENS["A"]})
        self.assertEqual({run.token_budget for run in runs if run.ladder == "B"}, {CALIBRATION_TOKENS["B"]})
        self.assertEqual(sum(run.role == "tuning" for run in runs), 12)
        self.assertEqual(sum(run.role == "held_out_validation" for run in runs), 12)
        self.assertEqual(len(manifest["runs"]), 24)

    def _observations(self, best_multiplier: float) -> list[dict[str, float | int | str]]:
        rows: list[dict[str, float | int | str]] = []
        for run in calibration_runs():
            penalty = abs(math.log2(run.multiplier / best_multiplier))
            rows.append(
                {
                    "ladder": run.ladder,
                    "experts": run.experts,
                    "multiplier": run.multiplier,
                    PRIMARY_METRIC: 2.0 + 0.1 * penalty,
                }
            )
        return rows

    def test_interior_winner_locks_one_global_multiplier(self) -> None:
        selection = select_multiplier(observations=self._observations(1.0))
        self.assertEqual(selection["selected_multiplier"], 1.0)
        self.assertEqual(selection["selection_status"], "locked")
        self.assertFalse(selection["winner_on_boundary"])
        self.assertTrue(verify_selection_hash(selection))

    def test_boundary_winner_requires_outward_half_log2_step(self) -> None:
        selection = select_multiplier(observations=self._observations(MULTIPLIERS[-1]))
        self.assertEqual(selection["selected_multiplier"], MULTIPLIERS[-1])
        self.assertEqual(selection["selection_status"], "expand_boundary")
        self.assertAlmostEqual(selection["required_outward_multiplier"], 2.0)

    def test_final_boundary_winner_locks_after_one_predeclared_extension(self) -> None:
        candidates = (*MULTIPLIERS, 2.0)
        selection = select_multiplier(
            observations=self._observations_for_candidates(candidates, 2.0),
            multipliers=candidates,
            lock_boundary_after_extension=True,
        )
        self.assertEqual(selection["selected_multiplier"], 2.0)
        self.assertEqual(selection["selection_status"], "locked_after_one_extension")
        self.assertTrue(selection["boundary_locked_after_predeclared_single_extension"])
        self.assertIsNone(selection["required_outward_multiplier"])
        self.assertTrue(verify_selection_hash(selection))

    def test_missing_tuning_cell_fails_closed(self) -> None:
        observations = self._observations(1.0)
        observations = [
            row
            for row in observations
            if not (row["ladder"] == "A" and row["experts"] == 1 and row["multiplier"] == 1.0)
        ]
        with self.assertRaisesRegex(ValueError, "missing tuning observations"):
            select_multiplier(observations=observations)

    @staticmethod
    def _observations_for_candidates(
        candidates: tuple[float, ...], best_multiplier: float
    ) -> list[dict[str, float | int | str]]:
        rows: list[dict[str, float | int | str]] = []
        for run in calibration_runs(candidates):
            penalty = abs(math.log2(run.multiplier / best_multiplier))
            rows.append(
                {
                    "ladder": run.ladder,
                    "experts": run.experts,
                    "multiplier": run.multiplier,
                    PRIMARY_METRIC: 2.0 + 0.1 * penalty,
                }
            )
        return rows

    def test_heldout_gate_accepts_isolated_preferences(self) -> None:
        observations = self._observations(1.0)
        for row in observations:
            if row["experts"] in {4, 32}:
                row[PRIMARY_METRIC] = 2.0 + abs(math.log2(float(row["multiplier"]))) * 0.1
        # One cell alone prefers the upper candidate; this is reported but is
        # not a systematic N/E failure.
        for row in observations:
            if row["ladder"] == "A" and row["experts"] == 4:
                row[PRIMARY_METRIC] = 2.0 + abs(
                    math.log2(float(row["multiplier"]) / MULTIPLIERS[-1])
                ) * 0.1
        selection = select_multiplier(observations=observations)
        gate = validate_held_out_gate(observations=observations, selection=selection)
        self.assertEqual(gate["status"], "ready")

    def test_heldout_gate_blocks_systematic_expert_direction_failure(self) -> None:
        observations = self._observations(1.0)
        for row in observations:
            if row["experts"] == 4:
                preferred = MULTIPLIERS[0]
            elif row["experts"] == 32:
                preferred = MULTIPLIERS[-1]
            else:
                continue
            row[PRIMARY_METRIC] = 2.0 + abs(
                math.log2(float(row["multiplier"]) / preferred)
            ) * 0.1
        selection = select_multiplier(observations=observations)
        gate = validate_held_out_gate(observations=observations, selection=selection)
        self.assertEqual(gate["status"], "blocked")
        self.assertTrue(
            any("expert exponent failure" in reason for reason in gate["systematic_failure_reasons"])
        )


if __name__ == "__main__":
    unittest.main()
