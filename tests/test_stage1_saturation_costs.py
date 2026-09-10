from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from multilingual_megatron.experiments.thesis.stage1_saturation.costs import (
    BRANCH, ENDPOINT, PREFIX, Curve, frontier, validate_accounting, verify_source_seals,
)


class SupportedCostsTest(unittest.TestCase):
    def curve(self, name="A/E1", loss=(3., 2., 1.), cost=(1., 2., 4.)):
        return Curve(name, 1e8, 2e8, np.array([1., 2., 4.]), np.array(cost), ("a",), np.array(loss)[:, None])

    def test_no_extrapolation_but_measured_endpoint_can_underspend(self):
        curve = self.curve()
        for method in ("linear_log", "pchip_log"):
            with self.assertRaisesRegex(ValueError, "outside measured"):
                curve.losses_at(5., method)
            self.assertIsNone(curve.best_under(.5, "productive_gpu_hours", method))
            result = curve.best_under(5., "productive_gpu_hours", method)
            self.assertEqual(result["loss"], 1.)
            self.assertEqual(result["tokens"], 4.)
            self.assertEqual(result["used_budget"], 4.)
            self.assertTrue(result["unknown_continuation"])
            self.assertTrue(result["terminal_endpoint_selected"])

    def test_cost_queries_cannot_extrapolate(self):
        with self.assertRaisesRegex(ValueError, "outside measured"):
            self.curve().cost_at(5., "productive_gpu_hours")

    def test_near_ties_do_not_establish_unique_winner(self):
        curves = [self.curve(), self.curve("A/E4", (3.009, 2.009, 1.009))]
        result, _ = frontier(curves, 4., "productive_gpu_hours", "linear_log")
        self.assertEqual(result["chosen"], "A/E1")
        self.assertEqual(result["near_tie_count"], 2)
        self.assertFalse(result["resolved_over_tolerance"])
        self.assertTrue(result["all_recipes_inside_measured_cost_support"])

    def test_nonmonotone_loss_can_prefer_an_earlier_measured_schedule(self):
        curve = self.curve(loss=(3., 1., 2.))
        for method in ("linear_log", "pchip_log"):
            result = curve.best_under(4., "productive_gpu_hours", method)
            self.assertAlmostEqual(result["loss"], 1.)
            self.assertAlmostEqual(result["tokens"], 2.)
            self.assertFalse(result["terminal_endpoint_selected"])

    def test_pchip_averages_language_curves_not_language_inputs(self):
        losses = np.array([[0., 2.], [1., 1.], [1., 0.]])
        curve = Curve("A/E1", 1e8, 2e8, np.array([1., 2., 4.]), np.array([1., 2., 4.]), ("a", "b"), losses)
        self.assertEqual(curve.losses_at([1., 4.], "pchip_log").shape, (2, 2))
        np.testing.assert_allclose(curve.losses_at([1., 2., 4.], "pchip_log"), losses, atol=1e-14)
        self.assertAlmostEqual(float(curve.losses_at(np.sqrt(2.), "pchip_log").mean()), 1.09375)

    def test_repricing_compares_identical_cost_not_equal_axis_numbers(self):
        a = self.curve("A/E1", (3., 2., 1.), (1., 2., 4.))
        b = self.curve("A/E4", (2.8, 1.8, .8), (4., 8., 16.))
        f, _ = frontier([a, b], float(b.cost_at(1., "logical_eflops")), "logical_eflops", "linear_log")
        self.assertEqual(f["chosen"], "A/E4")
        g, _ = frontier([a, b], f["chosen_productive_gpu_hours"], "productive_gpu_hours", "linear_log")
        self.assertEqual(g["chosen"], "A/E1")
        self.assertTrue(g["all_recipes_inside_measured_cost_support"])
        self.assertAlmostEqual(f["best_loss"] - g["best_loss"], 1.8)
        self.assertLessEqual(g["best_loss"], f["best_loss"] + 1e-12)

    def accounting_frames(self):
        rows = []
        for job, role, hours in (("trunk", "trunk", 10.), ("b1", "branch", 1.), ("b2", "branch", 2.)):
            rows.append(dict(training_job_id=job, physical_compute_unit_id=job, physical_deduplication_key=job,
                             trajectory_id="t", job_role=role, estimated_productive_gpu_hours=hours,
                             allocated_gpu_hours_including_retries=hours, board_energy_estimate_kwh=hours / 2,
                             physical_aggregation_allowed=True, resource="h100", configured_gpu_count=1))
        attribution = pd.DataFrame([{"readout_id": "r1", "trajectory_id": "t", "parent_trunk_training_job_id": "trunk",
                                     "branch_training_job_id": "b1", PREFIX: 5., BRANCH: 1., ENDPOINT: 6., "physical_aggregation_allowed": False},
                                    {"readout_id": "r2", "trajectory_id": "t", "parent_trunk_training_job_id": "trunk",
                                     "branch_training_job_id": "b2", PREFIX: 10., BRANCH: 2., ENDPOINT: 12., "physical_aggregation_allowed": False}])
        return attribution, pd.DataFrame(rows)

    def test_shared_prefixes_never_enter_physical_sum(self):
        attribution, jobs = self.accounting_frames()
        result = validate_accounting(attribution, jobs)
        self.assertEqual(result["physical_totals"]["estimated_productive_gpu_hours"], 13.)
        self.assertNotEqual(result["physical_totals"]["estimated_productive_gpu_hours"], attribution[ENDPOINT].sum())

    def test_duplicate_physical_jobs_and_additive_endpoint_flags_rejected(self):
        attribution, jobs = self.accounting_frames()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_accounting(attribution, pd.concat([jobs, jobs.iloc[:1]]))
        attribution.loc[0, "physical_aggregation_allowed"] = True
        with self.assertRaisesRegex(ValueError, "nonadditive"):
            validate_accounting(attribution, jobs)

    def test_existing_manifest_seals_reject_changed_inputs_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = {name: Path(directory) / name for name in ("release", "supp")}
            table = paths["release"] / "tables/attribution.parquet"
            fit = paths["supp"] / "evidence/fit_rows.parquet"
            table.parent.mkdir(parents=True)
            fit.parent.mkdir(parents=True)
            table.write_bytes(b"sealed attribution")
            fit.write_bytes(b"sealed fit rows")
            release = {"release_name": "stage1_abcd_jointmoe_x1_v1", "table_inventory": {
                "attribution": {"path": "tables/attribution.parquet",
                                "sha256": hashlib.sha256(table.read_bytes()).hexdigest()}}}
            canonical = json.dumps(release, allow_nan=False, ensure_ascii=False,
                                   separators=(",", ":"), sort_keys=True).encode("utf-8")
            release["manifest_integrity_sha256"] = hashlib.sha256(canonical).hexdigest()
            release_path = paths["release"] / "release_manifest.json"
            release_path.write_text(json.dumps(release))
            supplement = {"files": {"evidence/fit_rows.parquet": hashlib.sha256(fit.read_bytes()).hexdigest()}}
            (paths["supp"] / "manifest.json").write_text(json.dumps(supplement))
            self.assertEqual(verify_source_seals(paths, [table], [fit])["status"], "passed")
            table.write_bytes(b"changed attribution")
            with self.assertRaisesRegex(ValueError, "Primary table differs"):
                verify_source_seals(paths, [table], [fit])
            table.write_bytes(b"sealed attribution")
            fit.write_bytes(b"changed fit rows")
            with self.assertRaisesRegex(ValueError, "Supplement input differs"):
                verify_source_seals(paths, [table], [fit])
            fit.write_bytes(b"sealed fit rows")
            release["unsealed_addition"] = True
            release_path.write_text(json.dumps(release))
            with self.assertRaisesRegex(ValueError, "manifest integrity mismatch"):
                verify_source_seals(paths, [table], [fit])


if __name__ == "__main__":
    unittest.main()
