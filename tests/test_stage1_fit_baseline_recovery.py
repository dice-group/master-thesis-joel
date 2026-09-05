from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from multilingual_megatron.experiments.thesis.stage1_fit.baseline_refit_workflow import recovery_audit as a
from multilingual_megatron.experiments.thesis.stage1_fit.execution import write_json_once


class BaselineRecoveryAuditTest(unittest.TestCase):
    def target(self):
        manifest = {"manifest_sha256": "grid", "fit": {
            "model": "J0", "fold_id": "largest_N_act", "objective": "huber",
            "delta": .1, "bounds": [], "bound_version": 0},
            "input": {"source": "fixed"}, "membership": {"train": "fixed"},
            "review_only": False, "selection_report": None}
        attempts = [{"start_id": f"grid:{i}", "success": True,
                     "objective": float(i + 1), "coordinates": [float(i)]} for i in range(3)]
        result = {"result_sha256": "result", "selected": {"boundary_contacts": []}, "attempts": attempts}
        audit = {"status": "failed", "reason": "best basin unresolved",
                 "manifest_sha256": "grid", "result_sha256": "result"}
        basin = copy.deepcopy(manifest)
        basin["fit"]["explicit_starts"] = [
            {"start_id": v["start_id"], "values": v["coordinates"], "kind": "basin"} for v in attempts]
        return manifest, result, audit, basin

    def test_accepts_only_exact_original_three_starts(self):
        values = self.target()
        self.assertEqual(len(a.validate_target(*values)), 3)
        values[-1]["fit"]["explicit_starts"][1]["values"] = [99.]
        with self.assertRaisesRegex(a.BaselineRefitError, "exact original three"):
            a.validate_target(*values)

    def test_other_models_and_failure_reasons_are_rejected(self):
        values = self.target()
        values[0]["fit"]["model"] = "M2"
        with self.assertRaisesRegex(a.BaselineRefitError, "limited to J0"):
            a.validate_target(*values)
        values = self.target()
        values[2]["reason"] = "nested warm start disagrees"
        with self.assertRaisesRegex(a.BaselineRefitError, "original failed basin"):
            a.validate_target(*values)

    def test_changed_membership_and_boundary_cannot_be_amended(self):
        values = self.target()
        values[3]["membership"] = {"train": "other"}
        with self.assertRaisesRegex(a.BaselineRefitError, "membership"):
            a.validate_target(*values)
        values = self.target()
        values[1]["selected"]["boundary_contacts"] = ["upper"]
        with self.assertRaisesRegex(a.BaselineRefitError, "boundary failure"):
            a.validate_target(*values)

    def test_tolerances_are_not_relaxed(self):
        retained = {"objective": 1.0}
        candidate = {"objective": 1.0, "success": True, "boundary_contacts": []}
        with patch.object(a.campaign, "_record_prediction", side_effect=[np.array([0.]), np.array([5.7e-4])]):
            self.assertFalse(a.check_record(retained, candidate, {})["resolved"])
        with patch.object(a.campaign, "_record_prediction", side_effect=[np.array([0.]), np.array([1e-5])]):
            self.assertTrue(a.check_record(retained, candidate, {})["resolved"])

    def test_failed_optimizer_cannot_pass_equivalence(self):
        self.assertFalse(a.check_record({}, {"success": False}, {})["resolved"])

    def test_source_binding_detects_modified_artifact(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.json"
            write_json_once(path, a.seal({"value": 1}, "test_sha256"))
            value = a.binding(path, "test_sha256")
            self.assertEqual(a.bound(value, "test_sha256")[1]["value"], 1)
            value["file_sha256"] = "0" * 64
            with self.assertRaisesRegex(a.BaselineRefitError, "input changed"):
                a.bound(value, "test_sha256")


if __name__ == "__main__":
    unittest.main()
