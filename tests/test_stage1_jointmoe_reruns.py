from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from multilingual_megatron.experiments.studies.ab_v2.common import Paths, _load_object
from multilingual_megatron.experiments.studies.ab_v2.gate_production_lr_evidence import (
    _run_production_lr_evidence_gate,
)
from multilingual_megatron.experiments.studies.stage1_training.ab_production import DEFAULT_RUNTIME as PRODUCTION_RUNTIME
from multilingual_megatron.experiments.studies.stage1_training.ab_production import DEFAULT_SPEC as PRODUCTION_SPEC
from multilingual_megatron.experiments.studies.stage1_training.ab_production import build_manifest as build_production_manifest
from multilingual_megatron.experiments.studies.stage1_training.ab_production import validate_manifest as validate_production_manifest
from multilingual_megatron.experiments.studies.stage1_training.lr_confirmation_a import DEFAULT_RUNTIME as CONFIRMATION_RUNTIME
from multilingual_megatron.experiments.studies.stage1_training.lr_confirmation_a import DEFAULT_SPEC as CONFIRMATION_SPEC
from multilingual_megatron.experiments.studies.stage1_training.lr_confirmation_a import build_manifest as build_confirmation_manifest
from multilingual_megatron.experiments.studies.stage1_training.lr_confirmation_a import validate_manifest as validate_confirmation_manifest


REPO_ROOT = Path(__file__).resolve().parents[1]


class Stage1JointMoeRerunContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory()
        root = Path(cls.tempdir.name)
        cls.production = build_production_manifest(
            spec_path=REPO_ROOT / PRODUCTION_SPEC,
            runtime_path=REPO_ROOT / PRODUCTION_RUNTIME,
            output_root=root / "production",
        )
        cls.confirmation = build_confirmation_manifest(
            spec_path=REPO_ROOT / CONFIRMATION_SPEC,
            runtime_path=REPO_ROOT / CONFIRMATION_RUNTIME,
            output_root=root / "confirmation",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def test_clean_production_cardinality_dependencies_and_retention(self) -> None:
        self.assertEqual(validate_production_manifest(self.production)["jobs"], 406)
        jobs = self.production["jobs"]
        self.assertFalse(any(row["action"] == "checkpoint_prune" for row in jobs))
        trunks = [row for row in jobs if row["job_id"].startswith("prod_trunk_")]
        self.assertEqual(len(trunks), 32)
        self.assertTrue(
            all(row["dependencies"] == ["production_lr_evidence_gate"] for row in trunks)
        )
        self.assertEqual(
            {row["arguments"]["lr_multiplier"] for row in trunks}, {1.0}
        )

    def test_production_lr_evidence_gate_is_hash_bound_and_disclosed(self) -> None:
        gate = next(
            row for row in self.production["jobs"]
            if row["job_id"] == "production_lr_evidence_gate"
        )
        paths = Paths(Path(self.production["output_root"]))
        _run_production_lr_evidence_gate(self.production, gate, paths)
        report = _load_object(paths.control / "production_lr_evidence_gate.json")
        self.assertEqual(report["status"], "authorized_with_disclosed_boundary")
        self.assertEqual(report["deferred_boundary_cell"], "B/E1/K1:x4")

    def test_a_confirmation_is_independent_exact_54_panel(self) -> None:
        self.assertEqual(validate_confirmation_manifest(self.confirmation)["jobs"], 183)
        jobs = self.confirmation["jobs"]
        self.assertFalse(any(row["action"] == "checkpoint_prune" for row in jobs))
        trunks = [row for row in jobs if row["job_id"].startswith("lrconfirm_trunk_a_")]
        branches = [row for row in jobs if row["job_id"].startswith("lrconfirm_branch_a_")]
        self.assertEqual((len(trunks), len(branches)), (54, 54))
        self.assertEqual(
            {row["arguments"]["lr_candidate_id"] for row in trunks},
            {"x025", "x050", "x100", "x200", "x400", "fixed2e4"},
        )
        self.assertEqual(
            {row["arguments"]["expected_endpoint"]["actual_end_tokens"] for row in branches},
            {2_000_158_720},
        )

    def test_a_jointmoe_x1_rates_match_frozen_values(self) -> None:
        expected = {
            1: 0.004177499066856098,
            16: 0.002088749533428049,
            32: 0.001756421995022516,
        }
        trunks = [
            row for row in self.confirmation["jobs"]
            if row["job_id"].startswith("lrconfirm_trunk_a_")
            and row["arguments"]["lr_candidate_id"] == "x100"
        ]
        for row in trunks:
            experts = int(row["arguments"]["experts"])
            self.assertTrue(
                math.isclose(row["arguments"]["peak_lr"], expected[experts], rel_tol=0.0, abs_tol=0.0)
            )


if __name__ == "__main__":
    unittest.main()
