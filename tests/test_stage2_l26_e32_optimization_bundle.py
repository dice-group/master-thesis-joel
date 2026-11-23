from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = REPO_ROOT / "configs/stage2/l26_e32"
ARCHITECTURE = BUNDLE_ROOT / "architecture_stage1_l26_e32_v1.json"
RUNTIME = BUNDLE_ROOT / "runtime_otus_h100_v1.json"
OPTIMIZATION_BASE = BUNDLE_ROOT / "optimization_base_v1.json"
WINNER = BUNDLE_ROOT / "winner_pp4_ep2_mbs8_v1.json"
PRODUCTION = BUNDLE_ROOT / "production_merlin_phase2_v1.json"
HANDOFF = REPO_ROOT / "docs/records/stage2_l26_e32_optimization_handoff.md"

PRESERVED_SHA256 = {
    ARCHITECTURE: "43eabd40796ceb12f7d0ba08b3c7a5bde9948c209958bd58c409459496bd5c21",
    RUNTIME: "886cc9acd50c56e738eb07ab865392761dff9f145d4dc83184f11401b82107e1",
    OPTIMIZATION_BASE: "71a1f7028f76c103a641d48b0ab7efd0ba058208217af6441621a07c6ed3ffd7",
    WINNER: "e4a10ea2202d7be7e4c6236f366232295c46a18509b366ac3cf3a8e278f895ea",
    # Commit 775b6ec intentionally removed the obsolete reservation_plan field.
    PRODUCTION: "9e5ce3166d1ee43a41eb69769dd13ecbaaf5ccc30b47abe9e808d629119cba4f",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class Stage2L26E32OptimizationBundleTests(unittest.TestCase):
    def test_bundle_files_exist(self) -> None:
        for path in PRESERVED_SHA256:
            self.assertTrue(path.is_file(), path)

    def test_preserved_records_are_hash_sealed(self) -> None:
        for path, expected in PRESERVED_SHA256.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected, path)

    def test_frozen_geometry_and_selected_system_match_authorities(self) -> None:
        architecture = read_json(ARCHITECTURE)["frozen_model"]
        winner = read_json(WINNER)
        system = winner["selected_system"]
        accepted = winner["accepted_unprofiled_late_window"]

        self.assertEqual(architecture["layers"], 26)
        self.assertEqual(architecture["hidden_size"], 1664)
        self.assertEqual(architecture["experts"], 32)
        self.assertEqual(architecture["active_parameters"], 1_148_878_848)
        self.assertEqual(system["global_batch_size"], 128)
        self.assertEqual(system["micro_batch_size"], 8)
        self.assertEqual(system["pipeline_model_parallel_layout"], "Et*6|t*7|t*7|t*6L")
        self.assertAlmostEqual(accepted["aggregate_tokens_per_second"], 204_920.0703537229)
        self.assertAlmostEqual(accepted["logical_6n_mfu_pct"], 17.844492245583435)
        self.assertEqual(accepted["late_window_spread_pct"], 0.634555876170218)

    def test_runtime_guardrail_and_nonpromotion_boundary_are_preserved(self) -> None:
        runtime = read_json(RUNTIME)
        optimization = read_json(OPTIMIZATION_BASE)
        winner = read_json(WINNER)

        self.assertEqual(runtime["hardware"]["world_size"], 8)
        self.assertFalse(runtime["module_runtime"]["portable"])
        self.assertIn("--export=NIL", runtime["operational_guardrails"][0])
        self.assertEqual(optimization["promotion_policy"]["minimum_improvement_pct"], 2.0)
        self.assertEqual(winner["evidence_boundary"]["not_promoted_single_observation"], "batch_p2p_sync=false")
        self.assertIn("1.36%", winner["evidence_boundary"]["not_promoted_reason"])

    def test_production_handoff_is_fail_closed_and_law_aligned(self) -> None:
        production = read_json(PRODUCTION)

        self.assertEqual(production["state"], "materialized_prelaunch_pending_calibration_and_confirmation")
        self.assertEqual(production["law_endpoint"]["executable_final_tokens"], 68_682_776_576)
        self.assertEqual(production["law_endpoint"]["final_expected_step"], 269_634)
        self.assertTrue(production["launch_policy"]["no_pre_submission_of_trunk_or_cooldown"])
        self.assertTrue(production["launch_policy"]["manual_explicit_authorization_required"])
        self.assertTrue(any("500-H100-hour" in gate for gate in production["required_gates"]))

    @unittest.skipUnless(HANDOFF.is_file(), "development record kept outside the public repository")
    def test_handoff_preserves_headline_and_lessons(self) -> None:
        handoff = HANDOFF.read_text(encoding="utf-8")

        self.assertIn("204,920.07 aggregate tokens/s", handoff)
        self.assertIn("17.8445% logical 6N MFU", handoff)
        self.assertIn("18.0877% MFU", handoff)
        self.assertIn("--export=NIL", handoff)
        self.assertIn("68,682,776,576 executable tokens", handoff)


if __name__ == "__main__":
    unittest.main()
