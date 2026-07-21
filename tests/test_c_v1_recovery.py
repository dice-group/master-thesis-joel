from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from multilingual_megatron.experiments.thesis import c_v1_workflow
from multilingual_megatron.experiments.thesis.c_v1_recovery import (
    CANARY_BRANCH_IDS,
    _preflight_terminal_states,
    _selected_jobs,
    _submission_plan,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class CV1RecoveryTest(unittest.TestCase):
    def test_recovery_selects_only_the_56_retained_k200_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = c_v1_workflow.build_manifest(
                spec_path=REPO_ROOT
                / "configs/scaling_law/multilingual_moe_c_v1/study_spec.json",
                runtime_path=REPO_ROOT
                / "configs/scaling_law/multilingual_moe_c_v1/workflow_runtime.json",
                output_root=Path(tmp) / "c_v1",
            )
        branches, evaluations = _selected_jobs(manifest)
        self.assertEqual(len(branches), 28)
        self.assertEqual(len(evaluations), 28)
        self.assertTrue(all("_k200_" in str(job["job_id"]) for job in branches))
        self.assertTrue(all("_k200_" in str(job["job_id"]) for job in evaluations))
        self.assertEqual(
            {int(job["arguments"]["experts"]) for job in branches},
            {1, 4, 16, 32},
        )

    def test_submission_plan_uses_three_architecture_covering_canaries(self) -> None:
        branches = [
            {"job_id": value}
            for value in (
                *CANARY_BRANCH_IDS,
                "prod_branch_c_e4_k200_d500000000",
            )
        ]
        evaluations = [{"job_id": "prod_eval_c_e1_k200_d500000000"}]
        plan = _submission_plan(branches, evaluations)
        self.assertEqual(plan["canary_branches"], list(CANARY_BRANCH_IDS))
        self.assertEqual(
            plan["gated_branches"], ["prod_branch_c_e4_k200_d500000000"]
        )
        self.assertEqual(plan["slurm_submit_slots"], 6)

    def test_submission_requires_reconciled_terminal_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            branches = [
                {
                    "job_id": "prod_branch_c_e1_k200_d500000000",
                    "outputs": [],
                }
            ]
            evaluations = [
                {
                    "job_id": "prod_eval_c_e1_k200_d500000000",
                    "outputs": [],
                }
            ]
            manifest = {"output_root": str(root)}
            state = {
                "jobs": {
                    branches[0]["job_id"]: {"state": "FAILED"},
                    evaluations[0]["job_id"]: {"state": "CANCELLED"},
                }
            }
            _preflight_terminal_states(manifest, state, branches, evaluations)
            state["jobs"][evaluations[0]["job_id"]]["state"] = "PENDING"
            with self.assertRaisesRegex(Exception, "must be CANCELLED"):
                _preflight_terminal_states(manifest, state, branches, evaluations)


if __name__ == "__main__":
    unittest.main()
