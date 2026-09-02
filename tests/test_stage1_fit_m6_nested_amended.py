from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from multilingual_megatron.experiments.thesis.stage1_fit.execution import (
    write_json_once,
)
from multilingual_megatron.experiments.thesis.stage1_fit import m6_nested as nested
from multilingual_megatron.experiments.thesis.stage1_fit import (
    m6_nested_amended as amended,
)
from multilingual_megatron.experiments.thesis.stage1_fit import (
    m6_nested_amendment as amendment,
)
from multilingual_megatron.experiments.thesis.stage1_fit.m6_nested_workflow import (
    amended_planning,
    amended_reporting,
)


def _write(path: Path, payload: dict) -> None:
    if not write_json_once(path, payload):
        raise AssertionError(f"test artifact already exists: {path}")


class Stage1M6NestedAmendedTest(unittest.TestCase):
    def test_acceptance_recomputes_all_three_tasks_and_preserves_failed_audit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            index_path = root / "index.json"
            plan_path = root / "plan.json"
            failed_path = root / "failed-audit.json"
            run_path = root / "run.json"
            acceptance_path = root / "acceptance.json"
            _write(index_path, {"index_sha256": "index"})
            _write(plan_path, {"plan_sha256": "p" * 64})

            failed_item = {
                "model": amendment.TARGET_MODEL,
                "cell": amendment.TARGET_CELL,
                "status": "failed",
                "direct_equivalence": {"resolved": True},
                "rejected_boundary_contacts": [],
                "minimum_alpha": 0.1,
                "minimum_beta": 0.2,
                "bound_scaled_shared_prediction_jacobian": {"full_rank": True},
            }
            failed = amendment._seal({
                "schema_version": nested.AUDIT_SCHEMA,
                "status": "failed",
                "base_index_sha256": "index",
                "items": [failed_item],
            }, "audit_sha256")
            _write(failed_path, failed)

            starts = [{"start_index": index, "start_id": f"basin:{index}",
                "kind": "basin", "values": [0.1]} for index in range(3)]
            plan = {
                "output_root": str(root), "plan_sha256": "p" * 64,
                "consumer_source": amended._source_binding(),
                "base_index": amendment._binding(index_path,
                    embedded_field="index_sha256"),
                "failed_audit": amendment._binding(failed_path,
                    embedded_field="audit_sha256"),
                "base_manifest": {"path": str(root / "base-manifest.json"),
                    "file_sha256": "base-manifest", "manifest_sha256": "base-manifest"},
                "basin_manifest": {"path": str(root / "basin-manifest.json"),
                    "file_sha256": "basin-manifest", "manifest_sha256": "basin-manifest"},
                "base_result": {"path": str(root / "base-result.json"),
                    "file_sha256": "base-result", "result_sha256": "base-result"},
                "starts": starts,
                "numerical_provenance": {"source_sha256": "source"},
                "submission_script": {"path": str(root / "submit.sbatch"),
                    "file_sha256": "script"},
                "strict_settings": {"ftol": amendment.STRICT_FTOL,
                    "gtol": amendment.STRICT_GTOL,
                    "maximum_iterations": amendment.STRICT_MAX_ITERATIONS},
                "equivalence_thresholds": {
                    "relative_objective": amendment.OBJECTIVE_RELATIVE_TOLERANCE,
                    "maximum_absolute_prediction":
                        amendment.PREDICTION_ABSOLUTE_TOLERANCE},
                "diagnostic_disclosure": amendment.DIAGNOSTIC_DISCLOSURE,
            }
            plan_binding = amendment._binding(plan_path, embedded_field="plan_sha256")
            claims = []
            task_bindings = []
            tasks = []
            for index, start in enumerate(starts):
                claim_path = amendment._claim_path(plan, index)
                task_path = amendment._task_path(plan, index)
                _write(claim_path, {"claim_sha256": f"claim-{index}"})
                _write(task_path, {"task_sha256": f"task-{index}"})
                claims.append(amendment._binding(claim_path,
                    embedded_field="claim_sha256"))
                task_bindings.append(amendment._binding(task_path,
                    embedded_field="task_sha256"))
                tasks.append({"record": {"success": True, "objective": 1.0,
                    "start_index": index, "start_id": start["start_id"]},
                    "scheduler_environment": {"SLURM_ARRAY_JOB_ID": "42"}})
            checks = [{"task_index": index, "start_id": start["start_id"],
                "success": True, "relative_objective_difference": 0.0,
                "maximum_absolute_prediction_difference": 0.0, "resolved": True}
                for index, start in enumerate(starts)]
            run = amendment._seal({
                "schema_version": amendment.RUN_SCHEMA,
                "protocol": amendment.PROTOCOL,
                "status": "complete",
                "plan": plan_binding,
                "one_shot_claims": claims,
                "slurm_array_job_id": "42",
                "tasks": task_bindings,
                "checks_against_unchanged_retained_fit": checks,
                "retained_result": plan["base_result"],
                "retained_result_unchanged": True,
                "numerical_provenance": plan["numerical_provenance"],
                "submission_script": plan["submission_script"],
                "strict_settings": plan["strict_settings"],
                "equivalence_thresholds": plan["equivalence_thresholds"],
                "outer_scores_accessed": False,
                "diagnostic_disclosure": plan["diagnostic_disclosure"],
                "claim_boundary": amendment.CLAIM_BOUNDARY,
            }, "run_sha256")
            _write(run_path, run)
            non_basin = {
                "direct_equivalence": failed_item["direct_equivalence"],
                "rejected_boundary_contacts": [], "minimum_alpha": 0.1,
                "minimum_beta": 0.2,
                "bound_scaled_shared_prediction_jacobian": {"full_rank": True},
            }
            acceptance = amendment._seal({
                "schema_version": amendment.ACCEPTANCE_SCHEMA,
                "protocol": amendment.PROTOCOL,
                "status": amended.DISPOSITION,
                "plan": plan_binding,
                "run": amendment._binding(run_path, embedded_field="run_sha256"),
                "one_shot_claims": claims,
                "slurm_array_job_id": "42",
                "base_index": plan["base_index"],
                "original_failed_audit": plan["failed_audit"],
                "target": {"model": amendment.TARGET_MODEL,
                    "cell": amendment.TARGET_CELL},
                "strict_checks": checks,
                "original_non_basin_evidence": non_basin,
                "retained_result": plan["base_result"],
                "retained_result_unchanged": True,
                "numerical_provenance": plan["numerical_provenance"],
                "submission_script": plan["submission_script"],
                "strict_settings": plan["strict_settings"],
                "equivalence_thresholds": plan["equivalence_thresholds"],
                "outer_scores_accessed": False,
                "one_shot_complete": True,
                "diagnostic_disclosure": plan["diagnostic_disclosure"],
                "claim_boundary": amendment.CLAIM_BOUNDARY,
            }, "acceptance_sha256")
            _write(acceptance_path, acceptance)

            index = {"index_sha256": "index"}
            base_result = {"selected": {"objective": 1.0}}
            with patch.object(amended_reporting.amendment, "_load_plan", return_value=plan), \
                    patch.object(amended_reporting.nested_state, "_index", return_value=index), \
                    patch.object(amended_reporting.nested_state, "_current_result",
                        return_value=(base_result, {})), \
                    patch.object(amended_reporting, "load_manifest", return_value={}), \
                    patch.object(amended_reporting, "load_problem",
                        return_value=SimpleNamespace(language_ids=("eng_Latn",))), \
                    patch.object(amended_reporting.amendment_execution,
                        "_validated_task", side_effect=tasks), \
                    patch.object(amended_reporting, "_record_prediction",
                        return_value=np.asarray([0.0])):
                observed = amended.validate_acceptance(acceptance_path,
                    expected_index=index, expected_failed_audit=failed_path)
            self.assertEqual(observed["status"], amended.DISPOSITION)
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(observed["strict_checks"], checks)

    def test_outer_manifest_binding_discloses_amendment_without_score_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report_path = root / "report.json"
            failed_path = root / "failed.json"
            acceptance_path = root / "acceptance.json"
            _write(report_path, {"report_sha256": "report"})
            _write(failed_path, {"audit_sha256": "audit"})
            _write(acceptance_path, {"acceptance_sha256": "acceptance"})
            report = {
                "original_failed_numerical_audit": amendment._binding(failed_path,
                    embedded_field="audit_sha256"),
                "numerical_amendment_acceptance": amendment._binding(acceptance_path,
                    embedded_field="acceptance_sha256"),
            }
            bound = amended._bind_outer_amendment(
                {"manifest_sha256": "old", "tasks": []},
                report_path=report_path, report=report)
        disclosure = bound["m6_nested_numerical_amendment"]
        self.assertEqual(disclosure["validation_disposition"], amended.DISPOSITION)
        self.assertIs(disclosure["outer_scores_entered_inner_selection"], False)
        self.assertEqual(disclosure["original_failed_numerical_audit"],
            report["original_failed_numerical_audit"])

    def test_outer_planner_preserves_four_by_216_workload_and_cross_links(self) -> None:
        selected = {ladder: {"selection": {"selected_model": "M6"}}
            for ladder in nested.LADDERS}
        inner = {
            "outer_ladders": selected,
            "confirmation_receipt": {"path": "/receipt",
                "receipt_sha256": "receipt"},
            "anchor_index": {"index_sha256": "anchors"},
            "original_failed_numerical_audit": {"audit_sha256": "failed"},
            "numerical_amendment_acceptance": {"acceptance_sha256": "accepted"},
        }
        profile = {
            "output_root": "/output", "chunk_size": 2, "blas_threads": 1,
            "partition": "cpu", "account": "study", "reservation": None,
            "memory": "4G", "time_limit": "01:00:00", "array_concurrency": 64,
        }
        anchors = {"index_sha256": "anchors", "stage": "anchors",
            "confirmation_receipt": {"path": "/receipt", "receipt_sha256": "receipt"},
            "manifests": {"M2-KN": {f"outer_{ladder}": "/anchor-manifest"
                for ladder in nested.LADDERS}}}
        receipt = {"profile": {"path": "/profile", "file_sha256": "profile"},
            "component_snapshot": {"path": "/snapshot"},
            "source_input_sha256": "input"}
        bundle = {"comparator_path": "/comparator", "objective": "ols",
            "delta": None, "membership": {"membership_sha256": "membership"},
            "m2_reference_objective": 1.0,
            "comparator_result_path": Path("/comparator-result"),
            "scale_result_path": Path("/scale-result")}
        manifest_counter = {"value": 0}

        def build(**_kwargs):
            manifest_counter["value"] += 1
            return {"manifest_sha256": f"manifest-{manifest_counter['value']}",
                "tasks": [{} for _ in range(108)]}

        with patch.object(amended_planning.nested_contracts,
                "load_profile", return_value=profile), \
                patch.object(amended_planning.nested_state, "_index", return_value=anchors), \
                patch.object(amended_planning, "_inner_report", return_value=inner), \
                patch.object(amended_planning.nested_contracts,
                    "_confirmation_receipt", return_value=receipt), \
                patch.object(amended_planning.nested_contracts,
                    "_historical_bundle", return_value=bundle), \
                patch.object(amended_planning.nested_state, "_anchor_result", return_value={}), \
                patch.object(amended_planning, "composition_starts",
                    return_value=[SimpleNamespace() for _ in range(216)]), \
                patch.object(amended_planning, "build_manifest", side_effect=build), \
                patch.object(amended_planning, "load_manifest", return_value={}), \
                patch.object(amended_planning, "result_path", return_value=Path("/anchor-result")), \
                patch.object(amended_planning.nested_contracts,
                    "_bind_campaign", side_effect=lambda value, **_: value), \
                patch.object(amended_planning, "_bind_outer_amendment",
                    side_effect=lambda value, **_: value), \
                patch.object(amended_planning, "write_manifest", return_value=Path("/manifest")), \
                patch.object(amended_planning, "_file_binding",
                    return_value={"path": "/bound", "file_sha256": "file",
                        "index_sha256": "anchors"}), \
                patch.object(amended_planning.nested_state,
                    "_write_index", return_value=Path("/outer-index")) as writer:
            result = amended.plan_outer(Path("/profile"), Path("/anchors"),
                Path("/inner-report"))
        self.assertEqual((len(result["manifests"]["M6"]), result["starts"],
            result["tasks"]), (4, 864, 432))
        self.assertEqual(result["selected_models"],
            {ladder: "M6" for ladder in nested.LADDERS})
        index_payload = writer.call_args.args[2]
        self.assertEqual(index_payload["validation_disposition"], amended.DISPOSITION)
        self.assertEqual(index_payload["numerical_amendment_acceptance"],
            inner["numerical_amendment_acceptance"])

    def test_final_disclosure_keeps_internal_sensitivity_claim_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            final_path = root / "final.json"
            final = amendment._seal({
                "schema_version": nested.FINAL_REPORT_SCHEMA,
                "status": "complete", "outer_index_sha256": "outer",
                "decision": "advance_to_prospective_confirmation",
                "inner_selection_counts": {"M6": 3, "M2": 1},
                "paired_comparison": {"m2_rmse": 0.10,
                    "nested_selected_procedure_rmse": 0.09},
                "outer_k200_common_comparison": {"m2_rmse": 0.11,
                    "nested_selected_procedure_rmse": 0.10},
                "exact_membership_m1_k200": {"m1_rmse": 0.12,
                    "fixed_m6_rmse": 0.10,
                    "difference_fixed_m6_minus_m1": -0.02,
                    "supports_outer_k200_below_m1": True,
                    "difference_percentiles_2_5_10_50_90_97_5":
                        [-0.03, -0.025, -0.02, -0.01, -0.005]},
            }, "report_sha256")
            _write(final_path, final)
            outer = {"index_sha256": "outer", "stage": "outer",
                "validation_disposition": amended.DISPOSITION,
                "inner_report": {"report_sha256": "inner"},
                "profile": {"path": "/profile"}, "output_root": str(root)}
            inner = {"report_sha256": "inner",
                "original_failed_numerical_audit": {"audit_sha256": "failed"},
                "numerical_amendment_acceptance": {"acceptance_sha256": "accepted"}}
            with patch.object(amended_reporting.nested_state,
                    "_index", return_value=outer), \
                    patch.object(amended_reporting.nested_contracts,
                        "load_profile", return_value={}), \
                    patch.object(amended_reporting, "_inner_report", return_value=inner), \
                    patch.object(amended_reporting, "_file_binding",
                        return_value={"path": "/bound", "file_sha256": "file",
                            "report_sha256": "report"}):
                disclosure = amended.build_final_disclosure(final_path,
                    Path("/outer"), Path("/inner"))
            self.assertEqual(disclosure["decision"], final["decision"])
            self.assertIn("not prospective confirmation", disclosure["claim_boundary"])
            self.assertIn("M2 remains authoritative", disclosure["claim_boundary"])
            self.assertTrue(Path(disclosure["path"]).is_file())


if __name__ == "__main__":
    unittest.main()
