from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from multilingual_megatron.experiments.thesis.stage1_fit.fit import (
    PRIMARY_MODELS,
    start_count,
)
from multilingual_megatron.experiments.thesis.stage1_fit.interaction import _seal
from multilingual_megatron.experiments.thesis.stage1_fit.m6_nested import (
    ALL_MEMBERSHIPS,
    ANCHOR_COUNT,
    CHUNK_SIZE,
    FIXED_LAMBDA,
    INNER_MEMBERSHIPS,
    M1_CHUNK_SIZE,
    METHOD_LABEL,
    MODEL,
    MODEL_ORDER,
    OUTER_MEMBERSHIPS,
    M6NestedError,
    _advance_gate,
    _fixed_m6_vs_m2,
    _historical_result,
    _historical_health,
    _historical_input_sha,
    _inner_report,
    _k200_common_metric,
    _screen_contract,
    parser,
)


def _screen_values(*, candidate: str = "M6@lambda=0.01", healthy: bool = True):
    screen = _seal({
        "schema_version": "stage1_m5_m6_screen_index/v1",
        "stage": "screen",
        "exploratory": True,
    }, "index_sha256")
    audit = _seal({
        "schema_version": "stage1_m5_m6_screen_audit/v1",
        "status": "complete",
        "screen_index_sha256": screen["index_sha256"],
        "items": [{"model": "M6", "lambda_key": "0.01", "fold": fold,
            "status": "healthy" if healthy else "failed"}
            for fold in ("largest_N_act", "E32", "K200_common_languages")],
    }, "audit_sha256")
    report = _seal({
        "schema_version": "stage1_m5_m6_screen_report/v1",
        "status": "complete",
        "screen_index_sha256": screen["index_sha256"],
        "audit_sha256": audit["audit_sha256"],
        "selected_candidate": candidate,
        "advance_nested_confirmation": True,
        "candidate_gates": {"M6@lambda=0.01": {"passes": True}},
    }, "report_sha256")
    return screen, audit, report


class Stage1M6NestedTest(unittest.TestCase):
    def test_method_and_fixed_candidate_are_locked_without_promoting_m6(self) -> None:
        self.assertEqual(PRIMARY_MODELS, ("M0", "M1", "M2"))
        self.assertEqual((MODEL, FIXED_LAMBDA, MODEL_ORDER),
            ("M6", 0.01, ("M2", "M6")))
        self.assertEqual(METHOD_LABEL,
            "post-selection, winner-only nested internal validation on the same 64 trajectories, "
            "with outer-ladder scores isolated from inner M2-versus-M6 selection")

    def test_memberships_and_workloads_are_exact(self) -> None:
        self.assertEqual((len(INNER_MEMBERSHIPS), len(OUTER_MEMBERSHIPS),
            len(ALL_MEMBERSHIPS)), (12, 4, 16))
        self.assertEqual(ANCHOR_COUNT, 8)
        self.assertEqual(CHUNK_SIZE, 2)
        self.assertEqual((16 * 24, 16 * 12), (384, 192))
        self.assertEqual((12 * 216, 12 * 108), (2592, 1296))
        self.assertEqual((4 * 216, 4 * 108), (864, 432))
        self.assertEqual((12 * 4, 12 * 3), (48, 36))

    def test_required_m1_is_full_grid_and_separable(self) -> None:
        self.assertEqual(start_count("M1"), 6561)
        self.assertEqual(M1_CHUNK_SIZE, 12)
        self.assertEqual(4 * start_count("M1"), 26244)
        self.assertEqual(4 * ((start_count("M1") + M1_CHUNK_SIZE - 1) // M1_CHUNK_SIZE),
            2188)

    def test_advance_gate_requires_every_observed_and_paired_p90_gate(self) -> None:
        def m2_comparison(*, difference: float = -0.01, p90: float = -0.001):
            return {"difference_procedure_minus_m2": difference,
                "difference_percentiles_2_5_10_50_90_97_5":
                    [-0.02, -0.015, -0.008, p90, 0.001]}

        def m1_comparison(*, difference: float = -0.01, p90: float = -0.001):
            return {"difference_fixed_m6_minus_m1": difference,
                "difference_percentiles_2_5_10_50_90_97_5":
                    [-0.02, -0.015, -0.008, p90, 0.001]}

        self.assertTrue(_advance_gate({"M6": 3, "M2": 1},
            m2_comparison(), m2_comparison(), m1_comparison()))
        self.assertFalse(_advance_gate({"M6": 2, "M2": 2},
            m2_comparison(), m2_comparison(), m1_comparison()))
        self.assertFalse(_advance_gate({"M6": 3, "M2": 1},
            m2_comparison(p90=0.0), m2_comparison(), m1_comparison()))
        self.assertFalse(_advance_gate({"M6": 3, "M2": 1},
            m2_comparison(), m2_comparison(p90=0.0), m1_comparison()))
        self.assertFalse(_advance_gate({"M6": 3, "M2": 1},
            m2_comparison(), m2_comparison(), m1_comparison(p90=0.0)))
        self.assertFalse(_advance_gate({"M6": 3, "M2": 1},
            m2_comparison(), m2_comparison(), m1_comparison(difference=0.001)))

    def test_screen_contract_accepts_only_the_locked_healthy_winner(self) -> None:
        profile = {"inputs": {name: {"path": f"/{name}"}
            for name in ("screen_index", "screen_audit", "screen_report")}}
        values = _screen_values()
        with patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested.read_json",
                side_effect=values):
            screen, audit, report = _screen_contract(profile)
        self.assertEqual(report["selected_candidate"], "M6@lambda=0.01")
        self.assertEqual(audit["screen_index_sha256"], screen["index_sha256"])

        for values in (_screen_values(candidate="M6@lambda=0.03"),
                _screen_values(healthy=False)):
            with patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested.read_json",
                    side_effect=values):
                with self.assertRaises(M6NestedError):
                    _screen_contract(profile)

    def test_historical_parent_loader_never_requires_current_source(self) -> None:
        manifest = {"manifest_sha256": "manifest"}
        with patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested.load_manifest",
                return_value=manifest) as loader, \
                patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested.result_path",
                    return_value=Path("/result")), \
                patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested._reduced_exploratory",
                    return_value=({"selected": {}}, manifest)):
            _historical_result(Path("/manifest"))
        loader.assert_called_once_with(Path("/manifest"), require_current_provenance=False)

    def test_historical_health_requires_every_exact_m2_cell(self) -> None:
        inner_index = {"index_sha256": "inner"}
        outer_index = {"index_sha256": "outer"}
        inner = _seal({
            "schema_version": "stage1_m2_k_interaction_nested_inner_report/v1",
            "status": "complete", "inner_index_sha256": "inner",
            "outer_ladders": {ladder: {"outer_scores_accessed": False,
                "numerical": {"M2": {axis: {"status": "complete"}
                    for axis in ("largest_remaining", "E32", "K200_common_languages")}}}
                for ladder in ("A", "B", "C", "D")},
        }, "report_sha256")
        outer = _seal({
            "schema_version": "stage1_m2_k_interaction_nested_outer_audit/v1",
            "status": "complete", "outer_index_sha256": "outer",
            "items": [{"outer_ladder": ladder, "model": "M2", "status": "complete"}
                for ladder in ("A", "B", "C", "D")],
        }, "audit_sha256")
        profile = {"inputs": {"nested_inner_report": {"path": "/inner-report"},
            "nested_outer_audit": {"path": "/outer-audit"}}}
        with patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested._historical_index",
                side_effect=(inner_index, outer_index)), \
                patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested.read_json",
                    side_effect=(inner, outer)):
            self.assertEqual(_historical_health(profile), (inner, outer))

        failed = dict(outer)
        failed.pop("audit_sha256")
        failed["items"] = [dict(item) for item in failed["items"]]
        failed["items"][0]["status"] = "failed"
        failed = _seal(failed, "audit_sha256")
        with patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested._historical_index",
                side_effect=(inner_index, outer_index)), \
                patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested.read_json",
                    side_effect=(inner, failed)):
            with self.assertRaises(M6NestedError):
                _historical_health(profile)

    def test_historical_input_sha_requires_membership_component_identity(self) -> None:
        memberships = _seal({"input_sha256": "rows"}, "manifest_sha256")
        component = _seal({"source_input_sha256": "rows"}, "receipt_sha256")
        profile = {"inputs": {"nested_memberships": {"path": "/memberships"},
            "component_receipt": {"path": "/component"}}}
        with patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested.read_json",
                side_effect=(memberships, component)):
            self.assertEqual(_historical_input_sha(profile), "rows")
        wrong = _seal({"source_input_sha256": "other"}, "receipt_sha256")
        with patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested.read_json",
                side_effect=(memberships, wrong)):
            with self.assertRaises(M6NestedError):
                _historical_input_sha(profile)

    def test_inner_report_seals_stage_receipt_anchor_and_healthy_audit(self) -> None:
        receipt = {"path": "/receipt", "file_sha256": "receipt-file",
            "receipt_sha256": "receipt"}
        anchor_binding = {"path": "/anchors", "file_sha256": "anchor-file",
            "index_sha256": "anchors"}
        inner_index = {"stage": "inner", "index_sha256": "inner",
            "confirmation_receipt": receipt, "anchor_index": anchor_binding}
        anchors = {"stage": "anchors", "index_sha256": "anchors",
            "confirmation_receipt": receipt}
        audit = _seal({"audit_sha256": "placeholder"}, "audit_sha256")
        report = _seal({
            "schema_version": "stage1_m6_nested_inner_report/v1", "status": "complete",
            "profile": {"path": "/profile", "file_sha256": "profile-file"},
            "fixed_candidate": {"model": "M6", "lambda": 0.01},
            "inner_index": {"path": "/inner", "file_sha256": "inner-file",
                "index_sha256": "inner"},
            "anchor_index": anchor_binding, "confirmation_receipt": receipt,
            "numerical_audit": {"path": "/audit", "file_sha256": "audit-file",
                "audit_sha256": audit["audit_sha256"]},
        }, "report_sha256")
        profile = {"profile_path": "/profile", "profile_file_sha256": "profile-file"}
        with patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested.read_json",
                side_effect=(report, audit)), \
                patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested.sha256_file",
                    side_effect=lambda path: {"/inner": "inner-file", "/anchors": "anchor-file",
                        "/audit": "audit-file"}[str(path)]), \
                patch("pathlib.Path.is_file", return_value=True), \
                patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested._index",
                    side_effect=(inner_index, anchors)), \
                patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested._audit_map"):
            self.assertEqual(_inner_report(Path("/report"), profile), report)

        mismatched = dict(report)
        mismatched.pop("report_sha256")
        mismatched["confirmation_receipt"] = {**receipt, "receipt_sha256": "other"}
        mismatched = _seal(mismatched, "report_sha256")
        with patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested.read_json",
                return_value=mismatched), \
                patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested.sha256_file",
                    return_value="inner-file"), \
                patch("pathlib.Path.is_file", return_value=True), \
                patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested._index",
                    return_value=inner_index):
            with self.assertRaises(M6NestedError):
                _inner_report(Path("/report"), profile)

    def test_fixed_m6_comparison_renames_generic_helper_fields(self) -> None:
        raw = {"trajectories": 64, "bootstrap_replicates": 10_000, "seed": 1,
            "sampling": "paired", "m2_rmse": 0.05,
            "nested_selected_procedure_rmse": 0.04,
            "difference_procedure_minus_m2": -0.01, "relative_difference": -0.2,
            "difference_percentiles_2_5_10_50_90_97_5": [-0.02, -0.015, -0.01, -0.001, 0.0],
            "probability_procedure_lower": 0.95}
        normalized = _fixed_m6_vs_m2(raw)
        self.assertEqual(normalized["fixed_m6_rmse"], 0.04)
        self.assertEqual(normalized["difference_fixed_m6_minus_m2"], -0.01)
        self.assertNotIn("nested_selected_procedure_rmse", normalized)

    def test_k200_metric_narrows_trajectories_and_languages(self) -> None:
        membership = {"test_trajectory_ids": ["A:E1:K1", "A:E1:K200", "A:E32:K200"],
            "score_languages": ["all"]}
        with patch("multilingual_megatron.experiments.thesis.stage1_fit.m6_nested._metric",
                return_value={"rows": 1}) as metric:
            result = _k200_common_metric("frame", membership, {"selected": True}, "M6",
                common_languages=("deu_Latn", "eng_Latn", "eng_Latn"))
        self.assertEqual(result, {"rows": 1})
        narrowed = metric.call_args.args[1]
        self.assertEqual(narrowed["test_trajectory_ids"], ["A:E1:K200", "A:E32:K200"])
        self.assertEqual(narrowed["score_languages"], ["deu_Latn", "eng_Latn"])

    def test_cli_is_emission_only_and_requires_separable_m1_wave_at_final_report(self) -> None:
        subparsers = next(action for action in parser()._actions
            if action.__class__.__name__ == "_SubParsersAction")
        choices = set(subparsers.choices)
        self.assertTrue({"plan-anchors", "plan-inner", "plan-audits", "inner-report",
            "plan-outer", "plan-m1-outer", "final-report", "emit-slurm"} <= choices)
        self.assertNotIn("submit", choices)
        self.assertNotIn("record-submission", choices)
        final = subparsers.choices["final-report"]
        required = {action.dest for action in final._actions if action.required}
        self.assertTrue({"index", "audit", "m1_index", "m1_audit"} <= required)


if __name__ == "__main__":
    unittest.main()
