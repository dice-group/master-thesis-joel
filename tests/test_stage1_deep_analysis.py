from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from multilingual_megatron.experiments.thesis import stage1_deep_analysis as analysis  # noqa: E402
from multilingual_megatron.experiments.thesis.stage1_analysis import (  # noqa: E402
    common as analysis_common,
)


class Stage1DeepAnalysisTest(unittest.TestCase):
    def test_interpolation_is_log_linear_and_never_extrapolates(self) -> None:
        reference = pd.DataFrame(
            {
                "readout_id": ["lower", "upper"],
                "actual_tokens": [100.0, 400.0],
                "atlas_tao_unigram_adjusted_loss": [2.0, 1.0],
            }
        )
        matched = analysis._interpolate_observed(
            reference,
            200.0,
            exposure_column="actual_tokens",
        )
        self.assertIsNotNone(matched)
        assert matched is not None
        self.assertAlmostEqual(matched["interpolated_loss"], 1.5)
        self.assertEqual(matched["match_kind"], "interpolated")
        self.assertIsNone(
            analysis._interpolate_observed(
                reference,
                99.0,
                exposure_column="actual_tokens",
            )
        )
        self.assertIsNone(
            analysis._interpolate_observed(
                reference,
                401.0,
                exposure_column="actual_tokens",
            )
        )

    def test_fixed_budget_expert_contrast_matches_actual_not_nominal_tokens(self) -> None:
        rows = pd.DataFrame(
            [
                {
                    "readout_id": "dense-low",
                    "trajectory_id": "A:E1:K1",
                    "ladder": "A",
                    "experts": 1,
                    "language_count": 1,
                    "nominal_tokens": 100,
                    "actual_tokens": 100.0,
                    "language": "eng_Latn",
                    "atlas_tao_unigram_adjusted_loss": 2.0,
                },
                {
                    "readout_id": "dense-high",
                    "trajectory_id": "A:E1:K1",
                    "ladder": "A",
                    "experts": 1,
                    "language_count": 1,
                    "nominal_tokens": 400,
                    "actual_tokens": 400.0,
                    "language": "eng_Latn",
                    "atlas_tao_unigram_adjusted_loss": 1.0,
                },
                {
                    "readout_id": "sparse",
                    "trajectory_id": "A:E4:K1",
                    "ladder": "A",
                    "experts": 4,
                    "language_count": 1,
                    "nominal_tokens": 999,
                    "actual_tokens": 200.0,
                    "language": "eng_Latn",
                    "atlas_tao_unigram_adjusted_loss": 1.25,
                },
            ]
        )
        result = analysis._fixed_budget_expert_contrasts(rows)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "estimand"], "matched_actual_global_tokens")
        self.assertAlmostEqual(result.loc[0, "dense_interpolated_loss"], 1.5)
        self.assertAlmostEqual(result.loc[0, "gain_dense_minus_target"], 0.25)

    def test_language_count_contrasts_include_direct_k12_to_k200(self) -> None:
        common = {
            "ladder": "A",
            "experts": 4,
            "language": "eng_Latn",
        }
        rows = pd.DataFrame(
            [
                {
                    **common,
                    "readout_id": "k12-low",
                    "trajectory_id": "A:E4:K12",
                    "language_count": 12,
                    "nominal_tokens": 100,
                    "actual_tokens": 100.0,
                    "realized_self_exposure_tokens": 10.0,
                    "atlas_tao_unigram_adjusted_loss": 2.0,
                },
                {
                    **common,
                    "readout_id": "k12-high",
                    "trajectory_id": "A:E4:K12",
                    "language_count": 12,
                    "nominal_tokens": 400,
                    "actual_tokens": 400.0,
                    "realized_self_exposure_tokens": 40.0,
                    "atlas_tao_unigram_adjusted_loss": 1.0,
                },
                {
                    **common,
                    "readout_id": "k200-target",
                    "trajectory_id": "A:E4:K200",
                    "language_count": 200,
                    "nominal_tokens": 200,
                    "actual_tokens": 200.0,
                    "realized_self_exposure_tokens": 20.0,
                    "atlas_tao_unigram_adjusted_loss": 1.25,
                },
            ]
        )

        self.assertEqual(
            analysis.LANGUAGE_COUNT_CONTRASTS,
            ((1, 12), (12, 50), (50, 200), (12, 200)),
        )
        for result in (
            analysis._fixed_budget_language_count_contrasts(rows),
            analysis._exposure_matched_language_count_contrasts(rows),
        ):
            self.assertEqual(len(result), 1)
            self.assertEqual(
                (
                    result.loc[0, "reference_language_count"],
                    result.loc[0, "target_language_count"],
                ),
                (12, 200),
            )
            self.assertAlmostEqual(
                result.loc[0, "loss_delta_target_minus_reference"], -0.25
            )

    def test_language_count_plot_keeps_same_target_contrasts_separate(self) -> None:
        values = pd.DataFrame(
            [
                {
                    "experts": 4,
                    "reference_language_count": 12,
                    "target_language_count": 200,
                    "loss_delta_target_minus_reference": 0.3,
                },
                {
                    "experts": 4,
                    "reference_language_count": 50,
                    "target_language_count": 200,
                    "loss_delta_target_minus_reference": 0.1,
                },
            ]
        )
        summary = analysis._language_count_plot_summary(values)
        self.assertEqual(
            set(summary.columns),
            {(12, 200), (50, 200)},
        )
        self.assertAlmostEqual(summary.loc[4, (12, 200)], 0.3)
        self.assertAlmostEqual(summary.loc[4, (50, 200)], 0.1)

    def test_outcome_basis_equivalence_proves_within_language_invariance(self) -> None:
        validation = pd.DataFrame(
            [
                {
                    "readout_id": "r1",
                    "metric_role": "trained",
                    "language": "eng_Latn",
                    "raw_nll": 2.25,
                    "atlas_tao_unigram_adjusted_loss": 2.0,
                },
                {
                    "readout_id": "r2",
                    "metric_role": "trained",
                    "language": "eng_Latn",
                    "raw_nll": 1.75,
                    "atlas_tao_unigram_adjusted_loss": 1.5,
                },
                {
                    "readout_id": "r3",
                    "metric_role": "zero_shot",
                    "language": "deu_Latn",
                    "raw_nll": 3.5,
                    "atlas_tao_unigram_adjusted_loss": 3.0,
                },
                {
                    "readout_id": "r4",
                    "metric_role": "zero_shot",
                    "language": "deu_Latn",
                    "raw_nll": 2.5,
                    "atlas_tao_unigram_adjusted_loss": 2.0,
                },
            ]
        )
        result = analysis._outcome_basis_equivalence_from_frame(validation)
        self.assertEqual(len(result), 2)
        self.assertTrue(result["within_language_contrasts_invariant"].all())
        self.assertLessEqual(
            result["global_max_contrast_difference"].max(),
            analysis.OUTCOME_EQUIVALENCE_TOLERANCE,
        )
        self.assertTrue(result["evidence_label"].eq("descriptive_release_audit").all())

        broken = validation.copy()
        broken.loc[1, "atlas_tao_unigram_adjusted_loss"] += 1e-5
        with self.assertRaises(analysis.DeepAnalysisError):
            analysis._outcome_basis_equivalence_from_frame(broken)

    def test_conditional_stability_is_grid_sensitivity_not_seed_ci(self) -> None:
        expert = pd.DataFrame(
            [
                {
                    "ladder": ladder,
                    "experts": 4,
                    "language_count": 12,
                    "gain_dense_minus_target": value,
                }
                for ladder, value in zip(("A", "B", "C", "D"), (0.1, 0.2, 0.3, 0.4))
            ]
        )
        language_count = pd.DataFrame(
            [
                {
                    "ladder": ladder,
                    "experts": 4,
                    "reference_language_count": 12,
                    "target_language_count": 200,
                    "loss_delta_target_minus_reference": value,
                }
                for ladder, value in zip(("A", "B", "C", "D"), (0.04, 0.03, 0.02, 0.01))
            ]
        )
        result = analysis._conditional_stability(expert, language_count)
        self.assertEqual(len(result), 2)
        self.assertEqual(
            set(result["contrast_id"]),
            {"E1->E4:K12", "K12->K200:E4"},
        )
        self.assertTrue(result["sign_consistent_across_delete_one_ladder"].all())
        self.assertTrue(
            result["stability_scope"].str.contains("not_seed_confidence_interval").all()
        )
        expert_row = result.loc[result["contrast_family"].eq("expert_gain")].iloc[0]
        self.assertAlmostEqual(expert_row["full_grid_equal_ladder_mean"], 0.25)
        self.assertAlmostEqual(expert_row["omit_A_estimate"], 0.3)

    def test_dense_equivalent_configured_total_lens_preserves_censoring(self) -> None:
        common = {
            "language_count": 12,
            "language": "eng_Latn",
            "actual_tokens": 100,
            "realized_self_exposure_tokens": 10.0,
        }
        rows = pd.DataFrame(
            [
                {
                    **common,
                    "readout_id": "dense-a",
                    "trajectory_id": "A:E1:K12",
                    "ladder": "A",
                    "experts": 1,
                    "declared_active_parameters": 100.0,
                    "configured_design_total_parameters": 100.0,
                    "atlas_tao_unigram_adjusted_loss": 2.0,
                },
                {
                    **common,
                    "readout_id": "dense-b",
                    "trajectory_id": "B:E1:K12",
                    "ladder": "B",
                    "experts": 1,
                    "declared_active_parameters": 400.0,
                    "configured_design_total_parameters": 400.0,
                    "atlas_tao_unigram_adjusted_loss": 1.0,
                },
                {
                    **common,
                    "readout_id": "sparse-supported",
                    "trajectory_id": "A:E4:K12",
                    "ladder": "A",
                    "experts": 4,
                    "declared_active_parameters": 100.0,
                    "configured_design_total_parameters": 400.0,
                    "atlas_tao_unigram_adjusted_loss": 1.5,
                },
                {
                    **common,
                    "readout_id": "sparse-censored",
                    "trajectory_id": "A:E16:K12",
                    "ladder": "A",
                    "experts": 16,
                    "declared_active_parameters": 100.0,
                    "configured_design_total_parameters": 1_600.0,
                    "atlas_tao_unigram_adjusted_loss": 0.5,
                },
            ]
        )
        result = analysis._dense_equivalent_capacity(rows)
        supported = result.loc[result["readout_id"].eq("sparse-supported")].iloc[0]
        self.assertAlmostEqual(supported["dense_equivalent_active_parameters"], 200.0)
        self.assertAlmostEqual(supported["configured_total_over_active"], 4.0)
        self.assertAlmostEqual(
            supported["dense_equivalent_active_over_configured_total"], 0.5
        )
        self.assertFalse(supported["runtime_total_parameters_available"])
        censored = result.loc[result["readout_id"].eq("sparse-censored")].iloc[0]
        self.assertEqual(censored["support_status"], "better_than_observed_dense_support")
        self.assertTrue(math.isnan(censored["dense_equivalent_active_over_configured_total"]))

    def test_parameter_basis_and_nested_tables_have_explicit_caveats(self) -> None:
        holdout_names = (
            "terminal_D",
            "E4",
            "E16",
            "E32",
            "K200_common_K50_languages",
        )

        def fake_fit(basis: str) -> dict[str, object]:
            candidates: dict[str, object] = {}
            for index, model in enumerate(analysis.SCALING_MODEL_ORDER):
                value = 0.1 + 0.01 * index
                candidates[model] = {
                    "full_fit": {
                        "weighted_rmse": value,
                        "rows": 100,
                        "trajectories": 8,
                        "languages": 12,
                        "parameters": {"alpha": value},
                        "boundary_parameters": [],
                        "jacobian_condition": 10.0,
                        "optimizer_success": True,
                    },
                    "holdouts": {
                        name: {
                            "fit_diagnostics": {
                                "optimizer_success": True,
                                "jacobian_condition": 12.0,
                                "boundary_parameters": [],
                            },
                            "test": {
                                "weighted_rmse": value + 0.001,
                                "mean_error": 0.0,
                                "rows": 20,
                                "trajectories": 2,
                                "languages": 12,
                            }
                        }
                        for name in holdout_names
                    },
                    "mean_holdout_rmse": value + 0.001,
                }
            return {
                "fit_settings": {
                    "seed": 17,
                    "starts": 2,
                    "max_nfev": 50,
                    "parameter_basis": basis,
                },
                "selected_preliminary_model": "moe_language_count",
                "best_mean_holdout_rmse": 0.101,
                "candidates": candidates,
            }

        fits = {basis: fake_fit(basis) for basis in ("full", "nonembed")}
        models = pd.DataFrame(
            [
                {
                    "ladder": ladder,
                    "experts": experts,
                    "declared_active_parameters": 100.0,
                    "declared_active_nonembedding_parameters": 80.0,
                    "configured_design_total_parameters": 100.0 * experts,
                    "runtime_total_parameters": None,
                }
                for ladder in ("A", "B", "C", "D")
                for experts in (1, 4, 16, 32)
            ]
        )
        table = analysis._parameter_basis_table(
            fits,
            models,
            seed=17,
            starts=2,
            max_nfev=50,
        )
        metrics = table.loc[table["record_type"].eq("candidate_metric")]
        accounting = table.loc[
            table["record_type"].eq("model_parameter_accounting")
        ]
        self.assertEqual(len(table), 58)
        self.assertEqual(len(metrics), 42)
        self.assertEqual(len(accounting), 16)
        self.assertEqual(set(metrics["parameter_basis"]), {"full", "nonembed"})
        self.assertEqual(
            set(metrics["evaluation"].loc[metrics["evaluation"].str.startswith("holdout:")]),
            {f"holdout:{name}" for name in holdout_names},
        )
        self.assertTrue(table["runtime_total_parameter_status"].eq("0/16_model_configs_nonnull").all())
        self.assertFalse(table["exact_runtime_total_exponent_claim_supported"].any())
        full_rows = metrics.loc[metrics["evaluation"].eq("full_A_D_fit")]
        self.assertTrue(full_rows["parameters_json"].notna().all())
        self.assertTrue(
            full_rows["fitter_family"].eq("stage1_scaling_fit").all()
        )
        self.assertEqual(
            json.loads(full_rows.iloc[0]["parameters_json"]),
            {"alpha": 0.1},
        )
        self.assertTrue(
            accounting["claim_boundary"].str.contains("no_exact_runtime_total_exponent_claim").all()
        )
        self.assertAlmostEqual(
            accounting.loc[accounting["experts"].eq(32), "configured_total_to_active_ratio"].iloc[0],
            32.0,
        )

        nested = analysis._nested_model_comparison(fits["full"])
        self.assertEqual(len(nested), 4)
        self.assertEqual(
            list(nested["candidate_model"]),
            [
                "nd_baseline",
                "moe_only",
                "moe_language_count",
                "expert_language_interaction",
            ],
        )
        moe_only = nested.loc[nested["candidate_model"].eq("moe_only")].iloc[0]
        self.assertEqual(moe_only["implementation_status"], "unsupported_not_fitted")
        self.assertIn("not_fitted_without_changing_frozen_fitter", moe_only["unsupported_reason"])
        self.assertEqual(moe_only["fitter_family"], "stage1_scaling_fit")
        self.assertEqual(moe_only["equation_family"], "preliminary_per_language_nested_law")

    def test_support_table_reports_censored_match_denominator(self) -> None:
        rows = pd.DataFrame(
            [
                {
                    "trajectory_id": "A:E1:K1",
                    "ladder": "A",
                    "experts": 1,
                    "language_count": 1,
                    "language": "eng_Latn",
                    "unique_exposure_denominator_status": "censored",
                },
                *[
                    {
                        "trajectory_id": "A:E1:K12",
                        "ladder": "A",
                        "experts": 1,
                        "language_count": 12,
                        "language": "eng_Latn",
                        "unique_exposure_denominator_status": "censored",
                    }
                    for _ in range(3)
                ],
                *[
                    {
                        "trajectory_id": "A:E1:K200",
                        "ladder": "A",
                        "experts": 1,
                        "language_count": 200,
                        "language": "eng_Latn",
                        "unique_exposure_denominator_status": "censored",
                    }
                    for _ in range(4)
                ],
            ]
        )
        expert = pd.DataFrame(
            columns=["experts", "language_count", "language", "trajectory_id"]
        )
        matched = pd.DataFrame(
            [
                {
                    "reference_language_count": 1,
                    "target_language_count": 12,
                    "ladder": "A",
                    "experts": 1,
                    "language": "eng_Latn",
                    "trajectory_id": "A:E1:K12",
                },
                {
                    "reference_language_count": 1,
                    "target_language_count": 12,
                    "ladder": "A",
                    "experts": 1,
                    "language": "eng_Latn",
                    "trajectory_id": "A:E1:K12",
                },
                *[
                    {
                        "reference_language_count": 12,
                        "target_language_count": 200,
                        "ladder": "A",
                        "experts": 1,
                        "language": "eng_Latn",
                        "trajectory_id": "A:E1:K200",
                    }
                    for _ in range(3)
                ],
            ]
        )
        temporal = pd.DataFrame(
            [{"language": "eng_Latn", "trajectory_id": "A:E4:K1"}]
        )
        support = analysis._analysis_support(rows, expert, matched, temporal)
        item = support.loc[
            support["stratum"].eq("K1->K12:A:E1")
        ].iloc[0]
        self.assertEqual(item["eligible_rows"], 3)
        self.assertEqual(item["matched_rows"], 2)
        self.assertEqual(item["excluded_outside_support_rows"], 1)
        self.assertAlmostEqual(item["match_coverage_fraction"], 2 / 3)
        direct = support.loc[
            support["stratum"].eq("K12->K200:A:E1")
        ].iloc[0]
        self.assertEqual(direct["eligible_rows"], 4)
        self.assertEqual(direct["matched_rows"], 3)
        self.assertEqual(direct["excluded_outside_support_rows"], 1)
        self.assertAlmostEqual(direct["match_coverage_fraction"], 3 / 4)
        repetition = support.loc[
            (support["analysis"].eq("exact_repetition_inventory"))
            & (support["stratum"].eq("K1"))
        ].iloc[0]
        self.assertEqual(repetition["eligible_rows"], 1)
        self.assertEqual(repetition["matched_rows"], 0)
        self.assertEqual(repetition["excluded_outside_support_rows"], 1)
        self.assertEqual(repetition["match_coverage_fraction"], 0.0)

    def test_routing_metrics_are_expert_permutation_invariant(self) -> None:
        base = {
            "readout_id": "r1",
            "trajectory_id": "A:E4:K12",
            "ladder": "A",
            "experts": 4,
            "language_count": 12,
            "nominal_tokens": 100,
            "actual_tokens": 101,
            "metric_role": "trained",
            "layer_index": 0,
            "expected_assignments": 100,
            "kept_assignments": 100,
            "dropped_assignments": 0,
            "dropped_assignment_rate": 0.0,
            "coefficient_of_variation": 0.8,
            "max_to_mean": 2.0,
            "min_to_mean": 0.0,
        }
        routing = pd.DataFrame(
            [
                {**base, "language": "a", "expert_token_counts_json": "[70,20,10,0]"},
                {**base, "language": "b", "expert_token_counts_json": "[0,10,20,70]"},
            ]
        )
        permuted = routing.copy()
        permuted["expert_token_counts_json"] = [
            "[10,70,0,20]",
            "[20,0,70,10]",
        ]
        first = analysis._routing_layer_metrics(routing).iloc[0]
        second = analysis._routing_layer_metrics(permuted).iloc[0]
        for column in (
            "pooled_normalized_entropy",
            "effective_expert_count",
            "pooled_coefficient_of_variation",
            "normalized_language_expert_mutual_information",
        ):
            self.assertAlmostEqual(first[column], second[column])
        self.assertEqual(first["total_dropped_assignments"], 0)

    def test_repetition_requires_exact_status_and_denominator(self) -> None:
        common = {
            "trajectory_id": "C:E4:K50",
            "ladder": "C",
            "experts": 4,
            "language_count": 50,
            "language": "eng_Latn",
            "exact_unique_language_tokens_including_eod": 100.0,
            "unique_exposure_denominator_status": "exact",
            "evidence_label": "exploratory_association",
        }
        rows = pd.DataFrame(
            [
                {
                    **common,
                    "readout_id": "r1",
                    "actual_tokens": 100,
                    "realized_self_exposure_tokens": 50.0,
                    "effective_exposure_passes": 0.5,
                    "atlas_tao_unigram_adjusted_loss": 2.0,
                },
                {
                    **common,
                    "readout_id": "r2",
                    "actual_tokens": 200,
                    "realized_self_exposure_tokens": 200.0,
                    "effective_exposure_passes": 2.0,
                    "atlas_tao_unigram_adjusted_loss": 1.0,
                },
                {
                    **common,
                    "readout_id": "censored",
                    "language": "deu_Latn",
                    "actual_tokens": 200,
                    "realized_self_exposure_tokens": 20.0,
                    "exact_unique_language_tokens_including_eod": np.nan,
                    "unique_exposure_denominator_status": "censored_lower_bound_not_used",
                    "effective_exposure_passes": np.nan,
                    "atlas_tao_unigram_adjusted_loss": 1.5,
                },
            ]
        )
        observations, _ = analysis._repetition_tables(
            rows, expected_exact_languages=1
        )
        self.assertEqual(len(observations), 2)
        self.assertTrue(
            observations["denominator_scope"].eq(
                "exact_unique_language_tokens_only"
            ).all()
        )
        broken = rows.copy()
        broken.loc[2, "exact_unique_language_tokens_including_eod"] = 10.0
        with self.assertRaises(analysis.DeepAnalysisError):
            analysis._repetition_tables(broken, expected_exact_languages=1)

    def test_cache_validator_detects_artifact_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            release = root / "release"
            output = root / "output"
            release.mkdir()
            output.mkdir()
            artifact = output / "table.bin"
            artifact.write_bytes(b"stable")
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            manifest = {
                "schema_version": analysis.SCHEMA_VERSION,
                "implementation_sha256": analysis._implementation_sha256(),
                "implementation_digest_algorithm": (
                    analysis.IMPLEMENTATION_DIGEST_ALGORITHM
                ),
                "implementation_files_sha256": (
                    analysis._implementation_file_sha256()
                ),
                "seed": 17,
                "source_sha256": {},
                "receipt_sha256": {},
                "artifacts": {"table.bin": {"sha256": digest}},
            }
            (output / "analysis_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            self.assertTrue(
                analysis.validate_analysis_cache(release, output)["valid"]
            )
            artifact.write_bytes(b"changed")
            result = analysis.validate_analysis_cache(release, output)
            self.assertFalse(result["valid"])
            self.assertIn("artifact hash changed: table.bin", result["errors"])

    def test_composite_implementation_digest_changes_with_helper_module(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            analysis_dir = root / "stage1_analysis"
            analysis_dir.mkdir()
            (root / "stage1_deep_analysis.py").write_text(
                "from .stage1_analysis import helper\n", encoding="utf-8"
            )
            (root / "stage1_scaling_fit.py").write_text(
                "FIT = 1\n", encoding="utf-8"
            )
            (root / "stage1_thesis_fit.py").write_text(
                "THESIS = 1\n", encoding="utf-8"
            )
            helper = analysis_dir / "helper.py"
            helper.write_text("VALUE = 1\n", encoding="utf-8")

            before = analysis._implementation_sha256(root)
            inventory = analysis._implementation_file_sha256(root)
            self.assertIn("stage1_analysis/helper.py", inventory)

            helper.write_text("VALUE = 2\n", encoding="utf-8")
            after = analysis._implementation_sha256(root)
            self.assertNotEqual(before, after)

    def test_cache_validator_invalidates_after_helper_module_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            implementation = root / "implementation"
            analysis_dir = implementation / "stage1_analysis"
            release = root / "release"
            output = root / "output"
            analysis_dir.mkdir(parents=True)
            release.mkdir()
            output.mkdir()
            (implementation / "stage1_deep_analysis.py").write_text(
                "ENTRYPOINT = True\n", encoding="utf-8"
            )
            (implementation / "stage1_scaling_fit.py").write_text(
                "FIT = 1\n", encoding="utf-8"
            )
            (implementation / "stage1_thesis_fit.py").write_text(
                "THESIS = 1\n", encoding="utf-8"
            )
            helper = analysis_dir / "helper.py"
            helper.write_text("VALUE = 1\n", encoding="utf-8")
            manifest = {
                "schema_version": analysis.SCHEMA_VERSION,
                "implementation_sha256": analysis._implementation_sha256(
                    implementation
                ),
                "implementation_digest_algorithm": (
                    analysis.IMPLEMENTATION_DIGEST_ALGORITHM
                ),
                "implementation_files_sha256": (
                    analysis._implementation_file_sha256(implementation)
                ),
                "source_sha256": {},
                "receipt_sha256": {},
                "artifacts": {},
            }
            (output / "analysis_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            helper.write_text("VALUE = 2\n", encoding="utf-8")
            changed_inventory = analysis_common._implementation_inventory(
                implementation
            )
            with mock.patch.object(
                analysis_common,
                "_implementation_inventory",
                return_value=changed_inventory,
            ):
                result = analysis.validate_analysis_cache(release, output)
            self.assertFalse(result["valid"])
            self.assertIn("analysis implementation changed", result["errors"])
            self.assertIn(
                "analysis implementation file inventory changed", result["errors"]
            )


if __name__ == "__main__":
    unittest.main()
