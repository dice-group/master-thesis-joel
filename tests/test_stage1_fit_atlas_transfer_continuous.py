from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from multilingual_megatron.experiments.thesis.stage1_fit import atlas_transfer_continuous
from multilingual_megatron.experiments.thesis.stage1_fit.atlas_exposure import exposure_components
from multilingual_megatron.experiments.thesis.stage1_fit.atlas_transfer_continuous import parser
from multilingual_megatron.experiments.thesis.stage1_fit.atlas_transfer_continuous_result import (
    _m4_nonidentification_evidence,
)
from multilingual_megatron.experiments.thesis.stage1_fit.fit import (
    ATLAS_TRANSFER_TAU_SCALE,
    EXPLORATORY_EXPOSURE_MODELS,
    PRIMARY_MODELS,
    ProjectedProblem,
    SharedParameters,
    boundary_contacts,
    effective_exposure_data,
    expand_contacted_bounds,
    initial_bounds,
    outer_parameter_names,
    predictor_terms,
    predictor_terms_and_jacobian,
    run_projected_start,
    shared_from_outer,
    trajectory_weights,
)


def _exposure_frame() -> pd.DataFrame:
    records = []
    mixtures = {
        "r2": {"a": 80.0, "b": 20.0},
        "r5": {"a": 40.0, "b": 25.0, "c": 15.0, "d": 12.0, "e": 8.0},
    }
    for readout, exposures in mixtures.items():
        for language, exposure in exposures.items():
            records.append({
                "readout_id": readout,
                "language": language,
                "K": len(exposures),
                "D_total": 100.0,
                "D_t": exposure,
                "adjusted_loss": -1.0,
            })
    return pd.DataFrame.from_records(records)


class Stage1ContinuousAtlasTransferTest(unittest.TestCase):
    def test_components_reconstruct_total_with_loss_blind_top_three(self) -> None:
        frame = _exposure_frame()
        components, transfer_sets = exposure_components(frame)
        np.testing.assert_allclose(
            components.sum(axis=1), frame["D_total"], rtol=0.0, atol=0.0
        )
        self.assertEqual(transfer_sets["a"], ("b", "c", "d"))
        row = frame.index[
            (frame["readout_id"] == "r5") & (frame["language"] == "e")
        ][0]
        self.assertEqual(components.loc[row, "D_target"], 8.0)
        self.assertEqual(components.loc[row, "D_transfer"], 80.0)
        self.assertEqual(components.loc[row, "D_other"], 12.0)

        changed = frame.copy()
        changed["adjusted_loss"] = np.arange(len(changed), dtype=np.float64) * 1000.0
        _, changed_sets = exposure_components(changed)
        self.assertEqual(transfer_sets, changed_sets)

    def test_models_are_exploratory_and_have_only_one_or_two_new_coordinates(self) -> None:
        self.assertEqual(PRIMARY_MODELS, ("M0", "M1", "M2"))
        self.assertEqual(EXPLORATORY_EXPOSURE_MODELS, ("M3", "M4"))
        self.assertEqual(len(outer_parameter_names("M2")), 10)
        self.assertEqual(len(outer_parameter_names("M3")), 11)
        self.assertEqual(len(outer_parameter_names("M4")), 12)

    def test_registered_parameter_serialization_remains_unchanged(self) -> None:
        serialized = SharedParameters(.2, 0.0, .3, 0.0,
            tau_transfer=.003, tau_other=.006).as_dict()
        self.assertNotIn("tau_transfer", serialized)
        self.assertNotIn("tau_other", serialized)

    def test_exact_m2_m3_m4_nesting(self) -> None:
        target = np.asarray([10.0, 30.0])
        transfer = np.asarray([20.0, 5.0])
        other = np.asarray([70.0, 65.0])
        m2 = SharedParameters(.2, 0.0, .3, 0.0)
        np.testing.assert_array_equal(effective_exposure_data("M2", m2, target), target)
        zero_m4 = SharedParameters(.2, 0.0, .3, 0.0, tau_transfer=0.0, tau_other=0.0)
        np.testing.assert_array_equal(
            effective_exposure_data("M4", zero_m4, target, transfer, other), target)
        common = SharedParameters(.2, 0.0, .3, 0.0, tau_transfer=.003, tau_other=.003)
        np.testing.assert_array_equal(
            effective_exposure_data("M3", common, target, transfer, other),
            effective_exposure_data("M4", common, target, transfer, other),
        )

    def test_m3_m4_data_jacobians_match_finite_differences(self) -> None:
        base = np.asarray([.24, .34, .19, .23, -.07, .04, .06, -.03, -.02, .05])
        N = np.asarray([1.0e8, 3.0e8, 6.0e8])
        target = np.asarray([2.0e8, 1.0e9, 5.0e9])
        transfer = np.asarray([3.0e8, 8.0e8, 2.0e9])
        other = np.asarray([5.0e8, 2.0e9, 7.0e9])
        E = np.asarray([1.0, 4.0, 32.0])
        K = np.asarray([1.0, 12.0, 200.0])
        for model, outer in (
            ("M3", np.r_[base, .1]),
            ("M4", np.r_[base, .2, .1]),
        ):
            with self.subTest(model=model):
                _, _, _, data_jac = predictor_terms_and_jacobian(
                    model, outer, N, target, E, K,
                    D_transfer=transfer, D_other=other,
                )
                epsilon = 1e-6
                for column in range(10, outer.size):
                    plus, minus = outer.copy(), outer.copy()
                    plus[column] += epsilon
                    minus[column] -= epsilon
                    plus_shared = shared_from_outer(model, plus)
                    minus_shared = shared_from_outer(model, minus)
                    plus_d = effective_exposure_data(model, plus_shared, target, transfer, other)
                    minus_d = effective_exposure_data(model, minus_shared, target, transfer, other)
                    plus_term = predictor_terms(model, plus_shared, N, plus_d, E, K)[1]
                    minus_term = predictor_terms(model, minus_shared, N, minus_d, E, K)[1]
                    numerical = (plus_term - minus_term) / (2.0 * epsilon)
                    np.testing.assert_allclose(data_jac[:, column], numerical, rtol=2e-7, atol=2e-10)

    def test_tau_bounds_keep_zero_and_expand_the_upper_cap_once(self) -> None:
        bounds = initial_bounds("M3")
        self.assertEqual((bounds[-1].lower, bounds[-1].upper, bounds[-1].kind),
            (0.0, 1.0, "nonnegative"))
        lower = boundary_contacts(np.r_[np.asarray([.2, .3, .2, .3, 0, 0, 0, 0, 0, 0]), 0.0], bounds)
        lower_tau = [item for item in lower if item.name == "tau_other_u"]
        unchanged = expand_contacted_bounds(bounds, lower_tau)
        self.assertEqual(unchanged.bounds[-1], bounds[-1])
        upper = boundary_contacts(np.r_[np.asarray([.2, .3, .2, .3, 0, 0, 0, 0, 0, 0]), 1.0], bounds)
        expanded = expand_contacted_bounds(bounds, [item for item in upper if item.name == "tau_other_u"])
        self.assertAlmostEqual(expanded.bounds[-1].upper * ATLAS_TRANSFER_TAU_SCALE, 0.1)
        second = expand_contacted_bounds(expanded.bounds,
            [type(upper[-1])("tau_other_u", "upper", expanded.bounds[-1].upper, 0.0,
                expanded.bounds[-1].upper)])
        self.assertEqual(second.nonidentified, ("tau_other_u",))

    def test_projected_solver_accepts_component_exposures(self) -> None:
        base = np.asarray([.28, .36, .22, .19, -.1, .04, .08, -.02, -.04, .03])
        outer = np.r_[base, .2, .1]
        N = np.tile(np.asarray([1.0e8, 2.5e8, 6.0e8, 1.0e8, 2.5e8, 6.0e8]), 2)
        target = np.tile(np.asarray([2.0e8, 1.0e9, 5.0e9, 4.0e8, 2.0e9, 8.0e9]), 2)
        transfer = np.tile(np.asarray([3.0e8, 8.0e8, 2.0e9, 4.0e8, 1.0e9, 3.0e9]), 2)
        other = np.tile(np.asarray([5.0e8, 2.0e9, 7.0e9, 8.0e8, 3.0e9, 9.0e9]), 2)
        E = np.tile(np.asarray([1.0, 4.0, 32.0, 1.0, 4.0, 32.0]), 2)
        K = np.tile(np.asarray([1.0, 12.0, 200.0, 12.0, 200.0, 1.0]), 2)
        languages = tuple(["deu_Latn"] * 6 + ["eng_Latn"] * 6)
        shared = shared_from_outer("M4", outer)
        effective = effective_exposure_data("M4", shared, target, transfer, other)
        capacity, data = predictor_terms("M4", shared, N, effective, E, K)
        floor = np.asarray([-5.0] * 6 + [-5.7] * 6)
        a = np.asarray([.65] * 6 + [.48] * 6)
        b = np.asarray([.31] * 6 + [.42] * 6)
        y = floor + a * capacity + b * data
        problem = ProjectedProblem.from_arrays(
            y=y, weights=trajectory_weights([f"t{index // 2}" for index in range(y.size)]),
            N=N, D=target, D_transfer=transfer, D_other=other, E=E, K=K,
            language_ids=languages, physical_floors=np.full(y.size, -8.0),
        )
        result = run_projected_start("M4", outer, problem, delta=None, maximum_iterations=50)
        self.assertTrue(result.success, result.message)
        self.assertLess(float(np.max(np.abs(result.prediction - y))), 2e-7)

    def test_cli_has_no_scheduler_submission_command(self) -> None:
        subparsers = next(action for action in parser()._actions
            if action.__class__.__name__ == "_SubParsersAction")
        self.assertNotIn("submit", subparsers.choices)
        self.assertIn("plan-adaptive", subparsers.choices)

    def test_canonical_cli_dispatches_the_terminal_nonidentification_report(self) -> None:
        expected = {"decision": "retain_registered_M2_and_stop"}
        with patch.object(
            atlas_transfer_continuous, "_index", return_value={"stage": "primary"}
        ), patch.object(
            atlas_transfer_continuous, "read_json", return_value={}
        ), patch.object(
            atlas_transfer_continuous,
            "_sealed",
            return_value={"status": "needs_escalation"},
        ), patch(
            "multilingual_megatron.experiments.thesis.stage1_fit."
            "atlas_transfer_continuous_result.finalize_primary",
            return_value=expected,
        ) as finalize:
            observed = atlas_transfer_continuous.build_primary_report(
                Path("primary.json"), Path("audit.json")
            )
        self.assertEqual(observed, expected)
        finalize.assert_called_once_with(Path("primary.json"), Path("audit.json"))

    def test_second_m4_transfer_cap_contact_is_nonidentification(self) -> None:
        contact = {
            "name": "tau_transfer_u", "side": "upper", "value": 10.0 / 3.0,
            "distance": 0.0, "interval_width": 10.0 / 3.0,
        }
        audit = {
            "model": "M4", "key": "E32", "status": "needs_bound_expansion",
            "requested_starts": 128, "successful_starts": 128,
            "equivalent_basin_starts": 3, "direct_equivalence": {"resolved": True},
            "minimum_alpha": .2, "minimum_beta": .3,
            "allowed_nested_null_contacts": [], "rejected_boundary_contacts": [contact],
        }
        manifest = {
            "fit": {"model": "M4", "fold_id": "E32", "start_count": 128,
                "bounds": [{"name": "tau_transfer_u", "kind": "nonnegative",
                    "lower": 0.0, "upper": 10.0 / 3.0, "expansions": 1}]},
        }
        selected = {"shared_parameters": {"tau_transfer": 0.1}}
        evidence = _m4_nonidentification_evidence(audit, manifest, selected)
        self.assertEqual(evidence["classification"],
            "nonidentified_at_frozen_tau_transfer_cap")
        self.assertAlmostEqual(evidence["physical_tau_transfer_cap"], 0.1)

    def test_unexpanded_m4_contact_is_not_second_contact(self) -> None:
        audit = {
            "model": "M4", "key": "E32", "status": "needs_bound_expansion",
            "requested_starts": 128, "successful_starts": 128,
            "equivalent_basin_starts": 3, "direct_equivalence": {"resolved": True},
            "minimum_alpha": .2, "minimum_beta": .3,
            "allowed_nested_null_contacts": [],
            "rejected_boundary_contacts": [{"name": "tau_transfer_u", "side": "upper",
                "value": 1.0, "distance": 0.0, "interval_width": 1.0}],
        }
        manifest = {
            "fit": {"model": "M4", "fold_id": "E32", "start_count": 128,
                "bounds": [{"name": "tau_transfer_u", "kind": "nonnegative",
                    "lower": 0.0, "upper": 1.0, "expansions": 0}]},
        }
        selected = {"shared_parameters": {"tau_transfer": 0.03}}
        with self.assertRaisesRegex(RuntimeError, "once-expanded transfer cap"):
            _m4_nonidentification_evidence(audit, manifest, selected)


if __name__ == "__main__":
    unittest.main()
