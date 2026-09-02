from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from multilingual_megatron.experiments.thesis.stage1_fit.execution import source_sha256
from multilingual_megatron.experiments.thesis.stage1_fit.m6_nested_amendment import (
    CLAIM_BOUNDARY,
    EXPECTED_STARTS,
    M6NestedAmendmentError,
    PREDICTION_ABSOLUTE_TOLERANCE,
    STRICT_FTOL,
    STRICT_GTOL,
    STRICT_MAX_ITERATIONS,
    TARGET_CELL,
    TARGET_MODEL,
    _load_plan,
    _original_checks,
    _slurm_script,
    _validate_record,
    _validate_scheduler_environment,
    run_task,
)


class Stage1M6NestedAmendmentTest(unittest.TestCase):
    def test_sidecar_does_not_change_frozen_fitter_source_identity(self) -> None:
        self.assertEqual(source_sha256(),
            "1b0b8b9d59e5d8b50711c00a5a62353e2c44593f801bd8a5c8cb61035ee8557c")

    def test_protocol_is_one_cell_one_shot_and_keeps_claim_boundary(self) -> None:
        self.assertEqual((TARGET_MODEL, TARGET_CELL, EXPECTED_STARTS),
            ("M6", "outer_B__K200_common_languages", 3))
        self.assertEqual((STRICT_FTOL, STRICT_GTOL, STRICT_MAX_ITERATIONS),
            (1e-14, 1e-8, 20_000))
        self.assertIn("post-observation", CLAIM_BOUNDARY)
        self.assertIn("No model, lambda, membership, retained fit", CLAIM_BOUNDARY)
        self.assertIn("same-64-trajectory", CLAIM_BOUNDARY)
        self.assertIn("M2 remains authoritative", CLAIM_BOUNDARY)

    def test_slurm_contract_is_absolute_single_cpu_and_non_requeued(self) -> None:
        execution = {
            "repository": "/repo", "python": "/env/bin/python",
            "slurm_array": "0-2%3", "cpus_per_task": 1, "memory": "4G",
            "time_limit": "01:00:00", "partition": "cpu", "account": "study",
            "reservation": None,
        }
        script = _slurm_script(
            Path("/output/m6_nested/amendments/plans/plan.json"), "a" * 64,
            execution)
        self.assertIn("#SBATCH --array=0-2%3", script)
        self.assertIn("#SBATCH --cpus-per-task=1", script)
        self.assertIn("#SBATCH --no-requeue", script)
        self.assertIn("#SBATCH --chdir=/repo", script)
        self.assertIn("export PYTHONPATH=/repo/src:/repo", script)
        self.assertIn("/env/bin/python -m", script)

    def test_scheduler_contract_rejects_login_node_or_requeue(self) -> None:
        scheduler = {
            "SLURM_JOB_ID": "42", "SLURM_ARRAY_JOB_ID": "42",
            "SLURM_ARRAY_TASK_ID": "1", "SLURM_ARRAY_TASK_COUNT": "3",
            "SLURM_ARRAY_TASK_MIN": "0", "SLURM_ARRAY_TASK_MAX": "2",
            "SLURM_ARRAY_TASK_STEP": "1", "SLURM_CPUS_PER_TASK": "1",
            "SLURM_RESTART_COUNT": "0",
        }
        _validate_scheduler_environment(scheduler, 1)
        with self.assertRaises(M6NestedAmendmentError):
            _validate_scheduler_environment({}, 1)
        changed = {**scheduler, "SLURM_RESTART_COUNT": "1"}
        with self.assertRaises(M6NestedAmendmentError):
            _validate_scheduler_environment(changed, 1)

    def test_successful_task_record_requires_exact_start_and_m6_components(self) -> None:
        shared = {name: 0.1 for name in (
            "alpha_0", "alpha_1", "beta_0", "beta_1", "delta", "omega",
            "phi_0", "phi_1", "psi_0", "psi_1", "gamma_n", "gamma_d",
            "eta_family", "eta_script", "gamma_other")}
        record = {
            "start_index": 0, "start_id": "basin:0", "success": True,
            "status": 0, "message": "ok", "objective": 1.25,
            "iterations": 2, "function_evaluations": 3, "coordinates": [0.2],
            "shared_parameters": shared,
            "language_coefficients": [{"language": "eng_Latn", "L_inf": -2.0,
                "A": 0.2, "B": 0.3, "floor_fraction": 0.5,
                "floor_saturated": False}],
            "boundary_contacts": [],
            "objective_components": {"data_fit": 1.0,
                "regularization": 0.25, "total": 1.25},
        }
        manifest = {"fit": {"bounds": [{}]}}
        start = {"start_index": 0, "start_id": "basin:0"}
        with patch(
                "multilingual_megatron.experiments.thesis.stage1_fit."
                "m6_nested_amendment.nested._record_prediction",
                return_value=np.asarray([1.0])):
            _validate_record(record, expected_start=start, manifest=manifest,
                expected_languages={"eng_Latn"})
            with self.assertRaises(M6NestedAmendmentError):
                _validate_record({**record, "start_index": 1}, expected_start=start,
                    manifest=manifest, expected_languages={"eng_Latn"})

    def test_one_shot_claim_is_written_before_optimizer_and_blocks_retry(self) -> None:
        provenance = {"source_sha256": "source"}
        starts = [{"start_index": index, "start_id": f"basin:{index}",
            "kind": "basin", "values": [0.2]} for index in range(3)]
        plan = {
            "numerical_provenance": provenance,
            "basin_manifest": {"path": "/basin", "file_sha256": "m-file",
                "manifest_sha256": "manifest"},
            "scientific_contract": {"contract": "same"},
            "starts": starts,
            "strict_settings": {"ftol": STRICT_FTOL, "gtol": STRICT_GTOL,
                "maximum_iterations": STRICT_MAX_ITERATIONS},
            "amendment_source": {"path": "/runner", "file_sha256": "runner"},
            "consumer_source": {"path": "/consumer", "file_sha256": "consumer"},
            "output_root": "/output", "plan_sha256": "p" * 64,
        }
        manifest = {
            "provenance": provenance,
            "fit": {"model": "M6", "delta": None, "bounds": [],
                "explicit_starts": [{key: item[key]
                    for key in ("start_id", "kind", "values")} for item in starts]},
        }
        thread = {name: "1" for name in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS")}
        scheduler = {
            "SLURM_JOB_ID": "42", "SLURM_ARRAY_JOB_ID": "42",
            "SLURM_ARRAY_TASK_ID": "0", "SLURM_ARRAY_TASK_COUNT": "3",
            "SLURM_ARRAY_TASK_MIN": "0", "SLURM_ARRAY_TASK_MAX": "2",
            "SLURM_ARRAY_TASK_STEP": "1", "SLURM_CPUS_PER_TASK": "1",
            "SLURM_RESTART_COUNT": "0",
        }
        order: list[str] = []
        claim_path = Path("/tmp/m6-amendment-test-claim")
        task_path = Path("/tmp/m6-amendment-test-task")

        def write_once(path, _payload):
            order.append("claim" if path == claim_path else "task")
            return True

        def optimize(*_args, **_kwargs):
            order.append("optimizer")
            return object()

        common = (
            patch("multilingual_megatron.experiments.thesis.stage1_fit."
                "m6_nested_amendment._load_plan", return_value=plan),
            patch("multilingual_megatron.experiments.thesis.stage1_fit."
                "m6_nested_amendment._thread_environment", return_value=thread),
            patch("multilingual_megatron.experiments.thesis.stage1_fit."
                "m6_nested_amendment._scheduler_environment", return_value=scheduler),
            patch("multilingual_megatron.experiments.thesis.stage1_fit."
                "m6_nested_amendment.runtime_provenance", return_value=provenance),
            patch("multilingual_megatron.experiments.thesis.stage1_fit."
                "m6_nested_amendment.load_manifest", return_value=manifest),
            patch("multilingual_megatron.experiments.thesis.stage1_fit."
                "m6_nested_amendment.load_problem",
                return_value=SimpleNamespace(language_ids=("eng_Latn",))),
            patch("multilingual_megatron.experiments.thesis.stage1_fit."
                "m6_nested_amendment._scientific_contract",
                return_value=plan["scientific_contract"]),
            patch("multilingual_megatron.experiments.thesis.stage1_fit."
                "m6_nested_amendment._claim_path", return_value=claim_path),
            patch("multilingual_megatron.experiments.thesis.stage1_fit."
                "m6_nested_amendment._task_path", return_value=task_path),
            patch("multilingual_megatron.experiments.thesis.stage1_fit."
                "m6_nested_amendment._binding", return_value={"bound": True}),
            patch("multilingual_megatron.experiments.thesis.stage1_fit."
                "m6_nested_amendment._fit_record", return_value={"success": True}),
            patch("multilingual_megatron.experiments.thesis.stage1_fit."
                "m6_nested_amendment._validate_record"),
        )
        with common[0], common[1], common[2], common[3], common[4], common[5], \
                common[6], common[7], common[8], common[9], common[10], common[11], \
                patch("multilingual_megatron.experiments.thesis.stage1_fit."
                    "m6_nested_amendment.write_json_once", side_effect=write_once), \
                patch("multilingual_megatron.experiments.thesis.stage1_fit."
                    "m6_nested_amendment.run_projected_start", side_effect=optimize):
            run_task(Path("/plan"), 0)
        self.assertEqual(order, ["claim", "optimizer", "task"])

        with common[0], common[1], common[2], common[3], common[4], common[5], \
                common[6], common[7], common[8], common[9], common[10], common[11], \
                patch("multilingual_megatron.experiments.thesis.stage1_fit."
                    "m6_nested_amendment.write_json_once", return_value=False), \
                patch("multilingual_megatron.experiments.thesis.stage1_fit."
                    "m6_nested_amendment.run_projected_start") as optimizer:
            with self.assertRaises(M6NestedAmendmentError):
                run_task(Path("/plan"), 0)
        optimizer.assert_not_called()

    def test_original_checks_lock_the_observed_one_of_three_basin_failure(self) -> None:
        retained = {"objective": 1.0}
        records = [{"start_index": index, "start_id": f"start-{index}",
            "success": True, "coordinates": [0.0], "objective": 1.0}
            for index in range(3)]
        predictions = [np.asarray([0.0]), np.asarray([0.0]),
            np.asarray([2.0 * PREDICTION_ABSOLUTE_TOLERANCE]),
            np.asarray([3.0 * PREDICTION_ABSOLUTE_TOLERANCE])]
        with patch(
                "multilingual_megatron.experiments.thesis.stage1_fit."
                "m6_nested_amendment.nested._records", return_value=records), \
                patch(
                    "multilingual_megatron.experiments.thesis.stage1_fit."
                    "m6_nested_amendment.nested._record_prediction",
                    side_effect=predictions):
            checks = _original_checks(retained=retained, base_manifest={},
                basin_result={}, basin_manifest={})
        self.assertEqual([item["equivalent"] for item in checks],
            [True, False, False])

    def test_plan_rejects_any_strict_setting_change_before_execution(self) -> None:
        changed = {
            "schema_version": "stage1_m6_nested_basin_amendment_plan/v1",
            "protocol": "stage1_m6_nested_one_cell_strict_basin/v1",
            "status": "planned",
            "target": {"model": TARGET_MODEL, "cell": TARGET_CELL},
            "strict_settings": {"ftol": STRICT_FTOL, "gtol": 1e-7,
                "maximum_iterations": STRICT_MAX_ITERATIONS},
            "equivalence_thresholds": {"relative_objective": 1e-6,
                "maximum_absolute_prediction": PREDICTION_ABSOLUTE_TOLERANCE},
            "starts": [{}, {}, {}],
        }
        with patch(
                "multilingual_megatron.experiments.thesis.stage1_fit."
                "m6_nested_amendment._sealed", return_value=changed):
            with self.assertRaises(M6NestedAmendmentError):
                _load_plan(Path("/not-read"))


if __name__ == "__main__":
    unittest.main()
