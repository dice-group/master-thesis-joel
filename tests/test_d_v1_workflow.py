from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from multilingual_megatron.experiments.scaling.stage1_training.d_v1 import workflow
from multilingual_megatron.experiments.scaling.ab_v2.common import (
    _file_sha256,
    _load_object,
    _payload_sha256,
    _submission_phase,
)
from multilingual_megatron.experiments.scaling.ab_v2.contract import (
    _parse_slurm_duration,
)
from multilingual_megatron.experiments.scaling.ab_v2.training import (
    _assert_clean_training_profile,
    _training_overrides,
)
from multilingual_megatron.experiments.scaling.ab_v2.variant import variant_scope
from multilingual_megatron.experiments.scaling.stage1_training.d_v1.readiness import DReadinessError
from multilingual_megatron.experiments.scaling.stage1_training.d_v1.readiness import _cost_only_spec_amendment
from multilingual_megatron.experiments.scaling.stage1_training.d_v1.readiness import _long_probe_errors
from multilingual_megatron.experiments.scaling.stage1_training.d_v1.readiness import _spec_plan
from multilingual_megatron.experiments.scaling.stage1_training.d_v1.readiness import promote_runtime
from multilingual_megatron.experiments.scaling.stage1_training.d_v1.readiness import validate_runtime_promotion


REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC = REPO_ROOT / workflow.DEFAULT_SPEC
PROBE_RUNTIME = REPO_ROOT / workflow.DEFAULT_RUNTIME


def _write_report(path: Path, *, gbs: int, rate: float) -> dict[str, str]:
    payload = {
        "schema_version": 1,
        "status": "complete",
        "global_batch_size": gbs,
        "rows": [
            {
                "status": "complete",
                "ladder": "D",
                "experts": experts,
                "GBS": gbs,
                "median_tokens_per_second": rate,
            }
            for experts in (1, 4, 16, 32)
        ],
    }
    payload["payload_sha256"] = _payload_sha256(payload)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return {
        "report": str(path),
        "file_sha256": _file_sha256(path),
        "payload_sha256": payload["payload_sha256"],
        "contract": "unit-test complete direct D evidence",
    }


class DV1WorkflowTest(unittest.TestCase):
    def test_cost_amendment_is_cost_only(self) -> None:
        launch = json.loads(SPEC.read_text(encoding="utf-8"))
        launch["execution_policy"]["gpu_hour_limit"] = 2500.0
        launch["execution_policy"]["gpu_hour_limit_amendment"] = "base"
        amended = json.loads(SPEC.read_text(encoding="utf-8"))
        self.assertEqual(
            _cost_only_spec_amendment(
                launch_spec=launch,
                amended_spec=amended,
            )[:2],
            (2500.0, 3200.0),
        )
        amended["axes"]["K"] = [1]
        with self.assertRaisesRegex(DReadinessError, "beyond"):
            _cost_only_spec_amendment(
                launch_spec=launch,
                amended_spec=amended,
            )

    def test_scoped_gbs32_periodic_cv_amendments(self) -> None:
        plan = _spec_plan(SPEC)

        def health(cv: float) -> dict[str, object]:
            return {
                "status": "complete",
                "sentinel_health": {
                    "status": "ok",
                    "metrics": {
                        "steps_counted": 32,
                        "median_tokens_per_second": 230_000.0,
                        "mean_mfu_pct_of_peak": 19.0,
                        "step_time_cv_pct": cv,
                        "median_step_ms": 285.0,
                        "p99_step_ms": 337.0,
                        "max_reserved_gb": 70.0,
                        "max_vram_used_pct": 85.0,
                        "max_dropped_assignment_rate": 0.0,
                        "max_tokens_with_zero_kept_experts": 0.0,
                    },
                },
            }

        rows = {
            item["id"]: health(
                {
                    "sentinel_long_gbs32_d_e16_k050_gbs32": 6.3,
                    "sentinel_long_gbs32_d_e32_k050_gbs32": 8.6,
                }.get(item["id"], 4.0)
            )
            for item in plan["required_long_throughput_probes"]
        }
        self.assertEqual(
            _long_probe_errors(plan=plan, sentinel={"sentinels": rows}),
            [],
        )
        rows["sentinel_long_gbs32_d_e16_k050_gbs32"] = health(8.1)
        self.assertIn(
            "sentinel_long_gbs32_d_e16_k050_gbs32 step-time CV is not below 8%",
            _long_probe_errors(plan=plan, sentinel={"sentinels": rows}),
        )
        rows["sentinel_long_gbs32_d_e16_k050_gbs32"] = health(6.3)
        rows["sentinel_long_gbs32_d_e32_k050_gbs32"] = health(10.1)
        self.assertIn(
            "sentinel_long_gbs32_d_e32_k050_gbs32 step-time CV is not below 10%",
            _long_probe_errors(plan=plan, sentinel={"sentinels": rows}),
        )

    def test_probe_runtime_matches_d_cuda_graph_contract(self) -> None:
        runtime = _load_object(PROBE_RUNTIME)
        expected = {str(experts): "none" for experts in (1, 4, 16, 32)}
        self.assertEqual(
            runtime["training"]["cuda_graph_impl_by_experts"], expected
        )
        for experts in (1, 4, 16, 32):
            with variant_scope(workflow.D_VARIANT):
                overrides = _training_overrides(
                    experts=experts,
                    peak_lr=2.0e-4,
                    model_seed=1234,
                    tokenizer_model=Path("tokenizer.model"),
                )
            self.assertIn("model.cuda_graph_impl=none", overrides)
            profile = {
                "runtime": {"env": runtime["training"]["runtime_env"]},
                "training": {"overrides": overrides},
            }
            _assert_clean_training_profile(
                profile,
                experts=experts,
                runtime=runtime,
            )

    def test_probe_manifest_is_probe_only_and_uses_four_gpu_e32(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest = workflow.build_manifest(
                spec_path=SPEC,
                runtime_path=PROBE_RUNTIME,
                output_root=Path(temporary) / "probe",
            )
        self.assertFalse(manifest["production_generation_enabled"])
        self.assertEqual(manifest["role_counts"]["production_trunks"], 0)
        self.assertEqual(manifest["role_counts"]["production_branches"], 0)
        sentinels = [
            row for row in manifest["jobs"] if row["action"] == "training_sentinel"
        ]
        self.assertEqual(len(sentinels), 18)
        self.assertEqual(
            sum(
                row["arguments"]["sentinel_kind"].startswith("long_gbs")
                for row in sentinels
            ),
            12,
        )
        self.assertTrue(
            all(row["resource"] == "h100_4" for row in sentinels if row["arguments"]["experts"] == 32)
        )
        self.assertEqual(manifest["walltime_contract"]["assigned_gpu_jobs"], 24)
        for row in manifest["jobs"]:
            if "predicted_wall_hours" in row:
                requested = _parse_slurm_duration(row["slurm_time_limit"])
                self.assertGreaterEqual(
                    requested,
                    (row["predicted_wall_hours"] + 96.0) * 3600,
                )
        self.assertLess(
            manifest["storage_estimate"]["required_available_bytes_at_preflight"],
            10 * 1024**4,
        )

    def test_reservation_tail_time_min_keeps_large_requested_limits(self) -> None:
        runtime = _load_object(PROBE_RUNTIME)
        runtime["scheduling"]["reservation_tail_time_min"] = True
        runtime["scheduling"]["training_time_min_safety_margin_hours"] = 1.0
        runtime["scheduling"]["evaluation_time_min_safety_margin_hours"] = 1.0
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runtime_path = root / "runtime.json"
            runtime.pop("inherits", None)
            runtime_path.write_text(json.dumps(runtime) + "\n", encoding="utf-8")
            manifest = workflow.build_manifest(
                spec_path=SPEC,
                runtime_path=runtime_path,
                output_root=root / "probe",
            )
        contract = manifest["walltime_contract"]
        self.assertTrue(contract["reservation_tail_time_min"])
        self.assertEqual(contract["training_time_min_safety_margin_hours"], 1.0)
        for row in manifest["jobs"]:
            if "predicted_wall_hours" not in row:
                continue
            requested = _parse_slurm_duration(row["slurm_time_limit"])
            minimum = _parse_slurm_duration(row["slurm_time_min"])
            self.assertGreaterEqual(
                requested,
                (row["predicted_wall_hours"] + 96.0) * 3600,
            )
            self.assertGreaterEqual(
                minimum,
                (row["predicted_wall_hours"] + 1.0) * 3600,
            )

    def test_production_manifest_has_two_storage_gated_waves(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runtime = _load_object(PROBE_RUNTIME)
            runtime["probe_only_unmeasured"] = False
            runtime["output_root"] = str(root / "production")
            runtime["gpu_hour_limit"] = 2500.0
            runtime["throughput_tokens_per_second"] = {
                "D": {str(experts): 250000.0 for experts in (1, 4, 16, 32)}
            }
            runtime["training_throughput_tokens_per_second_by_global_batch_size"] = {
                str(gbs): {
                    "D": {str(experts): 250000.0 for experts in (1, 4, 16, 32)}
                }
                for gbs in (32, 64, 128)
            }
            runtime["evaluation_throughput_tokens_per_second"] = {
                "D": {str(experts): 500000.0 for experts in (1, 4, 16, 32)}
            }
            reports = {
                f"GBS{gbs}": _write_report(
                    root / f"gbs{gbs}.json", gbs=gbs, rate=250000.0
                )
                for gbs in (32, 64, 128)
            }
            runtime["performance_budget"] = {
                "training_noncheckpoint_overhead_seconds_per_job": 120.0,
                "checkpoint_overhead_seconds": {"D": 90.0},
                "evaluation_setup_seconds": {"D": 8.0},
                "evaluation_residual_seconds_per_language": {"D": 1.5},
                "training_throughput_evidence": reports,
            }
            promotion = root / "promotion.json"
            promotion.write_text("{}\n", encoding="utf-8")
            runtime["production_promotion_receipt_path"] = str(promotion)
            runtime_path = root / "runtime.json"
            runtime_path.write_text(json.dumps(runtime) + "\n", encoding="utf-8")
            manifest = workflow.build_manifest(
                spec_path=SPEC,
                runtime_path=runtime_path,
                output_root=root / "production",
                skip_promotion_validation=True,
            )

        self.assertTrue(manifest["production_generation_enabled"])
        self.assertEqual(manifest["role_counts"]["production_trunks"], 16)
        self.assertEqual(manifest["role_counts"]["production_branches"], 112)
        self.assertEqual(manifest["role_counts"]["production_evaluations"], 112)
        self.assertEqual(manifest["role_counts"]["fixed_lr_schedule_probes"], 0)
        self.assertFalse(
            any(
                _submission_phase(row)
                in {"sentinel", "lr_verification"}
                for row in manifest["jobs"]
            )
        )
        self.assertEqual(
            manifest["staged_submission"]["phase_submit_slots"]["sentinel"], 0
        )
        self.assertEqual(
            manifest["staged_submission"]["phase_submit_slots"]["lr_verification"], 0
        )
        self.assertEqual([row["wave"] for row in manifest["production_waves"]], ["d1", "d2"])
        by_id = {row["job_id"]: row for row in manifest["jobs"]}
        self.assertEqual(
            by_id["prod_trunk_d_e1_k001"]["dependencies"],
            ["data_megatron_reader_smoke"],
        )
        self.assertEqual(
            by_id["prod_trunk_d_e32_k012"]["dependencies"],
            ["retention_prune_d1"],
        )
        self.assertEqual(
            by_id["retention_prune_d2"]["dependencies"], ["wave_summary_d2"]
        )
        self.assertLess(
            manifest["storage_estimate"]["required_available_bytes_at_preflight"],
            25 * 1024**4,
        )
        self.assertLessEqual(
            manifest["gpu_hour_estimate"]["worst_case_estimated_gpu_hours"],
            2500.0,
        )

    def test_measured_probe_promotion_unlocks_hash_bound_production(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            probe_root = root / "probe"
            manifest = workflow.build_manifest(
                spec_path=SPEC,
                runtime_path=PROBE_RUNTIME,
                output_root=probe_root,
            )
            control = probe_root / "control"
            control.mkdir(parents=True)
            (control / "launch_manifest.json").write_text(
                json.dumps(manifest) + "\n", encoding="utf-8"
            )
            contract = json.loads(SPEC.read_text(encoding="utf-8"))[
                "execution_policy"
            ]
            sentinels = {
                item["id"]: {"status": "complete"}
                for item in contract["required_sentinels"]
            }
            for item in contract["required_long_throughput_probes"]:
                sentinels[item["id"]] = {
                    "status": "complete",
                    "sentinel_health": {
                        "status": "ok",
                        "log_sha256": "a" * 64,
                        "metrics": {
                            "steps_counted": 32,
                            "median_tokens_per_second": 500_000.0,
                            "mean_mfu_pct_of_peak": 25.0,
                            "step_time_cv_pct": 1.0,
                            "median_step_ms": 250.0,
                            "p99_step_ms": 275.0,
                            "max_reserved_gb": 80.0,
                            "max_vram_used_pct": 85.0,
                            "max_dropped_assignment_rate": 0.0,
                            "max_tokens_with_zero_kept_experts": 0.0,
                        },
                    },
                }
            payloads = {
                "sentinel_gate": {
                    "status": "ok",
                    "errors": [],
                    "sentinels": sentinels,
                    "integration_evaluations": {
                        job_id: {
                            "tokens_per_second": 500_000.0,
                            "setup_seconds": 8.0,
                            "residual_per_language_seconds": 1.5,
                        }
                        for job_id in contract["required_evaluator_sentinels"]
                    },
                },
                "fixed_lr_schedule_gate": {
                    "status": "ready",
                    "errors": [],
                    "results": {
                        item["id"]: {"status": "complete"}
                        for item in contract["required_fixed_lr_probes"]
                    },
                },
                "storage_preflight": {
                    "status": "ok",
                    "errors": [],
                    "storage_estimate": manifest["storage_estimate"],
                },
            }
            jobs = {row["job_id"]: row for row in manifest["jobs"]}
            receipts = control / "receipts"
            receipts.mkdir()
            for job_id, payload in payloads.items():
                output = Path(jobs[job_id]["outputs"][0])
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(payload) + "\n", encoding="utf-8")
                receipt = {
                    "schema_version": 1,
                    "manifest_sha256": manifest["manifest_sha256"],
                    "job_id": job_id,
                    "array_task_id": None,
                    "status": "complete",
                    "output_sha256": {
                        str(output): _file_sha256(output)
                    },
                    "details": {},
                }
                receipt["receipt_sha256"] = _payload_sha256(receipt)
                (receipts / f"{job_id}.json").write_text(
                    json.dumps(receipt) + "\n", encoding="utf-8"
                )
            (control / "gpu_hour_estimate.json").write_text(
                json.dumps(manifest["gpu_hour_estimate"]) + "\n", encoding="utf-8"
            )

            runtime_path = root / "production_runtime.json"
            promotion_path = root / "promotion.json"
            production_root = root / "production"
            promotion = promote_runtime(
                spec_path=SPEC,
                control_root=control,
                runtime_output=runtime_path,
                promotion_output=promotion_path,
                production_output_root=production_root,
            )
            self.assertEqual(promotion["status"], "ready")
            validate_runtime_promotion(
                runtime_path=runtime_path,
                receipt_path=promotion_path,
            )
            production = workflow.build_manifest(
                spec_path=SPEC,
                runtime_path=runtime_path,
                output_root=production_root,
            )
            self.assertTrue(production["production_generation_enabled"])
            self.assertEqual(production["role_counts"]["production_trunks"], 16)
            self.assertEqual(
                production["role_counts"]["fixed_lr_schedule_probes"], 0
            )
            self.assertEqual(
                {
                    _submission_phase(row)
                    for row in production["jobs"]
                }.intersection({"sentinel", "lr_verification"}),
                set(),
            )


if __name__ == "__main__":
    unittest.main()
