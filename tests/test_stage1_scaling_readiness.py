from __future__ import annotations

import json
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from multilingual_megatron.experiments.thesis.d_v1_readiness import (  # noqa: E402
    check_evidence,
)
from multilingual_megatron.experiments.thesis.d_v1_spec import (  # noqa: E402
    DSpecValidationError,
    validate_d_v1_spec,
)
from multilingual_megatron.experiments.thesis.stage1_scaling_readiness import (  # noqa: E402
    SIMULATION_SCHEMA,
    ReadinessError,
    build_cd_dataset,
    evaluate_simulation_gates,
    load_receipt,
    main,
    seal_receipt,
)


class Stage1ScalingReadinessTest(unittest.TestCase):
    def test_receipt_self_hash_detects_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "receipt.json"
            payload = seal_receipt({"schema": SIMULATION_SCHEMA, "passed": True})
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertTrue(load_receipt(path, schema=SIMULATION_SCHEMA)["passed"])
            payload["passed"] = False
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ReadinessError):
                load_receipt(path, schema=SIMULATION_SCHEMA)

    def test_simulation_gate_requires_exactly_100_replicates(self) -> None:
        replicates = 10
        scenarios = {
            name: {
                "selection_counts": {
                    "nd_baseline": replicates if name == "m0" else 0,
                    "moe_language_count": replicates if name in {"m1", "weak_m2"} else 0,
                    "expert_language_interaction": replicates if name == "strong_m2" else 0,
                },
                "m2_selected_with_negative_phi1": replicates if name == "strong_m2" else 0,
                "ad_m2_selected_with_negative_phi1": replicates if name == "strong_m2" else 0,
                "cd_frozen_to_oracle_rmse_ratios": [1.0] * replicates,
            }
            for name in ("m0", "m1", "weak_m2", "strong_m2", "misspecified")
        }
        scenarios["misspecified"]["selection_counts"]["moe_language_count"] = replicates
        gates = evaluate_simulation_gates(
            replicates=replicates,
            scenarios=scenarios,
            optimizer={"success_rate": 1.0, "boundary_rate": 0.0},
        )
        self.assertFalse(gates["passed"])
        self.assertFalse(gates["checks"]["exactly_100_replicates"])

    def test_failed_simulation_cannot_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            simulation = root / "simulation.json"
            simulation.write_text(
                json.dumps(seal_receipt({"schema": SIMULATION_SCHEMA, "passed": False})),
                encoding="utf-8",
            )
            with self.assertRaises(ReadinessError):
                main(
                    [
                        "freeze",
                        "--ab-result-root", str(root / "ab"),
                        "--corpus-root", str(root / "corpus"),
                        "--fit-artifact", str(root / "fit.json"),
                        "--simulation-receipt", str(simulation),
                        "--output", str(root / "freeze.json"),
                    ]
                )

    def test_real_cd_ingest_rejects_synthetic_paths_before_read(self) -> None:
        with self.assertRaises(ReadinessError):
            build_cd_dataset(
                c_result_root=Path("synthetic-c"),
                d_result_root=Path("real-d"),
                corpus_root=Path("corpus"),
                c_spec=Path("c.json"),
                d_spec=Path("d.json"),
            )

    def test_d_spec_is_valid_and_evidence_check_fails_closed(self) -> None:
        spec = REPO_ROOT / "configs/scaling_law/multilingual_moe_d_v1/study_spec.json"
        validate_d_v1_spec(repo_root=REPO_ROOT, spec_path=spec)
        with tempfile.TemporaryDirectory() as temporary:
            result = check_evidence(spec_path=spec, control_root=Path(temporary))
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(result["production_generation_enabled"])
        self.assertGreaterEqual(len(result["errors"]), 1)

    def test_d_spec_refuses_silent_production_enablement(self) -> None:
        spec = REPO_ROOT / "configs/scaling_law/multilingual_moe_d_v1/study_spec.json"
        payload = json.loads(spec.read_text(encoding="utf-8"))
        payload["execution_policy"]["production_generation_enabled"] = True
        with tempfile.TemporaryDirectory() as temporary:
            candidate = Path(temporary) / "study_spec.json"
            payload["inherits"]["spec_path"] = str(
                REPO_ROOT / "configs/scaling_law/multilingual_moe_ab_v2/study_spec.json"
            )
            candidate.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(DSpecValidationError):
                validate_d_v1_spec(repo_root=REPO_ROOT, spec_path=candidate)

    def test_d_evidence_check_covers_every_gate(self) -> None:
        spec = REPO_ROOT / "configs/scaling_law/multilingual_moe_d_v1/study_spec.json"
        contract = json.loads(spec.read_text(encoding="utf-8"))["execution_policy"]
        with tempfile.TemporaryDirectory() as temporary:
            control = Path(temporary)
            sentinel_rows = {
                item["id"]: {"status": "complete"}
                for item in contract["required_sentinels"]
            }
            for item in contract["required_long_throughput_probes"]:
                sentinel_rows[item["id"]] = {
                    "status": "complete",
                    "sentinel_health": {
                        "status": "ok",
                        "metrics": {
                            "steps_counted": 32,
                            "median_tokens_per_second": 100000.0,
                            "mean_mfu_pct_of_peak": 25.0,
                            "step_time_cv_pct": 1.0,
                            "median_step_ms": 1000.0,
                            "p99_step_ms": 1100.0,
                            "max_reserved_gb": 80.0,
                            "max_vram_used_pct": 85.0,
                            "max_dropped_assignment_rate": 0.0,
                            "max_tokens_with_zero_kept_experts": 0.0,
                        },
                    },
                }
            outputs = {
                "sentinel_gate": control / "sentinel_gate.json",
                "fixed_lr_schedule_gate": control / "fixed_lr_schedule_gate.json",
                "storage_preflight": control / "storage_preflight.json",
            }
            payloads = {
                "sentinel_gate": {
                    "status": "ok",
                    "errors": [],
                    "sentinels": sentinel_rows,
                    "integration_evaluations": {
                        item: {"tokens_per_second": 100000.0}
                        for item in contract["required_evaluator_sentinels"]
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
                    "storage_estimate": contract["required_storage_gate"],
                },
            }
            for name, path in outputs.items():
                path.write_text(json.dumps(payloads[name]), encoding="utf-8")
            cost = {
                "go_no_go": "go",
                "gpu_hour_limit": 10000.0,
                "worst_case_estimated_gpu_hours": 10.0,
            }
            (control / "gpu_hour_estimate.json").write_text(
                json.dumps(cost), encoding="utf-8"
            )
            manifest = {
                "schema_version": 1,
                "study_id": "multilingual_moe_d_v1",
                "production_generation_enabled": False,
                "repo_root": str(control),
                "output_root": str(control.parent),
                "fixed_input_sha256": {},
                "gpu_hour_estimate": cost,
                "jobs": [
                    {
                        "job_id": name,
                        "outputs": [str(path.resolve())],
                    }
                    for name, path in outputs.items()
                ],
            }
            manifest["manifest_sha256"] = hashlib.sha256(
                json.dumps(
                    manifest,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode("utf-8")
            ).hexdigest()
            (control / "launch_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            receipts = control / "receipts"
            receipts.mkdir()
            for name, path in outputs.items():
                receipt = {
                    "schema_version": 1,
                    "manifest_sha256": manifest["manifest_sha256"],
                    "job_id": name,
                    "array_task_id": None,
                    "status": "complete",
                    "output_sha256": {
                        str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                    },
                    "details": {},
                }
                receipt["receipt_sha256"] = hashlib.sha256(
                    json.dumps(
                        receipt,
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                    ).encode("utf-8")
                ).hexdigest()
                (receipts / f"{name}.json").write_text(
                    json.dumps(receipt), encoding="utf-8"
                )
            result = check_evidence(spec_path=spec, control_root=control)
        self.assertEqual(result["status"], "ready_for_measured_runtime_promotion")
        self.assertFalse(result["production_generation_enabled"])


if __name__ == "__main__":
    unittest.main()
