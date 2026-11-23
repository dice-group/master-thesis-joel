from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from multilingual_megatron.experiments.studies.ab_v2.artifacts import (
    _declared_output_hashes,
    _quarantine_retry_owned_outputs,
    _record_source_drift_advisory,
    _run_storage_preflight,
    _verified_receipt_evidence,
    _write_receipt,
)
from multilingual_megatron.experiments.studies.ab_v2.artifact_data import (
    _guard_sealed_corpus_retry,
    _run_megatron_data_smoke,
    _verify_data_artifact_seal,
    _write_data_artifact_seal,
)
from multilingual_megatron.experiments.studies.ab_v2.common import (
    RECOVERY_AUTHORIZATION_ENV,
    RECOVERY_AUTHORIZATION_SHA256_ENV,
    WorkflowError,
    _learning_rate_prescription,
    _load_object,
    _payload_sha256,
    _prescribed_peak_learning_rate,
    _recovery_authorization,
    _validate_recovery_job_authorization,
)
from multilingual_megatron.experiments.studies.ab_v2.estimates import (
    _expected_wsd_branch_endpoint,
    _training_work_segments_for_job,
)
from multilingual_megatron.experiments.studies.ab_v2.gate_evaluation import _metric_from_eval
from multilingual_megatron.experiments.studies.ab_v2.gate_lr_diagnostics import (
    _analyze_lr_diagnostic_rows,
)
from multilingual_megatron.experiments.studies.ab_v2.gate_lr_schedule import (
    _run_prescribed_lr_schedule_gate,
)
from multilingual_megatron.experiments.studies.ab_v2.gate_retention import (
    _run_checkpoint_prune,
)
from multilingual_megatron.experiments.studies.ab_v2.gate_sentinel import (
    _measured_sentinel_projection,
    _run_sentinel_gate,
)
from multilingual_megatron.experiments.studies.ab_v2.jobs import (
    _training_contract_arguments,
)
from multilingual_megatron.experiments.studies.ab_v2.policy import AB_VARIANT
from multilingual_megatron.experiments.studies.ab_v2.runner import (
    _direct_command,
    _run_presplit_tokenization,
)
from multilingual_megatron.experiments.studies.ab_v2.scheduler import (
    _job_env,
)
from multilingual_megatron.experiments.studies.ab_v2.scheduler_accounting import (
    _array_accounting_rollup,
    _parse_sacct_output,
    _query_states,
)
from multilingual_megatron.experiments.studies.ab_v2.scheduler_replan import (
    _archive_terminal_pre_gpu_attempt_for_replan,
    _archive_terminal_sentinel_startup_attempt_for_replan,
)
from multilingual_megatron.experiments.studies.ab_v2.training import (
    _branch_parent_for_horizon,
    _execute_sentinel_profile,
    build_workflow_evaluation_spec,
)
from multilingual_megatron.experiments.studies.ab_v2.training_health import (
    _parse_sentinel_health,
    _resolve_segment_plan_path,
)
from multilingual_megatron.experiments.studies.ab_v2.training_profile import (
    _peak_lr_for_job,
    _profile_payload,
)
from multilingual_megatron.experiments.studies.ab_v2.variant import variant_scope
from multilingual_megatron.experiments.studies.ab_v2.workflow import (
    DEFAULT_RUNTIME,
    DEFAULT_SPEC,
    Paths,
    build_manifest,
    execute_job,
    plan_workflow,
    reconcile_workflow,
    submit_workflow,
    validate_manifest,
)
from multilingual_megatron.pipeline.stages.final_loss.per_language_checkpoint_eval import (
    load_evaluation_spec,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_RUNTIME = _load_object(REPO_ROOT / DEFAULT_RUNTIME)
FROZEN_SPEC = _load_object(REPO_ROOT / DEFAULT_SPEC)
FROZEN_DATA_ENV = FROZEN_RUNTIME["data"]["runtime_env"]
FROZEN_BRIDGE_PYTHON = FROZEN_RUNTIME["bridge_python_executable"]
FROZEN_LR_PRESCRIPTION = _learning_rate_prescription(
    FROZEN_SPEC
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_fresh_runtime(root: Path) -> Path:
    runtime = _load_object(REPO_ROOT / DEFAULT_RUNTIME)
    runtime["data"]["mode"] = "fresh"
    runtime["data"].pop("adoption_predecessor_root", None)
    path = root / "fresh_runtime.json"
    path.write_text(json.dumps(runtime, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _write_test_receipt(
    root: Path,
    *,
    manifest_sha256: str,
    job_id: str,
    status: str,
    output_hashes: dict[str, str],
    array_task_id: str | None = None,
) -> Path:
    suffix = f".{array_task_id}" if array_task_id is not None else ""
    path = root / "control" / "receipts" / f"{job_id}{suffix}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "manifest_sha256": manifest_sha256,
        "job_id": job_id,
        "slurm_job_id": "test",
        "array_task_id": array_task_id,
        "status": status,
        "output_sha256": output_hashes,
        "details": {},
    }
    payload["receipt_sha256"] = _payload_sha256(payload)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    return path


class AbV2WorkflowTest(unittest.TestCase):
    def test_source_code_drift_is_recorded_but_does_not_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = build_manifest(
                spec_path=REPO_ROOT / DEFAULT_SPEC,
                runtime_path=REPO_ROOT / DEFAULT_RUNTIME,
                output_root=root / "workflow",
            )
            source_path = next(
                path
                for path in manifest["fixed_input_sha256"]
                if path.endswith("/ab_v2/artifacts.py")
            )
            manifest["fixed_input_sha256"][source_path] = "7" * 64
            candidate = dict(manifest)
            candidate.pop("manifest_sha256")
            manifest["manifest_sha256"] = _payload_sha256(candidate)

            validation = validate_manifest(manifest)

            self.assertEqual(
                validation["source_drift_policy"],
                "record_and_continue_never_blocks_execution",
            )
            self.assertEqual(len(validation["source_drift_advisories"]), 1)
            self.assertEqual(
                validation["source_drift_advisories"][0]["path"], source_path
            )
            with patch(
                "multilingual_megatron.experiments.studies.ab_v2.artifacts._git_provenance",
                return_value={"status": "test"},
            ):
                receipt = _record_source_drift_advisory(
                    manifest,
                    validation,
                    job_id="test_source_drift",
                )
            self.assertIsNotNone(receipt)
            payload = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(
                payload["policy"], "record_and_continue_never_blocks_execution"
            )
            self.assertEqual(payload["source_drift"][0]["path"], source_path)

    def _legacy_recovery_fixture(
        self, root: Path
    ) -> tuple[dict[str, object], Path, dict[str, object]]:
        manifest = build_manifest(
            spec_path=REPO_ROOT / DEFAULT_SPEC,
            runtime_path=REPO_ROOT / DEFAULT_RUNTIME,
            output_root=root / "workflow",
        )
        workflow_path = "src/multilingual_megatron/experiments/studies/ab_v2/workflow.py"
        launch_sha = "1" * 64
        execution_sha = _sha(REPO_ROOT / workflow_path)
        manifest["fixed_input_sha256"][workflow_path] = launch_sha
        manifest["git_provenance"]["orchestration_repo"]["commit"] = "2" * 40
        candidate = dict(manifest)
        candidate.pop("manifest_sha256")
        manifest["manifest_sha256"] = _payload_sha256(candidate)
        execution_provenance = {
            "orchestration_repo": {
                "root": "/recovery",
                "commit": "3" * 40,
                "tracked_diff_sha256": hashlib.sha256(b"").hexdigest(),
            },
            "megatron_bridge_submodule": {
                "root": "/recovery/external/Megatron-Bridge",
                "commit": "4" * 40,
                "tracked_diff_sha256": hashlib.sha256(b"").hexdigest(),
            },
        }
        diff_identity = {
            "base_commit": "2" * 40,
            "head_commit": "3" * 40,
            "name_status_sha256": "5" * 64,
            "binary_diff_sha256": "6" * 64,
            "changed_paths": [
                {"status": "M", "path": workflow_path},
            ],
        }
        authorization: dict[str, object] = {
            "schema_version": 1,
            "kind": "legacy_c_v1_k200_provenance_recovery",
            "status": "authorized",
            "manifest_sha256": manifest["manifest_sha256"],
            "study_id": manifest["study_id"],
            "launch_git_provenance": manifest["git_provenance"],
            "execution_git_provenance": execution_provenance,
            "execution_diff": diff_identity,
            "allowed_fixed_input_changes": {
                workflow_path: {
                    "launch_sha256": launch_sha,
                    "execution_sha256": execution_sha,
                }
            },
            "allowed_job_ids": [manifest["jobs"][0]["job_id"]],
        }
        authorization["authorization_sha256"] = _payload_sha256(authorization)
        path = root / "authorization.json"
        path.write_text(json.dumps(authorization, sort_keys=True) + "\n", encoding="utf-8")
        return manifest, path, {
            "execution_provenance": execution_provenance,
            "diff_identity": diff_identity,
        }

    def test_legacy_recovery_authorization_is_exact_and_job_scoped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest, path, expected = self._legacy_recovery_fixture(Path(tmp))
            env = {
                RECOVERY_AUTHORIZATION_ENV: str(path),
                RECOVERY_AUTHORIZATION_SHA256_ENV: _sha(path),
            }
            with (
                patch.dict(os.environ, env, clear=False),
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.common._git_provenance",
                    return_value=expected["execution_provenance"],
                ),
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.common._git_diff_identity",
                    return_value=expected["diff_identity"],
                ),
            ):
                self.assertGreater(validate_manifest(manifest)["jobs"], 0)
                allowed = str(manifest["jobs"][0]["job_id"])
                self.assertIsNotNone(_validate_recovery_job_authorization(manifest, allowed))
                with self.assertRaisesRegex(Exception, "does not permit job"):
                    _validate_recovery_job_authorization(manifest, "not-authorized")

    def test_legacy_recovery_authorization_rejects_unlisted_fixed_input_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest, path, expected = self._legacy_recovery_fixture(Path(tmp))
            other = "configs/pipeline/defaults/00_core.json"
            manifest["fixed_input_sha256"][other] = "7" * 64
            candidate = dict(manifest)
            candidate.pop("manifest_sha256")
            manifest["manifest_sha256"] = _payload_sha256(candidate)
            authorization = json.loads(path.read_text(encoding="utf-8"))
            authorization["manifest_sha256"] = manifest["manifest_sha256"]
            authorization.pop("authorization_sha256")
            authorization["authorization_sha256"] = _payload_sha256(authorization)
            path.write_text(json.dumps(authorization, sort_keys=True) + "\n", encoding="utf-8")
            env = {
                RECOVERY_AUTHORIZATION_ENV: str(path),
                RECOVERY_AUTHORIZATION_SHA256_ENV: _sha(path),
            }
            with (
                patch.dict(os.environ, env, clear=False),
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.common._git_provenance",
                    return_value=expected["execution_provenance"],
                ),
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.common._git_diff_identity",
                    return_value=expected["diff_identity"],
                ),
            ):
                with self.assertRaisesRegex(Exception, "frozen workflow input changed"):
                    validate_manifest(manifest)

    def test_fixed_input_recovery_does_not_gate_on_git_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest, path, _expected = self._legacy_recovery_fixture(Path(tmp))
            authorization = json.loads(path.read_text(encoding="utf-8"))
            authorization["kind"] = "fixed_input_recovery_v1"
            authorization.pop("authorization_sha256")
            authorization["authorization_sha256"] = _payload_sha256(authorization)
            path.write_text(
                json.dumps(authorization, sort_keys=True) + "\n", encoding="utf-8"
            )
            env = {
                RECOVERY_AUTHORIZATION_ENV: str(path),
                RECOVERY_AUTHORIZATION_SHA256_ENV: _sha(path),
            }
            with patch.dict(os.environ, env, clear=False):
                self.assertGreater(validate_manifest(manifest)["jobs"], 0)

    def test_recovery_receipt_records_both_execution_identities(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest, path, expected = self._legacy_recovery_fixture(Path(tmp))
            job = manifest["jobs"][0]
            env = {
                RECOVERY_AUTHORIZATION_ENV: str(path),
                RECOVERY_AUTHORIZATION_SHA256_ENV: _sha(path),
            }
            with (
                patch.dict(os.environ, env, clear=False),
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.common._git_provenance",
                    return_value=expected["execution_provenance"],
                ),
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.common._git_diff_identity",
                    return_value=expected["diff_identity"],
                ),
            ):
                _write_receipt(
                    manifest=manifest,
                    job=job,
                    status="complete",
                    output_hashes={},
                )
            receipt = json.loads(
                (
                    Path(str(manifest["output_root"]))
                    / "control"
                    / "receipts"
                    / f"{job['job_id']}.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(
                receipt["recovery_authorization"]["launch_commit"], "2" * 40
            )
            self.assertEqual(
                receipt["recovery_authorization"]["execution_commit"], "3" * 40
            )

    def test_sentinel_profile_uses_runtime_configurable_profile_name(self) -> None:
        """C reuses this path with ``c_v1_job`` rather than ``ab_v2_job``."""

        runtime = {
            "workflow_profile_name": "c_v1_job",
            "workflow_attempt_id": "c_v1",
        }
        config = {
            "profiles": {
                "c_v1_job": {
                    "runtime": {"env": {}},
                    "training": {"overrides": [], "launch": {}},
                }
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            calls: list[list[str]] = []
            with (
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.training._profile_payload",
                    return_value=(config, "sentinel_probe"),
                ),
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.training._run",
                    side_effect=lambda command: calls.append(list(command)),
                ),
            ):
                with self.assertRaisesRegex(WorkflowError, "did not produce"):
                    _execute_sentinel_profile(
                        base={},
                        runtime=runtime,
                        paths=None,
                        job_root=Path(directory),
                        ladder="C",
                        experts=1,
                        k=50,
                        tokens=16_777_216,
                        peak_lr=2e-4,
                        global_batch_size=32,
                    )
        self.assertEqual(calls[0][calls[0].index("--profile") + 1], "c_v1_job")

    def test_failed_pre_gpu_replan_archives_only_pre_gpu_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ab_v2"
            control = root / "control"
            manifest_path = control / "launch_manifest.json"
            state_path = control / "workflow_state.json"
            manifest_path.parent.mkdir(parents=True)
            manifest_path.write_text('{"manifest_sha256":"old"}\n', encoding="utf-8")
            state_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "manifest_sha256": "old",
                        "jobs": {
                            "storage_preflight": {
                                "slurm_job_id": "123",
                                "state": "SUBMITTED",
                            }
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (control / "storage_preflight.json").write_text(
                '{"status":"failed"}\n', encoding="utf-8"
            )
            with patch(
                "multilingual_megatron.experiments.studies.ab_v2.scheduler_replan._query_states",
                return_value={"123": {"state": "FAILED", "exit_code": "2:0"}},
            ):
                archive = _archive_terminal_pre_gpu_attempt_for_replan(
                    output_root=root,
                    manifest_path=manifest_path,
                    state_path=state_path,
                )
            self.assertTrue((archive / "launch_manifest.json").is_file())
            self.assertTrue((archive / "workflow_state.json").is_file())
            self.assertTrue((archive / "storage_preflight.json").is_file())
            self.assertTrue((archive / "supersession.json").is_file())
            self.assertFalse(manifest_path.exists())
            self.assertFalse(state_path.exists())

    def test_sentinel_startup_replan_requires_no_training_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c_v1"
            control = root / "control"
            manifest_path = control / "launch_manifest.json"
            state_path = control / "workflow_state.json"
            receipts = control / "receipts"
            receipts.mkdir(parents=True)
            manifest_path.write_text(
                json.dumps(
                    {
                        "manifest_sha256": "old",
                        "jobs": [
                            {"job_id": "storage_preflight", "action": "storage_preflight"},
                            {"job_id": "data_reuse_gate", "action": "reuse_sealed_data_verify"},
                            {"job_id": "data_megatron_reader_smoke", "action": "megatron_data_smoke"},
                            {
                                "job_id": "sentinel_train",
                                "action": "training_sentinel",
                                "stage": "sentinel",
                                "resource": "h100",
                            },
                            {
                                "job_id": "sentinel_eval",
                                "action": "per_language_eval",
                                "stage": "sentinel",
                                "resource": "h100",
                            },
                            {
                                "job_id": "sentinel_gate",
                                "action": "sentinel_gate",
                                "stage": "sentinel",
                                "resource": "cpu",
                            },
                            {
                                "job_id": "custom_sentinel_gate",
                                "action": "custom_sentinel_gate",
                                "stage": "sentinel",
                                "resource": "cpu",
                            },
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            state_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "manifest_sha256": "old",
                        "jobs": {
                            "storage_preflight": {"slurm_job_id": "111"},
                            "data_reuse_gate": {"slurm_job_id": "222"},
                            "data_megatron_reader_smoke": {"slurm_job_id": "333"},
                            "sentinel_train": {"slurm_job_id": "444"},
                            "sentinel_eval": {"slurm_job_id": "555"},
                            "sentinel_gate": {"slurm_job_id": "666"},
                            "custom_sentinel_gate": {"slurm_job_id": "777"},
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            for name in (
                "storage_preflight.json",
                "data_reuse_gate.json",
                "data_megatron_reader_smoke.json",
            ):
                (receipts / name).write_text("{}\n", encoding="utf-8")
            (root / "jobs" / "sentinel_train").mkdir(parents=True)
            (root / "jobs" / "sentinel_train" / "resolved_pipeline_config.json").write_text(
                "{}\n", encoding="utf-8"
            )
            (root / "logs").mkdir(parents=True)
            (root / "logs" / "sentinel_train.log").write_text("NameError\n", encoding="utf-8")
            with patch(
                "multilingual_megatron.experiments.studies.ab_v2.scheduler_replan._query_states",
                return_value={
                    "111": {"state": "COMPLETED", "exit_code": "0:0"},
                    "222": {"state": "COMPLETED", "exit_code": "0:0"},
                    "333": {"state": "COMPLETED", "exit_code": "0:0"},
                    "444": {"state": "FAILED", "exit_code": "1:0"},
                    "555": {"state": "CANCELLED", "exit_code": "0:0"},
                    "666": {"state": "CANCELLED", "exit_code": "0:0"},
                    "777": {"state": "CANCELLED", "exit_code": "0:0"},
                },
            ):
                variant = replace(
                    AB_VARIANT,
                    sentinel_startup_recovery_actions=frozenset(
                        {"custom_sentinel_gate"}
                    ),
                )
                with variant_scope(variant):
                    archive = _archive_terminal_sentinel_startup_attempt_for_replan(
                        output_root=root,
                        manifest_path=manifest_path,
                        state_path=state_path,
                    )
            supersession = json.loads((archive / "supersession.json").read_text())
            self.assertEqual(
                supersession["reason"],
                "terminal_sentinel_startup_failure_before_any_training_artifact",
            )
            self.assertTrue((archive / "logs" / "sentinel_train.log").is_file())
            self.assertTrue(
                (archive / "jobs" / "sentinel_train" / "resolved_pipeline_config.json").is_file()
            )
            self.assertFalse(manifest_path.exists())

    def test_sealed_reader_failure_replan_preserves_audit_and_seal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ab_v2"
            control = root / "control"
            manifest_path = control / "launch_manifest.json"
            state_path = control / "workflow_state.json"
            receipts = control / "receipts"
            receipts.mkdir(parents=True)
            manifest_path.write_text('{"manifest_sha256":"old"}\n', encoding="utf-8")
            state_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "manifest_sha256": "old",
                        "jobs": {
                            "storage_preflight": {"slurm_job_id": "111"},
                            "data_audit_gate": {"slurm_job_id": "222"},
                            "data_megatron_reader_smoke": {"slurm_job_id": "333"},
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (receipts / "storage_preflight.json").write_text("{}\n", encoding="utf-8")
            (receipts / "data_audit_gate.json").write_text("{}\n", encoding="utf-8")
            (control / "data_audit.json").write_text("{}\n", encoding="utf-8")
            (control / "data_artifact_seal.json").write_text("{}\n", encoding="utf-8")
            with patch(
                "multilingual_megatron.experiments.studies.ab_v2.scheduler_replan._query_states",
                return_value={
                    "111": {"state": "COMPLETED", "exit_code": "0:0"},
                    "222": {"state": "COMPLETED", "exit_code": "0:0"},
                    "333": {"state": "FAILED", "exit_code": "2:0"},
                },
            ):
                archive = _archive_terminal_pre_gpu_attempt_for_replan(
                    output_root=root,
                    manifest_path=manifest_path,
                    state_path=state_path,
                )
            self.assertTrue((archive / "data_audit.json").is_file())
            self.assertTrue((archive / "data_artifact_seal.json").is_file())
            self.assertTrue((archive / "receipts/data_audit_gate.json").is_file())
            supersession = json.loads((archive / "supersession.json").read_text())
            self.assertEqual(
                supersession["reason"],
                "terminal_reader_smoke_failure_after_sealed_audit_before_any_gpu",
            )

    def test_reused_corpus_reader_failure_replan_preserves_source_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ab_v2"
            control = root / "control"
            manifest_path = control / "launch_manifest.json"
            state_path = control / "workflow_state.json"
            receipts = control / "receipts"
            receipts.mkdir(parents=True)
            manifest_path.write_text('{"manifest_sha256":"old"}\n', encoding="utf-8")
            state_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "manifest_sha256": "old",
                        "jobs": {
                            "storage_preflight": {"slurm_job_id": "111"},
                            "data_reuse_gate": {"slurm_job_id": "222"},
                            "data_megatron_reader_smoke": {"slurm_job_id": "333"},
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (receipts / "storage_preflight.json").write_text("{}\n", encoding="utf-8")
            (receipts / "data_reuse_gate.json").write_text("{}\n", encoding="utf-8")
            (control / "data_reuse_evidence.json").write_text("{}\n", encoding="utf-8")
            with patch(
                "multilingual_megatron.experiments.studies.ab_v2.scheduler_replan._query_states",
                return_value={
                    "111": {"state": "COMPLETED", "exit_code": "0:0"},
                    "222": {"state": "COMPLETED", "exit_code": "0:0"},
                    "333": {"state": "FAILED", "exit_code": "2:0"},
                },
            ):
                archive = _archive_terminal_pre_gpu_attempt_for_replan(
                    output_root=root,
                    manifest_path=manifest_path,
                    state_path=state_path,
                )
            self.assertTrue((archive / "data_reuse_evidence.json").is_file())
            self.assertTrue((archive / "receipts/data_reuse_gate.json").is_file())
            supersession = json.loads((archive / "supersession.json").read_text())
            self.assertEqual(
                supersession["reason"],
                "terminal_reader_smoke_failure_after_reused_sealed_corpus_gate",
            )

    def test_jointmoe_paper_lr_is_spec_bound_and_job_explicit(self) -> None:
        spec = _load_object(REPO_ROOT / DEFAULT_SPEC)
        prescription = _learning_rate_prescription(spec)
        self.assertEqual(
            _prescribed_peak_learning_rate(
                prescription, ladder="A", experts=1
            ),
            0.004177499066856098,
        )
        self.assertEqual(
            _prescribed_peak_learning_rate(
                prescription, ladder="B", experts=32
            ),
            0.0006557331015048314,
        )
        drifted = json.loads(json.dumps(spec))
        drifted["training_policy"]["learning_rate_prescription"]["intercept"] = 8.4
        with self.assertRaisesRegex(Exception, "prescription drifted"):
            _learning_rate_prescription(drifted)

        arguments = _training_contract_arguments(
            prescription, ladder="A", experts=4, training_seed=1234
        )
        arguments.update({"ladder": "A", "experts": 4})
        manifest = {"learning_rate_prescription": prescription}
        self.assertEqual(_peak_lr_for_job(manifest, arguments), arguments["peak_lr"])
        invalid = dict(arguments, peak_lr=3e-4)
        with self.assertRaisesRegex(Exception, "manifest prescription"):
            _peak_lr_for_job(manifest, invalid)
        with self.assertRaisesRegex(Exception, "must declare"):
            _peak_lr_for_job(manifest, {})

    def test_lr_diagnostic_analysis_uses_three_seed_range_and_systematic_rule(
        self,
    ) -> None:
        rows = []
        seed_offsets = {1234: 0.0, 5678: 0.01, 91011: -0.01}
        for ladder in ("A", "B"):
            for experts in (1, 32):
                for k in (1, 200):
                    base = 1.0 + (ladder == "B") * 0.1 + experts / 1000 + k / 10000
                    for seed, offset in seed_offsets.items():
                        rows.append(
                            {
                                "ladder": ladder,
                                "experts": experts,
                                "K": k,
                                "model_seed": seed,
                                "lr_multiplier": 1.0,
                                "equal_language_atlas_tao_adjusted_loss": base
                                + offset,
                                "english_common_cohort_loss": base + offset / 2,
                            }
                        )
        for experts in (1, 32):
            for k in (1, 200):
                baseline = next(
                    row
                    for row in rows
                    if (
                        row["ladder"],
                        row["experts"],
                        row["K"],
                        row["model_seed"],
                        row["lr_multiplier"],
                    )
                    == ("B", experts, k, 1234, 1.0)
                )
                for multiplier in (0.5, 2.0):
                    rows.append(
                        {
                            **baseline,
                            "lr_multiplier": multiplier,
                            "equal_language_atlas_tao_adjusted_loss": baseline[
                                "equal_language_atlas_tao_adjusted_loss"
                            ]
                            - 0.01,
                        }
                    )

        passing = _analyze_lr_diagnostic_rows(rows, systematic_block_count=3)
        self.assertEqual(passing["production_decision"], "ready")
        self.assertAlmostEqual(
            passing["seed_uncertainty"]["cells"]["A/E1/K1"][
                "primary_validation"
            ]["range"],
            0.02,
        )

        blocked_rows = [dict(row) for row in rows]
        neighbor_rows = [
            row
            for row in blocked_rows
            if row["ladder"] == "B" and row["lr_multiplier"] == 0.5
        ]
        for row in neighbor_rows[:3]:
            baseline = next(
                candidate
                for candidate in blocked_rows
                if (
                    candidate["ladder"],
                    candidate["experts"],
                    candidate["K"],
                    candidate["model_seed"],
                    candidate["lr_multiplier"],
                )
                == ("B", row["experts"], row["K"], 1234, 1.0)
            )
            row["equal_language_atlas_tao_adjusted_loss"] = (
                baseline["equal_language_atlas_tao_adjusted_loss"] - 0.03
            )
        blocked = _analyze_lr_diagnostic_rows(
            blocked_rows, systematic_block_count=3
        )
        self.assertEqual(blocked["production_decision"], "block")
        self.assertEqual(
            blocked["learning_rate_transfer"]["blocked_directions"], ["0.5"]
        )

    def test_data_job_env_exposes_vendored_megatron_lm(self) -> None:
        runtime = _load_object(REPO_ROOT / DEFAULT_RUNTIME)
        env = _job_env(
            {"manifest_sha256": "test"}, {"resource": "cpu"}, runtime
        )
        self.assertEqual(
            env["PYTHONPATH"].split(":", 1)[0],
            str(REPO_ROOT / "external/Megatron-Bridge/3rdparty/Megatron-LM"),
        )

        with tempfile.TemporaryDirectory() as tmp:
            runtime = _load_object(REPO_ROOT / DEFAULT_RUNTIME)
            runtime["training"]["optimizer"]["peak_learning_rate"] = 3e-4
            runtime_path = Path(tmp) / "runtime.json"
            runtime_path.write_text(json.dumps(runtime) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(Exception, "must not override"):
                build_manifest(
                    spec_path=REPO_ROOT / DEFAULT_SPEC,
                    runtime_path=runtime_path,
                    output_root=Path(tmp) / "output",
                )

    def test_receipt_requires_exact_task_owned_outputs_and_rejects_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ab_v2"
            manifest_sha = "d" * 64
            array_job = {
                "job_id": "data_bootstrap_workers",
                "stage": "data",
                "action": "bootstrap_worker",
                "resource": "cpu",
                "dependencies": [],
                "array": "0-0",
                "arguments": {},
                "outputs": [],
                "gpu_tokens": 0,
            }
            manifest = {
                "manifest_sha256": manifest_sha,
                "output_root": str(root),
                "jobs": [array_job],
            }
            _write_test_receipt(
                root,
                manifest_sha256=manifest_sha,
                job_id="data_bootstrap_workers",
                status="complete",
                output_hashes={},
                array_task_id="0",
            )
            with self.assertRaisesRegex(Exception, "output keys differ"):
                _verified_receipt_evidence(
                    manifest, "data_bootstrap_workers", array_task="0"
                )

            outside = Path(tmp) / "outside.json"
            outside.write_text("{}\n", encoding="utf-8")
            scalar_job = {
                "job_id": "scalar",
                "stage": "test",
                "action": "noop",
                "resource": "cpu",
                "dependencies": [],
                "array": None,
                "arguments": {},
                "outputs": [str(outside)],
                "gpu_tokens": 0,
            }
            manifest["jobs"] = [scalar_job]
            _write_test_receipt(
                root,
                manifest_sha256=manifest_sha,
                job_id="scalar",
                status="complete",
                output_hashes={str(outside.resolve()): _sha(outside)},
            )
            with self.assertRaisesRegex(Exception, "escapes workflow root"):
                _verified_receipt_evidence(manifest, "scalar")

            inside = root / "jobs" / "scalar" / "result.json"
            inside.parent.mkdir(parents=True)
            inside.write_text("{}\n", encoding="utf-8")
            scalar_job["outputs"] = [str(inside)]
            _write_test_receipt(
                root,
                manifest_sha256=manifest_sha,
                job_id="scalar",
                status="not_required",
                output_hashes={str(inside.resolve()): _sha(inside)},
            )
            with self.assertRaisesRegex(Exception, "non-conditional"):
                _verified_receipt_evidence(manifest, "scalar")

            receipt_path = _write_test_receipt(
                root,
                manifest_sha256=manifest_sha,
                job_id="scalar",
                status="complete",
                output_hashes={str(inside.resolve()): _sha(inside)},
            )
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            receipt["schema_version"] = 2
            receipt.pop("receipt_sha256")
            receipt["receipt_sha256"] = _payload_sha256(receipt)
            receipt_path.write_text(json.dumps(receipt) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(Exception, "schema version mismatch"):
                _verified_receipt_evidence(manifest, "scalar")

    def test_receipt_verification_uses_manifest_launch_repo_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            launch_repo = Path(tmp) / "launch"
            root = launch_repo / "outputs" / "run"
            relative_output = "outputs/run/jobs/scalar/result.json"
            output = launch_repo / relative_output
            output.parent.mkdir(parents=True)
            output.write_text("{}\n", encoding="utf-8")
            manifest_sha = "f" * 64
            manifest = {
                "manifest_sha256": manifest_sha,
                "repo_root": str(launch_repo),
                "output_root": str(root),
                "jobs": [
                    {
                        "job_id": "scalar",
                        "stage": "test",
                        "action": "noop",
                        "resource": "cpu",
                        "dependencies": [],
                        "array": None,
                        "arguments": {},
                        "outputs": [relative_output],
                        "gpu_tokens": 0,
                    }
                ],
            }
            _write_test_receipt(
                root,
                manifest_sha256=manifest_sha,
                job_id="scalar",
                status="complete",
                output_hashes={relative_output: _sha(output)},
            )
            evidence = _verified_receipt_evidence(manifest, "scalar")
            self.assertEqual(evidence["status"], "complete")

    def test_declared_output_hashing_uses_manifest_launch_repo_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            launch_repo = Path(tmp) / "launch"
            root = launch_repo / "outputs" / "run"
            relative_output = "outputs/run/jobs/scalar/result.json"
            output = launch_repo / relative_output
            output.parent.mkdir(parents=True)
            output.write_text("{}\n", encoding="utf-8")
            manifest = {
                "repo_root": str(launch_repo),
                "output_root": str(root),
            }
            job = {"job_id": "scalar", "outputs": [relative_output]}

            self.assertEqual(
                _declared_output_hashes(manifest, job),
                {relative_output: _sha(output)},
            )

    def test_h100_rechecks_data_seal_after_success_before_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ab_v2"
            runtime_path = root / "runtime.json"
            runtime_path.parent.mkdir(parents=True)
            runtime_path.write_text("{}\n", encoding="utf-8")
            job = {
                "job_id": "probe",
                "stage": "test",
                "action": "storage_preflight",
                "resource": "h100",
                "dependencies": [],
                "array": None,
                "arguments": {},
                "outputs": [],
                "gpu_tokens": 0,
            }
            manifest = {
                "manifest_sha256": "e" * 64,
                "output_root": str(root),
                "runtime_path": str(runtime_path),
                "jobs": [job],
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
            with (
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.workflow.validate_manifest"
                ),
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.runner._run_storage_preflight"
                ),
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.runner._direct_command",
                    return_value=None,
                ),
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.artifact_data._verify_data_artifact_seal"
                ) as verify,
            ):
                execute_job(manifest_path, "probe")
            self.assertEqual(verify.call_count, 2)
            receipt = root / "control" / "receipts" / "probe.json"
            self.assertTrue(receipt.is_file())

    def test_reused_corpus_reader_smoke_rechecks_source_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp) / "workflow", data_root=Path(tmp) / "source")
            manifest = {"data_materialization": {"mode": "reuse_sealed_k12"}}
            observed_environment: dict[str, str] = {}

            def fake_run(command: list[str], *, env: dict[str, str]) -> None:
                observed_environment.update(env)
                output = Path(command[command.index("--output") + 1])
                payload = {"pass": True, "status": "passed"}
                payload["report_payload_sha256"] = _payload_sha256(payload)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(payload) + "\n", encoding="utf-8")

            with (
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.artifact_data._run",
                    side_effect=fake_run,
                ),
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.artifact_data._verify_workflow_data"
                ) as verify,
            ):
                _run_megatron_data_smoke(
                    manifest,
                    paths,
                    {"bridge_python_executable": "python"},
                )
            self.assertEqual(verify.call_count, 2)
            self.assertEqual(
                observed_environment["PYTHONPATH"].split(os.pathsep)[0],
                str(
                    (
                        Path(__file__).resolve().parents[1]
                        / "external/Megatron-Bridge/3rdparty/Megatron-LM"
                    ).resolve()
                ),
            )

    def test_retry_refuses_to_mutate_an_already_sealed_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp) / "ab_v2")
            seal = paths.control / "data_artifact_seal.json"
            seal.parent.mkdir(parents=True)
            seal.write_text("{}\n", encoding="utf-8")
            with patch.dict(os.environ, {"PROOF_AB_V2_RETRY_FAILED": "1"}):
                with self.assertRaisesRegex(Exception, "non-destructive recovery required"):
                    _guard_sealed_corpus_retry(
                        {"job_id": "data_finalize", "stage": "data"}, paths
                    )

    def test_data_artifact_seal_detects_post_audit_prefix_chmod_or_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ab_v2"
            paths = Paths(root)
            prefix = paths.tokenization_work / "ranks" / "rank_00000" / "train"
            bin_path = Path(f"{prefix}.bin")
            idx_path = Path(f"{prefix}.idx")
            bin_path.parent.mkdir(parents=True)
            bin_path.write_bytes(b"token-bytes")
            idx_path.write_bytes(b"index-bytes")
            tokenizer = paths.tokenizer / "tokenizer.model"
            tokenizer.parent.mkdir(parents=True)
            tokenizer.write_bytes(b"tokenizer")
            paths.release.mkdir(parents=True)
            (paths.release / "corpus_manifest.json").write_text("{}\n", encoding="utf-8")
            unigram = paths.release / "unigram_counts" / "eng_Latn.json"
            unigram.parent.mkdir(parents=True)
            unigram.write_text("{}\n", encoding="utf-8")
            paths.sampling_plan.parent.mkdir(parents=True, exist_ok=True)
            paths.sampling_plan.write_text("{}\n", encoding="utf-8")
            tier = paths.tokenized / "tiers" / "K1" / "megatron_data_manifest.json"
            tier.parent.mkdir(parents=True)
            tier.write_text(
                json.dumps(
                    {
                        "prefix_artifacts": [
                            {
                                "prefix": str(prefix),
                                "bin_sha256": _sha(bin_path),
                                "idx_sha256": _sha(idx_path),
                                "bin_size_bytes": bin_path.stat().st_size,
                                "idx_size_bytes": idx_path.stat().st_size,
                            }
                        ]
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            audit = {"schema_version": 1, "status": "passed", "pass": True, "errors": []}
            audit["report_payload_sha256"] = _payload_sha256(audit)
            audit_path = paths.control / "data_audit.json"
            audit_path.parent.mkdir(parents=True)
            audit_path.write_text(json.dumps(audit) + "\n", encoding="utf-8")
            manifest = {"manifest_sha256": "a" * 64, "output_root": str(root)}

            # Same-sized drift between the release audit and seal creation must
            # be caught by the seal's one-time cryptographic reread.
            original_bin = bin_path.read_bytes()
            bin_path.write_bytes(b"other-bytes")
            self.assertEqual(len(original_bin), bin_path.stat().st_size)
            with self.assertRaisesRegex(Exception, "changed after the release audit"):
                _write_data_artifact_seal(manifest, paths)
            bin_path.write_bytes(original_bin)

            _write_data_artifact_seal(manifest, paths)
            _verify_data_artifact_seal(manifest, paths)
            seal = json.loads(
                (paths.control / "data_artifact_seal.json").read_text(encoding="utf-8")
            )
            self.assertNotIn("device", seal["contract"]["stat_fields"])
            self.assertTrue(
                all("device" not in row["stat"] for row in seal["files"].values())
            )
            bin_path.chmod(0o644)
            with self.assertRaisesRegex(Exception, "seal verification failed"):
                _verify_data_artifact_seal(manifest, paths)

            # Restore permissions so TemporaryDirectory can remove the fixture.
            for directory in sorted(
                (path for path in (root / "corpus").rglob("*") if path.is_dir()),
                key=lambda path: len(path.parts),
            ):
                directory.chmod(0o755)
            (root / "corpus").chmod(0o755)

    def test_retry_quarantines_only_scalar_or_current_array_task_owned_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ab_v2"
            paths = Paths(root)
            manifest = {"manifest_sha256": "b" * 64, "output_root": str(root)}
            release_file = paths.release / "corpus_manifest.json"
            release_file.parent.mkdir(parents=True)
            release_file.write_text("partial\n", encoding="utf-8")
            moved = _quarantine_retry_owned_outputs(
                manifest, {"job_id": "data_finalize", "action": "finalize_corpus"}
            )
            self.assertFalse(paths.release.exists())
            self.assertTrue(all(Path(path).exists() for path in moved))

            good_rank = paths.tokenization_work / "ranks" / "rank_00000"
            failed_rank = paths.tokenization_work / "ranks" / "rank_00001"
            for rank in (good_rank, failed_rank):
                rank.mkdir(parents=True)
                (rank / "result.json").write_text("{}\n", encoding="utf-8")
            with patch.dict(os.environ, {"SLURM_ARRAY_TASK_ID": "1"}):
                moved = _quarantine_retry_owned_outputs(
                    manifest,
                    {
                        "job_id": "data_tokenize_workers",
                        "action": "presplit_tokenize_worker",
                        "array": "0-1",
                    },
                )
            self.assertTrue(good_rank.is_dir())
            self.assertFalse(failed_rank.exists())
            self.assertTrue(all(Path(path).exists() for path in moved))

            languages = json.loads(
                (REPO_ROOT / "configs/language_groupings/thesis_fw2_v2_k200.json").read_text(
                    encoding="utf-8"
                )
            )["0"]["languages"]
            good_language = paths.bootstrap / languages[0]
            failed_language = paths.bootstrap / languages[1]
            for language_root in (good_language, failed_language):
                language_root.mkdir(parents=True)
                (language_root / "train.jsonl").write_text("partial\n", encoding="utf-8")
            with patch.dict(os.environ, {"SLURM_ARRAY_TASK_ID": "1"}):
                moved = _quarantine_retry_owned_outputs(
                    manifest,
                    {
                        "job_id": "data_bootstrap_workers",
                        "action": "bootstrap_worker",
                        "array": "0-199",
                    },
                )
            self.assertTrue(good_language.is_dir())
            self.assertFalse(failed_language.exists())
            self.assertTrue(all(Path(path).exists() for path in moved))

    def test_manifest_has_exact_scientific_cardinalities_and_ordered_data_dag(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "ab_v2"
            manifest = build_manifest(
                spec_path=REPO_ROOT / DEFAULT_SPEC,
                runtime_path=REPO_ROOT / DEFAULT_RUNTIME,
                output_root=output,
            )

        self.assertEqual(
            manifest["role_counts"],
            {
                "prescribed_lr_schedule_probes": 4,
                "lr_diagnostic_trajectories": 32,
                "lr_diagnostic_seed_trajectories": 24,
                "lr_diagnostic_neighbor_trajectories": 8,
                "production_trunks": 32,
                "production_branches": 176,
                "production_evaluations": 176,
            },
        )
        self.assertFalse(manifest["fresh_data_only"])
        self.assertEqual(manifest["data_materialization"]["mode"], "reuse_sealed_k12")
        self.assertTrue(
            manifest["data_materialization"]["sealed_corpus"]["root"].endswith(
                "/outputs/pipeline_runs/h100_ab_v2_k12_fixed_lr_attempt3"
            )
        )
        self.assertTrue(manifest["nested_slurm_forbidden"])
        self.assertEqual(manifest["gpu_hour_estimate"]["go_no_go"], "go")
        self.assertIsNone(manifest["gpu_hour_estimate"]["gpu_hour_limit"])
        self.assertEqual(
            manifest["gpu_hour_estimate"]["budget_policy"],
            "informational_no_hard_cap",
        )
        by_id = {row["job_id"]: row for row in manifest["jobs"]}
        self.assertEqual(by_id["data_reuse_gate"]["dependencies"], ["storage_preflight"])
        self.assertEqual(
            by_id["data_megatron_reader_smoke"]["dependencies"], ["data_reuse_gate"]
        )
        self.assertEqual(by_id["data_reuse_gate"]["action"], "reuse_sealed_data_verify")
        self.assertEqual(
            by_id["data_reuse_gate"]["outputs"],
            [str(output / "control" / "data_reuse_evidence.json")],
        )
        estimate = manifest["gpu_hour_estimate"]
        self.assertEqual(
            estimate["method"],
            "sealed_exact_validation_tokens_plus_batch-schedule-aware_verified_h100_end_to_end_overheads",
        )
        estimates_by_job = {
            row["job_id"]: row for row in estimate["job_estimates"]
        }
        self.assertEqual(
            estimates_by_job["prod_trunk_a_e1_k001"]["batch_rate_segments"][:3],
            [
                {
                    "global_batch_size": 32,
                    "tokens": 400_000_000,
                    "aggregate_tokens_per_second": 633_198.07,
                    "gpu_count": 1,
                    "wall_hours": 400_000_000 / 633_198.07 / 3600.0,
                    "forward_gpu_hours": 400_000_000 / 633_198.07 / 3600.0,
                },
                {
                    "global_batch_size": 32,
                    "tokens": 100_000_000,
                    "aggregate_tokens_per_second": 633_198.07,
                    "gpu_count": 1,
                    "wall_hours": 100_000_000 / 633_198.07 / 3600.0,
                    "forward_gpu_hours": 100_000_000 / 633_198.07 / 3600.0,
                },
                {
                    "global_batch_size": 64,
                    "tokens": 300_000_000,
                    "aggregate_tokens_per_second": 664_244.27,
                    "gpu_count": 1,
                    "wall_hours": 300_000_000 / 664_244.27 / 3600.0,
                    "forward_gpu_hours": 300_000_000 / 664_244.27 / 3600.0,
                },
            ],
        )
        self.assertGreater(estimate["worst_case_estimated_gpu_hours"], 580)
        self.assertLess(estimate["worst_case_estimated_gpu_hours"], 585)
        self.assertEqual(estimate["validation_exact_tokens_by_K"]["1"], 3_050_230_549)
        self.assertEqual(estimate["validation_tokens"]["production"], 320_186_939_820)
        self.assertNotIn("data_tokenize_plan", by_id)
        self.assertNotIn("data_finalize", by_id)
        self.assertEqual(
            [
                row["job_id"]
                for row in manifest["jobs"]
                if row["resource"] == "cpu_tokenizer"
            ],
            [],
        )

        self.assertIn(
            "src/multilingual_megatron/pipeline/tokenizer_sentence_contract.py",
            manifest["fixed_input_sha256"],
        )
        self.assertNotIn("--exclusive", json.dumps(manifest))
        self.assertEqual(len(manifest["jobs"]), 513)
        self.assertEqual(
            sum(row["action"] == "training_sentinel" for row in manifest["jobs"]), 8
        )
        self.assertEqual(
            sum(
                row.get("arguments", {}).get("purpose") == "sentinel_integration"
                for row in manifest["jobs"]
            ),
            3,
        )
        probes = [
            row
            for row in manifest["jobs"]
            if row["action"] == "prescribed_lr_schedule_probe"
        ]
        self.assertEqual(
            {
                (
                    row["arguments"]["ladder"],
                    row["arguments"]["experts"],
                    row["arguments"]["K"],
                )
                for row in probes
            },
            {("A", 1, 1), ("A", 1, 200), ("B", 32, 1), ("B", 32, 200)},
        )
        for row in probes:
            expected_lr = _prescribed_peak_learning_rate(
                manifest["learning_rate_prescription"],
                ladder=row["arguments"]["ladder"],
                experts=row["arguments"]["experts"],
            )
            self.assertEqual(row["arguments"]["base_peak_lr"], expected_lr)
            self.assertEqual(row["arguments"]["peak_lr"], expected_lr)
            self.assertEqual(row["arguments"]["lr_multiplier"], 1.0)
            self.assertEqual(row["arguments"]["tokens"], 167_772_160)
            self.assertEqual(row["arguments"]["warmup_tokens"], 130_023_424)
            self.assertEqual(row["arguments"]["warmup_steps"], 1_984)
            self.assertEqual(row["arguments"]["global_batch_size"], 32)
            self.assertFalse(row["arguments"]["fit_observation"])
            self.assertEqual(row["dependencies"], ["retention_prune_sentinels"])
        self.assertEqual(
            by_id["prescribed_lr_schedule_gate"]["dependencies"],
            sorted(row["job_id"] for row in probes),
        )
        self.assertEqual(
            by_id["retention_prune_prescribed_lr_schedule_probes"]["dependencies"],
            ["prescribed_lr_schedule_gate"],
        )
        self.assertTrue(
            all(
                row["dependencies"]
                == ["retention_prune_prescribed_lr_schedule_probes"]
                for row in manifest["jobs"]
                if row["job_id"].startswith("lrdiag_trunk_")
            )
        )
        diagnostic_jobs = [
            row
            for row in manifest["jobs"]
            if row["job_id"].startswith(("lrdiag_trunk_", "lrdiag_branch_"))
        ]
        self.assertEqual(len(diagnostic_jobs), 64)
        self.assertEqual(
            {
                tuple(sorted(row["arguments"]["expected_endpoint"].items()))
                for row in diagnostic_jobs
            },
            {
                tuple(
                    sorted(
                        {
                            "nominal_horizon_tokens": 2_000_000_000,
                            "actual_end_tokens": 2_000_158_720,
                            "expected_consumed_samples": 976_640,
                            "expected_end_step": 15_260,
                        }.items()
                    )
                )
            },
        )
        self.assertEqual(
            _expected_wsd_branch_endpoint(
                _load_object(REPO_ROOT / DEFAULT_RUNTIME),
                ladder="B",
                experts=32,
                nominal_horizon_tokens=2_000_000_000,
            )["actual_end_tokens"],
            2_000_158_720,
        )
        previous_wave_gate = "retention_prune_lr_diagnostics"
        wave_ids = []
        for wave_index, (ladder, experts) in enumerate(
            ((ladder, experts) for ladder in ("A", "B") for experts in (1, 4, 16, 32)),
            start=1,
        ):
            wave_id = f"retention_prune_production_wave_{ladder.lower()}_e{experts}"
            wave_ids.append(wave_id)
            wave = by_id[wave_id]
            self.assertEqual(
                wave["arguments"]["production_wave"],
                {"index": wave_index, "ladder": ladder, "experts": experts},
            )
            self.assertEqual(len(wave["arguments"]["retained_jobs"]), 4)
            self.assertTrue(
                all(
                    by_id[f"prod_trunk_{ladder.lower()}_e{experts}_k{k:03d}"][
                        "dependencies"
                    ]
                    == [previous_wave_gate]
                    for k in (1, 12, 50, 200)
                )
            )
            previous_wave_gate = wave_id
        self.assertEqual(by_id["final_summary"]["dependencies"], [wave_ids[-1]])
        self.assertNotIn("retention_prune_production_after_summary", by_id)
        training_actions = {
            "training_sentinel",
            "prescribed_lr_schedule_probe",
            "production_train",
        }
        training_jobs = [
            row for row in manifest["jobs"] if row["action"] in training_actions
        ]
        self.assertTrue(training_jobs)
        for row in training_jobs:
            arguments = row["arguments"]
            expected_base = _prescribed_peak_learning_rate(
                manifest["learning_rate_prescription"],
                ladder=arguments["ladder"],
                experts=arguments["experts"],
            )
            self.assertEqual(arguments["base_peak_lr"], expected_base)
            self.assertEqual(
                arguments["peak_lr"], expected_base * arguments["lr_multiplier"]
            )
            self.assertEqual(arguments["model_seed"], arguments["dataset_random_seed"])
        self.assertFalse(
            any(
                row["action"]
                in {
                    "lr_candidate_train",
                    "lr_select",
                    "lr_heldout_gate",
                    "lr_stability_probe",
                    "lr_stability_gate",
                    "fixed_lr_schedule_probe",
                    "fixed_lr_schedule_gate",
                }
                for row in manifest["jobs"]
            )
        )
        self.assertNotIn("fixed_peak_learning_rate", manifest)
        self.assertEqual(
            manifest["learning_rate_prescription"]["intercept"], 8.39
        )
        storage = manifest["storage_estimate"]
        for experts in (1, 4, 16, 32):
            self.assertEqual(
                storage["production_checkpoint_counts_per_cell"][f"A/E{experts}"][
                    "total"
                ],
                12,
            )
            self.assertEqual(
                storage["production_checkpoint_counts_per_cell"][f"B/E{experts}"][
                    "total"
                ],
                14,
            )
        self.assertEqual(storage["prescribed_lr_schedule_probe_checkpoint_count"], 4)
        self.assertEqual(storage["lr_diagnostic_training_job_count"], 64)
        self.assertGreater(storage["phase_checkpoint_peak_bytes"]["lr_verification"], 0)
        self.assertGreater(storage["phase_checkpoint_peak_bytes"]["lr_diagnostics"], 0)
        self.assertEqual(
            storage["production_storage_schedule"],
            "sequential_ladder_expert_waves",
        )
        self.assertEqual(
            storage["phase_checkpoint_peak_bytes"]["production"],
            max(
                row["peak_bytes"]
                for row in storage["production_wave_peak_bytes"].values()
            ),
        )
        self.assertEqual(
            storage["retained_largest_d_checkpoint_bytes"],
            sum(
                4 * storage["per_checkpoint_bytes"][f"{ladder}/E{experts}"]
                for ladder in ("A", "B")
                for experts in (1, 4, 16, 32)
            ),
        )
        self.assertLess(storage["required_available_bytes_at_preflight"], 11 * 10**12)
        self.assertLessEqual(
            max(manifest["staged_submission"]["phase_submit_slots"].values()), 500
        )
        a32 = manifest["batch_ramp_micro_batch_and_gradient_accumulation"]["cells"][
            "A/E32"
        ]
        b32 = manifest["batch_ramp_micro_batch_and_gradient_accumulation"]["cells"][
            "B/E32"
        ]
        self.assertEqual(
            [row["gradient_accumulation_steps"] for row in a32["segments"]], [1, 1, 2]
        )
        self.assertEqual(
            [row["gradient_accumulation_steps"] for row in b32["segments"]], [1, 2, 4]
        )

    def test_fresh_mode_retains_full_ordered_data_dag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fresh_runtime = _write_fresh_runtime(Path(tmp))
            manifest = build_manifest(
                spec_path=REPO_ROOT / DEFAULT_SPEC,
                runtime_path=fresh_runtime,
                output_root=Path(tmp) / "fresh_ab_v2",
            )
            self.assertEqual(validate_manifest(manifest)["jobs"], 532)

        self.assertTrue(manifest["fresh_data_only"])
        self.assertEqual(manifest["data_materialization"]["mode"], "fresh")
        by_id = {row["job_id"]: row for row in manifest["jobs"]}
        self.assertEqual(by_id["data_tokenize_plan"]["dependencies"], ["data_finalize"])
        self.assertEqual(
            by_id["data_tokenizer_acquisition_plan"]["dependencies"],
            ["data_bootstrap_merge"],
        )
        self.assertEqual(
            by_id["data_tokenizer_sentences"]["dependencies"],
            ["data_tokenizer_bootstrap_merge"],
        )
        self.assertEqual(
            by_id["data_tokenize_workers"]["dependencies"], ["data_tokenize_plan"]
        )
        self.assertEqual(
            by_id["data_tokenize_merge"]["dependencies"], ["data_tokenize_workers"]
        )
        self.assertEqual(by_id["data_bootstrap_workers"]["array"], "0-199%32")
        self.assertEqual(by_id["data_tokenize_workers"]["array"], "0-199%32")
        self.assertEqual(by_id["data_tokenize_plan"]["resource"], "cpu_largemem")

    def test_storage_preflight_separates_fresh_and_adopted_modes(self) -> None:
        storage = {
            "non_checkpoint_peak_reserve_bytes": 3 * 1024**4,
        }
        estimate = {"required_available_bytes_at_preflight": 0}
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp) / "fresh")
            _run_storage_preflight(
                {"storage_estimate": estimate},
                paths,
                {"storage": storage, "data": {"mode": "fresh"}},
            )
            self.assertEqual(
                json.loads(
                    (paths.control / "storage_preflight.json").read_text(
                        encoding="utf-8"
                    )
                )["status"],
                "ok",
            )
            paths.bootstrap.mkdir(parents=True)
            with self.assertRaisesRegex(Exception, "requires absent"):
                _run_storage_preflight(
                    {"storage_estimate": estimate},
                    paths,
                    {"storage": storage, "data": {"mode": "fresh"}},
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            predecessor = root / "predecessor"
            predecessor.mkdir()
            paths = Paths(root / "successor")
            adoption_manifest = (
                paths.root / "corpus" / "k12_migration" / "adoption_manifest.json"
            )
            directories = (
                paths.bootstrap,
                paths.sentence_root,
                paths.tokenizer_bootstrap,
                paths.tokenizer,
                paths.production_bootstrap,
                paths.release,
                paths.tokenization_work,
                paths.tokenized,
            )
            for directory in directories:
                directory.mkdir(parents=True, exist_ok=True)
            for file_path in (
                paths.tokenizer_acquisition_plan,
                paths.calibration,
                paths.sampling_plan,
                adoption_manifest,
            ):
                file_path.parent.mkdir(parents=True, exist_ok=True)
                file_path.write_text("{}\n", encoding="utf-8")
            runtime = {
                "storage": storage,
                "data": {
                    "mode": "adopt_k12_migration",
                    "adoption_predecessor_root": str(predecessor),
                },
            }
            manifest = {
                "storage_estimate": estimate,
                "data_materialization": {"mode": "adopt_k12_migration"},
            }
            with self.assertRaisesRegex(Exception, "fully materialized"):
                _run_storage_preflight(manifest, paths, runtime)

            migration_manifest = (
                paths.control / "k12_migration" / "launch_manifest.json"
            )
            migration_manifest.parent.mkdir(parents=True, exist_ok=True)
            migration_manifest_sha = "a" * 64
            migration_manifest.write_text(
                json.dumps(
                    {
                        "workflow_id": "multilingual_moe_ab_v2_k12_migration",
                        "manifest_sha256": migration_manifest_sha,
                        "output_root": str(paths.root.resolve()),
                        "predecessor_root": str(predecessor.resolve()),
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            completion = {
                "workflow_id": "multilingual_moe_ab_v2_k12_migration",
                "status": "complete",
                "manifest_sha256": migration_manifest_sha,
                "transition_counts": {
                    "changed_physical": 15,
                    "increased_physical": 11,
                    "decreased_physical": 4,
                    "acquisition": 9,
                    "delta_finalize": 15,
                    "reused_physical": 185,
                    "exposure_changed": 16,
                },
            }
            completion["payload_sha256"] = _payload_sha256(completion)
            (paths.control / "k12_migration" / "migration_complete.json").write_text(
                json.dumps(completion) + "\n", encoding="utf-8"
            )
            with patch(
                "multilingual_megatron.experiments.studies.k12_migration.workflow.status",
                return_value={
                    "complete": True,
                    "manifest_sha256": migration_manifest_sha,
                },
            ):
                _run_storage_preflight(manifest, paths, runtime)
            paths.sampling_plan.unlink()
            with self.assertRaisesRegex(Exception, "fully materialized"):
                _run_storage_preflight(manifest, paths, runtime)

    def test_manifest_rejects_runtime_validation_fraction_drift_before_planning(
        self,
    ) -> None:
        frozen_runtime = _load_object(REPO_ROOT / DEFAULT_RUNTIME)
        for field, observed, expected_message in (
            (
                "validation_candidate_fraction",
                0.29,
                "validation_candidate_fraction must be frozen at 0.30",
            ),
            (
                "validation_target_fraction",
                0.19,
                "validation_target_fraction must be frozen at 0.20",
            ),
        ):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                runtime = json.loads(json.dumps(frozen_runtime))
                runtime["data"][field] = observed
                runtime_path = Path(tmp) / "runtime.json"
                runtime_path.write_text(
                    json.dumps(runtime, sort_keys=True) + "\n", encoding="utf-8"
                )
                with self.assertRaisesRegex(Exception, expected_message):
                    build_manifest(
                        spec_path=REPO_ROOT / DEFAULT_SPEC,
                        runtime_path=runtime_path,
                        output_root=Path(tmp) / "output",
                    )

    def test_manifest_rejects_spec_validation_fraction_relationship_drift(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec = _load_object(REPO_ROOT / DEFAULT_SPEC)
            spec["validation_policy"][
                "pre_tokenizer_candidate_reserve_fraction"
            ] = 0.19
            spec_path = Path(tmp) / "study_spec.json"
            spec_path.write_text(
                json.dumps(spec, sort_keys=True) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(
                Exception, "pre_tokenizer_candidate_reserve_fraction"
            ):
                build_manifest(
                    spec_path=spec_path,
                    runtime_path=REPO_ROOT / DEFAULT_RUNTIME,
                    output_root=Path(tmp) / "output",
                )

    def test_tokenizer_training_has_dedicated_largemem_resource(self) -> None:
        runtime = _load_object(REPO_ROOT / DEFAULT_RUNTIME)
        tokenizer_resource = runtime["resources"]["cpu_tokenizer"]
        self.assertEqual(
            tokenizer_resource,
            {
                "partition": "largemem",
                "gres": "none",
                "cpus_per_task": 32,
                "mem": "768G",
                "time": "72:00:00",
                "module_init": "/etc/profile.d/z00_lmod.sh",
                "modules": ["toolchain/foss/2024a"],
                "conda_base": "/opt/software/pc2/EB-SW/software/Miniforge3/25.3.0-3",
                "conda_env": "/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train",
                "extra_sbatch_flags": ["--export=NIL"],
            },
        )
        deterministic_keys = {
            "module_init",
            "modules",
            "conda_base",
            "conda_env",
            "extra_sbatch_flags",
        }
        self.assertEqual(
            {key: tokenizer_resource[key] for key in deterministic_keys},
            {
                key: runtime["resources"]["cpu_largemem"][key]
                for key in deterministic_keys
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "ab_v2"
            fresh_runtime = _write_fresh_runtime(Path(tmp))
            manifest_path = plan_workflow(
                spec=REPO_ROOT / DEFAULT_SPEC,
                runtime=fresh_runtime,
                output_root=output,
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            script = (
                output
                / "control"
                / "sbatch"
                / "data_tokenizer_train.sbatch.sh"
            ).read_text(encoding="utf-8")

            self.assertEqual(validate_manifest(manifest)["jobs"], 532)
        self.assertEqual(
            [
                row["job_id"]
                for row in manifest["jobs"]
                if row["resource"] == "cpu_tokenizer"
            ],
            ["data_tokenizer_train"],
        )
        self.assertIn("#SBATCH --partition=largemem", script)
        self.assertIn("#SBATCH --cpus-per-task=32", script)
        self.assertIn("#SBATCH --mem=768G", script)
        self.assertIn("#SBATCH --time=72:00:00", script)
        self.assertIn("#SBATCH --export=NIL", script)
        self.assertNotIn("#SBATCH --gres", script)
        self.assertIn('MODULE_INIT="/etc/profile.d/z00_lmod.sh"', script)
        self.assertIn(
            'CONDA_ENV="/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train"',
            script,
        )

    def test_planned_h100_scripts_have_exact_one_gpu_runtime_and_no_exclusive(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "ab_v2"
            manifest_path = plan_workflow(
                spec=REPO_ROOT / DEFAULT_SPEC,
                runtime=REPO_ROOT / DEFAULT_RUNTIME,
                output_root=output,
            )
            script = (
                output
                / "control"
                / "sbatch"
                / "sentinel_plateau_memory_perf_b_e32_k050_gbs128.sbatch.sh"
            ).read_text(encoding="utf-8")
            validation_script = (
                output / "control" / "sbatch" / "sentinel_eval_b_e32_eng.sbatch.sh"
            ).read_text(encoding="utf-8")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.assertEqual(validate_manifest(manifest)["jobs"], 513)
        self.assertIn("#SBATCH --partition=gpu_h100", script)
        self.assertIn("#SBATCH --gres=gpu:h100:1", script)
        self.assertIn("#SBATCH --cpus-per-task=32", script)
        self.assertIn("#SBATCH --mem=128G", script)
        self.assertIn("#SBATCH --export=NIL", script)
        self.assertIn('MODULE_INIT="/etc/profile.d/z00_lmod.sh"', script)
        self.assertIn(
            'set +u\nsource "${MODULE_INIT}"\nset -u\n'
            'if ! type module >/dev/null 2>&1; then',
            script,
        )
        self.assertIn('if [[ -z "${MODULEPATH:-}" ]]; then', script)
        self.assertIn('export PATH="/usr/local/bin:/usr/bin:/bin"', script)
        self.assertIn(
            'CONDA_ENV="/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train"',
            script,
        )
        self.assertLess(
            script.index('export PATH="/usr/local/bin:/usr/bin:/bin"'),
            script.index('MODULE_INIT="/etc/profile.d/z00_lmod.sh"'),
        )
        self.assertNotIn("#SBATCH --signal", script)
        self.assertNotIn("--exclusive", script)
        self.assertIn("execute-job", script)
        for expected in (
            'export CUDA_DEVICE_MAX_CONNECTIONS="8"',
            'export NVTE_FUSED_ATTN="1"',
            'export PROOF_ENABLE_BRIDGE_OPTIONAL_DEP_SHIMS="1"',
            'export PROOF_REQUIRE_REAL_MODELOPT="1"',
            'export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"',
            'export TMPDIR="/scratch/hpc-prf-merlin/shared_cache/tmp"',
            'export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"',
            f'export PROOF_EXPECTED_PYTHON_EXECUTABLE="{FROZEN_BRIDGE_PYTHON}"',
        ):
            self.assertIn(expected, validation_script)
        self.assertNotIn("${LD_LIBRARY_PATH}:${LD_LIBRARY_PATH:-}", validation_script)
        self.assertNotIn("HF_HUB_OFFLINE", validation_script)
        self.assertNotIn("TRANSFORMERS_OFFLINE", validation_script)
        self.assertNotIn("CUDA/13", validation_script)

    def test_presplit_plan_and_ranks_are_separate_from_atomic_merge_output(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            runtime = _load_object(REPO_ROOT / DEFAULT_RUNTIME)
            commands: list[list[str]] = []
            with patch(
                "multilingual_megatron.experiments.studies.ab_v2.runner._run",
                side_effect=lambda command: commands.append(list(command)),
            ):
                _run_presplit_tokenization(
                    {"action": "presplit_tokenize_plan"}, paths, runtime
                )
                _run_presplit_tokenization(
                    {"action": "presplit_tokenize_worker"}, paths, runtime
                )
                _run_presplit_tokenization(
                    {"action": "presplit_tokenize_merge"}, paths, runtime
                )

        self.assertIn(str(paths.tokenization_work / "plan"), commands[0])
        verification_flag = commands[0].index("--verification-workers")
        self.assertEqual(commands[0][verification_flag + 1], "32")
        self.assertIn(str(paths.tokenization_work / "ranks"), commands[1])
        self.assertIn(str(paths.tokenization_work / "plan"), commands[2])
        self.assertIn(str(paths.tokenization_work / "ranks"), commands[2])
        self.assertIn(str(paths.tokenized), commands[2])
        self.assertNotIn(str(paths.tokenized / "plan"), commands[0])

    def test_prescribed_lr_schedule_profile_uses_exact_warmup_and_frozen_tier(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            tier = paths.tokenized / "tiers" / "K1" / "megatron_data_manifest.json"
            tier.parent.mkdir(parents=True)
            tier.write_text('{"schema_version": 1}\n', encoding="utf-8")
            tokenizer = paths.tokenizer / "tokenizer.model"
            tokenizer.parent.mkdir(parents=True)
            tokenizer.write_bytes(b"tokenizer")
            runtime = _load_object(REPO_ROOT / DEFAULT_RUNTIME)
            config, _run_id = _profile_payload(
                base={},
                runtime=runtime,
                paths=paths,
                job_root=paths.jobs / "stress",
                ladder="A",
                experts=1,
                k=1,
                horizons=[167_772_160],
                role="prescribed_lr_schedule_verification",
                d_tokens=167_772_160,
                peak_lr=_prescribed_peak_learning_rate(
                    FROZEN_LR_PRESCRIPTION, ladder="A", experts=1
                ),
                parent_checkpoint_root=None,
                sentinel=True,
                sentinel_global_batch_size=32,
                sentinel_lr_warmup_steps=1_984,
            )
            tier_hash = _sha(tier)
        training = config["profiles"]["ab_v2_job"]["training"]
        self.assertEqual(training["train"]["train_iters"], 2_560)
        self.assertEqual(training["train"]["global_batch_size"], 32)
        self.assertEqual(training["train"]["micro_batch_size"], 32)
        self.assertEqual(training["train"]["batch_policy"], {"enabled": False})
        self.assertEqual(training["python_executable"], FROZEN_BRIDGE_PYTHON)
        self.assertTrue(training["launch"]["preflight_cuda"])
        self.assertIn("scheduler.lr_decay_style=constant", training["overrides"])
        self.assertIn("scheduler.lr_warmup_iters=1984", training["overrides"])
        self.assertEqual(training["runs"][0]["data_manifest"], str(tier))
        self.assertEqual(training["runs"][0]["data_manifest_sha256"], tier_hash)

    def test_prescribed_lr_schedule_gate_fails_closed_on_missing_lineage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = build_manifest(
                spec_path=REPO_ROOT / DEFAULT_SPEC,
                runtime_path=REPO_ROOT / DEFAULT_RUNTIME,
                output_root=root,
            )
            gate_job = next(
                row
                for row in manifest["jobs"]
                if row["job_id"] == "prescribed_lr_schedule_gate"
            )
            for job_id in gate_job["arguments"]["probe_jobs"]:
                result = root / "jobs" / job_id / "result.json"
                result.parent.mkdir(parents=True)
                result.write_text(
                    json.dumps({"status": "complete", "arguments": {}}) + "\n",
                    encoding="utf-8",
                )
            with self.assertRaisesRegex(Exception, "schedule gate failed"):
                _run_prescribed_lr_schedule_gate(manifest, gate_job, Paths(root))
            report = json.loads(
                (root / "control" / "prescribed_lr_schedule_gate.json").read_text(
                    encoding="utf-8"
                )
            )
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["fit_observation"])
        self.assertFalse(report["selection_mutation_allowed"])

    def test_sacct_parser_counts_array_tasks_without_parent_or_steps_twice(
        self,
    ) -> None:
        rows = _parse_sacct_output(
            "10|10|COMPLETED|0:0|100|cpu=32,gres/gpu=1,gres/gpu:h100=1|\n"
            "10.batch|10.batch|COMPLETED|0:0|100|cpu=32,gres/gpu:h100=1|\n"
            "10.extern|10.extern|COMPLETED|0:0|100|cpu=32,gres/gpu:h100=1|\n"
            "20|20|COMPLETED|0:0|200|cpu=8|\n"
            "20_0|21|COMPLETED|0:0|30|cpu=8,gres/gpu:h100=1|\n"
            "20_1|22|FAILED|1:0|40|cpu=8,gres/gpu:h100=1|\n"
        )
        self.assertEqual(set(rows), {"10", "20", "20_0", "20_1"})
        self.assertEqual(rows["10"]["allocated_gpus"], 1)
        self.assertAlmostEqual(rows["10"]["allocated_gpu_hours"], 100 / 3600)
        self.assertEqual(rows["20_0"]["elapsed_seconds"], 30)
        self.assertEqual(rows["20_0"]["job_id_raw"], "21")

    def test_query_states_requests_canonical_and_raw_slurm_ids(self) -> None:
        with patch(
            "multilingual_megatron.experiments.studies.ab_v2.scheduler.subprocess.run"
        ) as run:
            run.return_value.returncode = 0
            run.return_value.stdout = (
                "1988246_18|1988276|FAILED|2:0|5|cpu=8|\n"
            )
            rows = _query_states(["1988246"])
        command = run.call_args.args[0]
        self.assertIn(
            "--format=JobID,JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES",
            command,
        )
        self.assertEqual(rows["1988246_18"]["job_id_raw"], "1988276")

    def test_array_rollup_requires_complete_accounting_before_terminal_failure(
        self,
    ) -> None:
        tasks = {
            "20_18": {"job_id": "20_18", "state": "FAILED", "exit_code": "2:0"},
            "20_199": {
                "job_id": "20_199",
                "state": "COMPLETED",
                "exit_code": "0:0",
            },
        }
        aggregate = _array_accounting_rollup(
            parent=None,
            tasks=tasks,
            expected_task_ids={f"20_{index}" for index in range(200)},
        )
        self.assertNotIn("state", aggregate)
        self.assertEqual(
            aggregate["source"], "incomplete_array_task_accounting_with_failures"
        )
        self.assertEqual(aggregate["failed_task_ids"], ["20_18"])

    def test_array_rollup_preserves_active_sibling_despite_task_failure(self) -> None:
        tasks = {
            "20_18": {"job_id": "20_18", "state": "FAILED", "exit_code": "2:0"},
            "20_19": {"job_id": "20_19", "state": "RUNNING", "exit_code": "0:0"},
        }
        aggregate = _array_accounting_rollup(
            parent={"state": "RUNNING", "exit_code": "0:0"},
            tasks=tasks,
            expected_task_ids={f"20_{index}" for index in range(200)},
        )
        self.assertEqual(aggregate["state"], "RUNNING")
        self.assertEqual(aggregate["source"], "array_task_active_with_failures")
        self.assertEqual(aggregate["active_task_job_id"], "20_19")
        self.assertEqual(aggregate["failed_task_ids"], ["20_18"])

    def test_array_rollup_never_retries_failed_array_with_held_sibling(self) -> None:
        for held_state in (
            "REQUEUE_HOLD",
            "RESV_DEL_HOLD",
            "STOPPED",
            "SPECIAL_EXIT",
        ):
            with self.subTest(held_state=held_state):
                aggregate = _array_accounting_rollup(
                    parent=None,
                    tasks={
                        "20_0": {
                            "job_id": "20_0",
                            "state": "FAILED",
                            "exit_code": "2:0",
                        },
                        "20_1": {
                            "job_id": "20_1",
                            "state": held_state,
                            "exit_code": "0:0",
                        },
                    },
                    expected_task_ids={"20_0", "20_1"},
                )
                self.assertEqual(aggregate["state"], held_state)
                self.assertEqual(
                    aggregate["source"], "array_task_nonterminal_with_failures"
                )
                self.assertEqual(aggregate["nonterminal_task_job_id"], "20_1")
                self.assertEqual(aggregate["failed_task_ids"], ["20_0"])

    def test_array_rollup_completes_only_with_all_expected_successes(self) -> None:
        aggregate = _array_accounting_rollup(
            parent=None,
            tasks={
                "20_0": {
                    "job_id": "20_0",
                    "state": "COMPLETED",
                    "exit_code": "0:0",
                },
                "20_1": {
                    "job_id": "20_1",
                    "state": "COMPLETED",
                    "exit_code": "0:0",
                },
            },
            expected_task_ids={"20_0", "20_1"},
        )
        self.assertEqual(aggregate["state"], "COMPLETED")
        self.assertEqual(aggregate["source"], "all_array_tasks_completed")

        incomplete = _array_accounting_rollup(
            parent={"state": "COMPLETED", "exit_code": "0:0"},
            tasks={
                "20_0": {
                    "job_id": "20_0",
                    "state": "COMPLETED",
                    "exit_code": "0:0",
                }
            },
            expected_task_ids={"20_0", "20_1"},
        )
        self.assertNotIn("state", incomplete)
        self.assertEqual(
            incomplete["source"],
            "incomplete_array_task_accounting_with_completed_parent",
        )

    def test_reconcile_pc2_array_uses_jobid_and_surfaces_task_failure(self) -> None:
        accounting = _parse_sacct_output(
            "1988246_18|1988276|FAILED|2:0|5|cpu=8|\n"
            "1988246_18.batch|1988276.batch|FAILED|2:0|5|cpu=8|\n"
            "1988246_199|1988246|COMPLETED|0:0|7|cpu=8|\n"
        )
        self.assertNotIn("1988246", accounting)
        self.assertEqual(accounting["1988246_199"]["job_id_raw"], "1988246")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = {
                "manifest_sha256": "f" * 64,
                "output_root": str(root),
                "jobs": [
                    {
                        "job_id": "data_bootstrap_workers",
                        "array": "18,199",
                    }
                ],
            }
            manifest_path = root / "launch_manifest.json"
            manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
            control = root / "control"
            control.mkdir()
            (control / "workflow_state.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "manifest_sha256": manifest["manifest_sha256"],
                        "jobs": {
                            "data_bootstrap_workers": {
                                "slurm_job_id": "1988246",
                                "state": "SUBMITTED",
                            }
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with (
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.workflow.validate_manifest"
                ),
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.scheduler._query_states",
                    return_value=accounting,
                ),
            ):
                state = reconcile_workflow(manifest_path)

        job_state = state["jobs"]["data_bootstrap_workers"]
        self.assertEqual(job_state["state"], "FAILED")
        self.assertEqual(job_state["exit_code"], "2:0")
        slurm = job_state["slurm_accounting"]
        self.assertEqual(slurm["parent"], {})
        self.assertEqual(set(slurm["tasks"]), {"1988246_18", "1988246_199"})
        self.assertEqual(slurm["aggregate"]["source"], "array_task_failure")
        self.assertEqual(slurm["aggregate"]["task_job_id"], "1988246_18")
        self.assertEqual(slurm["allocated_rows"], "array_tasks")

    def test_tokenizer_expansion_preflight_and_worker_share_exact_lineage_args(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            runtime = _load_object(REPO_ROOT / DEFAULT_RUNTIME)
            preflight = _direct_command(
                {"action": "tokenizer_bootstrap_metadata_preflight"}, paths, runtime
            )
            worker = _direct_command(
                {"action": "tokenizer_bootstrap_worker"}, paths, runtime
            )
        self.assertIsNotNone(preflight)
        self.assertIsNotNone(worker)
        self.assertEqual(preflight[:-1], worker[:-1])
        self.assertEqual(preflight[-1], "--metadata-preflight")
        self.assertEqual(worker[-1], "--language-index")
        self.assertIn("--tokenizer-acquisition-plan", preflight)
        self.assertIn("--incremental-from", preflight)

    def test_validation_candidate_and_final_target_fractions_are_separate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            runtime = _load_object(REPO_ROOT / DEFAULT_RUNTIME)
            bootstrap = _direct_command(
                {"action": "bootstrap_metadata_preflight"}, paths, runtime
            )
            calibration = _direct_command(
                {"action": "token_calibration"}, paths, runtime
            )
            finalizer = _direct_command(
                {"action": "finalize_corpus"}, paths, runtime
            )
        self.assertEqual(
            bootstrap[bootstrap.index("--validation-fraction") + 1], "0.3"
        )
        self.assertEqual(
            calibration[calibration.index("--target-validation-fraction") + 1],
            "0.2",
        )
        self.assertEqual(
            finalizer[finalizer.index("--validation-target-fraction") + 1],
            "0.2",
        )

    def test_generated_training_profile_freezes_split_optimizer_seed_and_mbs(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = Paths(root)
            tier = paths.tokenized / "tiers" / "K200"
            tier.mkdir(parents=True)
            (tier / "megatron_data_manifest.json").write_text("{}\n", encoding="utf-8")
            runtime = _load_object(REPO_ROOT / DEFAULT_RUNTIME)
            payload, _ = _profile_payload(
                base={"training": {}, "tokenization": {}},
                runtime=runtime,
                paths=paths,
                job_root=root / "job",
                ladder="B",
                experts=32,
                k=200,
                horizons=[500_000_000, 16_000_000_000],
                role="trunk",
                d_tokens=16_000_000_000,
                peak_lr=_prescribed_peak_learning_rate(
                    FROZEN_LR_PRESCRIPTION, ladder="B", experts=32
                ),
                parent_checkpoint_root=None,
                model_seed=5678,
                dataset_random_seed=5678,
            )
            dense_payload, _ = _profile_payload(
                base={"training": {}, "tokenization": {}},
                runtime=runtime,
                paths=paths,
                job_root=root / "dense_job",
                ladder="A",
                experts=1,
                k=200,
                horizons=[500_000_000, 8_000_000_000],
                role="trunk",
                d_tokens=8_000_000_000,
                peak_lr=_prescribed_peak_learning_rate(
                    FROZEN_LR_PRESCRIPTION, ladder="A", experts=1
                ),
                parent_checkpoint_root=None,
            )

        profile = payload["profiles"]["ab_v2_job"]
        from multilingual_megatron.pipeline.config_validator import (
            validate_proof_pipeline_config,
        )

        self.assertEqual(validate_proof_pipeline_config(payload), [])
        overrides = profile["training"]["overrides"]
        self.assertIn("dataset.split=100,0,0", overrides)
        self.assertNotIn("dataset.split='100,0,0'", overrides)
        self.assertIn("validation.eval_iters=0", overrides)
        self.assertIn("optimizer.lr=0.00065573310150483137", overrides)
        self.assertIn("optimizer.weight_decay=0.1", overrides)
        self.assertIn("scheduler.start_weight_decay=0.1", overrides)
        self.assertIn("scheduler.end_weight_decay=0.1", overrides)
        self.assertIn("scheduler.weight_decay_incr_style=constant", overrides)
        self.assertIn("rng.seed=5678", overrides)
        self.assertIn("dataset.random_seed=5678", overrides)
        self.assertEqual(profile["training"]["train"]["micro_batch_size"], 32)
        self.assertEqual(profile["training"]["eval"]["eval_iters"], 0)
        self.assertIn("/tiers/K200/megatron_data_manifest.json", json.dumps(profile))
        self.assertEqual(profile["runtime"]["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertEqual(
            profile["runtime"]["env"]["TMPDIR"],
            "/scratch/hpc-prf-merlin/shared_cache/tmp",
        )
        self.assertNotIn("sample", profile)
        self.assertNotIn("tokenizer_training", profile)
        self.assertNotIn("CUDA/13", json.dumps(profile))
        self.assertNotIn("--signal", json.dumps(profile))
        self.assertIn("checkpoint.async_save=false", overrides)
        self.assertIn("model.use_transformer_engine_op_fuser=true", overrides)
        dense_overrides = dense_payload["profiles"]["ab_v2_job"]["training"][
            "overrides"
        ]
        self.assertIn("model.num_moe_experts=null", dense_overrides)
        self.assertFalse(
            any(value.startswith("model.moe_") for value in dense_overrides)
        )
        self.assertNotIn("model.moe_aux_loss_coeff=0.01", dense_overrides)
        self.assertNotIn("model.moe_z_loss_coeff=0.001", dense_overrides)
        self.assertIn("model.use_transformer_engine_op_fuser=false", dense_overrides)

    def test_adjacent_segment_plan_fallback_resolves_exact_branch_parent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            training_manifest = root / "training_run_manifest.json"
            training_manifest.write_text("{}\n", encoding="utf-8")
            segment_dir = root / "segments" / "stable_400m"
            plan = root / "segment_plan.json"
            plan.write_text(
                json.dumps(
                    {
                        "segments": [
                            {
                                "target_end_tokens": 400_000_000,
                                "cumulative_end_step": 6104,
                                "output_dir": str(segment_dir),
                            }
                        ]
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            resolved = _resolve_segment_plan_path(
                training_manifest_path=training_manifest, metadata={}
            )
            parent = _branch_parent_for_horizon(
                {"segment_plan": str(resolved)}, 500_000_000
            )

        self.assertEqual(resolved, plan.resolve())
        self.assertEqual(parent, str(segment_dir / "checkpoints"))

    def test_evaluation_spec_builder_round_trips_through_strict_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = Paths(root)
            runtime = _load_object(REPO_ROOT / DEFAULT_RUNTIME)
            languages = json.loads(
                (
                    REPO_ROOT / "configs/language_groupings/thesis_fw2_v2_k012.json"
                ).read_text(encoding="utf-8")
            )["0"]["languages"]
            tokenizer = paths.tokenizer / "tokenizer.model"
            tokenizer.parent.mkdir(parents=True)
            tokenizer.write_bytes(b"frozen-sp-model")
            prefixes: dict[str, list[str]] = {}
            artifacts: dict[str, list[dict[str, object]]] = {}
            corpus_languages: dict[str, object] = {}
            for language in languages:
                prefix = paths.tokenized / "validation" / language
                prefix.parent.mkdir(parents=True, exist_ok=True)
                bin_path = Path(str(prefix) + ".bin")
                idx_path = Path(str(prefix) + ".idx")
                bin_path.write_bytes(f"bin-{language}".encode())
                idx_path.write_bytes(f"idx-{language}".encode())
                prefixes[language] = [str(prefix)]
                artifacts[language] = [
                    {
                        "prefix": str(prefix),
                        "bin_sha256": _sha(bin_path),
                        "bin_size_bytes": bin_path.stat().st_size,
                        "idx_sha256": _sha(idx_path),
                        "idx_size_bytes": idx_path.stat().st_size,
                    }
                ]
                unigram = paths.release / "unigrams" / f"{language}.json"
                unigram.parent.mkdir(parents=True, exist_ok=True)
                unigram.write_text(
                    json.dumps(
                        {
                            "language": language,
                            "tokenizer_model_sha256": _sha(tokenizer),
                            "special_token_ids_excluded": [0, 1, 2, 3],
                            "counts_by_token_id": {"4": 1},
                        },
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                corpus_languages[language] = {
                    "train": {
                        "unigram_counts": {
                            "path": str(unigram),
                            "sha256": _sha(unigram),
                            "size_bytes": unigram.stat().st_size,
                        }
                    }
                }
            validation_manifest = (
                paths.tokenized / "validation_megatron_data_manifest.json"
            )
            validation_manifest.write_text(
                json.dumps(
                    {
                        "format": "megatron_gpt",
                        "tokenizer_type": "SentencePieceTokenizer",
                        "tokenizer_model": str(tokenizer),
                        "splits": {
                            "validation": {
                                "prefixes_by_language": prefixes,
                                "prefix_artifacts_by_language": artifacts,
                            }
                        },
                    },
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            corpus = paths.release / "corpus_manifest.json"
            corpus.parent.mkdir(parents=True, exist_ok=True)
            corpus.write_text(
                json.dumps(
                    {
                        "ready": True,
                        "release_status": "ready",
                        "inputs": {
                            "tokenizer_model": {
                                "path": str(tokenizer),
                                "sha256": _sha(tokenizer),
                                "vocabulary_size": 64000,
                                "special_token_ids": [0, 1, 2, 3],
                            }
                        },
                        "languages": corpus_languages,
                    },
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "latest_checkpointed_iteration.txt").write_text(
                "17\n", encoding="utf-8"
            )
            (checkpoint / "iter_0000017").mkdir()
            spec = build_workflow_evaluation_spec(
                run_id="round_trip",
                arguments={"K": 12, "ladder": "A", "experts": 1},
                training_result={
                    "final_checkpoint_root": str(checkpoint),
                    "final_checkpoint_step": 17,
                },
                paths=paths,
                runtime=runtime,
                output_dir=root / "evaluation",
            )
            spec_path = root / "evaluation_spec.json"
            spec_path.write_text(
                json.dumps(spec, sort_keys=True) + "\n", encoding="utf-8"
            )
            loaded = load_evaluation_spec(spec_path)

        self.assertEqual(loaded.run_id, "round_trip")
        self.assertEqual(len(loaded.required_languages), 12)
        self.assertEqual(loaded.eval_micro_batch_size, 64)
        self.assertIsNone(loaded.model_contract["num_moe_experts"])
        self.assertEqual(loaded.model_contract["cross_entropy_fusion_impl"], "te")
        self.assertIn(
            "model.cross_entropy_fusion_impl=te", loaded.recipe_overrides
        )
        self.assertIn("model.cuda_graph_impl=none", loaded.recipe_overrides)

    def test_metric_reader_verifies_manifest_and_report_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = {
                "status": "complete",
                "aggregates": {"primary": {"value": 1.25}},
            }
            report["report_sha256"] = _payload_sha256(report)
            report_path = root / "validation_report.json"
            report_path.write_text(
                json.dumps(report, sort_keys=True) + "\n", encoding="utf-8"
            )
            evaluation = {
                "status": "complete",
                "validation_report": {
                    "path": str(report_path),
                    "sha256": _sha(report_path),
                    "report_sha256": report["report_sha256"],
                },
            }
            evaluation["result_sha256"] = _payload_sha256(evaluation)
            evaluation_path = root / "evaluation_manifest.json"
            evaluation_path.write_text(
                json.dumps(evaluation, sort_keys=True) + "\n", encoding="utf-8"
            )
            self.assertEqual(_metric_from_eval(evaluation_path), 1.25)
            report["aggregates"]["primary"]["value"] = 9.0
            report_path.write_text(
                json.dumps(report, sort_keys=True) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(Exception, "identity mismatch"):
                _metric_from_eval(evaluation_path)

    def test_sentinel_gate_rejects_missing_checkpoint_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            result = paths.jobs / "sentinel" / "result.json"
            result.parent.mkdir(parents=True)
            result.write_text(
                json.dumps({"status": "complete", "final_checkpoint_root": ""}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(Exception, "sentinel gate failed"):
                _run_sentinel_gate(
                    {
                        "jobs": [
                            {
                                "job_id": "sentinel",
                                "arguments": {
                                    "ladder": "A",
                                    "experts": 1,
                                    "global_batch_size": 32,
                                },
                            }
                        ]
                    },
                    {"arguments": {"sentinel_jobs": ["sentinel"]}},
                    paths,
                )
            gate = json.loads(
                (paths.control / "sentinel_gate.json").read_text(encoding="utf-8")
            )

        self.assertEqual(gate["status"], "failed")
        self.assertTrue(
            any("lacks exact checkpoint" in error for error in gate["errors"])
        )

    def test_training_health_parses_finite_loss_throughput_and_dropless_moe(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "train.log"
            provenance = {
                "checkpoint_async_save_required": False,
                "compatibility_mode_enabled": True,
                "modelopt_file": str(log.resolve()),
                "modelopt_mode": "real_0.42.0",
                "nvrx_async_checkpoint_available": False,
                "nvrx_inprocess_available": True,
                "nvrx_inprocess_restart_enabled": False,
                "nvrx_mode": "real_inprocess_async_disabled_incompatible_0.4.1",
                "nvrx_straggler_enabled": False,
                "real_modelopt_required": True,
            }
            metric_line = (
                "iteration 10/ 64 | elapsed time per iteration (ms): 100.0 | "
                "throughput per GPU (TFLOP/s/GPU): 192.2 | global batch size: 128 | "
                "learning rate: 1.0E-04 | lm loss: 8.0E+00 | grad norm: 0.5 | "
                "number of skipped iterations: 0 | "
                "number of nan iterations: 0 |\n"
            )
            valid_text = (
                "[bridge_optional_dependencies] "
                + json.dumps(provenance, sort_keys=True)
                + "\n"
                + metric_line * 3
                + "[moe_token_drop] dropped_assignment_rate: 0.0 "
                "tokens_with_zero_kept_experts: 0\n"
            )
            log.write_text(valid_text, encoding="utf-8")
            health = _parse_sentinel_health(log, require_moe=True)
            self.assertEqual(health["status"], "ok")
            self.assertGreater(health["metrics"]["median_tokens_per_second"], 0)
            fixed_schedule = _parse_sentinel_health(
                log,
                require_moe=True,
                expected_learning_rate=1e-4,
                allow_linear_warmup=True,
            )
            self.assertEqual(fixed_schedule["status"], "ok")
            log.write_text(
                valid_text.replace(
                    "learning rate: 1.0E-04", "learning rate: 5.0E-05", 1
                ),
                encoding="utf-8",
            )
            unstable = _parse_sentinel_health(
                log,
                require_moe=True,
                expected_learning_rate=1e-4,
                allow_linear_warmup=True,
            )
            self.assertIn(
                "fixed peak LR was not stable for three logged observations",
                unstable["errors"],
            )
            log.write_text(
                valid_text.replace("8.0E+00", "nan"),
                encoding="utf-8",
            )
            failed = _parse_sentinel_health(log, require_moe=True)
        self.assertEqual(failed["status"], "failed")
        self.assertIn("non-finite lm loss observation", failed["errors"])

    def test_measured_projection_accounts_setup_and_per_language_residual(self) -> None:
        manifest = {
            "jobs": [
                {
                    "job_id": "train_a",
                    "resource": "h100",
                    "action": "training_sentinel",
                    "gpu_tokens": 3_600_000,
                    "arguments": {"ladder": "A", "experts": 1},
                },
                {
                    "job_id": "train_b",
                    "resource": "h100",
                    "action": "training_sentinel",
                    "gpu_tokens": 3_600_000,
                    "arguments": {"ladder": "B", "experts": 32},
                },
                {
                    "job_id": "eval_a",
                    "resource": "h100",
                    "action": "per_language_eval",
                    "gpu_tokens": 0,
                    "arguments": {
                        "ladder": "A",
                        "experts": 1,
                        "K": 12,
                    },
                },
            ]
        }
        sentinels = {
            "train_a": {
                "arguments": {"ladder": "A", "experts": 1},
                "sentinel_health": {"metrics": {"median_tokens_per_second": 1000.0}},
                "actual_end_tokens": 3_600_000,
                "end_to_end_seconds": 3_700.0,
            },
            "train_b": {
                "arguments": {"ladder": "B", "experts": 32},
                "sentinel_health": {"metrics": {"median_tokens_per_second": 500.0}},
                "actual_end_tokens": 3_600_000,
                "end_to_end_seconds": 7_300.0,
            },
        }
        integrations = {
            "integration_a": {
                "tokens_per_second": 200.0,
                "setup_seconds": 10.0,
                "residual_per_language_seconds": 2.0,
            },
            "integration_b": {
                "tokens_per_second": 100.0,
                "setup_seconds": 20.0,
                "residual_per_language_seconds": 4.0,
            },
        }
        manifest["jobs"].extend(
            [
                {
                    "job_id": "integration_a",
                    "arguments": {"ladder": "A", "experts": 1},
                },
                {
                    "job_id": "integration_b",
                    "arguments": {"ladder": "B", "experts": 32},
                },
            ]
        )
        projection = _measured_sentinel_projection(
            manifest,
            sentinels,
            integrations,
            {
                "sentinel_throughput_safety_factor": 0.8,
                "gpu_hour_limit": 1e9,
                "evaluation_throughput_tokens_per_second": {
                    "A": {"1": 200.0, "4": 200.0, "16": 200.0, "32": 200.0},
                    "B": {"1": 100.0, "4": 100.0, "16": 100.0, "32": 100.0},
                },
                "performance_budget": {
                    "training_noncheckpoint_overhead_seconds_per_job": 0.0,
                    "checkpoint_overhead_seconds": {"A": 0.0, "B": 0.0},
                    "evaluation_setup_seconds": {"A": 0.0, "B": 0.0},
                    "evaluation_residual_seconds_per_language": {"A": 0.0, "B": 0.0},
                },
            },
        )
        expected_eval_seconds = 12 * 20_000_000 / 160.0 + 12.5 + 12 * 2.5
        self.assertAlmostEqual(
            projection["base_validation_gpu_hours"], expected_eval_seconds / 3600.0
        )
        self.assertEqual(projection["validation_jobs_counted"], 1)

    def test_production_cost_segments_match_the_canonical_batch_ramp(self) -> None:
        runtime = _load_object(REPO_ROOT / DEFAULT_RUNTIME)
        trunk = {
            "job_id": "prod_trunk_a_e1_k012",
            "action": "production_train",
            "gpu_tokens": 6_400_000_000,
            "arguments": {
                "role": "trunk",
                "ladder": "A",
                "experts": 1,
                "K": 12,
                "D": 8_000_000_000,
            },
        }
        branch = {
            "job_id": "prod_branch_a_e1_k012_d500000000",
            "action": "production_train",
            "gpu_tokens": 100_000_000,
            "arguments": {
                "role": "branch",
                "ladder": "A",
                "experts": 1,
                "K": 12,
                "D": 500_000_000,
            },
        }

        trunk_segments = _training_work_segments_for_job(trunk, runtime)
        branch_segments = _training_work_segments_for_job(branch, runtime)

        self.assertEqual(sum(item["tokens"] for item in trunk_segments), 6_400_000_000)
        self.assertEqual(
            [(item["global_batch_size"], item["tokens"]) for item in trunk_segments],
            [
                (32, 400_000_000),
                (32, 100_000_000),
                (64, 300_000_000),
                (64, 200_000_000),
                (128, 600_000_000),
                (128, 1_600_000_000),
                (128, 3_200_000_000),
            ],
        )
        self.assertEqual(branch_segments, [{"global_batch_size": 32, "tokens": 100_000_000}])

    def test_script_preview_directory_exactly_matches_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "ab_v2"
            path = plan_workflow(
                spec=REPO_ROOT / DEFAULT_SPEC,
                runtime=REPO_ROOT / DEFAULT_RUNTIME,
                output_root=output,
            )
            stale = output / "control" / "sbatch" / "obsolete.sbatch.sh"
            stale.write_text("obsolete\n", encoding="utf-8")
            plan_workflow(
                spec=REPO_ROOT / DEFAULT_SPEC,
                runtime=REPO_ROOT / DEFAULT_RUNTIME,
                output_root=output,
            )
            manifest = json.loads(path.read_text(encoding="utf-8"))
            actual = {
                item.stem.removesuffix(".sbatch")
                for item in (output / "control" / "sbatch").glob("*.sbatch.sh")
            }
            expected = {row["job_id"] for row in manifest["jobs"]}
        self.assertEqual(actual, expected)

    def test_prune_refuses_corrupt_complete_language_artifact_without_deleting_checkpoint(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = Paths(root)
            manifest_sha = "a" * 64
            source_result = paths.jobs / "source" / "result.json"
            checkpoint = paths.jobs / "source" / "run" / "checkpoints"
            checkpoint.mkdir(parents=True)
            (checkpoint / "state.pt").write_bytes(b"checkpoint")
            source_result.parent.mkdir(parents=True, exist_ok=True)
            source_result.write_text(
                json.dumps({"status": "complete"}) + "\n", encoding="utf-8"
            )

            eval_root = paths.jobs / "eval"
            language_path = eval_root / "languages" / "eng_Latn.json"
            language_path.parent.mkdir(parents=True)
            language = {
                "language": "eng_Latn",
                "token_count": 2,
                "nll_sum": 4.0,
                "raw_nll": 2.0,
                "adjusted_nll_sum": 2.0,
                "atlas_tao_unigram_adjusted_loss": 1.0,
                "backend": {"backend_token_count": 2},
                "moe_routing": {"applicable": False, "evidence_available": True},
            }
            language_path.write_text(json.dumps(language) + "\n", encoding="utf-8")
            report = {
                "status": "complete",
                "coverage": {
                    "required_languages": ["eng_Latn"],
                    "observed_languages": ["eng_Latn"],
                    "missing_required_languages": [],
                },
                "aggregates": {
                    "primary": {"value": 1.0},
                    "secondary": {"value": 2.0},
                },
            }
            report["report_sha256"] = _payload_sha256(report)
            report_path = eval_root / "validation_report.json"
            report_path.write_text(json.dumps(report) + "\n", encoding="utf-8")
            evaluation = {
                "status": "complete",
                "coverage": {
                    "required_languages": ["eng_Latn"],
                    "evaluated_languages": ["eng_Latn"],
                    "missing_required_languages": [],
                },
                "moe_routing_diagnostics": {"model_is_moe": False},
                "languages": {
                    "eng_Latn": {
                        "path": str(language_path),
                        "sha256": _sha(language_path),
                        "token_count": 2,
                    }
                },
                "validation_report": {
                    "path": str(report_path),
                    "sha256": _sha(report_path),
                    "report_sha256": report["report_sha256"],
                },
            }
            evaluation["result_sha256"] = _payload_sha256(evaluation)
            eval_path = eval_root / "evaluation_manifest.json"
            eval_path.write_text(json.dumps(evaluation) + "\n", encoding="utf-8")
            manifest = {
                "manifest_sha256": manifest_sha,
                "output_root": str(root),
                "jobs": [
                    {
                        "job_id": "source",
                        "action": "production_train",
                        "outputs": [str(source_result)],
                    },
                    {
                        "job_id": "eval",
                        "action": "per_language_eval",
                        "outputs": [str(eval_path)],
                    },
                ],
            }
            _write_test_receipt(
                root,
                manifest_sha256=manifest_sha,
                job_id="source",
                status="complete",
                output_hashes={str(source_result): _sha(source_result)},
            )
            _write_test_receipt(
                root,
                manifest_sha256=manifest_sha,
                job_id="eval",
                status="complete",
                output_hashes={str(eval_path): _sha(eval_path)},
            )
            language_path.write_text("{}\n", encoding="utf-8")
            prune_job = {
                "job_id": "prune",
                "arguments": {
                    "source_jobs": ["source"],
                    "evidence_jobs": ["eval"],
                    "retained_jobs": [],
                },
            }
            with self.assertRaisesRegex(Exception, "artifact identity mismatch"):
                _run_checkpoint_prune(manifest, prune_job, paths)
            self.assertTrue((checkpoint / "state.pt").is_file())

    def test_prune_accepts_hash_valid_not_required_marker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = Paths(root)
            manifest_sha = "b" * 64
            source_result = paths.jobs / "source" / "result.json"
            checkpoint = paths.jobs / "source" / "checkpoints"
            checkpoint.mkdir(parents=True)
            (checkpoint / "state.pt").write_bytes(b"checkpoint")
            source_result.write_text(
                json.dumps({"status": "complete"}) + "\n", encoding="utf-8"
            )
            marker = paths.jobs / "eval" / "evaluation_manifest.json"
            marker.parent.mkdir(parents=True)
            marker.write_text(
                json.dumps({"status": "not_required"}) + "\n", encoding="utf-8"
            )
            manifest = {
                "manifest_sha256": manifest_sha,
                "output_root": str(root),
                "jobs": [
                    {
                        "job_id": "source",
                        "action": "prescribed_lr_schedule_probe",
                        "outputs": [str(source_result)],
                    },
                    {
                        "job_id": "eval",
                        "action": "per_language_eval",
                        "arguments": {"conditional": True},
                        "outputs": [str(marker)],
                    },
                ],
            }
            for job_id, status, output in (
                ("source", "complete", source_result),
                ("eval", "not_required", marker),
            ):
                _write_test_receipt(
                    root,
                    manifest_sha256=manifest_sha,
                    job_id=job_id,
                    status=status,
                    output_hashes={str(output): _sha(output)},
                )
            prune_job = {
                "job_id": "prune",
                "arguments": {
                    "source_jobs": ["source"],
                    "evidence_jobs": ["eval"],
                    "retained_jobs": [],
                    "retention_scope": "test",
                },
            }
            _run_checkpoint_prune(manifest, prune_job, paths)
            report = json.loads(
                (paths.control / "prune" / "prune.json").read_text(encoding="utf-8")
            )
        self.assertFalse(checkpoint.exists())
        self.assertGreater(report["bytes_freed"], 0)

    def test_manifest_hash_drift_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = build_manifest(
                spec_path=REPO_ROOT / DEFAULT_SPEC,
                runtime_path=REPO_ROOT / DEFAULT_RUNTIME,
                output_root=Path(tmp),
            )
            manifest["fresh_data_only"] = True
            with self.assertRaisesRegex(Exception, "hash mismatch"):
                validate_manifest(manifest, verify_inputs=False)

    def test_manifest_git_provenance_ignores_legacy_worktree_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = build_manifest(
                spec_path=REPO_ROOT / DEFAULT_SPEC,
                runtime_path=REPO_ROOT / DEFAULT_RUNTIME,
                output_root=Path(tmp),
            )
            for name in ("orchestration_repo", "megatron_bridge_submodule"):
                snapshot = manifest["git_provenance"][name]
                self.assertNotIn("dirty", snapshot)
                self.assertNotIn("status_sha256", snapshot)
                # Legacy manifests contain these fields. Their values must not
                # make unrelated untracked worktree files execution-critical.
                snapshot["dirty"] = True
                snapshot["status_sha256"] = "untracked-files-may-change"
            candidate = dict(manifest)
            candidate.pop("manifest_sha256")
            manifest["manifest_sha256"] = _payload_sha256(candidate)

            self.assertGreater(validate_manifest(manifest)["jobs"], 0)

    def test_manifest_git_provenance_records_but_does_not_block_tracked_drift(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = build_manifest(
                spec_path=REPO_ROOT / DEFAULT_SPEC,
                runtime_path=REPO_ROOT / DEFAULT_RUNTIME,
                output_root=Path(tmp),
            )
            manifest["git_provenance"]["orchestration_repo"][
                "tracked_diff_sha256"
            ] = "0" * 64
            candidate = dict(manifest)
            candidate.pop("manifest_sha256")
            manifest["manifest_sha256"] = _payload_sha256(candidate)

            self.assertGreater(validate_manifest(manifest)["jobs"], 0)

    def test_staged_submit_rejects_completed_array_with_missing_task_receipt(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime_path = root / "runtime.json"
            runtime_path.write_text(
                json.dumps(
                    {
                        "max_submit_slots_per_invocation": 500,
                        "bridge_python_executable": FROZEN_BRIDGE_PYTHON,
                        "data": {"runtime_env": FROZEN_DATA_ENV},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            jobs = [
                {
                    "job_id": "data_bootstrap_workers",
                    "stage": "data",
                    "action": "bootstrap_worker",
                    "resource": "cpu",
                    "dependencies": [],
                    "array": "0-1",
                    "arguments": {},
                    "outputs": [],
                    "gpu_tokens": 0,
                },
                {
                    "job_id": "data_tokenizer_metadata_preflight",
                    "stage": "data",
                    "action": "tokenizer_bootstrap_metadata_preflight",
                    "resource": "cpu",
                    "dependencies": ["data_bootstrap_workers"],
                    "array": None,
                    "arguments": {},
                    "outputs": [],
                    "gpu_tokens": 0,
                },
            ]
            manifest = {
                "schema_version": 2,
                "study_id": "multilingual_moe_ab_v2",
                "output_root": str(root),
                "repo_root": str(REPO_ROOT),
                "runtime_path": str(runtime_path),
                "fixed_input_sha256": {},
                "learning_rate_prescription": FROZEN_LR_PRESCRIPTION,
                "jobs": jobs,
                "gpu_hour_estimate": {"go_no_go": "go"},
            }
            manifest["manifest_sha256"] = _payload_sha256(manifest)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
            state = {
                "schema_version": 1,
                "manifest_sha256": manifest["manifest_sha256"],
                "jobs": {
                    "data_bootstrap_workers": {
                        "slurm_job_id": "10",
                        "state": "COMPLETED",
                    }
                },
            }
            state_path = root / "control" / "workflow_state.json"
            state_path.parent.mkdir(parents=True)
            state_path.write_text(json.dumps(state) + "\n", encoding="utf-8")
            _write_test_receipt(
                root,
                manifest_sha256=manifest["manifest_sha256"],
                job_id="data_bootstrap_workers",
                status="complete",
                output_hashes={},
                array_task_id="0",
            )
            with (
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.workflow.validate_manifest"
                ),
                self.assertRaisesRegex(Exception, "prior phase lacks complete"),
            ):
                submit_workflow(
                    manifest_path=manifest_path,
                    through_stage="tokenizer",
                )

    def test_retry_counts_and_resubmits_completed_scalar_and_array_without_receipts(
        self,
    ) -> None:
        class FakeExecutor:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def submit(self, **kwargs: object) -> str:
                self.calls.append(kwargs)
                return "101"

            def submit_array(self, **kwargs: object) -> str:
                self.calls.append(kwargs)
                return "102"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime_path = root / "runtime.json"
            runtime_path.write_text(
                json.dumps(
                    {
                        "max_submit_slots_per_invocation": 500,
                        "bridge_python_executable": FROZEN_BRIDGE_PYTHON,
                        "data": {"runtime_env": FROZEN_DATA_ENV},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            jobs = [
                {
                    "job_id": "storage_preflight",
                    "stage": "storage",
                    "action": "storage_preflight",
                    "resource": "cpu",
                    "dependencies": [],
                    "array": None,
                    "arguments": {},
                    "outputs": [],
                    "gpu_tokens": 0,
                },
                {
                    "job_id": "data_bootstrap_workers",
                    "stage": "data",
                    "action": "bootstrap_worker",
                    "resource": "cpu",
                    "dependencies": ["storage_preflight"],
                    "array": "0-199",
                    "arguments": {},
                    "outputs": [],
                    "gpu_tokens": 0,
                },
            ]
            manifest = {
                "schema_version": 2,
                "study_id": "multilingual_moe_ab_v2",
                "output_root": str(root),
                "repo_root": str(REPO_ROOT),
                "runtime_path": str(runtime_path),
                "fixed_input_sha256": {},
                "learning_rate_prescription": FROZEN_LR_PRESCRIPTION,
                "jobs": jobs,
                "gpu_hour_estimate": {"go_no_go": "go"},
            }
            manifest["manifest_sha256"] = _payload_sha256(manifest)
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
            state_path = root / "control" / "workflow_state.json"
            state_path.parent.mkdir(parents=True)
            state_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "manifest_sha256": manifest["manifest_sha256"],
                        "jobs": {
                            job["job_id"]: {"slurm_job_id": "old", "state": "COMPLETED"}
                            for job in jobs
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            receipts = root / "control" / "receipts"
            receipts.mkdir(parents=True)
            (receipts / "storage_preflight.json").write_text("{}\n", encoding="utf-8")
            (receipts / "data_bootstrap_workers.0.json").write_text(
                "{}\n", encoding="utf-8"
            )
            fake = FakeExecutor()
            with (
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.workflow.validate_manifest"
                ),
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.scheduler._resource_executor",
                    return_value=fake,
                ),
            ):
                submit_workflow(
                    manifest_path=path,
                    retry_failed=True,
                    dry_run=True,
                    through_stage="pilot",
                )
                self.assertTrue((receipts / "storage_preflight.json").is_file())
                self.assertTrue((receipts / "data_bootstrap_workers.0.json").is_file())
                fake.calls.clear()
                state = submit_workflow(
                    manifest_path=path,
                    retry_failed=True,
                    through_stage="pilot",
                )
            histories = {
                job_id: value["submission_history"]
                for job_id, value in state["jobs"].items()
            }
            quarantined_exist = all(
                Path(path).is_file()
                for history in histories.values()
                for path in history[0]["receipt_quarantine"]
            )
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(state["last_submission"]["submit_slots"], 201)
        self.assertTrue(quarantined_exist)
        self.assertEqual(
            set(histories), {"storage_preflight", "data_bootstrap_workers"}
        )
        for history in histories.values():
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["slurm_job_id"], "old")
            self.assertEqual(history[0]["state"], "COMPLETED")
            self.assertTrue(history[0]["receipt_quarantine"])

    def test_submit_is_idempotent_and_uses_afterok(self) -> None:
        class FakeExecutor:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def submit(self, **kwargs: object) -> str:
                self.calls.append(kwargs)
                return str(100 + len(self.calls))

            def submit_array(self, **kwargs: object) -> str:
                self.calls.append(kwargs)
                return str(100 + len(self.calls))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / "runtime.json"
            runtime.write_text(
                json.dumps(
                    {
                        "runtime": True,
                        "bridge_python_executable": FROZEN_BRIDGE_PYTHON,
                        "data": {"runtime_env": FROZEN_DATA_ENV},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            jobs = [
                {
                    "job_id": "first",
                    "stage": "test",
                    "action": "noop",
                    "resource": "cpu",
                    "dependencies": [],
                    "array": None,
                    "arguments": {},
                    "outputs": [],
                    "gpu_tokens": 0,
                },
                {
                    "job_id": "second",
                    "stage": "test",
                    "action": "noop",
                    "resource": "cpu",
                    "dependencies": ["first"],
                    "array": None,
                    "arguments": {},
                    "outputs": [],
                    "gpu_tokens": 0,
                },
            ]
            manifest = {
                "schema_version": 2,
                "study_id": "multilingual_moe_ab_v2",
                "output_root": str(root),
                "repo_root": str(REPO_ROOT),
                "runtime_path": str(runtime),
                "fixed_input_sha256": {},
                "learning_rate_prescription": FROZEN_LR_PRESCRIPTION,
                "jobs": jobs,
                "gpu_hour_estimate": {"go_no_go": "go"},
            }
            manifest["manifest_sha256"] = _payload_sha256(manifest)
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
            fake = FakeExecutor()
            with (
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.workflow.validate_manifest"
                ),
                patch(
                    "multilingual_megatron.experiments.studies.ab_v2.scheduler._resource_executor",
                    return_value=fake,
                ),
            ):
                submit_workflow(manifest_path=path)
                submit_workflow(manifest_path=path)

        self.assertEqual(len(fake.calls), 2)
        self.assertIsNone(fake.calls[0]["dependency"])
        self.assertEqual(fake.calls[1]["dependency"], "afterok:101")


if __name__ == "__main__":
    unittest.main()
