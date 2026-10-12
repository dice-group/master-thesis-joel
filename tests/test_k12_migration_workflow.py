from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from multilingual_megatron.experiments.scaling.k12_migration import workflow as workflow


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class WorkflowFixture:
    def __init__(self, root: Path) -> None:
        self.predecessor = root / "predecessor"
        self.successor = root / "successor"
        corpus = self.predecessor / "corpus"
        release = corpus / "release_32b"
        old_plan = corpus / "recovery_v2" / "sampling_plan_32b_refined.json"
        old_bootstrap = corpus / "recovery_v2" / "production_bootstrap"
        _write(old_plan, {"fixture": "plan"})
        _write(old_bootstrap / "bootstrap_manifest.json", {"fixture": "bootstrap"})
        _write(
            release / "corpus_manifest.json",
            {
                "ready": True,
                "release_status": "ready",
                "languages": {f"lang_{index:03d}": {} for index in range(200)},
                "inputs": {
                    "sampling_plan": {"path": str(old_plan)},
                    "bootstrap_manifest": {
                        "path": str(old_bootstrap / "bootstrap_manifest.json")
                    },
                },
            },
        )
        _write(release / "hash_manifest.json", {"fixture": "release-hashes"})
        tokenized = corpus / "tokenized"
        prefix = {
            "prefix": str(corpus / "recovery_v2/tokenization/rank/prefix"),
            "bin_size_bytes": 1024,
            "idx_size_bytes": 128,
            "bin_sha256": "b" * 64,
            "idx_sha256": "c" * 64,
        }
        for name in (
            "megatron_data_manifest.json",
            "validation_megatron_data_manifest.json",
            "tokenization_report.json",
        ):
            _write(tokenized / name, {"fixture": name, "artifacts": [prefix]})
        for relative in workflow.migration.UPSTREAM_ADOPTION_PATHS:
            target = self.predecessor / relative
            if target.suffix:
                _write(target, {"fixture": relative})
            else:
                (target / "fixture.bin").parent.mkdir(parents=True, exist_ok=True)
                (target / "fixture.bin").write_bytes(b"fixture")
        _write(self.predecessor / "control" / "data_audit.json", {"pass": True})
        _write(
            self.predecessor / "control" / "launch_manifest.json",
            {"manifest_sha256": "a" * 64},
        )
        seal = {
            "schema_version": 1,
            "status": "sealed",
            "release_root": str(self.predecessor.resolve()),
        }
        seal["seal_payload_sha256"] = workflow.canonical_json_sha256(seal)
        _write(self.predecessor / "control" / "data_artifact_seal.json", seal)
        self.runtime = root / "runtime.json"
        _write(
            self.runtime,
            {
                "schema_version": 1,
                "output_root": str(self.successor.resolve()),
                "bridge_python_executable": sys.executable,
                "max_submit_slots_per_invocation": 500,
                "seeds": {"data": 42},
                "resources": {
                    "cpu": {
                        "partition": "normal",
                        "gres": "none",
                        "cpus_per_task": 4,
                        "mem": "32G",
                        "time": "04:00:00",
                        "module_init": "",
                        "modules": [],
                        "conda_base": "none",
                        "conda_env": "none",
                        "extra_sbatch_flags": ["--export=NIL"],
                    },
                    "cpu_streaming": {
                        "partition": "normal",
                        "gres": "none",
                        "cpus_per_task": 8,
                        "mem": "64G",
                        "time": "72:00:00",
                        "module_init": "",
                        "modules": [],
                        "conda_base": "none",
                        "conda_env": "none",
                        "extra_sbatch_flags": ["--export=NIL"],
                    },
                    "cpu_largemem": {
                        "partition": "normal",
                        "gres": "none",
                        "cpus_per_task": 32,
                        "mem": "256G",
                        "time": "72:00:00",
                        "module_init": "",
                        "modules": [],
                        "conda_base": "none",
                        "conda_env": "none",
                        "extra_sbatch_flags": ["--export=NIL"],
                    },
                },
                "data": {
                    "mode": "adopt_k12_migration",
                    "adoption_predecessor_root": str(self.predecessor.resolve()),
                    "tokenization_array_ranks": 200,
                    "tokenization_array": "0-199%32",
                    "tokenization_workers_per_rank": 8,
                    "tokenization_plan_verification_workers": 32,
                    "tokenization_partitions_per_language": 1,
                    "bootstrap_target_unique_documents": 10_000,
                    "bootstrap_target_utf8_bytes": 64 * 1024 * 1024,
                    "calibration_documents_per_language": 1_000,
                    "validation_candidate_fraction": 0.3,
                    "production_safety_margin": 1.1,
                    "runtime_env": {"TMPDIR": str(root / "tmp")},
                },
                "storage": {
                    "post_allocation_free_headroom_bytes": 3 * 1024**4,
                },
            },
        )
        self.manifest = workflow.build_manifest(
            runtime_path=self.runtime,
            predecessor_root=self.predecessor,
            output_root=self.successor,
        )
        self.manifest_path = workflow.write_manifest(self.manifest)


class FakeExecutor:
    def __init__(self, base: int = 1000) -> None:
        self.calls: list[dict[str, object]] = []
        self.base = base

    def submit(self, **kwargs: object) -> str:
        self.calls.append({"kind": "scalar", **kwargs})
        return str(self.base + len(self.calls))

    def submit_array(self, **kwargs: object) -> str:
        self.calls.append({"kind": "array", **kwargs})
        return str(self.base + len(self.calls))


class K12MigrationWorkflowTests(unittest.TestCase):
    def test_manifest_rejects_insufficient_plan_verifier_cpus(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = WorkflowFixture(Path(temporary))
            runtime = json.loads(fixture.runtime.read_text(encoding="utf-8"))
            runtime["resources"]["cpu_largemem"]["cpus_per_task"] = 31
            _write(fixture.runtime, runtime)
            with self.assertRaisesRegex(
                workflow.K12MigrationWorkflowError,
                "cpu_largemem must provide at least 32 CPUs",
            ):
                workflow.build_manifest(
                    runtime_path=fixture.runtime,
                    predecessor_root=fixture.predecessor,
                    output_root=fixture.successor,
                )

    def test_manifest_rejects_tokenization_oversubscription(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = WorkflowFixture(Path(temporary))
            runtime = json.loads(fixture.runtime.read_text(encoding="utf-8"))
            runtime["resources"]["cpu_streaming"]["cpus_per_task"] = 7
            _write(fixture.runtime, runtime)
            with self.assertRaisesRegex(
                workflow.K12MigrationWorkflowError,
                "tokenization workers per rank.*may not exceed",
            ):
                workflow.build_manifest(
                    runtime_path=fixture.runtime,
                    predecessor_root=fixture.predecessor,
                    output_root=fixture.successor,
                )

    def test_manifest_is_cpu_only_and_freezes_exact_parallel_dag(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = WorkflowFixture(Path(temporary))
            manifest = fixture.manifest
            self.assertEqual(manifest["contract"]["language_counts"], [1, 12, 50, 200])
            self.assertTrue(manifest["contract"]["no_c_or_d_ladders"])
            self.assertTrue(
                manifest["engine_provenance"]["megatron_bridge"]["clean"]
            )
            self.assertEqual(
                manifest["contract"]["tokenization_reuse_materialization"],
                "verified_content_copy_distinct_inode",
            )
            by_id = {row["job_id"]: row for row in manifest["jobs"]}
            self.assertEqual(by_id["adopt_copy"]["array"], "0-6%7")
            self.assertEqual(by_id["acquisition_workers"]["array"], "0-8%9")
            self.assertEqual(
                by_id["acquisition_workers"]["dependencies"],
                ["acquisition_preflight"],
            )
            self.assertEqual(by_id["bootstrap_copy_workers"]["array"], "0-31%32")
            self.assertEqual(by_id["finalizer_workers"]["array"], "0-14%15")
            self.assertEqual(by_id["release_copy_workers"]["array"], "0-31%32")
            self.assertEqual(by_id["tokenize_workers"]["array"], "0-199%32")
            self.assertEqual(by_id["tokenize_plan"]["resource"], "cpu_largemem")
            self.assertEqual(
                by_id["predecessor_seal_postflight"]["dependencies"],
                ["tokenize_merge"],
            )
            self.assertEqual(manifest["submit_slots"], 309)
            self.assertGreater(
                manifest["storage_estimate"]["required_available_bytes_at_preflight"],
                3 * 1024**4,
            )
            fixed_inputs = set(manifest["fixed_inputs"])
            self.assertIn(
                str(
                    workflow._abs(
                        "src/multilingual_megatron/pipeline/stages/tokenization/tools/"
                        "run_megatron_preprocess.py"
                    )
                ),
                fixed_inputs,
            )
            self.assertIn(
                str(
                    workflow._abs(
                        "external/Megatron-Bridge/3rdparty/Megatron-LM/tools/"
                        "preprocess_data.py"
                    )
                ),
                fixed_inputs,
            )
            for profile in manifest["resource_profiles"].values():
                self.assertEqual(profile["gres"], "none")
                self.assertNotIn("gpu", profile["partition"].lower())

    def test_parallel_adoption_uses_copy_and_preserves_predecessor_inode(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = WorkflowFixture(Path(temporary))
            relative = "corpus/token_calibration.json"
            task = workflow.migration.UPSTREAM_ADOPTION_PATHS.index(relative)
            source = fixture.predecessor / relative
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text('{"calibration": true}\n', encoding="utf-8")
            os.chmod(source, 0o644)
            source_identity = (source.stat().st_dev, source.stat().st_ino, source.stat().st_mode)
            workflow._run_adoption_copy(fixture.manifest, task)
            destination = fixture.successor / relative
            self.assertEqual(destination.read_bytes(), source.read_bytes())
            self.assertNotEqual(
                (destination.stat().st_dev, destination.stat().st_ino),
                source_identity[:2],
            )
            self.assertEqual(source.stat().st_mode, source_identity[2])
            self.assertFalse(destination.stat().st_mode & 0o222)
            evidence = workflow._completion_path(
                fixture.manifest,
                workflow._job_by_id(fixture.manifest, "adopt_copy"),
                task,
            )
            payload = json.loads(evidence.read_text(encoding="utf-8"))
            self.assertEqual(
                payload["method"],
                "parallel_verified_copy_no_predecessor_inode_sharing",
            )
            # An exact partial/result replay is a no-op, while changed content
            # fails closed instead of being overwritten.
            workflow._run_adoption_copy(fixture.manifest, task)
            os.chmod(destination, 0o644)
            destination.write_text("tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(
                workflow.K12MigrationWorkflowError, "partial adoption target differs"
            ):
                workflow._run_adoption_copy(fixture.manifest, task)

    def test_submit_uses_afterok_and_never_requests_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = WorkflowFixture(Path(temporary))
            fake = FakeExecutor()
            state = workflow.submit_workflow(
                fixture.manifest_path,
                dry_run=True,
                executor_factory=lambda _manifest, _resource: fake,
            )
            self.assertEqual(len(fake.calls), 20)
            self.assertIsNone(fake.calls[0]["dependency"])
            self.assertEqual(fake.calls[1]["dependency"], "afterok:1001")
            self.assertEqual(fake.calls[2]["dependency"], "afterok:1002")
            self.assertEqual(fake.calls[2]["kind"], "array")
            self.assertEqual(fake.calls[2]["array"], "0-6%7")
            self.assertEqual(fake.calls[-1]["dependency"], "afterok:1019")
            self.assertEqual(len(state["jobs"]), 20)
            self.assertTrue(
                all(
                    value["resource"] in {"cpu", "cpu_largemem", "cpu_streaming"}
                    for value in state["jobs"].values()
                )
            )

    def test_submit_rejects_nested_slurm(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = WorkflowFixture(Path(temporary))
            with patch.dict(os.environ, {"SLURM_JOB_ID": "123"}):
                with self.assertRaisesRegex(
                    workflow.K12MigrationWorkflowError, "nested Slurm"
                ):
                    workflow.submit_workflow(fixture.manifest_path, dry_run=True)

    def test_terminal_retry_rebuilds_dependencies_and_preserves_task_receipts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = WorkflowFixture(Path(temporary))
            first = FakeExecutor(1000)
            initial = workflow.submit_workflow(
                fixture.manifest_path,
                executor_factory=lambda _manifest, _resource: first,
            )
            adopt = workflow._job_by_id(fixture.manifest, "adopt_copy")
            source = fixture.predecessor / workflow.migration.UPSTREAM_ADOPTION_PATHS[0]
            self.assertTrue(source.exists())
            workflow._run_adoption_copy(fixture.manifest, 0)
            workflow._write_receipt(fixture.manifest, adopt, 0, recovered=False)
            preserved = workflow._receipt_path(fixture.manifest, adopt, 0)
            preserved_hash = workflow.sha256_file(preserved)
            terminal = {
                str(raw["slurm_job_id"]): (
                    "FAILED" if job_id == "storage_preflight" else "PENDING"
                )
                for job_id, raw in initial["jobs"].items()
            }
            retried = FakeExecutor(2000)
            cancelled: list[str] = []
            state = workflow.submit_workflow(
                fixture.manifest_path,
                retry_failed=True,
                executor_factory=lambda _manifest, _resource: retried,
                query_states=lambda _ids: terminal,
                query_pending_reasons=lambda ids: {
                    str(value): "DependencyNeverSatisfied" for value in ids
                },
                cancel_jobs=lambda ids: cancelled.extend(map(str, ids)),
            )
            self.assertEqual(len(retried.calls), 20)
            self.assertEqual(retried.calls[1]["dependency"], "afterok:2001")
            self.assertEqual(retried.calls[-1]["dependency"], "afterok:2019")
            self.assertEqual(workflow.sha256_file(preserved), preserved_hash)
            self.assertEqual(len(cancelled), 19)
            self.assertEqual(
                state["jobs"]["storage_preflight"]["submission_history"][0][
                    "slurm_job_id"
                ],
                "1001",
            )
            self.assertTrue(
                state["jobs"]["adopt_copy"]["submission_history"][0][
                    "stale_dependency_cancelled"
                ]
            )

    def test_tokenization_worker_command_requires_verified_predecessor_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = WorkflowFixture(Path(temporary))
            row = workflow._job_by_id(fixture.manifest, "tokenize_workers")
            rank_root = (
                fixture.successor
                / "corpus"
                / "tokenization_work"
                / "ranks"
                / "rank_00007"
            )
            rank_root.mkdir(parents=True)
            (rank_root / "partial.bin").write_bytes(b"partial")
            commands: list[list[str]] = []
            with patch.object(workflow, "_run_command", side_effect=lambda value: commands.append(list(value))):
                workflow._run_action(fixture.manifest, row, 7)
            command = commands[0]
            self.assertFalse(rank_root.exists())
            self.assertTrue(
                list(
                    (
                        fixture.successor
                        / "control"
                        / "k12_migration"
                        / "retry_quarantine"
                    ).glob("tokenize_rank_00007.*")
                )
            )
            self.assertIn("--reuse-tokenized-root", command)
            self.assertIn("--reuse-corpus-manifest", command)
            self.assertEqual(command[command.index("--rank") + 1], "7")
            self.assertEqual(
                command[command.index("--reuse-corpus-manifest") + 1],
                str(fixture.predecessor / "corpus/release_32b/corpus_manifest.json"),
            )

    def test_tokenization_plan_uses_32_parallel_hash_verifiers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = WorkflowFixture(Path(temporary))
            row = workflow._job_by_id(fixture.manifest, "tokenize_plan")
            commands: list[list[str]] = []
            with patch.object(
                workflow,
                "_run_command",
                side_effect=lambda value: commands.append(list(value)),
            ):
                workflow._run_action(fixture.manifest, row, None)
            command = commands[0]
            self.assertEqual(
                command[command.index("--verification-workers") + 1], "32"
            )

    def test_acquisition_worker_uses_exact_nine_language_map_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = WorkflowFixture(Path(temporary))
            row = workflow._job_by_id(fixture.manifest, "acquisition_workers")
            language_root = (
                workflow._paths_from_manifest(fixture.manifest).incremental_bootstrap
                / workflow.ACQUISITION_LANGUAGES[3]
            )
            language_root.mkdir(parents=True, exist_ok=True)
            partial = language_root / "train.jsonl"
            partial.write_text("partial\n", encoding="utf-8")
            commands: list[list[str]] = []
            with patch.object(
                workflow,
                "_run_command",
                side_effect=lambda value: commands.append(list(value)),
            ):
                workflow._run_action(fixture.manifest, row, 3)
            self.assertEqual(len(commands), 1)
            self.assertFalse(partial.exists())
            worker = commands[0]
            preflight_row = workflow._job_by_id(
                fixture.manifest, "acquisition_preflight"
            )
            with patch.object(
                workflow,
                "_run_command",
                side_effect=lambda value: commands.append(list(value)),
            ):
                workflow._run_action(fixture.manifest, preflight_row, None)
            preflight = commands[1]
            self.assertIn("--metadata-preflight", preflight)
            self.assertNotIn("--language", preflight)
            self.assertEqual(worker[worker.index("--language-index") + 1], "3")
            for command in commands:
                self.assertEqual(
                    command[command.index("--language-map") + 1],
                    str(workflow._language_map(200)),
                )
                self.assertEqual(
                    command[command.index("--language-selection-map") + 1],
                    str(workflow._paths_from_manifest(fixture.manifest).acquisition_map),
                )
                self.assertEqual(
                    command[command.index("--incremental-from") + 1],
                    str(workflow._paths_from_manifest(fixture.manifest).predecessor_bootstrap),
                )

    def test_bootstrap_copy_array_chunks_all_language_owned_workers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = WorkflowFixture(Path(temporary))
            row = workflow._job_by_id(fixture.manifest, "bootstrap_copy_workers")
            observed: list[int] = []

            def fake_run(command: list[str]) -> None:
                index = int(command[command.index("--language-index") + 1])
                work_root = Path(command[command.index("--work-root") + 1])
                observed.append(index)
                receipt = {
                    "schema_version": 1,
                    "tool_id": workflow.migration.TOOL_ID,
                    "command": "bootstrap-merge-worker",
                    "status": "complete",
                    "language_index": index,
                    "predecessor_inode_sharing": False,
                }
                receipt["receipt_sha256"] = workflow.canonical_json_sha256(receipt)
                _write(work_root / "receipts" / f"bootstrap.{index:03d}.json", receipt)

            with patch.object(workflow, "_run_command", side_effect=fake_run):
                workflow._run_parallel_copy_worker(
                    fixture.manifest, row, 31, kind="bootstrap"
                )
            self.assertEqual(observed, [31, 63, 95, 127, 159, 191])
            workflow._verify_completion_artifact(fixture.manifest, row, 31)


if __name__ == "__main__":
    unittest.main()
