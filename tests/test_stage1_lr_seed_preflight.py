from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from multilingual_megatron.experiments.thesis.ab_v2.common import (
    WorkflowError,
    _atomic_json,
)
from multilingual_megatron.experiments.thesis.ab_v2.common import _load_object
from multilingual_megatron.experiments.thesis.stage1_lr_seed import preflight
from multilingual_megatron.experiments.thesis.stage1_lr_seed.a100_tp2 import (
    TP4_TOPOLOGY,
)


RUNTIME_PATH = (
    REPO_ROOT
    / "configs/scaling_law/stage1_lr_seed_v1/workflow_runtime_noctua2_a100.json"
)


class Stage1A100PreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.data_root = self.root / "immutable_data"
        self.output_root = self.root / "preflight"
        self.runtime = _load_object(RUNTIME_PATH)
        self.data_evidence = {
            "data_root": str(self.data_root.resolve()),
            "launch_manifest": {
                "path": str(self.data_root / "control" / "launch_manifest.json"),
                "sha256": "a" * 64,
                "resolved_payload_sha256": "b" * 64,
            },
            "data_seal": {
                "path": str(self.data_root / "control" / "data_artifact_seal.json"),
                "sha256": "c" * 64,
                "seal_payload_sha256": "d" * 64,
                "file_count": 1,
            },
            "critical_artifact_sha256": {"fixture": "e" * 64},
        }

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    @staticmethod
    def _tp4_health() -> dict[str, object]:
        return {
            "status": "complete",
            "details": {
                "cuda_device_count": 4,
                "gpu_memory_gb_class": 40,
                "apex_import": "/tmp/apex/__init__.py",
                "apex_fused_weight_gradient_mlp_import": "/tmp/fused_weight_gradient_mlp_cuda.so",
            },
        }

    def _write_data_smoke_receipt(self) -> Path:
        report_path = self.output_root / "control" / "megatron_indexed_data_smoke.json"
        report = {"status": "passed", "pass": True}
        report["report_payload_sha256"] = preflight._payload_sha256(report)
        _atomic_json(report_path, report)
        receipt_path = preflight._data_smoke_receipt_path(self.output_root)
        receipt = preflight._signed(
            {
                "schema": preflight.SCHEMA,
                "schema_version": 1,
                "status": "complete",
                "runtime": preflight._source_descriptor(RUNTIME_PATH, self.runtime),
                "immutable_data": self.data_evidence,
                "smoke_report": {
                    "path": str(report_path.resolve()),
                    "sha256": preflight._file_sha256(report_path),
                    "report_payload_sha256": report["report_payload_sha256"],
                },
                "runtime_seconds": 1.0,
            },
            field="receipt_sha256",
        )
        _atomic_json(receipt_path, receipt)
        return receipt_path

    def _manifest(self) -> dict[str, object]:
        self._write_data_smoke_receipt()
        with (
            patch.object(preflight, "_verify_immutable_data", return_value=self.data_evidence),
            patch.object(preflight, "_read_environment_health", return_value=self._tp4_health()),
        ):
            return preflight.build_preflight_manifest(
                runtime_path=RUNTIME_PATH,
                data_root=self.data_root,
                output_root=self.output_root,
            )

    def test_manifest_requires_compute_node_reader_receipt(self) -> None:
        with (
            patch.object(preflight, "_verify_immutable_data", return_value=self.data_evidence),
            patch.object(preflight, "_read_environment_health", return_value=self._tp4_health()),
        ):
            with self.assertRaisesRegex(WorkflowError, "reader smoke receipt is missing"):
                preflight.build_preflight_manifest(
                    runtime_path=RUNTIME_PATH,
                    data_root=self.data_root,
                    output_root=self.output_root,
                )

    def test_data_plan_requires_recorded_a100_health(self) -> None:
        with patch.object(preflight, "_read_environment_health", side_effect=WorkflowError("health receipt has not been recorded")):
            with self.assertRaisesRegex(WorkflowError, "health receipt has not been recorded"):
                preflight.plan_data_verification(
                    runtime_path=RUNTIME_PATH,
                    data_root=self.data_root,
                    output_root=self.output_root,
            )

    def test_health_applies_the_profile_runtime_environment(self) -> None:
        with patch.dict(preflight.os.environ, {"CONDA_PREFIX": "/tmp/a100-env"}, clear=True):
            resolved = preflight._apply_runtime_environment(self.runtime)
        self.assertEqual(resolved["LD_LIBRARY_PATH"], "/tmp/a100-env/lib")
        self.assertEqual(resolved["BRIDGE_THROUGHPUT_WINDOW_SIZE"], "32")

    def test_health_requires_top_level_apex_evidence(self) -> None:
        runtime = copy.deepcopy(self.runtime)
        receipt_path = self.root / "health.json"
        receipt = preflight._signed(
            {
                "schema": preflight.SCHEMA,
                "schema_version": 1,
                "status": "complete",
                "details": {
                    "gpu_memory_gb_class": 40,
                    "apex_fused_weight_gradient_mlp_import": "/tmp/fused_weight_gradient_mlp_cuda.so",
                },
            },
            field="receipt_sha256",
        )
        _atomic_json(receipt_path, receipt)
        campaign = runtime["lr_seed_campaign"]
        campaign["environment_health_evidence"] = str(receipt_path.resolve())
        campaign["environment_health_receipt_sha256"] = preflight._file_sha256(receipt_path)
        with self.assertRaisesRegex(WorkflowError, "apex_import"):
            preflight._read_environment_health(runtime)

        receipt["details"]["apex_import"] = "/tmp/apex/__init__.py"
        receipt = preflight._signed(receipt, field="receipt_sha256")
        _atomic_json(receipt_path, receipt)
        campaign["environment_health_receipt_sha256"] = preflight._file_sha256(receipt_path)
        with self.assertRaisesRegex(WorkflowError, "exactly four CUDA devices"):
            preflight._read_environment_health(runtime)

        receipt["details"]["cuda_device_count"] = 4
        receipt = preflight._signed(receipt, field="receipt_sha256")
        _atomic_json(receipt_path, receipt)
        campaign["environment_health_receipt_sha256"] = preflight._file_sha256(receipt_path)
        self.assertEqual(preflight._read_environment_health(runtime)["status"], "complete")

    def test_manifest_is_exact_nine_cell_bounded_matrix(self) -> None:
        manifest = self._manifest()
        preflight._validate_manifest(manifest)
        cells = manifest["cells"]
        self.assertEqual(len(cells), 9)
        self.assertEqual(
            {(cell["experts"], cell["global_batch_size"]) for cell in cells},
            {(experts, gbs) for experts in (1, 16, 32) for gbs in (32, 64, 128)},
        )
        self.assertEqual(
            [cell["cell_id"] for cell in cells if cell["per_language_validation_smoke"]],
            ["b_e01_gbs128", "b_e16_gbs128", "b_e32_gbs128"],
        )
        by_id = {cell["cell_id"]: cell for cell in cells}
        self.assertEqual(by_id["b_e01_gbs032"]["micro_batch_size"], 16)
        self.assertEqual(by_id["b_e16_gbs032"]["micro_batch_size"], 16)
        self.assertEqual(by_id["b_e16_gbs064"]["micro_batch_size"], 32)
        self.assertEqual(by_id["b_e32_gbs032"]["micro_batch_size"], 16)
        self.assertEqual(by_id["b_e32_gbs128"]["micro_batch_size"], 32)
        self.assertTrue(
            all(cell["total_iterations"] == 48 for cell in cells)
        )
        self.assertTrue(
            all(cell["execution_topology"] == TP4_TOPOLOGY for cell in cells)
        )

    def test_preflight_array_is_render_only_and_serial(self) -> None:
        manifest = self._manifest()
        script = preflight._render_cells_slurm(
            manifest_path=self.root / "manifest.json",
            manifest=manifest,
            runtime=self.runtime,
        )
        self.assertIn("#SBATCH --array=0-8%1", script)
        self.assertIn("#SBATCH --partition=gpu", script)
        self.assertIn("#SBATCH --gres=gpu:a100:4", script)
        self.assertIn("#SBATCH --nodes=2", script)
        self.assertIn("source /etc/profile", script)
        self.assertLess(script.index("source /etc/profile"), script.index("set -euo pipefail"))
        self.assertLess(script.index("conda activate"), script.index("set -euo pipefail"))
        self.assertNotIn("sbatch ", script)


    def test_explicit_rerun_does_not_reuse_complete_receipt(self) -> None:
        manifest = self._manifest()
        manifest_path = self.root / "manifest.json"
        _atomic_json(manifest_path, manifest)
        cell = manifest["cells"][0]
        receipt_path = preflight._cell_receipt_path(self.output_root, cell["cell_id"])
        _atomic_json(
            receipt_path,
            preflight._signed(
                {
                    "status": "complete",
                    "manifest_sha256": manifest["manifest_sha256"],
                    "cell_contract_sha256": cell["cell_contract_sha256"],
                },
                field="receipt_sha256",
            ),
        )
        with (
            patch.object(preflight, "_read_data_smoke"),
            patch.object(preflight, "_verify_immutable_data", return_value=self.data_evidence),
            patch.object(
                preflight, "_run_cell_training", return_value={"status": "complete"}
            ) as run_training,
        ):
            result = preflight.run_cell(manifest_path=manifest_path, cell_index=0, rerun=True)
        self.assertEqual(result["status"], "complete")
        run_training.assert_called_once()
        self.assertEqual(len(list((receipt_path.parent / "archive").glob("*.json"))), 1)

    def test_verified_content_copy_receipt_binds_target_identities(self) -> None:
        data_root = self.root / "copied_immutable"
        control = data_root / "control"
        payload = data_root / "corpus" / "tokenization_work" / "shard.bin"
        payload.parent.mkdir(parents=True)
        control.mkdir(parents=True)
        payload.write_bytes(b"immutable-stage1-payload")
        payload.chmod(0o444)
        relative = "corpus/tokenization_work/shard.bin"
        seal = {
            "status": "sealed",
            "files": {
                relative: {
                    "sha256": preflight._file_sha256(payload),
                    "stat": preflight._stat_identity(payload),
                }
            },
            "directories": {},
        }
        seal["seal_payload_sha256"] = preflight._payload_sha256(seal)
        seal_path = control / "data_artifact_seal.json"
        _atomic_json(seal_path, seal)
        target = {
            "data_root": str(data_root.resolve()),
            "data_seal": preflight._data_seal_descriptor(seal_path, seal),
        }
        receipt = preflight._signed(
            {
                "schema": preflight.CONTENT_COPY_SCHEMA,
                "schema_version": 1,
                "status": "complete",
                "target": target,
                "file_identities": {
                    relative: {
                        "sha256": preflight._file_sha256(payload),
                        "stat": preflight._stable_content_copy_identity(payload),
                    }
                },
                "directory_identities": {},
            },
            field="content_copy_seal_payload_sha256",
        )
        receipt_path = preflight._content_copy_seal_path(data_root)
        _atomic_json(receipt_path, receipt)
        runtime = {
            "data": {
                "access_mode": "verified_content_copy_distinct_inode",
                "content_copy": {
                    "mode": "verified_content_copy_distinct_inode",
                    "seal_path": str(receipt_path.resolve()),
                    "seal_sha256": preflight._file_sha256(receipt_path),
                    "source_data_seal_sha256": preflight._file_sha256(seal_path),
                    "source_data_seal_payload_sha256": seal["seal_payload_sha256"],
                },
            }
        }
        evidence = preflight._verify_content_copy_seal(
            data_root=data_root.resolve(), seal_path=seal_path, seal=seal, runtime=runtime
        )
        self.assertEqual(evidence["content_copy"]["verified_file_count"], 1)
    def test_microbatch_reduction_requires_matching_cuda_oom_receipt(self) -> None:
        manifest = self._manifest()
        manifest_path = self.root / "manifest.json"
        _atomic_json(manifest_path, manifest)
        with self.assertRaisesRegex(WorkflowError, "CUDA OOM"):
            preflight.reconfigure_expert_microbatch(
                manifest_path=manifest_path,
                experts=16,
                plateau_micro_batch_size=32,
                reason="candidate reduction",
            )

        cell = next(row for row in manifest["cells"] if row["cell_id"] == "b_e16_gbs128")
        receipt = preflight._signed(
            {
                "schema": preflight.SCHEMA,
                "schema_version": 1,
                "status": "failed",
                "manifest": str(manifest_path),
                "manifest_sha256": manifest["manifest_sha256"],
                "cell": cell,
                "cell_contract_sha256": cell["cell_contract_sha256"],
                "failure_reason": "cuda_oom",
                "error": "CUDA out of memory",
            },
            field="receipt_sha256",
        )
        _atomic_json(
            preflight._cell_receipt_path(self.output_root, cell["cell_id"]),
            receipt,
        )
        result = preflight.reconfigure_expert_microbatch(
            manifest_path=manifest_path,
            experts=16,
            plateau_micro_batch_size=32,
            reason="recorded E16/G128 CUDA OOM",
        )
        self.assertEqual(result["status"], "amended_pending_rerun")
        amended = _load_object(manifest_path)
        amended_cells = [
            row for row in amended["cells"] if int(row["experts"]) == 16
        ]
        self.assertEqual({row["plateau_micro_batch_size"] for row in amended_cells}, {32})
        self.assertEqual(result["rerun_cell_indices"], [3, 4, 5])
        self.assertIn(manifest["manifest_sha256"], amended["accepted_prior_manifest_sha256"])
        self.assertIn(amended["manifest_sha256"], preflight._accepted_manifest_sha256s(amended))
        self.assertIn(manifest["manifest_sha256"], preflight._accepted_manifest_sha256s(amended))

    def test_walltime_rounds_up_conservatively(self) -> None:
        self.assertEqual(preflight._slurm_time(1.0), "00:30:00")
        self.assertEqual(preflight._slurm_time(31 * 60), "00:45:00")


if __name__ == "__main__":
    unittest.main()
