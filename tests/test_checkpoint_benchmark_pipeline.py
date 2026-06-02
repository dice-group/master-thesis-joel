from __future__ import annotations

import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def _write_completed_training(train_root: Path, run_id: str) -> None:
    run_dir = train_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "train_results.json").write_text(
        json.dumps(
            {
                "backend": "megatron_bridge",
                "recipe": "test_recipe",
                "dataset": "llm-pretrain",
                "status": "complete",
                "train_runtime": 1.0,
                "train_loss": None,
                "num_input_tokens_seen": 1024,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "trainer_state.json").write_text(
        json.dumps({"backend": "megatron_bridge", "status": "complete", "global_step": 10}),
        encoding="utf-8",
    )
    (run_dir / ".training_complete").write_text("ok\n", encoding="utf-8")
    (run_dir / "training_run_manifest.json").write_text(
        json.dumps({"schema_version": 1, "status": "complete", "run_id": run_id}),
        encoding="utf-8",
    )
    checkpoint = run_dir / "checkpoints" / "iter_0000010"
    checkpoint.mkdir(parents=True, exist_ok=True)


def _ctx(root: Path) -> SimpleNamespace:
    return SimpleNamespace(
        active_stages=["checkpoint_conversion", "benchmark"],
        args=SimpleNamespace(dry_run=False, run_id=[]),
        benchmark_cfg={"enabled": True, "backend": "bridge_artifacts"},
        benchmark_root=root / "benchmarks",
        env={},
        executor=None,
        force_stages=set(),
        logger=logging.getLogger("test"),
        logs_root=root / "logs",
        output_root=root / "out",
        profile={
            "checkpoint_conversion": {
                "enabled": True,
                "output_dir": str(root / "exports"),
                "mode": "manifest",
            }
        },
        repo_root=REPO_ROOT,
        sampled_dir=root / "sampled",
        sampled_manifest=root / "sampled" / "sample_manifest.json",
        sample_cfg={},
        state_path=root / "state" / "pipeline_state.json",
        tokenize_cfg={},
        tokenized_dir=root / "tokenized",
        train_cfg={
            "runs": [
                {"id": "run_a", "kind": "megatron_bridge", "backend": "megatron_bridge", "recipe": "test_recipe"}
            ]
        },
        train_root=root / "runs",
    )


class CheckpointBenchmarkPipelineTest(unittest.TestCase):
    def test_checkpoint_conversion_manifest_mode_writes_export_index(self) -> None:
        from multilingual_megatron.pipeline.stages.checkpoint_conversion.stage import stage_checkpoint_conversion

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_completed_training(root / "runs", "run_a")
            ctx = _ctx(root)

            stage_checkpoint_conversion(ctx)

            run_manifest = json.loads((root / "exports" / "run_a" / "checkpoint_export_manifest.json").read_text())
            index = json.loads((root / "exports" / "checkpoint_exports.json").read_text())
            self.assertEqual(run_manifest["status"], "checkpoint_exported")
            self.assertTrue(run_manifest["latest_checkpoint_exists"])
            self.assertTrue(run_manifest["latest_checkpoint"].endswith("iter_0000010"))
            self.assertEqual(index["runs"]["run_a"]["status"], "checkpoint_exported")

    def test_checkpoint_conversion_manifest_mode_handles_missing_checkpoint_dir(self) -> None:
        from multilingual_megatron.pipeline.stages.checkpoint_conversion.stage import stage_checkpoint_conversion

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_completed_training(root / "runs", "run_a")
            for path in (root / "runs" / "run_a" / "checkpoints").rglob("*"):
                path.rmdir()
            (root / "runs" / "run_a" / "checkpoints").rmdir()
            ctx = _ctx(root)

            stage_checkpoint_conversion(ctx)

            run_manifest = json.loads((root / "exports" / "run_a" / "checkpoint_export_manifest.json").read_text())
            index = json.loads((root / "exports" / "checkpoint_exports.json").read_text())
            self.assertEqual(run_manifest["status"], "metadata_exported")
            self.assertFalse(run_manifest["checkpoint_dir_exists"])
            self.assertIsNone(run_manifest["latest_checkpoint"])
            self.assertFalse(index["runs"]["run_a"]["latest_checkpoint_exists"])

    def test_benchmark_bridge_artifact_backend_writes_metrics_and_summary(self) -> None:
        from multilingual_megatron.pipeline.stages.benchmarking.stage import stage_benchmark

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_completed_training(root / "runs", "run_a")
            ctx = _ctx(root)
            ctx.active_stages = ["benchmark"]

            stage_benchmark(ctx)

            metrics = json.loads((root / "benchmarks" / "run_a" / "metrics.json").read_text())
            summary = json.loads((root / "benchmarks" / "benchmark_summary.json").read_text())
            self.assertTrue(metrics["training_complete"])
            self.assertEqual(metrics["global_step"], 10)
            self.assertEqual(summary["backend"], "bridge_artifacts")
            self.assertEqual(summary["runs"][0]["num_tasks_seen"], 1)


if __name__ == "__main__":
    unittest.main()
