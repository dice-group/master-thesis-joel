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


class RecordingExecutor:
    def __init__(self, *, complete: bool = False) -> None:
        self.complete = complete
        self.calls: list[tuple[list[str], dict[str, str], bool, Path]] = []
        self.batch_calls: list[list[tuple[list[str], dict[str, str], Path]]] = []

    def run(self, cmd: list[str], env: dict[str, str], dry_run: bool, log_path: Path) -> None:
        self.calls.append((list(cmd), dict(env), dry_run, log_path))
        if self.complete and not dry_run:
            self._complete_from_cmd(cmd)

    def run_batch(self, jobs, dry_run: bool) -> None:
        jobs = [(list(cmd), dict(env), Path(log_path)) for cmd, env, log_path in jobs]
        self.batch_calls.append(jobs)
        for cmd, env, log_path in jobs:
            self.run(cmd, env, dry_run, log_path)

    def _complete_from_cmd(self, cmd: list[str]) -> None:
        output_dir = Path(cmd[cmd.index("--output-dir") + 1])
        output_dir.mkdir(parents=True, exist_ok=True)
        train_iters = int(cmd[cmd.index("--train-iters") + 1])
        global_batch = int(cmd[cmd.index("--global-batch-size") + 1])
        seq_length = int(cmd[cmd.index("--seq-length") + 1])
        (output_dir / "train_results.json").write_text(
            json.dumps(
                {
                    "backend": "megatron_bridge",
                    "dataset": "llm-pretrain",
                    "recipe": "test_recipe",
                    "status": "complete",
                    "train_runtime": 1.0,
                    "train_loss": None,
                    "num_input_tokens_seen": train_iters * global_batch * seq_length,
                }
            ),
            encoding="utf-8",
        )
        (output_dir / "trainer_state.json").write_text(
            json.dumps({"backend": "megatron_bridge", "status": "complete", "global_step": train_iters}),
            encoding="utf-8",
        )
        (output_dir / ".training_complete").write_text("ok\n", encoding="utf-8")


def _write_tokenized_index(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "stage": "tokenize",
        "backend": "megatron_gpt",
        "tokenizers": {
            "tok_a": {
                "tokenizer_id": "tok_a",
                "tokenizer_type": "SentencePieceTokenizer",
                "tokenizer_model": str(root / "tok_a.model"),
                "trust_remote_code": False,
                "vocab_size": 64000,
                "data_manifest": str(root / "tok_a" / "megatron_data_manifest.json"),
            },
            "tok_b": {
                "tokenizer_id": "tok_b",
                "tokenizer_type": "HuggingFaceTokenizer",
                "tokenizer_model": str(root / "tok_b"),
                "trust_remote_code": True,
                "vocab_size": 32000,
                "data_manifest": str(root / "tok_b" / "megatron_data_manifest.json"),
            },
        },
    }
    (root / "tokenized_manifests.json").write_text(json.dumps(payload), encoding="utf-8")


def _ctx(root: Path, *, runs: list[dict], dry_run: bool, executor: RecordingExecutor) -> SimpleNamespace:
    tokenized_dir = root / "tokenized"
    _write_tokenized_index(tokenized_dir)
    return SimpleNamespace(
        active_stages=["train"],
        args=SimpleNamespace(dry_run=dry_run),
        base_run_label="study",
        env={},
        executor=executor,
        force_stages=set(),
        language_map_path=root / "language_map.json",
        logger=logging.getLogger("test"),
        logs_root=root / "logs",
        repo_root=REPO_ROOT,
        state_path=root / "state" / "pipeline_state.json",
        tokenized_dir=tokenized_dir,
        train_root=root / "runs",
        train_cfg={
            "enabled": True,
            "backend": "megatron_bridge",
            "bridge_root": "external/Megatron-Bridge",
            "dataset": "llm-pretrain",
            "recipe": "test_recipe",
            "seq_length": 128,
            "train": {"global_batch_size": 8, "micro_batch_size": 2, "train_iters": 3},
            "eval": {"eval_interval": 3, "eval_iters": 0},
            "runs": runs,
        },
    )


class TrainingPipelineTest(unittest.TestCase):
    def test_command_builder_resolves_tokenized_manifest_entry(self) -> None:
        from multilingual_megatron.pipeline.stages.training.planner import build_training_cmd

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenized_dir = root / "tokenized"
            _write_tokenized_index(tokenized_dir)
            cmd, env = build_training_cmd(
                repo_root=REPO_ROOT,
                env={"BASE": "1"},
                output_dir=root / "run",
                run_cfg={"id": "run_a", "tokenizer_id": "tok_a"},
                common={
                    "backend": "megatron_bridge",
                    "bridge_root": "external/Megatron-Bridge",
                    "dataset": "llm-pretrain",
                    "recipe": "test_recipe",
                    "seq_length": 128,
                    "train": {"global_batch_size": 8, "micro_batch_size": 2, "train_iters": 3},
                },
                language_map_path=root / "language_map.json",
                tokenized_path=tokenized_dir,
                run_name="run-a",
            )

        self.assertEqual(env["BASE"], "1")
        joined = " ".join(cmd)
        self.assertIn("--data-manifest", cmd)
        self.assertIn("tok_a/megatron_data_manifest.json", joined)
        self.assertIn("tokenizer.tokenizer_type=SentencePieceTokenizer", cmd)
        self.assertIn("model.vocab_size=64000", cmd)

    def test_multiple_tokenizers_require_run_tokenizer_id(self) -> None:
        from multilingual_megatron.pipeline.stages.training.planner import build_training_cmd

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenized_dir = root / "tokenized"
            _write_tokenized_index(tokenized_dir)
            with self.assertRaises(SystemExit):
                build_training_cmd(
                    repo_root=REPO_ROOT,
                    env={},
                    output_dir=root / "run",
                    run_cfg={"id": "run_a"},
                    common={"backend": "megatron_bridge", "dataset": "llm-pretrain"},
                    language_map_path=root / "language_map.json",
                    tokenized_path=tokenized_dir,
                    run_name="run-a",
                )

    def test_run_data_manifest_override_wins_for_smoke_subset(self) -> None:
        from multilingual_megatron.pipeline.stages.training.planner import build_training_cmd

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenized_dir = root / "tokenized"
            _write_tokenized_index(tokenized_dir)
            smoke_manifest = root / "smoke_megatron_data_manifest.json"
            smoke_manifest.write_text("{}", encoding="utf-8")
            cmd, _env = build_training_cmd(
                repo_root=REPO_ROOT,
                env={},
                output_dir=root / "run",
                run_cfg={"id": "run_a", "tokenizer_id": "tok_a", "data_manifest": str(smoke_manifest)},
                common={"backend": "megatron_bridge", "dataset": "llm-pretrain"},
                language_map_path=root / "language_map.json",
                tokenized_path=tokenized_dir,
                run_name="run-a",
            )

        data_manifest = cmd[cmd.index("--data-manifest") + 1]
        self.assertEqual(data_manifest, str(smoke_manifest))

    def test_data_manifest_max_prefixes_writes_training_subset(self) -> None:
        from multilingual_megatron.pipeline.stages.training.planner import build_training_cmd

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenized_dir = root / "tokenized"
            _write_tokenized_index(tokenized_dir)
            manifest_path = tokenized_dir / "tok_a" / "megatron_data_manifest.json"
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(
                json.dumps(
                    {
                        "format": "megatron_gpt",
                        "prefixes": ["a", "b", "c"],
                        "weights": [1.0, 2.0, 3.0],
                        "prefixes_by_language": {"lang_a": ["a", "b"], "lang_b": ["c"]},
                        "documents_per_language": {"lang_a": 2, "lang_b": 1},
                    }
                ),
                encoding="utf-8",
            )
            output_dir = root / "run"
            cmd, _env = build_training_cmd(
                repo_root=REPO_ROOT,
                env={},
                output_dir=output_dir,
                run_cfg={"id": "run_a", "tokenizer_id": "tok_a", "data_manifest_max_prefixes": 1},
                common={"backend": "megatron_bridge", "dataset": "llm-pretrain"},
                language_map_path=root / "language_map.json",
                tokenized_path=tokenized_dir,
                run_name="run-a",
            )
            subset_path = Path(cmd[cmd.index("--data-manifest") + 1])
            subset = json.loads(subset_path.read_text())
            self.assertEqual(subset_path, output_dir / "megatron_data_manifest.training_subset.json")
            self.assertEqual(subset["prefixes"], ["a"])
            self.assertEqual(subset["weights"], [1.0])
            self.assertEqual(subset["languages"], ["lang_a"])
            self.assertEqual(subset["bounded_max_prefixes"], 1)

    def test_stage_dry_run_batches_multiple_runs_and_writes_command_plans(self) -> None:
        from multilingual_megatron.pipeline.stages.training.train_stage import stage_train

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            executor = RecordingExecutor()
            ctx = _ctx(
                root,
                runs=[
                    {"id": "run_a", "tokenizer_id": "tok_a"},
                    {"id": "run_b", "tokenizer_id": "tok_b"},
                ],
                dry_run=True,
                executor=executor,
            )
            stage_train(ctx)

            self.assertEqual(len(executor.batch_calls), 1)
            self.assertEqual(len(executor.batch_calls[0]), 2)
            self.assertTrue((root / "runs" / "run_a" / "training_command_plan.json").exists())
            self.assertTrue((root / "runs" / "run_b" / "training_command_plan.json").exists())

    def test_stage_writes_run_and_aggregate_manifests_after_success(self) -> None:
        from multilingual_megatron.pipeline.stages.training.train_stage import stage_train

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            executor = RecordingExecutor(complete=True)
            ctx = _ctx(
                root,
                runs=[{"id": "run_a", "tokenizer_id": "tok_a"}],
                dry_run=False,
                executor=executor,
            )
            stage_train(ctx)

            run_manifest = json.loads((root / "runs" / "run_a" / "training_run_manifest.json").read_text())
            aggregate = json.loads((root / "runs" / "training_manifest.json").read_text())
            self.assertEqual(run_manifest["status"], "complete")
            self.assertEqual(run_manifest["metadata"]["expected_tokens"], 3 * 8 * 128)
            self.assertEqual(aggregate["runs"]["run_a"]["status"], "complete")
            self.assertTrue((root / "runs" / "_check.json").exists())

    def test_bridge_wrapper_failure_artifacts_do_not_mark_complete(self) -> None:
        from multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_training import (
            _write_wrapper_artifacts,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(
                recipe="test_recipe",
                dataset="llm-pretrain",
                train_iters=2,
                global_batch_size=4,
                seq_length=128,
            )
            _write_wrapper_artifacts(
                output_dir=root,
                args=args,
                status="failed",
                runtime=0.5,
                error="boom",
                return_code=7,
            )
            results = json.loads((root / "train_results.json").read_text())

            self.assertEqual(results["status"], "failed")
            self.assertEqual(results["return_code"], 7)
            self.assertEqual(results["num_input_tokens_seen"], 2 * 4 * 128)
            self.assertFalse((root / ".training_complete").exists())


if __name__ == "__main__":
    unittest.main()
