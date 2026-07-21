from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


from multilingual_megatron.pipeline.stages.training.checkpoint_state import (  # noqa: E402
    inspect_full_state_checkpoint,
)
from multilingual_megatron.pipeline.stages.training.segment_runner import (  # noqa: E402
    _replace_extra_override,
    _run_segment,
)


class CheckpointStateTest(unittest.TestCase):
    def _checkpoint(
        self,
        root: Path,
        *,
        step: int = 12,
        samples: int = 384,
        scheduler_samples: int | None = None,
    ) -> Path:
        import torch

        checkpoint_root = root / "checkpoints"
        checkpoint = checkpoint_root / f"iter_{step:07d}"
        checkpoint.mkdir(parents=True)
        (checkpoint_root / "latest_checkpointed_iteration.txt").write_text(str(step), encoding="utf-8")
        (checkpoint / ".metadata").write_bytes(b"fixture")
        torch.save(
            {"step": torch.tensor(step), "consumed_train_samples": torch.tensor(samples)},
            checkpoint / "train_state.pt",
        )
        torch.save(
            {
                "iteration": step,
                "optimizer": {"optimizer": {}},
                "opt_param_scheduler": {
                    "num_steps": samples if scheduler_samples is None else scheduler_samples,
                    "lr_decay_style": "WSD",
                },
            },
            checkpoint / "common.pt",
        )
        return checkpoint_root

    @patch(
        "multilingual_megatron.pipeline.stages.training.checkpoint_state._distributed_metadata_keys",
        return_value={
            "embedding.word_embeddings.weight",
            "optimizer.state.exp_avg.embedding.word_embeddings.weight",
            "rng_state/shard_0.0_1.1",
        },
    )
    def test_exact_full_state_checkpoint_passes(self, _metadata) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_root = self._checkpoint(Path(tmp))
            result = inspect_full_state_checkpoint(
                checkpoint_root=checkpoint_root,
                expected_step=12,
                expected_consumed_samples=384,
            )
        self.assertTrue(result.valid_full_state)
        self.assertEqual(result.errors, ())
        self.assertEqual(result.scheduler_num_steps, 384)
        self.assertTrue(result.has_optimizer_state)
        self.assertTrue(result.has_rng_state)

    @patch(
        "multilingual_megatron.pipeline.stages.training.checkpoint_state._distributed_metadata_keys",
        return_value={
            "embedding.word_embeddings.weight",
            "chained_0.optimizer.distributed.dp_group_idx_0.gbuf_idx_0.dtype_(torch.bfloat16, torch.float32).bucket_idx_0.exp_avg",
            "rng_state/shard_0.0_1.1",
        },
    )
    def test_distributed_optimizer_checkpoint_passes(self, _metadata) -> None:
        """Megatron sharded optimizer tensors are a full resume state."""

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_root = self._checkpoint(Path(tmp))
            result = inspect_full_state_checkpoint(
                checkpoint_root=checkpoint_root,
                expected_step=12,
                expected_consumed_samples=384,
            )
        self.assertTrue(result.valid_full_state)
        self.assertTrue(result.has_optimizer_state)

    @patch(
        "multilingual_megatron.pipeline.stages.training.checkpoint_state._distributed_metadata_keys",
        return_value={
            "embedding.word_embeddings.weight",
            "optimizer.state.exp_avg.embedding.word_embeddings.weight",
            "rng_state/shard_0.0_1.1",
        },
    )
    def test_scheduler_progress_must_match_expected_consumed_samples(self, _metadata) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_root = self._checkpoint(Path(tmp), scheduler_samples=320)
            result = inspect_full_state_checkpoint(
                checkpoint_root=checkpoint_root,
                expected_step=12,
                expected_consumed_samples=384,
            )
        self.assertFalse(result.valid_full_state)
        self.assertEqual(result.scheduler_num_steps, 320)
        self.assertIn("scheduler_num_steps_mismatch:320!=384", result.errors)

    @patch(
        "multilingual_megatron.pipeline.stages.training.checkpoint_state._distributed_metadata_keys",
        return_value={
            "embedding.word_embeddings.weight",
            "optimizer.state.exp_avg.embedding.word_embeddings.weight",
            "rng_state/shard_0.0_1.1",
        },
    )
    def test_scheduler_progress_is_required(self, _metadata) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_root = self._checkpoint(Path(tmp))
            checkpoint = checkpoint_root / "iter_0000012"
            common = torch.load(checkpoint / "common.pt", map_location="cpu", weights_only=False)
            common["opt_param_scheduler"].pop("num_steps")
            torch.save(common, checkpoint / "common.pt")
            result = inspect_full_state_checkpoint(
                checkpoint_root=checkpoint_root,
                expected_step=12,
                expected_consumed_samples=384,
            )
        self.assertFalse(result.valid_full_state)
        self.assertIsNone(result.scheduler_num_steps)
        self.assertIn("scheduler_num_steps_missing", result.errors)

    @patch(
        "multilingual_megatron.pipeline.stages.training.checkpoint_state._distributed_metadata_keys",
        return_value={"embedding.word_embeddings.weight"},
    )
    def test_wrong_endpoint_and_missing_resume_state_fail_closed(self, _metadata) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_root = self._checkpoint(Path(tmp))
            result = inspect_full_state_checkpoint(
                checkpoint_root=checkpoint_root,
                expected_step=13,
                expected_consumed_samples=512,
            )
        self.assertFalse(result.valid_full_state)
        self.assertIn("optimizer_state_missing", result.errors)
        self.assertIn("rng_state_missing", result.errors)
        self.assertTrue(any(error.startswith("latest_step_mismatch") for error in result.errors))
        self.assertTrue(any(error.startswith("consumed_train_samples_mismatch") for error in result.errors))

    def test_resume_override_replaces_stale_parent_checkpoint(self) -> None:
        cmd = [
            "python",
            "train.py",
            "--extra-override",
            "checkpoint.load=/old",
            "--extra-override",
            "checkpoint.load_rng=true",
        ]
        updated = _replace_extra_override(cmd, "checkpoint.load", "/new")
        self.assertNotIn("checkpoint.load=/old", updated)
        self.assertIn("checkpoint.load=/new", updated)
        self.assertIn("checkpoint.load_rng=true", updated)

    @patch(
        "multilingual_megatron.pipeline.stages.training.checkpoint_state._distributed_metadata_keys",
        return_value={
            "embedding.word_embeddings.weight",
            "optimizer.state.exp_avg.embedding.word_embeddings.weight",
            "rng_state/shard_0.0_1.1",
        },
    )
    def test_segment_runner_skips_only_an_exact_verified_checkpoint(self, _metadata) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint_root = self._checkpoint(root, step=12, samples=384)
            output_dir = checkpoint_root.parent
            segment = {
                "segment_index": 0,
                "cmd": ["this-command-must-not-run"],
                "log_path": str(root / "segment.log"),
                "output_dir": str(output_dir),
                "cumulative_start_step": 0,
                "cumulative_end_step": 12,
                "expected_end_step": 12,
                "expected_consumed_samples": 384,
                "fixed_dataset_sample_horizon": 1000,
                "actual_end_tokens": 384 * 2048,
            }
            result = _run_segment(segment, env={}, cwd=None)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["execution"], "verified_checkpoint_skip")
        self.assertTrue(result["training_complete"])


if __name__ == "__main__":
    unittest.main()
