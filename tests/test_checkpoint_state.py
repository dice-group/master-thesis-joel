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
    checkpoint_path_for_step,
    inspect_full_state_checkpoint,
)
from multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_training import (  # noqa: E402
    _normalize_checkpoint_save_override,
)
from multilingual_megatron.pipeline.stages.training.segment_runner import (  # noqa: E402
    _replace_cli_option,
    _replace_extra_override,
    _run_segment,
)


class CheckpointStateTest(unittest.TestCase):
    def test_checkpoint_path_accepts_the_zero_padded_runtime_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = root / "iter_0002048"
            expected.mkdir()
            self.assertEqual(checkpoint_path_for_step(root, 2048), expected)

    def test_checkpoint_save_override_is_made_absolute_before_bridge_cwd_changes(self) -> None:
        class Args:
            extra_override = ["checkpoint.save=relative/checkpoints"]

        args = Args()
        _normalize_checkpoint_save_override(args, Path("outputs/test"))
        self.assertEqual(
            args.extra_override,
            [f"checkpoint.save={Path('relative/checkpoints').resolve()}"],
        )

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
        "multilingual_megatron.pipeline.stages.training.checkpoint_state._load_distributed_common_state",
        return_value={
            "optimizer": {0: {"param_state_sharding_type": "dp_reshardable"}},
            "opt_param_scheduler": {"num_steps": 384, "lr_decay_style": "WSD"},
        },
    )
    @patch(
        "multilingual_megatron.pipeline.stages.training.checkpoint_state._distributed_metadata_keys",
        return_value={
            "embedding.word_embeddings.weight",
            "chained_0.optimizer.distributed.dp_group_idx_0.bucket_idx_0.exp_avg",
            "rng_state/shard_0.0_1.1",
            "common_state/shard_0_1",
        },
    )
    def test_monolithic_torch_dist_common_state_passes(
        self, _metadata, _common_state
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_root = self._checkpoint(Path(tmp))
            (checkpoint_root / "iter_0000012" / "common.pt").unlink()
            result = inspect_full_state_checkpoint(
                checkpoint_root=checkpoint_root,
                expected_step=12,
                expected_consumed_samples=384,
            )
        self.assertTrue(result.valid_full_state)
        self.assertTrue(result.has_optimizer_state)
        self.assertTrue(result.has_scheduler_state)
        self.assertEqual(result.scheduler_num_steps, 384)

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

    @patch(
        "multilingual_megatron.pipeline.stages.training.checkpoint_state._distributed_metadata_keys",
        return_value={
            "embedding.word_embeddings.weight",
            "optimizer.state.exp_avg.embedding.word_embeddings.weight",
            "rng_state/shard_0.0_1.1",
        },
    )
    def test_explicit_selected_checkpoint_can_precede_root_latest(self, _metadata) -> None:
        """A continuation branch point remains auditable after its parent advances."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint_root = self._checkpoint(root, step=12, samples=384)
            self._checkpoint(root, step=13, samples=416)
            result = inspect_full_state_checkpoint(
                checkpoint_root=checkpoint_root,
                checkpoint_step=12,
                expected_step=12,
                expected_consumed_samples=384,
            )
        self.assertTrue(result.valid_full_state)
        self.assertEqual(result.latest_step, 13)
        self.assertEqual(result.selected_step, 12)
        self.assertEqual(result.train_state_step, 12)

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

    def test_resume_cli_option_replaces_stale_parent_value(self) -> None:
        cmd = [
            "python",
            "train.py",
            "--resume-checkpoint-root",
            "/old",
            "--resume-checkpoint-step",
            "12",
        ]
        updated = _replace_cli_option(cmd, "--resume-checkpoint-root", "/new")
        self.assertEqual(updated.count("--resume-checkpoint-root"), 1)
        self.assertEqual(updated[updated.index("--resume-checkpoint-root") + 1], "/new")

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
