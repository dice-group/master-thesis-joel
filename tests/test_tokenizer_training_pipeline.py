from __future__ import annotations

import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class TokenizerTrainingPipelineTest(unittest.TestCase):
    def test_training_config_resolves_canonical_execution_and_corpus(self) -> None:
        from multilingual_megatron.pipeline.stages.tokenizer_training.config import (
            resolve_tokenizer_training_config,
        )

        cfg = resolve_tokenizer_training_config(
            {
                "enabled": True,
                "execution": {"python_executable": "python", "num_threads": 12, "parallel_slurm_jobs": True},
                "corpus": {"text_key": "content", "max_sample_fraction": 0.25},
                "vocab_size": 64000,
                "tokenizers": [
                    {
                        "id": "shared_k200",
                        "mode": "train_unigram",
                        "pre_tokenizer": "metaspace",
                        "tokenizer_type": "SentencePieceTokenizer",
                    }
                ],
            },
            tokenize_cfg={"backend": "megatron_gpt"},
        )

        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.python_executable, "python")
        self.assertEqual(cfg.num_threads, 12)
        self.assertTrue(cfg.parallel_slurm_jobs)
        self.assertEqual(len(cfg.specs), 1)
        spec = cfg.specs[0]
        self.assertEqual(spec.id, "shared_k200")
        self.assertEqual(spec.mode, "train_unigram")
        self.assertEqual(spec.text_key, "content")
        self.assertEqual(spec.max_sample_fraction, 0.25)
        self.assertEqual(spec.vocab_size, 64000)

    def test_training_config_rejects_duplicate_tokenizer_ids(self) -> None:
        from multilingual_megatron.pipeline.stages.tokenizer_training.config import (
            resolve_tokenizer_training_config,
        )

        with self.assertRaises(SystemExit):
            resolve_tokenizer_training_config(
                {
                    "enabled": True,
                    "tokenizers": [{"id": "dup"}, {"id": "dup"}],
                },
                tokenize_cfg={"model_name": "base"},
            )

    def test_manifest_driven_megatron_array_fans_out_per_tokenizer(self) -> None:
        from multilingual_megatron.pipeline.stages.tokenization.config import (
            resolve_megatron_tokenization_config,
        )
        from multilingual_megatron.pipeline.stages.tokenization.tokenize_stage import _stage_tokenize_megatron_multi

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenizers_dir = root / "tokenizers"
            tokenizers_dir.mkdir()
            manifest = {
                "schema_version": 1,
                "stage": "tokenizer_train",
                "tokenizers": {
                    "shared": {
                        "path": str(root / "shared.model"),
                        "tokenizer_type": "SentencePieceTokenizer",
                        "trust_remote_code": False,
                        "vocab_size": 64000,
                    },
                    "ablation": {
                        "path": str(root / "ablation"),
                        "tokenizer_type": "HuggingFaceTokenizer",
                        "trust_remote_code": True,
                        "vocab_size": 32000,
                    },
                },
            }
            (tokenizers_dir / "tokenizer_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            ctx = SimpleNamespace(
                args=SimpleNamespace(dry_run=True),
                env={},
                executor=None,
                force_stages=set(),
                logger=logging.getLogger("test"),
                logs_root=root / "logs",
                repo_root=REPO_ROOT,
                sample_shard_dir=root / "sampled",
                state_path=root / "state.json",
                tokenize_cfg={
                    "backend": "megatron_gpt",
                    "execution": {"mode": "local_array", "array_ranks": 2},
                    "languages": ["eng_Latn"],
                },
                tokenizer_cfg={
                    "enabled": True,
                    "tokenizers": [{"id": "shared"}, {"id": "ablation"}],
                },
                tokenized_dir=root / "tokenized",
                tokenizers_dir=tokenizers_dir,
                language_map_path=root / "language_map.json",
            )
            cfg = resolve_megatron_tokenization_config(
                ctx.tokenize_cfg,
                output_dir=ctx.tokenized_dir,
                require_tokenizer_model=False,
            )
            calls: list[tuple[str, Path, str, str, bool]] = []

            def fake_array(_ctx, tokenizer_cfg, _signature, **kwargs):
                calls.append(
                    (
                        kwargs["tokenizer_id"],
                        kwargs["output_dir"],
                        tokenizer_cfg.tokenizer_type,
                        tokenizer_cfg.tokenizer_model,
                        tokenizer_cfg.trust_remote_code,
                    )
                )

            with patch(
                "multilingual_megatron.pipeline.stages.tokenization.tokenize_stage._stage_tokenize_megatron_array",
                side_effect=fake_array,
            ):
                _stage_tokenize_megatron_multi(ctx, cfg, "sig")

            self.assertEqual([call[0] for call in calls], ["ablation", "shared"])
            self.assertEqual(calls[0][1], ctx.tokenized_dir / "ablation")
            self.assertEqual(calls[0][2], "HuggingFaceTokenizer")
            self.assertTrue(calls[0][4])
            self.assertEqual(calls[1][1], ctx.tokenized_dir / "shared")
            self.assertEqual(calls[1][2], "SentencePieceTokenizer")


if __name__ == "__main__":
    unittest.main()
