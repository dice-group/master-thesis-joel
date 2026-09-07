"""Scientific input checks for native Stage-2 benchmark and data preparation."""

import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import torch

from tokenizers import Tokenizer, models

from multilingual_megatron.contracts.hashing import canonical_json_sha256, sha256_file
from multilingual_megatron.experiments.thesis.stage2_benchmarks import build_spec
from multilingual_megatron.experiments.thesis.stage2_native_tokenization import (
    Stage2NativeTokenizationError, _validated,
)
from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_lm_eval import (
    REQUEST_MANIFEST_SCHEMA, load_native_benchmark_score_spec,
)
from multilingual_megatron.pipeline.stages.final_loss.main_head import main_prediction_only


class Stage2PreparationTest(unittest.TestCase):
    def test_evaluation_skips_mtp_without_removing_checkpoint_weights(self):
        config = SimpleNamespace(mtp_num_layers=1)
        models = [torch.nn.Linear(1, 1, bias=False) for _ in range(2)]
        for model in models:
            model.config = config  # Shared configuration, as in wrapped models.
            model.mtp_process = True
        weights = [model.weight for model in models]
        with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
            with main_prediction_only(models):
                self.assertIsNone(config.mtp_num_layers)
                for model in models:
                    self.assertFalse(model.mtp_process)
                raise RuntimeError("evaluation failed")
        self.assertEqual(config.mtp_num_layers, 1)
        for model, weight in zip(models, weights):
            self.assertTrue(model.mtp_process)
            self.assertIs(model.weight, weight)

    def test_native_padded_vocabulary_preserves_both_identities(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "checkpoints/iter_0000010"
            (checkpoint / "tokenizer").mkdir(parents=True)
            (checkpoint / "run_config.yaml").write_text(
                "model:\n  num_layers: 2\n  seq_length: 128\n  vocab_size: 128\n"
            )
            tokenizer = Tokenizer(models.WordLevel({"eos": 0, "pad": 1, "x": 2}, unk_token="eos"))
            tokenizer.save(str(checkpoint / "tokenizer/tokenizer.json"))
            (checkpoint / "tokenizer/tokenizer_config.json").write_text(
                json.dumps({"eos_token": "eos", "pad_token": "pad"})
            )
            request = {"schema": REQUEST_MANIFEST_SCHEMA,
                       "tasks": [{"task": "test", "output_type": "multiple_choice"}],
                       "requests": [{"request_id": "a" * 64, "request_type": "loglikelihood",
                                     "context": "test", "continuation": "x", "task": "test"}]}
            request["manifest_sha256"] = canonical_json_sha256(request)
            request_path = root / "requests.json"
            request_path.write_text(json.dumps(request))
            model = {"id": "test", "recipe": "test_recipe", "checkpoint": str(checkpoint),
                     "evaluation_overrides": []}
            evaluation = {"expected_world_size": 1, "micro_batch_size": 1, "parity_requests": 1,
                          "max_gpu_hours": 1, "required_gpu_name_substring": "H100"}
            spec = build_spec(repo=root, model=model,
                              requests={"path": str(request_path), "sha256": sha256_file(request_path)},
                              output=root / "scores", evaluation=evaluation)
            spec_path = root / "score_spec.json"
            spec_path.write_text(json.dumps(spec))
            parsed = load_native_benchmark_score_spec(spec_path)
            self.assertEqual(parsed.tokenizer_vocab_size, 3)
            self.assertEqual(parsed.model_contract["vocab_size"], 128)
            # Reject an embedding table that cannot represent a valid token ID.
            spec["model_recipe"]["expected_model"]["vocab_size"] = 2
            spec.pop("spec_sha256")
            spec["spec_sha256"] = canonical_json_sha256(spec)
            spec_path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "cannot represent"):
                load_native_benchmark_score_spec(spec_path)
            # A changed request population must also be rejected before GPU work.
            request_path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "request set changed"):
                build_spec(repo=root, model=model,
                           requests={"path": str(request_path), "sha256": "0" * 64},
                           output=root / "scores", evaluation=evaluation)

    def test_single_tokenizer_keeps_k200_and_unique_membership_requirements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "configs/stage2/tokenization/test.json"
            path.parent.mkdir(parents=True)
            (root / "input").write_text("fixture")
            config = {"schema": "stage2_native_k200_tokenization/v1",
                      "corpus_manifest": "input", "sampling_plan": "input",
                      "selection_tokenizer_model": "input", "bridge_root": "input",
                      "output_root": "out", "output_tokenizer_manifest": "pending.json",
                      "tokenizers": ["deepseek"], "array_ranks": 200,
                      "array_concurrency_per_tokenizer": 32, "workers_per_rank": 8}
            path.write_text(json.dumps(config))
            self.assertEqual(_validated(path, allow_pending_tokenizers=True)["tokenizers"], ["deepseek"])
            for invalid in ([], ["deepseek", "deepseek"], [False]):
                config["tokenizers"] = invalid
                path.write_text(json.dumps(config))
                with self.assertRaises(Stage2NativeTokenizationError):
                    _validated(path, allow_pending_tokenizers=True)
            config.update(tokenizers=["deepseek"], array_ranks=12)
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(Stage2NativeTokenizationError, "200 array ranks"):
                _validated(path, allow_pending_tokenizers=True)


if __name__ == "__main__":
    unittest.main()
