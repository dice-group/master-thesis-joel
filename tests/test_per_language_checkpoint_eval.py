from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


from multilingual_megatron.pipeline.stages.final_loss.per_language_checkpoint_eval import (  # noqa: E402
    EVALUATION_SPEC_SCHEMA,
    ExactLanguageDataset,
    TokenStream,
    configure_checkpoint_evaluation,
    load_evaluation_spec,
    verify_evaluation_model_contract,
)
from multilingual_megatron.pipeline.stages.final_loss.moe_validation_diagnostics import (  # noqa: E402
    _record_router_call,
    collect_moe_validation_diagnostics,
    reset_moe_validation_diagnostics,
)
from multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_per_language_validation import (  # noqa: E402,E501
    _multi_node_inner_command,
    _runtime_environment,
    build_validation_command,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _cohorts() -> dict[str, list[str]]:
    additions = [f"lang_{index:03d}" for index in range(1, 50)]
    return {
        "english": ["eng_Latn"],
        "k12": ["eng_Latn", *additions[:11]],
        "k50": ["eng_Latn", *additions],
    }


class _SequenceSource:
    def __init__(self, documents: list[list[int]]) -> None:
        self.documents = documents
        self.sequence_lengths = [len(document) for document in documents]

    def __len__(self) -> int:
        return len(self.documents)

    def __getitem__(self, index: int) -> list[int]:
        return self.documents[index]

    def get(self, index: int, offset: int = 0, length: int | None = None) -> list[int]:
        values = self.documents[index]
        return values[offset:] if length is None else values[offset : offset + length]


class PerLanguageCheckpointEvalTest(unittest.TestCase):
    def test_validation_launcher_uses_rank_scoped_triton_cache_when_requested(self) -> None:
        bridge_root = REPO_ROOT / "external" / "Megatron-Bridge"
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            with patch.dict(
                "os.environ",
                {
                    "PROOF_ISOLATE_TRITON_CACHE": "1",
                    "TRITON_CACHE_DIR": "/shared/stale-triton-cache",
                },
                clear=True,
            ):
                isolated = _runtime_environment(
                    bridge_root=bridge_root,
                    output_dir=output_dir,
                    python_executable=sys.executable,
                )
            with patch.dict("os.environ", {}, clear=True):
                shared = _runtime_environment(
                    bridge_root=bridge_root,
                    output_dir=output_dir,
                    python_executable=sys.executable,
                )

        self.assertNotIn("TRITON_CACHE_DIR", isolated)
        self.assertEqual(shared["TRITON_CACHE_DIR"], str(output_dir / "triton_cache"))

    def _spec_fixture(self, root: Path, *, required: list[str] | None = None) -> Path:
        required = required or ["eng_Latn"]
        tokenizer = root / "tokenizer.model"
        tokenizer.write_bytes(b"frozen sentencepiece model")
        checkpoint = root / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "latest_checkpointed_iteration.txt").write_text("17\n", encoding="utf-8")
        (checkpoint / "iter_0000017").mkdir()

        prefixes: dict[str, list[str]] = {}
        prefix_artifacts: dict[str, list[dict[str, object]]] = {}
        corpus_languages: dict[str, object] = {}
        for index, language in enumerate(required):
            prefix = root / "tokenized" / language
            prefix.parent.mkdir(parents=True, exist_ok=True)
            bin_path = Path(str(prefix) + ".bin")
            idx_path = Path(str(prefix) + ".idx")
            bin_path.write_bytes(f"bin-{language}".encode())
            idx_path.write_bytes(f"idx-{language}".encode())
            prefixes[language] = [str(prefix)]
            prefix_artifacts[language] = [
                {
                    "prefix": str(prefix),
                    "bin_sha256": _sha(bin_path),
                    "bin_size_bytes": bin_path.stat().st_size,
                    "idx_sha256": _sha(idx_path),
                    "idx_size_bytes": idx_path.stat().st_size,
                }
            ]
            unigram = root / "unigram_counts" / f"{language}.json"
            _write_json(
                unigram,
                {
                    "language": language,
                    "tokenizer_model_sha256": _sha(tokenizer),
                    "special_token_ids_excluded": [2, 3],
                    "counts_by_token_id": {"0": index + 2, "1": 1},
                },
            )
            corpus_languages[language] = {
                "train": {
                    "unigram_counts": {
                        "path": str(unigram.relative_to(root)),
                        "sha256": _sha(unigram),
                        "size_bytes": unigram.stat().st_size,
                    }
                }
            }

        data_manifest = root / "megatron_data_manifest.json"
        _write_json(
            data_manifest,
            {
                "format": "megatron_gpt",
                "tokenizer_type": "SentencePieceTokenizer",
                "tokenizer_model": str(tokenizer),
                "splits": {
                    "validation": {
                        "prefixes_by_language": prefixes,
                        "prefix_artifacts_by_language": prefix_artifacts,
                    }
                },
            },
        )
        corpus_manifest = root / "corpus_manifest.json"
        _write_json(
            corpus_manifest,
            {
                "ready": True,
                "release_status": "ready",
                "inputs": {
                    "tokenizer_model": {
                        "path": str(tokenizer.relative_to(root)),
                        "sha256": _sha(tokenizer),
                        "vocabulary_size": 4,
                        "special_token_ids": [2, 3],
                    }
                },
                "languages": corpus_languages,
            },
        )
        spec_path = root / "eval_spec.json"
        _write_json(
            spec_path,
            {
                "schema": EVALUATION_SPEC_SCHEMA,
                "run_id": "ab_v2_test",
                "model_recipe": {
                    "name": "thesis_dense_scale_thesis_a_pretrain_config",
                    "overrides": [],
                    "expected_model": {
                        "num_layers": 8,
                        "hidden_size": 512,
                        "ffn_hidden_size": 1536,
                        "num_attention_heads": 8,
                        "seq_length": 4,
                        "vocab_size": 4,
                        "num_moe_experts": None,
                    },
                },
                "output_dir": "results",
                "sequence_length": 4,
                "eval_micro_batch_size": 32,
                "context_token_id": 2,
                "trained_languages": ["eng_Latn"],
                "required_languages": required,
                "cohorts": _cohorts(),
                "checkpoint": {"path": str(checkpoint), "step": 17},
                "validation_data_manifest": {
                    "path": str(data_manifest),
                    "sha256": _sha(data_manifest),
                },
                "corpus_manifest": {
                    "path": str(corpus_manifest),
                    "sha256": _sha(corpus_manifest),
                },
            },
        )
        return spec_path

    def test_exact_dataset_scores_each_non_special_target_once(self) -> None:
        stream = TokenStream(
            [
                _SequenceSource([[1, 2], [3]]),
                _SequenceSource([[0, 1]]),
            ]
        )
        dataset = ExactLanguageDataset(
            stream,
            sequence_length=3,
            context_token_id=2,
            special_token_ids=[2, 3],
            sample_multiple=4,
        )

        self.assertEqual(stream.read(1, 4).tolist(), [2, 3, 0, 1])
        self.assertEqual(dataset.natural_sample_count, 2)
        self.assertEqual(len(dataset), 4)
        first = dataset[0]
        second = dataset[1]
        padded = dataset[2]
        self.assertEqual(first["tokens"].tolist(), [2, 1, 2])
        self.assertEqual(first["labels"].tolist(), [1, 2, 3])
        self.assertEqual(first["loss_mask"].tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(second["tokens"].tolist(), [3, 0, 0])
        self.assertEqual(second["labels"].tolist(), [0, 1, 0])
        self.assertEqual(second["loss_mask"].tolist(), [1.0, 1.0, 0.0])
        self.assertEqual(padded["loss_mask"].sum().item(), 0.0)
        self.assertEqual(list(dataset.iter_non_special_targets()), [1, 0, 1])

    def test_spec_preflight_freezes_complete_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = load_evaluation_spec(self._spec_fixture(root))

        self.assertEqual(spec.run_id, "ab_v2_test")
        self.assertEqual(spec.checkpoint_step, 17)
        self.assertEqual(spec.checkpoint_path.name, "checkpoint")
        self.assertEqual(spec.checkpoint_iteration_path.name, "iter_0000017")
        self.assertEqual(spec.eval_micro_batch_size, 32)
        self.assertEqual(spec.trained_languages, ("eng_Latn",))
        self.assertEqual(spec.required_languages, ("eng_Latn",))
        self.assertEqual(spec.special_token_ids, (2, 3))
        self.assertEqual(set(spec.validation_prefixes), {"eng_Latn"})

    def test_dense_recipe_contract_and_checkpoint_root_are_applied_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec = load_evaluation_spec(self._spec_fixture(Path(tmp)))
            model = SimpleNamespace(**spec.model_contract)
            model.tensor_model_parallel_size = 4
            model.pipeline_model_parallel_size = 1
            config = SimpleNamespace(
                model=model,
                checkpoint=SimpleNamespace(),
                validation=SimpleNamespace(),
                tokenizer=SimpleNamespace(),
            )

            with patch.dict("os.environ", {"WORLD_SIZE": "8"}):
                configure_checkpoint_evaluation(config, spec)

        self.assertIsNone(config.model.num_moe_experts)
        self.assertEqual(config.checkpoint.load, str(spec.checkpoint_path))
        self.assertNotEqual(config.checkpoint.load, str(spec.checkpoint_iteration_path))
        self.assertEqual(config.checkpoint.ckpt_step, 17)
        self.assertIsNone(config.checkpoint.save)
        self.assertFalse(config.checkpoint.load_optim)
        self.assertFalse(config.checkpoint.load_rng)
        self.assertTrue(config.validation.skip_train)
        self.assertEqual(config.validation.eval_micro_batch_size, 32)
        self.assertEqual(config.validation.eval_global_batch_size, 64)

    def test_moe_model_contract_catches_wrong_expert_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_path = self._spec_fixture(root)
            payload = json.loads(spec_path.read_text(encoding="utf-8"))
            payload["model_recipe"] = {
                "name": "thesis_switch_moe_scale_thesis_b_pretrain_config",
                "overrides": ["model.num_moe_experts=32"],
                "expected_model": {
                    "num_layers": 12,
                    "hidden_size": 768,
                    "ffn_hidden_size": 2304,
                    "num_attention_heads": 12,
                    "seq_length": 2048,
                    "vocab_size": 64000,
                    "num_moe_experts": 32,
                    "moe_router_topk": 1,
                    "moe_expert_capacity_factor": None,
                    "moe_pad_expert_input_to_capacity": False,
                },
            }
            _write_json(spec_path, payload)
            spec = load_evaluation_spec(spec_path)
            model = SimpleNamespace(**spec.model_contract)
            config = SimpleNamespace(model=model)
            verify_evaluation_model_contract(config, spec)
            model.num_moe_experts = 16

            with self.assertRaisesRegex(ValueError, "num_moe_experts:16!=32"):
                verify_evaluation_model_contract(config, spec)

    def test_missing_required_validation_language_fails_before_gpu_setup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_path = self._spec_fixture(root)
            payload = json.loads(spec_path.read_text(encoding="utf-8"))
            payload["required_languages"] = ["eng_Latn", "lang_001"]
            _write_json(spec_path, payload)

            with self.assertRaisesRegex(ValueError, "missing validation prefixes.*lang_001"):
                load_evaluation_spec(spec_path)

    def test_tampered_prefix_fails_hash_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_path = self._spec_fixture(root)
            Path(str(root / "tokenized" / "eng_Latn") + ".bin").write_bytes(b"tampered")

            with self.assertRaisesRegex(ValueError, "(?:size|SHA-256) mismatch"):
                load_evaluation_spec(spec_path)

    def test_moe_diagnostics_include_drop_evidence_and_expert_imbalance(self) -> None:
        reset_moe_validation_diagnostics()
        router = SimpleNamespace(
            layer_number=1,
            topk=1,
            score_function="softmax",
            config=SimpleNamespace(
                num_moe_experts=2,
                moe_expert_capacity_factor=0.5,
                moe_pad_expert_input_to_capacity=False,
            ),
        )
        logits = torch.tensor([[[3.0, 0.0]], [[0.0, 3.0]]])
        # The second token was selected but dropped by the capacity constraint.
        final_map = torch.tensor([[True, False], [False, False]])
        _record_router_call(router, logits, final_map, None)

        report = collect_moe_validation_diagnostics()

        self.assertTrue(report["evidence_available"])
        self.assertEqual(report["totals"]["expected_assignments"], 2)
        self.assertEqual(report["totals"]["kept_assignments"], 1)
        self.assertEqual(report["totals"]["dropped_assignments"], 1)
        self.assertEqual(report["totals"]["expert_token_counts"], [1, 0])
        self.assertIn("router_z_loss_unweighted", report["layers"][0])
        self.assertIn("switch_aux_loss_unweighted", report["layers"][0])
        self.assertEqual(report["rank_reconciliation"]["mode"], "single_process")

    def test_moe_diagnostics_accept_identical_expert_parallel_router_maps(self) -> None:
        reset_moe_validation_diagnostics()
        router = SimpleNamespace(
            layer_number=1,
            topk=1,
            score_function="softmax",
            config=SimpleNamespace(
                num_moe_experts=2,
                moe_expert_capacity_factor=None,
                moe_pad_expert_input_to_capacity=False,
            ),
        )
        _record_router_call(
            router,
            torch.tensor([[[3.0, 0.0]], [[0.0, 3.0]]]),
            torch.tensor([[True, False], [False, True]]),
            None,
        )

        def gather(output: list[object], value: object) -> None:
            output[:] = [value, value]

        with (
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.all_gather_object", side_effect=gather),
        ):
            report = collect_moe_validation_diagnostics()

        self.assertTrue(report["evidence_available"])
        self.assertEqual(report["world_size"], 2)
        self.assertEqual(
            report["rank_reconciliation"]["mode"],
            "replicated_router_map_verified",
        )
        self.assertEqual(report["totals"]["expected_assignments"], 2)
        self.assertEqual(report["totals"]["kept_assignments"], 2)

    def test_moe_diagnostics_aggregates_partitioned_rank_local_router_maps(self) -> None:
        reset_moe_validation_diagnostics()
        router = SimpleNamespace(
            layer_number=1,
            topk=1,
            score_function="softmax",
            config=SimpleNamespace(
                num_moe_experts=2,
                moe_expert_capacity_factor=None,
                moe_pad_expert_input_to_capacity=False,
            ),
        )
        _record_router_call(
            router,
            torch.tensor([[[3.0, 0.0]], [[0.0, 3.0]]]),
            torch.tensor([[True, False], [False, True]]),
            None,
        )

        def gather(output: list[object], value: object) -> None:
            divergent = json.loads(json.dumps(value))
            divergent["layers"][0]["expert_token_counts"] = [2, 0]
            output[:] = [value, divergent]

        with (
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.all_gather_object", side_effect=gather),
        ):
            report = collect_moe_validation_diagnostics()

        self.assertTrue(report["evidence_available"])
        self.assertEqual(
            report["rank_reconciliation"]["mode"],
            "partitioned_rank_local_routing_aggregated",
        )
        self.assertEqual(report["totals"]["expected_assignments"], 4)
        self.assertEqual(report["totals"]["kept_assignments"], 4)
        self.assertEqual(report["totals"]["expert_token_counts"], [3, 1])

    def test_moe_diagnostics_fail_closed_when_rank_router_structure_differs(self) -> None:
        reset_moe_validation_diagnostics()
        router = SimpleNamespace(
            layer_number=1,
            topk=1,
            score_function="softmax",
            config=SimpleNamespace(
                num_moe_experts=2,
                moe_expert_capacity_factor=None,
                moe_pad_expert_input_to_capacity=False,
            ),
        )
        _record_router_call(
            router,
            torch.tensor([[[3.0, 0.0]], [[0.0, 3.0]]]),
            torch.tensor([[True, False], [False, True]]),
            None,
        )

        def gather(output: list[object], value: object) -> None:
            incompatible = json.loads(json.dumps(value))
            incompatible["layers"][0]["topk"] = 2
            output[:] = [value, incompatible]

        with (
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.all_gather_object", side_effect=gather),
        ):
            report = collect_moe_validation_diagnostics()

        self.assertFalse(report["evidence_available"])
        self.assertIn(
            "rank_1:routing_structure_differs_from_rank_0",
            report["evidence_errors"],
        )

    def test_production_launcher_command_selects_load_once_evaluator(self) -> None:
        args = SimpleNamespace(
            launcher="python",
            python_executable="python",
            nnodes=1,
            nproc_per_node=1,
            recipe="thesis_dense_scale_thesis_a_pretrain_config",
            spec="/tmp/eval.json",
            extra_override=[],
        )

        with patch.dict("os.environ", {"MASTER_PORT": "23456"}):
            command = build_validation_command(
                args,
                sequence_length=2048,
                recipe_name="thesis_dense_scale_thesis_a_pretrain_config",
                recipe_overrides=(),
            )

        self.assertIn("torch.distributed.run", command)
        self.assertIn("--per-language-validation-spec", command)
        self.assertIn("/tmp/eval.json", command)
        self.assertEqual(command[command.index("--seq_length") + 1], "2048")

    def test_multinode_launcher_leaves_node_rank_for_remote_shell_expansion(self) -> None:
        args = SimpleNamespace(
            launcher="python",
            python_executable="python",
            nnodes=2,
            nproc_per_node=4,
            recipe="thesis_dense_scale_thesis_a_pretrain_config",
            spec="/tmp/eval.json",
            extra_override=[],
        )

        with patch.dict("os.environ", {"MASTER_PORT": "23456"}):
            command = build_validation_command(
                args,
                sequence_length=2048,
                recipe_name="thesis_dense_scale_thesis_a_pretrain_config",
                recipe_overrides=(),
            )

        inner = _multi_node_inner_command(command)
        self.assertIn("--node_rank=${SLURM_NODEID:-${SLURM_PROCID:-0}}", inner)
        self.assertNotIn("'--node_rank=${SLURM_NODEID:-${SLURM_PROCID:-0}}'", inner)


if __name__ == "__main__":
    unittest.main()
