from __future__ import annotations

import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


from multilingual_megatron.pipeline.backends.megatron_bridge.continuation_stream import (  # noqa: E402
    ContinuationStreamSpec,
    _cache_manifest,
    _validate_stream_start_state,
    _verify_cache_manifest,
    materialize_resume_stream_spec,
    validate_continuation_contract,
    validate_data_manifest_for_stream,
    validate_handoff_receipt,
)
from multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_training import (  # noqa: E402
    _set_full_state_resume_overrides,
)


class _TrainState:
    def __init__(self, step: int, consumed_train_samples: int) -> None:
        self.step = step
        self.consumed_train_samples = consumed_train_samples


def _spec_payload(cache: Path, *, require_cache_hit: bool, digest: str | None) -> dict[str, object]:
    return {
        "schema_version": 1,
        "mode": "phase_extension",
        "stream_id": "unit-test-phase",
        "dataset_cache_dir": str(cache),
        "validation_cache_dir": str(cache),
        "receipt_dir": str(cache / "receipts"),
        "require_cache_hit": require_cache_hit,
        "train_random_seed": 1235,
        "validation_random_seed": 1234,
        "global_sample_offset": 32,
        "phase_train_samples": 64,
        "expected_start_step": 1,
        "expected_start_consumed_samples": 32,
        "require_exact_start_state": True,
        "source_manifest": str(cache / "manifest.json"),
        "source_manifest_payload_sha256": "a" * 64,
        "tokenizer_model_sha256": "b" * 64,
        "continuation_contract_sha256": "c" * 64,
        "expected_dataset_cache_manifest_sha256": digest,
        "expected_validation_cache_manifest_sha256": digest,
    }


class NemotronContinuationStreamTests(unittest.TestCase):
    def test_cache_digest_mismatch_fails_before_mapping_use(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            cache.mkdir()
            (cache / "index.npy").write_bytes(b"immutable-index")
            spec = ContinuationStreamSpec.from_dict(
                _spec_payload(cache, require_cache_hit=True, digest="0" * 64)
            )
            with self.assertRaisesRegex(RuntimeError, "continuation_cache_manifest_mismatch"):
                _verify_cache_manifest(spec, cache)

    def test_exact_start_state_is_enforced_before_phase_sampler_translation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            cache.mkdir()
            spec = ContinuationStreamSpec.from_dict(
                _spec_payload(cache, require_cache_hit=False, digest=None)
            )
            _validate_stream_start_state(spec, _TrainState(step=1, consumed_train_samples=32))
            with self.assertRaisesRegex(RuntimeError, "continuation_start_state_mismatch"):
                _validate_stream_start_state(spec, _TrainState(step=2, consumed_train_samples=64))

    def test_wrong_handoff_stream_or_contract_is_rejected_before_checkpoint_inspection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "handoff.json"
            receipt.write_text(
                json.dumps(
                    {
                        "kind": "continuation_handoff",
                        "target_final_step": 10,
                        "global_batch_size": 32,
                        "continuation_stream_lineage_sha256": "a" * 64,
                        "continuation_contract_sha256": "b" * 64,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "stream lineage"):
                validate_handoff_receipt(
                    receipt,
                    expected_final_step=10,
                    global_batch_size=32,
                    expected_stream_lineage_sha256="c" * 64,
                    expected_continuation_contract_sha256="b" * 64,
                )
            with self.assertRaisesRegex(ValueError, "continuation contract"):
                validate_handoff_receipt(
                    receipt,
                    expected_final_step=10,
                    global_batch_size=32,
                    expected_stream_lineage_sha256="a" * 64,
                    expected_continuation_contract_sha256="c" * 64,
                )

    def test_contract_rejects_inconsistent_source_cursor_before_touching_source_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            contract = Path(tmp) / "contract.json"
            contract.write_text(
                json.dumps(
                    {
                        "target": {
                            "final_step": 10,
                            "final_samples": 320,
                            "final_token_positions": 655360,
                        },
                        "optimizer_and_schedule": {
                            "warmup_iters": 1,
                            "stable_iters": 7,
                            "cooldown_iters": 2,
                        },
                        "frozen_contract": {"global_batch_size": 32, "sequence_length": 2048},
                        "source": {"checkpoint_step": 5, "consumed_train_samples": 159},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, r"checkpoint_step \* global_batch_size"):
                validate_continuation_contract(contract)

    def test_launch_manifest_must_be_the_stream_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            cache.mkdir()
            spec = ContinuationStreamSpec.from_dict(
                _spec_payload(cache, require_cache_hit=False, digest=None)
            )
            other_manifest = cache / "other-manifest.json"
            other_manifest.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "data manifest path mismatch"):
                validate_data_manifest_for_stream(spec, other_manifest)

    def test_materialized_resume_spec_binds_the_actual_phase_cache_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            cache.mkdir()
            (cache / "mapping.npy").write_bytes(b"phase-cache")
            digest = str(_cache_manifest(cache)["sha256"])
            template_path = root / "template.json"
            payload = _spec_payload(cache, require_cache_hit=False, digest=None)
            payload["require_exact_start_state"] = False
            template_path.write_text(json.dumps(payload), encoding="utf-8")
            source = ContinuationStreamSpec.from_dict(payload)
            receipt_path = root / "stream-receipt.json"
            receipt_path.write_text(
                json.dumps(
                    {
                        "kind": "continuation_stream_receipt",
                        "stream": source.to_dict(),
                        "cache_manifests": [
                            {"path": str(cache.resolve()), "sha256": digest},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            output = root / "sealed.json"
            result = materialize_resume_stream_spec(
                template_path=template_path,
                stream_receipt_path=receipt_path,
                output_path=output,
            )
            sealed = json.loads(output.read_text(encoding="utf-8"))
        self.assertTrue(sealed["require_cache_hit"])
        self.assertEqual(sealed["expected_dataset_cache_manifest_sha256"], digest)
        self.assertEqual(result["stream_lineage_sha256"], source.lineage_digest)

    def test_full_state_resume_loads_the_selected_iteration_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "checkpoints"
            selected = root / "iter_0000007"
            selected.mkdir(parents=True)
            args = Namespace(extra_override=["checkpoint.load=/mutable/root", "checkpoint.ckpt_step=99"])
            _set_full_state_resume_overrides(args, checkpoint_root=root, checkpoint_step=7)
        overrides = dict(item.split("=", 1) for item in args.extra_override)
        self.assertEqual(overrides["checkpoint.load"], str(selected.resolve()))
        self.assertEqual(overrides["checkpoint.ckpt_step"], "null")


if __name__ == "__main__":
    unittest.main()
