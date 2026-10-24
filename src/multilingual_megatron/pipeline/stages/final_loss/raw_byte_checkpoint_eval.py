"""Common raw-document bits-per-byte validation for native Stage-2 recipes.

The model-specific tokenization is intentionally retained.  Each checkpoint is
scored on the same sealed NFC raw documents, artificial EOD/pad targets are
excluded, and the likelihood numerator is divided by the exact UTF-8-byte
denominator of the raw selection.  This makes Qwen and Nemotron comparable
without pretending their tokenizer-token NLLs share a denominator.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from .per_language_checkpoint_eval import (
    ExactLanguageDataset,
    TokenStream,
    _atomic_json,
    _distributed_loss_stats,
    _open_indexed_sources,
    _sha256_file,
)
from ..training.checkpoint_state import checkpoint_path_for_step
from .main_head import main_prediction_only


BYTE_EVALUATION_SPEC_SCHEMA = "stage2_qwen3_raw_byte_checkpoint_eval/v1"
BYTE_EVALUATION_RESULT_SCHEMA = "stage2_qwen3_byte_validation_result/v1"


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def _payload_sha256(payload: Mapping[str, Any], *, omit: Sequence[str] = ()) -> str:
    omitted = set(omit)
    return hashlib.sha256(
        _canonical_json_bytes({key: value for key, value in payload.items() if key not in omitted})
    ).hexdigest()


def _load_object(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {label}: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return payload


def _resolve(base: Path, value: object, *, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty path")
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve()


def _sha(value: object, *, field: str) -> str:
    result = str(value)
    if len(result) != 64 or any(char not in "0123456789abcdef" for char in result):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return result


@dataclass(frozen=True, slots=True)
class RawByteEvaluationSpec:
    source_path: Path
    source_sha256: str
    run_id: str
    contract_sha256: str
    recipe_name: str
    recipe_overrides: tuple[str, ...]
    model_contract: Mapping[str, Any]
    output_dir: Path
    checkpoint_root: Path
    checkpoint_step: int
    sequence_length: int
    eval_micro_batch_size: int
    tokenizer_type: str
    tokenizer_model: Path
    tokenizer_model_sha256: str
    vocab_size: int
    context_token_id: int
    special_token_ids: tuple[int, ...]
    prefixes_by_language: Mapping[str, tuple[str, ...]]
    bytes_by_language: Mapping[str, int]
    raw_manifest_path: Path
    raw_manifest_sha256: str
    require_moe_routing_diagnostics: bool = True


def load_raw_byte_evaluation_spec(path: Path) -> RawByteEvaluationSpec:
    source_path = path.resolve()
    raw = _load_object(source_path, label="raw-byte evaluation spec")
    if raw.get("schema") != BYTE_EVALUATION_SPEC_SCHEMA:
        raise ValueError(f"unsupported raw-byte evaluation spec schema: {raw.get('schema')!r}")
    declared = _sha(raw.get("spec_payload_sha256"), field="spec_payload_sha256")
    if _payload_sha256(raw, omit=("spec_payload_sha256",)) != declared:
        raise ValueError("raw-byte evaluation spec payload hash mismatch")
    base = source_path.parent
    contract_sha = _sha(raw.get("contract_sha256"), field="contract_sha256")
    run_id = raw.get("run_id")
    recipe_name = raw.get("recipe_name")
    if not isinstance(run_id, str) or not run_id or not isinstance(recipe_name, str) or not recipe_name:
        raise ValueError("run_id and recipe_name must be non-empty strings")
    overrides = raw.get("recipe_overrides", [])
    if not isinstance(overrides, list) or any(not isinstance(value, str) for value in overrides):
        raise ValueError("recipe_overrides must be a string list")
    require_routing = raw.get("require_moe_routing_diagnostics", True)
    if not isinstance(require_routing, bool):
        raise ValueError("require_moe_routing_diagnostics must be a boolean")
    model_contract = raw.get("model_contract")
    if not isinstance(model_contract, dict) or not model_contract:
        raise ValueError("model_contract must be a non-empty object")
    output_dir = _resolve(base, raw.get("output_dir"), field="output_dir")

    checkpoint = raw.get("checkpoint")
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be an object")
    checkpoint_root = _resolve(base, checkpoint.get("root"), field="checkpoint.root")
    checkpoint_step = checkpoint.get("step")
    if not isinstance(checkpoint_step, int) or checkpoint_step <= 0:
        raise ValueError("checkpoint.step must be a positive integer")
    tracker = checkpoint_root / "latest_checkpointed_iteration.txt"
    if not tracker.is_file() or int(tracker.read_text(encoding="utf-8").strip()) != checkpoint_step:
        raise ValueError("checkpoint root tracker does not match checkpoint.step")
    if not checkpoint_path_for_step(checkpoint_root, checkpoint_step).is_dir():
        raise ValueError("checkpoint root lacks the selected iter_* state")

    sequence_length = raw.get("sequence_length")
    eval_micro_batch_size = raw.get("eval_micro_batch_size")
    if not isinstance(sequence_length, int) or sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if not isinstance(eval_micro_batch_size, int) or eval_micro_batch_size <= 0:
        raise ValueError("eval_micro_batch_size must be positive")
    tokenizer = raw.get("tokenizer")
    if not isinstance(tokenizer, dict):
        raise ValueError("tokenizer must be an object")
    tokenizer_type = tokenizer.get("type")
    if tokenizer_type not in ("HuggingFaceTokenizer", "SentencePieceTokenizer"):
        raise ValueError("raw-byte evaluator requires HuggingFaceTokenizer or SentencePieceTokenizer")
    tokenizer_model = _resolve(base, tokenizer.get("model"), field="tokenizer.model")
    tokenizer_hash = _sha(tokenizer.get("model_sha256"), field="tokenizer.model_sha256")
    # HF tokenizers are directories hashed by tokenizer.json; SentencePiece is one model file.
    model_file = tokenizer_model / "tokenizer.json" if tokenizer_type == "HuggingFaceTokenizer" else tokenizer_model
    if not model_file.is_file() or _sha256_file(model_file) != tokenizer_hash:
        raise ValueError("tokenizer model or model-file hash drift")
    vocab_size = tokenizer.get("vocab_size")
    context_token_id = tokenizer.get("context_token_id")
    special = tokenizer.get("special_token_ids")
    if not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError("tokenizer.vocab_size must be positive")
    if not isinstance(context_token_id, int) or context_token_id < 0:
        raise ValueError("tokenizer.context_token_id must be non-negative")
    if not isinstance(special, list) or not special or any(not isinstance(value, int) for value in special):
        raise ValueError("tokenizer.special_token_ids must be a non-empty integer list")
    special_ids = tuple(sorted(set(int(value) for value in special)))
    if context_token_id not in special_ids or max(special_ids) >= vocab_size:
        raise ValueError("tokenizer special-token contract is invalid")

    data = raw.get("validation_data_manifest")
    raw_validation = raw.get("raw_validation_manifest")
    if not isinstance(data, dict) or not isinstance(raw_validation, dict):
        raise ValueError("validation_data_manifest and raw_validation_manifest must be objects")
    data_path = _resolve(base, data.get("path"), field="validation_data_manifest.path")
    data_hash = _sha(data.get("sha256"), field="validation_data_manifest.sha256")
    if _sha256_file(data_path) != data_hash:
        raise ValueError("tokenized validation manifest SHA-256 drift")
    data_manifest = _load_object(data_path, label="tokenized validation manifest")
    if data_manifest.get("format") != "megatron_gpt":
        raise ValueError("tokenized validation manifest must be Megatron GPT")
    splits = data_manifest.get("splits")
    validation = splits.get("validation") if isinstance(splits, dict) else None
    if not isinstance(validation, dict):
        raise ValueError("tokenized validation manifest lacks splits.validation")
    prefixes = validation.get("prefixes_by_language")
    artifacts = validation.get("prefix_artifacts_by_language")
    if not isinstance(prefixes, dict) or not isinstance(artifacts, dict):
        raise ValueError("tokenized validation manifest lacks per-language prefix artifacts")

    raw_path = _resolve(base, raw_validation.get("path"), field="raw_validation_manifest.path")
    raw_hash = _sha(raw_validation.get("sha256"), field="raw_validation_manifest.sha256")
    if _sha256_file(raw_path) != raw_hash:
        raise ValueError("raw byte-validation manifest SHA-256 drift")
    raw_manifest = _load_object(raw_path, label="raw byte-validation manifest")
    language_bytes = raw_manifest.get("languages")
    expected_languages = raw_manifest.get("expected_language_count", 200)
    if not isinstance(language_bytes, dict) or len(language_bytes) != expected_languages:
        raise ValueError(f"raw byte-validation manifest must contain exactly {expected_languages} languages")
    if set(prefixes) != set(language_bytes) or set(artifacts) != set(language_bytes):
        raise ValueError("raw and tokenized byte-validation language coverage differs")
    normalized_prefixes: dict[str, tuple[str, ...]] = {}
    bytes_by_language: dict[str, int] = {}
    for language in sorted(language_bytes):
        byte_entry = language_bytes[language]
        if not isinstance(byte_entry, dict):
            raise ValueError(f"invalid raw byte entry for {language}")
        byte_count = byte_entry.get("normalized_utf8_bytes")
        if not isinstance(byte_count, int) or byte_count <= 0:
            raise ValueError(f"invalid raw UTF-8-byte count for {language}")
        language_prefixes = prefixes.get(language)
        language_artifacts = artifacts.get(language)
        if not isinstance(language_prefixes, list) or not language_prefixes:
            raise ValueError(f"missing tokenized validation prefix for {language}")
        if not isinstance(language_artifacts, list) or len(language_artifacts) != len(language_prefixes):
            raise ValueError(f"tokenized artifact mismatch for {language}")
        resolved: list[str] = []
        artifacts_by_prefix = {
            str(item.get("prefix")): item for item in language_artifacts if isinstance(item, dict)
        }
        for raw_prefix in language_prefixes:
            prefix = _resolve(data_path.parent, raw_prefix, field=f"{language}.validation_prefix")
            artifact = artifacts_by_prefix.get(str(raw_prefix))
            if not isinstance(artifact, dict):
                raise ValueError(f"missing artifact identity for {language}/{raw_prefix}")
            for suffix, hash_key, size_key in ((".bin", "bin_sha256", "bin_size_bytes"), (".idx", "idx_sha256", "idx_size_bytes")):
                artifact_path = Path(str(prefix) + suffix)
                expected_hash = _sha(artifact.get(hash_key), field=f"{language}.{hash_key}")
                expected_size = artifact.get(size_key)
                if not isinstance(expected_size, int) or expected_size < 0:
                    raise ValueError(f"invalid {language}.{size_key}")
                if not artifact_path.is_file() or artifact_path.stat().st_size != expected_size or _sha256_file(artifact_path) != expected_hash:
                    raise ValueError(f"tokenized byte-validation artifact drift: {artifact_path}")
            resolved.append(str(prefix))
        normalized_prefixes[language] = tuple(resolved)
        bytes_by_language[language] = byte_count

    return RawByteEvaluationSpec(
        source_path=source_path,
        source_sha256=_sha256_file(source_path),
        run_id=run_id,
        contract_sha256=contract_sha,
        recipe_name=recipe_name,
        recipe_overrides=tuple(overrides),
        model_contract=model_contract,
        output_dir=output_dir,
        checkpoint_root=checkpoint_root,
        checkpoint_step=checkpoint_step,
        sequence_length=sequence_length,
        eval_micro_batch_size=eval_micro_batch_size,
        tokenizer_type=tokenizer_type,
        tokenizer_model=tokenizer_model,
        tokenizer_model_sha256=tokenizer_hash,
        vocab_size=vocab_size,
        context_token_id=context_token_id,
        special_token_ids=special_ids,
        prefixes_by_language=normalized_prefixes,
        bytes_by_language=bytes_by_language,
        raw_manifest_path=raw_path,
        raw_manifest_sha256=raw_hash,
        require_moe_routing_diagnostics=require_routing,
    )


def configure_raw_byte_checkpoint_evaluation(config: Any, spec: RawByteEvaluationSpec) -> Any:
    mismatches = [
        f"{field}:{getattr(config.model, field, None)!r}!={expected!r}"
        for field, expected in spec.model_contract.items()
        if getattr(config.model, field, None) != expected
    ]
    if mismatches:
        raise ValueError("raw-byte evaluation model contract mismatch: " + "; ".join(mismatches))
    config.checkpoint.load = str(spec.checkpoint_root)
    config.checkpoint.ckpt_step = spec.checkpoint_step
    config.checkpoint.load_optim = False
    config.checkpoint.load_rng = False
    config.checkpoint.async_save = False
    config.checkpoint.save = None
    config.validation.skip_train = True
    config.validation.eval_interval = 0
    config.validation.eval_iters = 0
    # Evaluation uses variable final batches; training CUDA graphs are not reused.
    config.model.cuda_graph_impl = "none"
    config.model.cuda_graph_scope = []
    config.tokenizer.tokenizer_type = spec.tokenizer_type
    config.tokenizer.tokenizer_model = str(spec.tokenizer_model)
    return config


def _routing_health(config: Any, *, diagnostics: Any, language: str, rank: int,
                    required: bool = True) -> dict[str, Any]:
    is_moe = int(getattr(config.model, "num_moe_experts", 0) or 0) > 1
    if not is_moe:
        return {"applicable": False, "zero_routed_token_drops": True}
    if not required:
        return {"applicable": True, "evidence_available": False,
                "reason": "not requested", "zero_routed_token_drops": None}
    if diagnostics is None:
        raise RuntimeError("missing required MoE routing diagnostics")
    if not diagnostics.get("evidence_available", False):
        raise RuntimeError(f"{language}: invalid routing evidence: {diagnostics.get('evidence_errors')}")
    totals = diagnostics.get("totals", {}) if isinstance(diagnostics, dict) else {}
    dropped = totals.get("dropped_assignments")
    if not isinstance(dropped, int) or dropped != 0:
        raise RuntimeError(f"{language}: observed missing or nonzero routed-token drops")
    diagnostics["zero_routed_token_drops"] = True
    return diagnostics


def run_raw_byte_checkpoint_evaluation(config: Any, forward_step_func: Any, spec_path: Path) -> None:
    """Load one checkpoint and write macro/pool bits-per-byte evidence."""

    import torch.distributed as dist
    from megatron.core.rerun_state_machine import RerunDataIterator
    from megatron.bridge.data.samplers import build_pretraining_data_loader
    from megatron.bridge.training.config import runtime_config_update
    from megatron.bridge.training.eval import evaluate
    from megatron.bridge.training.pretrain import _maybe_destroy_process_group
    from megatron.bridge.training.setup import setup
    from megatron.bridge.training.state import GlobalState
    from megatron.bridge.training.train import _finish_train

    spec = load_raw_byte_evaluation_spec(spec_path)
    configure_raw_byte_checkpoint_evaluation(config, spec)
    runtime_config_update(config)
    started = time.perf_counter()
    state = GlobalState()
    state.cfg = config

    def _empty_dataset_provider(_sample_counts: Sequence[int], _dataset_config: Any):
        return None, None, None

    should_destroy_process_group = not dist.is_initialized()
    setup_output = setup(state, _empty_dataset_provider)
    state = setup_output.state
    model = setup_output.model
    checkpoint_manager = setup_output.checkpoint_manager
    pg_collection = setup_output.pg_collection
    rank = dist.get_rank() if dist.is_initialized() else 0
    if int(state.train_state.step) != spec.checkpoint_step:
        raise RuntimeError(f"loaded checkpoint step {state.train_state.step}, expected {spec.checkpoint_step}")

    is_moe = int(getattr(config.model, "num_moe_experts", 0) or 0) > 1
    from .moe_validation_diagnostics import prepare_moe_validation_diagnostics

    router_layers = prepare_moe_validation_diagnostics(
        config.model, required=spec.require_moe_routing_diagnostics
    )
    if router_layers is not None:
        from .routing_batch_context import wrap_routing_forward_step
        from megatron.bridge.training.utils.train_utils import prepare_forward_step_func

        forward_step_func = wrap_routing_forward_step(
            prepare_forward_step_func(forward_step_func, state), expected_layers=router_layers
        )
    try:
        dp_size = int(pg_collection.dp.size())
        dp_rank = int(pg_collection.dp.rank())
        config.validation.eval_micro_batch_size = spec.eval_micro_batch_size
        config.validation.eval_global_batch_size = spec.eval_micro_batch_size * dp_size
        observations: dict[str, dict[str, Any]] = {}
        if rank == 0:
            spec.output_dir.mkdir(parents=True, exist_ok=True)
            (spec.output_dir / ".byte_validation_complete").unlink(missing_ok=True)
        total_nll = 0.0
        total_bytes = 0
        total_forward_seconds = 0.0
        all_zero_drops = True if not is_moe or router_layers is not None else None

        for language in sorted(spec.prefixes_by_language):
            diagnostics = None
            if router_layers is not None:
                from .moe_validation_diagnostics import collect_moe_validation_diagnostics, reset_moe_validation_diagnostics

                reset_moe_validation_diagnostics()
            sources = _open_indexed_sources(spec.prefixes_by_language[language])
            stream = TokenStream(sources)
            dataset = ExactLanguageDataset(
                stream,
                sequence_length=spec.sequence_length,
                context_token_id=spec.context_token_id,
                special_token_ids=spec.special_token_ids,
                sample_multiple=spec.eval_micro_batch_size * dp_size,
            )
            eval_iters = len(dataset) // (spec.eval_micro_batch_size * dp_size)
            if eval_iters <= 0:
                raise RuntimeError(f"{language}: insufficient data for one distributed evaluation batch")
            config.validation.eval_iters = eval_iters
            loader = build_pretraining_data_loader(
                dataset,
                consumed_samples=0,
                dataloader_type="single",
                micro_batch_size=spec.eval_micro_batch_size,
                num_workers=0,
                data_sharding=False,
                pin_memory=True,
                persistent_workers=False,
                data_parallel_rank=dp_rank,
                data_parallel_size=dp_size,
                drop_last=True,
                global_batch_size=spec.eval_micro_batch_size * dp_size,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            forward_started = time.perf_counter()
            with main_prediction_only(model):
                loss_dict, _non_loss, timelimit = evaluate(
                    state,
                    forward_step_func,
                    RerunDataIterator(iter(loader)),
                    model,
                    None,
                    config.model,
                    verbose=True,
                    pg_collection=pg_collection,
                    return_loss_sufficient_statistics=True,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            forward_seconds = time.perf_counter() - forward_started
            total_forward_seconds += forward_seconds
            if timelimit:
                raise RuntimeError(f"time limit reached while evaluating {language}")
            nll_sum, scored_tokens = _distributed_loss_stats(loss_dict)
            if not math.isfinite(nll_sum) or scored_tokens <= 0:
                raise RuntimeError(f"{language}: non-finite loss statistic or empty token denominator")
            if router_layers is not None:
                diagnostics = collect_moe_validation_diagnostics(
                    expected_layer_indices=router_layers,
                    expected_num_experts=int(getattr(config.model, "num_moe_experts", 0) or 0),
                    expected_sample_count=len(dataset),
                    expected_valid_tokens=stream.total_tokens,
                    sequence_length=spec.sequence_length,
                )
            routing = _routing_health(config, diagnostics=diagnostics, language=language, rank=rank,
                                      required=spec.require_moe_routing_diagnostics)
            byte_count = int(spec.bytes_by_language[language])
            bpb = nll_sum / float(byte_count) / math.log(2.0)
            if not math.isfinite(bpb):
                raise RuntimeError(f"{language}: non-finite bits-per-byte")
            if rank == 0:
                observation = {
                    "nll_sum": nll_sum,
                    "scored_token_count": scored_tokens,
                    "normalized_utf8_bytes": byte_count,
                    "bits_per_utf8_byte": bpb,
                    "forward_seconds": forward_seconds,
                    "scored_tokens_per_second": scored_tokens / forward_seconds if forward_seconds else 0.0,
                    "routing": routing,
                }
                observations[language] = observation
                total_nll += nll_sum
                total_bytes += byte_count
                if all_zero_drops is not None:
                    all_zero_drops = all_zero_drops and bool(routing.get("zero_routed_token_drops", False))
            if dist.is_initialized():
                dist.barrier()
            del loader, dataset, stream, sources

        if rank == 0:
            per_language = [row["bits_per_utf8_byte"] for row in observations.values()]
            result: dict[str, Any] = {
                "schema": BYTE_EVALUATION_RESULT_SCHEMA,
                "status": "complete",
                "run_id": spec.run_id,
                "contract_sha256": spec.contract_sha256,
                "spec": {"path": str(spec.source_path), "sha256": spec.source_sha256},
                "checkpoint_step": spec.checkpoint_step,
                "checkpoint_root": str(spec.checkpoint_root),
                "raw_validation_manifest": {"path": str(spec.raw_manifest_path), "sha256": spec.raw_manifest_sha256},
                "primary_metric": "macro_bits_per_utf8_byte",
                "prediction_head": "main_next_token",
                "routing_diagnostics_requested": spec.require_moe_routing_diagnostics,
                "macro_bits_per_utf8_byte": sum(per_language) / len(per_language),
                "pooled_bits_per_utf8_byte": total_nll / float(total_bytes) / math.log(2.0),
                "total_nll_sum": total_nll,
                "total_normalized_utf8_bytes": total_bytes,
                "languages": observations,
                "zero_nan_inf": True,
                "zero_routed_token_drops": all_zero_drops,
                "timing": {
                    "total_forward_seconds": total_forward_seconds,
                    "total_seconds": time.perf_counter() - started,
                },
            }
            result["result_payload_sha256"] = _payload_sha256(result)
            _atomic_json(spec.output_dir / "byte_validation_result.json", result)
            (spec.output_dir / ".byte_validation_complete").write_text("ok\n", encoding="utf-8")
        if dist.is_initialized():
            dist.barrier()
    finally:
        try:
            _finish_train(state, checkpoint_manager)
        finally:
            _maybe_destroy_process_group(should_destroy_process_group)


__all__ = [
    "BYTE_EVALUATION_RESULT_SCHEMA",
    "BYTE_EVALUATION_SPEC_SCHEMA",
    "RawByteEvaluationSpec",
    "configure_raw_byte_checkpoint_evaluation",
    "load_raw_byte_evaluation_spec",
    "run_raw_byte_checkpoint_evaluation",
]
