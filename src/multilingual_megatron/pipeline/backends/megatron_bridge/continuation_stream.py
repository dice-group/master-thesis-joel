"""Fail-closed dataset-stream and checkpoint handoff support for long continuations.

The production Nemotron continuation needs two deliberately different data
semantics:

* ``replay`` reuses an existing, immutable Megatron index cache.  It must never
  silently rebuild an index mapping with a different requested horizon.
* ``phase_extension`` builds one sealed local stream while preserving the
  global training-state cursor restored from the parent checkpoint.  The local
  sampler starts at zero; the optimizer, RNG, scheduler, and global cursor do
  not.

This module patches only the process-local Bridge/Megatron Python objects used
by the study runner.  It does not edit Megatron-LM or persist any framework
changes.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from multilingual_megatron.pipeline.stages.training.checkpoint_state import (
    inspect_full_state_checkpoint,
)


_SPEC_ATTR = "_multilingual_continuation_stream_spec"
_PATCH_ATTR = "_multilingual_continuation_stream_patched"
_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class ContinuationStreamSpec:
    """Immutable description of one replay or extension data stream."""

    schema_version: int
    mode: str
    stream_id: str
    dataset_cache_dir: str
    validation_cache_dir: str
    receipt_dir: str
    require_cache_hit: bool
    train_random_seed: int
    validation_random_seed: int
    global_sample_offset: int
    phase_train_samples: int | None
    expected_start_step: int
    expected_start_consumed_samples: int
    require_exact_start_state: bool
    source_manifest: str
    source_manifest_payload_sha256: str
    tokenizer_model_sha256: str
    continuation_contract_sha256: str
    expected_dataset_cache_manifest_sha256: str | None
    expected_validation_cache_manifest_sha256: str | None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ContinuationStreamSpec":
        expected = {
            "schema_version",
            "mode",
            "stream_id",
            "dataset_cache_dir",
            "validation_cache_dir",
            "receipt_dir",
            "require_cache_hit",
            "train_random_seed",
            "validation_random_seed",
            "global_sample_offset",
            "phase_train_samples",
            "expected_start_step",
            "expected_start_consumed_samples",
            "require_exact_start_state",
            "source_manifest",
            "source_manifest_payload_sha256",
            "tokenizer_model_sha256",
            "continuation_contract_sha256",
            "expected_dataset_cache_manifest_sha256",
            "expected_validation_cache_manifest_sha256",
        }
        missing = sorted(expected.difference(payload))
        unknown = sorted(set(payload).difference(expected))
        if missing or unknown:
            raise ValueError(
                "invalid continuation stream spec fields: "
                f"missing={missing}, unknown={unknown}"
            )
        spec = cls(
            schema_version=int(payload["schema_version"]),
            mode=str(payload["mode"]),
            stream_id=str(payload["stream_id"]),
            dataset_cache_dir=str(payload["dataset_cache_dir"]),
            validation_cache_dir=str(payload["validation_cache_dir"]),
            receipt_dir=str(payload["receipt_dir"]),
            require_cache_hit=bool(payload["require_cache_hit"]),
            train_random_seed=int(payload["train_random_seed"]),
            validation_random_seed=int(payload["validation_random_seed"]),
            global_sample_offset=int(payload["global_sample_offset"]),
            phase_train_samples=(
                None if payload["phase_train_samples"] is None else int(payload["phase_train_samples"])
            ),
            expected_start_step=int(payload["expected_start_step"]),
            expected_start_consumed_samples=int(payload["expected_start_consumed_samples"]),
            require_exact_start_state=bool(payload["require_exact_start_state"]),
            source_manifest=str(payload["source_manifest"]),
            source_manifest_payload_sha256=str(payload["source_manifest_payload_sha256"]),
            tokenizer_model_sha256=str(payload["tokenizer_model_sha256"]),
            continuation_contract_sha256=str(payload["continuation_contract_sha256"]),
            expected_dataset_cache_manifest_sha256=(
                None
                if payload["expected_dataset_cache_manifest_sha256"] is None
                else str(payload["expected_dataset_cache_manifest_sha256"])
            ),
            expected_validation_cache_manifest_sha256=(
                None
                if payload["expected_validation_cache_manifest_sha256"] is None
                else str(payload["expected_validation_cache_manifest_sha256"])
            ),
        )
        spec.validate()
        return spec

    def validate(self) -> None:
        if self.schema_version != _SCHEMA_VERSION:
            raise ValueError(
                f"unsupported continuation stream schema {self.schema_version}; "
                f"expected {_SCHEMA_VERSION}"
            )
        if self.mode not in {"replay", "phase_extension"}:
            raise ValueError(f"unsupported continuation stream mode: {self.mode!r}")
        if not self.stream_id:
            raise ValueError("continuation stream_id must be non-empty")
        for field_name in (
            "dataset_cache_dir",
            "validation_cache_dir",
            "receipt_dir",
            "source_manifest",
            "source_manifest_payload_sha256",
            "tokenizer_model_sha256",
            "continuation_contract_sha256",
        ):
            if not str(getattr(self, field_name)).strip():
                raise ValueError(f"continuation {field_name} must be non-empty")
        if self.expected_start_step < 0 or self.expected_start_consumed_samples < 0:
            raise ValueError("continuation start state must be non-negative")
        if self.mode == "replay":
            if self.global_sample_offset != 0 or self.phase_train_samples is not None:
                raise ValueError("replay stream must not define an offset or phase-local sample horizon")
        else:
            if self.global_sample_offset < 0:
                raise ValueError("phase extension global_sample_offset must be non-negative")
            if self.phase_train_samples is None or self.phase_train_samples <= 0:
                raise ValueError("phase extension requires positive phase_train_samples")
        if self.require_cache_hit:
            if not self.expected_dataset_cache_manifest_sha256:
                raise ValueError("cache-hit stream requires an expected dataset-cache manifest digest")
            if not self.expected_validation_cache_manifest_sha256:
                raise ValueError("cache-hit stream requires an expected validation-cache manifest digest")
        for field_name in (
            "source_manifest_payload_sha256",
            "tokenizer_model_sha256",
            "continuation_contract_sha256",
            "expected_dataset_cache_manifest_sha256",
            "expected_validation_cache_manifest_sha256",
        ):
            value = getattr(self, field_name)
            if value is not None and len(value) != 64:
                raise ValueError(f"continuation {field_name} must be a SHA256 digest or null")
        if (
            Path(self.dataset_cache_dir).expanduser().resolve()
            == Path(self.validation_cache_dir).expanduser().resolve()
            and self.expected_dataset_cache_manifest_sha256
            != self.expected_validation_cache_manifest_sha256
        ):
            raise ValueError("shared continuation cache must have one identical expected digest")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def digest(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def lineage_digest(self) -> str:
        """Digest only data/resume semantics, excluding operational guard wiring.

        The reservation phase builds a cache and the normal-queue phase then
        tightens the cache-hit guard and writes a different receipt.  Those
        operational changes must not make a valid handoff look like a new data
        stream, while any sampler/corpus change must.
        """

        fields = {
            "mode": self.mode,
            "stream_id": self.stream_id,
            "dataset_cache_dir": str(Path(self.dataset_cache_dir).expanduser().resolve()),
            "validation_cache_dir": str(Path(self.validation_cache_dir).expanduser().resolve()),
            "train_random_seed": self.train_random_seed,
            "validation_random_seed": self.validation_random_seed,
            "global_sample_offset": self.global_sample_offset,
            "phase_train_samples": self.phase_train_samples,
            "expected_start_step": self.expected_start_step,
            "expected_start_consumed_samples": self.expected_start_consumed_samples,
            "source_manifest": str(Path(self.source_manifest).expanduser().resolve()),
            "source_manifest_payload_sha256": self.source_manifest_payload_sha256,
            "tokenizer_model_sha256": self.tokenizer_model_sha256,
            "continuation_contract_sha256": self.continuation_contract_sha256,
        }
        canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_continuation_stream_spec(path: Path | str) -> ContinuationStreamSpec:
    resolved = Path(path).expanduser().resolve()
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"continuation stream spec must be a JSON object: {resolved}")
    # Specs are portable repository artifacts.  Resolve their paths against the
    # spec itself rather than the Bridge subprocess working directory.
    for field_name in (
        "dataset_cache_dir",
        "validation_cache_dir",
        "receipt_dir",
        "source_manifest",
    ):
        raw = Path(str(payload[field_name])).expanduser()
        if not raw.is_absolute():
            payload[field_name] = str((resolved.parent / raw).resolve())
    return ContinuationStreamSpec.from_dict(payload)


def attach_continuation_stream(config: Any, spec: ContinuationStreamSpec) -> None:
    """Attach the immutable stream spec after all ordinary config overrides."""

    if not hasattr(config, "dataset") or config.dataset is None:
        raise ValueError("continuation streams require a configured dataset")
    _validate_source_manifest(spec)
    config.dataset.path_to_cache = str(Path(spec.dataset_cache_dir).expanduser().resolve())
    # Replay has one stream seed; phase extension deliberately uses the frozen
    # validation seed on the root config and replaces only the train clone.
    config.dataset.random_seed = int(spec.validation_random_seed)
    setattr(config.dataset, _SPEC_ATTR, spec)
    install_continuation_stream_patches()


def _spec_for_dataset(dataset_config: Any) -> ContinuationStreamSpec | None:
    value = getattr(dataset_config, _SPEC_ATTR, None)
    return value if isinstance(value, ContinuationStreamSpec) else None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_manifest_identity(
    manifest_path: Path,
    *,
    expected_manifest_hash: str,
    expected_tokenizer_hash: str,
) -> None:
    """Recompute the canonical manifest and tokenizer identities from disk."""

    manifest_path = manifest_path.expanduser().resolve()
    if not manifest_path.is_file():
        raise RuntimeError(f"continuation source manifest is missing: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"continuation source manifest is unreadable: {manifest_path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"continuation source manifest is not an object: {manifest_path}")
    recorded_manifest_hash = str(payload.get("manifest_payload_sha256", ""))
    unsigned_manifest = dict(payload)
    unsigned_manifest.pop("manifest_payload_sha256", None)
    recomputed_manifest_hash = hashlib.sha256(
        json.dumps(
            unsigned_manifest,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if recorded_manifest_hash != expected_manifest_hash:
        raise RuntimeError(
            "continuation manifest payload hash mismatch: "
            f"{recorded_manifest_hash}!={expected_manifest_hash}"
        )
    if recomputed_manifest_hash != expected_manifest_hash:
        raise RuntimeError(
            "continuation manifest payload contents hash mismatch: "
            f"{recomputed_manifest_hash}!={expected_manifest_hash}"
        )
    recorded_tokenizer_hash = str(payload.get("tokenizer_model_sha256", ""))
    tokenizer_root = Path(str(payload.get("tokenizer_model", ""))).expanduser()
    tokenizer_file = tokenizer_root / "tokenizer.json"
    actual_tokenizer_hash = _sha256_file(tokenizer_file) if tokenizer_file.is_file() else ""
    if recorded_tokenizer_hash != expected_tokenizer_hash:
        raise RuntimeError(
            "continuation tokenizer hash mismatch: "
            f"{recorded_tokenizer_hash}!={expected_tokenizer_hash}"
        )
    if actual_tokenizer_hash != expected_tokenizer_hash:
        raise RuntimeError(
            "continuation tokenizer contents hash mismatch: "
            f"{actual_tokenizer_hash}!={expected_tokenizer_hash}"
        )


def _validate_source_manifest(spec: ContinuationStreamSpec) -> None:
    """Bind every continuation stream to the audited corpus/tokenizer lineage."""

    _validate_manifest_identity(
        Path(spec.source_manifest),
        expected_manifest_hash=spec.source_manifest_payload_sha256,
        expected_tokenizer_hash=spec.tokenizer_model_sha256,
    )


def validate_data_manifest_for_stream(
    spec: ContinuationStreamSpec,
    data_manifest: Path | str,
) -> None:
    """Require the launch manifest to be precisely the stream's audited one."""

    expected = Path(spec.source_manifest).expanduser().resolve()
    actual = Path(data_manifest).expanduser().resolve()
    if actual != expected:
        raise RuntimeError(f"continuation data manifest path mismatch: {actual}!={expected}")
    _validate_source_manifest(spec)


def _cache_manifest(path: Path) -> dict[str, Any]:
    if not path.is_dir():
        raise RuntimeError(f"continuation dataset cache directory is missing: {path}")
    files = []
    for entry in sorted(item for item in path.rglob("*") if item.is_file()):
        files.append(
            {
                "path": str(entry.relative_to(path)),
                "bytes": entry.stat().st_size,
                "sha256": _sha256_file(entry),
            }
        )
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":"))
    return {
        "path": str(path.resolve()),
        "file_count": len(files),
        "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "files": files,
    }


_VERIFIED_CACHE_DIGESTS: set[tuple[str, str]] = set()


def _expected_cache_digest(spec: ContinuationStreamSpec, cache: Path) -> str | None:
    resolved = cache.expanduser().resolve()
    if resolved == Path(spec.dataset_cache_dir).expanduser().resolve():
        return spec.expected_dataset_cache_manifest_sha256
    if resolved == Path(spec.validation_cache_dir).expanduser().resolve():
        return spec.expected_validation_cache_manifest_sha256
    raise RuntimeError(f"continuation cache path is not declared by stream spec: {resolved}")


def _verify_cache_manifest(spec: ContinuationStreamSpec, cache: Path) -> None:
    """Verify cache contents before Megatron is allowed to consume its mappings."""

    expected = _expected_cache_digest(spec, cache)
    if not expected:
        raise RuntimeError(f"continuation cache digest is not declared: {cache}")
    resolved = cache.expanduser().resolve()
    key = (str(resolved), expected)
    if key in _VERIFIED_CACHE_DIGESTS:
        return
    actual = str(_cache_manifest(resolved)["sha256"])
    if actual != expected:
        raise RuntimeError(f"continuation_cache_manifest_mismatch:{actual}!={expected}")
    _VERIFIED_CACHE_DIGESTS.add(key)


def _rank_zero() -> bool:
    try:
        import torch

        return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    except Exception:
        return True


def _barrier_if_initialized() -> None:
    try:
        import torch

        if torch.distributed.is_initialized():
            torch.distributed.barrier()
    except Exception:
        return


def _write_stream_receipt(spec: ContinuationStreamSpec) -> None:
    """Write a content-addressed cache receipt once data construction completes."""

    if _rank_zero():
        receipt_dir = Path(spec.receipt_dir).expanduser().resolve()
        receipt_dir.mkdir(parents=True, exist_ok=True)
        cache_paths = [Path(spec.dataset_cache_dir).expanduser().resolve()]
        validation_cache = Path(spec.validation_cache_dir).expanduser().resolve()
        if validation_cache not in cache_paths:
            cache_paths.append(validation_cache)
        payload = {
            "schema_version": 1,
            "kind": "continuation_stream_receipt",
            "stream": spec.to_dict(),
            "stream_sha256": spec.digest,
            "cache_manifests": [_cache_manifest(path) for path in cache_paths],
        }
        path = receipt_dir / "continuation_stream_receipt.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    _barrier_if_initialized()


def _split_only_config(dataset_config: Any, *, enabled_splits: set[int], random_seed: int, cache_dir: str) -> Any:
    """Clone a physical-split GPT config while retaining only selected splits."""

    blend_per_split = getattr(dataset_config, "blend_per_split", None)
    if not isinstance(blend_per_split, list) or len(blend_per_split) != 3:
        raise RuntimeError(
            "phase-extension streams require manifest-backed physical train/validation/test splits"
        )
    clone = copy.copy(dataset_config)
    clone.blend = None
    clone.split = None
    clone.split_matrix = None
    clone.blend_per_split = [
        blend_per_split[index] if index in enabled_splits else None for index in range(3)
    ]
    clone.random_seed = int(random_seed)
    clone.path_to_cache = str(Path(cache_dir).expanduser().resolve())
    setattr(clone, _SPEC_ATTR, _spec_for_dataset(dataset_config))
    return clone


def _require_file(path: Path, *, expected_text: str | None = None) -> None:
    if not path.is_file():
        raise RuntimeError(f"continuation_cache_miss:{path}")
    if expected_text is not None and path.read_text(encoding="utf-8") != expected_text:
        raise RuntimeError(f"continuation_cache_description_mismatch:{path}")


def _install_cache_hit_guards() -> None:
    from megatron.core.datasets.blended_dataset import BlendedDataset
    from megatron.core.datasets.gpt_dataset import GPTDataset

    if not getattr(GPTDataset, _PATCH_ATTR, False):
        original_gpt = GPTDataset._build_document_sample_shuffle_indices

        def guarded_gpt(self):
            spec = _spec_for_dataset(self.config)
            if spec is not None and spec.require_cache_hit:
                cache = Path(self.config.path_to_cache or "").expanduser().resolve()
                _verify_cache_manifest(spec, cache)
                base = f"{self.unique_description_hash}-{type(self).__name__}-{self.index_split.name}"
                _require_file(cache / f"{base}-description.txt", expected_text=self.unique_description)
                for suffix in ("document_index.npy", "sample_index.npy", "shuffle_index.npy"):
                    _require_file(cache / f"{base}-{suffix}")
            return original_gpt(self)

        GPTDataset._build_document_sample_shuffle_indices = guarded_gpt
        setattr(GPTDataset, _PATCH_ATTR, True)

    if not getattr(BlendedDataset, _PATCH_ATTR, False):
        original_blended = BlendedDataset._build_indices

        def guarded_blended(self):
            spec = _spec_for_dataset(self.config)
            if spec is not None and spec.require_cache_hit:
                cache = Path(self.config.path_to_cache or "").expanduser().resolve()
                _verify_cache_manifest(spec, cache)
                base = f"{self.unique_description_hash}-{type(self).__name__}-{self.split.name}"
                _require_file(cache / f"{base}-description.txt", expected_text=self.unique_description)
                _require_file(cache / f"{base}-dataset_index.npy")
                _require_file(cache / f"{base}-dataset_sample_index.npy")
            return original_blended(self)

        BlendedDataset._build_indices = guarded_blended
        setattr(BlendedDataset, _PATCH_ATTR, True)


def _validate_stream_start_state(spec: ContinuationStreamSpec, train_state: Any) -> None:
    """Require the exact planned cursor at the beginning of a sealed segment."""

    if not spec.require_exact_start_state:
        return
    global_step = int(getattr(train_state, "step", -1))
    global_consumed = int(getattr(train_state, "consumed_train_samples", -1))
    if (
        global_step != int(spec.expected_start_step)
        or global_consumed != int(spec.expected_start_consumed_samples)
    ):
        raise RuntimeError(
            "continuation_start_state_mismatch: "
            f"step={global_step}!={spec.expected_start_step}, "
            f"samples={global_consumed}!={spec.expected_start_consumed_samples}"
        )


def _install_loader_patches() -> None:
    import megatron.bridge.data.loaders as loaders

    if getattr(loaders, _PATCH_ATTR, False):
        return
    original_num_samples = loaders.get_train_valid_test_num_samples
    original_build_loaders = loaders.build_train_valid_test_data_loaders

    def continuation_num_samples(cfg):
        train_samples, valid_samples, test_samples = original_num_samples(cfg)
        spec = _spec_for_dataset(cfg.dataset)
        if spec is not None and spec.mode == "phase_extension":
            assert spec.phase_train_samples is not None
            train_samples = spec.phase_train_samples
        return train_samples, valid_samples, test_samples

    def continuation_build_loaders(cfg, train_state, build_train_valid_test_datasets_provider, dp_group):
        spec = _spec_for_dataset(cfg.dataset)
        if spec is None:
            return original_build_loaders(
                cfg, train_state, build_train_valid_test_datasets_provider, dp_group
            )
        _validate_stream_start_state(spec, train_state)
        if spec.mode != "phase_extension":
            return original_build_loaders(
                cfg, train_state, build_train_valid_test_datasets_provider, dp_group
            )
        assert spec.phase_train_samples is not None
        global_consumed = int(train_state.consumed_train_samples)
        local_consumed = global_consumed - int(spec.global_sample_offset)
        if local_consumed < 0 or local_consumed >= int(spec.phase_train_samples):
            raise RuntimeError(
                "invalid phase-extension sampler cursor: "
                f"global={global_consumed}, offset={spec.global_sample_offset}, "
                f"local={local_consumed}, phase_samples={spec.phase_train_samples}"
            )
        train_state.consumed_train_samples = local_consumed
        try:
            return original_build_loaders(
                cfg, train_state, build_train_valid_test_datasets_provider, dp_group
            )
        finally:
            # Only the sampler is phase-local.  All training semantics stay global.
            train_state.consumed_train_samples = global_consumed

    loaders.get_train_valid_test_num_samples = continuation_num_samples
    loaders.build_train_valid_test_data_loaders = continuation_build_loaders
    setattr(loaders, _PATCH_ATTR, True)


def _install_provider_patch() -> None:
    import megatron.bridge.training.pretrain as pretrain_module

    if getattr(pretrain_module, _PATCH_ATTR, False):
        return
    original_get_provider = pretrain_module.get_dataset_provider

    def continuation_get_provider(dataset_config):
        native_provider = original_get_provider(dataset_config)
        spec = _spec_for_dataset(dataset_config)
        if spec is None:
            return native_provider

        if spec.mode == "replay":
            def replay_provider(train_val_test_num_samples, config):
                datasets = native_provider(train_val_test_num_samples, config)
                _write_stream_receipt(spec)
                return datasets

            return replay_provider

        def phase_provider(train_val_test_num_samples, config):
            assert spec.phase_train_samples is not None
            train_config = _split_only_config(
                config,
                enabled_splits={0},
                random_seed=spec.train_random_seed,
                cache_dir=spec.dataset_cache_dir,
            )
            validation_config = _split_only_config(
                config,
                enabled_splits={1, 2},
                random_seed=spec.validation_random_seed,
                cache_dir=spec.validation_cache_dir,
            )
            train_dataset, _, _ = native_provider(
                [spec.phase_train_samples, 0, 0], train_config
            )
            _, valid_dataset, test_dataset = native_provider(
                [0, int(train_val_test_num_samples[1]), int(train_val_test_num_samples[2])],
                validation_config,
            )
            _write_stream_receipt(spec)
            return train_dataset, valid_dataset, test_dataset

        return phase_provider

    pretrain_module.get_dataset_provider = continuation_get_provider
    setattr(pretrain_module, _PATCH_ATTR, True)


def install_continuation_stream_patches() -> None:
    """Install all process-local compatibility wrappers exactly once."""

    _install_cache_hit_guards()
    _install_loader_patches()
    _install_provider_patch()


def validate_continuation_contract(path: Path | str) -> dict[str, Any]:
    """Validate immutable arithmetic and the source/checkpoint lineage."""

    resolved = Path(path).expanduser().resolve()
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"continuation contract must be a JSON object: {resolved}")
    target = payload.get("target", {})
    schedule = payload.get("optimizer_and_schedule", {})
    source = payload.get("source", {})
    canonical_data = payload.get("canonical_data", {})
    frozen = payload.get("frozen_contract", {})

    def contract_path(value: object) -> Path:
        candidate = Path(str(value)).expanduser()
        return candidate.resolve() if candidate.is_absolute() else (resolved.parent / candidate).resolve()

    gbs = int(frozen["global_batch_size"])
    seq_length = int(frozen["sequence_length"])
    final_step = int(target["final_step"])
    final_samples = int(target["final_samples"])
    final_tokens = int(target["final_token_positions"])
    if final_samples != final_step * gbs:
        raise ValueError("final_samples must equal final_step * global_batch_size")
    if final_tokens != final_samples * seq_length:
        raise ValueError("final_token_positions must equal final_samples * sequence_length")
    if int(schedule["warmup_iters"]) + int(schedule["stable_iters"]) + int(schedule["cooldown_iters"]) != final_step:
        raise ValueError("long WSD schedule does not sum to the final step")
    source_step = int(source["checkpoint_step"])
    source_samples = int(source["consumed_train_samples"])
    if source_samples != source_step * gbs:
        raise ValueError(
            "source consumed_train_samples must equal checkpoint_step * global_batch_size"
        )
    manifest_path = contract_path(source["manifest"])
    expected_manifest_hash = str(source["manifest_payload_sha256"])
    expected_tokenizer_hash = str(source["tokenizer_model_sha256"])
    _validate_manifest_identity(
        manifest_path,
        expected_manifest_hash=expected_manifest_hash,
        expected_tokenizer_hash=expected_tokenizer_hash,
    )
    canonical_manifest_path = contract_path(canonical_data["manifest"])
    for field_name, expected in (
        ("manifest", str(manifest_path)),
        ("manifest_payload_sha256", expected_manifest_hash),
        ("tokenizer_model_sha256", expected_tokenizer_hash),
    ):
        actual = str(canonical_manifest_path) if field_name == "manifest" else str(
            canonical_data.get(field_name, "")
        )
        if actual != expected:
            raise ValueError(f"canonical_data.{field_name} does not match the source contract")
    original_cache = contract_path(source["original_cache_dir"])
    expected_original_cache_digest = str(source["original_cache_manifest_sha256"])
    actual_original_cache_digest = str(_cache_manifest(original_cache)["sha256"])
    if actual_original_cache_digest != expected_original_cache_digest:
        raise ValueError(
            "continuation original cache manifest does not match the contract: "
            f"{actual_original_cache_digest}!={expected_original_cache_digest}"
        )
    parent = inspect_full_state_checkpoint(
        checkpoint_root=contract_path(source["checkpoint_root"]),
        checkpoint_step=source_step,
        expected_step=source_step,
        expected_consumed_samples=source_samples,
    )
    if not parent.valid_full_state:
        raise RuntimeError(f"invalid continuation parent checkpoint: {parent.errors}")
    return {
        "schema_version": 1,
        "kind": "continuation_contract_validation",
        "contract": str(resolved),
        "parent_checkpoint": parent.to_dict(),
        "source_cache_manifest_sha256": actual_original_cache_digest,
        "final_step": final_step,
        "final_samples": final_samples,
        "final_token_positions": final_tokens,
    }


def validate_handoff_receipt(
    receipt_path: Path | str,
    *,
    expected_final_step: int,
    global_batch_size: int,
    expected_stream_lineage_sha256: str | None = None,
    expected_continuation_contract_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail closed before a normal-queue job resumes a reservation handoff."""

    resolved = Path(receipt_path).expanduser().resolve()
    receipt = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict) or receipt.get("kind") != "continuation_handoff":
        raise ValueError(f"invalid handoff receipt: {resolved}")
    if int(receipt.get("target_final_step", -1)) != int(expected_final_step):
        raise ValueError("handoff receipt target final step does not match this continuation")
    if int(receipt.get("global_batch_size", -1)) != int(global_batch_size):
        raise ValueError("handoff receipt global batch size does not match this continuation")
    if expected_stream_lineage_sha256 is not None:
        actual_lineage = str(receipt.get("continuation_stream_lineage_sha256", ""))
        if actual_lineage != expected_stream_lineage_sha256:
            raise ValueError("handoff receipt continuation stream lineage does not match")
    if expected_continuation_contract_sha256 is not None:
        actual_contract = str(receipt.get("continuation_contract_sha256", ""))
        if actual_contract != expected_continuation_contract_sha256:
            raise ValueError("handoff receipt continuation contract does not match")
    root = Path(str(receipt["checkpoint_root"])).expanduser().resolve()
    step = int(receipt["latest_step"])
    if step <= 0 or step > int(expected_final_step):
        raise ValueError(f"handoff step {step} is outside (0, {expected_final_step}]")
    expected_samples = step * int(global_batch_size)
    state = inspect_full_state_checkpoint(
        checkpoint_root=root,
        expected_step=step,
        expected_consumed_samples=expected_samples,
    )
    if not state.valid_full_state:
        raise RuntimeError(f"invalid handoff checkpoint: {state.errors}")
    if int(receipt.get("consumed_train_samples", -1)) != expected_samples:
        raise ValueError("handoff receipt sample cursor does not match its checkpoint step")
    return {
        "receipt": receipt,
        "checkpoint_state": state.to_dict(),
        "is_final": step == int(expected_final_step),
    }


def materialize_resume_stream_spec(
    *,
    template_path: Path | str,
    stream_receipt_path: Path | str,
    output_path: Path | str,
) -> dict[str, Any]:
    """Seal a cache-hit resume spec from the reservation stream receipt.

    The phase-2 cache does not exist when the reservation chain is submitted,
    so its content digest cannot honestly live in a static source file.  This
    function turns the completed reservation receipt into the exact normal
    queue spec only after independently rehashing both cache directories.
    """

    template = load_continuation_stream_spec(template_path)
    if template.mode != "phase_extension" or template.require_cache_hit:
        raise ValueError("resume stream template must be a phase extension with cache rebuilding disabled")
    receipt_resolved = Path(stream_receipt_path).expanduser().resolve()
    receipt = json.loads(receipt_resolved.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict) or receipt.get("kind") != "continuation_stream_receipt":
        raise ValueError(f"invalid continuation stream receipt: {receipt_resolved}")
    source_payload = receipt.get("stream")
    if not isinstance(source_payload, dict):
        raise ValueError("continuation stream receipt has no stream payload")
    source = ContinuationStreamSpec.from_dict(source_payload)
    if template.lineage_digest != source.lineage_digest:
        raise ValueError("phase cache receipt has a different continuation stream lineage")

    recorded_digests: dict[str, str] = {}
    for item in receipt.get("cache_manifests", []):
        if not isinstance(item, dict):
            continue
        cache_path = Path(str(item.get("path", ""))).expanduser().resolve()
        digest = str(item.get("sha256", ""))
        if len(digest) == 64:
            recorded_digests[str(cache_path)] = digest
    dataset_cache = Path(template.dataset_cache_dir).expanduser().resolve()
    validation_cache = Path(template.validation_cache_dir).expanduser().resolve()
    try:
        dataset_digest = recorded_digests[str(dataset_cache)]
        validation_digest = recorded_digests[str(validation_cache)]
    except KeyError as exc:
        raise ValueError("phase cache receipt does not cover every declared resume cache") from exc
    for cache_path, expected in (
        (dataset_cache, dataset_digest),
        (validation_cache, validation_digest),
    ):
        actual = str(_cache_manifest(cache_path)["sha256"])
        if actual != expected:
            raise RuntimeError(
                "phase cache changed after its reservation receipt: " f"{actual}!={expected}"
            )

    payload = template.to_dict()
    payload["require_cache_hit"] = True
    payload["expected_dataset_cache_manifest_sha256"] = dataset_digest
    payload["expected_validation_cache_manifest_sha256"] = validation_digest
    sealed = ContinuationStreamSpec.from_dict(payload)
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(sealed.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
    return {
        "schema_version": 1,
        "kind": "continuation_resume_stream_spec",
        "template": str(Path(template_path).expanduser().resolve()),
        "stream_receipt": str(receipt_resolved),
        "output": str(destination),
        "stream_spec_sha256": sealed.digest,
        "stream_lineage_sha256": sealed.lineage_digest,
        "dataset_cache_manifest_sha256": dataset_digest,
        "validation_cache_manifest_sha256": validation_digest,
    }


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    contract = subparsers.add_parser("validate-contract")
    contract.add_argument("--contract", required=True)
    handoff = subparsers.add_parser("validate-handoff")
    handoff.add_argument("--receipt", required=True)
    handoff.add_argument("--expected-final-step", required=True, type=int)
    handoff.add_argument("--global-batch-size", required=True, type=int)
    handoff.add_argument("--expected-stream-spec", default="")
    resume_spec = subparsers.add_parser("materialize-resume-spec")
    resume_spec.add_argument("--template", required=True)
    resume_spec.add_argument("--stream-receipt", required=True)
    resume_spec.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "validate-contract":
        payload = validate_continuation_contract(args.contract)
    elif args.command == "validate-handoff":
        payload = validate_handoff_receipt(
            args.receipt,
            expected_final_step=args.expected_final_step,
            global_batch_size=args.global_batch_size,
            expected_stream_lineage_sha256=(
                load_continuation_stream_spec(args.expected_stream_spec).lineage_digest
                if args.expected_stream_spec
                else None
            ),
            expected_continuation_contract_sha256=(
                load_continuation_stream_spec(args.expected_stream_spec).continuation_contract_sha256
                if args.expected_stream_spec
                else None
            ),
        )
    else:
        payload = materialize_resume_stream_spec(
            template_path=args.template,
            stream_receipt_path=args.stream_receipt,
            output_path=args.output,
        )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
