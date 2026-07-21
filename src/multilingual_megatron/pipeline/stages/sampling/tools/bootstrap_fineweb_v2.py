#!/usr/bin/env python3
"""Build a bounded, auditable FineWeb A/B-v2 bootstrap release.

The bootstrap is deliberately smaller than the final corpus release.  It gives
the study a deterministic source sample for tokenizer calibration, byte/token
estimation, validation reservation, and rehydration audits before expensive
sampling jobs are launched.

Production mode lists Parquet files from immutable Hugging Face revisions.
``--input-path`` provides an equivalent local-fixture mode for tests and offline
audits.  In both modes DataTrove's :class:`ParquetReader` performs the reads.

Train JSONL stores one row per original source document and declares the exact
FineWeb2 rehydration multiplier in its lineage.  The corpus finalizer emits all
declared replicas atomically.  This avoids duplicating a production-scale pool
before exact tokenizer-aware quota selection while retaining the released
``up_to_10_reps`` semantics.

``validation_reserve.jsonl`` is an oversized deterministic candidate pool,
not the final panel.  It is withheld from tokenizer training.  Once the final
tokenizer exists, the corpus finalizer selects the exact ATLAS 20%-token target
from this pool and returns every unused candidate to the model-training
selection pool with its
preserved FineWeb2 multiplier.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from multilingual_megatron.pipeline.stages.sampling.fineweb_v2_policy import (
    assign_validation_reserve,
    canonical_json_sha256,
    rehydration_multiplier,
    sha256_file,
    stable_document_id,
    verify_plan_hash,
)
from multilingual_megatron.pipeline.tokenizer_sentence_contract import (
    ACQUISITION_PLAN_TOOL_ID,
    SENTENCE_SLOT_COUNTER_ID,
    sentence_slot_gate_contract,
    split_sentence_like,
    tokenizer_acquisition_target_contract,
    verify_acquisition_plan,
)


SCHEMA_VERSION = 1
TOOL_ID = "fineweb_ab_v2_bootstrap_v1"
IMMUTABLE_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
OUTPUT_NAMES = ("train.jsonl", "validation_reserve.jsonl", "calibration.jsonl")
_HF_REPO_FILES_CACHE: dict[tuple[str, str], tuple[str, ...]] = {}
_HF_FILE_SHA256_CACHE: dict[tuple[str, str, str], str] = {}


def _fineweb_parquet_adapter(
    reader: Any,
    data: dict[str, Any],
    path: str,
    row: int,
) -> dict[str, Any]:
    """Keep the Parquet shard path separate from FineWeb's WARC ``file_path``."""

    payload = dict(data)
    text = payload.pop(reader.text_key, "")
    source_id = payload.pop(reader.id_key, f"{path}/{row}")
    nested_metadata = payload.pop("metadata", {})
    if isinstance(nested_metadata, str):
        try:
            nested_metadata = json.loads(nested_metadata)
        except json.JSONDecodeError:
            nested_metadata = {"metadata": nested_metadata}
    if not isinstance(nested_metadata, dict):
        nested_metadata = {"metadata": nested_metadata}
    metadata = nested_metadata | payload
    if "file_path" in metadata:
        metadata["fineweb_warc_file_path"] = metadata.pop("file_path")
    metadata["source_parquet_path"] = str(path)
    return {
        "text": text,
        "id": str(source_id),
        "media": [],
        "metadata": metadata,
    }


@dataclass(frozen=True, slots=True)
class BootstrapSettings:
    seed: int = 42
    # Candidate reserve only. The exact final validation target remains 0.20
    # of unique final-token inventory and is selected after tokenizer training.
    validation_fraction: float = 0.30
    target_unique_documents: int = 10_000
    target_utf8_bytes: int = 64 * 1024 * 1024
    calibration_documents: int = 1_000

    def validate(self) -> None:
        if not 0.0 < float(self.validation_fraction) < 1.0:
            raise ValueError("validation_fraction must be strictly between zero and one")
        if int(self.target_unique_documents) <= 0:
            raise ValueError("target_unique_documents must be positive")
        if int(self.target_utf8_bytes) <= 0:
            raise ValueError("target_utf8_bytes must be positive")
        if int(self.calibration_documents) <= 0:
            raise ValueError("calibration_documents must be positive")


@dataclass(frozen=True, slots=True)
class SourceIdentity:
    dataset: str
    revision: str
    subset: str
    is_english: bool

    @property
    def hf_root(self) -> str:
        return f"hf://datasets/{self.dataset}@{self.revision}"


@dataclass(frozen=True, slots=True)
class SourceAvailability:
    documents: int
    utf8_bytes: int
    inventory_path: str
    inventory_sha256: str


def _load_source_availability(
    *,
    language: str,
    source: SourceIdentity,
    source_lock: Mapping[str, Any],
    rehydration_weights_path: Path,
    source_inventory_path: Path | None,
) -> SourceAvailability | None:
    if source.is_english:
        return None
    inventory_path = (
        source_inventory_path.resolve()
        if source_inventory_path is not None
        else rehydration_weights_path.parent / "fineweb2-language-distribution.csv"
    )
    if not inventory_path.is_file():
        raise FileNotFoundError(
            f"Materialized pinned FineWeb2 inventory is required: {inventory_path}"
        )
    expected_hash = str(
        source_lock.get("non_english_corpus", {})
        .get("language_inventory", {})
        .get("sha256", "")
    )
    observed_hash = sha256_file(inventory_path)
    if expected_hash and observed_hash != expected_hash:
        raise ValueError("Materialized FineWeb2 inventory does not match the source lock")

    matching: list[dict[str, str]] = []
    with inventory_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("subset") == language and row.get("split") == "train":
                matching.append(row)
    if len(matching) != 1:
        raise ValueError(
            f"Pinned FineWeb2 inventory must contain exactly one train row for {language}"
        )
    try:
        documents = int(matching[0]["documents"])
        utf8_bytes = int(matching[0]["utf8_bytes"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Pinned inventory row is invalid for {language}") from exc
    if documents <= 0 or utf8_bytes <= 0:
        raise ValueError(f"Pinned inventory availability must be positive for {language}")
    return SourceAvailability(
        documents=documents,
        utf8_bytes=utf8_bytes,
        inventory_path=str(inventory_path),
        inventory_sha256=observed_hash,
    )


def _cap_settings_to_availability(
    requested: BootstrapSettings,
    availability: SourceAvailability | None,
) -> tuple[BootstrapSettings, dict[str, Any]]:
    if availability is None:
        return requested, {
            "inventory_limited": False,
            "requested_settings": asdict(requested),
            "effective_settings": asdict(requested),
        }
    estimated_train_documents = max(
        1,
        math.floor(availability.documents * (1.0 - requested.validation_fraction)),
    )
    effective = BootstrapSettings(
        seed=requested.seed,
        validation_fraction=requested.validation_fraction,
        target_unique_documents=min(
            requested.target_unique_documents,
            availability.documents,
        ),
        target_utf8_bytes=min(requested.target_utf8_bytes, availability.utf8_bytes),
        # Keep the requested calibration ceiling. If the whole pinned source is
        # smaller, acquisition emits every deterministic train document and the
        # post-read requirement becomes min(requested, actual train documents).
        calibration_documents=requested.calibration_documents,
    )
    return effective, {
        "inventory_limited": effective != requested,
        "requested_settings": asdict(requested),
        "effective_settings": asdict(effective),
        "pinned_available_documents": availability.documents,
        "pinned_available_utf8_bytes": availability.utf8_bytes,
        "estimated_available_train_documents_after_reserve": estimated_train_documents,
        "inventory_path": availability.inventory_path,
        "inventory_sha256": availability.inventory_sha256,
    }


def _derive_production_settings(
    *,
    base: BootstrapSettings,
    language: str,
    sampling_plan: Mapping[str, Any],
    safety_margin: float,
) -> tuple[BootstrapSettings, dict[str, Any]]:
    if float(safety_margin) < 1.0:
        raise ValueError("production_safety_margin must be at least one")
    physical_pool = sampling_plan.get("physical_pool")
    if not isinstance(physical_pool, dict) or language not in physical_pool:
        raise ValueError(f"Sampling plan has no physical_pool entry for {language}")
    physical = physical_pool[language]
    if not isinstance(physical, dict):
        raise ValueError(f"Sampling plan physical_pool.{language} must be an object")
    calibration = physical.get("calibration")
    if not isinstance(calibration, dict):
        raise ValueError(
            f"Sampling plan physical_pool.{language} lacks its tokenizer calibration"
        )
    physical_tokens = int(physical.get("physical_target_tokens", 0))
    planned_documents = int(physical.get("planned_source_documents", 0))
    calibration_bytes = int(calibration.get("calibration_utf8_bytes", 0))
    calibration_unique_tokens = int(calibration.get("calibration_tokens", 0))
    calibration_documents = int(calibration.get("calibration_documents", 0))
    calibration_rehydrated_tokens = int(
        calibration.get("calibration_rehydrated_tokens", 0)
    )
    target_validation_fraction = float(
        calibration.get("validation_fraction", base.validation_fraction)
    )
    estimated_unique_tokens = int(physical.get("estimated_unique_tokens", 0))
    estimated_validation_tokens = int(
        physical.get("estimated_validation_unique_tokens", 0)
    )
    estimated_train_unique_tokens = int(
        physical.get("estimated_train_unique_tokens", 0)
    )
    estimated_train_fraction = float(physical.get("estimated_train_fraction", 0.0))
    validation_cap_tokens = int(sampling_plan.get("validation_cap_tokens", 0))
    if (
        physical_tokens <= 0
        or planned_documents <= 0
        or calibration_bytes <= 0
        or calibration_unique_tokens <= 0
        or calibration_documents <= 0
        or calibration_rehydrated_tokens <= 0
        or estimated_unique_tokens <= 0
        or estimated_validation_tokens <= 0
        or estimated_train_unique_tokens <= 0
        or validation_cap_tokens <= 0
        or estimated_validation_tokens
        != min(
            validation_cap_tokens,
            max(
                1,
                math.floor(
                    estimated_unique_tokens * target_validation_fraction
                ),
            ),
        )
        or estimated_validation_tokens + estimated_train_unique_tokens
        != estimated_unique_tokens
        or not 0.0 < target_validation_fraction < base.validation_fraction < 1.0
        or not 0.0 < estimated_train_fraction < 1.0
        or not math.isclose(
            estimated_train_fraction,
            estimated_train_unique_tokens / float(estimated_unique_tokens),
            rel_tol=1e-15,
            abs_tol=0.0,
        )
    ):
        raise ValueError(f"Sampling plan has invalid production targets for {language}")

    # The plan's physical target applies to the train side after rehydration.
    # Acquisition happens before final validation selection, so compensate for
    # the cap-aware estimated train fraction as well as estimation error. This
    # equals 0.80 below the validation-cap threshold and rises above 0.80 once
    # the fixed 20M-token cap applies.
    train_survival = estimated_train_fraction
    derived_documents = math.ceil(
        planned_documents * float(safety_margin) / train_survival
    )
    derived_bytes = math.ceil(
        physical_tokens
        * calibration_bytes
        / calibration_rehydrated_tokens
        * float(safety_margin)
        / train_survival
    )
    # The ATLAS validation rule needs either a complete source scan or proof
    # that U_l >= cap/fraction, at which point the exact target is the cap.
    # Acquire enough unique (pre-rehydration) source mass to establish that
    # lower bound after tokenization.  A later exact audit still fails closed
    # and requests a larger immutable rebuild if the calibration estimate was
    # optimistic.
    validation_proof_unique_tokens = math.ceil(
        validation_cap_tokens / target_validation_fraction
    )
    validation_proof_documents = math.ceil(
        validation_proof_unique_tokens
        * calibration_documents
        / calibration_unique_tokens
        * float(safety_margin)
    )
    validation_proof_bytes = math.ceil(
        validation_proof_unique_tokens
        * calibration_bytes
        / calibration_unique_tokens
        * float(safety_margin)
    )
    settings = BootstrapSettings(
        seed=base.seed,
        validation_fraction=base.validation_fraction,
        target_unique_documents=max(
            base.target_unique_documents,
            derived_documents,
            validation_proof_documents,
        ),
        target_utf8_bytes=max(
            base.target_utf8_bytes,
            derived_bytes,
            validation_proof_bytes,
        ),
        calibration_documents=base.calibration_documents,
    )
    derivation = {
        "sampling_plan_sha256": sampling_plan["plan_sha256"],
        "physical_target_tokens": physical_tokens,
        "planned_source_documents": planned_documents,
        "calibration_rehydrated_tokens": calibration_rehydrated_tokens,
        "calibration_utf8_bytes": calibration_bytes,
        "validation_candidate_fraction": float(base.validation_fraction),
        "validation_target_fraction": target_validation_fraction,
        "estimated_validation_target_tokens": estimated_validation_tokens,
        "estimated_train_survival_fraction": train_survival,
        "safety_margin": float(safety_margin),
        "derived_target_unique_documents": derived_documents,
        "derived_target_utf8_bytes": derived_bytes,
        "validation_exactness_gate": {
            "rule": "complete_source_scan_or_observed_U_at_least_cap_over_fraction",
            "validation_cap_tokens": validation_cap_tokens,
            "validation_fraction": target_validation_fraction,
            "required_observed_unique_tokens": validation_proof_unique_tokens,
            "derived_target_unique_documents": validation_proof_documents,
            "derived_target_utf8_bytes": validation_proof_bytes,
        },
        "effective_settings": asdict(settings),
    }
    return settings, derivation


def _load_tokenizer_acquisition_plan(path: Path) -> dict[str, Any]:
    payload = _load_object(path.resolve())
    expected = payload.get("plan_sha256")
    candidate = dict(payload)
    candidate.pop("plan_sha256", None)
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("tool_id") != ACQUISITION_PLAN_TOOL_ID
        or payload.get("status") != "complete"
        or not isinstance(expected, str)
        or expected != canonical_json_sha256(candidate)
        or not isinstance(payload.get("languages"), dict)
        or not verify_acquisition_plan(payload)
    ):
        raise ValueError("Tokenizer sentence acquisition plan hash/schema is invalid")
    return payload


def _derive_tokenizer_acquisition_settings(
    *,
    base: BootstrapSettings,
    language: str,
    acquisition_plan: Mapping[str, Any],
    acquisition_plan_path: Path,
) -> tuple[BootstrapSettings, dict[str, Any]]:
    if acquisition_plan.get("seed") != base.seed:
        raise ValueError(
            "Tokenizer acquisition plan seed differs from the bootstrap data seed"
        )
    plan_file_sha256 = sha256_file(acquisition_plan_path.resolve())
    try:
        marker = tokenizer_acquisition_target_contract(
            plan=acquisition_plan,
            plan_file_sha256=plan_file_sha256,
            language=language,
        )
        target_documents = int(marker["target_unique_source_documents"])
        target_bytes = int(marker["target_utf8_bytes"])
        required_slots = int(marker["required_rehydrated_sentence_slots"])
        safety_margin = float(marker["safety_margin"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Tokenizer acquisition target is invalid for {language}") from exc
    if (
        target_documents <= 0
        or target_bytes <= 0
        or required_slots <= 0
        or safety_margin < 1.0
    ):
        raise ValueError(f"Tokenizer acquisition target is invalid for {language}")
    settings = BootstrapSettings(
        seed=base.seed,
        validation_fraction=base.validation_fraction,
        target_unique_documents=max(base.target_unique_documents, target_documents),
        target_utf8_bytes=max(base.target_utf8_bytes, target_bytes),
        calibration_documents=base.calibration_documents,
    )
    return settings, marker


def _tokenizer_sentence_slot_gate(
    target: Mapping[str, Any] | None,
) -> tuple[int, int, dict[str, Any]] | None:
    """Validate and expose the frozen exact train-slot acquisition gate."""

    if target is None:
        return None
    gate = target.get("sentence_slot_gate")
    if not isinstance(gate, dict):
        raise ValueError("Tokenizer acquisition target lacks its sentence-slot gate")
    splitter = gate.get("splitter")
    raw_max_chars = splitter.get("max_sentence_chars") if isinstance(splitter, dict) else None
    if (
        not isinstance(raw_max_chars, int)
        or isinstance(raw_max_chars, bool)
        or raw_max_chars <= 0
    ):
        raise ValueError("Tokenizer acquisition sentence splitter is invalid")
    expected_gate = sentence_slot_gate_contract(max_chars=raw_max_chars)
    if gate != expected_gate or gate.get("counter_id") != SENTENCE_SLOT_COUNTER_ID:
        raise ValueError("Tokenizer acquisition sentence-slot contract drifted")
    required_slots = target.get("required_rehydrated_sentence_slots")
    if (
        not isinstance(required_slots, int)
        or isinstance(required_slots, bool)
        or required_slots <= 0
    ):
        raise ValueError("Tokenizer acquisition sentence-slot quota is invalid")
    return int(required_slots), int(raw_max_chars), expected_gate


def _validate_tokenizer_plan_language_map(
    *, acquisition_plan: Mapping[str, Any], language_map_path: Path
) -> None:
    languages = _load_languages(language_map_path.resolve())
    raw_inputs = acquisition_plan.get("inputs")
    raw_map = raw_inputs.get("language_map") if isinstance(raw_inputs, dict) else None
    if (
        acquisition_plan.get("ordered_languages") != list(languages)
        or not isinstance(raw_map, dict)
        or raw_map.get("sha256") != sha256_file(language_map_path.resolve())
    ):
        raise ValueError(
            "Tokenizer acquisition plan language map differs from the bootstrap map"
        )


def _load_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _write_or_verify_frozen_json(path: Path, payload: Mapping[str, Any]) -> None:
    if path.exists():
        if _load_object(path) != dict(payload):
            raise RuntimeError(f"Refusing to replace a different frozen artifact: {path}")
        return
    _atomic_write_json(path, payload)


def _manifest_hash(payload: Mapping[str, Any]) -> str:
    return canonical_json_sha256(
        {key: value for key, value in payload.items() if key != "manifest_sha256"}
    )


def _load_languages(language_map_path: Path) -> tuple[str, ...]:
    payload = _load_object(language_map_path)
    if int(payload.get("schema_version", 0)) < 2:
        raise ValueError(f"Language map is not a versioned v2 map: {language_map_path}")
    languages: list[str] = []
    for key in sorted((key for key in payload if str(key).isdigit()), key=int):
        group = payload[key]
        if not isinstance(group, dict) or not isinstance(group.get("languages"), list):
            raise ValueError(f"Invalid language group {key!r}: {language_map_path}")
        for language in group["languages"]:
            language = str(language)
            if language not in languages:
                languages.append(language)
    if not languages:
        raise ValueError(f"Language map has no languages: {language_map_path}")
    return tuple(languages)


def _load_language_selection(
    *,
    language_map_path: Path,
    language_selection_map_path: Path | None,
) -> tuple[str, ...]:
    """Resolve an optional execution subset without changing corpus identity."""

    identity_languages = _load_languages(language_map_path)
    if language_selection_map_path is None:
        return identity_languages
    selected_languages = _load_languages(language_selection_map_path)
    missing = sorted(set(selected_languages) - set(identity_languages))
    if missing:
        raise ValueError(
            "Language selection map is not a subset of the identity language map: "
            + ", ".join(missing)
        )
    return selected_languages


def _source_identity(source_lock: Mapping[str, Any], language: str) -> SourceIdentity:
    is_english = language == "eng_Latn"
    source_key = "english_corpus" if is_english else "non_english_corpus"
    source = source_lock.get(source_key)
    if not isinstance(source, dict):
        raise ValueError(f"Source lock is missing {source_key}")
    dataset = str(source.get("dataset", ""))
    revision = str(source.get("dataset_revision", ""))
    if not dataset or not IMMUTABLE_REVISION_RE.fullmatch(revision):
        raise ValueError(f"{source_key} must pin a dataset and a 40-hex immutable revision")
    return SourceIdentity(
        dataset=dataset,
        revision=revision,
        subset=language,
        is_english=is_english,
    )


def _ordered_paths(paths: Sequence[str], *, seed: int, subset: str) -> list[tuple[str, str]]:
    keyed = [
        (
            hashlib.sha256(f"{int(seed)}\0{subset}\0{path}".encode("utf-8")).hexdigest(),
            str(path),
        )
        for path in paths
    ]
    return [(path, order_hash) for order_hash, path in sorted(keyed)]


def _list_hf_parquet_paths(source: SourceIdentity) -> list[str]:
    try:
        from huggingface_hub import list_repo_files
    except ImportError as exc:  # pragma: no cover - production dependency guard
        raise RuntimeError("huggingface_hub is required for production FineWeb access") from exc

    cache_key = (source.dataset, source.revision)
    if cache_key not in _HF_REPO_FILES_CACHE:
        _HF_REPO_FILES_CACHE[cache_key] = tuple(
            list_repo_files(
                source.dataset,
                revision=source.revision,
                repo_type="dataset",
            )
        )
    files = _HF_REPO_FILES_CACHE[cache_key]
    if source.is_english:
        candidates = [
            path for path in files if path.startswith("data/") and path.endswith(".parquet")
        ]
    else:
        prefix = f"data/{source.subset}/train/"
        candidates = [
            path for path in files if path.startswith(prefix) and path.endswith(".parquet")
        ]
    if not candidates:
        raise RuntimeError(
            f"No Parquet files found for {source.dataset}@{source.revision}:{source.subset}"
        )
    return candidates


def _hf_file_sha256(
    source: SourceIdentity,
    paths: Sequence[str],
) -> dict[str, str]:
    """Resolve the pinned LFS SHA-256 for every source Parquet shard."""

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - production dependency guard
        raise RuntimeError("huggingface_hub is required for production FineWeb access") from exc

    missing = [
        path
        for path in paths
        if (source.dataset, source.revision, path) not in _HF_FILE_SHA256_CACHE
    ]
    api = HfApi()
    for start in range(0, len(missing), 500):
        chunk = missing[start : start + 500]
        metadata = api.get_paths_info(
            source.dataset,
            chunk,
            revision=source.revision,
            repo_type="dataset",
        )
        by_path = {str(entry.path): entry for entry in metadata}
        for path in chunk:
            entry = by_path.get(path)
            lfs = getattr(entry, "lfs", None)
            digest = str(getattr(lfs, "sha256", ""))
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise RuntimeError(
                    f"Pinned source shard has no LFS SHA-256: "
                    f"{source.dataset}@{source.revision}:{path}"
                )
            _HF_FILE_SHA256_CACHE[(source.dataset, source.revision, path)] = digest
    return {
        path: _HF_FILE_SHA256_CACHE[(source.dataset, source.revision, path)]
        for path in paths
    }


def _resolve_local_parquets(
    input_path: Path,
    *,
    language: str,
    multiple_languages: bool,
) -> tuple[Path, list[str]]:
    rendered = Path(str(input_path).replace("{language}", language)).resolve()
    if rendered.is_file():
        if rendered.suffix != ".parquet":
            raise ValueError(f"Local input file must be Parquet: {rendered}")
        return rendered.parent, [rendered.name]
    if not rendered.is_dir():
        raise FileNotFoundError(f"Local input path does not exist: {rendered}")

    candidates = (
        rendered / "data" / language / "train",
        rendered / language / "train",
        rendered / language,
    )
    selected = next((candidate for candidate in candidates if candidate.is_dir()), None)
    if selected is None:
        if multiple_languages and "{language}" not in str(input_path):
            raise ValueError(
                "Multi-language local input must contain per-language directories or use "
                "a {language} path template"
            )
        selected = rendered
    files = sorted(path for path in selected.rglob("*.parquet") if path.is_file())
    if not files:
        raise RuntimeError(f"No local Parquet files found for {language}: {selected}")
    return selected, [path.relative_to(selected).as_posix() for path in files]


def _build_paths_manifest(
    *,
    source: SourceIdentity,
    seed: int,
    local_input_path: Path | None,
    multiple_languages: bool,
) -> tuple[dict[str, Any], str]:
    if local_input_path is None:
        data_folder = source.hf_root
        paths = _list_hf_parquet_paths(source)
        file_entries = [
            {
                "path": path,
                "order_sha256": order_hash,
            }
            for path, order_hash in _ordered_paths(paths, seed=seed, subset=source.subset)
        ]
        mode = "huggingface_pinned_revision"
    else:
        folder, paths = _resolve_local_parquets(
            local_input_path,
            language=source.subset,
            multiple_languages=multiple_languages,
        )
        data_folder = str(folder)
        file_entries = []
        for path, order_hash in _ordered_paths(paths, seed=seed, subset=source.subset):
            local_file = folder / path
            file_entries.append(
                {
                    "path": path,
                    "order_sha256": order_hash,
                    "content_sha256": sha256_file(local_file),
                    "bytes": local_file.stat().st_size,
                }
            )
        mode = "local_fixture"

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_id": TOOL_ID,
        "mode": mode,
        "dataset": source.dataset,
        "revision": source.revision,
        "subset": source.subset,
        "seed": int(seed),
        "data_folder": data_folder,
        "files": file_entries,
        "ordered_paths_sha256": canonical_json_sha256([entry["path"] for entry in file_entries]),
    }
    manifest["manifest_sha256"] = _manifest_hash(manifest)
    return manifest, data_folder


def _prepare_paths_cache(
    *,
    language_dir: Path,
    source: SourceIdentity,
    seed: int,
    local_input_path: Path | None,
    multiple_languages: bool,
) -> tuple[dict[str, Any], str, Path]:
    manifest_path = language_dir / "paths_manifest.json"
    paths_path = language_dir / "paths.txt"

    # An immutable HF revision makes a valid cached listing safe to reuse.  A
    # local fixture is re-hashed every time so changing test/source bytes cannot
    # silently reuse prior output.
    manifest: dict[str, Any] | None = None
    if local_input_path is None and manifest_path.exists():
        cached = _load_object(manifest_path)
        identity_matches = (
            cached.get("dataset") == source.dataset
            and cached.get("revision") == source.revision
            and cached.get("subset") == source.subset
            and int(cached.get("seed", -1)) == int(seed)
            and cached.get("mode") == "huggingface_pinned_revision"
            and cached.get("manifest_sha256") == _manifest_hash(cached)
        )
        if identity_matches and isinstance(cached.get("files"), list) and cached["files"]:
            manifest = cached

    if manifest is None:
        manifest, data_folder = _build_paths_manifest(
            source=source,
            seed=seed,
            local_input_path=local_input_path,
            multiple_languages=multiple_languages,
        )
        _atomic_write_json(manifest_path, manifest)
    else:
        data_folder = str(manifest["data_folder"])

    ordered_paths = [str(entry["path"]) for entry in manifest["files"]]
    _atomic_write_text(paths_path, "".join(f"{path}\n" for path in ordered_paths))
    return manifest, data_folder, paths_path


def _load_protected_paths_cache(
    *,
    language_dir: Path,
    source: SourceIdentity,
    seed: int,
    local_input_path: Path | None,
    multiple_languages: bool,
) -> tuple[dict[str, Any], str, Path]:
    """Load provenance without modifying any already-produced artifact."""

    manifest_path = language_dir / "paths_manifest.json"
    paths_path = language_dir / "paths.txt"
    if not manifest_path.is_file() or not paths_path.is_file():
        raise RuntimeError(
            f"Refusing to reuse {language_dir}: cached source paths do not match or are missing"
        )
    manifest = _load_object(manifest_path)
    expected_mode = (
        "local_fixture" if local_input_path is not None else "huggingface_pinned_revision"
    )
    identity_matches = (
        manifest.get("dataset") == source.dataset
        and manifest.get("revision") == source.revision
        and manifest.get("subset") == source.subset
        and int(manifest.get("seed", -1)) == int(seed)
        and manifest.get("mode") == expected_mode
        and manifest.get("manifest_sha256") == _manifest_hash(manifest)
        and isinstance(manifest.get("files"), list)
        and bool(manifest["files"])
    )
    if not identity_matches:
        raise RuntimeError(
            f"Refusing to reuse {language_dir}: cached source paths do not match the request"
        )

    if local_input_path is not None:
        fresh_manifest, _ = _build_paths_manifest(
            source=source,
            seed=seed,
            local_input_path=local_input_path,
            multiple_languages=multiple_languages,
        )
        if fresh_manifest != manifest:
            raise RuntimeError(
                f"Refusing to reuse {language_dir}: local source hashes do not match"
            )

    expected_paths = "".join(f"{entry['path']}\n" for entry in manifest["files"])
    if paths_path.read_text(encoding="utf-8") != expected_paths:
        raise RuntimeError(
            f"Refusing to reuse {language_dir}: cached source paths do not match their manifest"
        )
    return manifest, str(manifest["data_folder"]), paths_path


def _language_thresholds(
    weights: Mapping[str, Any],
    *,
    language: str,
    is_english: bool,
    rehydration_lock: Mapping[str, Any],
) -> tuple[dict[str, int], str]:
    """Resolve one audited rehydration policy without implicit fallbacks."""

    if is_english:
        return {"1": 1}, "english_fineweb_no_rehydration"
    thresholds = weights.get(language)
    overrides = rehydration_lock.get("identity_overrides")
    if not isinstance(overrides, dict):
        raise ValueError("Source lock rehydration identity_overrides must be an object")
    if isinstance(thresholds, dict):
        if language in overrides:
            raise ValueError(
                f"Identity override for {language} conflicts with pinned upstream weights"
            )
        return _validated_thresholds(thresholds), "pinned_upstream_weights"

    if (
        rehydration_lock.get("missing_weights_policy")
        != "fail_closed_except_explicit_identity_overrides"
    ):
        raise ValueError(
            f"Pinned rehydration weights have no entry for {language}; "
            "source lock does not permit an explicit identity override"
        )
    override = overrides.get(language)
    if not isinstance(override, dict):
        raise ValueError(f"Pinned rehydration weights have no entry for {language}")
    required_keys = {
        "thresholds",
        "upstream_weights_present",
        "upstream_distribution_present",
        "weights_generation_commit",
        "inventory_addition_commit",
        "reason",
    }
    if set(override) != required_keys:
        raise ValueError(
            f"Explicit identity override for {language} has invalid fields"
        )
    for commit_key in ("weights_generation_commit", "inventory_addition_commit"):
        if not isinstance(override[commit_key], str) or not IMMUTABLE_REVISION_RE.fullmatch(
            override[commit_key]
        ):
            raise ValueError(
                f"Explicit identity override for {language} has invalid {commit_key}"
            )
    reason = override.get("reason")
    if (
        override.get("upstream_weights_present") is not False
        or override.get("upstream_distribution_present") is not False
        or not isinstance(reason, str)
        or not reason.strip()
    ):
        raise ValueError(
            f"Explicit identity override for {language} lacks audited upstream status/reason"
        )
    normalized = _validated_thresholds(override.get("thresholds"))
    if normalized != {"1": 1}:
        raise ValueError(
            f"Explicit identity override for {language} must be exactly {{'1': 1}}"
        )
    return normalized, "source_lock_explicit_identity_override"


def _validated_thresholds(raw: Any) -> dict[str, int]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("rehydration thresholds must be a non-empty object")
    normalized: dict[str, int] = {}
    for raw_limit, raw_weight in raw.items():
        if (
            not isinstance(raw_limit, str)
            or re.fullmatch(r"[1-9][0-9]*", raw_limit) is None
            or isinstance(raw_weight, bool)
            or not isinstance(raw_weight, int)
        ):
            raise ValueError("rehydration thresholds must use canonical positive integer fields")
        limit = int(raw_limit)
        weight = int(raw_weight)
        if weight < 1 or weight > 10:
            raise ValueError("up_to_10_reps weights must be between one and ten")
        normalized[str(limit)] = weight
    # Force the piecewise policy validation before any Parquet read.
    rehydration_multiplier(1, normalized)
    return dict(sorted(normalized.items(), key=lambda row: int(row[0])))


def _cluster_size(metadata: Mapping[str, Any], *, is_english: bool, document_id: str) -> int:
    if is_english:
        return 1
    raw_value = metadata.get("minhash_cluster_size")
    if raw_value is None:
        raise ValueError(f"FineWeb2 document {document_id} has no minhash_cluster_size")
    try:
        cluster_size = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"FineWeb2 document {document_id} has invalid minhash_cluster_size={raw_value!r}"
        ) from exc
    if cluster_size < 1:
        raise ValueError(f"FineWeb2 document {document_id} has cluster size below one")
    return cluster_size


def _record(
    *,
    text: str,
    stable_id: str,
    original_id: str,
    url: str,
    source: SourceIdentity,
    source_file: str,
    source_file_sha256: str,
    split: str,
    artifact_role: str,
    rehydration_multiplier: int,
    train_rehydration_multiplier: int,
    cluster_size: int,
) -> dict[str, Any]:
    if int(train_rehydration_multiplier) < 1:
        raise ValueError("train_rehydration_multiplier must be positive")
    if split == "train" and int(rehydration_multiplier) != int(
        train_rehydration_multiplier
    ):
        raise ValueError(
            "train records must use their preserved train rehydration multiplier"
        )
    if split == "validation_reserve" and int(rehydration_multiplier) != 1:
        raise ValueError("validation candidates must not be rehydrated")
    return {
        "document_id": stable_id,
        "language": source.subset,
        "text": text,
        "artifact_role": artifact_role,
        "lineage": {
            "source_dataset": source.dataset,
            "source_revision": source.revision,
            "subset": source.subset,
            "source_id": original_id,
            "source_file": source_file,
            "source_file_sha256": source_file_sha256,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "url": url or None,
            "split": split,
            "rehydration_multiplier": int(rehydration_multiplier),
            # The validation file is a pre-tokenizer candidate reserve.  The
            # finalizer selects the exact 20%-token panel with the frozen
            # tokenizer, then returns every unused candidate to the
            # model-training selection pool.
            # Preserve the released FineWeb2 multiplier here so reclamation is
            # exact without exposing a validation candidate to tokenizer
            # training.
            "train_rehydration_multiplier": int(train_rehydration_multiplier),
            "minhash_cluster_size": int(cluster_size),
        },
    }


def _write_jsonl_record(handle: Any, payload: Mapping[str, Any]) -> None:
    handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    handle.write("\n")


def _recount_tokenizer_train_sentence_slots(
    *,
    path: Path,
    language: str,
    max_sentence_chars: int,
) -> dict[str, int]:
    """Independently recount exact train slots from a frozen bootstrap JSONL."""

    document_count = 0
    unique_sentence_count = 0
    rehydrated_sentence_slots = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            label = f"{language}:{path.name}:{line_number}"
            if not line.strip():
                raise RuntimeError(f"Cannot merge blank tokenizer train row: {label}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Cannot merge invalid tokenizer train JSON: {label}"
                ) from exc
            if not isinstance(row, dict):
                raise RuntimeError(f"Cannot merge non-object tokenizer train row: {label}")
            lineage = row.get("lineage")
            if (
                row.get("language") != language
                or row.get("artifact_role") != "train"
                or not isinstance(lineage, dict)
                or lineage.get("subset") != language
                or lineage.get("split") != "train"
            ):
                raise RuntimeError(f"Cannot merge non-train/language row: {label}")
            text = row.get("text")
            multiplier = lineage.get("rehydration_multiplier")
            if (
                not isinstance(text, str)
                or not text.strip()
                or not isinstance(multiplier, int)
                or isinstance(multiplier, bool)
                or multiplier < 1
            ):
                raise RuntimeError(f"Cannot merge invalid tokenizer train row: {label}")
            sentence_count = sum(
                1
                for _ in split_sentence_like(
                    text,
                    max_chars=max_sentence_chars,
                )
            )
            if sentence_count <= 0:
                raise RuntimeError(
                    f"Cannot merge train row with zero sentence slots: {label}"
                )
            document_count += 1
            unique_sentence_count += sentence_count
            rehydrated_sentence_slots += sentence_count * multiplier
    if document_count <= 0:
        raise RuntimeError(f"Cannot merge empty tokenizer train input: {path}")
    return {
        "train_documents": document_count,
        "unique_train_sentences": unique_sentence_count,
        "rehydrated_train_sentence_slots": rehydrated_sentence_slots,
    }


def _validate_reusable_output(
    *,
    language_dir: Path,
    expected_config_hash: str,
) -> dict[str, Any] | None:
    report_path = language_dir / "bootstrap_report.json"
    output_paths = [language_dir / name for name in OUTPUT_NAMES]
    outputs_exist = any(path.exists() for path in output_paths)
    if not report_path.exists():
        if outputs_exist:
            raise RuntimeError(
                f"Refusing partial/unverified existing bootstrap output in {language_dir}"
            )
        return None

    report = _load_object(report_path)
    if (
        report.get("status") != "complete"
        or report.get("run_config_sha256") != expected_config_hash
    ):
        raise RuntimeError(
            f"Refusing to reuse {language_dir}: report/config/source hashes do not match"
        )
    run_config = report.get("run_config")
    if (
        not isinstance(run_config, dict)
        or canonical_json_sha256(run_config) != expected_config_hash
    ):
        raise RuntimeError(f"Refusing to reuse {language_dir}: run_config payload is corrupt")
    report_payload_hash = report.get("report_payload_sha256")
    report_without_hash = {
        key: value for key, value in report.items() if key != "report_payload_sha256"
    }
    if report_payload_hash != canonical_json_sha256(report_without_hash):
        raise RuntimeError(f"Refusing to reuse {language_dir}: report payload hash is corrupt")
    outputs = report.get("outputs")
    if not isinstance(outputs, dict):
        raise RuntimeError(f"Refusing to reuse {language_dir}: output lineage is missing")
    for name in OUTPUT_NAMES:
        entry = outputs.get(name)
        path = language_dir / name
        if not isinstance(entry, dict) or not path.is_file():
            raise RuntimeError(f"Refusing to reuse {language_dir}: {name} is missing")
        if (
            entry.get("sha256") != sha256_file(path)
            or int(entry.get("bytes", -1)) != path.stat().st_size
        ):
            raise RuntimeError(f"Refusing to reuse {language_dir}: {name} hash/size changed")
    return report


def _validate_incremental_predecessor(
    *,
    predecessor_dir: Path,
    current_run_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify a frozen predecessor before a larger deterministic rebuild."""

    report_path = predecessor_dir / "bootstrap_report.json"
    if not report_path.is_file():
        raise RuntimeError(f"Incremental predecessor has no report: {predecessor_dir}")
    report = _load_object(report_path)
    if report.get("status") != "complete":
        raise RuntimeError(f"Incremental predecessor is not complete: {predecessor_dir}")
    report_without_hash = {
        key: value for key, value in report.items() if key != "report_payload_sha256"
    }
    if report.get("report_payload_sha256") != canonical_json_sha256(report_without_hash):
        raise RuntimeError(f"Incremental predecessor report hash is corrupt: {predecessor_dir}")
    prior_config = report.get("run_config")
    if not isinstance(prior_config, dict):
        raise RuntimeError(f"Incremental predecessor lacks run_config: {predecessor_dir}")
    if report.get("run_config_sha256") != canonical_json_sha256(prior_config):
        raise RuntimeError(f"Incremental predecessor run_config is corrupt: {predecessor_dir}")

    immutable_keys = (
        "tool_id",
        "language",
        "source",
        "source_lock_sha256",
        "rehydration_weights_sha256",
        "language_map_sha256",
        "source_inventory_sha256",
        "paths_manifest_sha256",
    )
    drift = [
        key for key in immutable_keys if prior_config.get(key) != current_run_config.get(key)
    ]
    prior_settings = prior_config.get("settings")
    current_settings = current_run_config.get("settings")
    if not isinstance(prior_settings, dict) or not isinstance(current_settings, dict):
        drift.append("settings")
    else:
        for key in ("seed", "validation_fraction", "calibration_documents"):
            if prior_settings.get(key) != current_settings.get(key):
                drift.append(f"settings.{key}")
        for key in ("target_unique_documents", "target_utf8_bytes"):
            if int(current_settings.get(key, 0)) < int(prior_settings.get(key, 0)):
                drift.append(f"settings.{key}_decreased")
    if drift:
        raise RuntimeError(
            f"Incremental predecessor is incompatible with the new release: {sorted(set(drift))}"
        )

    outputs = report.get("outputs")
    if not isinstance(outputs, dict):
        raise RuntimeError(f"Incremental predecessor lacks output hashes: {predecessor_dir}")
    for name in OUTPUT_NAMES:
        entry = outputs.get(name)
        path = predecessor_dir / name
        if (
            not isinstance(entry, dict)
            or not path.is_file()
            or entry.get("sha256") != sha256_file(path)
            or int(entry.get("bytes", -1)) != path.stat().st_size
        ):
            raise RuntimeError(
                f"Incremental predecessor output changed or is missing: {path}"
            )
    return report


def bootstrap_language(
    *,
    language: str,
    source_lock_path: Path,
    rehydration_weights_path: Path,
    language_map_path: Path,
    output_root: Path,
    settings: BootstrapSettings,
    local_input_path: Path | None = None,
    source_inventory_path: Path | None = None,
    multiple_languages: bool = False,
    production_target: Mapping[str, Any] | None = None,
    tokenizer_sentence_acquisition_target: Mapping[str, Any] | None = None,
    incremental_from_root: Path | None = None,
    language_selection_map_path: Path | None = None,
) -> dict[str, Any]:
    """Create or hash-verify one language bootstrap."""

    requested_settings = settings
    requested_settings.validate()
    source_lock_path = source_lock_path.resolve()
    rehydration_weights_path = rehydration_weights_path.resolve()
    language_map_path = language_map_path.resolve()
    resolved_selection_map = (
        language_selection_map_path.resolve()
        if language_selection_map_path is not None
        else None
    )
    output_root = output_root.resolve()

    languages = _load_language_selection(
        language_map_path=language_map_path,
        language_selection_map_path=resolved_selection_map,
    )
    if language not in languages:
        raise ValueError(f"Language {language!r} is not present in {language_map_path}")
    source_lock = _load_object(source_lock_path)
    weights = _load_object(rehydration_weights_path)
    source = _source_identity(source_lock, language)
    if local_input_path is None:
        expected_dataset = (
            "HuggingFaceFW/fineweb" if source.is_english else "HuggingFaceFW/fineweb-2"
        )
        if source.dataset != expected_dataset:
            raise ValueError(
                f"Production {language} source must be the pinned {expected_dataset} dataset"
            )

    rehydration_lock = source_lock.get("non_english_corpus", {}).get("rehydration", {})
    if (
        not isinstance(rehydration_lock, dict)
        or rehydration_lock.get("enabled") is not True
        or rehydration_lock.get("weights_policy") != "up_to_10_reps"
        or rehydration_lock.get("missing_weights_policy")
        != "fail_closed_except_explicit_identity_overrides"
        or not isinstance(rehydration_lock.get("identity_overrides"), dict)
    ):
        raise ValueError(
            "Source lock must enable the fail-closed FineWeb2 up_to_10_reps policy"
        )
    expected_weights_hash = str(rehydration_lock.get("weights_sha256", ""))
    observed_weights_hash = sha256_file(rehydration_weights_path)
    if observed_weights_hash != expected_weights_hash:
        raise ValueError(
            "Materialized FineWeb2 rehydration weights do not match the pinned source lock"
        )
    thresholds, rehydration_policy_source = _language_thresholds(
        weights,
        language=language,
        is_english=source.is_english,
        rehydration_lock=rehydration_lock,
    )
    availability = _load_source_availability(
        language=language,
        source=source,
        source_lock=source_lock,
        rehydration_weights_path=rehydration_weights_path,
        source_inventory_path=source_inventory_path,
    )
    settings, availability_policy = _cap_settings_to_availability(
        requested_settings,
        availability,
    )
    # A corrected production plan may lower one proxy target while raising or
    # preserving the exact token requirement.  Incremental recovery must never
    # discard already acquired documents or bytes, so retain the predecessor's
    # larger effective bounds before rebuilding into the new immutable root.
    if incremental_from_root is not None:
        predecessor_report_path = (
            incremental_from_root.resolve() / language / "bootstrap_report.json"
        )
        predecessor_report = _load_object(predecessor_report_path)
        predecessor_config = predecessor_report.get("run_config")
        predecessor_settings = (
            predecessor_config.get("settings")
            if isinstance(predecessor_config, dict)
            else None
        )
        if not isinstance(predecessor_settings, dict):
            raise ValueError(
                f"incremental predecessor lacks settings: {predecessor_report_path}"
            )
        settings = BootstrapSettings(
            seed=settings.seed,
            validation_fraction=settings.validation_fraction,
            target_unique_documents=max(
                settings.target_unique_documents,
                int(predecessor_settings.get("target_unique_documents", 0)),
            ),
            target_utf8_bytes=max(
                settings.target_utf8_bytes,
                int(predecessor_settings.get("target_utf8_bytes", 0)),
            ),
            calibration_documents=settings.calibration_documents,
        )
    settings.validate()
    tokenizer_slot_gate = _tokenizer_sentence_slot_gate(
        tokenizer_sentence_acquisition_target
    )
    resolved_inventory_path = (
        source_inventory_path.resolve()
        if source_inventory_path is not None
        else rehydration_weights_path.parent / "fineweb2-language-distribution.csv"
    )
    source_inventory_sha256 = (
        sha256_file(resolved_inventory_path) if resolved_inventory_path.is_file() else None
    )

    language_dir = output_root / language
    language_dir.mkdir(parents=True, exist_ok=True)
    resolved_local_input = local_input_path.resolve() if local_input_path is not None else None
    has_protected_artifacts = (language_dir / "bootstrap_report.json").exists() or any(
        (language_dir / name).exists() for name in OUTPUT_NAMES
    )
    if has_protected_artifacts:
        paths_manifest, data_folder, paths_file = _load_protected_paths_cache(
            language_dir=language_dir,
            source=source,
            seed=settings.seed,
            local_input_path=resolved_local_input,
            multiple_languages=multiple_languages,
        )
    else:
        paths_manifest, data_folder, paths_file = _prepare_paths_cache(
            language_dir=language_dir,
            source=source,
            seed=settings.seed,
            local_input_path=resolved_local_input,
            multiple_languages=multiple_languages,
        )

    settings_payload = asdict(settings)
    settings_payload["validation_candidate_fraction"] = float(
        settings.validation_fraction
    )
    run_config: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_id": TOOL_ID,
        "language": language,
        "source": asdict(source),
        "source_lock_sha256": sha256_file(source_lock_path),
        "rehydration_weights_sha256": observed_weights_hash,
        "rehydration_policy_source": rehydration_policy_source,
        "rehydration_thresholds_sha256": canonical_json_sha256(thresholds),
        "language_map_sha256": sha256_file(language_map_path),
        **(
            {"language_selection_map_sha256": sha256_file(resolved_selection_map)}
            if resolved_selection_map is not None
            else {}
        ),
        "source_inventory_sha256": source_inventory_sha256,
        "paths_manifest_sha256": str(paths_manifest["manifest_sha256"]),
        "settings": settings_payload,
        "validation_candidate_contract": {
            "membership_namespace": "validation-reserve-v1",
            "excluded_from_tokenizer_training": True,
            "unused_candidates_return_to_model_training_selection_pool": True,
            "preserved_train_rehydration_multiplier": True,
        },
        "availability_policy": availability_policy,
    }
    if production_target is not None:
        run_config["production_target"] = dict(production_target)
    if tokenizer_sentence_acquisition_target is not None:
        run_config["tokenizer_sentence_acquisition_target"] = dict(
            tokenizer_sentence_acquisition_target
        )
    if incremental_from_root is not None:
        predecessor_root = incremental_from_root.resolve()
        if predecessor_root == output_root:
            raise ValueError("incremental_from_root must differ from the new output root")
        predecessor = _validate_incremental_predecessor(
            predecessor_dir=predecessor_root / language,
            current_run_config=run_config,
        )
        run_config["incremental_extension"] = {
            "predecessor_root": str(predecessor_root),
            "predecessor_report_payload_sha256": predecessor["report_payload_sha256"],
            "mode": "verified_full_deterministic_rebuild",
            "reason": (
                "completed hash-addressed outputs are immutable; larger targets rebuild "
                "into a new root instead of appending in place"
            ),
        }
    run_config_hash = canonical_json_sha256(run_config)
    reusable = _validate_reusable_output(
        language_dir=language_dir,
        expected_config_hash=run_config_hash,
    )
    if reusable is not None:
        return reusable

    try:
        from datatrove.pipeline.readers import ParquetReader
    except ImportError as exc:  # pragma: no cover - production dependency guard
        raise RuntimeError("datatrove is required to read FineWeb Parquet inputs") from exc

    temporary_paths: dict[str, Path] = {}
    handles: dict[str, Any] = {}
    try:
        for name in OUTPUT_NAMES:
            fd, temporary_name = tempfile.mkstemp(prefix=f".{name}.", dir=language_dir)
            temporary_paths[name] = Path(temporary_name)
            handles[name] = os.fdopen(fd, "w", encoding="utf-8")

        reader = ParquetReader(
            data_folder,
            paths_file=str(paths_file),
            read_metadata=True,
            file_progress=False,
            doc_progress=False,
            shuffle_files=False,
            adapter=_fineweb_parquet_adapter,
        )
        source_file_hashes = {
            str(entry["path"]): str(entry["content_sha256"])
            for entry in paths_manifest["files"]
            if "content_sha256" in entry
        }
        pinned_source_files = {
            str(entry["path"]) for entry in paths_manifest["files"]
        }
        read_source_file_hashes: dict[str, str] = {}
        seen: set[str] = set()
        train_ids: set[str] = set()
        validation_ids: set[str] = set()
        calibration_ids: set[str] = set()
        replica_histogram: Counter[int] = Counter()
        validation_candidate_train_replica_histogram: Counter[int] = Counter()
        cluster_histogram: Counter[int] = Counter()
        duplicate_source_documents = 0
        source_utf8_bytes = 0
        logical_train_records = 0
        train_unique_sentence_count = 0
        train_rehydrated_sentence_slots = 0
        raw_source_documents_read = 0

        source_exhausted = True
        for document in reader.run(rank=0, world_size=1):
            raw_source_documents_read += 1
            text = str(document.text)
            original_id = str(document.id)
            metadata = document.metadata if isinstance(document.metadata, dict) else {}
            url = str(metadata.get("url", "") or "")
            stable_id = stable_document_id(
                source_dataset=source.dataset,
                source_revision=source.revision,
                subset=source.subset,
                source_id=original_id,
                url=url,
                text=text,
            )
            if stable_id in seen:
                duplicate_source_documents += 1
                continue
            seen.add(stable_id)
            source_utf8_bytes += len(text.encode("utf-8"))
            cluster_size = _cluster_size(
                metadata,
                is_english=source.is_english,
                document_id=stable_id,
            )
            cluster_histogram[cluster_size] += 1
            source_file = str(metadata.get("source_parquet_path", "") or "")
            source_file_sha256 = source_file_hashes.get(source_file)
            if source_file_sha256 is None:
                if source_file not in pinned_source_files:
                    raise RuntimeError(
                        f"{language}: DataTrove returned an unpinned source path {source_file!r}"
                    )
                if resolved_local_input is not None:
                    raise RuntimeError(
                        f"{language}: local source path lacks its strict content hash"
                    )
                source_file_sha256 = _hf_file_sha256(source, [source_file])[source_file]
                source_file_hashes[source_file] = source_file_sha256
            read_source_file_hashes[source_file] = source_file_sha256

            # Freeze an oversized candidate reserve before tokenizer training.
            # The exact ATLAS 20%-token panel is selected later with the final
            # tokenizer; unused candidates return to the model-training
            # selection pool with the
            # multiplier preserved below.
            replicas = (
                1
                if source.is_english
                else rehydration_multiplier(cluster_size, thresholds)
            )
            is_validation = assign_validation_reserve(
                document_id=stable_id,
                seed=settings.seed,
                validation_fraction=settings.validation_fraction,
            )
            if is_validation:
                validation_ids.add(stable_id)
                validation_candidate_train_replica_histogram[replicas] += 1
                _write_jsonl_record(
                    handles["validation_reserve.jsonl"],
                    _record(
                        text=text,
                        stable_id=stable_id,
                        original_id=original_id,
                        url=url,
                        source=source,
                        source_file=source_file,
                        source_file_sha256=source_file_sha256,
                        split="validation_reserve",
                        artifact_role="validation_reserve",
                        rehydration_multiplier=1,
                        train_rehydration_multiplier=replicas,
                        cluster_size=cluster_size,
                    ),
                )
            else:
                train_ids.add(stable_id)
                if tokenizer_slot_gate is not None:
                    _, max_sentence_chars, _ = tokenizer_slot_gate
                    document_sentence_count = sum(
                        1
                        for _ in split_sentence_like(
                            text,
                            max_chars=max_sentence_chars,
                        )
                    )
                    if document_sentence_count <= 0:
                        raise RuntimeError(
                            f"{language}: frozen sentence splitter produced no train slots"
                        )
                    train_unique_sentence_count += document_sentence_count
                    train_rehydrated_sentence_slots += (
                        document_sentence_count * replicas
                    )
                replica_histogram[replicas] += 1
                _write_jsonl_record(
                    handles["train.jsonl"],
                    _record(
                        text=text,
                        stable_id=stable_id,
                        original_id=original_id,
                        url=url,
                        source=source,
                        source_file=source_file,
                        source_file_sha256=source_file_sha256,
                        split="train",
                        artifact_role="train",
                        rehydration_multiplier=replicas,
                        train_rehydration_multiplier=replicas,
                        cluster_size=cluster_size,
                    ),
                )
                logical_train_records += replicas
                if len(calibration_ids) < settings.calibration_documents:
                    calibration_ids.add(stable_id)
                    _write_jsonl_record(
                        handles["calibration.jsonl"],
                        _record(
                            text=text,
                            stable_id=stable_id,
                            original_id=original_id,
                            url=url,
                            source=source,
                            source_file=source_file,
                            source_file_sha256=source_file_sha256,
                            split="train",
                            artifact_role="calibration",
                            rehydration_multiplier=replicas,
                            train_rehydration_multiplier=replicas,
                            cluster_size=cluster_size,
                        ),
                    )

            sentence_slot_quota_met = (
                tokenizer_slot_gate is None
                or train_rehydrated_sentence_slots >= tokenizer_slot_gate[0]
            )
            targets_met = (
                len(seen) >= settings.target_unique_documents
                and source_utf8_bytes >= settings.target_utf8_bytes
                and len(calibration_ids) >= settings.calibration_documents
                and sentence_slot_quota_met
            )
            if targets_met:
                source_exhausted = False
                break

        required_calibration_documents = min(
            settings.calibration_documents,
            len(train_ids),
        )
        if len(calibration_ids) != required_calibration_documents:
            raise RuntimeError(
                f"{language}: calibration selection drift: observed={len(calibration_ids)}, "
                f"required={required_calibration_documents}"
            )
        if not train_ids:
            raise RuntimeError(
                f"{language}: source produced no unique train documents after validation reserve"
            )
        overlap = train_ids & validation_ids
        if overlap:
            raise AssertionError(f"{language}: train/validation stable-ID overlap detected")
        if not calibration_ids.issubset(train_ids):
            raise AssertionError(
                f"{language}: calibration is not a subset of unique train documents"
            )
        pinned_inventory_exhausted = bool(
            availability is not None
            and (
                len(seen) >= availability.documents
                or source_utf8_bytes >= availability.utf8_bytes
            )
        )
        tokenizer_sentence_slot_audit: dict[str, Any] | None = None
        if tokenizer_slot_gate is not None:
            required_slots, _, gate_contract = tokenizer_slot_gate
            shortfall_slots = max(
                0,
                required_slots - train_rehydrated_sentence_slots,
            )
            if shortfall_slots and not source_exhausted:
                raise RuntimeError(
                    f"{language}: non-exhausted tokenizer acquisition stopped with "
                    f"a {shortfall_slots}-slot shortfall"
                )
            tokenizer_sentence_slot_audit = {
                "counter_id": gate_contract["counter_id"],
                "counted_split": gate_contract["counted_split"],
                "slot_formula": gate_contract["slot_formula"],
                "splitter": gate_contract["splitter"],
                "non_exhausted_stop_rule": gate_contract[
                    "non_exhausted_stop_rule"
                ],
                "required_rehydrated_sentence_slots": required_slots,
                "actual_unique_train_sentences": train_unique_sentence_count,
                "actual_rehydrated_sentence_slots": train_rehydrated_sentence_slots,
                "shortfall_slots": shortfall_slots,
                "quota_satisfied": shortfall_slots == 0,
                "true_pinned_source_exhausted": bool(source_exhausted),
                "true_source_exhausted_repetition_allowed": bool(
                    source_exhausted and shortfall_slots > 0
                ),
                "artificial_pool_cycling_forbidden": True,
            }

        for handle in handles.values():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        handles.clear()
        for name in OUTPUT_NAMES:
            os.replace(temporary_paths[name], language_dir / name)

        output_lineage = {
            name: {
                "path": name,
                "sha256": sha256_file(language_dir / name),
                "bytes": (language_dir / name).stat().st_size,
            }
            for name in OUTPUT_NAMES
        }
        report: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "tool_id": TOOL_ID,
            "status": "complete",
            "acquisition_status": (
                "source_exhausted"
                if source_exhausted
                else (
                    "pinned_inventory_exhausted"
                    if pinned_inventory_exhausted
                    else "targets_reached"
                )
            ),
            "run_config": run_config,
            "run_config_sha256": run_config_hash,
            "lineage": {
                "source_lock_path": str(source_lock_path),
                "rehydration_weights_path": str(rehydration_weights_path),
                "language_map_path": str(language_map_path),
                "paths_manifest": "paths_manifest.json",
                "paths_manifest_sha256": paths_manifest["manifest_sha256"],
                "ordered_paths_sha256": paths_manifest["ordered_paths_sha256"],
                "read_source_file_sha256": dict(sorted(read_source_file_hashes.items())),
            },
            "counts": {
                "unique_source_documents": len(seen),
                "raw_source_documents_read": raw_source_documents_read,
                "unique_source_utf8_bytes": source_utf8_bytes,
                "duplicate_source_documents_skipped": duplicate_source_documents,
                "unique_train_documents": len(train_ids),
                "unique_validation_documents": len(validation_ids),
                "unique_validation_candidate_documents": len(validation_ids),
                "declared_train_documents_with_rehydration": logical_train_records,
                "emitted_validation_documents": len(validation_ids),
                "calibration_documents": len(calibration_ids),
                "train_validation_overlap": len(overlap),
            },
            "targets": {
                "requested": availability_policy["requested_settings"],
                "effective_after_inventory_cap": availability_policy[
                    "effective_settings"
                ],
                "inventory_limited": availability_policy["inventory_limited"],
                "source_exhausted": source_exhausted,
                "pinned_inventory_exhausted": pinned_inventory_exhausted,
                "unique_document_shortfall": max(
                    0,
                    settings.target_unique_documents - len(seen),
                ),
                "utf8_byte_shortfall": max(
                    0,
                    settings.target_utf8_bytes - source_utf8_bytes,
                ),
                "calibration_requirement": min(
                    requested_settings.calibration_documents,
                    len(train_ids),
                ),
            },
            "hashes": {
                "unique_source_ids_sha256": canonical_json_sha256(sorted(seen)),
                "unique_train_ids_sha256": canonical_json_sha256(sorted(train_ids)),
                "unique_validation_ids_sha256": canonical_json_sha256(sorted(validation_ids)),
                "unique_validation_candidate_ids_sha256": canonical_json_sha256(
                    sorted(validation_ids)
                ),
                "calibration_ids_sha256": canonical_json_sha256(sorted(calibration_ids)),
            },
            "rehydration": {
                "enabled": rehydration_policy_source == "pinned_upstream_weights",
                "identity_override": (
                    rehydration_policy_source
                    == "source_lock_explicit_identity_override"
                ),
                "policy_source": rehydration_policy_source,
                "thresholds_sha256": canonical_json_sha256(thresholds),
                "replica_count_histogram": {
                    str(key): value for key, value in sorted(replica_histogram.items())
                },
                "validation_candidate_train_replica_count_histogram": {
                    str(key): value
                    for key, value in sorted(
                        validation_candidate_train_replica_histogram.items()
                    )
                },
                "cluster_size_histogram": {
                    str(key): value for key, value in sorted(cluster_histogram.items())
                },
            },
            "outputs": output_lineage,
        }
        if tokenizer_sentence_slot_audit is not None:
            report["counts"]["unique_train_sentences"] = train_unique_sentence_count
            report["counts"][
                "rehydrated_train_sentence_slots"
            ] = train_rehydrated_sentence_slots
            report["targets"][
                "tokenizer_sentence_slot_gate"
            ] = tokenizer_sentence_slot_audit
        report["report_payload_sha256"] = canonical_json_sha256(report)
        _atomic_write_json(language_dir / "bootstrap_report.json", report)
        return report
    finally:
        for handle in handles.values():
            handle.close()
        for temporary in temporary_paths.values():
            if temporary.exists():
                temporary.unlink()


def _preflight_rehydration_coverage(
    *,
    source_lock: Mapping[str, Any],
    source_lock_path: Path,
    rehydration_weights_path: Path,
    source_inventory_path: Path,
    languages: Sequence[str],
) -> dict[str, Any]:
    """Validate compact corpus policy inputs before any HF or output access."""

    rehydration_lock = source_lock.get("non_english_corpus", {}).get(
        "rehydration", {}
    )
    if (
        not isinstance(rehydration_lock, dict)
        or rehydration_lock.get("enabled") is not True
        or rehydration_lock.get("weights_policy") != "up_to_10_reps"
        or rehydration_lock.get("missing_weights_policy")
        != "fail_closed_except_explicit_identity_overrides"
    ):
        raise ValueError(
            "Source lock must enable the fail-closed FineWeb2 up_to_10_reps policy"
        )
    weights_path = rehydration_weights_path.resolve()
    inventory_path = source_inventory_path.resolve()
    weights_sha256 = sha256_file(weights_path)
    expected_weights_sha256 = str(rehydration_lock.get("weights_sha256", ""))
    if weights_sha256 != expected_weights_sha256:
        raise ValueError(
            "Materialized FineWeb2 rehydration weights do not match the pinned source lock"
        )
    expected_inventory_sha256 = str(
        source_lock.get("non_english_corpus", {})
        .get("language_inventory", {})
        .get("sha256", "")
    )
    inventory_sha256 = sha256_file(inventory_path)
    if not expected_inventory_sha256 or inventory_sha256 != expected_inventory_sha256:
        raise ValueError("Materialized FineWeb2 inventory does not match the source lock")

    weights = _load_object(weights_path)
    overrides = rehydration_lock.get("identity_overrides")
    if not isinstance(overrides, dict):
        raise ValueError("Source lock rehydration identity_overrides must be an object")
    for override_language in sorted(overrides):
        if override_language == "eng_Latn":
            raise ValueError("English cannot have a FineWeb2 identity override")
        _language_thresholds(
            weights,
            language=str(override_language),
            is_english=False,
            rehydration_lock=rehydration_lock,
        )

    coverage: dict[str, Any] = {}
    for language in languages:
        source = _source_identity(source_lock, language)
        thresholds, policy_source = _language_thresholds(
            weights,
            language=language,
            is_english=source.is_english,
            rehydration_lock=rehydration_lock,
        )
        availability = _load_source_availability(
            language=language,
            source=source,
            source_lock=source_lock,
            rehydration_weights_path=weights_path,
            source_inventory_path=inventory_path,
        )
        coverage[language] = {
            "policy_source": policy_source,
            "thresholds_sha256": canonical_json_sha256(thresholds),
            "inventory_documents": (
                None if availability is None else int(availability.documents)
            ),
            "inventory_utf8_bytes": (
                None if availability is None else int(availability.utf8_bytes)
            ),
        }
    return {
        "source_lock_sha256": sha256_file(source_lock_path),
        "rehydration_weights_sha256": weights_sha256,
        "source_inventory_sha256": inventory_sha256,
        "selected_language_count": len(languages),
        "selected_non_english_language_count": sum(
            language != "eng_Latn" for language in languages
        ),
        "languages": coverage,
    }


def preflight_paths(
    *,
    source_lock_path: Path,
    rehydration_weights_path: Path,
    source_inventory_path: Path,
    language_map_path: Path,
    output_root: Path,
    seed: int,
    selected_languages: Sequence[str] | None = None,
    language_selection_map_path: Path | None = None,
    local_input_path: Path | None = None,
) -> dict[str, Any]:
    """Freeze ordered path manifests without opening any Parquet data."""

    source_lock_path = source_lock_path.resolve()
    language_map_path = language_map_path.resolve()
    output_root = output_root.resolve()
    source_lock = _load_object(source_lock_path)
    map_languages = _load_languages(language_map_path)
    selection_languages = _load_language_selection(
        language_map_path=language_map_path,
        language_selection_map_path=(
            language_selection_map_path.resolve()
            if language_selection_map_path is not None
            else None
        ),
    )
    languages = (
        tuple(selected_languages)
        if selected_languages is not None
        else selection_languages
    )
    if (
        not languages
        or not set(languages).issubset(map_languages)
        or not set(languages).issubset(selection_languages)
    ):
        raise ValueError("Preflight languages must be a non-empty subset of the language map")
    resolved_local_input = local_input_path.resolve() if local_input_path is not None else None
    rehydration_coverage = _preflight_rehydration_coverage(
        source_lock=source_lock,
        source_lock_path=source_lock_path,
        rehydration_weights_path=rehydration_weights_path,
        source_inventory_path=source_inventory_path,
        languages=languages,
    )

    manifests: dict[str, str] = {}
    for language in languages:
        source = _source_identity(source_lock, language)
        if resolved_local_input is None:
            expected_dataset = (
                "HuggingFaceFW/fineweb"
                if source.is_english
                else "HuggingFaceFW/fineweb-2"
            )
            if source.dataset != expected_dataset:
                raise ValueError(
                    f"Production {language} source must be the pinned {expected_dataset} dataset"
                )
        language_dir = output_root / language
        language_dir.mkdir(parents=True, exist_ok=True)
        protected = (language_dir / "bootstrap_report.json").exists() or any(
            (language_dir / name).exists() for name in OUTPUT_NAMES
        )
        if protected:
            manifest, _, _ = _load_protected_paths_cache(
                language_dir=language_dir,
                source=source,
                seed=seed,
                local_input_path=resolved_local_input,
                multiple_languages=len(languages) > 1,
            )
        else:
            manifest, _, _ = _prepare_paths_cache(
                language_dir=language_dir,
                source=source,
                seed=seed,
                local_input_path=resolved_local_input,
                multiple_languages=len(languages) > 1,
            )
        manifests[language] = str(manifest["manifest_sha256"])

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_id": TOOL_ID,
        "mode": "metadata_preflight_no_parquet_reads",
        "source_lock_sha256": sha256_file(source_lock_path),
        "rehydration_weights_sha256": rehydration_coverage[
            "rehydration_weights_sha256"
        ],
        "source_inventory_sha256": rehydration_coverage[
            "source_inventory_sha256"
        ],
        "rehydration_coverage": rehydration_coverage,
        "language_map_sha256": sha256_file(language_map_path),
        **(
            {
                "language_selection_map_sha256": sha256_file(
                    language_selection_map_path.resolve()
                )
            }
            if language_selection_map_path is not None
            else {}
        ),
        "seed": int(seed),
        "languages": list(languages),
        "paths_manifest_sha256": manifests,
        "lfs_hash_policy": "resolved_lazily_only_for_parquet_shards_actually_read",
    }
    summary["summary_sha256"] = canonical_json_sha256(summary)
    _write_or_verify_frozen_json(output_root / "paths_preflight_summary.json", summary)
    return summary


def merge_bootstrap_release(
    *,
    source_lock_path: Path,
    rehydration_weights_path: Path,
    language_map_path: Path,
    output_root: Path,
    selected_languages: Sequence[str] | None = None,
    language_selection_map_path: Path | None = None,
    source_inventory_path: Path | None = None,
    sampling_plan_path: Path | None = None,
    tokenizer_acquisition_plan_path: Path | None = None,
    incremental_from_root: Path | None = None,
) -> dict[str, Any]:
    """Hash-verify completed language tasks and create shared release metadata."""

    source_lock_path = source_lock_path.resolve()
    rehydration_weights_path = rehydration_weights_path.resolve()
    language_map_path = language_map_path.resolve()
    output_root = output_root.resolve()
    map_languages = _load_languages(language_map_path)
    resolved_selection_map = (
        language_selection_map_path.resolve()
        if language_selection_map_path is not None
        else None
    )
    selection_languages = _load_language_selection(
        language_map_path=language_map_path,
        language_selection_map_path=resolved_selection_map,
    )
    languages = (
        tuple(selected_languages)
        if selected_languages is not None
        else selection_languages
    )
    if (
        not languages
        or not set(languages).issubset(map_languages)
        or not set(languages).issubset(selection_languages)
    ):
        raise ValueError("Merge languages must be a non-empty subset of the language map")

    expected_source_lock_hash = sha256_file(source_lock_path)
    expected_weights_hash = sha256_file(rehydration_weights_path)
    expected_language_map_hash = sha256_file(language_map_path)
    resolved_inventory = (
        source_inventory_path.resolve()
        if source_inventory_path is not None
        else rehydration_weights_path.parent / "fineweb2-language-distribution.csv"
    )
    inventory_hash = sha256_file(resolved_inventory) if resolved_inventory.is_file() else None
    reports: dict[str, Any] = {}
    for language in languages:
        language_dir = output_root / language
        report_path = language_dir / "bootstrap_report.json"
        if not report_path.is_file():
            raise RuntimeError(f"Missing completed language report: {report_path}")
        candidate = _load_object(report_path)
        expected_config_hash = str(candidate.get("run_config_sha256", ""))
        report = _validate_reusable_output(
            language_dir=language_dir,
            expected_config_hash=expected_config_hash,
        )
        if report is None:
            raise AssertionError("completed report unexpectedly failed reuse validation")
        config = report["run_config"]
        expected = {
            "language": language,
            "source_lock_sha256": expected_source_lock_hash,
            "rehydration_weights_sha256": expected_weights_hash,
            "language_map_sha256": expected_language_map_hash,
            # Legacy reports omit this key, which is equivalent to no selector.
            # Reports created with a selector must never be merged without it.
            "language_selection_map_sha256": (
                sha256_file(resolved_selection_map)
                if resolved_selection_map is not None
                else None
            ),
            "source_inventory_sha256": inventory_hash,
        }
        drift = [key for key, value in expected.items() if config.get(key) != value]
        if drift:
            raise RuntimeError(
                f"Cannot merge {language}: frozen input hashes differ for {drift}"
            )
        paths_manifest = _load_object(language_dir / "paths_manifest.json")
        if (
            paths_manifest.get("manifest_sha256") != _manifest_hash(paths_manifest)
            or paths_manifest.get("manifest_sha256")
            != config.get("paths_manifest_sha256")
        ):
            raise RuntimeError(f"Cannot merge {language}: path manifest hash mismatch")
        reports[language] = report

    sampling_plan: dict[str, Any] | None = None
    if sampling_plan_path is not None and tokenizer_acquisition_plan_path is not None:
        raise ValueError(
            "Sampling-plan and tokenizer-acquisition-plan modes are mutually exclusive"
        )
    if sampling_plan_path is not None:
        sampling_plan_path = sampling_plan_path.resolve()
        sampling_plan = _load_object(sampling_plan_path)
        if not verify_plan_hash(sampling_plan):
            raise ValueError("Sampling plan SHA-256 payload hash mismatch")
        for language, report in reports.items():
            target = report["run_config"].get("production_target")
            if not isinstance(target, dict) or target.get("sampling_plan_sha256") != sampling_plan[
                "plan_sha256"
            ]:
                raise RuntimeError(
                    f"Cannot merge {language}: it was not acquired for this sampling plan"
                )

    tokenizer_acquisition_plan: dict[str, Any] | None = None
    tokenizer_slot_recounts: dict[str, dict[str, Any]] = {}
    if tokenizer_acquisition_plan_path is not None:
        tokenizer_acquisition_plan_path = tokenizer_acquisition_plan_path.resolve()
        tokenizer_acquisition_plan = _load_tokenizer_acquisition_plan(
            tokenizer_acquisition_plan_path
        )
        _validate_tokenizer_plan_language_map(
            acquisition_plan=tokenizer_acquisition_plan,
            language_map_path=language_map_path,
        )
        for language, report in reports.items():
            _, expected_target = _derive_tokenizer_acquisition_settings(
                base=BootstrapSettings(),
                language=language,
                acquisition_plan=tokenizer_acquisition_plan,
                acquisition_plan_path=tokenizer_acquisition_plan_path,
            )
            if report["run_config"].get("tokenizer_sentence_acquisition_target") != expected_target:
                raise RuntimeError(
                    f"Cannot merge {language}: it was not acquired from this tokenizer plan"
                )
            gate_contract = expected_target["sentence_slot_gate"]
            splitter = gate_contract["splitter"]
            recount = _recount_tokenizer_train_sentence_slots(
                path=output_root / language / "train.jsonl",
                language=language,
                max_sentence_chars=int(splitter["max_sentence_chars"]),
            )
            required_slots = int(
                expected_target["required_rehydrated_sentence_slots"]
            )
            actual_slots = int(recount["rehydrated_train_sentence_slots"])
            shortfall_slots = max(0, required_slots - actual_slots)
            targets = report.get("targets")
            counts = report.get("counts")
            if not isinstance(targets, dict) or not isinstance(counts, dict):
                raise RuntimeError(
                    f"Cannot merge {language}: tokenizer slot accounting is missing"
                )
            true_source_exhausted = bool(targets.get("source_exhausted"))
            expected_audit = {
                "counter_id": gate_contract["counter_id"],
                "counted_split": gate_contract["counted_split"],
                "slot_formula": gate_contract["slot_formula"],
                "splitter": splitter,
                "non_exhausted_stop_rule": gate_contract[
                    "non_exhausted_stop_rule"
                ],
                "required_rehydrated_sentence_slots": required_slots,
                "actual_unique_train_sentences": int(
                    recount["unique_train_sentences"]
                ),
                "actual_rehydrated_sentence_slots": actual_slots,
                "shortfall_slots": shortfall_slots,
                "quota_satisfied": shortfall_slots == 0,
                "true_pinned_source_exhausted": true_source_exhausted,
                "true_source_exhausted_repetition_allowed": bool(
                    true_source_exhausted and shortfall_slots > 0
                ),
                "artificial_pool_cycling_forbidden": True,
            }
            drift = []
            reported_train_documents = counts.get("unique_train_documents")
            if (
                not isinstance(reported_train_documents, int)
                or isinstance(reported_train_documents, bool)
                or reported_train_documents != int(recount["train_documents"])
            ):
                drift.append("unique_train_documents")
            reported_unique_sentences = counts.get("unique_train_sentences")
            if (
                not isinstance(reported_unique_sentences, int)
                or isinstance(reported_unique_sentences, bool)
                or reported_unique_sentences
                != int(recount["unique_train_sentences"])
            ):
                drift.append("unique_train_sentences")
            reported_slots = counts.get("rehydrated_train_sentence_slots")
            if (
                not isinstance(reported_slots, int)
                or isinstance(reported_slots, bool)
                or reported_slots != actual_slots
            ):
                drift.append("rehydrated_train_sentence_slots")
            if targets.get("tokenizer_sentence_slot_gate") != expected_audit:
                drift.append("tokenizer_sentence_slot_gate")
            if drift:
                raise RuntimeError(
                    f"Cannot merge {language}: exact tokenizer slot recount drifted for {drift}"
                )
            if shortfall_slots and not true_source_exhausted:
                raise RuntimeError(
                    f"Cannot merge {language}: non-exhausted tokenizer pool is "
                    f"{shortfall_slots} sentence slots short"
                )
            tokenizer_slot_recounts[language] = expected_audit

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "tool_id": TOOL_ID,
            "source_lock_sha256": expected_source_lock_hash,
            "rehydration_weights_sha256": expected_weights_hash,
            "language_map_sha256": expected_language_map_hash,
            **(
                {
                    "language_selection_map_sha256": sha256_file(
                        resolved_selection_map
                    )
                }
                if resolved_selection_map is not None
                else {}
            ),
            "sampling_plan_file_sha256": (
                sha256_file(sampling_plan_path) if sampling_plan_path is not None else None
            ),
            "sampling_plan_payload_sha256": (
                sampling_plan["plan_sha256"] if sampling_plan is not None else None
            ),
            "tokenizer_acquisition_plan_file_sha256": (
                sha256_file(tokenizer_acquisition_plan_path)
                if tokenizer_acquisition_plan_path is not None
                else None
            ),
            "tokenizer_acquisition_plan_payload_sha256": (
                tokenizer_acquisition_plan["plan_sha256"]
                if tokenizer_acquisition_plan is not None
                else None
            ),
            "incremental_mode": (
                "verified_full_deterministic_rebuild"
                if incremental_from_root is not None
                else None
            ),
        },
        "languages": {
            language: {
                "rehydration": {
                    "policy_source": report["run_config"][
                        "rehydration_policy_source"
                    ],
                    "thresholds_sha256": report["run_config"][
                        "rehydration_thresholds_sha256"
                    ],
                    "identity_override": bool(
                        report["rehydration"]["identity_override"]
                    ),
                },
                "acquisition": {
                    "report_path": f"{language}/bootstrap_report.json",
                    "report_payload_sha256": report["report_payload_sha256"],
                    "acquisition_status": report["acquisition_status"],
                    "complete_source_scan": bool(
                        report["targets"]["source_exhausted"]
                        or report["targets"]["pinned_inventory_exhausted"]
                    ),
                    "unique_source_documents": int(
                        report["counts"]["unique_source_documents"]
                    ),
                    "unique_source_utf8_bytes": int(
                        report["counts"]["unique_source_utf8_bytes"]
                    ),
                }
                | (
                    {
                        "tokenizer_sentence_slot_gate": tokenizer_slot_recounts[
                            language
                        ]
                    }
                    if language in tokenizer_slot_recounts
                    else {}
                ),
                "train": {
                    "path": f"{language}/train.jsonl",
                    "sha256": report["outputs"]["train.jsonl"]["sha256"],
                },
                "validation_reserve": {
                    "path": f"{language}/validation_reserve.jsonl",
                    "sha256": report["outputs"]["validation_reserve.jsonl"]["sha256"],
                },
            }
            for language, report in reports.items()
        },
    }
    manifest["manifest_sha256"] = canonical_json_sha256(manifest)
    _write_or_verify_frozen_json(output_root / "bootstrap_manifest.json", manifest)
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_id": TOOL_ID,
        "languages": list(languages),
        "report_payload_sha256": {
            language: report["report_payload_sha256"] for language, report in reports.items()
        },
        "bootstrap_manifest_payload_sha256": manifest["manifest_sha256"],
    }
    summary["summary_sha256"] = canonical_json_sha256(summary)
    _write_or_verify_frozen_json(output_root / "bootstrap_summary.json", summary)
    return summary


def bootstrap_release(
    *,
    source_lock_path: Path,
    rehydration_weights_path: Path,
    language_map_path: Path,
    output_root: Path,
    settings: BootstrapSettings,
    selected_language: str,
    local_input_path: Path | None = None,
    source_inventory_path: Path | None = None,
    sampling_plan_path: Path | None = None,
    tokenizer_acquisition_plan_path: Path | None = None,
    production_safety_margin: float = 1.10,
    incremental_from_root: Path | None = None,
    language_selection_map_path: Path | None = None,
) -> dict[str, Any]:
    languages = _load_language_selection(
        language_map_path=language_map_path.resolve(),
        language_selection_map_path=(
            language_selection_map_path.resolve()
            if language_selection_map_path is not None
            else None
        ),
    )
    if selected_language == "all":
        selected = languages
    elif selected_language in languages:
        selected = (selected_language,)
    else:
        raise ValueError(f"Language {selected_language!r} is not present in the language map")

    sampling_plan: dict[str, Any] | None = None
    tokenizer_acquisition_plan: dict[str, Any] | None = None
    if sampling_plan_path is not None and tokenizer_acquisition_plan_path is not None:
        raise ValueError(
            "Sampling-plan and tokenizer-acquisition-plan modes are mutually exclusive"
        )
    if sampling_plan_path is not None:
        sampling_plan_path = sampling_plan_path.resolve()
        sampling_plan = _load_object(sampling_plan_path)
        if not verify_plan_hash(sampling_plan):
            raise ValueError("Sampling plan SHA-256 payload hash mismatch")
    if tokenizer_acquisition_plan_path is not None:
        tokenizer_acquisition_plan_path = tokenizer_acquisition_plan_path.resolve()
        tokenizer_acquisition_plan = _load_tokenizer_acquisition_plan(
            tokenizer_acquisition_plan_path
        )
        _validate_tokenizer_plan_language_map(
            acquisition_plan=tokenizer_acquisition_plan,
            language_map_path=language_map_path,
        )

    reports: dict[str, Any] = {}
    for language in selected:
        language_settings = settings
        production_target = None
        tokenizer_target = None
        if sampling_plan is not None:
            language_settings, production_target = _derive_production_settings(
                base=settings,
                language=language,
                sampling_plan=sampling_plan,
                safety_margin=production_safety_margin,
            )
            production_target["sampling_plan_file_sha256"] = sha256_file(
                sampling_plan_path
            )
        if tokenizer_acquisition_plan is not None:
            assert tokenizer_acquisition_plan_path is not None
            language_settings, tokenizer_target = _derive_tokenizer_acquisition_settings(
                base=settings,
                language=language,
                acquisition_plan=tokenizer_acquisition_plan,
                acquisition_plan_path=tokenizer_acquisition_plan_path,
            )
        reports[language] = bootstrap_language(
            language=language,
            source_lock_path=source_lock_path,
            rehydration_weights_path=rehydration_weights_path,
            language_map_path=language_map_path,
            output_root=output_root,
            settings=language_settings,
            local_input_path=local_input_path,
            source_inventory_path=source_inventory_path,
            multiple_languages=len(selected) > 1,
            production_target=production_target,
            tokenizer_sentence_acquisition_target=tokenizer_target,
            incremental_from_root=incremental_from_root,
            language_selection_map_path=language_selection_map_path,
        )
    return merge_bootstrap_release(
        source_lock_path=source_lock_path,
        rehydration_weights_path=rehydration_weights_path,
        language_map_path=language_map_path,
        output_root=output_root,
        selected_languages=selected,
        source_inventory_path=source_inventory_path,
        sampling_plan_path=sampling_plan_path,
        tokenizer_acquisition_plan_path=tokenizer_acquisition_plan_path,
        incremental_from_root=incremental_from_root,
        language_selection_map_path=language_selection_map_path,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-lock", required=True)
    parser.add_argument("--rehydration-weights", required=True)
    parser.add_argument(
        "--source-inventory",
        help=(
            "Materialized pinned FineWeb2 language-distribution CSV. Defaults to "
            "fineweb2-language-distribution.csv beside --rehydration-weights."
        ),
    )
    parser.add_argument("--language-map", required=True)
    parser.add_argument(
        "--language-selection-map",
        help=(
            "Optional versioned-v2 execution subset of --language-map. It controls "
            "preflight, array-index, and merge coverage without changing the immutable "
            "corpus language-map identity."
        ),
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--language",
        default="all",
        help="One language subset from the map, or 'all' (default).",
    )
    parser.add_argument(
        "--language-index",
        type=int,
        nargs="?",
        const=-1,
        help=(
            "Run exactly one zero-based language-map index and write only its language "
            "directory. With no value or a negative value, read SLURM_ARRAY_TASK_ID."
        ),
    )
    parser.add_argument(
        "--merge-summary",
        action="store_true",
        help=(
            "Do not acquire data. Hash-verify completed per-language tasks and create "
            "bootstrap_manifest.json/bootstrap_summary.json once after the array."
        ),
    )
    parser.add_argument(
        "--metadata-preflight",
        action="store_true",
        help=(
            "List and freeze ordered Parquet paths for the selected/all languages "
            "without reading Parquet. Run once before a language Slurm array."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.30,
        help=(
            "Pre-tokenizer whole-document candidate-reserve fraction. This must "
            "exceed the final token target; unused candidates return to the "
            "model-training selection pool."
        ),
    )
    parser.add_argument("--target-unique-documents", type=int, default=10_000)
    parser.add_argument("--target-utf8-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--calibration-documents", type=int, default=1_000)
    parser.add_argument(
        "--sampling-plan",
        help=(
            "Optional frozen v2 sampling plan. Per-language acquisition targets are "
            "derived from its physical token quotas and tokenizer calibration."
        ),
    )
    parser.add_argument(
        "--tokenizer-acquisition-plan",
        help=(
            "Frozen pilot-derived tokenizer sentence acquisition plan. Per-language "
            "document/byte targets are rebuilt into --output-dir."
        ),
    )
    parser.add_argument(
        "--production-safety-margin",
        type=float,
        default=1.10,
        help="Multiplicative source-volume margin used with --sampling-plan (default: 1.10).",
    )
    parser.add_argument(
        "--incremental-from",
        help=(
            "Optional prior frozen bootstrap root. It is hash-verified and the larger "
            "release is rebuilt deterministically into --output-dir; prior files are "
            "never appended to or modified."
        ),
    )
    parser.add_argument(
        "--input-path",
        help=(
            "Optional local Parquet file/root for offline fixtures. Multi-language roots "
            "must have per-language directories or contain a {language} placeholder."
        ),
    )
    args = parser.parse_args()

    base_settings = BootstrapSettings(
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        target_unique_documents=args.target_unique_documents,
        target_utf8_bytes=args.target_utf8_bytes,
        calibration_documents=args.calibration_documents,
    )
    source_lock_path = Path(args.source_lock)
    weights_path = Path(args.rehydration_weights)
    source_inventory_path = (
        Path(args.source_inventory) if args.source_inventory else None
    )
    language_map_path = Path(args.language_map)
    language_selection_map_path = (
        Path(args.language_selection_map) if args.language_selection_map else None
    )
    output_root = Path(args.output_dir)
    sampling_plan_path = Path(args.sampling_plan) if args.sampling_plan else None
    tokenizer_acquisition_plan_path = (
        Path(args.tokenizer_acquisition_plan)
        if args.tokenizer_acquisition_plan
        else None
    )
    if sampling_plan_path is not None and tokenizer_acquisition_plan_path is not None:
        parser.error("--sampling-plan and --tokenizer-acquisition-plan are mutually exclusive")
    incremental_root = Path(args.incremental_from) if args.incremental_from else None

    if args.metadata_preflight:
        if args.merge_summary or args.language_index is not None:
            parser.error(
                "--metadata-preflight is mutually exclusive with merge/array-task modes"
            )
        map_languages = _load_language_selection(
            language_map_path=language_map_path.resolve(),
            language_selection_map_path=(
                language_selection_map_path.resolve()
                if language_selection_map_path is not None
                else None
            ),
        )
        preflight_languages = (
            map_languages if args.language == "all" else (str(args.language),)
        )
        if sampling_plan_path is not None:
            sampling_plan = _load_object(sampling_plan_path.resolve())
            if not verify_plan_hash(sampling_plan):
                raise ValueError("Sampling plan SHA-256 payload hash mismatch")
            for language in preflight_languages:
                _derive_production_settings(
                    base=base_settings,
                    language=language,
                    sampling_plan=sampling_plan,
                    safety_margin=args.production_safety_margin,
                )
        if tokenizer_acquisition_plan_path is not None:
            acquisition_plan = _load_tokenizer_acquisition_plan(
                tokenizer_acquisition_plan_path.resolve()
            )
            _validate_tokenizer_plan_language_map(
                acquisition_plan=acquisition_plan,
                language_map_path=language_map_path,
            )
            for language in preflight_languages:
                _derive_tokenizer_acquisition_settings(
                    base=base_settings,
                    language=language,
                    acquisition_plan=acquisition_plan,
                    acquisition_plan_path=tokenizer_acquisition_plan_path.resolve(),
                )
        summary = preflight_paths(
            source_lock_path=source_lock_path,
            rehydration_weights_path=weights_path,
            source_inventory_path=(
                source_inventory_path
                if source_inventory_path is not None
                else weights_path.parent / "fineweb2-language-distribution.csv"
            ),
            language_map_path=language_map_path,
            output_root=output_root,
            seed=args.seed,
            selected_languages=preflight_languages,
            language_selection_map_path=language_selection_map_path,
            local_input_path=Path(args.input_path) if args.input_path else None,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.merge_summary:
        if args.language_index is not None:
            parser.error("--merge-summary and --language-index are mutually exclusive")
        map_languages = _load_language_selection(
            language_map_path=language_map_path.resolve(),
            language_selection_map_path=(
                language_selection_map_path.resolve()
                if language_selection_map_path is not None
                else None
            ),
        )
        merge_languages = (
            map_languages if args.language == "all" else (str(args.language),)
        )
        summary = merge_bootstrap_release(
            source_lock_path=source_lock_path,
            rehydration_weights_path=weights_path,
            language_map_path=language_map_path,
            output_root=output_root,
            selected_languages=merge_languages,
            language_selection_map_path=language_selection_map_path,
            source_inventory_path=source_inventory_path,
            sampling_plan_path=sampling_plan_path,
            tokenizer_acquisition_plan_path=tokenizer_acquisition_plan_path,
            incremental_from_root=incremental_root,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.language_index is not None:
        if args.language != "all":
            parser.error("--language-index cannot be combined with --language")
        index = int(args.language_index)
        if index < 0:
            raw_array_index = os.getenv("SLURM_ARRAY_TASK_ID")
            if raw_array_index is None:
                parser.error(
                    "negative/default --language-index requires SLURM_ARRAY_TASK_ID"
                )
            index = int(raw_array_index)
        map_languages = _load_language_selection(
            language_map_path=language_map_path.resolve(),
            language_selection_map_path=(
                language_selection_map_path.resolve()
                if language_selection_map_path is not None
                else None
            ),
        )
        if not 0 <= index < len(map_languages):
            parser.error(
                f"language index {index} is outside [0, {len(map_languages) - 1}]"
            )
        language = map_languages[index]
        language_settings = base_settings
        production_target = None
        tokenizer_target = None
        if sampling_plan_path is not None:
            sampling_plan = _load_object(sampling_plan_path.resolve())
            if not verify_plan_hash(sampling_plan):
                raise ValueError("Sampling plan SHA-256 payload hash mismatch")
            language_settings, production_target = _derive_production_settings(
                base=base_settings,
                language=language,
                sampling_plan=sampling_plan,
                safety_margin=args.production_safety_margin,
            )
            production_target["sampling_plan_file_sha256"] = sha256_file(
                sampling_plan_path.resolve()
            )
        if tokenizer_acquisition_plan_path is not None:
            acquisition_plan = _load_tokenizer_acquisition_plan(
                tokenizer_acquisition_plan_path.resolve()
            )
            _validate_tokenizer_plan_language_map(
                acquisition_plan=acquisition_plan,
                language_map_path=language_map_path,
            )
            language_settings, tokenizer_target = _derive_tokenizer_acquisition_settings(
                base=base_settings,
                language=language,
                acquisition_plan=acquisition_plan,
                acquisition_plan_path=tokenizer_acquisition_plan_path.resolve(),
            )
        report = bootstrap_language(
            language=language,
            source_lock_path=source_lock_path,
            rehydration_weights_path=weights_path,
            language_map_path=language_map_path,
            output_root=output_root,
            settings=language_settings,
            local_input_path=Path(args.input_path) if args.input_path else None,
            source_inventory_path=source_inventory_path,
            multiple_languages=False,
            production_target=production_target,
            tokenizer_sentence_acquisition_target=tokenizer_target,
            incremental_from_root=incremental_root,
            language_selection_map_path=language_selection_map_path,
        )
        print(
            json.dumps(
                {
                    "language_index": index,
                    "language": language,
                    "report_payload_sha256": report["report_payload_sha256"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    summary = bootstrap_release(
        source_lock_path=Path(args.source_lock),
        rehydration_weights_path=Path(args.rehydration_weights),
        language_map_path=Path(args.language_map),
        output_root=Path(args.output_dir),
        settings=base_settings,
        selected_language=args.language,
        local_input_path=Path(args.input_path) if args.input_path else None,
        source_inventory_path=source_inventory_path,
        sampling_plan_path=sampling_plan_path,
        tokenizer_acquisition_plan_path=tokenizer_acquisition_plan_path,
        production_safety_margin=args.production_safety_margin,
        incremental_from_root=incremental_root,
        language_selection_map_path=language_selection_map_path,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BootstrapSettings",
    "bootstrap_language",
    "bootstrap_release",
    "merge_bootstrap_release",
    "preflight_paths",
    "main",
]
