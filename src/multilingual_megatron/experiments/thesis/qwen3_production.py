"""Fail-closed registration helpers for the Stage-2 Qwen3 L33 run.

This module deliberately owns only study-specific production bookkeeping.  It
does not launch Slurm jobs or alter the model recipe.  The Slurm launcher binds
its immutable outputs to the actual Bridge invocation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.repo import find_repo_root
from multilingual_megatron.pipeline.stages.training.checkpoint_state import checkpoint_path_for_step


CONTRACT_SCHEMA = "stage2_qwen3_l33_69b_production/v1"
RAW_VALIDATION_SCHEMA = "stage2_qwen3_raw_byte_validation/v1"
TOKENIZED_VALIDATION_SCHEMA = "stage2_qwen3_tokenized_byte_validation/v1"
SOURCE_LOCK_SCHEMA = "stage2_qwen3_production_source_lock/v1"
LR_RECEIPT_SCHEMA = "stage2_qwen3_l33_lr_selection/v1"
LR_PROBE_RECEIPT_SCHEMA = "stage2_qwen3_l33_lr_probe_receipt/v1"
TRAINING_HEALTH_SCHEMA = "stage2_qwen3_l33_training_health/v1"
THROUGHPUT_GATE_SCHEMA = "stage2_qwen3_l33_throughput_gate/v1"


class Qwen3ProductionError(ValueError):
    """Raised when a Qwen3 production authority is incomplete or inconsistent."""


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def payload_sha256(payload: Mapping[str, Any], *, omit: Sequence[str] = ()) -> str:
    omitted = set(omit)
    normalized = {key: value for key, value in payload.items() if key not in omitted}
    return hashlib.sha256(_canonical_bytes(normalized)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise Qwen3ProductionError(f"missing {label}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise Qwen3ProductionError(f"invalid JSON in {label} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise Qwen3ProductionError(f"{label} must be a JSON object: {path}")
    return payload


def _resolve(repo_root: Path, value: object, *, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise Qwen3ProductionError(f"{field} must be a non-empty path")
    path = Path(value)
    return (path if path.is_absolute() else repo_root / path).resolve()


def _require_sha256(value: object, *, field: str) -> str:
    text = str(value)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise Qwen3ProductionError(f"{field} must be a lowercase SHA-256 digest")
    return text


@dataclass(frozen=True, slots=True)
class ProductionContract:
    path: Path
    repo_root: Path
    payload: Mapping[str, Any]
    digest: str

    @property
    def run_id(self) -> str:
        return str(self.payload["run_id"])

    @property
    def output_root(self) -> Path:
        return _resolve(self.repo_root, self.payload["artifacts"]["output_root"], field="artifacts.output_root")


def load_contract(path: Path) -> ProductionContract:
    resolved = path.resolve()
    payload = _load_json(resolved, label="Qwen3 production contract")
    if payload.get("schema") != CONTRACT_SCHEMA:
        raise Qwen3ProductionError(f"unsupported production contract schema: {payload.get('schema')!r}")
    declared = _require_sha256(payload.get("contract_payload_sha256"), field="contract_payload_sha256")
    actual = payload_sha256(payload, omit=("contract_payload_sha256",))
    if actual != declared:
        raise Qwen3ProductionError(
            f"production contract payload SHA-256 mismatch: expected {declared}, got {actual}"
        )
    repo_root = find_repo_root(resolved)
    contract = ProductionContract(path=resolved, repo_root=repo_root, payload=payload, digest=sha256_file(resolved))
    validate_contract(contract)
    return contract


def _integer(mapping: Mapping[str, Any], key: str, *, label: str, minimum: int = 1) -> int:
    value = mapping.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise Qwen3ProductionError(f"{label}.{key} must be an integer >= {minimum}")
    return int(value)


def validate_contract(contract: ProductionContract) -> None:
    payload = contract.payload
    if not isinstance(payload.get("run_id"), str) or not str(payload["run_id"]).strip():
        raise Qwen3ProductionError("run_id must be a non-empty string")

    model = payload.get("model")
    token = payload.get("token_contract")
    schedule = payload.get("schedule")
    systems = payload.get("systems")
    checkpoints = payload.get("checkpoints")
    data = payload.get("data_contract")
    calibration = payload.get("calibration")
    byte_validation = payload.get("byte_validation")
    for label, value in (
        ("model", model),
        ("token_contract", token),
        ("schedule", schedule),
        ("systems", systems),
        ("checkpoints", checkpoints),
        ("data_contract", data),
        ("calibration", calibration),
        ("byte_validation", byte_validation),
    ):
        if not isinstance(value, dict):
            raise Qwen3ProductionError(f"{label} must be an object")

    sequence_length = _integer(model, "sequence_length", label="model")
    global_batch_size = _integer(token, "global_batch_size", label="token_contract")
    tokens_per_step = _integer(token, "tokens_per_optimizer_step", label="token_contract")
    if tokens_per_step != sequence_length * global_batch_size:
        raise Qwen3ProductionError("tokens_per_optimizer_step must equal sequence_length * global_batch_size")
    final_step = _integer(token, "final_step", label="token_contract")
    final_tokens = _integer(token, "final_actual_tokens", label="token_contract")
    if final_tokens != final_step * tokens_per_step:
        raise Qwen3ProductionError("final_actual_tokens must equal final_step * tokens_per_optimizer_step")
    nominal_tokens = _integer(token, "target_tokens_nominal", label="token_contract")
    if final_tokens > nominal_tokens:
        raise Qwen3ProductionError("final token horizon must round down, not above the nominal target")
    if nominal_tokens - final_tokens >= tokens_per_step:
        raise Qwen3ProductionError("final token horizon is not the closest legal no-overrun step")

    warmup = _integer(schedule, "warmup_iters", label="schedule", minimum=0)
    cooldown = _integer(schedule, "wsd_cooldown_iters", label="schedule", minimum=1)
    if final_step % 5:
        raise Qwen3ProductionError("final_step must be divisible by five for an exact 80/20 WSD boundary")
    if cooldown != final_step // 5:
        raise Qwen3ProductionError("WSD cooldown must be exactly 20 percent of final_step")
    if warmup >= final_step - cooldown:
        raise Qwen3ProductionError("warmup must end before the WSD stable phase")
    if schedule.get("lr_decay_style") != "WSD" or schedule.get("lr_wsd_decay_style") != "minus_sqrt":
        raise Qwen3ProductionError("production schedule must be WSD with minus_sqrt cooldown")
    minimum_lr_ratio = schedule.get("minimum_lr_ratio")
    if not isinstance(minimum_lr_ratio, (int, float)) or not math.isclose(float(minimum_lr_ratio), 0.0075):
        raise Qwen3ProductionError("minimum_lr_ratio must be exactly 0.0075")

    topology = systems.get("topology")
    if not isinstance(topology, dict):
        raise Qwen3ProductionError("systems.topology must be an object")
    expected_topology = {
        "tensor_parallel": 1,
        "pipeline_parallel": 1,
        "context_parallel": 1,
        "expert_parallel": 4,
        "expert_tensor_parallel": 1,
        "data_parallel": 2,
        "world_size": 8,
    }
    for key, expected in expected_topology.items():
        if topology.get(key) != expected:
            raise Qwen3ProductionError(f"systems.topology.{key} must be {expected}")
    if systems.get("dispatcher") != "flex + DeepEP" or systems.get("deepep_num_sms") != 20:
        raise Qwen3ProductionError("production dispatcher must be frozen to Flex + DeepEP SM20")
    if systems.get("overlap_moe_expert_parallel_comm") is not True:
        raise Qwen3ProductionError("production requires expert-parallel overlap")

    manifest_path = _resolve(contract.repo_root, data.get("megatron_data_manifest"), field="data_contract.megatron_data_manifest")
    expected_manifest_hash = _require_sha256(data.get("megatron_data_manifest_sha256"), field="data_contract.megatron_data_manifest_sha256")
    if sha256_file(manifest_path) != expected_manifest_hash:
        raise Qwen3ProductionError("native Qwen data-manifest SHA-256 drift")
    manifest = _load_json(manifest_path, label="native Qwen data manifest")
    if manifest.get("tokenizer_type") != "HuggingFaceTokenizer":
        raise Qwen3ProductionError("production data must use the native HuggingFace Qwen tokenizer")
    if manifest.get("tokenizer_model_sha256") != data.get("tokenizer_model_sha256"):
        raise Qwen3ProductionError("tokenizer hash differs between production contract and data manifest")
    languages = manifest.get("languages")
    if not isinstance(languages, list) or len(languages) != 200:
        raise Qwen3ProductionError("native Qwen data manifest must cover exactly 200 languages")

    if calibration.get("max_h100_gpu_hours") != 48.0:
        raise Qwen3ProductionError("calibration must be capped at 48 H100 GPU-hours")
    candidates = calibration.get("candidate_peak_lrs")
    if candidates != [0.00015, 0.0002, 0.0003]:
        raise Qwen3ProductionError("the registered LR candidates are 1.5e-4, 2e-4, and 3e-4")
    if calibration.get("probe_train_iters") != 2048 or calibration.get("probe_warmup_iters") != 496:
        raise Qwen3ProductionError("LR probes must be 2048 steps with 496 warmup steps")
    if calibration.get("relative_tie_tolerance") != 0.001:
        raise Qwen3ProductionError("LR tie tolerance must be 0.1 percent")

    if byte_validation.get("bytes_per_language") != 1048576:
        raise Qwen3ProductionError("byte validation must be capped at 1 MiB per language")
    if byte_validation.get("primary_metric") != "macro_bits_per_utf8_byte":
        raise Qwen3ProductionError("macro bits per UTF-8 byte must be the primary LR metric")
    if byte_validation.get("normalization") != "NFC":
        raise Qwen3ProductionError("byte validation normalization must be NFC")

    readouts = checkpoints.get("immutable_steps")
    if not isinstance(readouts, dict):
        raise Qwen3ProductionError("checkpoints.immutable_steps must be an object")
    expected_readouts = {"25_percent": 65977, "50_percent": 131955, "75_percent": 197932, "final": 263910}
    if readouts != expected_readouts:
        raise Qwen3ProductionError("immutable checkpoint steps differ from the registered no-overrun schedule")
    if checkpoints.get("rolling_interval_steps") != 7000 or checkpoints.get("rolling_retention") != 2:
        raise Qwen3ProductionError("production requires 7,000-step rolling checkpoints with two verified states")


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_new_json(path: Path, payload: Mapping[str, Any]) -> None:
    if path.exists():
        raise Qwen3ProductionError(f"refusing to overwrite immutable artifact: {path}")
    _atomic_json(path, payload)


def seal_raw_byte_validation(contract: ProductionContract, output_root: Path | None = None) -> Path:
    """Seal the fixed 1-MiB/language NFC raw-document selection.

    The prefix of each frozen JSONL is used intentionally: it is deterministic,
    data-order preserving, and selected before any model loss is observed.
    """

    byte_validation = contract.payload["byte_validation"]
    source = byte_validation["raw_source"]
    if not isinstance(source, dict):
        raise Qwen3ProductionError("byte_validation.raw_source must be an object")
    destination = (output_root or contract.output_root / "byte_validation").resolve()
    manifest_path = destination / "raw_byte_validation_manifest.json"
    if manifest_path.exists():
        existing = _load_json(manifest_path, label="existing raw byte validation manifest")
        if existing.get("contract_sha256") == contract.digest:
            return manifest_path
        raise Qwen3ProductionError(f"raw byte validation destination already belongs to another contract: {destination}")
    if destination.exists() and any(destination.iterdir()):
        raise Qwen3ProductionError(f"raw byte validation destination is non-empty: {destination}")

    corpus_path = _resolve(contract.repo_root, source.get("corpus_manifest"), field="raw_source.corpus_manifest")
    inputs_path = _resolve(contract.repo_root, source.get("validation_prefix_inputs"), field="raw_source.validation_prefix_inputs")
    source_root = _resolve(contract.repo_root, source.get("root"), field="raw_source.root")
    corpus_sha = _require_sha256(source.get("corpus_manifest_sha256"), field="raw_source.corpus_manifest_sha256")
    inputs_sha = _require_sha256(source.get("validation_prefix_inputs_sha256"), field="raw_source.validation_prefix_inputs_sha256")
    if sha256_file(corpus_path) != corpus_sha or sha256_file(inputs_path) != inputs_sha:
        raise Qwen3ProductionError("raw validation source lineage hash drift")
    corpus = _load_json(corpus_path, label="raw corpus manifest")
    if corpus.get("ready") is not True or corpus.get("release_status") != "ready":
        raise Qwen3ProductionError("raw corpus is not a sealed ready release")
    inputs = _load_json(inputs_path, label="validation prefix inputs")
    by_language = inputs.get("inputs_by_language")
    if not isinstance(by_language, dict) or len(by_language) != 200:
        raise Qwen3ProductionError("raw validation inputs must expose exactly 200 language files")
    target_bytes = int(byte_validation["bytes_per_language"])
    selected_root = destination / "raw_jsonl"
    selected_root.mkdir(parents=True, exist_ok=False)
    languages: dict[str, dict[str, Any]] = {}

    for language in sorted(by_language):
        entry = by_language[language]
        if not isinstance(entry, dict):
            raise Qwen3ProductionError(f"invalid raw validation input for {language}")
        source_rel = entry.get("jsonl")
        source_path = _resolve(source_root, source_rel, field=f"raw_source.{language}.jsonl")
        source_sha = _require_sha256(entry.get("sha256"), field=f"raw_source.{language}.sha256")
        if sha256_file(source_path) != source_sha:
            raise Qwen3ProductionError(f"raw validation source SHA-256 drift for {language}")
        text_key = str(entry.get("text_key", "text"))
        selected_path = selected_root / f"{language}.jsonl"
        selected_documents = 0
        selected_bytes = 0
        last_source_record = -1
        with source_path.open("r", encoding="utf-8") as source_handle, selected_path.open("x", encoding="utf-8") as selected_handle:
            for record_index, line in enumerate(source_handle):
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise Qwen3ProductionError(f"invalid JSONL in {source_path}:{record_index + 1}") from exc
                text = raw.get(text_key) if isinstance(raw, dict) else None
                if not isinstance(text, str):
                    raise Qwen3ProductionError(f"missing string {text_key!r} in {source_path}:{record_index + 1}")
                normalized = unicodedata.normalize("NFC", text)
                byte_count = len(normalized.encode("utf-8"))
                if selected_documents and selected_bytes + byte_count > target_bytes:
                    break
                if not selected_documents and byte_count > target_bytes:
                    raise Qwen3ProductionError(
                        f"first validation document exceeds the 1-MiB cap for {language}; explicit policy needed"
                    )
                selected_handle.write(json.dumps({"text": normalized}, ensure_ascii=False) + "\n")
                selected_documents += 1
                selected_bytes += byte_count
                last_source_record = record_index
                if selected_bytes == target_bytes:
                    break
        if selected_documents == 0 or selected_bytes == 0:
            raise Qwen3ProductionError(f"no bytes selected for language {language}")
        languages[language] = {
            "source_jsonl": str(source_path),
            "source_jsonl_sha256": source_sha,
            "selected_jsonl": str(selected_path),
            "selected_jsonl_sha256": sha256_file(selected_path),
            "selected_documents": selected_documents,
            "normalized_utf8_bytes": selected_bytes,
            "last_source_record_index": last_source_record,
            "text_key": "text",
        }

    manifest: dict[str, Any] = {
        "schema": RAW_VALIDATION_SCHEMA,
        "run_id": contract.run_id,
        "contract_path": str(contract.path),
        "contract_sha256": contract.digest,
        "selection_policy": "first_complete_documents_in_frozen_source_order",
        "normalization": "NFC",
        "bytes_cap_per_language": target_bytes,
        "source": {
            "corpus_manifest": str(corpus_path),
            "corpus_manifest_sha256": corpus_sha,
            "validation_prefix_inputs": str(inputs_path),
            "validation_prefix_inputs_sha256": inputs_sha,
        },
        "languages": languages,
    }
    manifest["manifest_payload_sha256"] = payload_sha256(manifest)
    _write_new_json(manifest_path, manifest)
    return manifest_path


def _load_raw_validation_manifest(contract: ProductionContract, path: Path) -> dict[str, Any]:
    """Load the sealed raw selection and verify its immutable ownership."""

    raw = _load_json(path.resolve(), label="raw byte-validation manifest")
    if raw.get("schema") != RAW_VALIDATION_SCHEMA:
        raise Qwen3ProductionError("unsupported raw byte-validation manifest schema")
    if raw.get("contract_sha256") != contract.digest:
        raise Qwen3ProductionError("raw byte-validation manifest belongs to another contract")
    expected = _require_sha256(raw.get("manifest_payload_sha256"), field="raw manifest payload SHA-256")
    if payload_sha256(raw, omit=("manifest_payload_sha256",)) != expected:
        raise Qwen3ProductionError("raw byte-validation manifest payload hash mismatch")
    languages = raw.get("languages")
    if not isinstance(languages, dict) or len(languages) != 200:
        raise Qwen3ProductionError("raw byte-validation manifest must contain exactly 200 languages")
    for language, entry in languages.items():
        if not isinstance(language, str) or not isinstance(entry, dict):
            raise Qwen3ProductionError("raw byte-validation language entries are invalid")
        selected = _resolve(contract.repo_root, entry.get("selected_jsonl"), field=f"raw.{language}.selected_jsonl")
        selected_sha = _require_sha256(entry.get("selected_jsonl_sha256"), field=f"raw.{language}.selected_jsonl_sha256")
        selected_bytes = entry.get("normalized_utf8_bytes")
        selected_documents = entry.get("selected_documents")
        if not isinstance(selected_bytes, int) or selected_bytes <= 0:
            raise Qwen3ProductionError(f"raw byte count is invalid for {language}")
        if not isinstance(selected_documents, int) or selected_documents <= 0:
            raise Qwen3ProductionError(f"raw document count is invalid for {language}")
        if not selected.is_file() or sha256_file(selected) != selected_sha:
            raise Qwen3ProductionError(f"sealed raw selection drift for {language}")
    return raw


def seal_tokenized_byte_validation(
    contract: ProductionContract,
    *,
    raw_manifest_path: Path,
    preprocess_manifest_path: Path,
    output_path: Path | None = None,
) -> Path:
    """Bind the disposable tokenizer output to the sealed raw document subset.

    The generic Megatron preprocessing helper intentionally emits a compact
    manifest without artifact hashes.  This creates the strict evaluation
    manifest used by the checkpoint evaluator without modifying the generic
    tokenizer stage or accepting an unverified tokenized prefix.
    """

    raw_path = raw_manifest_path.resolve()
    raw_manifest = _load_raw_validation_manifest(contract, raw_path)
    preprocess_path = preprocess_manifest_path.resolve()
    preprocessed = _load_json(preprocess_path, label="raw byte-validation preprocess manifest")
    if preprocessed.get("format") != "megatron_gpt":
        raise Qwen3ProductionError("raw byte-validation preprocessing must emit Megatron GPT data")
    if preprocessed.get("tokenizer_type") != "HuggingFaceTokenizer" or preprocessed.get("append_eod") is not True:
        raise Qwen3ProductionError("raw byte validation requires native Qwen HuggingFace tokenization with EOD")
    tokenizer_dir = _resolve(contract.repo_root, contract.payload["data_contract"].get("tokenizer_model"), field="data_contract.tokenizer_model")
    configured_tokenizer = _resolve(preprocess_path.parent, preprocessed.get("tokenizer_model"), field="preprocess.tokenizer_model")
    expected_tokenizer_sha = _require_sha256(
        contract.payload["data_contract"].get("tokenizer_model_sha256"),
        field="data_contract.tokenizer_model_sha256",
    )
    if configured_tokenizer != tokenizer_dir or sha256_file(tokenizer_dir / "tokenizer.json") != expected_tokenizer_sha:
        raise Qwen3ProductionError("raw byte-validation tokenizer identity drift")

    raw_languages = raw_manifest["languages"]
    preprocessed_languages = preprocessed.get("languages")
    prefixes_by_language = preprocessed.get("prefixes_by_language")
    documents_per_language = preprocessed.get("documents_per_language")
    if (
        not isinstance(preprocessed_languages, list)
        or set(preprocessed_languages) != set(raw_languages)
        or not isinstance(prefixes_by_language, dict)
        or not isinstance(documents_per_language, dict)
    ):
        raise Qwen3ProductionError("raw byte-validation preprocessing language coverage drift")

    strict_prefixes: dict[str, list[str]] = {}
    strict_artifacts: dict[str, list[dict[str, Any]]] = {}
    for language in sorted(raw_languages):
        raw_entry = raw_languages[language]
        prefix_values = prefixes_by_language.get(language)
        if not isinstance(prefix_values, list) or not prefix_values:
            raise Qwen3ProductionError(f"missing raw byte-validation tokenized prefix for {language}")
        expected_documents = raw_entry["selected_documents"]
        if documents_per_language.get(language) != expected_documents:
            raise Qwen3ProductionError(f"tokenized raw document count drift for {language}")
        normalized_prefixes: list[str] = []
        language_artifacts: list[dict[str, Any]] = []
        for prefix_value in prefix_values:
            prefix = _resolve(preprocess_path.parent, prefix_value, field=f"preprocess.{language}.prefix")
            bin_path = Path(str(prefix) + ".bin")
            idx_path = Path(str(prefix) + ".idx")
            if not bin_path.is_file() or not idx_path.is_file():
                raise Qwen3ProductionError(f"missing tokenized raw byte-validation artifacts for {language}")
            rendered_prefix = str(prefix)
            normalized_prefixes.append(rendered_prefix)
            language_artifacts.append(
                {
                    "prefix": rendered_prefix,
                    "bin_sha256": sha256_file(bin_path),
                    "bin_size_bytes": bin_path.stat().st_size,
                    "idx_sha256": sha256_file(idx_path),
                    "idx_size_bytes": idx_path.stat().st_size,
                }
            )
        strict_prefixes[language] = normalized_prefixes
        strict_artifacts[language] = language_artifacts

    destination = (output_path or raw_path.parent / "tokenized_byte_validation_manifest.json").resolve()
    manifest: dict[str, Any] = {
        "schema": TOKENIZED_VALIDATION_SCHEMA,
        "run_id": contract.run_id,
        "contract_path": str(contract.path),
        "contract_sha256": contract.digest,
        "raw_validation_manifest": {"path": str(raw_path), "sha256": sha256_file(raw_path)},
        "format": "megatron_gpt",
        "tokenizer_type": "HuggingFaceTokenizer",
        "tokenizer_model": str(tokenizer_dir),
        "tokenizer_model_sha256": expected_tokenizer_sha,
        "append_eod": True,
        "languages": sorted(raw_languages),
        "splits": {
            "validation": {
                "prefixes": [prefix for language in sorted(strict_prefixes) for prefix in strict_prefixes[language]],
                "weights": [1.0 for language in sorted(strict_prefixes) for _ in strict_prefixes[language]],
                "prefixes_by_language": strict_prefixes,
                "prefix_artifacts_by_language": strict_artifacts,
                "documents_per_language": {
                    language: raw_languages[language]["selected_documents"] for language in sorted(raw_languages)
                },
            }
        },
    }
    manifest["manifest_payload_sha256"] = payload_sha256(manifest)
    _write_new_json(destination, manifest)
    return destination


def _git_value(repo_root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        check=True,
        text=True,
    )
    return completed.stdout.strip()


def create_source_lock(contract: ProductionContract, output_path: Path | None = None) -> Path:
    """Freeze source/runtime authority hashes before the first calibration job."""

    lock_path = (output_path or contract.output_root / "source_lock.json").resolve()
    if lock_path.exists():
        existing = _load_json(lock_path, label="existing source lock")
        if existing.get("contract_sha256") == contract.digest:
            verify_source_lock(lock_path)
            return lock_path
        raise Qwen3ProductionError(f"source lock already belongs to another contract: {lock_path}")
    authority = contract.payload.get("source_lock_paths")
    if not isinstance(authority, list) or not authority:
        raise Qwen3ProductionError("source_lock_paths must be a non-empty list")
    files: dict[str, str] = {}
    for raw_path in authority:
        path = _resolve(contract.repo_root, raw_path, field="source_lock_paths")
        if not path.is_file():
            raise Qwen3ProductionError(f"source lock path is not a file: {path}")
        files[str(path.relative_to(contract.repo_root))] = sha256_file(path)
    bridge_root = contract.repo_root / "external" / "Megatron-Bridge"
    payload: dict[str, Any] = {
        "schema": SOURCE_LOCK_SCHEMA,
        "run_id": contract.run_id,
        "contract_path": str(contract.path),
        "contract_sha256": contract.digest,
        "repo_git_head": _git_value(contract.repo_root, "rev-parse", "HEAD"),
        "repo_diff_sha256": hashlib.sha256(
            subprocess.run(
                ["git", "-C", str(contract.repo_root), "diff", "--binary"],
                capture_output=True,
                check=True,
            ).stdout
        ).hexdigest(),
        "bridge_git_head": _git_value(bridge_root, "rev-parse", "HEAD"),
        "files": files,
    }
    payload["source_lock_payload_sha256"] = payload_sha256(payload)
    _write_new_json(lock_path, payload)
    return lock_path


def verify_source_lock(path: Path) -> None:
    lock = _load_json(path, label="Qwen3 source lock")
    if lock.get("schema") != SOURCE_LOCK_SCHEMA:
        raise Qwen3ProductionError("unsupported Qwen3 source lock schema")
    expected = _require_sha256(lock.get("source_lock_payload_sha256"), field="source_lock_payload_sha256")
    if payload_sha256(lock, omit=("source_lock_payload_sha256",)) != expected:
        raise Qwen3ProductionError("source lock payload hash mismatch")
    repo_root = find_repo_root(path)
    files = lock.get("files")
    if not isinstance(files, dict) or not files:
        raise Qwen3ProductionError("source lock contains no source files")
    for relative, expected_sha in files.items():
        candidate = (repo_root / str(relative)).resolve()
        if not candidate.is_file() or sha256_file(candidate) != expected_sha:
            raise Qwen3ProductionError(f"source lock drift: {candidate}")


_ITERATION_LINE = re.compile(
    r"iteration\s+(?P<step>\d+)\s*/\s*(?P<limit>\d+)"
    r".*?elapsed time per iteration \(ms\):\s*(?P<elapsed>[0-9.eE+-]+)"
    r".*?lm loss:\s*(?P<loss>[0-9.eE+-]+)"
    r".*?grad norm:\s*(?P<grad>[0-9.eE+-]+)"
    r".*?number of skipped iterations:\s*(?P<skipped>\d+)"
    r".*?number of nan iterations:\s*(?P<nan>\d+)",
)
_DROP_LINE = re.compile(
    r"\[moe_token_drop\]\s+iteration\s+(?P<step>\d+)"
    r".*?dropped_assignments:\s*(?P<dropped>\d+)"
)


def _load_health_receipt(contract: ProductionContract, path: Path) -> dict[str, Any]:
    receipt = _load_json(path.resolve(), label="Qwen3 training health receipt")
    if receipt.get("schema") != TRAINING_HEALTH_SCHEMA or receipt.get("status") != "complete":
        raise Qwen3ProductionError(f"incomplete Qwen3 training health receipt: {path}")
    if receipt.get("contract_sha256") != contract.digest:
        raise Qwen3ProductionError(f"training health receipt belongs to another contract: {path}")
    expected = _require_sha256(receipt.get("receipt_payload_sha256"), field="health receipt payload SHA-256")
    if payload_sha256(receipt, omit=("receipt_payload_sha256",)) != expected:
        raise Qwen3ProductionError(f"training health receipt payload hash mismatch: {path}")
    return receipt


def verify_training_log(
    contract: ProductionContract,
    *,
    log_path: Path,
    phase: str,
    expected_start_step: int,
    expected_end_step: int,
    warmup_excluded_steps: int,
    output_path: Path,
) -> Path:
    """Turn complete rank-zero iteration/drop telemetry into a fail-closed receipt."""

    if expected_start_step < 0 or expected_end_step <= expected_start_step:
        raise Qwen3ProductionError("training-health expected step range is invalid")
    if warmup_excluded_steps < 0 or warmup_excluded_steps >= expected_end_step - expected_start_step:
        raise Qwen3ProductionError("training-health warmup exclusion is invalid")
    log_path = log_path.resolve()
    if not log_path.is_file():
        raise Qwen3ProductionError(f"missing Slurm log for training-health receipt: {log_path}")
    iterations: dict[int, dict[str, float | int]] = {}
    drops: dict[int, int] = {}
    fatal_markers: list[str] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if any(
            marker in line
            for marker in (
                "Traceback (most recent call last)",
                "CUDA out of memory",
                "NCCL error",
                "Segmentation fault",
                "terminate called after throwing",
            )
        ):
            fatal_markers.append(line[-400:])
        match = _ITERATION_LINE.search(line)
        if match:
            step = int(match.group("step"))
            if step in iterations:
                raise Qwen3ProductionError(f"duplicate rank-zero iteration telemetry for step {step}")
            values: dict[str, float | int] = {
                "limit": int(match.group("limit")),
                "elapsed_ms": float(match.group("elapsed")),
                "lm_loss": float(match.group("loss")),
                "grad_norm": float(match.group("grad")),
                "skipped": int(match.group("skipped")),
                "nan": int(match.group("nan")),
            }
            if (
                values["elapsed_ms"] <= 0
                or not math.isfinite(float(values["lm_loss"]))
                or not math.isfinite(float(values["grad_norm"]))
            ):
                raise Qwen3ProductionError(f"non-finite training telemetry at step {step}")
            iterations[step] = values
        drop_match = _DROP_LINE.search(line)
        if drop_match:
            step = int(drop_match.group("step"))
            dropped = int(drop_match.group("dropped"))
            if step in drops:
                raise Qwen3ProductionError(f"duplicate MoE routed-token-drop telemetry for step {step}")
            drops[step] = dropped
    if fatal_markers:
        raise Qwen3ProductionError("fatal marker in training log: " + fatal_markers[0])
    expected_steps = set(range(expected_start_step + 1, expected_end_step + 1))
    if set(iterations) != expected_steps:
        missing = sorted(expected_steps - set(iterations))
        unexpected = sorted(set(iterations) - expected_steps)
        raise Qwen3ProductionError(
            f"incomplete rank-zero iteration telemetry; missing={missing[:8]} unexpected={unexpected[:8]}"
        )
    if set(drops) != expected_steps:
        missing = sorted(expected_steps - set(drops))
        unexpected = sorted(set(drops) - expected_steps)
        raise Qwen3ProductionError(
            f"incomplete MoE routed-token-drop telemetry; missing={missing[:8]} unexpected={unexpected[:8]}"
        )
    if any(int(values["limit"]) != expected_end_step for values in iterations.values()):
        raise Qwen3ProductionError("training telemetry limit differs from the registered endpoint")
    if any(int(values["skipped"]) != 0 or int(values["nan"]) != 0 for values in iterations.values()):
        raise Qwen3ProductionError("training observed skipped or NaN iterations")
    if any(dropped != 0 for dropped in drops.values()):
        raise Qwen3ProductionError("training observed routed-token drops")

    tokens_per_step = int(contract.payload["token_contract"]["tokens_per_optimizer_step"])
    steady_steps = list(range(expected_start_step + warmup_excluded_steps + 1, expected_end_step + 1))
    elapsed_values = [float(iterations[step]["elapsed_ms"]) for step in steady_steps]
    total_elapsed_ms = sum(elapsed_values)
    throughput_values = [tokens_per_step * 1000.0 / elapsed for elapsed in elapsed_values]
    payload: dict[str, Any] = {
        "schema": TRAINING_HEALTH_SCHEMA,
        "status": "complete",
        "run_id": contract.run_id,
        "contract_sha256": contract.digest,
        "phase": phase,
        "log": {"path": str(log_path), "sha256": sha256_file(log_path)},
        "expected_start_step": expected_start_step,
        "expected_end_step": expected_end_step,
        "iteration_count": len(iterations),
        "tokens_per_optimizer_step": tokens_per_step,
        "warmup_excluded_steps": warmup_excluded_steps,
        "zero_skipped_steps": True,
        "zero_nan_inf": True,
        "zero_routed_token_drops": True,
        "steady_state": {
            "iterations": len(steady_steps),
            "aggregate_tokens_per_second": len(steady_steps) * tokens_per_step * 1000.0 / total_elapsed_ms,
            "median_tokens_per_second": statistics.median(throughput_values),
            "mean_elapsed_ms": statistics.fmean(elapsed_values),
            "median_elapsed_ms": statistics.median(elapsed_values),
            "minimum_tokens_per_second": min(throughput_values),
            "maximum_tokens_per_second": max(throughput_values),
        },
        "endpoint": {
            "lm_loss": float(iterations[expected_end_step]["lm_loss"]),
            "grad_norm": float(iterations[expected_end_step]["grad_norm"]),
        },
    }
    payload["receipt_payload_sha256"] = payload_sha256(payload)
    _write_new_json(output_path.resolve(), payload)
    return output_path.resolve()


def compare_throughput_receipts(
    contract: ProductionContract,
    *,
    first_path: Path,
    second_path: Path,
    output_path: Path,
) -> Path:
    """Require the two registered native-data receipts to agree before LR work."""

    first = _load_health_receipt(contract, first_path)
    second = _load_health_receipt(contract, second_path)
    expected_iters = int(contract.payload["calibration"]["throughput_train_iters"])
    if (
        first.get("phase") != "throughput512_a"
        or second.get("phase") != "throughput512_b"
        or first.get("expected_start_step") != 0
        or second.get("expected_start_step") != 0
        or first.get("expected_end_step") != expected_iters
        or second.get("expected_end_step") != expected_iters
    ):
        raise Qwen3ProductionError("throughput confirmation receipts do not match the registered A/B gate")
    first_rate = float(first["steady_state"]["aggregate_tokens_per_second"])
    second_rate = float(second["steady_state"]["aggregate_tokens_per_second"])
    if not math.isfinite(first_rate) or not math.isfinite(second_rate) or min(first_rate, second_rate) <= 0:
        raise Qwen3ProductionError("throughput confirmation has a non-finite rate")
    relative_delta = abs(first_rate - second_rate) / min(first_rate, second_rate)
    tolerance = float(contract.payload["calibration"]["throughput_relative_tolerance"])
    if relative_delta > tolerance:
        raise Qwen3ProductionError(
            f"throughput receipts disagree by {relative_delta:.2%}, above {tolerance:.2%} promotion tolerance"
        )
    payload: dict[str, Any] = {
        "schema": THROUGHPUT_GATE_SCHEMA,
        "status": "passed",
        "run_id": contract.run_id,
        "contract_sha256": contract.digest,
        "first": {"path": str(first_path.resolve()), "sha256": sha256_file(first_path.resolve()), "tokens_per_second": first_rate},
        "second": {"path": str(second_path.resolve()), "sha256": sha256_file(second_path.resolve()), "tokens_per_second": second_rate},
        "relative_delta": relative_delta,
        "relative_tolerance": tolerance,
        "confirmed_tokens_per_second": statistics.fmean((first_rate, second_rate)),
    }
    payload["receipt_payload_sha256"] = payload_sha256(payload)
    _write_new_json(output_path.resolve(), payload)
    return output_path.resolve()


def _qwen3_evaluation_recipe_overrides() -> list[str]:
    """The checkpoint evaluator must recreate the saved EP4/DP2 model exactly."""

    return [
        "mixed_precision=bf16_mixed",
        "model.tensor_model_parallel_size=1",
        "model.pipeline_model_parallel_size=1",
        "model.context_parallel_size=1",
        "model.expert_model_parallel_size=4",
        "model.expert_tensor_parallel_size=1",
        "model.sequence_parallel=false",
        "model.moe_token_dispatcher_type=flex",
        "model.moe_flex_dispatcher_backend=deepep",
        "model.moe_deepep_num_sms=20",
        "model.moe_grouped_gemm=true",
        "model.moe_permute_fusion=true",
        "model.moe_router_fusion=true",
        "model.use_transformer_engine_op_fuser=true",
        "model.use_te_activation_func=true",
        "model.moe_expert_capacity_factor=null",
        "model.moe_pad_expert_input_to_capacity=false",
        "model.moe_router_padding_for_fp8=false",
        "model.overlap_moe_expert_parallel_comm=true",
        "model.moe_shared_expert_overlap=false",
        "model.cuda_graph_impl=none",
    ]


def write_raw_byte_evaluation_spec(
    contract: ProductionContract,
    *,
    raw_manifest_path: Path,
    tokenized_manifest_path: Path,
    checkpoint_root: Path,
    checkpoint_step: int,
    output_dir: Path,
    output_path: Path,
) -> Path:
    """Freeze one Qwen checkpoint-to-common-raw-byte evaluation request."""

    if checkpoint_step <= 0:
        raise Qwen3ProductionError("raw byte-validation checkpoint step must be positive")
    raw_path = raw_manifest_path.resolve()
    _load_raw_validation_manifest(contract, raw_path)
    tokenized_path = tokenized_manifest_path.resolve()
    tokenized = _load_json(tokenized_path, label="tokenized byte-validation manifest")
    if tokenized.get("schema") != TOKENIZED_VALIDATION_SCHEMA:
        raise Qwen3ProductionError("unsupported tokenized byte-validation manifest schema")
    if tokenized.get("contract_sha256") != contract.digest:
        raise Qwen3ProductionError("tokenized byte-validation manifest belongs to another contract")
    expected_tokenized_hash = _require_sha256(
        tokenized.get("manifest_payload_sha256"), field="tokenized byte-validation payload SHA-256"
    )
    if payload_sha256(tokenized, omit=("manifest_payload_sha256",)) != expected_tokenized_hash:
        raise Qwen3ProductionError("tokenized byte-validation manifest payload hash mismatch")
    raw_link = tokenized.get("raw_validation_manifest")
    if not isinstance(raw_link, dict) or raw_link.get("path") != str(raw_path) or raw_link.get("sha256") != sha256_file(raw_path):
        raise Qwen3ProductionError("tokenized byte-validation manifest does not bind the selected raw documents")

    checkpoint_root = checkpoint_root.resolve()
    tracker = checkpoint_root / "latest_checkpointed_iteration.txt"
    if not tracker.is_file() or tracker.read_text(encoding="utf-8").strip() != str(checkpoint_step):
        raise Qwen3ProductionError("checkpoint root tracker does not identify the requested raw-byte evaluation step")
    if not checkpoint_path_for_step(checkpoint_root, checkpoint_step).is_dir():
        raise Qwen3ProductionError("checkpoint root lacks the requested raw-byte evaluation state")

    model_contract = {
        "num_layers": 33,
        "hidden_size": 1280,
        "ffn_hidden_size": 3840,
        "num_attention_heads": 20,
        "num_query_groups": 4,
        "kv_channels": 128,
        "vocab_size": 151936,
        "seq_length": 4096,
        "num_moe_experts": 128,
        "moe_layer_freq": 1,
        "moe_router_topk": 8,
        "expert_model_parallel_size": 4,
        "expert_tensor_parallel_size": 1,
    }
    tokenizer = contract.payload["data_contract"]
    payload: dict[str, Any] = {
        "schema": "stage2_qwen3_raw_byte_checkpoint_eval/v1",
        "run_id": contract.run_id,
        "contract_sha256": contract.digest,
        "recipe_name": contract.payload["model"]["recipe"],
        "recipe_overrides": _qwen3_evaluation_recipe_overrides(),
        "model_contract": model_contract,
        "output_dir": str(output_dir.resolve()),
        "checkpoint": {"root": str(checkpoint_root), "step": checkpoint_step},
        "sequence_length": 4096,
        "eval_micro_batch_size": 2,
        "tokenizer": {
            "type": "HuggingFaceTokenizer",
            "model": str(_resolve(contract.repo_root, tokenizer["tokenizer_model"], field="data_contract.tokenizer_model")),
            "model_sha256": tokenizer["tokenizer_model_sha256"],
            "vocab_size": 151936,
            "context_token_id": 151643,
            "special_token_ids": [151643],
        },
        "validation_data_manifest": {"path": str(tokenized_path), "sha256": sha256_file(tokenized_path)},
        "raw_validation_manifest": {"path": str(raw_path), "sha256": sha256_file(raw_path)},
    }
    payload["spec_payload_sha256"] = payload_sha256(payload)
    _write_new_json(output_path.resolve(), payload)
    return output_path.resolve()


def assemble_lr_probe_receipt(
    contract: ProductionContract,
    *,
    peak_lr: float,
    training_health_path: Path,
    byte_validation_path: Path,
    output_path: Path,
) -> Path:
    """Join independent training-health and byte-loss evidence for one LR probe."""

    if peak_lr not in {float(value) for value in contract.payload["calibration"]["candidate_peak_lrs"]}:
        raise Qwen3ProductionError("LR probe peak LR is not one of the registered candidates")
    health_path = training_health_path.resolve()
    health = _load_health_receipt(contract, health_path)
    expected_phase = {0.00015: "lr150", 0.0002: "lr200", 0.0003: "lr300"}[peak_lr]
    probe_steps = int(contract.payload["calibration"]["probe_train_iters"])
    if health.get("phase") != expected_phase or health.get("expected_start_step") != 0 or health.get("expected_end_step") != probe_steps:
        raise Qwen3ProductionError("training health receipt does not match this frozen LR probe")
    byte_path = byte_validation_path.resolve()
    byte_result = _load_json(byte_path, label="raw byte-validation result")
    if byte_result.get("schema") != "stage2_qwen3_byte_validation_result/v1" or byte_result.get("status") != "complete":
        raise Qwen3ProductionError("incomplete raw byte-validation result")
    if byte_result.get("contract_sha256") != contract.digest or byte_result.get("checkpoint_step") != probe_steps:
        raise Qwen3ProductionError("raw byte-validation result is not bound to this LR probe")
    expected_byte_hash = _require_sha256(byte_result.get("result_payload_sha256"), field="byte-validation result payload SHA-256")
    if payload_sha256(byte_result, omit=("result_payload_sha256",)) != expected_byte_hash:
        raise Qwen3ProductionError("raw byte-validation result payload hash mismatch")
    macro = byte_result.get("macro_bits_per_utf8_byte")
    pooled = byte_result.get("pooled_bits_per_utf8_byte")
    if not isinstance(macro, (int, float)) or not math.isfinite(float(macro)):
        raise Qwen3ProductionError("raw byte-validation macro BPB is non-finite")
    if not isinstance(pooled, (int, float)) or not math.isfinite(float(pooled)):
        raise Qwen3ProductionError("raw byte-validation pooled BPB is non-finite")
    if byte_result.get("zero_nan_inf") is not True or byte_result.get("zero_routed_token_drops") is not True:
        raise Qwen3ProductionError("raw byte-validation health gate failed")
    payload: dict[str, Any] = {
        "schema": LR_PROBE_RECEIPT_SCHEMA,
        "status": "complete",
        "run_id": contract.run_id,
        "contract_sha256": contract.digest,
        "peak_lr": peak_lr,
        "checkpoint_step": probe_steps,
        "macro_bits_per_utf8_byte": float(macro),
        "pooled_bits_per_utf8_byte": float(pooled),
        "zero_nan_inf": True,
        "zero_skipped_steps": health.get("zero_skipped_steps") is True,
        "zero_routed_token_drops": True,
        "training_health": {"path": str(health_path), "sha256": sha256_file(health_path)},
        "byte_validation": {"path": str(byte_path), "sha256": sha256_file(byte_path)},
    }
    payload["receipt_payload_sha256"] = payload_sha256(payload)
    _write_new_json(output_path.resolve(), payload)
    return output_path.resolve()


def select_lr(contract: ProductionContract, results: Mapping[float, Path], output_path: Path) -> Path:
    calibration = contract.payload["calibration"]
    candidates = [float(value) for value in calibration["candidate_peak_lrs"]]
    if set(results) != set(candidates):
        raise Qwen3ProductionError("LR selection requires exactly the three registered candidate receipts")
    observations: list[dict[str, Any]] = []
    for lr in candidates:
        result_path = results[lr].resolve()
        raw = _load_json(result_path, label=f"LR {lr:g} byte-validation result")
        if raw.get("schema") != LR_PROBE_RECEIPT_SCHEMA or raw.get("status") != "complete":
            raise Qwen3ProductionError(f"LR {lr:g} does not have a complete registered probe receipt")
        if raw.get("contract_sha256") != contract.digest:
            raise Qwen3ProductionError(f"LR {lr:g} probe receipt is not bound to this production contract")
        expected = _require_sha256(raw.get("receipt_payload_sha256"), field=f"LR {lr:g} receipt payload SHA-256")
        if payload_sha256(raw, omit=("receipt_payload_sha256",)) != expected:
            raise Qwen3ProductionError(f"LR {lr:g} probe receipt payload hash mismatch")
        if raw.get("peak_lr") != lr:
            raise Qwen3ProductionError(f"LR {lr:g} receipt peak-LR identity mismatch")
        if raw.get("checkpoint_step") != int(calibration["probe_train_iters"]):
            raise Qwen3ProductionError(f"LR {lr:g} did not evaluate the registered probe endpoint")
        macro = raw.get("macro_bits_per_utf8_byte")
        pooled = raw.get("pooled_bits_per_utf8_byte")
        if not isinstance(macro, (int, float)) or not math.isfinite(float(macro)):
            raise Qwen3ProductionError(f"LR {lr:g} has non-finite macro bits-per-byte")
        if not isinstance(pooled, (int, float)) or not math.isfinite(float(pooled)):
            raise Qwen3ProductionError(f"LR {lr:g} has non-finite pooled bits-per-byte")
        if raw.get("zero_nan_inf") is not True or raw.get("zero_skipped_steps") is not True or raw.get("zero_routed_token_drops") is not True:
            raise Qwen3ProductionError(f"LR {lr:g} failed the numerical/router health gate")
        observations.append(
            {
                "peak_lr": lr,
                "macro_bits_per_utf8_byte": float(macro),
                "pooled_bits_per_utf8_byte": float(pooled),
                "result_path": str(result_path),
                "result_sha256": sha256_file(result_path),
            }
        )
    best_value = min(row["macro_bits_per_utf8_byte"] for row in observations)
    tolerance = float(calibration["relative_tie_tolerance"])
    tied = [
        row
        for row in observations
        if (row["macro_bits_per_utf8_byte"] - best_value) / best_value <= tolerance
    ]
    selected = min(tied, key=lambda row: row["peak_lr"])
    payload: dict[str, Any] = {
        "schema": LR_RECEIPT_SCHEMA,
        "status": "selected",
        "run_id": contract.run_id,
        "contract_path": str(contract.path),
        "contract_sha256": contract.digest,
        "selection_metric": "macro_bits_per_utf8_byte",
        "relative_tie_tolerance": tolerance,
        "tie_break": "lower_peak_lr",
        "candidates": observations,
        "selected_peak_lr": selected["peak_lr"],
        "selected_macro_bits_per_utf8_byte": selected["macro_bits_per_utf8_byte"],
    }
    payload["receipt_payload_sha256"] = payload_sha256(payload)
    _write_new_json(output_path.resolve(), payload)
    return output_path.resolve()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate")
    seal = subparsers.add_parser("seal-byte-validation")
    seal.add_argument("--output-root", type=Path, default=None)
    seal_tokenized = subparsers.add_parser("seal-tokenized-byte-validation")
    seal_tokenized.add_argument("--raw-manifest", type=Path, required=True)
    seal_tokenized.add_argument("--preprocess-manifest", type=Path, required=True)
    seal_tokenized.add_argument("--output", type=Path, default=None)
    source = subparsers.add_parser("create-source-lock")
    source.add_argument("--output", type=Path, default=None)
    verify = subparsers.add_parser("verify-source-lock")
    verify.add_argument("--path", type=Path, required=True)
    health = subparsers.add_parser("verify-training-log")
    health.add_argument("--log", type=Path, required=True)
    health.add_argument("--phase", required=True)
    health.add_argument("--expected-start-step", type=int, required=True)
    health.add_argument("--expected-end-step", type=int, required=True)
    health.add_argument("--warmup-excluded-steps", type=int, required=True)
    health.add_argument("--output", type=Path, required=True)
    throughput = subparsers.add_parser("compare-throughput")
    throughput.add_argument("--first", type=Path, required=True)
    throughput.add_argument("--second", type=Path, required=True)
    throughput.add_argument("--output", type=Path, required=True)
    spec = subparsers.add_parser("write-byte-evaluation-spec")
    spec.add_argument("--raw-manifest", type=Path, required=True)
    spec.add_argument("--tokenized-manifest", type=Path, required=True)
    spec.add_argument("--checkpoint-root", type=Path, required=True)
    spec.add_argument("--checkpoint-step", type=int, required=True)
    spec.add_argument("--output-dir", type=Path, required=True)
    spec.add_argument("--output", type=Path, required=True)
    probe = subparsers.add_parser("assemble-lr-probe-receipt")
    probe.add_argument("--peak-lr", type=float, required=True)
    probe.add_argument("--training-health", type=Path, required=True)
    probe.add_argument("--byte-validation", type=Path, required=True)
    probe.add_argument("--output", type=Path, required=True)
    lr = subparsers.add_parser("select-lr")
    lr.add_argument("--lr-150", type=Path, required=True)
    lr.add_argument("--lr-200", type=Path, required=True)
    lr.add_argument("--lr-300", type=Path, required=True)
    lr.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    contract = load_contract(args.contract)
    if args.command == "validate":
        print(json.dumps({"status": "valid", "contract": str(contract.path), "sha256": contract.digest}, sort_keys=True))
    elif args.command == "seal-byte-validation":
        print(seal_raw_byte_validation(contract, args.output_root))
    elif args.command == "seal-tokenized-byte-validation":
        print(
            seal_tokenized_byte_validation(
                contract,
                raw_manifest_path=args.raw_manifest,
                preprocess_manifest_path=args.preprocess_manifest,
                output_path=args.output,
            )
        )
    elif args.command == "create-source-lock":
        print(create_source_lock(contract, args.output))
    elif args.command == "verify-source-lock":
        verify_source_lock(args.path)
        print(json.dumps({"status": "valid", "source_lock": str(args.path.resolve())}, sort_keys=True))
    elif args.command == "verify-training-log":
        print(
            verify_training_log(
                contract,
                log_path=args.log,
                phase=args.phase,
                expected_start_step=args.expected_start_step,
                expected_end_step=args.expected_end_step,
                warmup_excluded_steps=args.warmup_excluded_steps,
                output_path=args.output,
            )
        )
    elif args.command == "compare-throughput":
        print(
            compare_throughput_receipts(
                contract,
                first_path=args.first,
                second_path=args.second,
                output_path=args.output,
            )
        )
    elif args.command == "write-byte-evaluation-spec":
        print(
            write_raw_byte_evaluation_spec(
                contract,
                raw_manifest_path=args.raw_manifest,
                tokenized_manifest_path=args.tokenized_manifest,
                checkpoint_root=args.checkpoint_root,
                checkpoint_step=args.checkpoint_step,
                output_dir=args.output_dir,
                output_path=args.output,
            )
        )
    elif args.command == "assemble-lr-probe-receipt":
        print(
            assemble_lr_probe_receipt(
                contract,
                peak_lr=args.peak_lr,
                training_health_path=args.training_health,
                byte_validation_path=args.byte_validation,
                output_path=args.output,
            )
        )
    elif args.command == "select-lr":
        print(
            select_lr(
                contract,
                {0.00015: args.lr_150, 0.0002: args.lr_200, 0.0003: args.lr_300},
                args.output,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
