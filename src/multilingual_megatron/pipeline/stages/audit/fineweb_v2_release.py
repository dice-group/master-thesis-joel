#!/usr/bin/env python3
"""Fail-closed scientific release audit for the multilingual A/B-v2 data.

This is deliberately a cross-stage *audit*, not another data transformer.  It
recomputes the immutable identities emitted by source materialization,
tokenizer acquisition/training, token calibration, sampling/finalization, and
Megatron preprocessing.  Training may start only from a passing report.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from multilingual_megatron.experiments.thesis.ab_v2_spec import (
    EXPECTED_K,
    language_set_sha256,
    validate_ab_v2_spec,
)
from multilingual_megatron.pipeline.stages.sampling.fineweb_v2_policy import (
    LanguageCalibration,
    POLICY_ID,
    alpha_probabilities,
    assign_validation_reserve,
    canonical_json_sha256,
    largest_remainder_quotas,
    sha256_file,
    verify_plan_hash,
)
from multilingual_megatron.pipeline.tokenizer_sentence_contract import (
    ACQUISITION_PLAN_TOOL_ID,
    SENTENCE_SLOT_COUNTER_ID,
    SPLITTER_ID,
    sentence_slot_gate_contract,
    split_sentence_like,
    tokenizer_acquisition_target_contract,
    verify_acquisition_plan,
)
from multilingual_megatron.pipeline.stages.tokenizer_training.build_sentence_artifact import (
    AVAILABILITY_ESTIMATOR_ID,
    INTERLEAVER_ID,
    WITHIN_LANGUAGE_DRAW_ID,
)
from multilingual_megatron.pipeline.stages.tokenizer_training.sentencepiece_v2 import (
    audit_production_v2_model,
)


SCHEMA = "fineweb_ab_v2_scientific_release_audit/v1"
EXPECTED_ALPHA = 0.3
EXPECTED_DATA_SEED = 42
EXPECTED_TRAIN_TOKENS = 32_000_000_000
EXPECTED_TOKENIZER_SENTENCES = 100_000_000
EXPECTED_VOCAB_SIZE = 64_000
EXPECTED_VALIDATION_CAP = 20_000_000
EXPECTED_VALIDATION_FRACTION = 0.20
EXPECTED_VALIDATION_CANDIDATE_FRACTION = 0.30
EXPECTED_MEGATRON_DTYPE_CODE = 8  # uint16; optimal for a 64,000-piece tokenizer.
_INDEX_HEADER = b"MMIDIDX\x00\x00"
_DTYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 8, 7: 4, 8: 2}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_V1_PATH_RE = re.compile(r"(?:^|[/_\\-])(?:h100[_-]?)?ab[_-]?v1(?:$|[/_\\-])", re.I)


class ReleaseAuditError(ValueError):
    """Raised when an immutable A/B-v2 data artifact violates its contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ReleaseAuditError(message)


def _load_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ReleaseAuditError(f"missing {label}: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ReleaseAuditError(f"invalid JSON in {label}: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ReleaseAuditError(f"{label} must contain a JSON object: {path}")
    return payload


def _require_sha256(value: Any, *, field: str) -> str:
    value = str(value or "")
    if _SHA256_RE.fullmatch(value) is None:
        raise ReleaseAuditError(f"{field} must be a lowercase SHA-256")
    return value


def _verify_payload(payload: Mapping[str, Any], *, key: str, label: str) -> str:
    expected = _require_sha256(payload.get(key), field=f"{label}.{key}")
    candidate = dict(payload)
    candidate.pop(key, None)
    observed = canonical_json_sha256(candidate)
    _require(observed == expected, f"{label} payload hash mismatch")
    return expected


def _resolve_file(base: Path, value: Any, *, label: str) -> Path:
    _require(isinstance(value, str) and bool(value.strip()), f"{label} path is missing")
    path = Path(str(value))
    path = (path if path.is_absolute() else base / path).resolve()
    _require(path.is_file(), f"missing {label}: {path}")
    return path


def _under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _sealed_stat(path: Path) -> dict[str, int]:
    observed = path.lstat()
    return {
        "size": int(observed.st_size),
        "inode": int(observed.st_ino),
        "mtime_ns": int(observed.st_mtime_ns),
        "ctime_ns": int(observed.st_ctime_ns),
        "mode": int(observed.st_mode & 0o7777),
    }


def _verify_predecessor_seal_stats(
    seal: Mapping[str, Any], *, predecessor_root: Path
) -> None:
    """Ensure K12 adoption has not invalidated the predecessor's stat seal."""

    for kind, entries in (
        ("file", seal.get("files")),
        ("directory", seal.get("directories")),
    ):
        _require(isinstance(entries, dict), f"predecessor seal lacks {kind} entries")
        for relative, raw in entries.items():
            relative_path = Path(str(relative))
            path = predecessor_root / relative_path
            _require(
                not relative_path.is_absolute()
                and _under(path, predecessor_root)
                and not path.is_symlink()
                and isinstance(raw, dict),
                f"invalid predecessor sealed {kind}: {relative}",
            )
            exists = path.is_file() if kind == "file" else path.is_dir()
            _require(
                exists and _sealed_stat(path) == raw.get("stat"),
                f"predecessor sealed {kind} stat drift: {relative}",
            )
            if kind == "file" and raw.get("rehash_on_verify") is True:
                _require(
                    sha256_file(path) == raw.get("sha256"),
                    f"predecessor sealed compact file hash drift: {relative}",
                )


def _load_k12_adoption(release_root: Path) -> dict[str, Any] | None:
    """Validate the one narrow cross-root K16-to-K12 provenance exception."""

    path = release_root / "corpus" / "k12_migration" / "adoption_manifest.json"
    if not path.exists():
        return None
    payload = _load_object(path, label="K12 adoption manifest")
    _verify_payload(
        payload, key="adoption_manifest_sha256", label="K12 adoption manifest"
    )
    from multilingual_megatron.experiments.thesis.migrate_ab_v2_k12_corpus import (
        verify_completed_adoption,
    )

    _require(
        verify_completed_adoption(path) == payload,
        "K12 adoption verifier disagrees with the canonical manifest",
    )
    _require(
        payload.get("schema_version") == 1
        and payload.get("tool_id") == "fineweb_ab_v2_k12_migration_v1"
        and payload.get("status") == "complete",
        "K12 adoption manifest schema/status mismatch",
    )
    predecessor_root = Path(str(payload.get("predecessor_root", ""))).resolve()
    successor_root = Path(str(payload.get("successor_root", ""))).resolve()
    _require(successor_root == release_root, "K12 adoption belongs to another successor")
    _require(
        predecessor_root != successor_root
        and predecessor_root.is_dir()
        and payload.get("embedded_predecessor_paths_are_provenance_only") is True
        and payload.get("predecessor_inode_sharing") is False,
        "K12 adoption predecessor/path policy is invalid",
    )
    seal_meta = payload.get("predecessor_seal")
    _require(isinstance(seal_meta, dict), "K12 adoption lacks predecessor seal")
    seal_path = Path(str(seal_meta.get("path", ""))).resolve()
    _require(
        _under(seal_path, predecessor_root)
        and seal_path.is_file()
        and sha256_file(seal_path) == seal_meta.get("file_sha256"),
        "K12 adoption predecessor-seal file identity mismatch",
    )
    seal = _load_object(seal_path, label="K12 adoption predecessor seal")
    seal_payload_hash = _verify_payload(
        seal, key="seal_payload_sha256", label="K12 adoption predecessor seal"
    )
    _require(
        seal.get("status") == "sealed"
        and Path(str(seal.get("release_root", ""))).resolve() == predecessor_root
        and seal_payload_hash == seal_meta.get("seal_payload_sha256"),
        "K12 adoption predecessor seal is not valid for the declared root",
    )
    _verify_predecessor_seal_stats(seal, predecessor_root=predecessor_root)
    prefix = Path(str(payload.get("tokenizer_model_prefix_exception", ""))).resolve()
    expected_prefix = (
        predecessor_root / "corpus" / "tokenizer" / "sp_unigram_64k" / "tokenizer"
    ).resolve()
    _require(
        prefix == expected_prefix,
        "K12 adoption tokenizer model-prefix exception is not the predecessor tokenizer",
    )
    return payload


def _assert_fresh_path(
    path: Path,
    *,
    release_root: Path,
    label: str,
    allowed_predecessor_root: Path | None = None,
) -> None:
    rendered = path.resolve().as_posix()
    _require(_V1_PATH_RE.search(rendered) is None, f"{label} reuses a v1 path: {path}")
    marker = "/outputs/pipeline_runs/"
    if marker in rendered:
        _require(
            _under(path, release_root)
            or (
                allowed_predecessor_root is not None
                and _under(path, allowed_predecessor_root)
            ),
            f"{label} points to another pipeline release instead of this v2 root: {path}",
        )


def _resolve_source_artifact_for_audit(
    *,
    source_lock_dir: Path,
    raw: Mapping[str, Any],
    release_root: Path,
    label: str,
    allowed_predecessor_root: Path | None = None,
) -> tuple[Path, bool]:
    """Resolve a source artifact without letting K12 adoption read old data.

    The K12 successor retains the predecessor's immutable source-manifest
    payload, including historical absolute paths.  When such a path is the
    narrow allowed predecessor provenance exception, require an equal-hash
    successor-local mirror and return that mirror for every scientific check.
    """

    artifact_path = _resolve_file(
        source_lock_dir, raw.get("path"), label=label
    )
    _assert_fresh_path(
        artifact_path,
        release_root=release_root,
        label=label,
        allowed_predecessor_root=allowed_predecessor_root,
    )
    expected_hash = raw.get("sha256")
    _require(
        sha256_file(artifact_path) == expected_hash,
        f"{label} hash mismatch",
    )
    if (
        allowed_predecessor_root is not None
        and _under(artifact_path, allowed_predecessor_root)
    ):
        mirror = source_lock_dir / artifact_path.name
        _require(
            mirror.is_file() and not mirror.is_symlink(),
            f"{label} lacks a successor-local mirror",
        )
        _require(
            sha256_file(mirror) == expected_hash,
            f"{label} successor-local mirror hash mismatch",
        )
        return mirror.resolve(), True
    return artifact_path, False


def _cached_sha256(path: Path, cache: dict[Path, str]) -> str:
    path = path.resolve()
    observed = cache.get(path)
    if observed is None:
        observed = sha256_file(path)
        cache[path] = observed
    return observed


def _walk_path_values(value: Any, *, key: str = "") -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for child_key, child in value.items():
            joined = f"{key}.{child_key}" if key else str(child_key)
            found.extend(_walk_path_values(child, key=joined))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_walk_path_values(child, key=f"{key}[{index}]"))
    elif isinstance(value, str):
        terminal = key.rsplit(".", 1)[-1].split("[", 1)[0].lower()
        if (
            "path" in terminal
            or "prefix" in terminal
            or terminal
            in {"input_dir", "output_dir", "source_files", "tokenizer_model"}
        ):
            found.append((key, value))
    return found


_ADOPTED_PROVENANCE_PAYLOADS = frozenset(
    {
        "source_materialization",
        "pilot_bootstrap_manifest",
        "tokenizer_acquisition_plan",
        "tokenizer_bootstrap_manifest",
        "tokenizer_sentence_manifest",
        "tokenizer_training_result",
        "token_calibration",
    }
)


def _is_predecessor_provenance_path(*, label: str, field: str) -> bool:
    """Allow predecessor paths only in explicit immutable-lineage namespaces."""

    if label in _ADOPTED_PROVENANCE_PAYLOADS:
        return True
    components = [part.split("[", 1)[0] for part in field.split(".")]
    if any(
        component == "provenance"
        or component.startswith("provenance_")
        or component.endswith("_provenance")
        for component in components
    ):
        return True
    if label == "tokenization_report" and field.startswith(
        "incremental_tokenization.predecessor."
    ):
        return True
    if label == "corpus_manifest" and re.fullmatch(
        r"languages\.[^.]+\.(?:bootstrap\.(?:train|validation_reserve)\.path|"
        r"source_coverage\.report_path)",
        field,
    ):
        return True
    return False


def _audit_embedded_paths(
    payloads: Mapping[str, Mapping[str, Any]],
    *,
    release_root: Path,
    allowed_predecessor_root: Path | None = None,
) -> int:
    checked = 0
    for label, payload in payloads.items():
        for field, value in _walk_path_values(payload):
            if not value or "://" in value:
                continue
            path = Path(value)
            if path.is_absolute():
                _assert_fresh_path(
                    path,
                    release_root=release_root,
                    label=f"{label}.{field}",
                    allowed_predecessor_root=(
                        allowed_predecessor_root
                        if _is_predecessor_provenance_path(
                            label=label, field=field
                        )
                        else None
                    ),
                )
                checked += 1
            else:
                _require(
                    _V1_PATH_RE.search(value.replace("\\", "/")) is None,
                    f"{label}.{field} contains a stale v1 relative path: {value}",
                )
    return checked


def _load_language_contract(
    *, repo_root: Path, study_spec_path: Path
) -> tuple[dict[str, Any], dict[str, list[str]], dict[str, str]]:
    validate_ab_v2_spec(repo_root=repo_root, spec_path=study_spec_path)
    spec = _load_object(study_spec_path, label="study specification")
    raw_sets = spec.get("language_sets")
    _require(isinstance(raw_sets, dict), "study specification lacks language_sets")
    language_sets: dict[str, list[str]] = {}
    file_hashes: dict[str, str] = {}
    for k in EXPECTED_K:
        tier = f"K{k}"
        entry = raw_sets.get(tier) if isinstance(raw_sets, dict) else None
        _require(isinstance(entry, dict), f"study specification lacks {tier}")
        path = _resolve_file(repo_root, entry.get("path"), label=f"{tier} language map")
        payload = _load_object(path, label=f"{tier} language map")
        group = payload.get("0")
        _require(
            isinstance(group, dict) and isinstance(group.get("languages"), list),
            f"invalid {tier} map",
        )
        languages = [str(value) for value in group["languages"]]
        _require(
            len(languages) == k and len(set(languages)) == k,
            f"invalid {tier} cardinality",
        )
        _require(
            language_set_sha256(languages) == entry.get("sha256"),
            f"{tier} membership hash mismatch",
        )
        language_sets[tier] = languages
        file_hashes[tier] = sha256_file(path)
    return spec, language_sets, file_hashes


def _audit_source_materialization(
    *,
    repo_root: Path,
    release_root: Path,
    spec: Mapping[str, Any],
    allowed_predecessor_root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    path = (
        release_root / "corpus" / "source_lock" / "source_materialization_manifest.json"
    )
    manifest = _load_object(path, label="source materialization manifest")
    payload_hash = _verify_payload(
        manifest, key="manifest_sha256", label="source materialization manifest"
    )
    source_lock = _resolve_file(
        repo_root, manifest.get("source_lock_path"), label="source lock"
    )
    _require(
        sha256_file(source_lock) == manifest.get("source_lock_sha256"),
        "source-lock file hash mismatch",
    )
    spec_ref = spec.get("data_policy", {}).get("source_lock", {})
    expected_source_lock = _resolve_file(
        repo_root, spec_ref.get("path"), label="spec source lock"
    )
    _require(
        source_lock == expected_source_lock,
        "materialized source lock differs from the study spec",
    )
    _require(
        manifest.get("source_lock_sha256") == spec_ref.get("sha256"),
        "source-lock hash differs from the study spec",
    )
    source_payload = _load_object(source_lock, label="source lock")
    _require(
        manifest.get("source_lock_id") == "fineweb2_v2_1_1", "unexpected source-lock ID"
    )
    revisions = manifest.get("dataset_revisions")
    _require(isinstance(revisions, dict), "source manifest lacks dataset revisions")
    _require(
        revisions.get("fineweb2")
        == source_payload.get("non_english_corpus", {}).get("dataset_revision")
        and revisions.get("fineweb")
        == source_payload.get("english_corpus", {}).get("dataset_revision"),
        "materialized dataset revisions differ from the source lock",
    )
    artifacts = manifest.get("artifacts")
    _require(
        isinstance(artifacts, dict)
        and set(artifacts) == {"inventory", "rehydration_weights"},
        "source artifact set is incomplete",
    )
    resolved_artifact_paths: dict[str, str] = {}
    predecessor_provenance_artifacts: list[str] = []
    for name, raw in artifacts.items():
        _require(isinstance(raw, dict), f"source artifact {name} is invalid")
        artifact_path, predecessor_provenance = _resolve_source_artifact_for_audit(
            source_lock_dir=path.parent,
            raw=raw,
            release_root=release_root,
            label=f"source artifact {name}",
            allowed_predecessor_root=allowed_predecessor_root,
        )
        resolved_artifact_paths[name] = str(artifact_path)
        if predecessor_provenance:
            predecessor_provenance_artifacts.append(name)
    return manifest, {
        "manifest_file_sha256": sha256_file(path),
        "manifest_payload_sha256": payload_hash,
        "source_lock_sha256": manifest["source_lock_sha256"],
        "artifact_count": len(artifacts),
        "resolved_artifact_paths": resolved_artifact_paths,
        "predecessor_provenance_artifacts": predecessor_provenance_artifacts,
    }


def _audit_materialized_inventory_selection(
    *,
    inventory_path: Path,
    k50_languages: Sequence[str],
    k200_languages: Sequence[str],
) -> dict[str, Any]:
    """Reproduce the K200 top-150 selection from the acquired inventory.

    The committed language audit was derived from a frozen local snapshot, while
    production reads the independently pinned FineWeb2 inventory materialized by
    the source-lock job.  Recomputing the ranking here proves that those two
    immutable inputs induce the same language/script panel.
    """

    _require(len(k50_languages) == 50, "materialized-inventory audit requires K50")
    _require(len(k200_languages) == 200, "materialized-inventory audit requires K200")
    _require(
        list(k200_languages[:50]) == list(k50_languages),
        "K200 does not begin with the exact ordered K50 panel",
    )
    atlas_iso = {value.split("_", 1)[0] for value in k50_languages}
    representative_by_iso: dict[str, dict[str, Any]] = {}
    with inventory_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            subset = str(row.get("subset", ""))
            if row.get("split") != "train" or subset.endswith("_removed"):
                continue
            iso = str(row.get("code", ""))
            script = str(row.get("script", ""))
            _require(
                iso and script and subset == f"{iso}_{script}",
                f"invalid inventory row: {subset}",
            )
            try:
                words = int(float(str(row.get("words", ""))))
                documents = int(float(str(row.get("documents", ""))))
            except ValueError:
                # Match the frozen selection procedure: rows without numeric
                # train availability cannot participate in the ranking.
                continue
            if words <= 0 or documents <= 0:
                continue
            candidate = {
                "subset": subset,
                "code": iso,
                "script": script,
                "words": words,
                "documents": documents,
            }
            current = representative_by_iso.get(iso)
            if current is None or (words, documents, subset) > (
                int(current["words"]),
                int(current["documents"]),
                str(current["subset"]),
            ):
                representative_by_iso[iso] = candidate

    ranked = [row for iso, row in representative_by_iso.items() if iso not in atlas_iso]
    ranked.sort(
        key=lambda row: (
            -int(row["documents"]),
            -int(row["words"]),
            str(row["subset"]),
        )
    )
    selected = ranked[:150]
    _require(
        len(selected) == 150,
        "materialized inventory has fewer than 150 K50-external languages",
    )
    selected_subsets = [str(row["subset"]) for row in selected]
    _require(
        list(k200_languages[50:]) == selected_subsets,
        "materialized production inventory does not reproduce the frozen K200 top-150",
    )
    _require(
        len({str(row["code"]) for row in selected}) == 150,
        "materialized top-150 contains more than one script for an ISO language",
    )
    return {
        "inventory_file_sha256": sha256_file(inventory_path),
        "representative_iso_language_count": len(representative_by_iso),
        "excluded_k50_iso_language_count": len(atlas_iso),
        "added_language_count": len(selected),
        "ordered_added_languages_sha256": canonical_json_sha256(selected_subsets),
        "minimum_selected_train_documents": min(
            int(row["documents"]) for row in selected
        ),
        "cutoff_language": selected_subsets[-1],
        "cutoff_train_documents": int(selected[-1]["documents"]),
    }


def _recount_tokenizer_bootstrap_slots(
    *, path: Path, language: str, max_sentence_chars: int
) -> dict[str, int]:
    """Independently recount exact train slots for the scientific release audit."""

    documents = 0
    unique_sentences = 0
    rehydrated_slots = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            label = f"tokenizer acquisition/{language}/train.jsonl:{line_number}"
            _require(bool(line.strip()), f"blank row in {label}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ReleaseAuditError(f"invalid JSON row in {label}") from exc
            _require(isinstance(row, dict), f"non-object row in {label}")
            lineage = row.get("lineage")
            _require(
                row.get("language") == language
                and row.get("artifact_role") == "train"
                and isinstance(lineage, dict)
                and lineage.get("subset") == language
                and lineage.get("split") == "train",
                f"non-train/language row in {label}",
            )
            text = row.get("text")
            multiplier = lineage.get("rehydration_multiplier")
            _require(
                isinstance(text, str)
                and bool(text.strip())
                and isinstance(multiplier, int)
                and not isinstance(multiplier, bool)
                and multiplier >= 1,
                f"invalid text or rehydration multiplier in {label}",
            )
            sentence_count = sum(
                1
                for _ in split_sentence_like(
                    text,
                    max_chars=max_sentence_chars,
                )
            )
            _require(sentence_count > 0, f"zero sentence slots in {label}")
            documents += 1
            unique_sentences += sentence_count
            rehydrated_slots += sentence_count * multiplier
    _require(documents > 0, f"empty tokenizer acquisition train file: {language}")
    return {
        "train_documents": documents,
        "unique_train_sentences": unique_sentences,
        "rehydrated_train_sentence_slots": rehydrated_slots,
    }


def _audit_bootstrap_split_rows(
    *,
    path: Path,
    language: str,
    split: str,
    candidate_fraction: float,
) -> dict[str, int]:
    """Independently verify the deterministic candidate/train row contract."""

    if split not in {"train", "validation_reserve"}:
        raise AssertionError(f"unsupported bootstrap split audit: {split}")
    documents = 0
    train_multiplier_total = 0
    with path.open("r", encoding="utf-8", errors="strict") as handle:
        for line_number, line in enumerate(handle, start=1):
            where = f"{path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ReleaseAuditError(f"invalid JSON in bootstrap split row: {where}") from exc
            _require(isinstance(row, dict), f"bootstrap split row is not an object: {where}")
            document_id = row.get("document_id")
            lineage = row.get("lineage")
            _require(
                isinstance(document_id, str) and bool(document_id),
                f"bootstrap split row lacks document_id: {where}",
            )
            _require(
                row.get("language") == language and isinstance(lineage, dict),
                f"bootstrap split row language/lineage mismatch: {where}",
            )
            _require(
                row.get("artifact_role") == split and lineage.get("split") == split,
                f"bootstrap split row role mismatch: {where}",
            )
            multiplier = lineage.get("rehydration_multiplier")
            train_multiplier = lineage.get("train_rehydration_multiplier")
            _require(
                isinstance(multiplier, int)
                and not isinstance(multiplier, bool)
                and multiplier >= 1,
                f"bootstrap row has invalid rehydration multiplier: {where}",
            )
            _require(
                isinstance(train_multiplier, int)
                and not isinstance(train_multiplier, bool)
                and train_multiplier >= 1,
                f"bootstrap row lacks a positive preserved train multiplier: {where}",
            )
            expected_candidate = assign_validation_reserve(
                document_id=document_id,
                seed=EXPECTED_DATA_SEED,
                validation_fraction=candidate_fraction,
            )
            _require(
                expected_candidate == (split == "validation_reserve"),
                f"bootstrap row violates seed-42 validation candidate membership: {where}",
            )
            if split == "validation_reserve":
                _require(
                    multiplier == 1,
                    f"validation candidate row is rehydrated: {where}",
                )
            else:
                _require(
                    multiplier == train_multiplier,
                    f"train row does not preserve its rehydration multiplier: {where}",
                )
            documents += 1
            train_multiplier_total += train_multiplier
    return {
        "documents": documents,
        "preserved_train_multiplier_total": train_multiplier_total,
    }


def _audit_bootstrap(
    *,
    root: Path,
    label: str,
    languages: Sequence[str],
    source_lock_sha256: str,
    language_map_file_sha256: str,
    rehydration_weights_sha256: str,
    expected_sampling_plan: tuple[str, str] | None = None,
    expected_acquisition_plan: tuple[str, str] | None = None,
    tokenizer_acquisition_plan: Mapping[str, Any] | None = None,
    require_incremental: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    summary_path = root / "bootstrap_summary.json"
    manifest_path = root / "bootstrap_manifest.json"
    summary = _load_object(summary_path, label=f"{label} bootstrap summary")
    manifest = _load_object(manifest_path, label=f"{label} bootstrap manifest")
    summary_hash = _verify_payload(
        summary, key="summary_sha256", label=f"{label} bootstrap summary"
    )
    manifest_hash = _verify_payload(
        manifest, key="manifest_sha256", label=f"{label} bootstrap manifest"
    )
    _require(
        summary.get("tool_id") == "fineweb_ab_v2_bootstrap_v1",
        f"{label} bootstrap tool ID mismatch",
    )
    _require(
        summary.get("languages") == list(languages),
        f"{label} bootstrap language ordering mismatch",
    )
    _require(
        summary.get("bootstrap_manifest_payload_sha256") == manifest_hash,
        f"{label} summary/manifest mismatch",
    )
    entries = manifest.get("languages")
    _require(
        isinstance(entries, dict) and set(entries) == set(languages),
        f"{label} bootstrap coverage mismatch",
    )
    provenance = manifest.get("provenance")
    _require(isinstance(provenance, dict), f"{label} bootstrap lacks provenance")
    _require(
        provenance.get("source_lock_sha256") == source_lock_sha256,
        f"{label} source-lock lineage mismatch",
    )
    _require(
        provenance.get("language_map_sha256") == language_map_file_sha256,
        f"{label} language-map lineage mismatch",
    )
    _require(
        provenance.get("rehydration_weights_sha256") == rehydration_weights_sha256,
        f"{label} rehydration lineage mismatch",
    )
    sampling_file, sampling_payload = expected_sampling_plan or (None, None)
    acquisition_file, acquisition_payload = expected_acquisition_plan or (None, None)
    _require(
        (expected_acquisition_plan is None)
        == (tokenizer_acquisition_plan is None),
        f"{label} exact acquisition plan/audit inputs are incomplete",
    )
    if tokenizer_acquisition_plan is not None:
        _require(
            verify_acquisition_plan(tokenizer_acquisition_plan),
            f"{label} tokenizer acquisition plan is invalid",
        )
        _require(
            acquisition_payload == tokenizer_acquisition_plan.get("plan_sha256"),
            f"{label} tokenizer acquisition payload identity mismatch",
        )
    _require(
        provenance.get("sampling_plan_file_sha256") == sampling_file,
        f"{label} sampling-plan file lineage mismatch",
    )
    _require(
        provenance.get("sampling_plan_payload_sha256") == sampling_payload,
        f"{label} sampling-plan payload lineage mismatch",
    )
    _require(
        provenance.get("tokenizer_acquisition_plan_file_sha256") == acquisition_file,
        f"{label} acquisition-plan file lineage mismatch",
    )
    _require(
        provenance.get("tokenizer_acquisition_plan_payload_sha256")
        == acquisition_payload,
        f"{label} acquisition-plan payload lineage mismatch",
    )
    if require_incremental:
        _require(
            provenance.get("incremental_mode") == "verified_full_deterministic_rebuild",
            f"{label} is not a verified full rebuild",
        )

    expected_report_hashes = summary.get("report_payload_sha256")
    _require(
        isinstance(expected_report_hashes, dict)
        and set(expected_report_hashes) == set(languages),
        f"{label} report coverage mismatch",
    )
    complete_sources = 0
    retained_split_bytes = 0
    retained_split_hashes: dict[str, dict[str, str]] = {}
    hash_cache: dict[Path, str] = {}
    tokenizer_slot_quota_total = 0
    tokenizer_slot_actual_total = 0
    tokenizer_true_exhausted_languages: list[str] = []
    candidate_documents_total = 0
    candidate_train_multiplier_total = 0
    for language in languages:
        entry = entries[language]
        _require(
            isinstance(entry, dict), f"{label}/{language} manifest entry is invalid"
        )
        acquisition = entry.get("acquisition")
        _require(
            isinstance(acquisition, dict), f"{label}/{language} lacks acquisition proof"
        )
        _require(
            acquisition.get("report_path") == f"{language}/bootstrap_report.json"
            and entry.get("train", {}).get("path") == f"{language}/train.jsonl"
            and entry.get("validation_reserve", {}).get("path")
            == f"{language}/validation_reserve.jsonl",
            f"{label}/{language} uses non-canonical or external bootstrap paths",
        )
        report_path = _resolve_file(
            root, acquisition.get("report_path"), label=f"{label}/{language} report"
        )
        _require(
            _under(report_path, root),
            f"{label}/{language} report escapes its v2 bootstrap root",
        )
        report = _load_object(report_path, label=f"{label}/{language} report")
        report_hash = _verify_payload(
            report, key="report_payload_sha256", label=f"{label}/{language} report"
        )
        _require(
            report_hash
            == expected_report_hashes[language]
            == acquisition.get("report_payload_sha256"),
            f"{label}/{language} report identity mismatch",
        )
        _require(
            report.get("status") == "complete",
            f"{label}/{language} report is incomplete",
        )
        run_config = report.get("run_config")
        settings = run_config.get("settings") if isinstance(run_config, dict) else None
        legacy_fraction = (
            settings.get("validation_fraction") if isinstance(settings, dict) else None
        )
        candidate_fraction = (
            settings.get("validation_candidate_fraction")
            if isinstance(settings, dict)
            else None
        )
        candidate_contract = (
            run_config.get("validation_candidate_contract")
            if isinstance(run_config, dict)
            else None
        )
        _require(
            isinstance(run_config, dict)
            and run_config.get("language") == language
            and isinstance(settings, dict)
            and settings.get("seed") == EXPECTED_DATA_SEED
            and isinstance(legacy_fraction, (int, float))
            and not isinstance(legacy_fraction, bool)
            and isinstance(candidate_fraction, (int, float))
            and not isinstance(candidate_fraction, bool)
            and float(legacy_fraction) == EXPECTED_VALIDATION_CANDIDATE_FRACTION
            and float(candidate_fraction) == EXPECTED_VALIDATION_CANDIDATE_FRACTION
            and float(legacy_fraction) == float(candidate_fraction),
            f"{label}/{language} seed/candidate-fraction contract mismatch",
        )
        _require(
            candidate_contract
            == {
                "membership_namespace": "validation-reserve-v1",
                "excluded_from_tokenizer_training": True,
                "unused_candidates_return_to_model_training_selection_pool": True,
                "preserved_train_rehydration_multiplier": True,
            },
            f"{label}/{language} validation candidate contract mismatch",
        )
        counts = report.get("counts")
        _require(
            isinstance(counts, dict) and counts.get("train_validation_overlap") == 0,
            f"{label}/{language} split overlap is nonzero",
        )
        hashes = report.get("hashes")
        _require(isinstance(hashes, dict), f"{label}/{language} lacks split-ID hashes")
        for name in (
            "unique_source_ids_sha256",
            "unique_train_ids_sha256",
            "unique_validation_ids_sha256",
        ):
            _require_sha256(hashes.get(name), field=f"{label}/{language}.{name}")
        _require(
            hashes["unique_train_ids_sha256"] != hashes["unique_validation_ids_sha256"],
            f"{label}/{language} train/validation ID hashes unexpectedly match",
        )
        outputs = report.get("outputs")
        _require(isinstance(outputs, dict), f"{label}/{language} lacks output lineage")
        retained_split_hashes[language] = {}
        resolved_splits: dict[str, Path] = {}
        for split in ("train.jsonl", "validation_reserve.jsonl", "calibration.jsonl"):
            raw_output = outputs.get(split)
            _require(isinstance(raw_output, dict), f"{label}/{language} lacks {split}")
            if split != "calibration.jsonl":
                manifest_output = entry[
                    "train" if split == "train.jsonl" else "validation_reserve"
                ]
                _require(
                    manifest_output.get("sha256") == raw_output.get("sha256"),
                    f"{label}/{language}/{split} manifest hash mismatch",
                )
            split_path = _verify_relative_artifact(
                base=report_path.parent,
                raw=raw_output,
                label=f"{label}/{language}/{split}",
                hash_cache=hash_cache,
            )
            expected_path = (root / language / split).resolve()
            _require(
                split_path == expected_path and _under(split_path, root),
                f"{label}/{language}/{split} escapes its canonical v2 bootstrap path",
            )
            retained_split_bytes += split_path.stat().st_size
            retained_split_hashes[language][split] = str(raw_output["sha256"])
            resolved_splits[split] = split_path
        train_row_audit = _audit_bootstrap_split_rows(
            path=resolved_splits["train.jsonl"],
            language=language,
            split="train",
            candidate_fraction=float(candidate_fraction),
        )
        candidate_row_audit = _audit_bootstrap_split_rows(
            path=resolved_splits["validation_reserve.jsonl"],
            language=language,
            split="validation_reserve",
            candidate_fraction=float(candidate_fraction),
        )
        candidate_documents_total += candidate_row_audit["documents"]
        candidate_train_multiplier_total += candidate_row_audit[
            "preserved_train_multiplier_total"
        ]
        _require(
            train_row_audit["preserved_train_multiplier_total"]
            >= train_row_audit["documents"],
            f"{label}/{language} train multiplier audit is invalid",
        )
        targets = report.get("targets")
        _require(isinstance(targets, dict), f"{label}/{language} lacks target audit")
        if tokenizer_acquisition_plan is not None:
            try:
                expected_target = tokenizer_acquisition_target_contract(
                    plan=tokenizer_acquisition_plan,
                    plan_file_sha256=str(acquisition_file),
                    language=language,
                )
            except ValueError as exc:
                raise ReleaseAuditError(
                    f"{label}/{language} acquisition target contract is invalid"
                ) from exc
            _require(
                run_config.get("tokenizer_sentence_acquisition_target")
                == expected_target,
                f"{label}/{language} acquisition target lineage mismatch",
            )
            gate_contract = expected_target["sentence_slot_gate"]
            splitter = gate_contract["splitter"]
            recount = _recount_tokenizer_bootstrap_slots(
                path=resolved_splits["train.jsonl"],
                language=language,
                max_sentence_chars=int(splitter["max_sentence_chars"]),
            )
            required_slots = int(
                expected_target["required_rehydrated_sentence_slots"]
            )
            actual_slots = int(recount["rehydrated_train_sentence_slots"])
            shortfall_slots = max(0, required_slots - actual_slots)
            source_exhausted = targets.get("source_exhausted")
            _require(
                isinstance(source_exhausted, bool),
                f"{label}/{language} true-source exhaustion flag is invalid",
            )
            expected_gate = {
                "counter_id": SENTENCE_SLOT_COUNTER_ID,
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
                "true_pinned_source_exhausted": source_exhausted,
                "true_source_exhausted_repetition_allowed": bool(
                    source_exhausted and shortfall_slots > 0
                ),
                "artificial_pool_cycling_forbidden": True,
            }
            _require(
                counts.get("unique_train_documents")
                == recount["train_documents"],
                f"{label}/{language} exact train-document recount drifted",
            )
            _require(
                counts.get("unique_train_sentences")
                == recount["unique_train_sentences"],
                f"{label}/{language} exact unique-sentence recount drifted",
            )
            _require(
                counts.get("rehydrated_train_sentence_slots") == actual_slots,
                f"{label}/{language} exact rehydrated-slot recount drifted",
            )
            _require(
                targets.get("tokenizer_sentence_slot_gate") == expected_gate,
                f"{label}/{language} exact tokenizer sentence-slot gate drifted",
            )
            _require(
                acquisition.get("tokenizer_sentence_slot_gate") == expected_gate,
                f"{label}/{language} manifest sentence-slot gate drifted",
            )
            _require(
                shortfall_slots == 0 or source_exhausted,
                f"{label}/{language} has a non-exhausted tokenizer slot shortfall",
            )
            tokenizer_slot_quota_total += required_slots
            tokenizer_slot_actual_total += actual_slots
            if source_exhausted:
                tokenizer_true_exhausted_languages.append(language)
        complete = bool(
            targets.get("source_exhausted")
            or targets.get("pinned_inventory_exhausted")
        )
        _require(
            bool(acquisition.get("complete_source_scan")) == complete,
            f"{label}/{language} complete-source proof mismatch",
        )
        complete_sources += int(complete)
    audit = {
        "manifest_payload_sha256": manifest_hash,
        "summary_payload_sha256": summary_hash,
        "language_count": len(languages),
        "complete_source_count": complete_sources,
        "split_overlap_count": 0,
        "retained_split_file_count": 3 * len(languages),
        "retained_split_bytes": retained_split_bytes,
        "retained_split_artifact_set_sha256": canonical_json_sha256(
            retained_split_hashes
        ),
        "retained_split_files_hash_verified": True,
        "validation_candidate_contract": {
            "candidate_fraction": EXPECTED_VALIDATION_CANDIDATE_FRACTION,
            "final_target_fraction": EXPECTED_VALIDATION_FRACTION,
            "seed": EXPECTED_DATA_SEED,
            "candidate_documents": candidate_documents_total,
            "preserved_train_multiplier_total": candidate_train_multiplier_total,
            "rows_independently_verified": True,
        },
    }
    if tokenizer_acquisition_plan is not None:
        audit["tokenizer_sentence_slot_gate"] = {
            "counter_id": SENTENCE_SLOT_COUNTER_ID,
            "required_rehydrated_sentence_slots": tokenizer_slot_quota_total,
            "actual_rehydrated_sentence_slots": tokenizer_slot_actual_total,
            "true_source_exhausted_language_count": len(
                tokenizer_true_exhausted_languages
            ),
            "true_source_exhausted_languages": tokenizer_true_exhausted_languages,
            "non_exhausted_shortfall_count": 0,
            "independent_train_jsonl_recount": True,
        }
    return (
        manifest,
        summary,
        audit,
    )


def _audit_acquisition_plan(
    *,
    path: Path,
    languages: Sequence[str],
    language_map_hash: str,
    pilot_summary_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    plan = _load_object(path, label="tokenizer acquisition plan")
    _require(
        verify_acquisition_plan(plan),
        "tokenizer acquisition plan hash/schema/status is invalid",
    )
    _require(
        plan.get("tool_id") == ACQUISITION_PLAN_TOOL_ID,
        "tokenizer acquisition tool ID mismatch",
    )
    _require(
        plan.get("test_mode") is False,
        "production tokenizer acquisition plan is in test mode",
    )
    _require(
        plan.get("target_sentence_count") == EXPECTED_TOKENIZER_SENTENCES,
        "tokenizer acquisition target is not 100M",
    )
    _require(
        plan.get("alpha") == EXPECTED_ALPHA and plan.get("seed") == EXPECTED_DATA_SEED,
        "tokenizer acquisition alpha/seed mismatch",
    )
    _require(
        plan.get("acquisition_safety_margin") == 1.1,
        "tokenizer acquisition safety margin mismatch",
    )
    _require(
        plan.get("ordered_languages") == list(languages)
        and plan.get("language_count") == len(languages),
        "tokenizer acquisition languages mismatch",
    )
    inputs = plan.get("inputs", {})
    _require(
        inputs.get("language_map", {}).get("sha256") == language_map_hash,
        "tokenizer acquisition K200 map mismatch",
    )
    _require(
        inputs.get("pilot_bootstrap_summary", {}).get("sha256")
        == sha256_file(pilot_summary_path),
        "tokenizer acquisition pilot-summary mismatch",
    )
    mixture = plan.get("mixture")
    _require(
        isinstance(mixture, dict)
        and mixture.get("availability_estimator_id") == AVAILABILITY_ESTIMATOR_ID
        and mixture.get("rehydration_affects_language_level_probability") is False,
        "tokenizer acquisition language mixture uses the wrong availability rule",
    )
    splitter = plan.get("splitter")
    _require(
        isinstance(splitter, dict)
        and isinstance(splitter.get("max_sentence_chars"), int)
        and not isinstance(splitter.get("max_sentence_chars"), bool),
        "tokenizer acquisition splitter contract is invalid",
    )
    expected_gate = sentence_slot_gate_contract(
        max_chars=int(splitter["max_sentence_chars"])
    )
    gate = plan.get("expanded_pool_gate")
    _require(
        gate == expected_gate
        and gate.get("counter_id") == SENTENCE_SLOT_COUNTER_ID,
        "tokenizer acquisition expanded-pool gate drifted",
    )
    raw_languages = plan.get("languages")
    _require(
        isinstance(raw_languages, dict) and set(raw_languages) == set(languages),
        "tokenizer acquisition quota coverage mismatch",
    )
    probabilities: dict[str, float] = {}
    quotas: dict[str, int] = {}
    for language in languages:
        raw = raw_languages[language]
        _require(
            isinstance(raw, dict), f"tokenizer acquisition entry is invalid: {language}"
        )
        probability = float(raw.get("alpha_probability", 0.0))
        quota = int(raw.get("planned_sentence_count", 0))
        acquisition = raw.get("acquisition")
        availability = raw.get("sentence_availability")
        _require(
            probability > 0 and math.isfinite(probability) and quota > 0,
            f"invalid tokenizer quota: {language}",
        )
        _require(
            isinstance(acquisition, dict)
            and acquisition.get("required_rehydrated_sentence_slots") == quota,
            f"tokenizer acquisition target/quota mismatch: {language}",
        )
        _require(
            isinstance(availability, dict)
            and availability.get("rehydration_used_in_language_level_availability")
            is False,
            f"rehydration leaked into tokenizer q_l: {language}",
        )
        probabilities[language] = probability
        quotas[language] = quota
    _require(
        math.isclose(
            math.fsum(probabilities.values()), 1.0, rel_tol=0.0, abs_tol=1e-12
        ),
        "tokenizer acquisition probabilities do not sum to one",
    )
    _require(
        sum(quotas.values()) == EXPECTED_TOKENIZER_SENTENCES,
        "tokenizer sentence quotas do not sum to 100M",
    )
    _require(
        quotas == largest_remainder_quotas(EXPECTED_TOKENIZER_SENTENCES, probabilities),
        "tokenizer sentence quotas are not the frozen largest-remainder allocation",
    )
    return plan, {
        "file_sha256": sha256_file(path),
        "payload_sha256": plan["plan_sha256"],
        "language_count": len(languages),
        "quota_total": sum(quotas.values()),
        "sentence_slot_counter_id": SENTENCE_SLOT_COUNTER_ID,
        "exact_expanded_pool_gate_verified": True,
    }


def _audit_sentence_artifact(
    *,
    manifest_path: Path,
    sentence_path: Path,
    acquisition_path: Path,
    acquisition_plan: Mapping[str, Any],
    tokenizer_bootstrap_summary_path: Path,
    languages: Sequence[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = _load_object(manifest_path, label="tokenizer sentence manifest")
    manifest_hash = _verify_payload(
        manifest, key="manifest_sha256", label="tokenizer sentence manifest"
    )
    _require(
        manifest.get("tool_id") == "tokenizer_sentence_artifact_v1"
        and manifest.get("status") == "complete"
        and manifest.get("test_mode") is False,
        "tokenizer sentence artifact is not a complete production artifact",
    )
    _require(
        manifest.get("target_sentence_count") == EXPECTED_TOKENIZER_SENTENCES
        and manifest.get("realized_sentence_count") == EXPECTED_TOKENIZER_SENTENCES
        and manifest.get("language_count") == len(languages),
        "tokenizer sentence total/language count mismatch",
    )
    _require(
        manifest.get("alpha") == EXPECTED_ALPHA
        and manifest.get("seed") == EXPECTED_DATA_SEED,
        "tokenizer sentence alpha/seed mismatch",
    )
    algorithms = manifest.get("algorithms", {})
    _require(
        algorithms.get("splitter", {}).get("id") == SPLITTER_ID,
        "tokenizer sentence splitter mismatch",
    )
    _require(
        algorithms.get("within_language_draw", {}).get("id") == WITHIN_LANGUAGE_DRAW_ID,
        "tokenizer within-language draw mismatch",
    )
    _require(
        algorithms.get("interleaver", {}).get("id") == INTERLEAVER_ID,
        "tokenizer interleaver mismatch",
    )
    quota_rule = algorithms.get("quota", {})
    _require(
        quota_rule.get("availability_estimator_id") == AVAILABILITY_ESTIMATOR_ID
        and quota_rule.get("rehydration_affects_language_level_probability") is False,
        "tokenizer sentence q_l contract mismatch",
    )
    inputs = manifest.get("inputs", {})
    plan_input = inputs.get("tokenizer_sentence_acquisition_plan")
    _require(
        isinstance(plan_input, dict)
        and plan_input.get("file_sha256") == sha256_file(acquisition_path)
        and plan_input.get("payload_sha256") == acquisition_plan.get("plan_sha256"),
        "tokenizer sentence acquisition-plan lineage mismatch",
    )
    _require(
        inputs.get("bootstrap_train_manifest", {}).get("sha256")
        == sha256_file(tokenizer_bootstrap_summary_path),
        "tokenizer sentence expanded-bootstrap lineage mismatch",
    )
    _require(
        inputs.get("validation_files_opened") is False,
        "tokenizer training opened validation data",
    )
    output = manifest.get("output")
    _require(
        isinstance(output, dict), "tokenizer sentence manifest lacks output identity"
    )
    _require(
        _resolve_file(
            manifest_path.parent, output.get("path"), label="tokenizer sentence JSONL"
        )
        == sentence_path.resolve(),
        "tokenizer sentence output path mismatch",
    )
    _require(
        sentence_path.stat().st_size == output.get("size_bytes"),
        "tokenizer sentence file size mismatch",
    )
    _require(
        sha256_file(sentence_path) == output.get("sha256"),
        "tokenizer sentence file hash mismatch",
    )
    _require(
        output.get("sentence_count") == EXPECTED_TOKENIZER_SENTENCES,
        "tokenizer sentence output count mismatch",
    )
    raw_languages = manifest.get("languages")
    _require(
        isinstance(raw_languages, dict) and set(raw_languages) == set(languages),
        "tokenizer sentence language coverage mismatch",
    )
    repeated = 0
    for language in languages:
        raw = raw_languages[language]
        gate = raw.get("expanded_pool_gate") if isinstance(raw, dict) else None
        _require(
            isinstance(gate, dict), f"tokenizer sentence pool gate missing: {language}"
        )
        _require(
            gate.get("status")
            in {"sufficient", "true_source_exhausted_repetition_required"},
            f"artificial tokenizer cycling detected: {language}",
        )
        _require(
            gate.get("artificial_cycle_forbidden") is True,
            f"tokenizer cycling gate drifted: {language}",
        )
        _require(
            raw.get("planned_sentence_count") == raw.get("realized_sentence_count"),
            f"tokenizer quota not realized: {language}",
        )
        repeated += int(raw.get("repeated_sentence_count", 0))
    totals = manifest.get("totals", {})
    _require(
        totals.get("planned_sentence_count")
        == totals.get("realized_sentence_count")
        == EXPECTED_TOKENIZER_SENTENCES,
        "tokenizer sentence totals drifted",
    )
    _require(
        totals.get("repeated_sentence_count") == repeated,
        "tokenizer repeated-sentence accounting mismatch",
    )
    return manifest, {
        "manifest_file_sha256": sha256_file(manifest_path),
        "manifest_payload_sha256": manifest_hash,
        "sentence_jsonl_sha256": output["sha256"],
        "sentence_count": EXPECTED_TOKENIZER_SENTENCES,
        "true_source_exhaustion_repeats": repeated,
    }


def _audit_tokenizer(
    *,
    tokenizer_root: Path,
    sentence_path: Path,
    sentence_manifest: Mapping[str, Any],
    expected_model_prefix: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    result_path = tokenizer_root / "tokenizer_training_result.json"
    model_path = tokenizer_root / "tokenizer.model"
    result = _load_object(result_path, label="tokenizer training result")
    _require(
        result.get("schema_version") == 2
        and result.get("production_v2", {}).get("enabled") is True,
        "tokenizer is not a production-v2 training result",
    )
    _require(
        result.get("mode") == "train_unigram"
        and result.get("tokenizer_type") == "SentencePieceTokenizer",
        "tokenizer implementation/model type mismatch",
    )
    _require(
        result.get("vocab_size")
        == EXPECTED_VOCAB_SIZE
        == result.get("requested_vocab_size"),
        "tokenizer vocabulary is not 64K",
    )
    source = result.get("production_v2", {}).get("source_artifact")
    _require(
        isinstance(source, dict), "tokenizer result lacks sentence-source identity"
    )
    _require(
        Path(str(source.get("path", ""))).resolve() == sentence_path.resolve(),
        "tokenizer used a different sentence file",
    )
    _require(
        source.get("sha256") == sentence_manifest.get("output", {}).get("sha256"),
        "tokenizer sentence hash lineage mismatch",
    )
    _require(
        source.get("sentence_count") == EXPECTED_TOKENIZER_SENTENCES,
        "tokenizer source sentence count mismatch",
    )
    model_hash = sha256_file(model_path)
    _require(
        result.get("tokenizer_model_sha256") == model_hash,
        "tokenizer model hash mismatch",
    )
    num_threads = int(result.get("num_threads", 0))
    _require(num_threads > 0, "tokenizer result has invalid thread count")
    try:
        effective = audit_production_v2_model(
            model_path,
            expected_vocab_size=EXPECTED_VOCAB_SIZE,
            expected_num_threads=num_threads,
            expected_model_prefix=str(
                (
                    expected_model_prefix
                    if expected_model_prefix is not None
                    else tokenizer_root / "tokenizer"
                ).resolve()
            ),
        )
    except SystemExit as exc:
        raise ReleaseAuditError(
            f"SentencePiece effective-config audit failed: {exc}"
        ) from exc
    _require(
        result.get("effective_config_sha256")
        == effective.get("effective_config_sha256"),
        "tokenizer effective-config hash mismatch",
    )
    return result, {
        "result_file_sha256": sha256_file(result_path),
        "model_sha256": model_hash,
        "effective_config_sha256": effective["effective_config_sha256"],
        "vocab_size": EXPECTED_VOCAB_SIZE,
        "dtype_code_required_by_megatron": EXPECTED_MEGATRON_DTYPE_CODE,
    }


def _audit_calibration(
    *,
    path: Path,
    languages: Sequence[str],
    tokenizer_hash: str,
    source_manifest: Mapping[str, Any],
    pilot_summary_path: Path,
    pilot_manifest_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    calibration = _load_object(path, label="token calibration")
    artifact_hash = _verify_payload(
        calibration, key="artifact_sha256", label="token calibration"
    )
    _require(
        calibration.get("schema_version") == 1
        and calibration.get("tool_id") == "fineweb_ab_v2_token_calibration_v1"
        and calibration.get("status") == "complete",
        "token calibration schema/status mismatch",
    )
    raw_languages = calibration.get("languages")
    _require(
        isinstance(raw_languages, dict) and set(raw_languages) == set(languages),
        "token calibration language coverage mismatch",
    )
    provenance = calibration.get("provenance")
    _require(isinstance(provenance, dict), "token calibration lacks provenance")
    _require(
        provenance.get("tokenizer_model_sha256") == tokenizer_hash,
        "calibration tokenizer lineage mismatch",
    )
    _require(
        provenance.get("source_lock_sha256")
        == source_manifest.get("source_lock_sha256"),
        "calibration source-lock lineage mismatch",
    )
    inventory = source_manifest.get("artifacts", {}).get("inventory", {})
    _require(
        provenance.get("fineweb2_inventory_sha256") == inventory.get("sha256"),
        "calibration inventory lineage mismatch",
    )
    _require(
        provenance.get("bootstrap_summary_file_sha256")
        == sha256_file(pilot_summary_path),
        "calibration pilot summary lineage mismatch",
    )
    _require(
        provenance.get("bootstrap_manifest_file_sha256")
        == sha256_file(pilot_manifest_path),
        "calibration pilot manifest lineage mismatch",
    )
    tokenizer = provenance.get("tokenizer")
    _require(
        isinstance(tokenizer, dict)
        and tokenizer.get("implementation") == "sentencepiece"
        and tokenizer.get("model_type") == "unigram"
        and tokenizer.get("vocab_size") == EXPECTED_VOCAB_SIZE
        and {
            key: tokenizer.get(key) for key in ("unk_id", "bos_id", "eos_id", "pad_id")
        }
        == {"unk_id": 0, "bos_id": 1, "eos_id": 2, "pad_id": 3},
        "calibration tokenizer contract mismatch",
    )
    audit = calibration.get("audit")
    _require(
        isinstance(audit, dict)
        and audit.get("expected_language_count") == len(languages)
        and audit.get("observed_language_count") == len(languages)
        and audit.get("calibration_sample_seed") == EXPECTED_DATA_SEED
        and audit.get("target_validation_fraction")
        == EXPECTED_VALIDATION_FRACTION
        and audit.get("all_samples_unique_train_originals") is True
        and audit.get("coverage_complete") is True,
        "calibration audit contract mismatch",
    )
    language_audits = calibration.get("language_audits")
    _require(
        isinstance(language_audits, dict)
        and set(language_audits) == set(languages),
        "calibration per-language audit coverage mismatch",
    )
    for language, raw in raw_languages.items():
        _require(
            isinstance(raw, dict)
            and int(raw.get("calibration_documents", 0)) > 0
            and int(raw.get("calibration_tokens", 0)) > 0
            and int(raw.get("calibration_rehydrated_tokens", 0)) > 0
            and math.isclose(
                float(raw.get("validation_fraction", -1)),
                EXPECTED_VALIDATION_FRACTION,
                rel_tol=0.0,
                abs_tol=0.0,
            ),
            f"invalid token calibration: {language}",
        )
        language_audit = language_audits.get(language)
        _require(
            isinstance(language_audit, dict)
            and language_audit.get("validation_contract")
            == {
                "candidate_reserve_fraction": (
                    EXPECTED_VALIDATION_CANDIDATE_FRACTION
                ),
                "target_token_fraction": EXPECTED_VALIDATION_FRACTION,
                "unused_candidates_return_to_model_training_selection_pool": True,
                "candidate_reserve_excluded_from_tokenizer_training": True,
            },
            f"invalid calibration validation contract: {language}",
        )
    return calibration, {
        "file_sha256": sha256_file(path),
        "payload_sha256": artifact_hash,
        "language_count": len(languages),
        "sample_seed": EXPECTED_DATA_SEED,
    }


def _audit_sampling_plan(
    *,
    path: Path,
    language_sets: Mapping[str, Sequence[str]],
    language_map_hashes: Mapping[str, str],
    calibration_path: Path,
    calibration: Mapping[str, Any],
    source_manifest_path: Path,
    source_manifest: Mapping[str, Any],
    tokenizer_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    plan = _load_object(path, label="sampling plan")
    _require(verify_plan_hash(plan), "sampling-plan payload hash mismatch")
    _require(plan.get("policy_id") == POLICY_ID, "sampling-plan policy ID mismatch")
    _require(
        plan.get("sampling_seed") == EXPECTED_DATA_SEED,
        "sampling-plan document seed mismatch",
    )
    _require(plan.get("alpha") == EXPECTED_ALPHA, "sampling-plan alpha mismatch")
    _require(
        plan.get("train_tokens_per_set") == EXPECTED_TRAIN_TOKENS,
        "sampling-plan target is not 32B per K",
    )
    _require(
        plan.get("validation_cap_tokens") == EXPECTED_VALIDATION_CAP,
        "sampling-plan validation cap mismatch",
    )
    _require(
        plan.get("availability_contract")
        == {
            "validation_rule": "min(validation_cap_tokens, floor(validation_fraction * estimated_unique_tokens))",
            "train_unique_rule": "estimated_unique_tokens - validation_target_tokens",
            "candidate_reserve_affects_availability": False,
        },
        "sampling-plan cap-aware availability contract mismatch",
    )
    tiers = plan.get("tiers")
    _require(
        isinstance(tiers, dict) and set(tiers) == set(language_sets),
        "sampling-plan K tiers mismatch",
    )
    physical = plan.get("physical_pool")
    _require(
        isinstance(physical, dict) and set(physical) == set(language_sets["K200"]),
        "sampling-plan physical-pool coverage mismatch",
    )
    maximum_quota = {language: 0 for language in language_sets["K200"]}
    tier_totals: dict[str, int] = {}
    for tier, expected_languages in language_sets.items():
        raw = tiers[tier]
        _require(isinstance(raw, dict), f"sampling-plan {tier} is invalid")
        _require(
            raw.get("languages") == list(expected_languages),
            f"sampling-plan {tier} membership/order mismatch",
        )
        _require(
            raw.get("language_set_sha256") == language_set_sha256(expected_languages),
            f"sampling-plan {tier} membership hash mismatch",
        )
        _require(
            raw.get("alpha") == EXPECTED_ALPHA
            and raw.get("availability_basis")
            == "estimated_train_tokens_after_fineweb2_rehydration",
            f"sampling-plan {tier} availability contract mismatch",
        )
        probabilities = raw.get("probabilities")
        availability = raw.get("availability_tokens")
        exposures = raw.get("target_exposure_tokens")
        _require(
            isinstance(availability, dict)
            and set(availability) == set(expected_languages),
            f"sampling-plan {tier} availability coverage mismatch",
        )
        _require(
            isinstance(probabilities, dict)
            and set(probabilities) == set(expected_languages),
            f"sampling-plan {tier} probability coverage mismatch",
        )
        _require(
            isinstance(exposures, dict) and set(exposures) == set(expected_languages),
            f"sampling-plan {tier} exposure coverage mismatch",
        )
        _require(
            math.isclose(
                math.fsum(float(value) for value in probabilities.values()),
                1.0,
                rel_tol=0.0,
                abs_tol=1e-12,
            ),
            f"sampling-plan {tier} probabilities do not sum to one",
        )
        recomputed_probabilities = alpha_probabilities(
            {language: int(availability[language]) for language in expected_languages},
            alpha=EXPECTED_ALPHA,
        )
        _require(
            all(
                math.isclose(
                    float(probabilities[language]),
                    recomputed_probabilities[language],
                    rel_tol=0.0,
                    abs_tol=1e-15,
                )
                for language in expected_languages
            ),
            f"sampling-plan {tier} probabilities are not n_l^0.3",
        )
        _require(
            all(
                int(availability[language])
                == int(physical[language]["estimated_train_rehydrated_tokens"])
                for language in expected_languages
            ),
            f"sampling-plan {tier} availability differs from the shared physical calibration",
        )
        target = sum(int(value) for value in exposures.values())
        _require(
            raw.get("target_train_tokens") == EXPECTED_TRAIN_TOKENS
            and target == EXPECTED_TRAIN_TOKENS,
            f"sampling-plan {tier} exposure does not sum exactly to 32B",
        )
        _require(
            exposures
            == largest_remainder_quotas(
                EXPECTED_TRAIN_TOKENS,
                {key: float(value) for key, value in probabilities.items()},
            ),
            f"sampling-plan {tier} exposure is not largest-remainder exact",
        )
        tier_totals[tier] = target
        for language, quota in exposures.items():
            maximum_quota[language] = max(maximum_quota[language], int(quota))
    for language, raw in physical.items():
        _require(
            isinstance(raw, dict), f"sampling-plan physical pool is invalid: {language}"
        )
        _require(
            raw.get("requested_max_tier_tokens") == maximum_quota[language],
            f"physical-pool max quota mismatch: {language}",
        )
        raw_calibration = raw.get("calibration")
        _require(
            isinstance(raw_calibration, dict)
            and raw_calibration.get("language") == language,
            f"physical-pool calibration is missing: {language}",
        )
        try:
            language_calibration = LanguageCalibration(**raw_calibration)
            language_calibration.validate()
        except (TypeError, ValueError) as exc:
            raise ReleaseAuditError(
                f"physical-pool calibration is invalid: {language}"
            ) from exc
        estimated_unique = language_calibration.estimated_unique_tokens
        estimated_validation = (
            language_calibration.estimated_validation_unique_tokens_for_cap(
                EXPECTED_VALIDATION_CAP
            )
        )
        estimated_train_unique = (
            language_calibration.estimated_train_unique_tokens_for_cap(
                EXPECTED_VALIDATION_CAP
            )
        )
        estimated_train_rehydrated = (
            language_calibration.estimated_train_rehydrated_tokens_for_cap(
                EXPECTED_VALIDATION_CAP
            )
        )
        estimated_train_documents = (
            language_calibration.estimated_train_documents_for_cap(
                EXPECTED_VALIDATION_CAP
            )
        )
        _require(
            raw.get("estimated_unique_tokens") == estimated_unique
            and raw.get("estimated_validation_unique_tokens")
            == estimated_validation
            and raw.get("validation_target_tokens") == estimated_validation
            and raw.get("estimated_train_unique_tokens") == estimated_train_unique
            and raw.get("estimated_train_rehydrated_tokens")
            == estimated_train_rehydrated
            and raw.get("estimated_train_documents") == estimated_train_documents
            and math.isclose(
                float(raw.get("estimated_train_fraction", -1.0)),
                estimated_train_unique / float(estimated_unique),
                rel_tol=1e-15,
                abs_tol=0.0,
            ),
            f"physical-pool cap-aware availability estimate mismatch: {language}",
        )
        available = int(raw.get("estimated_train_rehydrated_tokens", 0))
        target = int(raw.get("physical_target_tokens", 0))
        _require(
            target == min(maximum_quota[language], available) and target > 0,
            f"physical-pool target mismatch: {language}",
        )
        _require(
            raw.get("training_repeat_required") == (maximum_quota[language] > target),
            f"physical-pool repeat flag mismatch: {language}",
        )

    provenance = plan.get("provenance")
    _require(isinstance(provenance, dict), "sampling plan lacks provenance")
    expected = {
        "calibration_sha256": sha256_file(calibration_path),
        "calibration_payload_sha256": calibration.get("artifact_sha256"),
        "source_manifest_file_sha256": sha256_file(source_manifest_path),
        "source_manifest_payload_sha256": source_manifest.get("manifest_sha256"),
        "tokenizer_model_sha256": sha256_file(tokenizer_path),
        "language_map_file_sha256": dict(language_map_hashes),
    }
    for field, value in expected.items():
        _require(
            provenance.get(field) == value,
            f"sampling-plan provenance mismatch: {field}",
        )
    return plan, {
        "file_sha256": sha256_file(path),
        "payload_sha256": plan["plan_sha256"],
        "exact_exposure_tokens_by_tier": tier_totals,
        "physical_language_count": len(physical),
        "repeat_required_language_count": sum(
            bool(raw["training_repeat_required"]) for raw in physical.values()
        ),
    }


def _verify_relative_artifact(
    *, base: Path, raw: Any, label: str, hash_cache: dict[Path, str]
) -> Path:
    _require(isinstance(raw, dict), f"{label} must be an artifact object")
    path = _resolve_file(base, raw.get("path"), label=label)
    expected_hash = _require_sha256(raw.get("sha256"), field=f"{label}.sha256")
    expected_size = raw.get("size_bytes")
    if expected_size is None:
        expected_size = raw.get("bytes")
    if expected_size is not None:
        _require(path.stat().st_size == expected_size, f"{label} size mismatch")
    observed = _cached_sha256(path, hash_cache)
    _require(observed == expected_hash, f"{label} hash mismatch")
    return path


def _create_original_id_index(path: Path) -> sqlite3.Connection:
    """Create a bounded-memory, disk-backed split-disjointness index."""

    connection = sqlite3.connect(path)
    connection.executescript(
        """
        PRAGMA journal_mode = DELETE;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = FILE;
        PRAGMA cache_size = -65536;
        CREATE TABLE original_ids (
            original_document_id TEXT PRIMARY KEY,
            split TEXT NOT NULL CHECK(split IN ('train', 'validation'))
        ) WITHOUT ROWID;
        """
    )
    return connection


def _register_original_id(
    connection: sqlite3.Connection,
    *,
    original_document_id: str,
    split: str,
    label: str,
) -> None:
    """Fail on either a duplicate within one split or train/validation overlap."""

    try:
        connection.execute(
            "INSERT INTO original_ids(original_document_id, split) VALUES (?, ?)",
            (original_document_id, split),
        )
    except sqlite3.IntegrityError as exc:
        previous = connection.execute(
            "SELECT split FROM original_ids WHERE original_document_id = ?",
            (original_document_id,),
        ).fetchone()
        previous_split = str(previous[0]) if previous is not None else "unknown"
        if previous_split != split:
            raise ReleaseAuditError(
                "finalized train/validation original_document_id overlap: "
                f"{original_document_id} ({previous_split} and {split})"
            ) from exc
        raise ReleaseAuditError(
            f"{label} repeats original_document_id in non-atomic groups: "
            f"{original_document_id}"
        ) from exc


def _audit_finalized_split_artifact(
    *,
    base: Path,
    raw: Any,
    label: str,
    hash_cache: dict[Path, str],
    language: str,
    split: str,
    tokenizer_sha256: str,
    original_id_index: sqlite3.Connection,
) -> tuple[Path, dict[str, int]]:
    """Hash and independently recount a finalized split in one streaming pass."""

    _require(split in {"train", "validation"}, f"unsupported finalized split: {split}")
    _require(isinstance(raw, dict), f"{label} must be an artifact object")
    path = _resolve_file(base, raw.get("path"), label=label)
    expected_hash = _require_sha256(raw.get("sha256"), field=f"{label}.sha256")
    expected_size = raw.get("size_bytes", raw.get("bytes"))
    if expected_size is not None:
        _require(path.stat().st_size == expected_size, f"{label} size mismatch")

    digest = hashlib.sha256()
    emitted_documents = 0
    emitted_tokens = 0
    selected_original_documents = 0
    unique_original_tokens = 0
    reclaimed_original_documents = 0
    reclaimed_unique_tokens = 0
    reclaimed_emitted_documents = 0
    reclaimed_emitted_tokens = 0
    current_original: str | None = None
    current_multiplier = 0
    current_token_count = 0
    current_reclaimed = False
    current_replicas = 0

    def finish_group() -> None:
        if current_original is None:
            return
        _require(
            current_replicas == current_multiplier,
            f"{label} has incomplete/non-atomic replicas for {current_original}",
        )

    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            digest.update(raw_line)
            where = f"{path}:{line_number}"
            try:
                row = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ReleaseAuditError(f"invalid finalized split JSON: {where}") from exc
            _require(isinstance(row, dict), f"finalized split row is not an object: {where}")
            lineage = row.get("lineage")
            tokenization = row.get("ab_v2_tokenization")
            original = row.get("original_document_id")
            _require(
                row.get("language") == language
                and isinstance(lineage, dict)
                and isinstance(tokenization, dict)
                and isinstance(original, str)
                and bool(original),
                f"finalized split row lineage/language mismatch: {where}",
            )
            multiplier = lineage.get("rehydration_multiplier")
            train_multiplier = lineage.get("train_rehydration_multiplier")
            replica_index = lineage.get("rehydration_replica_index")
            token_count = tokenization.get("token_count_including_eod")
            _require(
                isinstance(multiplier, int)
                and not isinstance(multiplier, bool)
                and multiplier >= 1
                and isinstance(train_multiplier, int)
                and not isinstance(train_multiplier, bool)
                and train_multiplier >= 1
                and isinstance(replica_index, int)
                and not isinstance(replica_index, bool)
                and replica_index >= 0
                and isinstance(token_count, int)
                and not isinstance(token_count, bool)
                and token_count > 0,
                f"finalized split row multiplier/token metadata is invalid: {where}",
            )
            _require(
                tokenization.get("append_eod") is True
                and tokenization.get("tokenizer_model_sha256") == tokenizer_sha256,
                f"finalized split row tokenizer identity mismatch: {where}",
            )
            is_candidate = assign_validation_reserve(
                document_id=original,
                seed=EXPECTED_DATA_SEED,
                validation_fraction=EXPECTED_VALIDATION_CANDIDATE_FRACTION,
            )
            reclaimed = lineage.get("validation_candidate_reclaimed") is True
            if split == "validation":
                _require(
                    is_candidate
                    and not reclaimed
                    and "validation_candidate_reclaimed" not in lineage
                    and row.get("artifact_role") == "validation_reserve"
                    and lineage.get("split") == "validation_reserve"
                    and multiplier == 1
                    and replica_index == 0,
                    f"final validation row violates the candidate contract: {where}",
                )
            elif reclaimed:
                _require(
                    is_candidate
                    and row.get("artifact_role") == "train"
                    and lineage.get("split") == "train"
                    and lineage.get("validation_candidate_original_split")
                    == "validation_reserve"
                    and multiplier == train_multiplier,
                    f"reclaimed train row violates the candidate contract: {where}",
                )
            else:
                _require(
                    not is_candidate
                    and "validation_candidate_reclaimed" not in lineage
                    and "validation_candidate_original_split" not in lineage
                    and row.get("artifact_role") == "train"
                    and lineage.get("split") == "train"
                    and multiplier == train_multiplier,
                    f"ordinary train row violates candidate membership: {where}",
                )

            if original != current_original:
                finish_group()
                _register_original_id(
                    original_id_index,
                    original_document_id=original,
                    split=split,
                    label=label,
                )
                current_original = original
                current_multiplier = multiplier
                current_token_count = token_count
                current_reclaimed = reclaimed
                current_replicas = 0
                selected_original_documents += 1
                unique_original_tokens += token_count
                if reclaimed:
                    reclaimed_original_documents += 1
                    reclaimed_unique_tokens += token_count
            else:
                _require(
                    multiplier == current_multiplier
                    and token_count == current_token_count
                    and reclaimed == current_reclaimed,
                    f"finalized split replica metadata drifted: {where}",
                )
            _require(
                replica_index == current_replicas,
                f"finalized split replica ordering drifted: {where}",
            )
            expected_document_id = (
                original
                if replica_index == 0
                else f"{original}#rehydration-{replica_index:04d}"
            )
            _require(
                row.get("document_id") == expected_document_id,
                f"finalized split replica document ID drifted: {where}",
            )
            current_replicas += 1
            emitted_documents += 1
            emitted_tokens += token_count
            if reclaimed:
                reclaimed_emitted_documents += 1
                reclaimed_emitted_tokens += token_count
    finish_group()
    observed_hash = digest.hexdigest()
    _require(observed_hash == expected_hash, f"{label} hash mismatch")
    hash_cache[path] = observed_hash
    return path, {
        "emitted_documents": emitted_documents,
        "emitted_tokens": emitted_tokens,
        "selected_original_documents": selected_original_documents,
        "unique_original_tokens": unique_original_tokens,
        "reclaimed_original_documents": reclaimed_original_documents,
        "reclaimed_unique_tokens": reclaimed_unique_tokens,
        "reclaimed_emitted_documents": reclaimed_emitted_documents,
        "reclaimed_emitted_tokens": reclaimed_emitted_tokens,
    }


def _audit_corpus_release(
    *,
    release_dir: Path,
    languages: Sequence[str],
    plan_path: Path,
    plan: Mapping[str, Any],
    production_manifest_path: Path,
    production_manifest: Mapping[str, Any],
    tokenizer_path: Path,
    hash_cache: dict[Path, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = release_dir / "corpus_manifest.json"
    hash_manifest_path = release_dir / "hash_manifest.json"
    manifest = _load_object(manifest_path, label="corpus manifest")
    manifest_hash = _verify_payload(
        manifest, key="manifest_sha256", label="corpus manifest"
    )
    _require(
        manifest.get("release_id") == "fineweb_ab_v2_finalized"
        and manifest.get("ready") is True
        and manifest.get("release_status") == "ready",
        "corpus release is not ready",
    )
    _require(
        all(not values for values in manifest.get("blocking_languages", {}).values()),
        "corpus release still has blocking languages",
    )
    selection = manifest.get("selection_contract")
    _require(isinstance(selection, dict), "corpus release lacks selection contract")
    _require(
        selection.get("max_train_shortfall_fraction") == 0.0,
        "corpus release permits a physical-pool shortfall",
    )
    _require(
        selection.get("train_rehydration") == "all_declared_replicas_are_atomic"
        and selection.get("validation_rehydration") == "forbidden"
        and selection.get("validation_candidate_reserve")
        == {
            "declared_fraction": EXPECTED_VALIDATION_CANDIDATE_FRACTION,
            "final_target_fraction": EXPECTED_VALIDATION_FRACTION,
            "selection_order": "final_validation_before_train",
            "unused_candidate_policy": (
                "reclassify_to_train_with_preserved_train_multiplier"
            ),
            "preserved_train_multiplier_field": (
                "lineage.train_rehydration_multiplier"
            ),
        },
        "corpus validation candidate/reclamation contract mismatch",
    )
    _require(
        selection.get("sampling_seed") == EXPECTED_DATA_SEED
        and selection.get("priority")
        == "ascending_sha256(sampling_seed, split_namespace, original_document_id)"
        and selection.get("selection_namespaces")
        == {
            "train": "physical-train-document-selection-v1",
            "validation": "validation-panel-document-selection-v1",
            "validation_reserve_membership": "validation-reserve-v1",
        },
        "corpus document-selection seed/namespace contract mismatch",
    )
    disjoint = selection.get("train_validation_disjointness")
    _require(
        isinstance(disjoint, dict)
        and disjoint.get("original_document_id_overlap") == 0,
        "corpus release lacks exact split-disjointness proof",
    )
    inputs = manifest.get("inputs", {})
    _require(
        inputs.get("sampling_plan", {}).get("file_sha256") == sha256_file(plan_path),
        "corpus sampling-plan file lineage mismatch",
    )
    _require(
        inputs.get("sampling_plan", {}).get("payload_sha256")
        == plan.get("plan_sha256"),
        "corpus sampling-plan payload lineage mismatch",
    )
    _require(
        inputs.get("bootstrap_manifest", {}).get("sha256")
        == sha256_file(production_manifest_path),
        "corpus production-bootstrap lineage mismatch",
    )
    _require(
        inputs.get("bootstrap_manifest", {}).get("provenance")
        == production_manifest.get("provenance"),
        "corpus production-bootstrap provenance mismatch",
    )
    tokenizer_hash = sha256_file(tokenizer_path)
    _require(
        inputs.get("tokenizer_model", {}).get("sha256") == tokenizer_hash
        and inputs.get("tokenizer_model", {}).get("vocabulary_size")
        == EXPECTED_VOCAB_SIZE,
        "corpus tokenizer identity mismatch",
    )

    raw_languages = manifest.get("languages")
    _require(
        isinstance(raw_languages, dict) and set(raw_languages) == set(languages),
        "corpus language coverage mismatch",
    )
    total_physical = 0
    total_validation = 0
    total_original_ids = 0
    for language in languages:
        raw = raw_languages[language]
        _require(isinstance(raw, dict), f"invalid corpus entry: {language}")
        coverage = raw.get("source_coverage")
        _require(
            isinstance(coverage, dict), f"corpus source coverage missing: {language}"
        )
        bootstrap = raw.get("bootstrap")
        _require(
            isinstance(bootstrap, dict)
            and set(bootstrap) == {"train", "validation_reserve"},
            f"corpus bootstrap audit incomplete: {language}",
        )
        train = raw.get("train")
        validation = raw.get("validation")
        _require(
            isinstance(train, dict) and isinstance(validation, dict),
            f"corpus split entry missing: {language}",
        )
        target = int(plan["physical_pool"][language]["physical_target_tokens"])
        _require(
            train.get("status") == "ready" and train.get("target_tokens") == target,
            f"corpus train target/status mismatch: {language}",
        )
        _require(
            train.get("shortfall_tokens") == 0
            and train.get("shortfall_fraction") == 0.0,
            f"corpus train pool is underfilled: {language}",
        )
        selected = int(train.get("selected_tokens", -1))
        _require(
            selected >= target and train.get("overshoot_tokens") == selected - target,
            f"corpus whole-document train accounting mismatch: {language}",
        )
        _require(
            train.get("max_allowed_shortfall_fraction") == 0.0,
            f"corpus train shortfall tolerance drifted: {language}",
        )
        _verify_relative_artifact(
            base=release_dir,
            raw=train.get("unigram_counts"),
            label=f"corpus unigram {language}",
            hash_cache=hash_cache,
        )
        _require(
            validation.get("status") == "ready"
            and validation.get("quota_exact") is True
            and validation.get("never_rehydrated") is True,
            f"validation is not exact/unrehydrated: {language}",
        )
        _require(
            validation.get("shortfall_tokens") == 0
            and validation.get("target_rule")
            == "min(20,000,000, floor(0.20 * exact_unique_language_tokens))",
            f"validation target contract mismatch: {language}",
        )
        _require(
            validation.get("target_fraction") == EXPECTED_VALIDATION_FRACTION
            and validation.get("candidate_fraction")
            == EXPECTED_VALIDATION_CANDIDATE_FRACTION
            and validation.get("candidate_adequate") is True,
            f"validation candidate/final fraction contract mismatch: {language}",
        )
        validation_target = int(validation.get("target_tokens", -1))
        if bool(validation.get("complete_source_scan")):
            unique = raw.get("exact_unique_language_tokens_including_eod")
            _require(
                isinstance(unique, int) and unique > 0,
                f"complete validation inventory lacks exact U: {language}",
            )
            expected_validation = min(EXPECTED_VALIDATION_CAP, unique // 5)
        else:
            _require(
                validation.get("cap_proven_from_observed_lower_bound") is True,
                f"validation cap is not proven: {language}",
            )
            expected_validation = EXPECTED_VALIDATION_CAP
        _require(
            validation_target == expected_validation,
            f"validation quota is not the ATLAS rule: {language}",
        )
        validation_selected = int(validation.get("selected_tokens", -1))
        _require(
            validation_selected >= validation_target
            and validation.get("overshoot_tokens")
            == validation_selected - validation_target,
            f"validation whole-document accounting mismatch: {language}",
        )
        # Rebuild split membership independently from the finalized JSONL files.
        # SQLite keeps the proof exact without retaining millions of document IDs
        # in RAM.  Its primary key rejects duplicates within a split and any
        # original ID that appears in both train and validation.  Do not place
        # this disposable index under ``corpus``: a prior passing audit seals
        # that tree read-only, while a rerun must remain a pure read of it.
        # ``TemporaryDirectory`` honours TMPDIR, which the Slurm recipe routes
        # to scratch/node-local storage.
        with tempfile.TemporaryDirectory(
            prefix=f".fineweb-v2-split-audit-{language}-",
        ) as temporary_index_dir:
            original_id_index = _create_original_id_index(
                Path(temporary_index_dir) / "original_ids.sqlite3"
            )
            try:
                _train_path, train_recount = _audit_finalized_split_artifact(
                    base=release_dir,
                    raw=train.get("output"),
                    label=f"corpus train {language}",
                    hash_cache=hash_cache,
                    language=language,
                    split="train",
                    tokenizer_sha256=tokenizer_hash,
                    original_id_index=original_id_index,
                )
                _validation_path, validation_recount = (
                    _audit_finalized_split_artifact(
                        base=release_dir,
                        raw=validation.get("output"),
                        label=f"corpus validation {language}",
                        hash_cache=hash_cache,
                        language=language,
                        split="validation",
                        tokenizer_sha256=tokenizer_hash,
                        original_id_index=original_id_index,
                    )
                )
            finally:
                original_id_index.close()
        _require(
            train_recount["emitted_tokens"] == selected
            and train_recount["emitted_documents"] == train.get("emitted_documents")
            and train_recount["selected_original_documents"]
            == train.get("selected_original_documents"),
            f"corpus train output recount mismatch: {language}",
        )
        _require(
            validation_recount["emitted_tokens"] == validation_selected
            and validation_recount["emitted_documents"]
            == validation.get("emitted_documents")
            and validation_recount["selected_original_documents"]
            == validation.get("selected_original_documents"),
            f"corpus validation output recount mismatch: {language}",
        )
        total_original_ids += int(train_recount["selected_original_documents"])
        total_original_ids += int(validation_recount["selected_original_documents"])
        candidate = raw.get("validation_candidate_reserve")
        _require(
            isinstance(candidate, dict)
            and candidate.get("status") == "adequate"
            and candidate.get("candidate_adequate") is True
            and candidate.get("selection_precedes_train_selection") is True
            and candidate.get("declared_candidate_fraction")
            == EXPECTED_VALIDATION_CANDIDATE_FRACTION
            and candidate.get("final_validation_target_fraction")
            == EXPECTED_VALIDATION_FRACTION
            and candidate.get("preserved_train_multiplier_field")
            == "lineage.train_rehydration_multiplier"
            and candidate.get("selected_validation_rehydration_multiplier") == 1,
            f"validation candidate adequacy contract mismatch: {language}",
        )
        candidate_integer_fields = (
            "candidate_documents",
            "candidate_unique_tokens_including_eod",
            "candidate_train_rehydrated_tokens_if_all_reclaimed",
            "candidate_train_emitted_documents_if_all_reclaimed",
            "selected_validation_original_documents",
            "selected_validation_tokens_including_eod",
            "unused_candidate_documents_reclassified_to_train",
            "unused_candidate_unique_tokens_reclassified_to_train",
            "unused_candidate_rehydrated_tokens_available_to_train",
            "unused_candidate_emitted_documents_available_to_train",
            "selected_reclaimed_train_original_documents",
            "selected_reclaimed_train_unique_tokens_including_eod",
            "selected_reclaimed_train_tokens_including_rehydration_and_eod",
            "selected_reclaimed_train_emitted_documents",
        )
        _require(
            all(
                isinstance(candidate.get(field), int)
                and not isinstance(candidate.get(field), bool)
                and int(candidate[field]) >= 0
                for field in candidate_integer_fields
            ),
            f"validation candidate accounting has invalid counters: {language}",
        )
        _require(
            candidate["selected_validation_original_documents"]
            == validation_recount["selected_original_documents"]
            and candidate["selected_validation_tokens_including_eod"]
            == validation_recount["emitted_tokens"]
            and candidate["unused_candidate_documents_reclassified_to_train"]
            == candidate["candidate_documents"]
            - candidate["selected_validation_original_documents"]
            and candidate["unused_candidate_unique_tokens_reclassified_to_train"]
            == candidate["candidate_unique_tokens_including_eod"]
            - candidate["selected_validation_tokens_including_eod"],
            f"validation candidate selection/reclamation accounting mismatch: {language}",
        )
        _require(
            candidate["selected_reclaimed_train_original_documents"]
            == train_recount["reclaimed_original_documents"]
            and candidate["selected_reclaimed_train_unique_tokens_including_eod"]
            == train_recount["reclaimed_unique_tokens"]
            and candidate[
                "selected_reclaimed_train_tokens_including_rehydration_and_eod"
            ]
            == train_recount["reclaimed_emitted_tokens"]
            and candidate["selected_reclaimed_train_emitted_documents"]
            == train_recount["reclaimed_emitted_documents"],
            f"selected reclaimed-train output accounting mismatch: {language}",
        )
        _require(
            candidate["selected_reclaimed_train_original_documents"]
            <= candidate["unused_candidate_documents_reclassified_to_train"]
            and candidate["selected_reclaimed_train_unique_tokens_including_eod"]
            <= candidate["unused_candidate_unique_tokens_reclassified_to_train"]
            and candidate[
                "selected_reclaimed_train_tokens_including_rehydration_and_eod"
            ]
            <= candidate["unused_candidate_rehydrated_tokens_available_to_train"]
            and candidate["selected_reclaimed_train_emitted_documents"]
            <= candidate["unused_candidate_emitted_documents_available_to_train"]
            and candidate["candidate_train_rehydrated_tokens_if_all_reclaimed"]
            >= candidate["unused_candidate_rehydrated_tokens_available_to_train"]
            + candidate["selected_validation_tokens_including_eod"]
            and candidate["candidate_train_emitted_documents_if_all_reclaimed"]
            >= candidate["unused_candidate_emitted_documents_available_to_train"]
            + candidate["selected_validation_original_documents"],
            f"validation candidate availability accounting mismatch: {language}",
        )
        observed_unique = int(
            raw.get("observed_unique_language_tokens_lower_bound_including_eod", 0)
        )
        _require(
            observed_unique > 0
            and isinstance(candidate.get("observed_candidate_token_fraction"), (int, float))
            and not isinstance(candidate.get("observed_candidate_token_fraction"), bool)
            and math.isclose(
                float(candidate["observed_candidate_token_fraction"]),
                candidate["candidate_unique_tokens_including_eod"] / observed_unique,
                rel_tol=1e-15,
                abs_tol=0.0,
            ),
            f"validation candidate observed fraction mismatch: {language}",
        )
        exposure = raw.get("exposure_pass_audit")
        _require(isinstance(exposure, dict), f"exposure-pass audit missing: {language}")
        expected_tiers = {
            tier
            for tier, tier_payload in plan["tiers"].items()
            if language in tier_payload["languages"]
        }
        _require(
            set(exposure) == expected_tiers,
            f"exposure-pass tier coverage mismatch: {language}",
        )
        for tier in expected_tiers:
            row = exposure[tier]
            exposure_tokens = int(
                plan["tiers"][tier]["target_exposure_tokens"][language]
            )
            _require(
                row.get("target_exposure_tokens") == exposure_tokens
                and row.get("physical_train_tokens") == selected,
                f"exposure/physical linkage mismatch: {tier}/{language}",
            )
            _require(
                math.isclose(
                    float(row.get("effective_passes", -1)),
                    exposure_tokens / selected,
                    rel_tol=1e-15,
                    abs_tol=0.0,
                ),
                f"effective passes mismatch: {tier}/{language}",
            )
            _require(
                row.get("full_passes") == exposure_tokens // selected
                and row.get("partial_pass_tokens") == exposure_tokens % selected,
                f"pass decomposition mismatch: {tier}/{language}",
            )
        total_physical += selected
        total_validation += validation_selected

    hash_manifest = _load_object(hash_manifest_path, label="corpus hash manifest")
    hash_manifest_hash = _verify_payload(
        hash_manifest, key="hash_manifest_payload_sha256", label="corpus hash manifest"
    )
    _require(
        hash_manifest.get("corpus_manifest_payload_sha256") == manifest_hash,
        "corpus/hash-manifest payload mismatch",
    )
    files = hash_manifest.get("files")
    _require(
        isinstance(files, dict)
        and files.get("corpus_manifest.json") == sha256_file(manifest_path),
        "corpus hash manifest lacks the exact corpus manifest",
    )
    for relative, expected_hash in files.items():
        file_path = _resolve_file(
            release_dir, relative, label=f"corpus hash-manifest file {relative}"
        )
        _require(
            _cached_sha256(file_path, hash_cache) == expected_hash,
            f"corpus release file changed: {relative}",
        )
    return manifest, {
        "manifest_file_sha256": sha256_file(manifest_path),
        "manifest_payload_sha256": manifest_hash,
        "hash_manifest_payload_sha256": hash_manifest_hash,
        "language_count": len(languages),
        "physical_train_tokens": total_physical,
        "validation_tokens": total_validation,
        "exact_physical_targets": True,
        "split_overlap": 0,
        "split_original_ids_indexed": total_original_ids,
        "split_disjointness_proof": (
            "independent_disk_backed_sqlite_primary_key_over_original_document_id"
        ),
    }


def _audit_index(prefix: Path) -> dict[str, int]:
    idx_path = Path(str(prefix) + ".idx")
    bin_path = Path(str(prefix) + ".bin")
    _require(
        idx_path.is_file() and bin_path.is_file(), f"missing Megatron prefix: {prefix}"
    )
    with idx_path.open("rb") as handle:
        _require(
            handle.read(9) == _INDEX_HEADER,
            f"invalid Megatron index header: {idx_path}",
        )
        version_raw, code_raw, counts_raw = (
            handle.read(8),
            handle.read(1),
            handle.read(16),
        )
        _require(
            len(version_raw) == 8 and len(code_raw) == 1 and len(counts_raw) == 16,
            f"truncated Megatron index: {idx_path}",
        )
        version = struct.unpack("<Q", version_raw)[0]
        dtype_code = struct.unpack("<B", code_raw)[0]
        sequences, document_index_count = struct.unpack("<QQ", counts_raw)
        _require(
            version == 1 and dtype_code in _DTYPE_SIZES and document_index_count >= 1,
            f"unsupported Megatron index metadata: {idx_path}",
        )
        remaining = int(sequences)
        tokens = 0
        while remaining:
            count = min(remaining, 1_000_000)
            raw = handle.read(count * 4)
            _require(
                len(raw) == count * 4,
                f"truncated Megatron sequence lengths: {idx_path}",
            )
            tokens += sum(value[0] for value in struct.iter_unpack("<i", raw))
            remaining -= count
    _require(
        bin_path.stat().st_size == tokens * _DTYPE_SIZES[dtype_code],
        f"Megatron bin size/count mismatch: {prefix}",
    )
    return {
        "sequences": int(sequences),
        "documents": int(document_index_count - 1),
        "tokens_including_eod": int(tokens),
        "dtype_code": int(dtype_code),
    }


def _verify_prefix(
    raw: Mapping[str, Any], *, hash_cache: dict[Path, str], label: str
) -> dict[str, int]:
    prefix = Path(str(raw.get("prefix", ""))).resolve()
    audit = _audit_index(prefix)
    for field, value in audit.items():
        _require(raw.get(field) == value, f"{label}.{field} mismatch")
    _require(
        audit["dtype_code"] == EXPECTED_MEGATRON_DTYPE_CODE,
        f"{label} dtype is not uint16 for the 64K tokenizer",
    )
    _require(
        audit["sequences"] == audit["documents"],
        f"{label} is not one sequence per document",
    )
    for suffix in ("bin", "idx"):
        path = Path(str(prefix) + f".{suffix}")
        _require(
            raw.get(f"{suffix}_size_bytes") == path.stat().st_size,
            f"{label}.{suffix} size mismatch",
        )
        expected = _require_sha256(
            raw.get(f"{suffix}_sha256"), field=f"{label}.{suffix}_sha256"
        )
        _require(
            _cached_sha256(path, hash_cache) == expected,
            f"{label}.{suffix} hash mismatch",
        )
    return audit


def _manifest_payload(path: Path, *, label: str) -> tuple[dict[str, Any], str]:
    payload = _load_object(path, label=label)
    return payload, _verify_payload(payload, key="manifest_payload_sha256", label=label)


def _audit_tokenization(
    *,
    tokenized_root: Path,
    release_root: Path,
    language_sets: Mapping[str, Sequence[str]],
    plan: Mapping[str, Any],
    corpus: Mapping[str, Any],
    tokenizer_hash: str,
    hash_cache: dict[Path, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    report_path = tokenized_root / "tokenization_report.json"
    report = _load_object(report_path, label="tokenization report")
    report_hash = _verify_payload(
        report, key="report_payload_sha256", label="tokenization report"
    )
    _require(
        report.get("schema") == "fineweb_ab_v2_presplit_tokenization_merge/v1"
        and report.get("pass") is True,
        "tokenization merge did not pass",
    )
    _require(
        report.get("language_count") == len(language_sets["K200"])
        and report.get("item_count") == 2 * len(language_sets["K200"]),
        "tokenization coverage count mismatch",
    )
    contract = report.get("scientific_contract")
    _require(
        isinstance(contract, dict)
        and contract.get("random_resplit") is False
        and contract.get("physical_K200_pool_tokenized_once") is True
        and contract.get("tier_mixtures_from_sampling_plan_probabilities") is True
        and contract.get("validation_is_frozen_and_unrehydrated") is True,
        "tokenization scientific contract mismatch",
    )
    exact = report.get("exact_counts")
    _require(
        isinstance(exact, dict) and set(exact) == {"train", "validation"},
        "tokenization exact-count table missing",
    )
    for split in ("train", "validation"):
        for field in ("documents_per_language", "tokens_per_language"):
            values = exact[split].get(field)
            _require(
                isinstance(values, dict) and set(values) == set(language_sets["K200"]),
                f"tokenization exact-count coverage mismatch: {split}/{field}",
            )

    prefix_cache: dict[str, dict[str, int]] = {}
    tier_audit: dict[str, Any] = {}
    embedded_validation_payload: dict[str, Any] | None = None
    for tier, languages in language_sets.items():
        manifest_path = tokenized_root / "tiers" / tier / "megatron_data_manifest.json"
        manifest, payload_hash = _manifest_payload(
            manifest_path, label=f"tokenized {tier} manifest"
        )
        descriptor = report.get("tiers", {}).get(tier)
        _require(
            isinstance(descriptor, dict)
            and descriptor.get("sha256") == sha256_file(manifest_path)
            and descriptor.get("payload_sha256") == payload_hash,
            f"tokenization report/{tier} manifest identity mismatch",
        )
        _require(
            manifest.get("schema") == "fineweb_ab_v2_megatron_data/v1"
            and manifest.get("tier") == tier,
            f"tokenized {tier} manifest identity mismatch",
        )
        _require(
            manifest.get("languages") == list(languages),
            f"tokenized {tier} language membership mismatch",
        )
        _require(
            manifest.get("tokenizer_model_sha256") == tokenizer_hash,
            f"tokenized {tier} tokenizer mismatch",
        )
        lineage = manifest.get("lineage")
        _require(
            isinstance(lineage, dict)
            and lineage.get("corpus_manifest_payload_sha256")
            == corpus.get("manifest_sha256")
            and lineage.get("sampling_plan_payload_sha256") == plan.get("plan_sha256")
            and lineage.get("tokenizer_model_sha256") == tokenizer_hash
            and lineage.get("source_manifest_payload_sha256")
            == plan.get("provenance", {}).get("source_manifest_payload_sha256"),
            f"tokenized {tier} core lineage mismatch",
        )
        raw_plan = plan["tiers"][tier]
        for field in (
            "alpha",
            "target_train_tokens",
            "target_exposure_tokens",
            "language_probabilities",
        ):
            expected = (
                raw_plan["probabilities"]
                if field == "language_probabilities"
                else raw_plan[field]
            )
            _require(
                manifest.get(field) == expected,
                f"tokenized {tier} differs from sampling plan: {field}",
            )
        train = manifest.get("splits", {}).get("train")
        _require(isinstance(train, dict), f"tokenized {tier} lacks train split")
        _require(
            train.get("documents_per_language")
            == {
                language: exact["train"]["documents_per_language"][language]
                for language in languages
            },
            f"tokenized {tier} train document counts mismatch",
        )
        _require(
            train.get("tokens_per_language")
            == {
                language: exact["train"]["tokens_per_language"][language]
                for language in languages
            },
            f"tokenized {tier} train token counts mismatch",
        )
        artifacts_by_language = train.get("prefix_artifacts_by_language")
        _require(
            isinstance(artifacts_by_language, dict)
            and set(artifacts_by_language) == set(languages),
            f"tokenized {tier} prefix coverage mismatch",
        )
        expected_prefixes: list[str] = []
        expected_weights: list[float] = []
        expected_prefixes_by_language: dict[str, list[str]] = {}
        for language in languages:
            rows = artifacts_by_language[language]
            _require(
                isinstance(rows, list) and bool(rows),
                f"tokenized prefix list is empty: {tier}/{language}",
            )
            language_prefixes = [str(row.get("prefix")) for row in rows]
            expected_prefixes.extend(language_prefixes)
            expected_prefixes_by_language[language] = language_prefixes
            expected_weights.extend(
                [float(raw_plan["probabilities"][language]) / len(rows)] * len(rows)
            )
            observed_documents = observed_tokens = 0
            for index, raw in enumerate(rows):
                _require(
                    isinstance(raw, dict),
                    f"invalid prefix artifact: {tier}/{language}/{index}",
                )
                key = str(raw.get("prefix"))
                _assert_fresh_path(
                    Path(key),
                    release_root=release_root,
                    label=f"{tier}/{language} Megatron prefix",
                )
                audit = _verify_prefix(
                    raw,
                    hash_cache=hash_cache,
                    label=f"{tier}/{language}/{index}",
                )
                previous = prefix_cache.setdefault(key, audit)
                _require(
                    previous == audit,
                    f"duplicate prefix metadata drift: {tier}/{language}",
                )
                observed_documents += audit["documents"]
                observed_tokens += audit["tokens_including_eod"]
            _require(
                observed_documents
                == exact["train"]["documents_per_language"][language],
                f"tokenized train document count mismatch: {tier}/{language}",
            )
            _require(
                observed_tokens == exact["train"]["tokens_per_language"][language],
                f"tokenized train token count mismatch: {tier}/{language}",
            )
        _require(
            train.get("prefixes") == expected_prefixes,
            f"tokenized {tier} flattened prefix order mismatch",
        )
        _require(
            train.get("prefixes_by_language") == expected_prefixes_by_language,
            f"tokenized {tier} per-language prefix map mismatch",
        )
        observed_weights = train.get("weights")
        _require(
            isinstance(observed_weights, list)
            and len(observed_weights) == len(expected_weights)
            and all(
                math.isclose(float(observed), expected, rel_tol=0.0, abs_tol=1e-18)
                for observed, expected in zip(observed_weights, expected_weights)
            )
            and math.isclose(
                math.fsum(float(value) for value in observed_weights),
                1.0,
                rel_tol=0.0,
                abs_tol=1e-12,
            ),
            f"tokenized {tier} physical-prefix blend weights mismatch",
        )
        for field in (
            "prefixes",
            "weights",
            "prefixes_by_language",
            "documents_per_language",
            "tokens_per_language",
        ):
            _require(
                manifest.get(field) == train.get(field),
                f"tokenized {tier} top-level training field differs from split: {field}",
            )
        tier_validation = manifest.get("splits", {}).get("validation")
        _require(
            isinstance(tier_validation, dict),
            f"tokenized {tier} lacks embedded validation",
        )
        if embedded_validation_payload is None:
            embedded_validation_payload = tier_validation
        else:
            _require(
                tier_validation == embedded_validation_payload,
                f"tokenized {tier} uses a different validation panel",
            )
        tier_audit[tier] = {
            "manifest_file_sha256": sha256_file(manifest_path),
            "manifest_payload_sha256": payload_hash,
            "language_count": len(languages),
            "exact_exposure_tokens": sum(
                int(value) for value in manifest["target_exposure_tokens"].values()
            ),
        }

    validation_path = tokenized_root / "validation_megatron_data_manifest.json"
    validation, validation_hash = _manifest_payload(
        validation_path, label="global validation manifest"
    )
    descriptor = report.get("global_validation_manifest")
    _require(
        isinstance(descriptor, dict)
        and descriptor.get("sha256") == sha256_file(validation_path)
        and descriptor.get("payload_sha256") == validation_hash,
        "global validation/report identity mismatch",
    )
    _require(
        validation.get("purpose") == "global_K200_per_language_validation"
        and validation.get("languages") == list(language_sets["K200"]),
        "global validation language panel mismatch",
    )
    _require(
        validation.get("tokenizer_model_sha256") == tokenizer_hash,
        "global validation tokenizer mismatch",
    )
    split = validation.get("splits", {}).get("validation")
    _require(isinstance(split, dict), "global validation split missing")
    _require(
        split == embedded_validation_payload,
        "global and tier-embedded validation panels differ",
    )
    _require(
        split.get("documents_per_language")
        == exact["validation"]["documents_per_language"],
        "global validation document counts mismatch",
    )
    _require(
        split.get("tokens_per_language") == exact["validation"]["tokens_per_language"],
        "global validation token counts mismatch",
    )
    artifacts_by_language = split.get("prefix_artifacts_by_language")
    _require(
        isinstance(artifacts_by_language, dict)
        and set(artifacts_by_language) == set(language_sets["K200"]),
        "global validation prefix coverage mismatch",
    )
    expected_validation_prefixes: list[str] = []
    expected_validation_weights: list[float] = []
    expected_validation_by_language: dict[str, list[str]] = {}
    for language in language_sets["K200"]:
        rows = artifacts_by_language[language]
        _require(
            isinstance(rows, list) and bool(rows),
            f"validation prefix list is empty: {language}",
        )
        language_prefixes = [str(row.get("prefix")) for row in rows]
        expected_validation_prefixes.extend(language_prefixes)
        expected_validation_by_language[language] = language_prefixes
        expected_validation_weights.extend(
            [1.0 / len(language_sets["K200"]) / len(rows)] * len(rows)
        )
        observed_documents = observed_tokens = 0
        for index, raw in enumerate(rows):
            _require(
                isinstance(raw, dict), f"invalid validation prefix: {language}/{index}"
            )
            key = str(raw.get("prefix"))
            _assert_fresh_path(
                Path(key),
                release_root=release_root,
                label=f"validation/{language} Megatron prefix",
            )
            audit = _verify_prefix(
                raw,
                hash_cache=hash_cache,
                label=f"validation/{language}/{index}",
            )
            previous = prefix_cache.setdefault(key, audit)
            _require(
                previous == audit,
                f"duplicate validation prefix metadata drift: {language}",
            )
            observed_documents += audit["documents"]
            observed_tokens += audit["tokens_including_eod"]
        _require(
            observed_documents
            == exact["validation"]["documents_per_language"][language],
            f"tokenized validation document count mismatch: {language}",
        )
        _require(
            observed_tokens == exact["validation"]["tokens_per_language"][language],
            f"tokenized validation token count mismatch: {language}",
        )
    _require(
        split.get("prefixes") == expected_validation_prefixes,
        "global validation flattened prefix order mismatch",
    )
    _require(
        split.get("prefixes_by_language") == expected_validation_by_language,
        "global validation per-language prefix map mismatch",
    )
    validation_weights = split.get("weights")
    _require(
        isinstance(validation_weights, list)
        and len(validation_weights) == len(expected_validation_weights)
        and all(
            math.isclose(float(observed), expected, rel_tol=0.0, abs_tol=1e-18)
            for observed, expected in zip(
                validation_weights, expected_validation_weights
            )
        )
        and math.isclose(
            math.fsum(float(value) for value in validation_weights),
            1.0,
            rel_tol=0.0,
            abs_tol=1e-12,
        ),
        "global validation equal-language prefix weights mismatch",
    )

    for language in language_sets["K200"]:
        corpus_language = corpus["languages"][language]
        _require(
            exact["train"]["documents_per_language"][language]
            == corpus_language["train"]["emitted_documents"],
            f"corpus/tokenized train document mismatch: {language}",
        )
        _require(
            exact["train"]["tokens_per_language"][language]
            == corpus_language["train"]["selected_tokens"],
            f"corpus/tokenized train token mismatch: {language}",
        )
        _require(
            exact["validation"]["documents_per_language"][language]
            == corpus_language["validation"]["emitted_documents"],
            f"corpus/tokenized validation document mismatch: {language}",
        )
        _require(
            exact["validation"]["tokens_per_language"][language]
            == corpus_language["validation"]["selected_tokens"],
            f"corpus/tokenized validation token mismatch: {language}",
        )

    maximum = tokenized_root / "megatron_data_manifest.json"
    _require(
        sha256_file(maximum)
        == sha256_file(
            tokenized_root / "tiers" / "K200" / "megatron_data_manifest.json"
        ),
        "default tokenized manifest is not exact K200",
    )
    for raw in report.get("rank_results", []):
        _require(isinstance(raw, dict), "invalid tokenization rank-result descriptor")
        rank_path = _resolve_file(
            tokenized_root, raw.get("path"), label="tokenization rank result"
        )
        _assert_fresh_path(
            rank_path, release_root=release_root, label="tokenization rank result"
        )
        _require(
            sha256_file(rank_path) == raw.get("sha256"),
            f"tokenization rank result changed: {rank_path}",
        )
        rank_payload = _load_object(rank_path, label="tokenization rank result")
        _require(
            _verify_payload(
                rank_payload,
                key="result_payload_sha256",
                label="tokenization rank result",
            )
            == raw.get("payload_sha256"),
            f"tokenization rank result payload mismatch: {rank_path}",
        )
    return report, {
        "report_file_sha256": sha256_file(report_path),
        "report_payload_sha256": report_hash,
        "tiers": tier_audit,
        "global_validation_payload_sha256": validation_hash,
        "unique_prefix_count": len(prefix_cache),
        "dtype_code": EXPECTED_MEGATRON_DTYPE_CODE,
        "all_prefix_hashes_and_counts_verified": True,
    }


def _retention_policy(
    release_root: Path, *, adoption: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    corpus = release_root / "corpus"
    required_paths = [
        str(corpus / "source_lock"),
        str(corpus / "bootstrap"),
        str(corpus / "tokenizer_sentence_acquisition_plan.json"),
        str(corpus / "tokenizer_bootstrap"),
        str(corpus / "tokenizer_sentences"),
        str(corpus / "tokenizer"),
        str(corpus / "token_calibration.json"),
        str(corpus / "sampling_plan_32b.json"),
        str(corpus / "production_bootstrap"),
        str(corpus / "release_32b"),
        str(corpus / "tokenization_work"),
        str(corpus / "tokenized"),
    ]
    reason = (
        "The tokenized manifests reference prefixes under tokenization_work, and the "
        "three bootstrap generations provide the immutable pilot, tokenizer-acquisition, "
        "and production lineage. Cleanup before result acceptance would break auditability."
    )
    if adoption is not None:
        required_paths.extend(
            [
                str(corpus / "k12_migration" / "adoption_manifest.json"),
                str(Path(str(adoption["predecessor_root"])).resolve()),
            ]
        )
        reason += (
            " The K12 successor also contains hash-bound provenance and verified immutable "
            "copies from the sealed predecessor, so that predecessor must be retained through "
            "acceptance."
        )
    return {
        "policy": "retain_until_all_A_B_v2_results_and_reproducibility_audits_are_accepted",
        "automatic_cleanup": False,
        "required_paths": required_paths,
        "reason": reason,
    }


def audit_fineweb_v2_release(
    *, repo_root: Path, study_spec_path: Path, release_root: Path
) -> dict[str, Any]:
    """Audit every immutable stage and return a hash-stamped pass/fail report."""

    repo_root = repo_root.resolve()
    study_spec_path = study_spec_path.resolve()
    release_root = release_root.resolve()
    errors: list[str] = []
    checks: dict[str, Any] = {}
    adoption: Mapping[str, Any] | None = None
    payloads_for_path_audit: dict[str, Mapping[str, Any]] = {}
    hash_cache: dict[Path, str] = {}
    try:
        _require(
            _V1_PATH_RE.search(release_root.as_posix()) is None,
            "release root itself is a v1 path",
        )
        spec, language_sets, language_map_hashes = _load_language_contract(
            repo_root=repo_root, study_spec_path=study_spec_path
        )
        adoption = _load_k12_adoption(release_root)
        allowed_predecessor_root = (
            Path(str(adoption["predecessor_root"])).resolve()
            if adoption is not None
            else None
        )
        checks["k12_adoption"] = (
            {
                "enabled": True,
                "manifest_file_sha256": sha256_file(
                    release_root
                    / "corpus"
                    / "k12_migration"
                    / "adoption_manifest.json"
                ),
                "manifest_payload_sha256": adoption["adoption_manifest_sha256"],
                "predecessor_root": str(allowed_predecessor_root),
                "predecessor_seal_payload_sha256": adoption["predecessor_seal"][
                    "seal_payload_sha256"
                ],
                "embedded_path_exception": "provenance_only",
            }
            if adoption is not None
            else {"enabled": False}
        )
        _require(
            spec.get("data_policy", {}).get("fresh_v2_resample_required") is True,
            "study spec does not require a fresh v2 resample",
        )
        _require(
            spec.get("data_policy", {}).get("reuse_v1_sampled_or_tokenized_artifacts")
            is False,
            "study spec permits v1 data reuse",
        )
        checks["study_spec"] = {
            "file_sha256": sha256_file(study_spec_path),
            "language_set_sha256": {
                tier: language_set_sha256(values)
                for tier, values in language_sets.items()
            },
            "nested": all(
                set(language_sets[f"K{lower}"]).issubset(language_sets[f"K{upper}"])
                for lower, upper in zip(EXPECTED_K, EXPECTED_K[1:])
            ),
            "fresh_v2_resample_required": True,
        }

        source_manifest_path = (
            release_root
            / "corpus"
            / "source_lock"
            / "source_materialization_manifest.json"
        )
        source_manifest, checks["source_materialization"] = (
            _audit_source_materialization(
                repo_root=repo_root,
                release_root=release_root,
                spec=spec,
                allowed_predecessor_root=allowed_predecessor_root,
            )
        )
        payloads_for_path_audit["source_materialization"] = source_manifest
        k200 = language_sets["K200"]
        materialized_inventory = Path(
            checks["source_materialization"]["resolved_artifact_paths"]["inventory"]
        )
        checks["materialized_inventory_language_selection"] = (
            _audit_materialized_inventory_selection(
                inventory_path=materialized_inventory,
                k50_languages=language_sets["K50"],
                k200_languages=k200,
            )
        )
        source_lock_hash = str(source_manifest["source_lock_sha256"])
        weights_hash = str(
            source_manifest["artifacts"]["rehydration_weights"]["sha256"]
        )

        pilot_root = release_root / "corpus" / "bootstrap"
        pilot_manifest, pilot_summary, checks["pilot_bootstrap"] = _audit_bootstrap(
            root=pilot_root,
            label="pilot",
            languages=k200,
            source_lock_sha256=source_lock_hash,
            language_map_file_sha256=language_map_hashes["K200"],
            rehydration_weights_sha256=weights_hash,
        )
        payloads_for_path_audit["pilot_bootstrap_manifest"] = pilot_manifest

        acquisition_path = (
            release_root / "corpus" / "tokenizer_sentence_acquisition_plan.json"
        )
        acquisition_plan, checks["tokenizer_acquisition_plan"] = (
            _audit_acquisition_plan(
                path=acquisition_path,
                languages=k200,
                language_map_hash=language_map_hashes["K200"],
                pilot_summary_path=pilot_root / "bootstrap_summary.json",
            )
        )
        payloads_for_path_audit["tokenizer_acquisition_plan"] = acquisition_plan

        tokenizer_bootstrap_root = release_root / "corpus" / "tokenizer_bootstrap"
        (
            tokenizer_bootstrap_manifest,
            tokenizer_bootstrap_summary,
            checks["tokenizer_bootstrap"],
        ) = _audit_bootstrap(
            root=tokenizer_bootstrap_root,
            label="tokenizer acquisition",
            languages=k200,
            source_lock_sha256=source_lock_hash,
            language_map_file_sha256=language_map_hashes["K200"],
            rehydration_weights_sha256=weights_hash,
            expected_acquisition_plan=(
                sha256_file(acquisition_path),
                str(acquisition_plan["plan_sha256"]),
            ),
            tokenizer_acquisition_plan=acquisition_plan,
            require_incremental=True,
        )
        payloads_for_path_audit["tokenizer_bootstrap_manifest"] = (
            tokenizer_bootstrap_manifest
        )

        sentence_root = release_root / "corpus" / "tokenizer_sentences"
        sentence_path = sentence_root / "tokenizer_sentences_100m.jsonl"
        sentence_manifest_path = (
            sentence_root / "tokenizer_sentences_100m.manifest.json"
        )
        sentence_manifest, checks["tokenizer_sentence_artifact"] = (
            _audit_sentence_artifact(
                manifest_path=sentence_manifest_path,
                sentence_path=sentence_path,
                acquisition_path=acquisition_path,
                acquisition_plan=acquisition_plan,
                tokenizer_bootstrap_summary_path=tokenizer_bootstrap_root
                / "bootstrap_summary.json",
                languages=k200,
            )
        )
        payloads_for_path_audit["tokenizer_sentence_manifest"] = sentence_manifest

        tokenizer_root = release_root / "corpus" / "tokenizer" / "sp_unigram_64k"
        tokenizer_result, checks["tokenizer"] = _audit_tokenizer(
            tokenizer_root=tokenizer_root,
            sentence_path=sentence_path,
            sentence_manifest=sentence_manifest,
            expected_model_prefix=(
                Path(str(adoption["tokenizer_model_prefix_exception"]))
                if adoption is not None
                else None
            ),
        )
        payloads_for_path_audit["tokenizer_training_result"] = tokenizer_result
        tokenizer_path = tokenizer_root / "tokenizer.model"
        tokenizer_hash = sha256_file(tokenizer_path)

        calibration_path = release_root / "corpus" / "token_calibration.json"
        calibration, checks["token_calibration"] = _audit_calibration(
            path=calibration_path,
            languages=k200,
            tokenizer_hash=tokenizer_hash,
            source_manifest=source_manifest,
            pilot_summary_path=pilot_root / "bootstrap_summary.json",
            pilot_manifest_path=pilot_root / "bootstrap_manifest.json",
        )
        payloads_for_path_audit["token_calibration"] = calibration

        sampling_plan_path = release_root / "corpus" / "sampling_plan_32b.json"
        sampling_plan, checks["sampling_plan"] = _audit_sampling_plan(
            path=sampling_plan_path,
            language_sets=language_sets,
            language_map_hashes=language_map_hashes,
            calibration_path=calibration_path,
            calibration=calibration,
            source_manifest_path=source_manifest_path,
            source_manifest=source_manifest,
            tokenizer_path=tokenizer_path,
        )
        payloads_for_path_audit["sampling_plan"] = sampling_plan

        production_root = release_root / "corpus" / "production_bootstrap"
        production_manifest, production_summary, checks["production_bootstrap"] = (
            _audit_bootstrap(
                root=production_root,
                label="production",
                languages=k200,
                source_lock_sha256=source_lock_hash,
                language_map_file_sha256=language_map_hashes["K200"],
                rehydration_weights_sha256=weights_hash,
                expected_sampling_plan=(
                    sha256_file(sampling_plan_path),
                    str(sampling_plan["plan_sha256"]),
                ),
                require_incremental=True,
            )
        )
        payloads_for_path_audit["production_bootstrap_manifest"] = production_manifest

        corpus_manifest, checks["corpus_release"] = _audit_corpus_release(
            release_dir=release_root / "corpus" / "release_32b",
            languages=k200,
            plan_path=sampling_plan_path,
            plan=sampling_plan,
            production_manifest_path=production_root / "bootstrap_manifest.json",
            production_manifest=production_manifest,
            tokenizer_path=tokenizer_path,
            hash_cache=hash_cache,
        )
        payloads_for_path_audit["corpus_manifest"] = corpus_manifest

        tokenization_report, checks["tokenization"] = _audit_tokenization(
            tokenized_root=release_root / "corpus" / "tokenized",
            release_root=release_root,
            language_sets=language_sets,
            plan=sampling_plan,
            corpus=corpus_manifest,
            tokenizer_hash=tokenizer_hash,
            hash_cache=hash_cache,
        )
        payloads_for_path_audit["tokenization_report"] = tokenization_report
        checks["fresh_v2_paths"] = {
            "absolute_embedded_paths_checked": _audit_embedded_paths(
                payloads_for_path_audit,
                release_root=release_root,
                allowed_predecessor_root=allowed_predecessor_root,
            ),
            "v1_paths_detected": 0,
            "other_pipeline_release_paths_detected": 0,
            "allowed_predecessor_paths": (
                str(allowed_predecessor_root)
                if allowed_predecessor_root is not None
                else None
            ),
        }
    except (ReleaseAuditError, ValueError, KeyError, TypeError, OSError) as exc:
        errors.append(str(exc))
    except (
        Exception
    ) as exc:  # pragma: no cover - fail closed on dependency/runtime drift.
        errors.append(f"unexpected release-audit failure: {type(exc).__name__}: {exc}")

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "schema_version": 1,
        "status": "passed" if not errors else "failed",
        "pass": not errors,
        "errors": errors,
        "release_root": str(release_root),
        "study_spec": {
            "path": str(study_spec_path),
            "sha256": sha256_file(study_spec_path)
            if study_spec_path.is_file()
            else None,
        },
        "checks": checks,
        "scientific_conclusions": {
            "fresh_v2_resample": not errors
            and checks.get("fresh_v2_paths", {}).get("v1_paths_detected") == 0,
            "exact_32b_exposure_each_K": not errors,
            "zero_frozen_physical_target_shortfall": not errors,
            "split_disjoint_and_validation_exact": not errors,
            "shared_64k_unigram_tokenizer": not errors,
            "alpha_0_3_nested_K_mixtures": not errors,
            "megatron_uint16_counts_and_hashes_verified": not errors,
            "lineage_preserving_k12_adoption": not errors
            and checks.get("k12_adoption", {}).get("enabled") is True,
        },
        "retention": _retention_policy(release_root, adoption=adoption),
    }
    report["report_payload_sha256"] = canonical_json_sha256(report)
    return report


def write_release_audit(
    *, repo_root: Path, study_spec_path: Path, release_root: Path, output_path: Path
) -> dict[str, Any]:
    """Run the release audit and atomically write its report, including failures."""

    report = audit_fineweb_v2_release(
        repo_root=repo_root,
        study_spec_path=study_spec_path,
        release_root=release_root,
    )
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n"
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", dir=output_path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--study-spec", required=True)
    parser.add_argument("--release-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    report = write_release_audit(
        repo_root=Path(args.repo_root),
        study_spec_path=Path(args.study_spec),
        release_root=Path(args.release_root),
        output_path=Path(args.output),
    )
    if report["pass"]:
        print(f"[OK] A/B-v2 scientific data release audit: {args.output}")
        return 0
    print("[ERROR] A/B-v2 data release audit failed: " + "; ".join(report["errors"]))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ReleaseAuditError",
    "audit_fineweb_v2_release",
    "main",
    "write_release_audit",
]
