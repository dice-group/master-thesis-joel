"""Build and adopt an immutable K16-to-K12 A/B-v2 corpus delta.

The completed K16 release is a predecessor, never a workspace.  This module
builds the successor plan from the predecessor's pinned calibration, source,
and tokenizer, freezes the exact language delta, and then performs two
storage-neutral joins:

* predecessor plus incrementally acquired production-bootstrap languages; and
* predecessor finalized languages plus a newly finalized physical-pool delta.

Every input is hash-verified.  Predecessor inputs are always copied and sealed
read-only so their inode metadata is never changed by the successor.  Files
already inside the successor may be hard-linked between worker and publication
trees.  Each mutating command emits a canonical, hash-addressed receipt.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.pipeline.stages.sampling.fineweb_v2_policy import (
    canonical_json_sha256,
    sha256_file,
    verify_plan_hash,
)
from multilingual_megatron.pipeline.stages.sampling.tools.build_fineweb_v2_sampling_plan import (
    build_plan_artifact,
)


SCHEMA_VERSION = 1
LANGUAGE_MAP_SCHEMA_VERSION = 2
TOOL_ID = "fineweb_ab_v2_k12_migration_v1"
OLD_TIERS = ("K1", "K16", "K50", "K200")
NEW_TIERS = ("K1", "K12", "K50", "K200")
SHARED_TIERS = ("K1", "K50", "K200")
REMOVED_FROM_K16 = {"ind_Latn", "nld_Latn", "swe_Latn", "tur_Latn"}
EXPECTED_INCREASED = {
    "cmn_Hani",
    "deu_Latn",
    "fra_Latn",
    "hin_Deva",
    "ita_Latn",
    "jpn_Jpan",
    "pol_Latn",
    "por_Latn",
    "rus_Cyrl",
    "spa_Latn",
    "vie_Latn",
}
EXPECTED_ACQUISITION = EXPECTED_INCREASED - {"rus_Cyrl", "vie_Latn"}
UPSTREAM_ADOPTION_PATHS = (
    "corpus/source_lock",
    "corpus/bootstrap",
    "corpus/tokenizer_sentence_acquisition_plan.json",
    "corpus/tokenizer_bootstrap",
    "corpus/tokenizer_sentences",
    "corpus/tokenizer/sp_unigram_64k",
    "corpus/token_calibration.json",
)


class K12MigrationError(RuntimeError):
    """Raised when an immutable K12 migration contract is not satisfied."""


def _load_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise K12MigrationError(f"cannot read {label} {path}: {error}") from error
    if not isinstance(payload, dict):
        raise K12MigrationError(f"{label} must be a JSON object: {path}")
    return payload


def _canonical_without(payload: Mapping[str, Any], key: str) -> str:
    unhashed = dict(payload)
    unhashed.pop(key, None)
    return canonical_json_sha256(unhashed)


def _verify_payload(payload: Mapping[str, Any], key: str, *, label: str) -> str:
    expected = payload.get(key)
    if not isinstance(expected, str) or len(expected) != 64:
        raise K12MigrationError(f"{label} lacks {key}")
    if _canonical_without(payload, key) != expected:
        raise K12MigrationError(f"{label} payload hash mismatch")
    return expected


def _write_frozen_json(path: Path, payload: Mapping[str, Any]) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.is_symlink() or not path.is_file():
            raise K12MigrationError(f"frozen JSON target is not a regular file: {path}")
        if path.read_text(encoding="utf-8") != rendered:
            raise K12MigrationError(f"refusing to replace a different frozen artifact: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(rendered, encoding="utf-8")
    os.replace(temporary, path)


def _receipt(command: str, details: Mapping[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_id": TOOL_ID,
        "command": command,
        "status": "complete",
        **dict(details),
    }
    payload["receipt_sha256"] = canonical_json_sha256(payload)
    return payload


def _verify_plan(path: Path, *, label: str) -> dict[str, Any]:
    payload = _load_object(path, label=label)
    if not verify_plan_hash(payload):
        raise K12MigrationError(f"{label} plan hash mismatch: {path}")
    return payload


def _safe_artifact(root: Path, relative: Any, *, label: str) -> Path:
    text = str(relative or "")
    if not text or Path(text).is_absolute():
        raise K12MigrationError(f"{label} must be a non-empty relative path")
    candidate = (root / text).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as error:
        raise K12MigrationError(f"{label} escapes its release root: {relative}") from error
    if candidate.is_symlink() or not candidate.is_file():
        raise K12MigrationError(f"{label} is missing or not a regular file: {candidate}")
    return candidate


def _reject_output_inside_inputs(output: Path, inputs: Sequence[Path]) -> None:
    resolved_output = output.resolve()
    for source in inputs:
        resolved_source = source.resolve()
        if resolved_output == resolved_source:
            raise K12MigrationError(f"output must differ from immutable input: {source}")
        try:
            resolved_output.relative_to(resolved_source)
        except ValueError:
            continue
        raise K12MigrationError(
            f"output may not be created inside immutable input {resolved_source}"
        )


def _install_file(source: Path, target: Path, *, force_copy: bool = False) -> str:
    """Install one immutable file without sharing a writable predecessor inode."""

    if source.is_symlink() or not source.is_file():
        raise K12MigrationError(f"clone source is not a regular file: {source}")
    if target.exists() or target.is_symlink():
        raise K12MigrationError(f"clone target already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    source_stat = source.stat()
    if force_copy or source_stat.st_mode & 0o222:
        try:
            shutil.copy2(source, target)
            os.chmod(target, target.stat().st_mode & ~0o222)
        except OSError as error:
            raise K12MigrationError(f"cannot copy source {source}: {error}") from error
        method = (
            "copy_predecessor_then_make_read_only"
            if force_copy
            else "copy_writable_source_then_make_read_only"
        )
    else:
        try:
            os.link(source, target)
        except OSError as error:
            raise K12MigrationError(f"cannot hard-link {source} to {target}: {error}") from error
        method = "hardlink_read_only_source"
    target_stat = target.stat()
    if sha256_file(source) != sha256_file(target) or source_stat.st_size != target_stat.st_size:
        raise K12MigrationError(f"clone content verification failed: {target}")
    same_inode = (source_stat.st_dev, source_stat.st_ino) == (
        target_stat.st_dev,
        target_stat.st_ino,
    )
    if method.startswith("hardlink") != same_inode:
        raise K12MigrationError(f"clone inode-policy verification failed: {target}")
    if target_stat.st_mode & 0o222:
        raise K12MigrationError(f"installed successor artifact remains writable: {target}")
    return method


def _tier_languages(plan: Mapping[str, Any], tier: str) -> list[str]:
    tiers = plan.get("tiers")
    raw = tiers.get(tier) if isinstance(tiers, dict) else None
    languages = raw.get("languages") if isinstance(raw, dict) else None
    if not isinstance(languages, list) or not all(
        isinstance(language, str) and language for language in languages
    ):
        raise K12MigrationError(f"sampling plan has invalid {tier}.languages")
    if len(languages) != len(set(languages)):
        raise K12MigrationError(f"sampling plan {tier} contains duplicate languages")
    return list(languages)


def _tier_exposure(plan: Mapping[str, Any], tier: str, language: str) -> int | None:
    raw_tier = plan["tiers"][tier]
    exposure = raw_tier.get("target_exposure_tokens")
    if not isinstance(exposure, dict):
        raise K12MigrationError(f"sampling plan {tier} lacks target_exposure_tokens")
    if language not in exposure:
        return None
    value = exposure[language]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise K12MigrationError(f"sampling plan has invalid {tier}/{language} exposure")
    return value


def _physical_entry(plan: Mapping[str, Any], language: str) -> dict[str, Any]:
    pool = plan.get("physical_pool")
    raw = pool.get(language) if isinstance(pool, dict) else None
    if not isinstance(raw, dict):
        raise K12MigrationError(f"sampling plan lacks physical_pool.{language}")
    for field in ("physical_target_tokens", "validation_target_tokens"):
        value = raw.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise K12MigrationError(f"sampling plan has invalid {language}.{field}")
    return raw


def _validate_transition_shape(old: Mapping[str, Any], new: Mapping[str, Any]) -> None:
    old_keys = tuple(sorted((old.get("tiers") or {}).keys()))
    new_keys = tuple(sorted((new.get("tiers") or {}).keys()))
    if old_keys != tuple(sorted(OLD_TIERS)) or new_keys != tuple(sorted(NEW_TIERS)):
        raise K12MigrationError(
            f"expected tier transition {OLD_TIERS} -> {NEW_TIERS}, got {old_keys} -> {new_keys}"
        )
    for tier in OLD_TIERS:
        if len(_tier_languages(old, tier)) != int(tier[1:]):
            raise K12MigrationError(f"predecessor {tier} language count is invalid")
    for tier in NEW_TIERS:
        if len(_tier_languages(new, tier)) != int(tier[1:]):
            raise K12MigrationError(f"successor {tier} language count is invalid")
    for tier in SHARED_TIERS:
        if _tier_languages(old, tier) != _tier_languages(new, tier):
            raise K12MigrationError(f"shared {tier} membership or order changed")
        if old["tiers"][tier] != new["tiers"][tier]:
            raise K12MigrationError(f"shared {tier} payload changed")
    old_k16 = _tier_languages(old, "K16")
    new_k12 = _tier_languages(new, "K12")
    if set(old_k16) - set(new_k12) != REMOVED_FROM_K16:
        raise K12MigrationError(
            "K12 must remove exactly Indonesian, Dutch, Swedish, and Turkish from K16"
        )
    if [language for language in old_k16 if language not in REMOVED_FROM_K16] != new_k12:
        raise K12MigrationError("K12 order must be the inherited K16 order")
    if not set(_tier_languages(new, "K1")).issubset(new_k12):
        raise K12MigrationError("K1 must be nested in K12")
    if not set(new_k12).issubset(_tier_languages(new, "K50")):
        raise K12MigrationError("K12 must be nested in K50")
    if not set(_tier_languages(new, "K50")).issubset(_tier_languages(new, "K200")):
        raise K12MigrationError("K50 must be nested in K200")
    old_pool = old.get("physical_pool")
    new_pool = new.get("physical_pool")
    if not isinstance(old_pool, dict) or not isinstance(new_pool, dict):
        raise K12MigrationError("both plans require physical_pool objects")
    if set(old_pool) != set(new_pool) or set(new_pool) != set(_tier_languages(new, "K200")):
        raise K12MigrationError("physical-pool coverage must remain exactly K200")


def _expected_exposure_audit(
    plan: Mapping[str, Any], language: str, physical_tokens: int
) -> dict[str, Any]:
    if physical_tokens <= 0:
        raise K12MigrationError(f"{language}: physical train token count must be positive")
    audit: dict[str, Any] = {}
    for tier in sorted(plan["tiers"]):
        target = _tier_exposure(plan, tier, language)
        if target is None:
            continue
        audit[tier] = {
            "target_exposure_tokens": target,
            "physical_train_tokens": physical_tokens,
            "effective_passes": target / physical_tokens,
            "full_passes": target // physical_tokens,
            "partial_pass_tokens": target % physical_tokens,
            "reuses_physical_pool": target > physical_tokens,
        }
    return audit


def _validate_language_against_plan(
    language: str,
    payload: Mapping[str, Any],
    plan: Mapping[str, Any],
    *,
    require_exposure: bool,
) -> None:
    physical = _physical_entry(plan, language)
    train = payload.get("train")
    validation = payload.get("validation")
    if not isinstance(train, dict) or not isinstance(validation, dict):
        raise K12MigrationError(f"{language}: release payload lacks train/validation")
    if int(train.get("target_tokens", -1)) != int(physical["physical_target_tokens"]):
        raise K12MigrationError(f"{language}: train target disagrees with sampling plan")
    if int(validation.get("target_tokens", -1)) != int(
        physical["validation_target_tokens"]
    ):
        raise K12MigrationError(f"{language}: validation target disagrees with sampling plan")
    selected = int(train.get("selected_tokens", 0))
    if selected <= 0:
        raise K12MigrationError(f"{language}: release has no selected train tokens")
    if require_exposure and payload.get("exposure_pass_audit") != _expected_exposure_audit(
        plan, language, selected
    ):
        raise K12MigrationError(f"{language}: exposure audit disagrees with sampling plan")


def _verify_release(root: Path, *, label: str) -> tuple[dict[str, Any], dict[str, Any]]:
    root = root.resolve()
    if root.is_symlink() or not root.is_dir():
        raise K12MigrationError(f"{label} is not a regular directory: {root}")
    manifest_path = root / "corpus_manifest.json"
    hash_path = root / "hash_manifest.json"
    manifest = _load_object(manifest_path, label=f"{label} corpus manifest")
    manifest_hash = _verify_payload(manifest, "manifest_sha256", label=f"{label} corpus manifest")
    if manifest.get("ready") is not True or manifest.get("release_status") != "ready":
        raise K12MigrationError(f"{label} is not ready")
    hash_manifest = _load_object(hash_path, label=f"{label} hash manifest")
    _verify_payload(
        hash_manifest, "hash_manifest_payload_sha256", label=f"{label} hash manifest"
    )
    if hash_manifest.get("corpus_manifest_payload_sha256") != manifest_hash:
        raise K12MigrationError(f"{label} corpus/hash-manifest payload mismatch")
    files = hash_manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise K12MigrationError(f"{label} hash manifest has no files")
    for relative, expected in files.items():
        path = _safe_artifact(root, relative, label=f"{label} artifact")
        if not isinstance(expected, str) or sha256_file(path) != expected:
            raise K12MigrationError(f"{label} artifact hash mismatch: {relative}")
    if files.get("corpus_manifest.json") != sha256_file(manifest_path):
        raise K12MigrationError(f"{label} does not hash corpus_manifest.json")
    languages = manifest.get("languages")
    if not isinstance(languages, dict) or not languages:
        raise K12MigrationError(f"{label} has no language payloads")
    return manifest, hash_manifest


def _verify_bootstrap(root: Path, *, label: str) -> dict[str, Any]:
    root = root.resolve()
    manifest_path = root / "bootstrap_manifest.json"
    manifest = _load_object(manifest_path, label=f"{label} manifest")
    _verify_payload(manifest, "manifest_sha256", label=f"{label} manifest")
    languages = manifest.get("languages")
    if not isinstance(languages, dict) or not languages:
        raise K12MigrationError(f"{label} has no languages")
    for language, raw in languages.items():
        if not isinstance(raw, dict):
            raise K12MigrationError(f"{label}/{language} entry is invalid")
        acquisition = raw.get("acquisition")
        if not isinstance(acquisition, dict):
            raise K12MigrationError(f"{label}/{language} lacks acquisition metadata")
        report_path = _safe_artifact(
            root, acquisition.get("report_path"), label=f"{label}/{language} report"
        )
        report = _load_object(report_path, label=f"{label}/{language} report")
        report_hash = _verify_payload(
            report, "report_payload_sha256", label=f"{label}/{language} report"
        )
        if acquisition.get("report_payload_sha256") != report_hash:
            raise K12MigrationError(f"{label}/{language} report hash metadata mismatch")
        outputs = report.get("outputs")
        if not isinstance(outputs, dict):
            raise K12MigrationError(f"{label}/{language} report lacks outputs")
        for split in ("train", "validation_reserve"):
            entry = raw.get(split)
            output = outputs.get(f"{split}.jsonl")
            if not isinstance(entry, dict) or not isinstance(output, dict):
                raise K12MigrationError(f"{label}/{language}/{split} metadata is invalid")
            artifact = _safe_artifact(
                root, entry.get("path"), label=f"{label}/{language}/{split}"
            )
            expected = entry.get("sha256")
            if expected != output.get("sha256") or sha256_file(artifact) != expected:
                raise K12MigrationError(f"{label}/{language}/{split} hash mismatch")
        for name, output in outputs.items():
            if not isinstance(output, dict):
                raise K12MigrationError(f"{label}/{language}/{name} output is invalid")
            artifact = _safe_artifact(
                report_path.parent,
                output.get("path", name),
                label=f"{label}/{language}/{name}",
            )
            if sha256_file(artifact) != output.get("sha256"):
                raise K12MigrationError(f"{label}/{language}/{name} changed")
    return manifest


def _load_bootstrap_manifest_only(root: Path, *, label: str) -> dict[str, Any]:
    manifest_path = root.resolve() / "bootstrap_manifest.json"
    manifest = _load_object(manifest_path, label=f"{label} manifest")
    _verify_payload(manifest, "manifest_sha256", label=f"{label} manifest")
    if not isinstance(manifest.get("languages"), dict):
        raise K12MigrationError(f"{label} has no language entries")
    return manifest


def _verify_bootstrap_entry(
    root: Path, manifest: Mapping[str, Any], language: str, *, label: str
) -> tuple[dict[str, Any], Path]:
    raw = manifest.get("languages", {}).get(language)
    if not isinstance(raw, dict):
        raise K12MigrationError(f"{label} lacks {language}")
    acquisition = raw.get("acquisition")
    if not isinstance(acquisition, dict):
        raise K12MigrationError(f"{label}/{language} lacks acquisition metadata")
    report_path = _safe_artifact(
        root, acquisition.get("report_path"), label=f"{label}/{language} report"
    )
    report = _load_object(report_path, label=f"{label}/{language} report")
    report_hash = _verify_payload(
        report, "report_payload_sha256", label=f"{label}/{language} report"
    )
    if acquisition.get("report_payload_sha256") != report_hash:
        raise K12MigrationError(f"{label}/{language} report identity mismatch")
    outputs = report.get("outputs")
    if not isinstance(outputs, dict):
        raise K12MigrationError(f"{label}/{language} report lacks outputs")
    for name, output in outputs.items():
        if not isinstance(output, dict):
            raise K12MigrationError(f"{label}/{language}/{name} output is invalid")
        artifact = _safe_artifact(
            report_path.parent,
            output.get("path", name),
            label=f"{label}/{language}/{name}",
        )
        if sha256_file(artifact) != output.get("sha256"):
            raise K12MigrationError(f"{label}/{language}/{name} changed")
    for split, name in (
        ("train", "train.jsonl"),
        ("validation_reserve", "validation_reserve.jsonl"),
    ):
        entry = raw.get(split)
        if (
            not isinstance(entry, dict)
            or entry.get("sha256") != outputs.get(name, {}).get("sha256")
        ):
            raise K12MigrationError(f"{label}/{language}/{split} metadata mismatch")
    return copy.deepcopy(raw), report_path.parent


def _load_release_manifests_only(
    root: Path, *, label: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = root.resolve()
    manifest = _load_object(root / "corpus_manifest.json", label=f"{label} manifest")
    manifest_hash = _verify_payload(
        manifest, "manifest_sha256", label=f"{label} manifest"
    )
    hashes = _load_object(root / "hash_manifest.json", label=f"{label} hash manifest")
    _verify_payload(
        hashes, "hash_manifest_payload_sha256", label=f"{label} hash manifest"
    )
    if (
        manifest.get("ready") is not True
        or manifest.get("release_status") != "ready"
        or hashes.get("corpus_manifest_payload_sha256") != manifest_hash
        or not isinstance(hashes.get("files"), dict)
    ):
        raise K12MigrationError(f"{label} manifest pair is not a ready release")
    return manifest, hashes


def _install_or_verify(
    source: Path, target: Path, *, force_copy: bool = False
) -> str:
    if not target.exists() and not target.is_symlink():
        return _install_file(source, target, force_copy=force_copy)
    if target.is_symlink() or not target.is_file() or sha256_file(target) != sha256_file(source):
        raise K12MigrationError(f"partial worker target differs: {target}")
    same_inode = (source.stat().st_dev, source.stat().st_ino) == (
        target.stat().st_dev,
        target.stat().st_ino,
    )
    if (force_copy or source.stat().st_mode & 0o222) and same_inode:
        raise K12MigrationError(f"partial worker target shares forbidden inode: {target}")
    if target.stat().st_mode & 0o222:
        os.chmod(target, target.stat().st_mode & ~0o222)
    if same_inode:
        return "hardlink_read_only_source"
    if force_copy:
        return "copy_predecessor_then_make_read_only"
    if source.stat().st_mode & 0o222:
        return "copy_writable_source_then_make_read_only"
    return "verified_existing_copy"


def _publish_verified_worker_file(source: Path, target: Path) -> str:
    """Publish an already hash-verified, read-only worker artifact by inode."""

    if source.is_symlink() or not source.is_file():
        raise K12MigrationError(f"worker artifact is not a regular file: {source}")
    if source.stat().st_mode & 0o222:
        raise K12MigrationError(f"worker artifact is writable: {source}")
    if target.exists() or target.is_symlink():
        raise K12MigrationError(f"publication target already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError as error:
        raise K12MigrationError(
            f"cannot publish verified worker artifact {source}: {error}"
        ) from error
    source_stat = source.stat()
    target_stat = target.stat()
    if (source_stat.st_dev, source_stat.st_ino) != (
        target_stat.st_dev,
        target_stat.st_ino,
    ):
        raise K12MigrationError(f"worker publication did not share inode: {target}")
    return "hardlink_verified_read_only_worker"


def _load_worker_receipt(path: Path, *, command: str) -> dict[str, Any]:
    receipt = _load_object(path, label=f"{command} worker receipt")
    _verify_payload(receipt, "receipt_sha256", label=f"{command} worker receipt")
    if receipt.get("command") != command or receipt.get("status") != "complete":
        raise K12MigrationError(f"invalid {command} worker receipt: {path}")
    return receipt


def _subset_plan(plan: Mapping[str, Any], languages: Sequence[str]) -> dict[str, Any]:
    selected = set(languages)
    result = copy.deepcopy(dict(plan))
    result.pop("plan_sha256", None)
    result["physical_pool"] = {
        language: copy.deepcopy(plan["physical_pool"][language])
        for language in sorted(selected)
    }
    for tier_name, tier in result["tiers"].items():
        tier["languages"] = [language for language in tier["languages"] if language in selected]
        for field in ("availability_tokens", "probabilities", "target_exposure_tokens"):
            values = tier.get(field)
            if isinstance(values, dict):
                tier[field] = {
                    language: values[language]
                    for language in sorted(selected)
                    if language in values
                }
    provenance = result.setdefault("provenance", {})
    provenance["migration_delta"] = {
        "tool_id": TOOL_ID,
        "full_successor_plan_sha256": plan["plan_sha256"],
        "languages": sorted(selected),
    }
    result["plan_sha256"] = canonical_json_sha256(result)
    return result


def build_migration_contract(
    *,
    predecessor_plan: Mapping[str, Any],
    successor_plan: Mapping[str, Any],
    predecessor_release: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare plans and freeze physical, metadata, and acquisition deltas."""

    _validate_transition_shape(predecessor_plan, successor_plan)
    release_languages = predecessor_release.get("languages")
    if not isinstance(release_languages, dict) or set(release_languages) != set(
        successor_plan["physical_pool"]
    ):
        raise K12MigrationError("predecessor release coverage differs from the plans")
    changed_physical: list[str] = []
    increased: list[str] = []
    decreased: list[str] = []
    acquisition: list[str] = []
    exposure_changed: list[str] = []
    for language in sorted(successor_plan["physical_pool"]):
        old_physical = _physical_entry(predecessor_plan, language)
        new_physical = _physical_entry(successor_plan, language)
        _validate_language_against_plan(
            language,
            release_languages[language],
            predecessor_plan,
            require_exposure=True,
        )
        if old_physical != new_physical:
            changed_physical.append(language)
        old_target = int(old_physical["physical_target_tokens"])
        new_target = int(new_physical["physical_target_tokens"])
        if new_target > old_target:
            increased.append(language)
        elif new_target < old_target:
            decreased.append(language)
        available = int(release_languages[language]["train"].get("available_tokens", 0))
        if new_target > available:
            acquisition.append(language)
        old_exposure = {
            tier: _tier_exposure(predecessor_plan, tier, language)
            for tier in OLD_TIERS
            if _tier_exposure(predecessor_plan, tier, language) is not None
        }
        new_exposure = {
            tier: _tier_exposure(successor_plan, tier, language)
            for tier in NEW_TIERS
            if _tier_exposure(successor_plan, tier, language) is not None
        }
        if old_exposure != new_exposure:
            exposure_changed.append(language)
    if not set(acquisition).issubset(increased):
        raise K12MigrationError("acquisition languages must be a subset of increased pools")
    reused = sorted(set(successor_plan["physical_pool"]) - set(changed_physical))
    expected_changed = EXPECTED_INCREASED | REMOVED_FROM_K16
    expected_exposure_changed = expected_changed | {"eng_Latn"}
    exact_drift = {
        "changed_physical_languages": (set(changed_physical), expected_changed),
        "increased_physical_languages": (set(increased), EXPECTED_INCREASED),
        "decreased_physical_languages": (set(decreased), REMOVED_FROM_K16),
        "acquisition_languages": (set(acquisition), EXPECTED_ACQUISITION),
        "exposure_changed_languages": (
            set(exposure_changed),
            expected_exposure_changed,
        ),
    }
    drift = [name for name, (observed, expected) in exact_drift.items() if observed != expected]
    if drift:
        raise K12MigrationError(
            "K16-to-K12 migration differs from the frozen predecessor delta: "
            + ", ".join(drift)
        )
    return {
        "changed_physical_languages": changed_physical,
        "increased_physical_languages": increased,
        "decreased_physical_languages": decreased,
        "acquisition_languages": acquisition,
        "delta_finalize_languages": changed_physical,
        "reused_physical_languages": reused,
        "exposure_changed_languages": exposure_changed,
        "metadata_only_refresh_languages": sorted(set(exposure_changed) - set(changed_physical)),
        "counts": {
            "changed_physical": len(changed_physical),
            "increased_physical": len(increased),
            "decreased_physical": len(decreased),
            "acquisition": len(acquisition),
            "delta_finalize": len(changed_physical),
            "reused_physical": len(reused),
            "exposure_changed": len(exposure_changed),
        },
    }


def prepare_migration(
    *,
    predecessor_plan_path: Path,
    predecessor_release_dir: Path,
    adoption_manifest_path: Path,
    language_map_args: Sequence[str],
    successor_plan_path: Path | None = None,
    delta_plan_path: Path | None = None,
    acquisition_language_map_path: Path | None = None,
    migration_plan_path: Path | None = None,
    receipt_path: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build the K12 plan from predecessor-pinned inputs and freeze its delta."""

    predecessor_plan_path = predecessor_plan_path.resolve()
    predecessor_release_dir = predecessor_release_dir.resolve()
    adoption_manifest_path = adoption_manifest_path.resolve()
    adoption = _verify_completed_adoption(adoption_manifest_path)
    predecessor_root = Path(str(adoption["predecessor_root"])).resolve()
    successor_root = Path(str(adoption["successor_root"])).resolve()
    expected_adoption_path = (
        successor_root / "corpus/k12_migration/adoption_manifest.json"
    ).resolve()
    if adoption_manifest_path != expected_adoption_path:
        raise K12MigrationError(
            f"adoption manifest must use the canonical successor path: {expected_adoption_path}"
        )
    try:
        predecessor_plan_path.relative_to(predecessor_root)
        predecessor_release_dir.relative_to(predecessor_root)
    except ValueError as error:
        raise K12MigrationError(
            "predecessor plan/release are not under the adoption predecessor root"
        ) from error
    predecessor = _verify_plan(predecessor_plan_path, label="predecessor sampling")
    predecessor_release, _ = _verify_release(
        predecessor_release_dir, label="predecessor release"
    )
    predecessor_bootstrap_meta = predecessor_release.get("inputs", {}).get(
        "bootstrap_manifest"
    )
    if not isinstance(predecessor_bootstrap_meta, dict):
        raise K12MigrationError("predecessor release lacks bootstrap-manifest lineage")
    predecessor_bootstrap_manifest = Path(
        str(predecessor_bootstrap_meta.get("path", ""))
    ).resolve()
    predecessor_bootstrap = _verify_bootstrap(
        predecessor_bootstrap_manifest.parent, label="predecessor bootstrap"
    )
    if (
        predecessor_bootstrap_meta.get("sha256")
        != sha256_file(predecessor_bootstrap_manifest)
        or predecessor_bootstrap.get("manifest_sha256")
        != predecessor_bootstrap_meta.get(
            "payload_sha256", predecessor_bootstrap["manifest_sha256"]
        )
    ):
        raise K12MigrationError("predecessor release/bootstrap lineage mismatch")
    provenance = predecessor.get("provenance")
    if not isinstance(provenance, dict):
        raise K12MigrationError("predecessor plan lacks provenance")
    required_paths = {
        "calibration": (
            successor_root / "corpus/token_calibration.json",
            "calibration_sha256",
        ),
        "source manifest": (
            successor_root / "corpus/source_lock/source_materialization_manifest.json",
            "source_manifest_file_sha256",
        ),
        "tokenizer": (
            successor_root / "corpus/tokenizer/sp_unigram_64k/tokenizer.model",
            "tokenizer_model_sha256",
        ),
    }
    pinned: dict[str, Path] = {}
    for label, (path, hash_key) in required_paths.items():
        path = path.resolve()
        if path.is_symlink() or not path.is_file() or sha256_file(path) != provenance.get(hash_key):
            raise K12MigrationError(f"adopted predecessor-pinned {label} changed: {path}")
        pinned[label] = path
    successor = build_plan_artifact(
        calibration_path=pinned["calibration"],
        language_map_args=list(language_map_args),
        source_manifest_path=pinned["source manifest"],
        tokenizer_model_path=pinned["tokenizer"],
        target_train_tokens=int(predecessor["train_tokens_per_set"]),
        alpha=float(predecessor["alpha"]),
        validation_cap_tokens=int(predecessor["validation_cap_tokens"]),
        sampling_seed=int(predecessor["sampling_seed"]),
    )
    transition = build_migration_contract(
        predecessor_plan=predecessor,
        successor_plan=successor,
        predecessor_release=predecessor_release,
    )
    delta = _subset_plan(successor, transition["delta_finalize_languages"])
    successor_output = successor_plan_path.resolve() if successor_plan_path else None
    delta_output = delta_plan_path.resolve() if delta_plan_path else None
    acquisition_map_output = (
        acquisition_language_map_path.resolve()
        if acquisition_language_map_path is not None
        else None
    )
    migration_output = migration_plan_path.resolve() if migration_plan_path else None
    migration: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_id": TOOL_ID,
        "status": "planned" if dry_run else "prepared",
        "predecessor": {
            "sampling_plan": {
                "path": str(predecessor_plan_path),
                "file_sha256": sha256_file(predecessor_plan_path),
                "payload_sha256": predecessor["plan_sha256"],
            },
            "release": {
                "path": str(predecessor_release_dir),
                "corpus_manifest_sha256": sha256_file(
                    predecessor_release_dir / "corpus_manifest.json"
                ),
                "corpus_manifest_payload_sha256": predecessor_release["manifest_sha256"],
            },
            "production_bootstrap": {
                "path": str(predecessor_bootstrap_manifest.parent),
                "manifest_file_sha256": sha256_file(predecessor_bootstrap_manifest),
                "manifest_payload_sha256": predecessor_bootstrap["manifest_sha256"],
            },
        },
        "successor": {
            "sampling_plan": {
                "path": str(successor_output) if successor_output else None,
                "payload_sha256": successor["plan_sha256"],
            },
            "delta_sampling_plan": {
                "path": str(delta_output) if delta_output else None,
                "payload_sha256": delta["plan_sha256"],
            },
            "acquisition_language_map": {
                "path": str(acquisition_map_output) if acquisition_map_output else None,
            },
        },
        "pinned_inputs": {
            label.replace(" ", "_"): {"path": str(path), "sha256": sha256_file(path)}
            for label, path in pinned.items()
        },
        "upstream_adoption": {
            "path": str(adoption_manifest_path),
            "file_sha256": sha256_file(adoption_manifest_path),
            "payload_sha256": adoption["adoption_manifest_sha256"],
            "predecessor_root": str(predecessor_root),
            "successor_root": str(successor_root),
        },
        "transition": transition,
        "canonical_audit_path_policy": (
            "all adopted absolute paths must remain under the final pipeline release root; "
            "otherwise re-home and re-hash the full pinned artifact graph before audit"
        ),
    }
    acquisition_map = {
        # This artifact is consumed by bootstrap_fineweb_v2, whose language-map
        # contract is independent of the migration-plan schema and requires v2.
        "schema_version": LANGUAGE_MAP_SCHEMA_VERSION,
        "language_set_id": "multilingual_moe_ab_v2_K12_incremental_acquisition",
        "0": {"languages": transition["acquisition_languages"]},
        "provenance": {
            "tool_id": TOOL_ID,
            "successor_sampling_plan_sha256": successor["plan_sha256"],
            "selection_rule": (
                "new physical target exceeds predecessor acquired train pool"
            ),
        },
    }
    migration["execution_contract"] = {
        "acquisition_worker_count": len(transition["acquisition_languages"]),
        "acquisition_array": f"0-{len(transition['acquisition_languages']) - 1}",
        "acquisition_language_order": transition["acquisition_languages"],
        "worker_interface": (
            "bootstrap_fineweb_v2 --language-map K200_IDENTITY_MAP "
            "--language-selection-map ACQUISITION_MAP --sampling-plan SUCCESSOR_PLAN "
            "--incremental-from PREDECESSOR_BOOTSTRAP --language-index"
        ),
        "merge_interface": (
            "bootstrap_fineweb_v2 --language-map K200_IDENTITY_MAP "
            "--language-selection-map ACQUISITION_MAP --sampling-plan SUCCESSOR_PLAN "
            "--incremental-from PREDECESSOR_BOOTSTRAP --merge-summary"
        ),
        "required_result": "exactly-nine-language hash-valid bootstrap manifest",
    }
    migration["migration_plan_sha256"] = canonical_json_sha256(migration)
    if dry_run:
        return {
            "migration": migration,
            "successor_plan": successor,
            "delta_plan": delta,
            "acquisition_language_map": acquisition_map,
        }
    if not all(
        (
            successor_output,
            delta_output,
            acquisition_map_output,
            migration_output,
            receipt_path,
        )
    ):
        raise K12MigrationError(
            "non-dry-run prepare requires successor, delta, acquisition-map, "
            "migration, and receipt paths"
        )
    assert (
        successor_output is not None
        and delta_output is not None
        and acquisition_map_output is not None
        and migration_output is not None
    )
    for output in (
        successor_output,
        delta_output,
        acquisition_map_output,
        migration_output,
        receipt_path.resolve(),
    ):
        try:
            output.relative_to(successor_root)
        except ValueError as error:
            raise K12MigrationError(
                f"K12 successor artifact must be under {successor_root}: {output}"
            ) from error
    _reject_output_inside_inputs(
        migration_output.parent, [predecessor_release_dir]
    )
    _write_frozen_json(successor_output, successor)
    _write_frozen_json(delta_output, delta)
    _write_frozen_json(acquisition_map_output, acquisition_map)
    migration["successor"]["sampling_plan"]["file_sha256"] = sha256_file(successor_output)
    migration["successor"]["delta_sampling_plan"]["file_sha256"] = sha256_file(delta_output)
    migration["successor"]["acquisition_language_map"]["file_sha256"] = sha256_file(
        acquisition_map_output
    )
    migration.pop("migration_plan_sha256", None)
    migration["migration_plan_sha256"] = canonical_json_sha256(migration)
    _write_frozen_json(migration_output, migration)
    receipt = _receipt(
        "prepare",
        {
            "migration_plan": {
                "path": str(migration_output),
                "sha256": sha256_file(migration_output),
                "payload_sha256": migration["migration_plan_sha256"],
            },
            "successor_sampling_plan": {
                "path": str(successor_output),
                "sha256": sha256_file(successor_output),
                "payload_sha256": successor["plan_sha256"],
            },
            "delta_sampling_plan": {
                "path": str(delta_output),
                "sha256": sha256_file(delta_output),
                "payload_sha256": delta["plan_sha256"],
            },
            "acquisition_language_map": {
                "path": str(acquisition_map_output),
                "sha256": sha256_file(acquisition_map_output),
                "languages": transition["acquisition_languages"],
            },
            "transition": transition,
        },
    )
    _write_frozen_json(receipt_path.resolve(), receipt)
    return receipt


def _load_migration(path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    migration = _load_object(path.resolve(), label="K12 migration plan")
    _verify_payload(migration, "migration_plan_sha256", label="K12 migration plan")
    if migration.get("tool_id") != TOOL_ID or migration.get("status") != "prepared":
        raise K12MigrationError("K12 migration plan is not prepared")
    adoption_meta = migration.get("upstream_adoption")
    if not isinstance(adoption_meta, dict):
        raise K12MigrationError("K12 migration plan lacks upstream-adoption binding")
    adoption_path = Path(str(adoption_meta.get("path", ""))).resolve()
    adoption = _load_object(adoption_path, label="upstream adoption manifest")
    adoption_hash = _verify_payload(
        adoption, "adoption_manifest_sha256", label="upstream adoption manifest"
    )
    predecessor_root = Path(str(adoption_meta.get("predecessor_root", ""))).resolve()
    successor_root = Path(str(adoption_meta.get("successor_root", ""))).resolve()
    if (
        predecessor_root == successor_root
        or adoption_meta.get("file_sha256") != sha256_file(adoption_path)
        or adoption_meta.get("payload_sha256") != adoption_hash
        or Path(str(adoption.get("predecessor_root", ""))).resolve()
        != predecessor_root
        or Path(str(adoption.get("successor_root", ""))).resolve() != successor_root
    ):
        raise K12MigrationError("K12 upstream-adoption binding changed")
    successor_meta = migration.get("successor")
    if not isinstance(successor_meta, dict):
        raise K12MigrationError("K12 migration plan lacks successor metadata")
    full_meta = successor_meta.get("sampling_plan")
    delta_meta = successor_meta.get("delta_sampling_plan")
    if not isinstance(full_meta, dict) or not isinstance(delta_meta, dict):
        raise K12MigrationError("K12 migration plan lacks plan artifacts")
    full_path = Path(str(full_meta.get("path", ""))).resolve()
    delta_path = Path(str(delta_meta.get("path", ""))).resolve()
    full = _verify_plan(full_path, label="successor sampling")
    delta = _verify_plan(delta_path, label="delta sampling")
    for meta, candidate, payload in ((full_meta, full_path, full), (delta_meta, delta_path, delta)):
        if meta.get("file_sha256") != sha256_file(candidate) or meta.get(
            "payload_sha256"
        ) != payload.get("plan_sha256"):
            raise K12MigrationError(f"migration-pinned plan changed: {candidate}")
    acquisition_meta = successor_meta.get("acquisition_language_map")
    if not isinstance(acquisition_meta, dict):
        raise K12MigrationError("K12 migration plan lacks acquisition language map")
    acquisition_path = Path(str(acquisition_meta.get("path", ""))).resolve()
    acquisition_map = _load_object(acquisition_path, label="acquisition language map")
    acquisition_languages = acquisition_map.get("0", {}).get("languages")
    if (
        int(acquisition_map.get("schema_version", 0)) < LANGUAGE_MAP_SCHEMA_VERSION
        or acquisition_meta.get("file_sha256") != sha256_file(acquisition_path)
        or acquisition_languages != migration["transition"]["acquisition_languages"]
    ):
        raise K12MigrationError("migration-pinned acquisition language map changed")
    for candidate in (full_path, delta_path, acquisition_path, path.resolve()):
        try:
            candidate.relative_to(successor_root)
        except ValueError as error:
            raise K12MigrationError(
                f"successor migration artifact escapes {successor_root}: {candidate}"
            ) from error
    return migration, full, delta


def _migration_roots(migration: Mapping[str, Any]) -> tuple[Path, Path]:
    adoption = migration["upstream_adoption"]
    return (
        Path(str(adoption["predecessor_root"])).resolve(),
        Path(str(adoption["successor_root"])).resolve(),
    )


def _require_under(path: Path, root: Path, *, label: str) -> None:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as error:
        raise K12MigrationError(f"{label} must be under {root}: {path}") from error


def _bootstrap_entry_source(
    root: Path, manifest: Mapping[str, Any], language: str
) -> tuple[dict[str, Any], Path]:
    raw = manifest["languages"].get(language)
    if not isinstance(raw, dict):
        raise K12MigrationError(f"bootstrap source lacks {language}")
    report = raw.get("acquisition", {}).get("report_path")
    report_path = _safe_artifact(root, report, label=f"bootstrap/{language}/report")
    return raw, report_path.parent


def bootstrap_merge_worker(
    *,
    migration_plan_path: Path,
    predecessor_bootstrap_dir: Path,
    incremental_bootstrap_dir: Path,
    work_root: Path,
    language_index: int,
) -> dict[str, Any]:
    """Materialize one independently owned bootstrap language for a Slurm array."""

    migration, full_plan, _ = _load_migration(migration_plan_path)
    predecessor_root, successor_root = _migration_roots(migration)
    predecessor_bootstrap_dir = predecessor_bootstrap_dir.resolve()
    incremental_bootstrap_dir = incremental_bootstrap_dir.resolve()
    work_root = work_root.resolve()
    _require_under(
        predecessor_bootstrap_dir, predecessor_root, label="predecessor bootstrap"
    )
    _require_under(
        incremental_bootstrap_dir, successor_root, label="incremental bootstrap"
    )
    _require_under(work_root, successor_root, label="bootstrap merge work root")
    languages = _tier_languages(full_plan, "K200")
    if not 0 <= int(language_index) < len(languages):
        raise K12MigrationError(f"bootstrap language index is out of range: {language_index}")
    language = languages[int(language_index)]
    predecessor = _load_bootstrap_manifest_only(
        predecessor_bootstrap_dir, label="predecessor bootstrap"
    )
    incremental = _load_bootstrap_manifest_only(
        incremental_bootstrap_dir, label="incremental bootstrap"
    )
    acquisition = set(migration["transition"]["acquisition_languages"])
    if set(predecessor["languages"]) != set(languages) or set(
        incremental["languages"]
    ) != acquisition:
        raise K12MigrationError("bootstrap worker input coverage differs from migration")
    pinned = migration["predecessor"]["production_bootstrap"]
    if (
        Path(str(pinned["path"])).resolve() != predecessor_bootstrap_dir
        or pinned["manifest_file_sha256"]
        != sha256_file(predecessor_bootstrap_dir / "bootstrap_manifest.json")
        or pinned["manifest_payload_sha256"] != predecessor["manifest_sha256"]
    ):
        raise K12MigrationError("bootstrap worker predecessor is not migration-pinned")
    source_root = (
        incremental_bootstrap_dir if language in acquisition else predecessor_bootstrap_dir
    )
    source_manifest = incremental if language in acquisition else predecessor
    entry, source_language_dir = _verify_bootstrap_entry(
        source_root, source_manifest, language, label="bootstrap worker source"
    )
    report = _load_object(
        source_language_dir / "bootstrap_report.json", label=f"{language} report"
    )
    if language in acquisition:
        production = report.get("run_config", {}).get("production_target")
        extension = report.get("run_config", {}).get("incremental_extension")
        predecessor_hash = predecessor["languages"][language]["acquisition"][
            "report_payload_sha256"
        ]
        if (
            not isinstance(production, dict)
            or production.get("sampling_plan_sha256") != full_plan["plan_sha256"]
            or not isinstance(extension, dict)
            or extension.get("mode") != "verified_full_deterministic_rebuild"
            or extension.get("predecessor_report_payload_sha256") != predecessor_hash
        ):
            raise K12MigrationError(f"{language}: incremental lineage is invalid")
    target_dir = work_root / "bootstrap_languages" / language
    installed: dict[str, Any] = {}
    for source in sorted(source_language_dir.iterdir()):
        if source.is_symlink():
            raise K12MigrationError(f"bootstrap source contains symlink: {source}")
        if not source.is_file():
            continue
        target = target_dir / source.name
        method = _install_or_verify(
            source, target, force_copy=language not in acquisition
        )
        installed[source.name] = {
            "sha256": sha256_file(target),
            "size_bytes": target.stat().st_size,
            "method": method,
            "mode": target.stat().st_mode & 0o777,
        }
    receipt = _receipt(
        "bootstrap-merge-worker",
        {
            "migration_plan_sha256": migration["migration_plan_sha256"],
            "language_index": int(language_index),
            "language": language,
            "source": "incremental" if language in acquisition else "predecessor",
            "source_bootstrap_manifest_sha256": source_manifest["manifest_sha256"],
            "entry": entry,
            "installed_artifacts": installed,
            "work_language_dir": str(target_dir),
            "predecessor_inode_sharing": False,
        },
    )
    receipt_path = work_root / "receipts" / f"bootstrap.{int(language_index):03d}.json"
    _write_frozen_json(receipt_path, receipt)
    return receipt


def finalize_bootstrap_merge(
    *,
    migration_plan_path: Path,
    predecessor_bootstrap_dir: Path,
    incremental_bootstrap_dir: Path,
    work_root: Path,
    output_dir: Path,
    receipt_path: Path,
) -> dict[str, Any]:
    """Verify all bootstrap workers and atomically publish shared metadata."""

    migration, full_plan, _ = _load_migration(migration_plan_path)
    predecessor_root, successor_root = _migration_roots(migration)
    predecessor_bootstrap_dir = predecessor_bootstrap_dir.resolve()
    incremental_bootstrap_dir = incremental_bootstrap_dir.resolve()
    work_root = work_root.resolve()
    output_dir = output_dir.resolve()
    _require_under(
        predecessor_bootstrap_dir, predecessor_root, label="predecessor bootstrap"
    )
    _require_under(
        incremental_bootstrap_dir, successor_root, label="incremental bootstrap"
    )
    _require_under(work_root, successor_root, label="bootstrap merge work root")
    _require_under(output_dir, successor_root, label="merged bootstrap")
    _require_under(receipt_path.resolve(), successor_root, label="bootstrap receipt")
    predecessor = _load_bootstrap_manifest_only(
        predecessor_bootstrap_dir, label="predecessor bootstrap"
    )
    incremental = _load_bootstrap_manifest_only(
        incremental_bootstrap_dir, label="incremental bootstrap"
    )
    languages = _tier_languages(full_plan, "K200")
    acquisition = set(migration["transition"]["acquisition_languages"])
    if set(predecessor["languages"]) != set(languages) or set(
        incremental["languages"]
    ) != acquisition:
        raise K12MigrationError("bootstrap summary input coverage differs from migration")
    pinned = migration["predecessor"]["production_bootstrap"]
    if (
        Path(str(pinned["path"])).resolve() != predecessor_bootstrap_dir
        or pinned["manifest_file_sha256"]
        != sha256_file(predecessor_bootstrap_dir / "bootstrap_manifest.json")
        or pinned["manifest_payload_sha256"] != predecessor["manifest_sha256"]
    ):
        raise K12MigrationError("bootstrap summary predecessor is not migration-pinned")
    if output_dir.exists() or output_dir.is_symlink():
        raise K12MigrationError(f"bootstrap migration output already exists: {output_dir}")
    staging = output_dir.with_name(f".{output_dir.name}.partial-{uuid.uuid4().hex}")
    staging.mkdir(parents=True)
    entries: dict[str, Any] = {}
    sources: dict[str, str] = {}
    worker_receipts: dict[str, str] = {}
    install_methods: dict[str, str] = {}
    try:
        for index, language in enumerate(languages):
            worker_path = work_root / "receipts" / f"bootstrap.{index:03d}.json"
            worker = _load_worker_receipt(
                worker_path, command="bootstrap-merge-worker"
            )
            expected_source = "incremental" if language in acquisition else "predecessor"
            expected_manifest = (
                incremental if expected_source == "incremental" else predecessor
            )
            if (
                worker.get("migration_plan_sha256")
                != migration["migration_plan_sha256"]
                or worker.get("language_index") != index
                or worker.get("language") != language
                or worker.get("source") != expected_source
                or worker.get("source_bootstrap_manifest_sha256")
                != expected_manifest["manifest_sha256"]
                or worker.get("predecessor_inode_sharing") is not False
            ):
                raise K12MigrationError(f"bootstrap worker receipt mismatch: {language}")
            source_dir = Path(str(worker["work_language_dir"])).resolve()
            _require_under(source_dir, work_root, label=f"{language} worker directory")
            installed = worker.get("installed_artifacts")
            if not isinstance(installed, dict) or not installed:
                raise K12MigrationError(f"bootstrap worker has no artifacts: {language}")
            predecessor_language_dir: Path | None = None
            if expected_source == "predecessor":
                _, predecessor_language_dir = _bootstrap_entry_source(
                    predecessor_bootstrap_dir, predecessor, language
                )
            for name, raw in installed.items():
                if Path(name).name != name:
                    raise K12MigrationError(
                        f"bootstrap worker artifact name is invalid: {language}/{name}"
                    )
                source = _safe_artifact(source_dir, name, label=f"{language} worker artifact")
                if (
                    not isinstance(raw, dict)
                    or sha256_file(source) != raw.get("sha256")
                    or source.stat().st_mode & 0o222
                ):
                    raise K12MigrationError(f"bootstrap worker artifact changed: {source}")
                if predecessor_language_dir is not None:
                    predecessor_source = _safe_artifact(
                        predecessor_language_dir,
                        name,
                        label=f"{language} predecessor bootstrap artifact",
                    )
                    if (
                        raw.get("method")
                        != "copy_predecessor_then_make_read_only"
                        or (source.stat().st_dev, source.stat().st_ino)
                        == (
                            predecessor_source.stat().st_dev,
                            predecessor_source.stat().st_ino,
                        )
                    ):
                        raise K12MigrationError(
                            f"bootstrap worker shares predecessor inode: {language}/{name}"
                        )
                relative = f"{language}/{name}"
                install_methods[relative] = _publish_verified_worker_file(
                    source, staging / relative
                )
            entry = copy.deepcopy(worker.get("entry"))
            if not isinstance(entry, dict):
                raise K12MigrationError(f"bootstrap worker entry is invalid: {language}")
            entry["acquisition"]["report_path"] = f"{language}/bootstrap_report.json"
            entry["train"]["path"] = f"{language}/train.jsonl"
            entry["validation_reserve"]["path"] = f"{language}/validation_reserve.jsonl"
            entries[language] = entry
            sources[language] = expected_source
            worker_receipts[language] = sha256_file(worker_path)
        provenance = copy.deepcopy(predecessor.get("provenance", {}))
        provenance.update(
            {
                "tool_id": "fineweb_ab_v2_bootstrap_v1",
                "sampling_plan_file_sha256": migration["successor"]["sampling_plan"][
                    "file_sha256"
                ],
                "sampling_plan_payload_sha256": full_plan["plan_sha256"],
                "tokenizer_acquisition_plan_file_sha256": None,
                "tokenizer_acquisition_plan_payload_sha256": None,
                "incremental_mode": "verified_full_deterministic_rebuild",
                "k12_migration": {
                    "tool_id": TOOL_ID,
                    "migration_plan_sha256": migration["migration_plan_sha256"],
                    "predecessor_bootstrap_manifest_sha256": predecessor[
                        "manifest_sha256"
                    ],
                    "incremental_bootstrap_manifest_sha256": incremental[
                        "manifest_sha256"
                    ],
                    "entry_sources": sources,
                    "worker_receipts": worker_receipts,
                },
            }
        )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "provenance": provenance,
            "languages": entries,
        }
        manifest["manifest_sha256"] = canonical_json_sha256(manifest)
        _write_frozen_json(staging / "bootstrap_manifest.json", manifest)
        summary = {
            "schema_version": SCHEMA_VERSION,
            "tool_id": "fineweb_ab_v2_bootstrap_v1",
            "languages": languages,
            "report_payload_sha256": {
                language: entries[language]["acquisition"]["report_payload_sha256"]
                for language in languages
            },
            "bootstrap_manifest_payload_sha256": manifest["manifest_sha256"],
        }
        summary["summary_sha256"] = canonical_json_sha256(summary)
        _write_frozen_json(staging / "bootstrap_summary.json", summary)
        delta_manifest = copy.deepcopy(manifest)
        delta_manifest["provenance"]["view"] = "changed_physical_languages_only"
        delta_manifest["languages"] = {
            language: delta_manifest["languages"][language]
            for language in migration["transition"]["delta_finalize_languages"]
        }
        delta_manifest.pop("manifest_sha256", None)
        delta_manifest["manifest_sha256"] = canonical_json_sha256(delta_manifest)
        _write_frozen_json(staging / "bootstrap_delta_manifest.json", delta_manifest)
        staging.replace(output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    receipt = _receipt(
        "bootstrap-merge",
        {
            "migration_plan_sha256": migration["migration_plan_sha256"],
            "output_dir": str(output_dir),
            "bootstrap_manifest": {
                "sha256": sha256_file(output_dir / "bootstrap_manifest.json"),
                "payload_sha256": manifest["manifest_sha256"],
            },
            "bootstrap_summary": {
                "sha256": sha256_file(output_dir / "bootstrap_summary.json"),
                "payload_sha256": summary["summary_sha256"],
            },
            "delta_bootstrap_manifest": {
                "sha256": sha256_file(output_dir / "bootstrap_delta_manifest.json"),
                "payload_sha256": delta_manifest["manifest_sha256"],
            },
            "worker_receipts": worker_receipts,
            "entry_sources": sources,
            "install_methods": install_methods,
            "predecessor_inode_sharing": False,
        },
    )
    _write_frozen_json(receipt_path.resolve(), receipt)
    return receipt


def merge_bootstraps(
    *,
    migration_plan_path: Path,
    predecessor_bootstrap_dir: Path,
    incremental_bootstrap_dir: Path,
    output_dir: Path,
    receipt_path: Path,
) -> dict[str, Any]:
    """Join predecessor and newly acquired entries into full and delta manifests."""

    migration, full_plan, _ = _load_migration(migration_plan_path)
    predecessor_root, successor_root = _migration_roots(migration)
    predecessor_bootstrap_dir = predecessor_bootstrap_dir.resolve()
    incremental_bootstrap_dir = incremental_bootstrap_dir.resolve()
    output_dir = output_dir.resolve()
    _require_under(
        predecessor_bootstrap_dir, predecessor_root, label="predecessor bootstrap"
    )
    for candidate, label in (
        (incremental_bootstrap_dir, "incremental bootstrap"),
        (output_dir, "merged bootstrap"),
        (receipt_path.resolve(), "bootstrap receipt"),
    ):
        _require_under(candidate, successor_root, label=label)
    _reject_output_inside_inputs(
        output_dir, [predecessor_bootstrap_dir, incremental_bootstrap_dir]
    )
    _reject_output_inside_inputs(
        receipt_path.resolve(),
        [predecessor_bootstrap_dir, incremental_bootstrap_dir, output_dir],
    )
    predecessor = _verify_bootstrap(predecessor_bootstrap_dir, label="predecessor bootstrap")
    incremental = _verify_bootstrap(incremental_bootstrap_dir, label="incremental bootstrap")
    pinned_bootstrap = migration.get("predecessor", {}).get("production_bootstrap")
    if (
        not isinstance(pinned_bootstrap, dict)
        or Path(str(pinned_bootstrap.get("path", ""))).resolve()
        != predecessor_bootstrap_dir
        or pinned_bootstrap.get("manifest_file_sha256")
        != sha256_file(predecessor_bootstrap_dir / "bootstrap_manifest.json")
        or pinned_bootstrap.get("manifest_payload_sha256")
        != predecessor.get("manifest_sha256")
    ):
        raise K12MigrationError("predecessor bootstrap differs from the migration-pinned input")
    transition = migration["transition"]
    acquisition = set(transition["acquisition_languages"])
    all_languages = set(full_plan["physical_pool"])
    if set(predecessor["languages"]) != all_languages:
        raise K12MigrationError("predecessor bootstrap does not cover the full plan")
    if set(incremental["languages"]) != acquisition:
        raise K12MigrationError(
            "incremental bootstrap must contain exactly the frozen acquisition languages"
        )
    if output_dir.exists() or output_dir.is_symlink():
        raise K12MigrationError(f"bootstrap migration output already exists: {output_dir}")
    staging = output_dir.with_name(f".{output_dir.name}.partial-{uuid.uuid4().hex}")
    staging.mkdir(parents=True)
    entries: dict[str, Any] = {}
    sources: dict[str, str] = {}
    install_methods: dict[str, str] = {}
    try:
        for language in sorted(all_languages):
            source_root = (
                incremental_bootstrap_dir
                if language in acquisition
                else predecessor_bootstrap_dir
            )
            source_manifest = incremental if language in acquisition else predecessor
            raw, language_dir = _bootstrap_entry_source(source_root, source_manifest, language)
            destination = staging / language
            destination.mkdir()
            for artifact in sorted(language_dir.iterdir()):
                if artifact.is_symlink():
                    raise K12MigrationError(f"bootstrap language contains symlink: {artifact}")
                if artifact.is_file():
                    relative = f"{language}/{artifact.name}"
                    install_methods[relative] = _install_file(
                        artifact,
                        destination / artifact.name,
                        force_copy=language not in acquisition,
                    )
            entry = copy.deepcopy(raw)
            entry["acquisition"]["report_path"] = f"{language}/bootstrap_report.json"
            entry["train"]["path"] = f"{language}/train.jsonl"
            entry["validation_reserve"]["path"] = f"{language}/validation_reserve.jsonl"
            entries[language] = entry
            sources[language] = "incremental" if language in acquisition else "predecessor"
            report = _load_object(destination / "bootstrap_report.json", label=f"{language} report")
            if language in acquisition:
                production = report.get("run_config", {}).get("production_target")
                if not isinstance(production, dict) or production.get(
                    "sampling_plan_sha256"
                ) != full_plan["plan_sha256"]:
                    raise K12MigrationError(
                        f"{language}: incremental acquisition belongs to another plan"
                    )
                extension = report.get("run_config", {}).get("incremental_extension")
                predecessor_report_hash = predecessor["languages"][language][
                    "acquisition"
                ]["report_payload_sha256"]
                if (
                    not isinstance(extension, dict)
                    or extension.get("mode") != "verified_full_deterministic_rebuild"
                    or extension.get("predecessor_report_payload_sha256")
                    != predecessor_report_hash
                ):
                    raise K12MigrationError(
                        f"{language}: incremental report is not tied to its predecessor"
                    )
        predecessor_provenance = predecessor.get("provenance")
        if not isinstance(predecessor_provenance, dict):
            raise K12MigrationError("predecessor bootstrap lacks provenance")
        provenance = copy.deepcopy(predecessor_provenance)
        provenance.update(
            {
                "tool_id": "fineweb_ab_v2_bootstrap_v1",
                "sampling_plan_file_sha256": migration["successor"]["sampling_plan"][
                    "file_sha256"
                ],
                "sampling_plan_payload_sha256": full_plan["plan_sha256"],
                "tokenizer_acquisition_plan_file_sha256": None,
                "tokenizer_acquisition_plan_payload_sha256": None,
                "incremental_mode": "verified_full_deterministic_rebuild",
                "k12_migration": {
                    "tool_id": TOOL_ID,
                    "migration_plan_sha256": migration["migration_plan_sha256"],
                    "predecessor_bootstrap_manifest_sha256": predecessor[
                        "manifest_sha256"
                    ],
                    "incremental_bootstrap_manifest_sha256": incremental[
                        "manifest_sha256"
                    ],
                    "entry_sources": sources,
                },
            }
        )
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "provenance": provenance,
            "languages": entries,
        }
        manifest["manifest_sha256"] = canonical_json_sha256(manifest)
        _write_frozen_json(staging / "bootstrap_manifest.json", manifest)
        summary: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "tool_id": "fineweb_ab_v2_bootstrap_v1",
            "languages": _tier_languages(full_plan, "K200"),
            "report_payload_sha256": {
                language: entries[language]["acquisition"]["report_payload_sha256"]
                for language in _tier_languages(full_plan, "K200")
            },
            "bootstrap_manifest_payload_sha256": manifest["manifest_sha256"],
        }
        summary["summary_sha256"] = canonical_json_sha256(summary)
        _write_frozen_json(staging / "bootstrap_summary.json", summary)
        delta_languages = set(transition["delta_finalize_languages"])
        delta_manifest = copy.deepcopy(manifest)
        delta_manifest["provenance"]["view"] = "changed_physical_languages_only"
        delta_manifest["languages"] = {
            language: delta_manifest["languages"][language]
            for language in sorted(delta_languages)
        }
        delta_manifest.pop("manifest_sha256", None)
        delta_manifest["manifest_sha256"] = canonical_json_sha256(delta_manifest)
        _write_frozen_json(staging / "bootstrap_delta_manifest.json", delta_manifest)
        staging.replace(output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    receipt = _receipt(
        "bootstrap-merge",
        {
            "migration_plan_sha256": migration["migration_plan_sha256"],
            "output_dir": str(output_dir),
            "bootstrap_manifest": {
                "sha256": sha256_file(output_dir / "bootstrap_manifest.json"),
                "payload_sha256": manifest["manifest_sha256"],
            },
            "bootstrap_summary": {
                "sha256": sha256_file(output_dir / "bootstrap_summary.json"),
                "payload_sha256": summary["summary_sha256"],
            },
            "delta_bootstrap_manifest": {
                "sha256": sha256_file(output_dir / "bootstrap_delta_manifest.json"),
                "payload_sha256": delta_manifest["manifest_sha256"],
            },
            "entry_sources": sources,
            "install_methods": install_methods,
            "predecessor_inode_sharing": False,
        },
    )
    _write_frozen_json(receipt_path.resolve(), receipt)
    return receipt


def _source_prefix(manifest: Mapping[str, Any], root: Path) -> dict[str, Any]:
    raw = manifest.get("validation_prefix_inputs")
    if not isinstance(raw, dict):
        raise K12MigrationError("release lacks validation_prefix_inputs metadata")
    path = _safe_artifact(root, raw.get("path"), label="validation prefix inputs")
    if sha256_file(path) != raw.get("sha256"):
        raise K12MigrationError("validation prefix inputs hash mismatch")
    payload = _load_object(path, label="validation prefix inputs")
    inputs = payload.get("inputs_by_language")
    if not isinstance(inputs, dict):
        raise K12MigrationError("validation prefix inputs lacks inputs_by_language")
    return inputs


def _link_release_language(
    *,
    source_root: Path,
    destination_root: Path,
    language: str,
    payload: Mapping[str, Any],
    force_copy: bool = False,
) -> dict[str, str]:
    train = payload["train"]
    validation = payload["validation"]
    relatives = (
        train["output"]["path"],
        validation["output"]["path"],
        train["unigram_counts"]["path"],
    )
    methods: dict[str, str] = {}
    for relative in relatives:
        source = _safe_artifact(source_root, relative, label=f"{language} release artifact")
        methods[str(relative)] = _install_file(
            source, destination_root / str(relative), force_copy=force_copy
        )
    return methods


def _verify_delta_bootstrap_identity(
    *,
    delta_release: Mapping[str, Any],
    delta_bootstrap_path: Path,
    delta_bootstrap_payload_sha256: str,
) -> None:
    """Verify finalizer lineage across old and current bootstrap schemas.

    The parallel finalizer records the exact bootstrap file hash but older
    manifests do not duplicate its canonical payload hash.  The file hash plus
    an independent payload verification binds the same identity without making
    the optional duplicate field authoritative.
    """

    metadata = delta_release.get("inputs", {}).get("bootstrap_manifest")
    if not isinstance(metadata, Mapping):
        raise K12MigrationError("delta release lacks bootstrap lineage")
    recorded_path = Path(str(metadata.get("path", "")))
    if (
        not recorded_path.is_absolute()
        or recorded_path != delta_bootstrap_path
        or delta_bootstrap_path.is_symlink()
        or not delta_bootstrap_path.is_file()
        or metadata.get("sha256") != sha256_file(delta_bootstrap_path)
    ):
        raise K12MigrationError("delta release belongs to another bootstrap delta")
    declared_payload = metadata.get("payload_sha256")
    if declared_payload is not None and declared_payload != delta_bootstrap_payload_sha256:
        raise K12MigrationError("delta release belongs to another bootstrap delta")


def _verify_cross_root_tokenizer_contract(
    *,
    predecessor_tokenizer: Any,
    delta_tokenizer: Any,
    predecessor_root: Path,
    successor_root: Path,
    successor_plan: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind equal tokenizer identity to each root's canonical operational path."""

    if not isinstance(predecessor_tokenizer, dict) or not isinstance(delta_tokenizer, dict):
        raise K12MigrationError("predecessor and delta tokenizer contracts differ")
    predecessor_path = Path(str(predecessor_tokenizer.get("path", "")))
    successor_path = Path(str(delta_tokenizer.get("path", "")))
    expected_predecessor_path = (
        predecessor_root / "corpus/tokenizer/sp_unigram_64k/tokenizer.model"
    )
    expected_successor_path = (
        successor_root / "corpus/tokenizer/sp_unigram_64k/tokenizer.model"
    )
    if (
        not predecessor_path.is_absolute()
        or not successor_path.is_absolute()
        or predecessor_path != expected_predecessor_path
        or successor_path != expected_successor_path
    ):
        raise K12MigrationError("predecessor and delta tokenizer paths are not root-pinned")
    predecessor_identity = {
        key: value for key, value in predecessor_tokenizer.items() if key != "path"
    }
    successor_identity = {
        key: value for key, value in delta_tokenizer.items() if key != "path"
    }
    tokenizer_sha256 = successor_identity.get("sha256")
    if (
        predecessor_identity != successor_identity
        or not isinstance(tokenizer_sha256, str)
        or len(tokenizer_sha256) != 64
    ):
        raise K12MigrationError("predecessor and delta tokenizer contracts differ")
    for path, label in (
        (predecessor_path, "predecessor tokenizer"),
        (successor_path, "successor tokenizer"),
    ):
        if path.is_symlink() or not path.is_file() or sha256_file(path) != tokenizer_sha256:
            raise K12MigrationError(f"{label} changed after it was pinned")
    if (
        predecessor_path.stat().st_dev,
        predecessor_path.stat().st_ino,
    ) == (
        successor_path.stat().st_dev,
        successor_path.stat().st_ino,
    ):
        raise K12MigrationError("successor tokenizer shares its sealed predecessor inode")
    plan_provenance = successor_plan.get("provenance")
    if (
        not isinstance(plan_provenance, Mapping)
        or Path(str(plan_provenance.get("tokenizer_model_path", ""))).resolve()
        != successor_path
        or plan_provenance.get("tokenizer_model_sha256") != tokenizer_sha256
    ):
        raise K12MigrationError("successor sampling plan uses another tokenizer")
    return copy.deepcopy(delta_tokenizer)


def _load_parallel_release_context(
    *,
    migration_plan_path: Path,
    predecessor_release_dir: Path,
    delta_release_dir: Path,
    bootstrap_manifest_path: Path,
) -> dict[str, Any]:
    """Load the small, hash-addressed metadata shared by release workers."""

    migration, full_plan, delta_plan = _load_migration(migration_plan_path)
    predecessor_root, successor_root = _migration_roots(migration)
    predecessor_release_dir = predecessor_release_dir.resolve()
    delta_release_dir = delta_release_dir.resolve()
    bootstrap_manifest_path = bootstrap_manifest_path.resolve()
    _require_under(
        predecessor_release_dir, predecessor_root, label="predecessor release"
    )
    _require_under(delta_release_dir, successor_root, label="delta release")
    _require_under(
        bootstrap_manifest_path, successor_root, label="merged bootstrap manifest"
    )
    predecessor, predecessor_hashes = _load_release_manifests_only(
        predecessor_release_dir, label="predecessor release"
    )
    delta, delta_hashes = _load_release_manifests_only(
        delta_release_dir, label="delta release"
    )
    transition = migration["transition"]
    changed = set(transition["delta_finalize_languages"])
    reused = set(transition["reused_physical_languages"])
    if set(delta.get("languages", {})) != changed or set(
        delta_plan["physical_pool"]
    ) != changed:
        raise K12MigrationError(
            "delta release coverage differs from the frozen physical delta"
        )
    if set(predecessor.get("languages", {})) != changed | reused:
        raise K12MigrationError(
            "predecessor release coverage differs from migration plan"
        )
    if predecessor.get("selection_contract") != delta.get("selection_contract"):
        raise K12MigrationError("predecessor and delta selection contracts differ")
    pinned_release = migration.get("predecessor", {}).get("release")
    predecessor_manifest_path = predecessor_release_dir / "corpus_manifest.json"
    if (
        not isinstance(pinned_release, dict)
        or Path(str(pinned_release.get("path", ""))).resolve()
        != predecessor_release_dir
        or pinned_release.get("corpus_manifest_sha256")
        != sha256_file(predecessor_manifest_path)
        or pinned_release.get("corpus_manifest_payload_sha256")
        != predecessor.get("manifest_sha256")
    ):
        raise K12MigrationError("predecessor release is not migration-pinned")
    old_plan_meta = predecessor.get("inputs", {}).get("sampling_plan", {})
    if old_plan_meta.get("payload_sha256") != migration["predecessor"][
        "sampling_plan"
    ]["payload_sha256"]:
        raise K12MigrationError("predecessor release belongs to another sampling plan")
    delta_plan_meta = delta.get("inputs", {}).get("sampling_plan", {})
    if delta_plan_meta.get("payload_sha256") != delta_plan["plan_sha256"]:
        raise K12MigrationError("delta release belongs to another delta plan")
    delta_bootstrap_path = bootstrap_manifest_path.with_name(
        "bootstrap_delta_manifest.json"
    )
    delta_bootstrap = _load_object(
        delta_bootstrap_path, label="merged delta bootstrap manifest"
    )
    delta_bootstrap_hash = _verify_payload(
        delta_bootstrap,
        "manifest_sha256",
        label="merged delta bootstrap manifest",
    )
    _verify_delta_bootstrap_identity(
        delta_release=delta,
        delta_bootstrap_path=delta_bootstrap_path,
        delta_bootstrap_payload_sha256=delta_bootstrap_hash,
    )
    predecessor_tokenizer = predecessor.get("inputs", {}).get("tokenizer_model")
    delta_tokenizer = delta.get("inputs", {}).get("tokenizer_model")
    successor_tokenizer = _verify_cross_root_tokenizer_contract(
        predecessor_tokenizer=predecessor_tokenizer,
        delta_tokenizer=delta_tokenizer,
        predecessor_root=predecessor_root,
        successor_root=successor_root,
        successor_plan=full_plan,
    )
    bootstrap = _load_object(
        bootstrap_manifest_path, label="merged bootstrap manifest"
    )
    bootstrap_hash = _verify_payload(
        bootstrap, "manifest_sha256", label="merged bootstrap manifest"
    )
    if set(bootstrap.get("languages", {})) != set(full_plan["physical_pool"]):
        raise K12MigrationError(
            "merged bootstrap coverage differs from full successor plan"
        )
    predecessor_plan_path = Path(
        str(migration["predecessor"]["sampling_plan"]["path"])
    ).resolve()
    predecessor_plan = _verify_plan(
        predecessor_plan_path, label="predecessor sampling"
    )
    predecessor_plan_meta = migration["predecessor"]["sampling_plan"]
    if (
        predecessor_plan_meta.get("file_sha256")
        != sha256_file(predecessor_plan_path)
        or predecessor_plan_meta.get("payload_sha256")
        != predecessor_plan["plan_sha256"]
    ):
        raise K12MigrationError("predecessor sampling plan is not migration-pinned")
    return {
        "migration": migration,
        "full_plan": full_plan,
        "predecessor_plan": predecessor_plan,
        "predecessor": predecessor,
        "predecessor_hashes": predecessor_hashes,
        "delta": delta,
        "delta_hashes": delta_hashes,
        "bootstrap": bootstrap,
        "bootstrap_hash": bootstrap_hash,
        "predecessor_tokenizer": predecessor_tokenizer,
        "successor_tokenizer": successor_tokenizer,
        "predecessor_release_dir": predecessor_release_dir,
        "delta_release_dir": delta_release_dir,
        "bootstrap_manifest_path": bootstrap_manifest_path,
        "successor_root": successor_root,
    }


def _release_artifact_metadata(
    language: str, payload: Mapping[str, Any]
) -> dict[str, Mapping[str, Any]]:
    try:
        artifacts = {
            "train": payload["train"]["output"],
            "validation": payload["validation"]["output"],
            "unigram_counts": payload["train"]["unigram_counts"],
        }
    except (KeyError, TypeError) as error:
        raise K12MigrationError(
            f"{language}: release artifact metadata is incomplete"
        ) from error
    if not all(isinstance(raw, Mapping) for raw in artifacts.values()):
        raise K12MigrationError(f"{language}: release artifact metadata is invalid")
    return artifacts


def _verify_release_language_artifacts(
    *,
    source_root: Path,
    hash_manifest: Mapping[str, Any],
    language: str,
    payload: Mapping[str, Any],
) -> list[tuple[str, Path, str]]:
    files = hash_manifest.get("files")
    if not isinstance(files, dict):
        raise K12MigrationError("release hash manifest has no file map")
    verified: list[tuple[str, Path, str]] = []
    for name, raw in _release_artifact_metadata(language, payload).items():
        relative = str(raw.get("path", ""))
        expected = raw.get("sha256")
        source = _safe_artifact(
            source_root, relative, label=f"{language}/{name} release artifact"
        )
        if (
            not isinstance(expected, str)
            or len(expected) != 64
            or files.get(relative) != expected
            or sha256_file(source) != expected
        ):
            raise K12MigrationError(
                f"{language}/{name} differs from its release hash manifest"
            )
        verified.append((relative, source, expected))
    if len({relative for relative, _, _ in verified}) != len(verified):
        raise K12MigrationError(f"{language}: release artifact paths overlap")
    return verified


def release_merge_worker(
    *,
    migration_plan_path: Path,
    predecessor_release_dir: Path,
    delta_release_dir: Path,
    bootstrap_manifest_path: Path,
    work_root: Path,
    language_index: int,
) -> dict[str, Any]:
    """Materialize one release language without scanning either full release."""

    context = _load_parallel_release_context(
        migration_plan_path=migration_plan_path,
        predecessor_release_dir=predecessor_release_dir,
        delta_release_dir=delta_release_dir,
        bootstrap_manifest_path=bootstrap_manifest_path,
    )
    migration = context["migration"]
    full_plan = context["full_plan"]
    work_root = work_root.resolve()
    _require_under(work_root, context["successor_root"], label="release merge work root")
    languages = _tier_languages(full_plan, "K200")
    if not 0 <= int(language_index) < len(languages):
        raise K12MigrationError(f"release language index is out of range: {language_index}")
    language = languages[int(language_index)]
    changed = set(migration["transition"]["delta_finalize_languages"])
    if language in changed:
        source_name = "delta"
        source_root = context["delta_release_dir"]
        source_manifest = context["delta"]
        source_hashes = context["delta_hashes"]
        payload = copy.deepcopy(source_manifest["languages"][language])
    else:
        source_name = "predecessor"
        source_root = context["predecessor_release_dir"]
        source_manifest = context["predecessor"]
        source_hashes = context["predecessor_hashes"]
        payload = copy.deepcopy(source_manifest["languages"][language])
        if _physical_entry(context["predecessor_plan"], language) != _physical_entry(
            full_plan, language
        ):
            raise K12MigrationError(
                f"{language}: reused language physical contract changed"
            )
        selected = int(payload["train"]["selected_tokens"])
        payload["exposure_pass_audit"] = _expected_exposure_audit(
            full_plan, language, selected
        )
    _validate_language_against_plan(
        language, payload, full_plan, require_exposure=True
    )
    prefix_meta = source_manifest.get("validation_prefix_inputs")
    if not isinstance(prefix_meta, dict):
        raise K12MigrationError(f"{source_name} release lacks validation-prefix metadata")
    prefix_relative = str(prefix_meta.get("path", ""))
    if source_hashes["files"].get(prefix_relative) != prefix_meta.get("sha256"):
        raise K12MigrationError(
            f"{source_name} validation-prefix hash manifest differs"
        )
    prefixes = _source_prefix(source_manifest, source_root)
    prefix = copy.deepcopy(prefixes.get(language))
    validation_output = payload["validation"]["output"]
    if (
        not isinstance(prefix, dict)
        or prefix.get("jsonl") != validation_output.get("path")
        or prefix.get("sha256") != validation_output.get("sha256")
    ):
        raise K12MigrationError(f"{language}: validation-prefix entry is invalid")
    target_dir = work_root / "release_languages" / language
    installed: dict[str, Any] = {}
    for relative, source, expected in _verify_release_language_artifacts(
        source_root=source_root,
        hash_manifest=source_hashes,
        language=language,
        payload=payload,
    ):
        target = target_dir / relative
        method = _install_or_verify(
            source, target, force_copy=source_name == "predecessor"
        )
        if sha256_file(target) != expected or target.stat().st_mode & 0o222:
            raise K12MigrationError(f"release worker target verification failed: {target}")
        installed[relative] = {
            "sha256": expected,
            "size_bytes": target.stat().st_size,
            "method": method,
            "mode": target.stat().st_mode & 0o777,
        }
    receipt = _receipt(
        "release-merge-worker",
        {
            "migration_plan_sha256": migration["migration_plan_sha256"],
            "language_index": int(language_index),
            "language": language,
            "source": source_name,
            "source_corpus_manifest_sha256": source_manifest["manifest_sha256"],
            "source_hash_manifest_sha256": source_hashes[
                "hash_manifest_payload_sha256"
            ],
            "language_payload": payload,
            "validation_prefix_input": prefix,
            "installed_artifacts": installed,
            "work_language_dir": str(target_dir),
            "predecessor_inode_sharing": False,
        },
    )
    receipt_path = work_root / "receipts" / f"release.{int(language_index):03d}.json"
    _write_frozen_json(receipt_path, receipt)
    return receipt


def finalize_release_merge(
    *,
    migration_plan_path: Path,
    predecessor_release_dir: Path,
    delta_release_dir: Path,
    bootstrap_manifest_path: Path,
    work_root: Path,
    output_dir: Path,
    receipt_path: Path,
) -> dict[str, Any]:
    """Verify all 200 release receipts and atomically publish the K12 release."""

    context = _load_parallel_release_context(
        migration_plan_path=migration_plan_path,
        predecessor_release_dir=predecessor_release_dir,
        delta_release_dir=delta_release_dir,
        bootstrap_manifest_path=bootstrap_manifest_path,
    )
    migration = context["migration"]
    full_plan = context["full_plan"]
    work_root = work_root.resolve()
    output_dir = output_dir.resolve()
    receipt_path = receipt_path.resolve()
    for candidate, label in (
        (work_root, "release merge work root"),
        (output_dir, "merged release"),
        (receipt_path, "release receipt"),
    ):
        _require_under(candidate, context["successor_root"], label=label)
    _reject_output_inside_inputs(
        output_dir,
        [context["predecessor_release_dir"], context["delta_release_dir"], work_root],
    )
    if output_dir.exists() or output_dir.is_symlink():
        raise K12MigrationError(f"release migration output already exists: {output_dir}")
    languages_order = _tier_languages(full_plan, "K200")
    changed = set(migration["transition"]["delta_finalize_languages"])
    staging = output_dir.with_name(f".{output_dir.name}.partial-{uuid.uuid4().hex}")
    staging.mkdir(parents=True)
    languages: dict[str, Any] = {}
    prefixes: dict[str, Any] = {}
    sources: dict[str, str] = {}
    worker_receipts: dict[str, str] = {}
    install_methods: dict[str, str] = {}
    publication_methods: dict[str, str] = {}
    artifact_hashes: dict[str, str] = {}
    try:
        for index, language in enumerate(languages_order):
            worker_path = work_root / "receipts" / f"release.{index:03d}.json"
            worker = _load_worker_receipt(
                worker_path, command="release-merge-worker"
            )
            expected_source = "delta" if language in changed else "predecessor"
            if (
                worker.get("migration_plan_sha256")
                != migration["migration_plan_sha256"]
                or worker.get("language_index") != index
                or worker.get("language") != language
                or worker.get("source") != expected_source
            ):
                raise K12MigrationError(f"release worker receipt mismatch: {language}")
            source_manifest = (
                context["delta"]
                if expected_source == "delta"
                else context["predecessor"]
            )
            source_hashes = (
                context["delta_hashes"]
                if expected_source == "delta"
                else context["predecessor_hashes"]
            )
            if (
                worker.get("source_corpus_manifest_sha256")
                != source_manifest["manifest_sha256"]
                or worker.get("source_hash_manifest_sha256")
                != source_hashes["hash_manifest_payload_sha256"]
            ):
                raise K12MigrationError(f"release worker source changed: {language}")
            payload = copy.deepcopy(worker.get("language_payload"))
            prefix = copy.deepcopy(worker.get("validation_prefix_input"))
            if not isinstance(payload, dict) or not isinstance(prefix, dict):
                raise K12MigrationError(f"release worker metadata is invalid: {language}")
            _validate_language_against_plan(
                language, payload, full_plan, require_exposure=True
            )
            validation_output = payload["validation"]["output"]
            if (
                prefix.get("jsonl") != validation_output.get("path")
                or prefix.get("sha256") != validation_output.get("sha256")
                or worker.get("predecessor_inode_sharing") is not False
            ):
                raise K12MigrationError(
                    f"release worker validation/provenance is invalid: {language}"
                )
            expected_artifacts = _release_artifact_metadata(language, payload)
            expected_relatives = {str(raw["path"]) for raw in expected_artifacts.values()}
            installed = worker.get("installed_artifacts")
            if not isinstance(installed, dict) or set(installed) != expected_relatives:
                raise K12MigrationError(
                    f"release worker artifact coverage is invalid: {language}"
                )
            source_dir = Path(str(worker.get("work_language_dir", ""))).resolve()
            _require_under(source_dir, work_root, label=f"{language} worker directory")
            for relative, raw in installed.items():
                source = _safe_artifact(
                    source_dir, relative, label=f"{language} worker artifact"
                )
                if (
                    not isinstance(raw, dict)
                    or sha256_file(source) != raw.get("sha256")
                    or source.stat().st_mode & 0o222
                ):
                    raise K12MigrationError(
                        f"release worker artifact changed: {source}"
                    )
                if expected_source == "predecessor":
                    predecessor_source = _safe_artifact(
                        context["predecessor_release_dir"],
                        relative,
                        label=f"{language} predecessor release artifact",
                    )
                    if (
                        raw.get("method")
                        != "copy_predecessor_then_make_read_only"
                        or (source.stat().st_dev, source.stat().st_ino)
                        == (
                            predecessor_source.stat().st_dev,
                            predecessor_source.stat().st_ino,
                        )
                    ):
                        raise K12MigrationError(
                            f"release worker shares predecessor inode: {language}/{relative}"
                        )
                publication_methods[relative] = _publish_verified_worker_file(
                    source, staging / relative
                )
                artifact_hashes[relative] = str(raw["sha256"])
                install_methods[relative] = str(raw["method"])
            languages[language] = payload
            prefixes[language] = prefix
            sources[language] = expected_source
            worker_receipts[language] = sha256_file(worker_path)
        successor_tokenizer = context["successor_tokenizer"]
        prefix_path = staging / "validation_prefix_inputs.json"
        prefix_payload = {
            "schema_version": SCHEMA_VERSION,
            "tokenizer_model_sha256": successor_tokenizer["sha256"],
            "append_eod": True,
            "inputs_by_language": dict(sorted(prefixes.items())),
        }
        _write_frozen_json(prefix_path, prefix_payload)
        bootstrap_manifest_path = context["bootstrap_manifest_path"]
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "release_id": "fineweb_ab_v2_finalized",
            "release_status": "ready",
            "ready": True,
            "blocking_languages": {
                "needs_incremental_source_docs": [],
                "needs_incremental_validation_inventory": [],
                "needs_incremental_validation_docs": [],
            },
            "selection_contract": context["predecessor"]["selection_contract"],
            "inputs": {
                "bootstrap_manifest": {
                    "path": str(bootstrap_manifest_path),
                    "sha256": sha256_file(bootstrap_manifest_path),
                    "payload_sha256": context["bootstrap_hash"],
                    "provenance": context["bootstrap"].get("provenance", {}),
                },
                "sampling_plan": {
                    "path": str(
                        Path(migration["successor"]["sampling_plan"]["path"])
                    ),
                    "file_sha256": migration["successor"]["sampling_plan"][
                        "file_sha256"
                    ],
                    "payload_sha256": full_plan["plan_sha256"],
                },
                "tokenizer_model": successor_tokenizer,
            },
            "validation_prefix_inputs": {
                "path": "validation_prefix_inputs.json",
                "sha256": sha256_file(prefix_path),
                "size_bytes": prefix_path.stat().st_size,
            },
            "languages": dict(sorted(languages.items())),
            "k12_migration": {
                "tool_id": TOOL_ID,
                "migration_plan_sha256": migration["migration_plan_sha256"],
                "language_sources": sources,
                "worker_receipts": worker_receipts,
                "install_methods": install_methods,
                "publication_methods": publication_methods,
                "predecessor_inode_sharing": False,
                "metadata_only_refresh_languages": migration["transition"][
                    "metadata_only_refresh_languages"
                ],
            },
        }
        manifest["manifest_sha256"] = canonical_json_sha256(manifest)
        manifest_path = staging / "corpus_manifest.json"
        _write_frozen_json(manifest_path, manifest)
        files = {
            **dict(sorted(artifact_hashes.items())),
            "corpus_manifest.json": sha256_file(manifest_path),
            "validation_prefix_inputs.json": sha256_file(prefix_path),
        }
        hash_manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "algorithm": "sha256",
            "corpus_manifest_payload_sha256": manifest["manifest_sha256"],
            "files": dict(sorted(files.items())),
        }
        hash_manifest["hash_manifest_payload_sha256"] = canonical_json_sha256(
            hash_manifest
        )
        _write_frozen_json(staging / "hash_manifest.json", hash_manifest)
        staging.replace(output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    receipt = _receipt(
        "release-merge",
        {
            "migration_plan_sha256": migration["migration_plan_sha256"],
            "output_dir": str(output_dir),
            "corpus_manifest": {
                "sha256": sha256_file(output_dir / "corpus_manifest.json"),
                "payload_sha256": manifest["manifest_sha256"],
            },
            "hash_manifest": {
                "sha256": sha256_file(output_dir / "hash_manifest.json"),
                "payload_sha256": hash_manifest[
                    "hash_manifest_payload_sha256"
                ],
            },
            "worker_receipts": worker_receipts,
            "language_sources": sources,
            "install_methods": install_methods,
            "publication_methods": publication_methods,
            "predecessor_inode_sharing": False,
        },
    )
    _write_frozen_json(receipt_path, receipt)
    return receipt


def merge_releases(
    *,
    migration_plan_path: Path,
    predecessor_release_dir: Path,
    delta_release_dir: Path,
    bootstrap_manifest_path: Path,
    output_dir: Path,
    receipt_path: Path,
) -> dict[str, Any]:
    """Install a full ready K12 release from a 15-language finalized delta."""

    migration, full_plan, delta_plan = _load_migration(migration_plan_path)
    predecessor_root, successor_root = _migration_roots(migration)
    predecessor_release_dir = predecessor_release_dir.resolve()
    delta_release_dir = delta_release_dir.resolve()
    bootstrap_manifest_path = bootstrap_manifest_path.resolve()
    output_dir = output_dir.resolve()
    _require_under(
        predecessor_release_dir, predecessor_root, label="predecessor release"
    )
    for candidate, label in (
        (delta_release_dir, "delta release"),
        (bootstrap_manifest_path, "merged bootstrap manifest"),
        (output_dir, "merged release"),
        (receipt_path.resolve(), "release receipt"),
    ):
        _require_under(candidate, successor_root, label=label)
    _reject_output_inside_inputs(output_dir, [predecessor_release_dir, delta_release_dir])
    _reject_output_inside_inputs(
        receipt_path.resolve(), [predecessor_release_dir, delta_release_dir, output_dir]
    )
    predecessor, _ = _verify_release(predecessor_release_dir, label="predecessor release")
    delta, _ = _verify_release(delta_release_dir, label="delta release")
    transition = migration["transition"]
    changed = set(transition["delta_finalize_languages"])
    reused = set(transition["reused_physical_languages"])
    if set(delta["languages"]) != changed or set(delta_plan["physical_pool"]) != changed:
        raise K12MigrationError("delta release coverage differs from the frozen physical delta")
    if set(predecessor["languages"]) != changed | reused:
        raise K12MigrationError("predecessor release coverage differs from migration plan")
    if predecessor.get("selection_contract") != delta.get("selection_contract"):
        raise K12MigrationError("predecessor and delta selection contracts differ")
    old_plan_meta = predecessor.get("inputs", {}).get("sampling_plan", {})
    if old_plan_meta.get("payload_sha256") != migration["predecessor"]["sampling_plan"][
        "payload_sha256"
    ]:
        raise K12MigrationError("predecessor release belongs to another sampling plan")
    delta_plan_meta = delta.get("inputs", {}).get("sampling_plan", {})
    if delta_plan_meta.get("payload_sha256") != delta_plan["plan_sha256"]:
        raise K12MigrationError("delta release belongs to another delta plan")
    delta_bootstrap_path = bootstrap_manifest_path.with_name(
        "bootstrap_delta_manifest.json"
    )
    delta_bootstrap = _load_object(
        delta_bootstrap_path, label="merged delta bootstrap manifest"
    )
    delta_bootstrap_hash = _verify_payload(
        delta_bootstrap,
        "manifest_sha256",
        label="merged delta bootstrap manifest",
    )
    _verify_delta_bootstrap_identity(
        delta_release=delta,
        delta_bootstrap_path=delta_bootstrap_path,
        delta_bootstrap_payload_sha256=delta_bootstrap_hash,
    )
    predecessor_tokenizer = predecessor.get("inputs", {}).get("tokenizer_model")
    delta_tokenizer = delta.get("inputs", {}).get("tokenizer_model")
    successor_tokenizer = _verify_cross_root_tokenizer_contract(
        predecessor_tokenizer=predecessor_tokenizer,
        delta_tokenizer=delta_tokenizer,
        predecessor_root=predecessor_root,
        successor_root=successor_root,
        successor_plan=full_plan,
    )
    bootstrap = _load_object(bootstrap_manifest_path, label="merged bootstrap manifest")
    bootstrap_hash = _verify_payload(
        bootstrap, "manifest_sha256", label="merged bootstrap manifest"
    )
    if set(bootstrap.get("languages", {})) != set(full_plan["physical_pool"]):
        raise K12MigrationError("merged bootstrap coverage differs from full successor plan")
    predecessor_prefix = _source_prefix(predecessor, predecessor_release_dir)
    delta_prefix = _source_prefix(delta, delta_release_dir)
    predecessor_plan = _verify_plan(
        Path(migration["predecessor"]["sampling_plan"]["path"]),
        label="predecessor sampling",
    )
    if output_dir.exists() or output_dir.is_symlink():
        raise K12MigrationError(f"release migration output already exists: {output_dir}")
    staging = output_dir.with_name(f".{output_dir.name}.partial-{uuid.uuid4().hex}")
    staging.mkdir(parents=True)
    languages: dict[str, Any] = {}
    prefixes: dict[str, Any] = {}
    sources: dict[str, str] = {}
    install_methods: dict[str, str] = {}
    try:
        for language in sorted(full_plan["physical_pool"]):
            if language in changed:
                source_root = delta_release_dir
                payload = copy.deepcopy(delta["languages"][language])
                _validate_language_against_plan(
                    language, payload, full_plan, require_exposure=True
                )
                prefixes[language] = copy.deepcopy(delta_prefix[language])
                sources[language] = "delta"
            else:
                source_root = predecessor_release_dir
                payload = copy.deepcopy(predecessor["languages"][language])
                old_physical = _physical_entry(predecessor_plan, language)
                new_physical = _physical_entry(full_plan, language)
                if old_physical != new_physical:
                    raise K12MigrationError(
                        f"{language}: reused language physical contract changed"
                    )
                selected = int(payload["train"]["selected_tokens"])
                payload["exposure_pass_audit"] = _expected_exposure_audit(
                    full_plan, language, selected
                )
                _validate_language_against_plan(
                    language, payload, full_plan, require_exposure=True
                )
                prefixes[language] = copy.deepcopy(predecessor_prefix[language])
                sources[language] = "predecessor"
            install_methods.update(
                _link_release_language(
                    source_root=source_root,
                    destination_root=staging,
                    language=language,
                    payload=payload,
                    force_copy=language not in changed,
                )
            )
            languages[language] = payload
        prefix_path = staging / "validation_prefix_inputs.json"
        prefix_payload = {
            "schema_version": SCHEMA_VERSION,
            "tokenizer_model_sha256": successor_tokenizer["sha256"],
            "append_eod": True,
            "inputs_by_language": dict(sorted(prefixes.items())),
        }
        _write_frozen_json(prefix_path, prefix_payload)
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "release_id": "fineweb_ab_v2_finalized",
            "release_status": "ready",
            "ready": True,
            "blocking_languages": {
                "needs_incremental_source_docs": [],
                "needs_incremental_validation_inventory": [],
                "needs_incremental_validation_docs": [],
            },
            "selection_contract": predecessor["selection_contract"],
            "inputs": {
                "bootstrap_manifest": {
                    "path": str(bootstrap_manifest_path),
                    "sha256": sha256_file(bootstrap_manifest_path),
                    "payload_sha256": bootstrap_hash,
                    "provenance": bootstrap.get("provenance", {}),
                },
                "sampling_plan": {
                    "path": str(Path(migration["successor"]["sampling_plan"]["path"])),
                    "file_sha256": migration["successor"]["sampling_plan"]["file_sha256"],
                    "payload_sha256": full_plan["plan_sha256"],
                },
                "tokenizer_model": successor_tokenizer,
            },
            "validation_prefix_inputs": {
                "path": "validation_prefix_inputs.json",
                "sha256": sha256_file(prefix_path),
                "size_bytes": prefix_path.stat().st_size,
            },
            "languages": dict(sorted(languages.items())),
            "k12_migration": {
                "tool_id": TOOL_ID,
                "migration_plan_sha256": migration["migration_plan_sha256"],
                "language_sources": sources,
                "install_methods": install_methods,
                "predecessor_inode_sharing": False,
                "metadata_only_refresh_languages": transition[
                    "metadata_only_refresh_languages"
                ],
            },
        }
        manifest["manifest_sha256"] = canonical_json_sha256(manifest)
        _write_frozen_json(staging / "corpus_manifest.json", manifest)
        files = {
            path.relative_to(staging).as_posix(): sha256_file(path)
            for path in sorted(staging.rglob("*"))
            if path.is_file() and not path.is_symlink()
        }
        hash_manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "algorithm": "sha256",
            "corpus_manifest_payload_sha256": manifest["manifest_sha256"],
            "files": files,
        }
        hash_manifest["hash_manifest_payload_sha256"] = canonical_json_sha256(
            hash_manifest
        )
        _write_frozen_json(staging / "hash_manifest.json", hash_manifest)
        staging.replace(output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    # Re-read and hash every installed artifact before issuing the receipt.
    installed, installed_hashes = _verify_release(output_dir, label="installed K12 release")
    receipt = _receipt(
        "release-merge",
        {
            "migration_plan_sha256": migration["migration_plan_sha256"],
            "output_dir": str(output_dir),
            "corpus_manifest": {
                "sha256": sha256_file(output_dir / "corpus_manifest.json"),
                "payload_sha256": installed["manifest_sha256"],
            },
            "hash_manifest": {
                "sha256": sha256_file(output_dir / "hash_manifest.json"),
                "payload_sha256": installed_hashes["hash_manifest_payload_sha256"],
            },
            "language_sources": sources,
            "install_methods": install_methods,
            "predecessor_inode_sharing": False,
        },
    )
    _write_frozen_json(receipt_path.resolve(), receipt)
    return receipt


def _adoption_source_files(source: Path) -> list[tuple[str, Path]]:
    if source.is_symlink():
        raise K12MigrationError(f"adoption source is a symlink: {source}")
    if source.is_file():
        return [(".", source)]
    if not source.is_dir():
        raise K12MigrationError(f"adoption source does not exist: {source}")
    files: list[tuple[str, Path]] = []
    for candidate in sorted(source.rglob("*")):
        if candidate.is_symlink():
            raise K12MigrationError(f"adoption source contains a symlink: {candidate}")
        if candidate.is_file():
            files.append((candidate.relative_to(source).as_posix(), candidate))
    if not files:
        raise K12MigrationError(f"adoption source contains no files: {source}")
    return files


def _render_rebased_adoption_json(
    *, source: Path, relative_root: str, predecessor_root: Path, successor_root: Path
) -> bytes | None:
    sentence_manifest = (
        "corpus/tokenizer_sentences/tokenizer_sentences_100m.manifest.json"
    )
    tokenizer_result = (
        "corpus/tokenizer/sp_unigram_64k/tokenizer_training_result.json"
    )
    if relative_root not in {sentence_manifest, tokenizer_result}:
        return None
    payload = _load_object(source, label=f"adoption transform {relative_root}")
    predecessor_corpus = predecessor_root / "corpus"
    successor_corpus = successor_root / "corpus"
    if relative_root == sentence_manifest:
        _verify_payload(payload, "manifest_sha256", label="tokenizer sentence manifest")
        output = payload.get("output")
        if not isinstance(output, dict):
            raise K12MigrationError("tokenizer sentence manifest lacks output metadata")
        expected_old = predecessor_corpus / "tokenizer_sentences/tokenizer_sentences_100m.jsonl"
        if Path(str(output.get("path", ""))).resolve() != expected_old.resolve():
            raise K12MigrationError("tokenizer sentence output is not rooted in predecessor")
        output["path"] = str(
            (successor_corpus / "tokenizer_sentences/tokenizer_sentences_100m.jsonl").resolve()
        )
        payload.pop("manifest_sha256", None)
        payload["manifest_sha256"] = canonical_json_sha256(payload)
    else:
        old_sentence = (
            predecessor_corpus / "tokenizer_sentences/tokenizer_sentences_100m.jsonl"
        ).resolve()
        new_sentence = (
            successor_corpus / "tokenizer_sentences/tokenizer_sentences_100m.jsonl"
        ).resolve()
        old_tokenizer_root = (
            predecessor_corpus / "tokenizer/sp_unigram_64k"
        ).resolve()
        new_tokenizer_root = (successor_corpus / "tokenizer/sp_unigram_64k").resolve()
        source_artifact = payload.get("production_v2", {}).get("source_artifact")
        if (
            not isinstance(source_artifact, dict)
            or Path(str(source_artifact.get("path", ""))).resolve() != old_sentence
            or [Path(str(value)).resolve() for value in payload.get("source_files", [])]
            != [old_sentence]
            or Path(str(payload.get("output_dir", ""))).resolve() != old_tokenizer_root
            or Path(str(payload.get("tokenizer_model", ""))).resolve()
            != old_tokenizer_root / "tokenizer.model"
        ):
            raise K12MigrationError("tokenizer training result paths are not predecessor-pinned")
        source_artifact["path"] = str(new_sentence)
        payload["source_files"] = [str(new_sentence)]
        payload["output_dir"] = str(new_tokenizer_root)
        payload["tokenizer_model"] = str(new_tokenizer_root / "tokenizer.model")
        # The prefix is embedded inside tokenizer.model itself and therefore
        # remains the one explicitly declared provenance-only in the adoption
        # manifest.  Rewriting only this JSON field would falsify the model audit.
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _atomic_read_only_bytes(path: Path, payload: bytes, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_bytes(payload)
    os.chmod(temporary, mode & ~0o222)
    os.replace(temporary, path)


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
) -> dict[str, Any]:
    """Verify the cheap stat seal before and after every predecessor read."""

    identities: dict[str, dict[str, Any]] = {"files": {}, "directories": {}}
    for kind, key in (("file", "files"), ("directory", "directories")):
        entries = seal.get(key)
        if not isinstance(entries, dict):
            raise K12MigrationError(f"predecessor seal lacks {key}")
        for relative, raw in entries.items():
            relative_path = Path(str(relative))
            candidate = predecessor_root / relative_path
            if (
                relative_path.is_absolute()
                or not isinstance(raw, dict)
                or candidate.is_symlink()
            ):
                raise K12MigrationError(
                    f"invalid predecessor sealed {kind}: {relative}"
                )
            _require_under(
                candidate, predecessor_root, label=f"sealed {kind} {relative}"
            )
            exists = candidate.is_file() if kind == "file" else candidate.is_dir()
            observed = _sealed_stat(candidate) if exists else None
            if observed != raw.get("stat"):
                raise K12MigrationError(
                    f"predecessor sealed {kind} stat drift: {relative}"
                )
            if kind == "file" and raw.get("rehash_on_verify") is True:
                if sha256_file(candidate) != raw.get("sha256"):
                    raise K12MigrationError(
                        f"predecessor sealed compact file changed: {relative}"
                    )
            identities[key][str(relative)] = observed
    return {
        "file_count": len(identities["files"]),
        "directory_count": len(identities["directories"]),
        "stat_identity_sha256": canonical_json_sha256(identities),
    }


def _adopt_path(
    *,
    predecessor_root: Path,
    successor_root: Path,
    relative: str,
) -> dict[str, Any]:
    source = predecessor_root / relative
    destination = successor_root / relative
    source_files = _adoption_source_files(source)
    file_rows: dict[str, Any] = {}
    source_hashes: dict[str, str] = {}
    destination_hashes: dict[str, str] = {}
    method_counts: dict[str, int] = {}
    total_bytes = 0
    for child_relative, source_file in source_files:
        target = destination if child_relative == "." else destination / child_relative
        full_relative = relative if child_relative == "." else f"{relative}/{child_relative}"
        transformed = _render_rebased_adoption_json(
            source=source_file,
            relative_root=full_relative,
            predecessor_root=predecessor_root,
            successor_root=successor_root,
        )
        source_hash = sha256_file(source_file)
        expected_hash = (
            hashlib.sha256(transformed).hexdigest() if transformed is not None else source_hash
        )
        if target.exists() or target.is_symlink():
            if target.is_symlink() or not target.is_file() or sha256_file(target) != expected_hash:
                raise K12MigrationError(f"partial adoption target differs: {target}")
            same_inode = (source_file.stat().st_dev, source_file.stat().st_ino) == (
                target.stat().st_dev,
                target.stat().st_ino,
            )
            if same_inode:
                raise K12MigrationError(
                    f"predecessor inode is shared by adoption target: {target}"
                )
            method = (
                "rebased_copy"
                if transformed is not None
                else "copy_predecessor_then_make_read_only"
            )
            if target.stat().st_mode & 0o222:
                os.chmod(target, target.stat().st_mode & ~0o222)
        elif transformed is not None:
            _atomic_read_only_bytes(
                target, transformed, source_file.stat().st_mode
            )
            method = "rebased_copy"
        else:
            method = _install_file(source_file, target, force_copy=True)
        destination_hash = sha256_file(target)
        if destination_hash != expected_hash or target.stat().st_mode & 0o222:
            raise K12MigrationError(f"adopted artifact verification failed: {target}")
        source_hashes[child_relative] = source_hash
        destination_hashes[child_relative] = destination_hash
        method_counts[method] = method_counts.get(method, 0) + 1
        total_bytes += target.stat().st_size
        file_rows[child_relative] = {
            "source_sha256": source_hash,
            "destination_sha256": destination_hash,
            "size_bytes": target.stat().st_size,
            "method": method,
            "source_mode": source_file.stat().st_mode & 0o777,
            "destination_mode": target.stat().st_mode & 0o777,
            "same_inode": (
                source_file.stat().st_dev,
                source_file.stat().st_ino,
            )
            == (target.stat().st_dev, target.stat().st_ino),
        }
    return {
        "source": str(source.resolve()),
        "destination": str(destination.resolve()),
        "method": (
            next(iter(method_counts))
            if len(method_counts) == 1
            else "copy_with_rebased_metadata"
        ),
        "method_counts": dict(sorted(method_counts.items())),
        "file_count": len(file_rows),
        "size_bytes": total_bytes,
        "source_tree_sha256": canonical_json_sha256(source_hashes),
        "destination_tree_sha256": canonical_json_sha256(destination_hashes),
        "tree_identity_sha256": canonical_json_sha256(
            {
                child: {
                    "source": source_hashes[child],
                    "destination": destination_hashes[child],
                }
                for child in sorted(source_hashes)
            }
        ),
        "files": file_rows,
        "predecessor_inode_sharing": False,
    }


def _verify_completed_adoption(manifest_path: Path) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    manifest = _load_object(manifest_path, label="upstream adoption manifest")
    _verify_payload(
        manifest, "adoption_manifest_sha256", label="upstream adoption manifest"
    )
    if manifest.get("status") != "complete" or manifest.get("tool_id") != TOOL_ID:
        raise K12MigrationError("upstream adoption manifest is not complete")
    if manifest.get("predecessor_inode_sharing") is not False:
        raise K12MigrationError("upstream adoption does not forbid predecessor inodes")
    predecessor_root = Path(str(manifest.get("predecessor_root", ""))).resolve()
    successor_root = Path(str(manifest.get("successor_root", ""))).resolve()
    canonical_path = successor_root / "corpus/k12_migration/adoption_manifest.json"
    if predecessor_root == successor_root or manifest_path != canonical_path.resolve():
        raise K12MigrationError("upstream adoption root/path binding is invalid")
    seal_meta = manifest.get("predecessor_seal")
    if not isinstance(seal_meta, dict):
        raise K12MigrationError("upstream adoption lacks predecessor-seal evidence")
    seal_path = Path(str(seal_meta.get("path", ""))).resolve()
    _require_under(seal_path, predecessor_root, label="predecessor seal")
    seal = _load_object(seal_path, label="predecessor data seal")
    seal_hash = _verify_payload(
        seal, "seal_payload_sha256", label="predecessor data seal"
    )
    if (
        seal.get("status") != "sealed"
        or Path(str(seal.get("release_root", ""))).resolve() != predecessor_root
        or seal_meta.get("file_sha256") != sha256_file(seal_path)
        or seal_meta.get("seal_payload_sha256") != seal_hash
    ):
        raise K12MigrationError("upstream adoption predecessor-seal binding changed")
    current_seal_check = _verify_predecessor_seal_stats(
        seal, predecessor_root=predecessor_root
    )
    if (
        seal_meta.get("pre_adoption_stat_check") != current_seal_check
        or seal_meta.get("post_adoption_stat_check") != current_seal_check
    ):
        raise K12MigrationError("predecessor seal changed across upstream adoption")
    adopted = manifest.get("adopted_paths")
    if not isinstance(adopted, dict) or set(adopted) != set(UPSTREAM_ADOPTION_PATHS):
        raise K12MigrationError("upstream adoption manifest path coverage is invalid")
    for relative, raw in adopted.items():
        if not isinstance(raw, dict):
            raise K12MigrationError(f"invalid adopted path receipt: {relative}")
        destination = Path(str(raw.get("destination", "")))
        source = Path(str(raw.get("source", "")))
        if (
            source.resolve() != (predecessor_root / relative).resolve()
            or destination.resolve() != (successor_root / relative).resolve()
            or raw.get("predecessor_inode_sharing") is not False
        ):
            raise K12MigrationError(f"adopted path root binding is invalid: {relative}")
        files = _adoption_source_files(destination)
        source_files = dict(_adoption_source_files(source))
        destination_hashes = {
            child: sha256_file(path)
            for child, path in files
        }
        source_hashes = {
            child: sha256_file(path) for child, path in source_files.items()
        }
        if (
            canonical_json_sha256(destination_hashes)
            != raw.get("destination_tree_sha256")
            or canonical_json_sha256(source_hashes) != raw.get("source_tree_sha256")
            or set(destination_hashes) != set(source_hashes)
        ):
            raise K12MigrationError(f"completed adoption changed: {relative}")
        tree_identity = {
            child: {
                "source": source_hashes[child],
                "destination": destination_hashes[child],
            }
            for child in sorted(source_hashes)
        }
        if canonical_json_sha256(tree_identity) != raw.get("tree_identity_sha256"):
            raise K12MigrationError(f"adoption tree identity changed: {relative}")
        recorded_files = raw.get("files")
        if not isinstance(recorded_files, dict) or set(recorded_files) != set(
            source_hashes
        ):
            raise K12MigrationError(f"adoption file receipt coverage changed: {relative}")
        if any(path.stat().st_mode & 0o222 for _, path in files):
            raise K12MigrationError(f"completed adoption became writable: {relative}")
        for child, destination_file in files:
            source_file = source_files.get(child)
            if source_file is None:
                raise K12MigrationError(
                    f"completed adoption source coverage changed: {relative}/{child}"
                )
            if (source_file.stat().st_dev, source_file.stat().st_ino) == (
                destination_file.stat().st_dev,
                destination_file.stat().st_ino,
            ):
                raise K12MigrationError(
                    f"completed adoption shares predecessor inode: {relative}/{child}"
                )
            row = recorded_files[child]
            if (
                not isinstance(row, dict)
                or row.get("source_sha256") != source_hashes[child]
                or row.get("destination_sha256") != destination_hashes[child]
                or row.get("same_inode") is not False
                or int(row.get("destination_mode", -1))
                != destination_file.stat().st_mode & 0o777
            ):
                raise K12MigrationError(
                    f"adoption file receipt changed: {relative}/{child}"
                )
    return manifest


def verify_completed_adoption(manifest_path: Path) -> dict[str, Any]:
    """Public fail-closed verifier used by the canonical release audit."""

    return _verify_completed_adoption(manifest_path.resolve())


def adopt_upstream(
    *, predecessor_root: Path, successor_root: Path, predecessor_seal_path: Path
) -> dict[str, Any]:
    """Adopt immutable upstream corpus inputs into a distinct pipeline root."""

    predecessor_root = predecessor_root.resolve()
    successor_root = successor_root.resolve()
    predecessor_seal_path = predecessor_seal_path.resolve()
    if predecessor_root.is_symlink() or not predecessor_root.is_dir():
        raise K12MigrationError(f"predecessor root is invalid: {predecessor_root}")
    if predecessor_root == successor_root:
        raise K12MigrationError("upstream adoption requires a distinct successor root")
    _reject_output_inside_inputs(successor_root, [predecessor_root])
    seal = _load_object(predecessor_seal_path, label="predecessor data seal")
    seal_hash = _verify_payload(
        seal, "seal_payload_sha256", label="predecessor data seal"
    )
    if (
        seal.get("status") != "sealed"
        or Path(str(seal.get("release_root", ""))).resolve() != predecessor_root
    ):
        raise K12MigrationError("predecessor seal does not bind the predecessor root")
    pre_adoption_stat_check = _verify_predecessor_seal_stats(
        seal, predecessor_root=predecessor_root
    )
    manifest_path = successor_root / "corpus/k12_migration/adoption_manifest.json"
    if manifest_path.exists():
        completed = _verify_completed_adoption(manifest_path)
        post_adoption_stat_check = _verify_predecessor_seal_stats(
            seal, predecessor_root=predecessor_root
        )
        if (
            Path(str(completed.get("predecessor_root", ""))).resolve()
            != predecessor_root
            or Path(str(completed.get("successor_root", ""))).resolve()
            != successor_root
            or completed.get("predecessor_seal", {}).get("file_sha256")
            != sha256_file(predecessor_seal_path)
            or pre_adoption_stat_check != post_adoption_stat_check
        ):
            raise K12MigrationError("completed adoption belongs to different roots or seal")
        return completed
    adopted_paths = {
        relative: _adopt_path(
            predecessor_root=predecessor_root,
            successor_root=successor_root,
            relative=relative,
        )
        for relative in UPSTREAM_ADOPTION_PATHS
    }
    post_adoption_stat_check = _verify_predecessor_seal_stats(
        seal, predecessor_root=predecessor_root
    )
    if pre_adoption_stat_check != post_adoption_stat_check:
        raise K12MigrationError("predecessor seal changed while adopting upstream inputs")
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_id": TOOL_ID,
        "status": "complete",
        "predecessor_root": str(predecessor_root),
        "successor_root": str(successor_root),
        "predecessor_seal": {
            "path": str(predecessor_seal_path),
            "file_sha256": sha256_file(predecessor_seal_path),
            "seal_payload_sha256": seal_hash,
            "pre_adoption_stat_check": pre_adoption_stat_check,
            "post_adoption_stat_check": post_adoption_stat_check,
        },
        "embedded_predecessor_paths_are_provenance_only": True,
        "tokenizer_model_prefix_exception": str(
            predecessor_root / "corpus/tokenizer/sp_unigram_64k/tokenizer"
        ),
        "adopted_paths": adopted_paths,
        "resumability": (
            "matching partial files are hash-verified and retained; mismatches fail closed"
        ),
        "predecessor_inode_sharing": False,
    }
    manifest["adoption_manifest_sha256"] = canonical_json_sha256(manifest)
    _write_frozen_json(manifest_path, manifest)
    os.chmod(manifest_path, manifest_path.stat().st_mode & ~0o222)
    return _verify_completed_adoption(manifest_path)


def _prepare_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser("prepare", help="build and freeze the K12 migration plan")
    parser.add_argument("--predecessor-plan", type=Path, required=True)
    parser.add_argument("--predecessor-release", type=Path, required=True)
    parser.add_argument("--adoption-manifest", type=Path, required=True)
    parser.add_argument("--language-map", action="append", default=[], help="K=path")
    parser.add_argument("--successor-plan", type=Path)
    parser.add_argument("--delta-plan", type=Path)
    parser.add_argument("--acquisition-language-map", type=Path)
    parser.add_argument("--migration-plan", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--dry-run", action="store_true")


def _worker_language_index(value: int, parser: argparse.ArgumentParser) -> int:
    if value >= 0:
        return value
    raw = os.environ.get("SLURM_ARRAY_TASK_ID")
    if raw is None:
        parser.error(
            "--language-index without a value requires SLURM_ARRAY_TASK_ID"
        )
    try:
        index = int(raw)
    except ValueError:
        parser.error("SLURM_ARRAY_TASK_ID must be an integer")
    if index < 0:
        parser.error("SLURM_ARRAY_TASK_ID must be non-negative")
    return index


def _add_parallel_merge_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--receipt", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--language-index",
        type=int,
        nargs="?",
        const=-1,
        help="run one language worker; omit value inside a Slurm array",
    )
    mode.add_argument(
        "--merge-summary",
        action="store_true",
        help="verify every worker receipt and publish the final manifests",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    _prepare_parser(subparsers)
    adopt = subparsers.add_parser(
        "adopt-upstream", help="adopt sealed upstream inputs into a new pipeline root"
    )
    adopt.add_argument("--predecessor-root", type=Path, required=True)
    adopt.add_argument("--successor-root", type=Path, required=True)
    adopt.add_argument("--predecessor-seal", type=Path, required=True)
    bootstrap = subparsers.add_parser(
        "bootstrap-merge", help="join predecessor and incremental bootstrap entries"
    )
    bootstrap.add_argument("--migration-plan", type=Path, required=True)
    bootstrap.add_argument("--predecessor-bootstrap", type=Path, required=True)
    bootstrap.add_argument("--incremental-bootstrap", type=Path, required=True)
    _add_parallel_merge_arguments(bootstrap)
    release = subparsers.add_parser(
        "release-merge", help="join predecessor release and finalized physical delta"
    )
    release.add_argument("--migration-plan", type=Path, required=True)
    release.add_argument("--predecessor-release", type=Path, required=True)
    release.add_argument("--delta-release", type=Path, required=True)
    release.add_argument("--bootstrap-manifest", type=Path, required=True)
    _add_parallel_merge_arguments(release)
    args = parser.parse_args()
    if args.command == "adopt-upstream":
        result = adopt_upstream(
            predecessor_root=args.predecessor_root,
            successor_root=args.successor_root,
            predecessor_seal_path=args.predecessor_seal,
        )
    elif args.command == "prepare":
        if not args.language_map:
            parser.error("prepare requires four --language-map K=path arguments")
        if not args.dry_run and not all(
            (
                args.successor_plan,
                args.delta_plan,
                args.acquisition_language_map,
                args.migration_plan,
                args.receipt,
            )
        ):
            parser.error(
                "non-dry-run prepare requires --successor-plan, --delta-plan, "
                "--acquisition-language-map, --migration-plan, and --receipt"
            )
        result = prepare_migration(
            predecessor_plan_path=args.predecessor_plan,
            predecessor_release_dir=args.predecessor_release,
            adoption_manifest_path=args.adoption_manifest,
            language_map_args=args.language_map,
            successor_plan_path=args.successor_plan,
            delta_plan_path=args.delta_plan,
            acquisition_language_map_path=args.acquisition_language_map,
            migration_plan_path=args.migration_plan,
            receipt_path=args.receipt,
            dry_run=args.dry_run,
        )
    elif args.command == "bootstrap-merge":
        if args.language_index is not None:
            if args.work_root is None:
                parser.error("bootstrap worker requires --work-root")
            result = bootstrap_merge_worker(
                migration_plan_path=args.migration_plan,
                predecessor_bootstrap_dir=args.predecessor_bootstrap,
                incremental_bootstrap_dir=args.incremental_bootstrap,
                work_root=args.work_root,
                language_index=_worker_language_index(
                    args.language_index, parser
                ),
            )
        elif args.merge_summary:
            if not all((args.work_root, args.output_dir, args.receipt)):
                parser.error(
                    "bootstrap summary requires --work-root, --output-dir, and --receipt"
                )
            result = finalize_bootstrap_merge(
                migration_plan_path=args.migration_plan,
                predecessor_bootstrap_dir=args.predecessor_bootstrap,
                incremental_bootstrap_dir=args.incremental_bootstrap,
                work_root=args.work_root,
                output_dir=args.output_dir,
                receipt_path=args.receipt,
            )
        else:
            if not all((args.output_dir, args.receipt)):
                parser.error("bootstrap scalar merge requires --output-dir and --receipt")
            result = merge_bootstraps(
                migration_plan_path=args.migration_plan,
                predecessor_bootstrap_dir=args.predecessor_bootstrap,
                incremental_bootstrap_dir=args.incremental_bootstrap,
                output_dir=args.output_dir,
                receipt_path=args.receipt,
            )
    else:
        if args.language_index is not None:
            if args.work_root is None:
                parser.error("release worker requires --work-root")
            result = release_merge_worker(
                migration_plan_path=args.migration_plan,
                predecessor_release_dir=args.predecessor_release,
                delta_release_dir=args.delta_release,
                bootstrap_manifest_path=args.bootstrap_manifest,
                work_root=args.work_root,
                language_index=_worker_language_index(
                    args.language_index, parser
                ),
            )
        elif args.merge_summary:
            if not all((args.work_root, args.output_dir, args.receipt)):
                parser.error(
                    "release summary requires --work-root, --output-dir, and --receipt"
                )
            result = finalize_release_merge(
                migration_plan_path=args.migration_plan,
                predecessor_release_dir=args.predecessor_release,
                delta_release_dir=args.delta_release,
                bootstrap_manifest_path=args.bootstrap_manifest,
                work_root=args.work_root,
                output_dir=args.output_dir,
                receipt_path=args.receipt,
            )
        else:
            if not all((args.output_dir, args.receipt)):
                parser.error("release scalar merge requires --output-dir and --receipt")
            result = merge_releases(
                migration_plan_path=args.migration_plan,
                predecessor_release_dir=args.predecessor_release,
                delta_release_dir=args.delta_release,
                bootstrap_manifest_path=args.bootstrap_manifest,
                output_dir=args.output_dir,
                receipt_path=args.receipt,
            )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "K12MigrationError",
    "adopt_upstream",
    "bootstrap_merge_worker",
    "build_migration_contract",
    "finalize_bootstrap_merge",
    "finalize_release_merge",
    "merge_bootstraps",
    "merge_releases",
    "prepare_migration",
    "release_merge_worker",
    "verify_completed_adoption",
    "main",
]
