"""Promote the completed A/B-v2 recovery corpus to canonical workflow paths.

The recovery pipeline intentionally wrote outside the canonical workflow paths.
This utility makes an atomic, storage-neutral promotion with hard links, keeps
the superseded canonical artifacts as backups, and records an auditable receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any


class PromotionError(RuntimeError):
    """Raised when recovery artifacts cannot be promoted safely."""


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PromotionError(f"cannot read JSON artifact {path}: {error}") from error
    if not isinstance(payload, dict):
        raise PromotionError(f"JSON artifact is not an object: {path}")
    return payload


def _canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _inventory(root: Path) -> dict[str, tuple[int, int, int]]:
    """Return relative file -> (device, inode, size), rejecting symlinks."""

    if root.is_symlink():
        raise PromotionError(f"promotion source is a symlink: {root}")
    if root.is_file():
        stat = root.stat()
        return {".": (stat.st_dev, stat.st_ino, stat.st_size)}
    if not root.is_dir():
        raise PromotionError(f"promotion source does not exist: {root}")
    inventory: dict[str, tuple[int, int, int]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise PromotionError(f"promotion source contains a symlink: {path}")
        if path.is_file():
            stat = path.stat()
            inventory[path.relative_to(root).as_posix()] = (
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
            )
    if not inventory:
        raise PromotionError(f"promotion source contains no files: {root}")
    return inventory


def _same_hardlink_tree(source: Path, target: Path) -> bool:
    try:
        return _inventory(source) == _inventory(target)
    except PromotionError:
        return False


def _hardlink_clone(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        raise PromotionError(f"staging target already exists: {target}")
    if source.is_file():
        os.link(source, target)
    else:
        shutil.copytree(source, target, copy_function=os.link, symlinks=False)
    if not _same_hardlink_tree(source, target):
        raise PromotionError(f"hard-link verification failed for {source} -> {target}")


def _validate_recovery(corpus: Path) -> None:
    release = _load_json(corpus / "recovery_v2/release_32b/corpus_manifest.json")
    if release.get("ready") is not True or release.get("release_status") != "ready":
        raise PromotionError("recovery corpus manifest is not ready")
    languages = release.get("languages")
    if not isinstance(languages, dict) or len(languages) != 200:
        raise PromotionError("recovery corpus manifest does not contain 200 languages")

    tokenized_source = (
        corpus / "recovery_v2/tokenized_order_fixed"
        if (corpus / "recovery_v2/tokenized_order_fixed").is_dir()
        else corpus / "recovery_v2/tokenized"
    )
    tokenization = _load_json(tokenized_source / "tokenization_report.json")
    if tokenization.get("pass") is not True:
        raise PromotionError("recovery tokenization report is not passing")
    if tokenization.get("language_count") != 200 or tokenization.get("item_count") != 400:
        raise PromotionError("recovery tokenization report has unexpected coverage")
    if tokenization.get("maximum_tier") != "K200":
        raise PromotionError("recovery tokenization report does not cover K200")


def promote_recovery(release_root: Path) -> dict[str, Any]:
    release_root = release_root.resolve()
    corpus = release_root / "corpus"
    control = release_root / "control"
    _validate_recovery(corpus)

    tokenized_source = (
        corpus / "recovery_v2/tokenized_order_fixed"
        if (corpus / "recovery_v2/tokenized_order_fixed").is_dir()
        else corpus / "recovery_v2/tokenized"
    )
    mappings = [
        (
            corpus / "recovery_v1/token_calibration_refined.json",
            corpus / "token_calibration.json",
            corpus / "token_calibration.pre_recovery_v2.json",
        ),
        (
            corpus / "recovery_v2/sampling_plan_32b_refined.json",
            corpus / "sampling_plan_32b.json",
            corpus / "sampling_plan_32b.pre_recovery_v2.json",
        ),
        (
            corpus / "recovery_v2/production_bootstrap",
            corpus / "production_bootstrap",
            corpus / "production_bootstrap.pre_recovery_v2",
        ),
        (
            corpus / "recovery_v2/release_32b",
            corpus / "release_32b",
            corpus / "release_32b.pre_recovery_v2",
        ),
        (
            corpus / "recovery_v2/tokenization",
            corpus / "tokenization_work",
            corpus / "tokenization_work.pre_recovery_v2",
        ),
        (
            tokenized_source,
            corpus / "tokenized",
            corpus / "tokenized.pre_recovery_v2",
        ),
    ]

    inventories = {source: _inventory(source) for source, _, _ in mappings}
    if all(_same_hardlink_tree(source, target) for source, target, _ in mappings):
        status = "already_promoted"
    else:
        transaction = uuid.uuid4().hex
        staged: list[tuple[Path, Path, Path, Path]] = []
        for source, target, backup in mappings:
            if _same_hardlink_tree(source, target):
                continue
            if target.exists() and not _same_hardlink_tree(source, target) and backup.exists():
                raise PromotionError(
                    f"refusing to replace {target}: its preservation backup already exists at {backup}"
                )
            stage = target.with_name(f".{target.name}.promotion-{transaction}")
            _hardlink_clone(source, stage)
            staged.append((source, target, backup, stage))

        installed: list[tuple[Path, Path, Path, bool]] = []
        try:
            for source, target, backup, stage in staged:
                moved_old = False
                if target.exists():
                    os.replace(target, backup)
                    moved_old = True
                os.replace(stage, target)
                if not _same_hardlink_tree(source, target):
                    raise PromotionError(f"post-install verification failed for {target}")
                installed.append((target, backup, stage, moved_old))
        except Exception:
            for target, backup, stage, moved_old in reversed(installed):
                if target.exists():
                    os.replace(target, stage)
                if moved_old and backup.exists():
                    os.replace(backup, target)
            raise
        status = "promoted"

    entries = []
    for source, target, backup in mappings:
        if not _same_hardlink_tree(source, target):
            raise PromotionError(f"canonical artifact is not the recovery hard-link clone: {target}")
        entries.append(
            {
                "source": str(source),
                "canonical": str(target),
                "preserved_previous": str(backup) if backup.exists() else None,
                "file_count": len(inventories[source]),
                "bytes": sum(item[2] for item in inventories[source].values()),
                "hardlink_identity_verified": True,
            }
        )

    receipt: dict[str, Any] = {
        "schema_version": 1,
        "status": status,
        "release_root": str(release_root),
        "method": "same-filesystem hard-link clone with atomic rename",
        "content_bytes_copied": 0,
        "entries": entries,
    }
    receipt["receipt_payload_sha256"] = _canonical_hash(receipt)
    _atomic_json(control / "recovery_promotion.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, required=True)
    args = parser.parse_args()
    receipt = promote_recovery(args.release_root)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
