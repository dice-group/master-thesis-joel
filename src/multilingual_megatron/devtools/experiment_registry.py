"""Validation helpers for the repository experiment lifecycle registry."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


REGISTRY_SCHEMA = "multilingual_megatron_experiment_registry/v1"
LIFECYCLES = frozenset({"active", "sealed", "archived"})
STAGES = frozenset({"pipeline", "data", "stage1", "stage2", "systems"})
KINDS = frozenset({"pipeline", "experiment", "release", "recipe", "campaign"})
DEFAULT_SUITES = frozenset({"core_pipeline", "stage1_science", "stage2_active"})
EXPECTED_SUITE_BY_STAGE = {
    "pipeline": "core_pipeline",
    "data": "core_pipeline",
    "stage1": "stage1_science",
    "stage2": "stage2_active",
}
_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _safe_relative_path(raw: Any) -> Path | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    path = Path(raw)
    if path.is_absolute() or path == Path(".") or ".." in path.parts:
        return None
    return path


def validate_experiment_registry(
    repo_root: Path,
    registry_path: Path | None = None,
) -> list[str]:
    """Return validation errors without mutating or resolving registry entries."""

    repo_root = repo_root.resolve()
    registry_path = registry_path or repo_root / "configs" / "experiments" / "registry.json"
    try:
        payload = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read experiment registry {registry_path}: {exc}"]

    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["experiment registry must be a JSON object"]
    if payload.get("schema") != REGISTRY_SCHEMA:
        errors.append(f"experiment registry schema must be {REGISTRY_SCHEMA!r}")
    if not _DATE_PATTERN.fullmatch(str(payload.get("updated_at", ""))):
        errors.append("experiment registry updated_at must use YYYY-MM-DD")

    entries = payload.get("experiments")
    if not isinstance(entries, list) or not entries:
        errors.append("experiment registry experiments must be a non-empty list")
        return errors

    identifiers: set[str] = set()
    for index, entry in enumerate(entries):
        label = f"experiment[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"{label} must be an object")
            continue

        identifier = entry.get("id")
        if not isinstance(identifier, str) or not _ID_PATTERN.fullmatch(identifier):
            errors.append(f"{label}.id must match {_ID_PATTERN.pattern}")
        elif identifier in identifiers:
            errors.append(f"duplicate experiment id: {identifier}")
        else:
            identifiers.add(identifier)
            label = identifier

        for field in ("title", "summary"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                errors.append(f"{label}.{field} must be a non-empty string")

        stage = entry.get("stage")
        if stage not in STAGES:
            errors.append(f"{label}.stage must be one of {sorted(STAGES)}")
        kind = entry.get("kind")
        if kind not in KINDS:
            errors.append(f"{label}.kind must be one of {sorted(KINDS)}")
        lifecycle = entry.get("lifecycle")
        if lifecycle not in LIFECYCLES:
            errors.append(f"{label}.lifecycle must be one of {sorted(LIFECYCLES)}")

        suite = entry.get("verification_suite")
        if lifecycle == "active" and suite not in DEFAULT_SUITES:
            errors.append(f"{label} is active and must name a maintained verification suite")
        elif lifecycle == "sealed" and suite is not None and suite not in DEFAULT_SUITES:
            errors.append(f"{label} has an unknown sealed-evidence verification suite")
        elif lifecycle == "archived" and suite is not None:
            errors.append(f"{label} is archived and must not be in a maintained suite")
        expected_suite = EXPECTED_SUITE_BY_STAGE.get(stage)
        if (
            lifecycle in {"active", "sealed"}
            and suite is not None
            and expected_suite is not None
            and suite != expected_suite
        ):
            errors.append(
                f"{label} stage {stage!r} must use verification suite {expected_suite!r}"
            )

        authority_paths = entry.get("authority_paths")
        if not isinstance(authority_paths, list) or not authority_paths:
            errors.append(f"{label}.authority_paths must be a non-empty list")
            continue
        seen_paths: set[str] = set()
        for raw_path in authority_paths:
            relative = _safe_relative_path(raw_path)
            if relative is None:
                errors.append(f"{label} has an unsafe authority path: {raw_path!r}")
                continue
            normalized = relative.as_posix()
            if normalized in seen_paths:
                errors.append(f"{label} repeats authority path: {normalized}")
                continue
            seen_paths.add(normalized)
            if relative.parts[0] in {"dist", "outputs", "tmp"}:
                errors.append(f"{label} authority cannot live under generated path {relative.parts[0]}/")
            candidate = repo_root / relative
            if not candidate.resolve().is_relative_to(repo_root):
                errors.append(f"{label} authority resolves outside the repository: {normalized}")
            elif not candidate.exists():
                errors.append(f"{label} authority path does not exist: {normalized}")

    return errors
