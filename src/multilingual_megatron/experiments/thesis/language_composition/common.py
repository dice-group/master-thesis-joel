"""Frozen inputs and shared contracts for language-composition selection."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.repo import find_repo_root


SPEC_SCHEMA = "language_composition_selection/v1"
RECEIPT_SCHEMA = "language_composition_selection_receipt/v1"
DEFAULT_SPEC = Path(
    "configs/scaling_law/multilingual_moe_ab_v2/"
    "language_composition_selection_v1.json"
)


class SelectionError(ValueError):
    """Raised when the frozen selection contract cannot be proven."""


@dataclass(frozen=True)
class ResourceStats:
    """Alpha-smoothed mixture statistics for one selected language set."""

    alpha: float
    total_tokens: int
    weight_sum: float
    english_probability: float
    effective_language_count: float
    probabilities: dict[str, float]
    target_exposure_tokens: dict[str, float]
    availability_tokens: dict[str, int]
    maximum_exposure_to_availability_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SelectionInputs:
    """Validated repository, corpus, mapping, and external inputs."""

    spec_path: Path
    spec_sha256: str
    repo_root: Path
    spec: dict[str, Any]
    candidate_languages: tuple[str, ...]
    reference_languages: tuple[str, ...]
    glottocode_by_language: dict[str, str]
    availability_tokens: dict[str, int]
    artifact_paths: dict[str, Path]
    artifact_sha256: dict[str, str]


def read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SelectionError(f"Cannot read JSON object {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise SelectionError(f"Expected a JSON object: {path}")
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise SelectionError(f"Cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def canonical_sha256(payload: Mapping[str, Any], *, omit: Sequence[str] = ()) -> str:
    clean = {key: value for key, value in payload.items() if key not in set(omit)}
    encoded = json.dumps(
        clean,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def seal_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    sealed = dict(payload)
    sealed.pop("receipt_sha256", None)
    sealed["receipt_sha256"] = canonical_sha256(sealed)
    return sealed


def verify_receipt(payload: Mapping[str, Any]) -> None:
    if payload.get("schema") != RECEIPT_SCHEMA:
        raise SelectionError(f"Expected receipt schema {RECEIPT_SCHEMA}")
    expected = payload.get("receipt_sha256")
    if not isinstance(expected, str) or expected != canonical_sha256(
        payload, omit=("receipt_sha256",)
    ):
        raise SelectionError("Selection receipt self-hash mismatch")


def language_set_sha256(languages: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for language in languages:
        digest.update(language.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def render_json(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write(path, render_json(payload))


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SelectionError(f"{label} must be an object")
    return value


def _group_languages(path: Path) -> tuple[str, ...]:
    payload = read_json(path)
    try:
        languages = payload["0"]["languages"]
    except (KeyError, TypeError) as exc:
        raise SelectionError(f"Language grouping lacks 0.languages: {path}") from exc
    if not isinstance(languages, list) or not all(
        isinstance(item, str) for item in languages
    ):
        raise SelectionError(f"Invalid language list in {path}")
    if len(languages) != len(set(languages)):
        raise SelectionError(f"Duplicate language in {path}")
    declared = payload.get("language_set_sha256")
    observed = language_set_sha256(languages)
    if declared != observed:
        raise SelectionError(f"Ordered language hash mismatch in {path}")
    return tuple(languages)


def mixture_stats(
    languages: Sequence[str],
    availability_tokens: Mapping[str, int],
    *,
    alpha: float,
    total_tokens: int,
    english: str,
) -> ResourceStats:
    if len(languages) != len(set(languages)):
        raise SelectionError("Cannot score a language set with duplicates")
    if english not in languages:
        raise SelectionError(f"Required anchor {english} is absent")
    try:
        availability = {language: int(availability_tokens[language]) for language in languages}
    except KeyError as exc:
        raise SelectionError(f"Missing availability for {exc.args[0]}") from exc
    if any(value <= 0 for value in availability.values()):
        raise SelectionError("All availability values must be positive")
    weights = {language: value**alpha for language, value in availability.items()}
    weight_sum = math.fsum(weights.values())
    probabilities = {
        language: weights[language] / weight_sum for language in languages
    }
    effective = 1.0 / math.fsum(value * value for value in probabilities.values())
    targets = {language: total_tokens * probabilities[language] for language in languages}
    ratios = {
        language: targets[language] / availability[language] for language in languages
    }
    return ResourceStats(
        alpha=alpha,
        total_tokens=total_tokens,
        weight_sum=weight_sum,
        english_probability=probabilities[english],
        effective_language_count=effective,
        probabilities=probabilities,
        target_exposure_tokens=targets,
        availability_tokens=availability,
        maximum_exposure_to_availability_ratio=max(ratios.values()),
    )


def resource_violations(
    stats: ResourceStats,
    *,
    reference_english_probability: float,
    english_tolerance: float,
    reference_effective_language_count: float,
    effective_language_count_tolerance: float,
    numerical_tolerance: float = 1e-9,
) -> list[str]:
    violations: list[str] = []
    if (
        abs(stats.english_probability - reference_english_probability)
        > english_tolerance + numerical_tolerance
    ):
        violations.append("english_probability")
    if (
        abs(stats.effective_language_count - reference_effective_language_count)
        > effective_language_count_tolerance + numerical_tolerance
    ):
        violations.append("effective_language_count")
    for language, target in stats.target_exposure_tokens.items():
        if target > stats.availability_tokens[language] * (1.0 + numerical_tolerance):
            violations.append(f"additional_cycling:{language}")
    return violations


def _resolve_artifacts(
    spec: Mapping[str, Any],
    *,
    artifact_dir: Path,
    overrides: Mapping[str, Path],
) -> tuple[dict[str, Path], dict[str, str]]:
    definitions = _require_mapping(spec.get("external_artifacts"), "external_artifacts")
    unknown = sorted(set(overrides) - set(definitions))
    if unknown:
        raise SelectionError(f"Unknown artifact overrides: {unknown}")
    paths: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    for name, raw in definitions.items():
        definition = _require_mapping(raw, f"external_artifacts.{name}")
        filename = definition.get("filename")
        expected = definition.get("sha256")
        if not isinstance(filename, str) or not isinstance(expected, str):
            raise SelectionError(f"Artifact {name} lacks filename or sha256")
        path = overrides.get(name, artifact_dir / filename).resolve()
        if not path.is_file():
            fallback = (artifact_dir / "data" / filename).resolve()
            if name not in overrides and fallback.is_file():
                path = fallback
            else:
                raise SelectionError(f"Required artifact {name} is missing: {path}")
        observed = sha256_file(path)
        if observed != expected:
            raise SelectionError(
                f"Artifact hash mismatch for {name}: expected {expected}, got {observed}"
            )
        paths[name] = path
        hashes[name] = observed
    return paths, hashes


def load_inputs(
    spec_path: Path = DEFAULT_SPEC,
    *,
    repo_root: Path | None = None,
    artifact_dir: Path,
    artifact_overrides: Mapping[str, Path] | None = None,
) -> SelectionInputs:
    root = (repo_root or find_repo_root(Path(__file__))).resolve()
    resolved_spec = spec_path if spec_path.is_absolute() else root / spec_path
    resolved_spec = resolved_spec.resolve()
    spec = read_json(resolved_spec)
    if spec.get("schema") != SPEC_SCHEMA:
        raise SelectionError(f"Expected spec schema {SPEC_SCHEMA}: {resolved_spec}")

    authorities = _require_mapping(spec.get("repository_authorities"), "repository_authorities")
    loaded_groupings: dict[str, tuple[str, ...]] = {}
    for name in ("candidate_frame", "reference_arm"):
        definition = _require_mapping(authorities.get(name), f"repository_authorities.{name}")
        raw_path = definition.get("path")
        expected_file = definition.get("file_sha256")
        expected_set = definition.get("language_set_sha256")
        if not all(isinstance(value, str) for value in (raw_path, expected_file, expected_set)):
            raise SelectionError(f"Incomplete repository authority {name}")
        path = (root / str(raw_path)).resolve()
        observed_file = sha256_file(path)
        if observed_file != expected_file:
            raise SelectionError(
                f"Repository authority drift for {name}: "
                f"expected {expected_file}, got {observed_file}"
            )
        languages = _group_languages(path)
        if language_set_sha256(languages) != expected_set:
            raise SelectionError(f"Language-set authority drift for {name}")
        loaded_groupings[name] = languages

    candidate = loaded_groupings["candidate_frame"]
    reference = loaded_groupings["reference_arm"]
    policy = _require_mapping(spec.get("selection_policy"), "selection_policy")
    set_size = int(policy.get("set_size", -1))
    english = str(policy.get("required_language", ""))
    if len(candidate) != 50 or len(reference) != set_size or set_size != 12:
        raise SelectionError("Expected an exact K50 frame and K12 reference")
    if not set(reference).issubset(candidate) or english not in reference:
        raise SelectionError("Reference must be a K12 subset of K50 containing English")

    mappings_raw = _require_mapping(spec.get("glottocode_by_language"), "glottocode_by_language")
    availability_raw = _require_mapping(spec.get("availability_tokens"), "availability_tokens")
    if set(mappings_raw) != set(candidate):
        raise SelectionError("Glottocode mapping keys must exactly equal the K50 frame")
    if set(availability_raw) != set(candidate):
        raise SelectionError("Availability keys must exactly equal the K50 frame")
    mappings = {key: str(value) for key, value in mappings_raw.items()}
    if any(len(value) != 8 for value in mappings.values()):
        raise SelectionError("Every mapped Glottocode must contain eight characters")
    availability = {key: int(value) for key, value in availability_raw.items()}

    sampling = _require_mapping(
        authorities.get("sampling_plan"), "repository_authorities.sampling_plan"
    )
    sampling_path = (root / str(sampling.get("path"))).resolve()
    expected_sampling_hash = str(sampling.get("file_sha256", ""))
    if sha256_file(sampling_path) != expected_sampling_hash:
        raise SelectionError("Frozen 32B sampling-plan hash drifted")
    sampling_payload = read_json(sampling_path)
    try:
        observed_availability = {
            language: int(
                sampling_payload["physical_pool"][language][
                    "estimated_train_rehydrated_tokens"
                ]
            )
            for language in candidate
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise SelectionError("Sampling plan lacks the frozen K50 availability vector") from exc
    if observed_availability != availability:
        raise SelectionError("Embedded K50 availability vector drifted from its source plan")

    resource = _require_mapping(spec.get("resource_policy"), "resource_policy")
    reference_stats = mixture_stats(
        reference,
        availability,
        alpha=float(resource["alpha"]),
        total_tokens=int(resource["total_tokens"]),
        english=english,
    )
    if not math.isclose(
        reference_stats.english_probability,
        float(resource["reference_english_probability"]),
        rel_tol=0.0,
        abs_tol=1e-14,
    ):
        raise SelectionError("Frozen reference English probability does not replay")
    if not math.isclose(
        reference_stats.effective_language_count,
        float(resource["reference_effective_language_count"]),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise SelectionError("Frozen reference effective language count does not replay")
    if resource_violations(
        reference_stats,
        reference_english_probability=float(resource["reference_english_probability"]),
        english_tolerance=float(resource["english_probability_absolute_tolerance"]),
        reference_effective_language_count=float(
            resource["reference_effective_language_count"]
        ),
        effective_language_count_tolerance=float(
            resource["effective_language_count_absolute_tolerance"]
        ),
    ):
        raise SelectionError("The frozen reference arm is not resource-feasible")

    paths, hashes = _resolve_artifacts(
        spec,
        artifact_dir=artifact_dir.resolve(),
        overrides={key: value.resolve() for key, value in (artifact_overrides or {}).items()},
    )
    return SelectionInputs(
        spec_path=resolved_spec,
        spec_sha256=sha256_file(resolved_spec),
        repo_root=root,
        spec=spec,
        candidate_languages=candidate,
        reference_languages=reference,
        glottocode_by_language=mappings,
        availability_tokens=availability,
        artifact_paths=paths,
        artifact_sha256=hashes,
    )
