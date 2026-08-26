"""Pinned primary and robustness language-distance construction."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import pickle
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp

from .common import SelectionError, SelectionInputs


PRIMARY_AXES = ("typology", "genealogy", "script")
SECONDARY_AXES = ("typology", "genealogy")
GENETIC_DISTANCE_MAX = 32.123024


@dataclass(frozen=True)
class DistanceBundle:
    """Complete frozen distance matrices over the ATLAS K50 frame."""

    languages: tuple[str, ...]
    primary: dict[str, np.ndarray]
    secondary: dict[str, np.ndarray]
    mapping_audit: dict[str, dict[str, str]]
    feature_audit: dict[str, Any]
    matrix_sha256: str


def _mapping_audit(inputs: SelectionInputs) -> dict[str, dict[str, str]]:
    path = inputs.artifact_paths["glottolog_languages"]
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as exc:
        raise SelectionError(f"Cannot read Glottolog language table: {exc}") from exc
    by_id = {str(row.get("Glottocode")): row for row in rows}
    if len(by_id) != len(rows):
        raise SelectionError("Glottolog language table contains duplicate Glottocodes")
    exception = inputs.spec.get("mapping_exceptions", {})
    audit: dict[str, dict[str, str]] = {}
    for language in inputs.candidate_languages:
        glottocode = inputs.glottocode_by_language[language]
        row = by_id.get(glottocode)
        if row is None:
            raise SelectionError(f"Mapped Glottocode is absent from Glottolog: {glottocode}")
        iso = language.split("_", 1)[0]
        observed_iso = str(row.get("ISO639P3code", ""))
        allowed_iso = str(exception.get(language, {}).get("glottolog_iso", iso))
        if observed_iso != allowed_iso:
            raise SelectionError(
                f"Glottolog ISO mismatch for {language}: expected {allowed_iso}, got {observed_iso}"
            )
        level = str(row.get("Level", ""))
        if level not in {"language", "dialect"}:
            raise SelectionError(
                f"Selection mapping must resolve to a language or dialect: {language} -> {level}"
            )
        audit[language] = {
            "fineweb_id": language,
            "fineweb_iso639_3": iso,
            "glottocode": glottocode,
            "glottolog_iso639_3": observed_iso,
            "glottolog_name": str(row.get("Name", "")),
            "level": level,
            "family_id": str(row.get("Family_ID", "")),
            "language_id": str(row.get("Language_ID", "")),
            "mapping_rule": str(
                exception.get(language, {}).get("rule", "direct_iso639_3_match")
            ),
        }
    return audit


def _latent_probability(model: Mapping[str, Any], observation: np.ndarray) -> float:
    try:
        prior = np.asarray(model["P_z"], dtype=float)
        conditional = model["P_x_given_z"]
    except (KeyError, TypeError) as exc:
        raise SelectionError("Malformed latent-islands model") from exc
    with np.errstate(divide="ignore", invalid="ignore"):
        log_probability = np.log(prior)
        for index, value in enumerate(observation.astype(int)):
            if value not in (0, 1):
                raise SelectionError("Latent-islands input is not binary after official cast")
            log_probability += np.log(np.asarray(conditional[index])[:, value])
        log_probability -= logsumexp(log_probability)
    result = float(np.exp(log_probability)[1])
    if not math.isfinite(result):
        raise SelectionError("Non-finite latent-island posterior")
    return result


def _cosine_distance(first: np.ndarray, second: np.ndarray) -> float:
    magnitude = float(np.linalg.norm(first) * np.linalg.norm(second))
    if magnitude < 1e-10:
        return 0.0
    value = 1.0 - float(np.dot(first, second)) / magnitude
    return min(1.0, max(0.0, value))


def _angular_distance(first: np.ndarray, second: np.ndarray) -> float:
    norm_first = float(np.linalg.norm(first))
    norm_second = float(np.linalg.norm(second))
    if norm_first == 0.0:
        first = np.full(first.shape, 1e-10, dtype=float)
        norm_first = float(np.linalg.norm(first))
    if norm_second == 0.0:
        second = np.full(second.shape, 1e-10, dtype=float)
        norm_second = float(np.linalg.norm(second))
    cosine = float(np.dot(first / norm_first, second / norm_second))
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return round(2.0 * float(np.arccos(cosine)) / math.pi, 4)


def _typology_matrices(
    inputs: SelectionInputs,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    matrix_path = inputs.artifact_paths["urielplus_softimpute"]
    islands_path = inputs.artifact_paths["latent_islands"]
    try:
        frame = pd.read_csv(matrix_path, index_col=0)
        with islands_path.open("rb") as handle:
            islands = pickle.load(handle)  # noqa: S301 - hash-pinned research artifact
    except (OSError, ValueError, pickle.UnpicklingError) as exc:
        raise SelectionError(f"Cannot load pinned typology artifacts: {exc}") from exc
    if frame.shape[1] != 800:
        raise SelectionError(f"Expected 800 URIEL+ features, got {frame.shape[1]}")
    if not isinstance(islands, list) or len(islands) != 325:
        raise SelectionError("Expected the released 325 latent islands")

    glottocodes = [inputs.glottocode_by_language[item] for item in inputs.candidate_languages]
    missing = sorted(set(glottocodes) - set(frame.index))
    if missing:
        raise SelectionError(f"URIEL+ typology coverage is incomplete: {missing}")
    rows = {code: frame.loc[code].to_numpy(dtype=float) for code in glottocodes}
    posteriors: dict[str, np.ndarray] = {}
    for code, values in rows.items():
        island_values: list[float] = []
        for island in islands:
            try:
                indices = np.asarray(island["indices"], dtype=int)
                model = island["model"]
            except (KeyError, TypeError) as exc:
                raise SelectionError("Malformed latent-islands entry") from exc
            island_values.append(_latent_probability(model, values[indices]))
        posteriors[code] = np.asarray(island_values, dtype=float)

    count = len(glottocodes)
    primary = np.zeros((count, count), dtype=np.float64)
    secondary = np.zeros((count, count), dtype=np.float64)
    for first in range(count):
        for second in range(first + 1, count):
            first_code = glottocodes[first]
            second_code = glottocodes[second]
            primary_value = _cosine_distance(
                posteriors[first_code], posteriors[second_code]
            )
            secondary_value = _angular_distance(rows[first_code], rows[second_code])
            primary[first, second] = primary[second, first] = primary_value
            secondary[first, second] = secondary[second, first] = secondary_value

    feature_audit = {
        "released_feature_count": int(frame.shape[1]),
        "latent_island_count": len(islands),
        "candidate_languages": count,
        "candidate_rows_with_any_nonfinite_value": sum(
            int(not np.isfinite(values).all()) for values in rows.values()
        ),
        "candidate_rows_with_released_missing_sentinel": sum(
            int(np.any(values == -1.0)) for values in rows.values()
        ),
        "primary_representation": "325 latent-island posterior probabilities",
        "secondary_representation": "released 800-feature SoftImpute row",
    }
    return primary, secondary, feature_audit


def _genealogy_primary(inputs: SelectionInputs) -> np.ndarray:
    path = inputs.artifact_paths["genetic_embeddings"]
    try:
        frame = pd.read_csv(path, index_col=0)
    except (OSError, ValueError) as exc:
        raise SelectionError(f"Cannot load genetic embeddings: {exc}") from exc
    codes = [inputs.glottocode_by_language[item] for item in inputs.candidate_languages]
    missing = sorted(set(codes) - set(frame.index))
    if missing:
        raise SelectionError(f"Genetic embedding coverage is incomplete: {missing}")
    vectors = {
        code: torch.tensor(frame.loc[code].to_numpy(), dtype=torch.float32)
        for code in codes
    }
    count = len(codes)
    matrix = np.zeros((count, count), dtype=np.float64)
    for first in range(count):
        for second in range(first + 1, count):
            first_vector = vectors[codes[first]]
            second_vector = vectors[codes[second]]
            lorentz_product = -first_vector[:1] * second_vector[:1] + (
                first_vector[1:] * second_vector[1:]
            ).sum()
            argument = torch.clamp(
                -lorentz_product,
                min=1.0 + torch.finfo(torch.float64).eps,
            )
            value = float(torch.acosh(argument).item()) / GENETIC_DISTANCE_MAX
            if not 0.0 <= value <= 1.0 + 1e-7:
                raise SelectionError("Normalized hyperboloid distance is out of bounds")
            matrix[first, second] = matrix[second, first] = value
    return matrix


def _tree_paths(adjacency: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    parent: dict[str, str] = {}
    nodes: set[str] = set(adjacency)
    for raw_parent, raw_children in adjacency.items():
        if not isinstance(raw_parent, str) or not isinstance(raw_children, list):
            raise SelectionError("Malformed genetic adjacency list")
        for child in raw_children:
            if not isinstance(child, str):
                raise SelectionError("Malformed child in genetic adjacency list")
            previous = parent.get(child)
            if previous is not None and previous != raw_parent:
                raise SelectionError(f"Genetic tree node has two parents: {child}")
            parent[child] = raw_parent
            nodes.add(child)
    paths: dict[str, tuple[str, ...]] = {}
    for node in nodes:
        reverse = [node]
        seen = {node}
        current = node
        while current in parent:
            current = parent[current]
            if current in seen:
                raise SelectionError("Cycle in pinned genetic adjacency list")
            seen.add(current)
            reverse.append(current)
        paths[node] = tuple(reversed(reverse))
    return paths


def _genealogy_secondary(inputs: SelectionInputs) -> np.ndarray:
    path = inputs.artifact_paths["genetic_adjacency"]
    try:
        with path.open("rb") as handle:
            adjacency = pickle.load(handle)  # noqa: S301 - hash-pinned research artifact
    except (OSError, pickle.UnpicklingError) as exc:
        raise SelectionError(f"Cannot load genetic adjacency list: {exc}") from exc
    if not isinstance(adjacency, dict):
        raise SelectionError("Genetic adjacency artifact must contain an object")
    paths = _tree_paths(adjacency)
    codes = [inputs.glottocode_by_language[item] for item in inputs.candidate_languages]
    missing = sorted(set(codes) - set(paths))
    if missing:
        raise SelectionError(f"Glottolog tree coverage is incomplete: {missing}")
    count = len(codes)
    matrix = np.zeros((count, count), dtype=np.float64)
    for first in range(count):
        first_path = paths[codes[first]]
        first_depth = len(first_path) - 1
        for second in range(first + 1, count):
            second_path = paths[codes[second]]
            second_depth = len(second_path) - 1
            if first_path[0] != second_path[0]:
                value = 1.0
            else:
                shared_nodes = 0
                for left, right in zip(first_path, second_path):
                    if left != right:
                        break
                    shared_nodes += 1
                shared_edges = max(0, shared_nodes - 1)
                denominator = max(first_depth, second_depth)
                if denominator <= 0:
                    raise SelectionError("Degenerate within-family Glottolog path")
                value = 1.0 - shared_edges / denominator
            matrix[first, second] = matrix[second, first] = value
    return matrix


def _script_matrix(languages: Sequence[str]) -> np.ndarray:
    scripts = [item.split("_", 1)[1] for item in languages]
    count = len(languages)
    matrix = np.zeros((count, count), dtype=np.float64)
    for first in range(count):
        for second in range(first + 1, count):
            value = float(scripts[first] != scripts[second])
            matrix[first, second] = matrix[second, first] = value
    return matrix


def _validate_matrix(name: str, matrix: np.ndarray, count: int) -> None:
    if matrix.shape != (count, count):
        raise SelectionError(f"{name} distance matrix has the wrong shape")
    if not np.isfinite(matrix).all():
        raise SelectionError(f"{name} distance matrix contains non-finite values")
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-12):
        raise SelectionError(f"{name} distance matrix is not symmetric")
    if not np.allclose(np.diag(matrix), 0.0, rtol=0.0, atol=1e-12):
        raise SelectionError(f"{name} distance matrix has a nonzero diagonal")
    if float(matrix.min()) < -1e-12 or float(matrix.max()) > 1.0 + 1e-7:
        raise SelectionError(f"{name} distance matrix is outside [0, 1]")


def _matrix_digest(
    languages: Sequence[str],
    primary: Mapping[str, np.ndarray],
    secondary: Mapping[str, np.ndarray],
) -> str:
    digest = hashlib.sha256()
    for language in languages:
        digest.update(language.encode("utf-8") + b"\n")
    for scope, matrices in (("primary", primary), ("secondary", secondary)):
        for name in sorted(matrices):
            digest.update(f"{scope}:{name}\n".encode("utf-8"))
            digest.update(np.asarray(matrices[name], dtype="<f8").tobytes(order="C"))
    return digest.hexdigest()


def build_distance_bundle(inputs: SelectionInputs) -> DistanceBundle:
    mapping_audit = _mapping_audit(inputs)
    typology_primary, typology_secondary, feature_audit = _typology_matrices(inputs)
    primary = {
        "typology": typology_primary,
        "genealogy": _genealogy_primary(inputs),
        "script": _script_matrix(inputs.candidate_languages),
    }
    secondary = {
        "typology": typology_secondary,
        "genealogy": _genealogy_secondary(inputs),
    }
    for name, matrix in {**primary, **{f"secondary_{k}": v for k, v in secondary.items()}}.items():
        _validate_matrix(name, matrix, len(inputs.candidate_languages))
    return DistanceBundle(
        languages=inputs.candidate_languages,
        primary=primary,
        secondary=secondary,
        mapping_audit=mapping_audit,
        feature_audit=feature_audit,
        matrix_sha256=_matrix_digest(inputs.candidate_languages, primary, secondary),
    )


def mean_pairwise_distance(
    languages: Sequence[str],
    *,
    frame: Sequence[str],
    matrix: np.ndarray,
) -> float:
    indices = [frame.index(language) for language in languages]
    values = [
        float(matrix[first, second])
        for offset, first in enumerate(indices)
        for second in indices[offset + 1 :]
    ]
    if len(values) != len(languages) * (len(languages) - 1) // 2:
        raise SelectionError("Pairwise-distance count is inconsistent")
    return math.fsum(values) / len(values)


def pairwise_distribution(
    languages: Sequence[str],
    *,
    frame: Sequence[str],
    matrix: np.ndarray,
) -> dict[str, float | int]:
    indices = [frame.index(language) for language in languages]
    values = np.asarray(
        [
            matrix[first, second]
            for offset, first in enumerate(indices)
            for second in indices[offset + 1 :]
        ],
        dtype=float,
    )
    return {
        "pair_count": int(values.size),
        "minimum": float(values.min()),
        "q25": float(np.quantile(values, 0.25)),
        "median": float(np.quantile(values, 0.5)),
        "q75": float(np.quantile(values, 0.75)),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
    }


def render_pairwise_csv(bundle: DistanceBundle) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "language_a",
            "language_b",
            "typology_primary",
            "genealogy_primary",
            "script_primary",
            "typology_secondary",
            "genealogy_secondary",
        ]
    )
    for first, language_a in enumerate(bundle.languages):
        for second in range(first + 1, len(bundle.languages)):
            language_b = bundle.languages[second]
            writer.writerow(
                [
                    language_a,
                    language_b,
                    f"{bundle.primary['typology'][first, second]:.15g}",
                    f"{bundle.primary['genealogy'][first, second]:.15g}",
                    f"{bundle.primary['script'][first, second]:.15g}",
                    f"{bundle.secondary['typology'][first, second]:.15g}",
                    f"{bundle.secondary['genealogy'][first, second]:.15g}",
                ]
            )
    return output.getvalue().encode("utf-8")
