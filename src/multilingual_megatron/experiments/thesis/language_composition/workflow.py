"""End-to-end selection, evidence emission, and independent verification."""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy
import pandas
import scipy
import torch

from .common import (
    RECEIPT_SCHEMA,
    SelectionError,
    SelectionInputs,
    atomic_write,
    canonical_sha256,
    language_set_sha256,
    load_inputs,
    mixture_stats,
    read_json,
    render_json,
    resource_violations,
    seal_receipt,
    sha256_file,
    verify_receipt,
    write_json,
)
from .distances import (
    PRIMARY_AXES,
    SECONDARY_AXES,
    DistanceBundle,
    build_distance_bundle,
    mean_pairwise_distance,
    pairwise_distribution,
    render_pairwise_csv,
)
from .optimization import ArmOptimization, OptimizationRun, optimize_language_sets


@dataclass(frozen=True)
class SelectionComputation:
    """In-memory scientific result before any artifacts are promoted."""

    inputs: SelectionInputs
    distances: DistanceBundle
    primary_run: OptimizationRun
    sensitivity_run: OptimizationRun
    scientific_payload: dict[str, Any]


def _jaccard(first: Sequence[str], second: Sequence[str]) -> dict[str, Any]:
    left = set(first)
    right = set(second)
    intersection = sorted(left & right)
    union = left | right
    return {
        "intersection": intersection,
        "intersection_count": len(intersection),
        "jaccard": len(intersection) / len(union),
        "only_first": sorted(left - right),
        "only_second": sorted(right - left),
    }


def _normalized(
    raw: Mapping[str, float], ranges: Mapping[str, Mapping[str, Any]]
) -> dict[str, float]:
    return {
        axis: (float(raw[axis]) - float(ranges[axis]["minimum"]))
        / (float(ranges[axis]["maximum"]) - float(ranges[axis]["minimum"]))
        for axis in PRIMARY_AXES
    }


def _scores(
    languages: Sequence[str], bundle: DistanceBundle
) -> tuple[dict[str, float], dict[str, float]]:
    primary = {
        axis: mean_pairwise_distance(
            languages, frame=bundle.languages, matrix=bundle.primary[axis]
        )
        for axis in PRIMARY_AXES
    }
    secondary = {
        axis: mean_pairwise_distance(
            languages, frame=bundle.languages, matrix=bundle.secondary[axis]
        )
        for axis in SECONDARY_AXES
    }
    return primary, secondary


def _set_record(
    inputs: SelectionInputs,
    bundle: DistanceBundle,
    run: OptimizationRun,
    *,
    name: str,
    languages: Sequence[str],
    optimization: ArmOptimization | None,
) -> dict[str, Any]:
    primary, secondary = _scores(languages, bundle)
    resource = inputs.spec["resource_policy"]
    stats = mixture_stats(
        languages,
        inputs.availability_tokens,
        alpha=float(resource["alpha"]),
        total_tokens=int(resource["total_tokens"]),
        english=str(inputs.spec["selection_policy"]["required_language"]),
    )
    violations = resource_violations(
        stats,
        reference_english_probability=float(resource["reference_english_probability"]),
        english_tolerance=float(resource["english_probability_absolute_tolerance"]),
        reference_effective_language_count=float(
            resource["reference_effective_language_count"]
        ),
        effective_language_count_tolerance=float(
            resource["effective_language_count_absolute_tolerance"]
        ),
    )
    record: dict[str, Any] = {
        "name": name,
        "languages": list(languages),
        "language_set_sha256": language_set_sha256(languages),
        "resource_statistics": stats.to_dict(),
        "resource_violations": violations,
        "primary_mean_pairwise_distance": primary,
        "primary_normalized_mean_pairwise_distance": _normalized(
            primary, run.feasible_ranges
        ),
        "secondary_mean_pairwise_distance": secondary,
        "pairwise_distributions": {
            "primary": {
                axis: pairwise_distribution(
                    languages, frame=bundle.languages, matrix=bundle.primary[axis]
                )
                for axis in PRIMARY_AXES
            },
            "secondary": {
                axis: pairwise_distribution(
                    languages, frame=bundle.languages, matrix=bundle.secondary[axis]
                )
                for axis in SECONDARY_AXES
            },
        },
    }
    if optimization is not None:
        record["optimization_certificate"] = {
            "sorted_lexicographic_objective": list(optimization.sorted_objective),
            "winning_axis_order": list(optimization.winning_axis_order),
            "canonical_atlas_k50_index_tuple": list(
                optimization.canonical_index_tuple
            ),
        }
    return record


def _gate(
    gates: list[dict[str, Any]], name: str, passed: bool, details: Mapping[str, Any]
) -> None:
    gates.append({"name": name, "passed": bool(passed), "details": dict(details)})


def _directional_gates(
    gates: list[dict[str, Any]],
    *,
    prefix: str,
    compact: Mapping[str, Any],
    reference: Mapping[str, Any],
    diverse: Mapping[str, Any],
    gate_tolerance: float,
    require_tertiles: bool,
) -> None:
    for axis in PRIMARY_AXES:
        compact_raw = float(compact["primary_mean_pairwise_distance"][axis])
        reference_raw = float(reference["primary_mean_pairwise_distance"][axis])
        diverse_raw = float(diverse["primary_mean_pairwise_distance"][axis])
        _gate(
            gates,
            f"{prefix}:primary_direction:{axis}",
            compact_raw + gate_tolerance < reference_raw
            and reference_raw + gate_tolerance < diverse_raw,
            {
                "compact": compact_raw,
                "reference": reference_raw,
                "diverse": diverse_raw,
            },
        )
        if require_tertiles:
            compact_z = float(
                compact["primary_normalized_mean_pairwise_distance"][axis]
            )
            diverse_z = float(
                diverse["primary_normalized_mean_pairwise_distance"][axis]
            )
            _gate(
                gates,
                f"{prefix}:primary_tertiles:{axis}",
                compact_z <= 1.0 / 3.0 + gate_tolerance
                and diverse_z >= 2.0 / 3.0 - gate_tolerance,
                {"compact": compact_z, "diverse": diverse_z},
            )
    for axis in SECONDARY_AXES:
        compact_raw = float(compact["secondary_mean_pairwise_distance"][axis])
        reference_raw = float(reference["secondary_mean_pairwise_distance"][axis])
        diverse_raw = float(diverse["secondary_mean_pairwise_distance"][axis])
        _gate(
            gates,
            f"{prefix}:secondary_direction:{axis}",
            compact_raw + gate_tolerance < reference_raw
            and reference_raw + gate_tolerance < diverse_raw,
            {
                "compact": compact_raw,
                "reference": reference_raw,
                "diverse": diverse_raw,
            },
        )


def compute_selection(inputs: SelectionInputs) -> SelectionComputation:
    bundle = build_distance_bundle(inputs)
    primary_run = optimize_language_sets(inputs, bundle, frame_name="primary")
    sensitivity_policy = inputs.spec["sensitivity_policy"]
    excluded = str(sensitivity_policy["exclude_language"])
    if excluded not in inputs.candidate_languages:
        raise SelectionError(f"Sensitivity language is absent from K50: {excluded}")
    sensitivity_candidates = tuple(
        language for language in inputs.candidate_languages if language != excluded
    )
    sensitivity_run = optimize_language_sets(
        inputs,
        bundle,
        candidate_languages=sensitivity_candidates,
        frame_name="persian_excluded",
    )

    reference = _set_record(
        inputs,
        bundle,
        primary_run,
        name="reference",
        languages=inputs.reference_languages,
        optimization=None,
    )
    compact = _set_record(
        inputs,
        bundle,
        primary_run,
        name="compact",
        languages=primary_run.compact.languages,
        optimization=primary_run.compact,
    )
    diverse = _set_record(
        inputs,
        bundle,
        primary_run,
        name="diverse",
        languages=primary_run.diverse.languages,
        optimization=primary_run.diverse,
    )
    sensitivity_reference = _set_record(
        inputs,
        bundle,
        sensitivity_run,
        name="reference",
        languages=inputs.reference_languages,
        optimization=None,
    )
    sensitivity_compact = _set_record(
        inputs,
        bundle,
        sensitivity_run,
        name="compact",
        languages=sensitivity_run.compact.languages,
        optimization=sensitivity_run.compact,
    )
    sensitivity_diverse = _set_record(
        inputs,
        bundle,
        sensitivity_run,
        name="diverse",
        languages=sensitivity_run.diverse.languages,
        optimization=sensitivity_run.diverse,
    )

    gates: list[dict[str, Any]] = []
    gate_tolerance = float(inputs.spec["gate_policy"]["numerical_tolerance"])
    _directional_gates(
        gates,
        prefix="primary_frame",
        compact=compact,
        reference=reference,
        diverse=diverse,
        gate_tolerance=gate_tolerance,
        require_tertiles=True,
    )
    _directional_gates(
        gates,
        prefix="persian_excluded",
        compact=sensitivity_compact,
        reference=sensitivity_reference,
        diverse=sensitivity_diverse,
        gate_tolerance=gate_tolerance,
        require_tertiles=True,
    )
    for frame_name, records in (
        ("primary_frame", (reference, compact, diverse)),
        (
            "persian_excluded",
            (sensitivity_reference, sensitivity_compact, sensitivity_diverse),
        ),
    ):
        _gate(
            gates,
            f"{frame_name}:resource_feasibility",
            all(not record["resource_violations"] for record in records),
            {
                record["name"]: record["resource_violations"] for record in records
            },
        )
    _gate(
        gates,
        "distance_coverage",
        bundle.feature_audit["candidate_languages"] == 50
        and bundle.feature_audit["candidate_rows_with_any_nonfinite_value"] == 0
        and len(bundle.mapping_audit) == 50,
        bundle.feature_audit,
    )
    all_trace = list(primary_run.solver_trace) + list(sensitivity_run.solver_trace)
    _gate(
        gates,
        "zero_gap_optimality",
        all(item["status"] == 0 and item["mip_gap"] == 0.0 for item in all_trace),
        {
            "solve_count": len(all_trace),
            "maximum_mip_gap": max(float(item["mip_gap"]) for item in all_trace),
        },
    )
    status = "passed" if all(item["passed"] for item in gates) else "blocked"
    overlap = {
        "compact_vs_reference": _jaccard(compact["languages"], reference["languages"]),
        "diverse_vs_reference": _jaccard(diverse["languages"], reference["languages"]),
        "compact_vs_diverse": _jaccard(compact["languages"], diverse["languages"]),
    }
    sensitivity_overlap = {
        "compact_vs_primary_compact": _jaccard(
            sensitivity_compact["languages"], compact["languages"]
        ),
        "diverse_vs_primary_diverse": _jaccard(
            sensitivity_diverse["languages"], diverse["languages"]
        ),
    }
    scientific_core = {
        "spec_sha256": inputs.spec_sha256,
        "distance_matrix_sha256": bundle.matrix_sha256,
        "reference": reference,
        "primary_selection": {
            "candidate_languages": list(primary_run.candidate_languages),
            "feasible_ranges": primary_run.feasible_ranges,
            "compact": compact,
            "diverse": diverse,
            "overlap": overlap,
        },
        "persian_excluded_sensitivity": {
            "excluded_language": excluded,
            "candidate_languages": list(sensitivity_run.candidate_languages),
            "feasible_ranges": sensitivity_run.feasible_ranges,
            "reference": sensitivity_reference,
            "compact": sensitivity_compact,
            "diverse": sensitivity_diverse,
            "overlap_with_primary": sensitivity_overlap,
        },
        "gates": gates,
    }
    selection_identity = canonical_sha256(scientific_core)
    scientific_payload = {
        "status": status,
        "selection_identity_sha256": selection_identity,
        **scientific_core,
    }
    return SelectionComputation(
        inputs=inputs,
        distances=bundle,
        primary_run=primary_run,
        sensitivity_run=sensitivity_run,
        scientific_payload=scientific_payload,
    )


def _grouping_payload(
    computation: SelectionComputation,
    *,
    arm: str,
    manifest_path: Path,
) -> dict[str, Any]:
    if arm not in {"compact", "diverse"}:
        raise SelectionError(f"Cannot build grouping for arm {arm}")
    record = computation.scientific_payload["primary_selection"][arm]
    languages = list(record["languages"])
    identity = computation.scientific_payload["selection_identity_sha256"]
    try:
        manifest_reference = str(
            manifest_path.relative_to(computation.inputs.repo_root)
        )
    except ValueError:
        manifest_reference = str(manifest_path)
    return {
        "schema_version": 2,
        "language_set_id": f"multilingual_moe_ab_v2_K12_{arm}_v1",
        "language_set_sha256": language_set_sha256(languages),
        "0": {
            "group": f"k012_{arm}_v1",
            "languages": languages,
            "selection_policy": {
                "definition": (
                    "Exact resource-matched lexicographic compact K12 from ATLAS 50v0"
                    if arm == "compact"
                    else "Exact resource-matched lexicographic diverse K12 from ATLAS 50v0"
                ),
                "method_id": "atlas_k50_balanced_mpd_lexicographic_v1",
                "ordering": "frozen ATLAS 50v0 language order",
                "required_language": "eng_Latn",
                "selection_identity_sha256": identity,
                "selection_manifest": manifest_reference,
                "unresolved_mapping_policy": "fail validation; never substitute another language",
            },
        },
    }


def _report(computation: SelectionComputation) -> bytes:
    payload = computation.scientific_payload
    reference = payload["reference"]
    compact = payload["primary_selection"]["compact"]
    diverse = payload["primary_selection"]["diverse"]
    sensitivity = payload["persian_excluded_sensitivity"]
    lines = [
        "# ATLAS K12 language-composition selection v1",
        "",
        f"Status: **{payload['status']}**",
        "",
        "This receipt derives compact and diverse K12 arms from the exact ATLAS 50v0 frame. "
        "English is fixed, all 66 within-set pairs contribute to each score, and the arms are "
        "resource-matched to the existing ATLAS K12 mixture.",
        "Each normalized distance score maps the exact resource-feasible minimum to 0 and "
        "maximum to 1 for that axis; these values are not statistical z-scores.",
        "",
        "## Selected arms",
        "",
        "| Arm | Languages | Typology norm. | Genealogy norm. | Script norm. | English share | Effective K |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for record in (reference, compact, diverse):
        normalized = record["primary_normalized_mean_pairwise_distance"]
        resource = record["resource_statistics"]
        lines.append(
            "| "
            + str(record["name"])
            + " | "
            + ", ".join(record["languages"])
            + " | "
            + f"{normalized['typology']:.6f} | {normalized['genealogy']:.6f} | "
            + f"{normalized['script']:.6f} | {resource['english_probability']:.6f} | "
            + f"{resource['effective_language_count']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Primary gates",
            "",
        ]
    )
    for gate in payload["gates"]:
        lines.append(f"- {'PASS' if gate['passed'] else 'FAIL'} — `{gate['name']}`")
    lines.extend(
        [
            "",
            "## Natural overlap",
            "",
        ]
    )
    for name, overlap in payload["primary_selection"]["overlap"].items():
        lines.append(
            f"- `{name}`: intersection={overlap['intersection_count']}, "
            f"Jaccard={overlap['jaccard']:.6f}."
        )
    lines.extend(
        [
            "",
            "## Persian-excluded sensitivity",
            "",
            "- Compact: " + ", ".join(sensitivity["compact"]["languages"]),
            "- Diverse: " + ", ".join(sensitivity["diverse"]["languages"]),
            "- Compact Jaccard with primary: "
            + f"{sensitivity['overlap_with_primary']['compact_vs_primary_compact']['jaccard']:.6f}",
            "- Diverse Jaccard with primary: "
            + f"{sensitivity['overlap_with_primary']['diverse_vs_primary_diverse']['jaccard']:.6f}",
            "",
            "## Claim boundary",
            "",
            "These are operationally **compact** and **diverse** sets under the pinned typology, "
            "genealogy, script, FineWeb/FineWeb2 availability, official rehydration, and alpha-0.3 "
            "pipeline. They do not identify a pure causal effect of linguistic structure. Corpus "
            "quality, topics, tokenizer fertility, and document availability remain downstream "
            "mediators or confounders.",
            "",
            "Method references: [Ploeger et al.](https://aclanthology.org/2026.cl-1.7/), "
            "[Ng et al.](https://aclanthology.org/2026.eacl-srw.8/), "
            "[URIEL+](https://aclanthology.org/2025.coling-main.463/), and "
            "[DistaLs](https://aclanthology.org/2025.emnlp-demos.23/).",
            "",
        ]
    )
    return "\n".join(lines).encode("utf-8")


def _relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def _artifact_bytes(computation: SelectionComputation) -> dict[str, bytes]:
    return {
        "pairwise_distances.csv": render_pairwise_csv(computation.distances),
        "primary_solver_model.json": render_json(computation.primary_run.solver_model),
        "persian_excluded_solver_model.json": render_json(
            computation.sensitivity_run.solver_model
        ),
        "solver_trace.json": render_json(
            {
                "schema": "language_composition_solver_trace/v1",
                "primary": list(computation.primary_run.solver_trace),
                "persian_excluded": list(computation.sensitivity_run.solver_trace),
            }
        ),
        "selection_report.md": _report(computation),
    }


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _implementation_provenance(inputs: SelectionInputs) -> dict[str, Any]:
    package_dir = Path(__file__).resolve().parent
    source_paths = sorted(package_dir.glob("*.py"), key=lambda path: path.name)
    sources = {
        _relative_or_absolute(path, inputs.repo_root): sha256_file(path)
        for path in source_paths
    }
    return {
        "source_sha256": sources,
        "aggregate_sha256": canonical_sha256(sources),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
        },
    }


def _base_receipt(computation: SelectionComputation) -> dict[str, Any]:
    inputs = computation.inputs
    external = {
        name: {
            "filename": inputs.spec["external_artifacts"][name]["filename"],
            "sha256": digest,
            "source": inputs.spec["external_artifacts"][name].get("source"),
        }
        for name, digest in sorted(inputs.artifact_sha256.items())
    }
    trace = list(computation.primary_run.solver_trace) + list(
        computation.sensitivity_run.solver_trace
    )
    return {
        "schema": RECEIPT_SCHEMA,
        "study_id": inputs.spec["study_id"],
        **computation.scientific_payload,
        "inputs": {
            "selection_spec": {
                "path": _relative_or_absolute(inputs.spec_path, inputs.repo_root),
                "sha256": inputs.spec_sha256,
            },
            "repository_authorities": inputs.spec["repository_authorities"],
            "external_artifacts": external,
            "glottocode_mapping": computation.distances.mapping_audit,
            "implementation": _implementation_provenance(inputs),
            "typology_feature_audit": computation.distances.feature_audit,
        },
        "solver_certificate": {
            "interface": "scipy.optimize.milp",
            "backend": "HiGHS",
            "all_status_optimal": all(item["status"] == 0 for item in trace),
            "all_mip_gaps_zero": all(item["mip_gap"] == 0.0 for item in trace),
            "solve_count": len(trace),
            "primary_solve_count": len(computation.primary_run.solver_trace),
            "persian_excluded_solve_count": len(
                computation.sensitivity_run.solver_trace
            ),
        },
        "claim_boundary": inputs.spec["claim_boundary"],
    }


def select_and_write(
    inputs: SelectionInputs,
    *,
    output_dir: Path,
    grouping_dir: Path,
) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    grouping_dir = grouping_dir.resolve()
    manifest_path = output_dir / "selection_manifest.json"
    try:
        computation = compute_selection(inputs)
    except Exception as exc:
        if not isinstance(exc, (SelectionError, OSError, ValueError)):
            raise
        blocked = seal_receipt(
            {
                "schema": RECEIPT_SCHEMA,
                "study_id": inputs.spec.get("study_id", "unknown"),
                "status": "blocked",
                "selection_identity_sha256": None,
                "reason": str(exc),
                "inputs": {
                    "selection_spec": {
                        "path": _relative_or_absolute(inputs.spec_path, inputs.repo_root),
                        "sha256": inputs.spec_sha256,
                    }
                },
            }
        )
        write_json(manifest_path, blocked)
        raise SelectionError(str(exc)) from exc

    receipt = _base_receipt(computation)
    if computation.scientific_payload["status"] != "passed":
        receipt["reason"] = "One or more scientific gates failed"
        blocked = seal_receipt(receipt)
        write_json(manifest_path, blocked)
        return blocked

    artifact_content = _artifact_bytes(computation)
    for name, content in artifact_content.items():
        atomic_write(output_dir / name, content)
    compact_path = grouping_dir / "thesis_fw2_v2_k012_compact.json"
    diverse_path = grouping_dir / "thesis_fw2_v2_k012_diverse.json"
    grouping_payloads = {
        compact_path: _grouping_payload(
            computation, arm="compact", manifest_path=manifest_path
        ),
        diverse_path: _grouping_payload(
            computation, arm="diverse", manifest_path=manifest_path
        ),
    }
    for path, payload in grouping_payloads.items():
        atomic_write(path, render_json(payload))

    files: dict[str, dict[str, Any]] = {}
    for name, content in artifact_content.items():
        path = output_dir / name
        files[name] = {
            "path": _relative_or_absolute(path, inputs.repo_root),
            "sha256": _sha256_bytes(content),
        }
    for arm, path in (("compact_grouping", compact_path), ("diverse_grouping", diverse_path)):
        files[arm] = {
            "path": _relative_or_absolute(path, inputs.repo_root),
            "sha256": sha256_file(path),
        }
    receipt["files"] = files
    sealed = seal_receipt(receipt)
    write_json(manifest_path, sealed)
    return sealed


def write_technical_blocked_receipt(
    *,
    spec_path: Path,
    output_dir: Path,
    reason: str,
) -> dict[str, Any]:
    spec_hash = sha256_file(spec_path) if spec_path.is_file() else None
    payload = seal_receipt(
        {
            "schema": RECEIPT_SCHEMA,
            "study_id": "unknown",
            "status": "blocked",
            "selection_identity_sha256": None,
            "reason": reason,
            "inputs": {
                "selection_spec": {"path": str(spec_path), "sha256": spec_hash}
            },
        }
    )
    write_json(output_dir / "selection_manifest.json", payload)
    return payload


def _resolve_recorded_path(path: str, repo_root: Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else repo_root / candidate


def verify_selection(
    manifest_path: Path,
    inputs: SelectionInputs,
) -> dict[str, Any]:
    manifest = read_json(manifest_path)
    verify_receipt(manifest)
    if manifest.get("status") != "passed":
        raise SelectionError(f"Cannot verify a blocked selection: {manifest.get('reason')}")
    computation = compute_selection(inputs)
    regenerated = _base_receipt(computation)
    if regenerated["selection_identity_sha256"] != manifest.get(
        "selection_identity_sha256"
    ):
        raise SelectionError("Independent optimization changed the selection identity")
    for key in (
        "reference",
        "primary_selection",
        "persian_excluded_sensitivity",
        "gates",
        "inputs",
        "solver_certificate",
        "claim_boundary",
    ):
        if regenerated[key] != manifest.get(key):
            raise SelectionError(f"Independent replay mismatch in {key}")

    expected_content = _artifact_bytes(computation)
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise SelectionError("Passed manifest lacks a file ledger")
    for name, content in expected_content.items():
        record = files.get(name)
        if not isinstance(record, dict):
            raise SelectionError(f"File ledger lacks {name}")
        path = _resolve_recorded_path(str(record["path"]), inputs.repo_root)
        if not path.is_file() or path.read_bytes() != content:
            raise SelectionError(f"Regenerated content mismatch for {name}")
        if sha256_file(path) != record.get("sha256"):
            raise SelectionError(f"Recorded hash mismatch for {name}")

    grouping_expectations = {
        "compact_grouping": _grouping_payload(
            computation, arm="compact", manifest_path=manifest_path.resolve()
        ),
        "diverse_grouping": _grouping_payload(
            computation, arm="diverse", manifest_path=manifest_path.resolve()
        ),
    }
    for name, expected in grouping_expectations.items():
        record = files.get(name)
        if not isinstance(record, dict):
            raise SelectionError(f"File ledger lacks {name}")
        path = _resolve_recorded_path(str(record["path"]), inputs.repo_root)
        if read_json(path) != expected:
            raise SelectionError(f"Grouping replay mismatch for {name}")
        if sha256_file(path) != record.get("sha256"):
            raise SelectionError(f"Grouping hash mismatch for {name}")
    return {
        "status": "verified",
        "selection_identity_sha256": manifest["selection_identity_sha256"],
        "receipt_sha256": manifest["receipt_sha256"],
        "files_verified": len(files),
        "independent_resolve": True,
    }
