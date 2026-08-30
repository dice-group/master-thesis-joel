"""Deterministic, mechanism-led analysis of the validated Stage-1 A--D release.

The central release is immutable input.  This module writes a separate analysis
bundle whose tables make the important scientific boundaries explicit:

* actual consumed tokens and realized per-language exposure are authoritative;
* fixed-budget and exposure-matched contrasts are different estimands;
* exposure matching interpolates only inside observed support;
* training trajectories, not checkpoints or languages, are the independent
  experimental units;
* routing summaries are invariant to an arbitrary permutation of expert IDs;
* repetition analyses require an exact unique-token denominator; and
* logical readout compute is never summed as physical study compute.

All post-outcome A--D comparisons emitted here are exploratory unless a table
explicitly carries another evidence label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

from multilingual_megatron.experiments.thesis.stage1_scaling_fit import (
    MODEL_ORDER as SCALING_MODEL_ORDER,
    Stage1FitError,
    fit_candidate_ladder as fit_scaling_candidate_ladder,
)
from multilingual_megatron.experiments.thesis.stage1_thesis_fit import (
    build_release_dataset,
    prediction_frame,
)


from multilingual_megatron.experiments.thesis.stage1_analysis.constants import (
    DEFAULT_SEED,
    EXPERT_ORDER,
    LANGUAGE_COUNT_CONTRASTS,
    OFFICIAL_RELEASE_COUNTS,
    OFFICIAL_VALIDATION_LANGUAGE_ROWS,
    OUTCOME_EQUIVALENCE_TOLERANCE,
    PARAMETER_SENSITIVITY_MAX_NFEV,
    PARAMETER_SENSITIVITY_STARTS,
    PRIMARY_METRIC,
    SCHEMA_VERSION,
    TIER_ORDER,
)


from multilingual_megatron.experiments.thesis.stage1_analysis.common import (
    DeepAnalysisError,
    IMPLEMENTATION_DIGEST_ALGORITHM,
    _implementation_file_sha256,
    _implementation_sha256,
    _jsonable,
    _read_table,
    _sha256,
    _table_path,
)
from multilingual_megatron.experiments.thesis.stage1_analysis.data import (
    _analysis_rows,
    _common_language_sets,
    _outcome_basis_equivalence,
    _outcome_basis_equivalence_from_frame,
)
from multilingual_megatron.experiments.thesis.stage1_analysis.contrasts import (
    _conditional_stability,
    _dense_equivalent_capacity,
    _exposure_matched_expert_contrasts,
    _exposure_matched_language_count_contrasts,
    _fixed_budget_expert_contrasts,
    _fixed_budget_language_count_contrasts,
    _interpolate_observed,
    _k1_zero_shot,
    _language_effects,
)
from multilingual_megatron.experiments.thesis.stage1_analysis.routing import (
    _js_divergence,
    _routing_counts,
    _routing_language_associations,
    _routing_layer_metrics,
    _routing_tables,
    _routing_temporal_stability,
)
from multilingual_megatron.experiments.thesis.stage1_analysis.repetition import (
    _repetition_tables,
)
from multilingual_megatron.experiments.thesis.stage1_analysis.systems import (
    _pareto_flags,
    _systems_tables,
)
from multilingual_megatron.experiments.thesis.stage1_analysis.diagnostics import (
    _fit_diagnostics,
    _fit_residual_tables,
    _nested_model_comparison,
    _parameter_basis_sensitivity,
    _parameter_basis_table,
)
from multilingual_megatron.experiments.thesis.stage1_analysis.claims import (
    _analysis_support,
    _claim_ledger,
    _extension_priorities,
    _release_audit,
)
from multilingual_megatron.experiments.thesis.stage1_analysis.presentation import (
    _language_count_plot_summary,
    _plot_outputs,
    _write_table,
    validate_analysis_cache,
)


def run_deep_analysis(
    release_dir: Path | str,
    output_dir: Path | str,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Build the deterministic deep-analysis bundle and return its manifest."""

    import pandas as pd

    release_dir = Path(release_dir)
    output_dir = Path(output_dir)
    if not isinstance(seed, int):
        raise DeepAnalysisError("Seed must be an integer")
    # Reuse the thesis fit loader for its strict primary-metric, D_t, provenance,
    # model-parameter, and trajectory-balanced dataset checks.
    fit_dataset = build_release_dataset(release_dir)
    if len(fit_dataset.rows) != OFFICIAL_RELEASE_COUNTS["trained_language_rows"]:
        raise DeepAnalysisError("Thesis-fit dataset row count changed")
    rows = _analysis_rows(release_dir)
    outcome_basis_equivalence = _outcome_basis_equivalence(release_dir)
    common_sets = _common_language_sets(release_dir, rows)
    expert_fixed = _fixed_budget_expert_contrasts(rows)
    expert_matched = _exposure_matched_expert_contrasts(rows)
    k_fixed = _fixed_budget_language_count_contrasts(rows)
    k_matched = _exposure_matched_language_count_contrasts(rows)
    dense_equivalent = _dense_equivalent_capacity(rows)
    conditional_stability = _conditional_stability(
        expert_matched, k_matched
    )
    (
        routing_layers,
        routing_summary,
        routing_temporal_stability,
        routing_language_associations,
    ) = _routing_tables(release_dir, expert_matched)
    repetition_observations, repetition_slopes = _repetition_tables(rows)
    systems, physical = _systems_tables(release_dir)

    source_names = (
        "readouts",
        "validation_language",
        "data_exposure",
        "model_configs",
        "trajectories",
        "language_tier_membership",
        "languages",
        "routing_layers",
        "training_summary",
        "readout_compute_attribution",
        "unique_physical_study_compute",
    )
    source_hashes = {
        name: _sha256(_table_path(release_dir, name)) for name in source_names
    }
    parameter_basis_sensitivity, basis_fits = _parameter_basis_sensitivity(
        release_dir, fit_dataset, seed=seed
    )
    fit_diagnostics, fit_residuals, fit_calibration = _fit_residual_tables(
        release_dir, rows, source_hashes, fit_dataset
    )
    tables: dict[str, Any] = {
        "outcome_basis_equivalence": outcome_basis_equivalence,
        "common_language_sets": common_sets,
        "expert_fixed_budget": expert_fixed,
        "expert_exposure_matched": expert_matched,
        "language_count_fixed_budget": k_fixed,
        "language_count_exposure_matched": k_matched,
        "conditional_stability": conditional_stability,
        "parameter_basis_sensitivity": parameter_basis_sensitivity,
        "nested_model_comparison": _nested_model_comparison(basis_fits["full"]),
        "dense_equivalent_capacity": dense_equivalent,
        "language_effects": _language_effects(release_dir, expert_matched),
        "k1_zero_shot": _k1_zero_shot(release_dir),
        "routing_layers": routing_layers,
        "routing_summary": routing_summary,
        "routing_temporal_stability": routing_temporal_stability,
        "routing_language_associations": routing_language_associations,
        "repetition_observations": repetition_observations,
        "repetition_slopes": repetition_slopes,
        "systems_readouts": systems,
        "physical_compute": physical,
        "fit_diagnostics": fit_diagnostics,
        "fit_residuals": fit_residuals,
        "fit_calibration": fit_calibration,
        "claim_ledger": _claim_ledger(release_dir, source_hashes),
        "extension_priorities": _extension_priorities(),
        "analysis_support": _analysis_support(
            rows,
            expert_matched,
            k_matched,
            routing_temporal_stability,
        ),
    }
    tables["release_audit"] = _release_audit(
        rows, common_sets, routing_layers, physical
    )

    output_dir / "tables"
    figure_dir = output_dir / "figures"
    table_mapping: dict[str, str] = {}
    artifact_metadata: dict[str, Any] = {}
    for key, frame in tables.items():
        if not isinstance(frame, pd.DataFrame):
            raise DeepAnalysisError(f"Analysis table {key} is not a DataFrame")
        relative = Path("tables") / f"{key}.parquet"
        table_mapping[key] = str(relative)
        artifact_metadata[str(relative)] = _write_table(
            frame, output_dir / relative
        )
    figure_mapping = _plot_outputs(tables, figure_dir)
    for variants in figure_mapping.values():
        for relative in variants.values():
            path = output_dir / relative
            artifact_metadata[relative] = {
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
    receipt_candidates = {
        "exploratory_fit": release_dir.parent
        / "stage1_abcd_analysis_outputs"
        / "scaling_fit"
        / "exploratory_ad_thesis_fit.json",
        "exploratory_predictions": release_dir.parent
        / "stage1_abcd_analysis_outputs"
        / "scaling_fit"
        / "exploratory_ad_thesis_fit_predictions.parquet",
        "frozen_cd_score": release_dir.parent
        / "stage1_abcd_analysis_outputs"
        / "scaling_fit"
        / "frozen_cd_m1_score.json",
    }
    receipt_sha256 = {
        name: _sha256(path)
        for name, path in receipt_candidates.items()
        if path.is_file()
    }
    manifest = {
        "schema": SCHEMA_VERSION,
        "schema_version": SCHEMA_VERSION,
        "implementation_sha256": _implementation_sha256(),
        "implementation_digest_algorithm": IMPLEMENTATION_DIGEST_ALGORITHM,
        "implementation_files_sha256": _implementation_file_sha256(),
        "status": "exploratory_post_outcome_deep_analysis",
        "seed": seed,
        "release": release_dir.name,
        "independent_unit": "trajectory_id",
        "weighting_disclosure": (
            "Tables preserve trajectory IDs; checkpoints and languages are nested "
            "repeated measures, not independent replicates."
        ),
        "primary_metric": PRIMARY_METRIC,
        "safeguards": {
            "token_basis": "actual_tokens",
            "language_exposure_basis": "realized_self_exposure_tokens_D_t",
            "exposure_matching": "log_linear_interpolation_within_observed_support_only",
            "exposure_match_coverage": (
                "analysis_support_reports_eligible_matched_and_censored_rows; "
                "matched_estimates_must_be_read_with_these_denominators"
            ),
            "common_language_comparisons": "nested_observed_tier_membership",
            "routing": (
                "permutation_invariant_within_readout; temporal expert IDs aligned "
                "only within the same trajectory"
            ),
            "repetition": "exact_unique_token_denominators_only",
            "logical_compute": "nonadditive_readout_attribution",
            "physical_compute": "unique_physical_jobs_only",
            "energy": "gpu_board_energy_not_facility_energy",
            "replication": "one_configured_seed_per_cell",
            "outcome_basis_equivalence": (
                "raw_nll_minus_adjusted_loss_is_constant_within_metric_role_"
                "and_language_to_floating_precision"
            ),
            "parameter_basis_sensitivity": (
                "full_and_nonembedding_active_parameter_fits_use_identical_"
                "seed_and_structured_holdouts"
            ),
            "runtime_total_parameters": (
                "unavailable_0_of_16_model_configs;configured_design_totals_"
                "only;no_exact_runtime_total_exponent_claim"
            ),
            "conditional_stability": (
                "delete_one_ladder_observed_grid_sensitivity_not_seed_"
                "confidence_interval"
            ),
            "nested_model_comparison": (
                "moe_only_stage_explicitly_unsupported_and_not_fitted_without_"
                "changing_stage1_scaling_fit"
            ),
        },
        "source_sha256": source_hashes,
        "receipt_sha256": receipt_sha256,
        "tables": table_mapping,
        "figures": figure_mapping,
        "artifacts": artifact_metadata,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "analysis_manifest.json"
    manifest_path.write_text(
        json.dumps(_jsonable(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return _jsonable(manifest)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    manifest = run_deep_analysis(args.release, args.output, seed=args.seed)
    print(
        json.dumps(
            {
                "manifest": str(args.output / "analysis_manifest.json"),
                "tables": len(manifest["tables"]),
                "figures": len(manifest["figures"]),
                "seed": args.seed,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
