#!/usr/bin/env python3
"""Orchestrate the sealed Stage 1 A--D analytical data release.

The release is intentionally split into:

* canonical typed Parquet tables under ``tables/``;
* exact acquisition receipts and immutable-source hashes under ``receipts/``;
* a human-oriented Excel view and README; and
* a manifest whose integrity hash covers the manifest payload and every
  generated release artifact except the manifest file itself.

The builder never edits source run artifacts.  It also keeps independent
training trajectories, repeated checkpoint readouts, and per-language
observations as separate statistical grains.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from multilingual_megatron.experiments.thesis.stage1_ad_execution_specs import (
    build_execution_spec_rows,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release import (
    EXPECTED_COUNTS,
    LADDER_COUNTS,
    PROVENANCE_CLASSES,
    RELEASE_NAME,
    SCHEMA,
    ReleaseBuildSpec,
    Stage1ReleaseError,
    _canonical_bytes,
    _json_cell,
    _load_json,
    _model_and_trajectory_rows,
    _primary_roots,
    _production_jobs,
    _require_analysis_stack,
    _sha256,
    _source_registry,
    _write_json,
    historical_release_build_spec,
    load_release_build_spec,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_builder_common import (
    _assign_qa_issue_ids,
    _canonical_qa_evidence_cell,
    _columnar_records,
    _json_safe,
    _run_text,
    _safe_version,
    _utc_now,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_builder_orchestration import (
    build_release,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_builder_outputs import (
    _assert_catalog_contracts,
    _fallback_catalog,
    _fallback_checklist,
    _fallback_readme,
    _file_inventory,
    _presentation_helpers,
    _snapshot_generation_code,
    _write_fallback_excel,
    _write_parquet_tables,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_builder_rows import (
    ANALYSIS_REGISTRY_PATHS,
    CD_LEDGER,
    CORPUS_MANIFEST,
    _analysis_registry,
    _compute_summary_rows,
    _dataset_rows,
    _flatten_slurm_report,
    _jointmoe_analysis_registry,
    _jointmoe_learning_rate_qa,
    _jointmoe_scope_disclosures,
    _release_summary_rows,
    _runtime_parameter_rows,
    _training_configuration_rows,
    _validation_scope_rows,
    _validity_and_qa_rows,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_compute import (
    build_physical_compute_category_summary,
    classify_compute_records,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_data import (
    build_data_exposure_rows,
    build_routing_rows,
    build_training_tables,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_provenance import (
    append_analysis_protocol_states,
    build_launch_provenance,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_relations import (
    validate_release_relations,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_training_enrichment import (
    build_readout_compute_attribution,
    enrich_model_configs,
    enrich_training_summaries,
    validate_production_graph,
)
from multilingual_megatron.experiments.thesis.stage1_ad_release_validation_qa import (
    build_language_dimensions,
    build_validation_cohorts,
    reconstruct_and_verify_aggregates,
    validate_duplicate_candidate_routing,
    validate_routing_rows,
    validate_validation_identities,
)
from multilingual_megatron.experiments.thesis.stage1_ad_slurm import (
    collect_slurm_accounting,
)
from multilingual_megatron.experiments.thesis.stage1_ad_validation import (
    build_direct_cd_ledger,
    build_stage1_ad_validation,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the sealed Stage 1 A-D analytical release."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root (default: current directory).",
    )
    parser.add_argument(
        "--build-spec",
        type=Path,
        help="Versioned source binding for a non-historical release.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="New release directory; existing paths are never overwritten.",
    )
    parser.add_argument(
        "--slurm-missing-policy",
        choices=("error", "flag"),
        default="flag",
        help="Fail or explicitly flag historical sacct gaps.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    build_spec_path = None
    if args.build_spec is not None:
        build_spec_path = (
            args.build_spec.resolve()
            if args.build_spec.is_absolute()
            else (repo_root / args.build_spec).resolve()
        )
        build_spec = load_release_build_spec(build_spec_path)
    else:
        build_spec = historical_release_build_spec()
    output_argument = args.output or Path("result_analysis") / build_spec.release_name
    output = (
        output_argument.resolve()
        if output_argument.is_absolute()
        else (repo_root / output_argument).resolve()
    )
    result = build_release(
        repo_root=repo_root,
        output_dir=output,
        slurm_missing_policy=args.slurm_missing_policy,
        build_spec=build_spec,
        build_spec_path=build_spec_path,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
