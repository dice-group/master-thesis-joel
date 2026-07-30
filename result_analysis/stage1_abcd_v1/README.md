# stage1_abcd_v1: central Stage 1 A--D analysis-ready data release

This versioned release centralizes the Stage 1 A-D multilingual pretraining ladder as analysis-ready data. It preserves execution-bound model/configuration detail, realized training and validation outcomes, exact data exposure, scheduler/compute accounting, telemetry, validity decisions, and artifact lineage. Analysis-ready does not mean confirmatory-complete: the frozen C/D M1 score and subsequent declared A-D refit remain separate protocol stages.

## Release identity

| Field | Value |
| --- | --- |
| Release | stage1_abcd_v1 |
| Schema | multilingual_megatron_stage1_abcd_release/v1 |
| Status | analysis_ready |
| Scientific analysis status | pending_frozen_cd_m1_score_then_locked_ad_refit |
| Created | 2026-07-30T01:18:44Z |
| Release manifest integrity SHA-256 | `0c8d3977d34d9c50c3562fd42c784a4435d7e5e0c8cf5556b923694879aff0e9` |
| Archived manifest file SHA-256 | `3f87fe7d3f9412edc9134b6e3fd18584abc7cd25d645808e51839ed398c709b5` |

## Construction and preservation

This release was derived once from immutable Stage 1 training, validation,
configuration, telemetry, and Slurm artifacts. The release tables, manifest,
and receipts are the maintained analytical record; the construction code is
not part of the active training pipeline. That one-off code and its tests are
retained under the ignored archive
`outputs/pipeline_runs/stage1_ad_poststudy_20260730/control/archived_release_construction/`
with a SHA-256 manifest and should be copied into the next PC2 backup
supplement.

The generated `data_dictionary.json` and `release_manifest.json` are retained
in the ignored `archived_result_records/` tree under their original paths. This
README provides the maintained human-readable schema overview; restore the
archived JSON only for full machine-level schema or release-integrity checks.

## Canonical data and convenience views

Typed Parquet tables and the hash-sealed manifest are the canonical source of truth. The Excel workbook is a derived convenience view for inspection and compact analyses. Every canonical table has an `ExcelCoverage` record with its Parquet path. A table that violates an Excel limit is omitted in full and reported; it is never silently row- or column-truncated. Never infer that an omitted workbook sheet is absent from the release.

Minimal Python loading pattern:

```python
from pathlib import Path
import pandas as pd

release = Path("result_analysis/stage1_abcd_v1")
readouts = pd.read_parquet(release / "tables/readouts.parquet")
validation = pd.read_parquet(release / "tables/validation_language.parquet")
```

## Study design and unit of analysis

The independent statistical unit is `trajectory_id`: 64 full training trajectories in the A-D design. Each design cell has one configured seed. Schedule-aware checkpoints within a trajectory and languages within a checkpoint are nested repeated measurements. They must not be treated as independent seed replicates or used to make seed-general claims.

Training uses explicit trunk/branch topology where a shared fixed-learning-rate trunk can feed multiple cooldown branches. `readout_compute_attribution` assigns a logical trunk prefix plus branch cost to each readout and is deliberately non-additive. Use `unique_physical_job_compute`, `unique_physical_study_compute`, and `physical_compute_categories` for additive physical totals; shared trunks and attempts are counted once. Actual optimizer-step-aligned consumed tokens, rather than nominal targets, are authoritative for training-horizon comparisons.

## Release contents

| Table/count | Rows or value |
| --- | ---: |
| `analysis_registry` | 14 |
| `compute_summary` | 464 |
| `corpus_languages` | 200 |
| `data_exposure` | 26300 |
| `dataset_release` | 1 |
| `execution_inputs` | 189 |
| `gpu_samples` | 1210182 |
| `hardware_contract` | 1 |
| `job_attempts` | 1151 |
| `language_metadata_sources` | 5 |
| `language_tier_membership` | 263 |
| `languages` | 200 |
| `launch_provenance` | 3 |
| `model_configs` | 16 |
| `physical_compute_categories` | 8 |
| `production_artifact_verifications` | 928 |
| `qa_issues` | 37762 |
| `readout_compute_attribution` | 400 |
| `readout_training_bindings` | 400 |
| `readouts` | 400 |
| `release_summary` | 5 |
| `routing_layers` | 504504 |
| `runtime_parameters` | 1855 |
| `slurm_allocations` | 1151 |
| `source_roots` | 11 |
| `studies` | 4 |
| `training_artifacts` | 1856 |
| `training_configs` | 464 |
| `training_jobs` | 464 |
| `training_metrics` | 1413722 |
| `training_segments` | 928 |
| `training_summary` | 464 |
| `trajectories` | 64 |
| `unique_physical_job_compute` | 464 |
| `unique_physical_study_compute` | 1 |
| `validation_aggregates` | 2800 |
| `validation_artifacts` | 48320 |
| `validation_candidates` | 435 |
| `validation_cohorts` | 17 |
| `validation_language` | 46200 |
| `validation_provenance` | 47800 |
| `validation_scope` | 16 |
| `validity_events` | 35 |

## Table catalog

| Table | Grain | Purpose | Excel default |
| --- | --- | --- | --- |
| `release_summary` | one row per reporting scope (A, B, C, D, or ALL) | Compact per-ladder and all-release counts, compute, and energy coverage. | yes |
| `studies` | one row per frozen ladder protocol | Protocol/specification identity and fixed training-policy fields. | yes |
| `source_roots` | one row per primary or recovery run root | Enumerates the source boundary and role of each admitted run root. | yes |
| `model_configs` | one row per ladder-by-expert-count model configuration | Resolved dense/MoE architecture, parameter, routing, and recipe fields. | yes |
| `trajectories` | one row per ladder-by-expert-by-language trajectory | The independent configured training trajectory and its seed identity. | yes |
| `readouts` | one row per admitted schedule-aware checkpoint readout | Central A--D outcome index joining trajectory, checkpoint, and evaluation. | yes |
| `validation_aggregates` | one row per readout-by-aggregate definition | Macro/micro and trained/zero-shot validation summaries. | yes |
| `validation_language` | one row per readout-by-validation-language | Raw per-language NLL and language role for hierarchical analysis. | yes |
| `validation_scope` | one row per ladder-by-language-tier validation coverage cell | Explicit trained and zero-shot language coverage matrix for every A-D ladder and K tier. | yes |
| `validation_candidates` | one row per candidate evaluation artifact | Candidate selection, duplicate handling, and validity verdicts. | yes |
| `validation_artifacts` | one row per validation artifact file | File-level validation inventory with hashes and selected status. | Parquet only |
| `validation_provenance` | one row per validation subject-to-object provenance edge | Machine-readable lineage graph for readouts and validation artifacts. | Parquet only |
| `training_jobs` | one row per logical production training job | Training topology, trunk/branch role, targets, outcomes, and manifests. | yes |
| `training_segments` | one row per logical job segment/log | Segment boundaries, batch settings, source logs, and hashes. | yes |
| `training_metrics` | one row per parsed Megatron training-log observation | Fine-grained loss, throughput, timing, parameter, and MFU observations. | Parquet only |
| `training_summary` | one row per logical production training job | Robust training and telemetry summaries with completeness indicators. | yes |
| `gpu_samples` | one row per timestamp-by-GPU telemetry sample | GPU utilization, memory, temperature, power, and board-energy inputs. | Parquet only |
| `training_artifacts` | one row per training log, telemetry file, or training manifest | Hash inventory for the raw inputs admitted to training tables. | Parquet only |
| `data_exposure` | one row per readout-by-trained-language | Exact realized token exposure and reuse relative to source inventory. | yes |
| `routing_layers` | one row per readout-by-language-by-MoE-layer routing record | Expert token allocation and routing imbalance diagnostics. | Parquet only |
| `job_attempts` | one row per discovered logical Slurm submission attempt | Attempt lineage joining run artifacts to scheduler accounting records. | yes |
| `slurm_allocations` | one row per normalized Slurm job/array-task/step accounting record | Observed allocation, elapsed time, state, node, GPU, and TRES accounting. | yes |
| `compute_summary` | one row per declared compute aggregation unit | Deduplicated GPU-hours, wall time, hardware, utilization, and energy boundary. | yes |
| `validity_events` | one row per validity decision or exclusion event | Predeclared technical-validity decisions and their evidence. | yes |
| `qa_issues` | one row per release-quality issue | Failed or warning-level schema, lineage, count, and accounting checks. | yes |
| `analysis_registry` | one row per frozen or exploratory analysis artifact | Registers notebooks, fit receipts, simulations, and protocol decisions. | yes |
| `training_configs` | one row per logical production training job | Full resolved recipe, batch, schedule, data, and artifact configuration snapshot. | yes |
| `runtime_parameters` | one row per unique job-segment parameter-scope/rank observation | Deduplicated runtime parameter-count observations parsed from training logs. | yes |
| `production_artifact_verifications` | one row per production training job, artifact type, and path | Independent SHA-256 verification of every execution-bound training manifest and resolved configuration. | Parquet only |
| `readout_training_bindings` | one row per admitted schedule-aware checkpoint readout | Fail-closed binding from each validation readout to its production training job and checkpoint iteration. | Parquet only |
| `dataset_release` | one row per frozen corpus release | Corpus release contract, readiness, manifest identity, and selection inputs. | yes |
| `corpus_languages` | one row per corpus-release-by-language inventory record | Per-language train/validation selection, uniqueness, coverage, paths, and hashes. | yes |
| `launch_provenance` | one row per production execution family (AB, C, or D) | Execution-bound launch manifest, code revision, runtime profile, and sealed-corpus identity. | yes |
| `execution_inputs` | one row per execution-by-declared fixed input | Launch-declared input identity and current preservation/hash verification. | yes |
| `hardware_contract` | one row per frozen hardware-efficiency denominator contract | Hardware identity, configured peak denominator, MFU formula, and source seal. | yes |
| `languages` | one row per canonical production language | Production language/script identity, corpus inventory, and explicitly sourced family/resource metadata. | yes |
| `language_tier_membership` | one row per ordered language-tier membership | Canonical K1/K12/K50/K200 membership, rank, source, and membership seal. | yes |
| `language_metadata_sources` | one row per language-dimension source artifact | Hash-sealed registry of production tier and legacy metadata sources. | yes |
| `validation_cohorts` | one row per distinct aggregate-kind/cohort/membership definition | Deduplicated validation cohort membership, membership hash, and readout coverage. | yes |
| `readout_compute_attribution` | one row per schedule-aware checkpoint readout | Logical readout cost attribution combining its parent-trunk prefix and branch work. | yes |
| `unique_physical_job_compute` | one row per unique physical production training job | Deduplicated job-level productive, allocated, and board-energy accounting. | yes |
| `unique_physical_study_compute` | one row per deduplicated Stage 1 A-D physical training scope | Study-level physical training totals, coverage, and explicit non-additivity guard for logical attribution. | yes |
| `physical_compute_categories` | one row per mutually exclusive workload category plus all-records total | Deduplicated scheduler compute split by core training, selected or recovery evaluation, data, control, systems, and other work. | yes |

The machine-readable data dictionary additionally records keys, observed columns/dtypes, row counts, and caveats.

## Provenance and evidence classes

| Class | Meaning |
| --- | --- |
| `observed` | Read directly from an immutable run, evaluation, scheduler, or telemetry artifact. |
| `configured` | Declared by a frozen study specification, resolved recipe, or launch manifest. |
| `planned` | A pre-run target, budget, or forecast; never evidence that work was executed. |
| `derived` | Recomputed from observed/configured values by release code; the source columns and method must remain traceable. |

## Required disclosures and analysis consequences

| Topic | Disclosure | Consequence |
| --- | --- | --- |
| One configured seed per design cell/trajectory | The independent unit is one full training trajectory: 64 trajectories in the A-D design, with one configured model/data seed per cell. Checkpoint readouts and per-language rows are repeated measures, not independent seed replicates. | Cluster inference at trajectory_id. Avoid seed-general claims; use descriptive, paired, or hierarchical analyses that retain trajectory identity. |
| Analysis-ready does not mean confirmatory-complete | The central tables are prepared for analysis, but the frozen C/D M1 score receipt and the subsequently declared A-D refit remain separate protocol stages. | Descriptive analysis may proceed. Do not claim confirmatory completion or interpret an A-D refit before the frozen C/D score is sealed. |
| Actual token horizons are authoritative | Optimizer-step-aligned actual consumed tokens can differ slightly from nominal targets. | Use actual_tokens/actual_end_tokens for fits and plots; retain nominal targets only as configured design labels. |
| WSD trunk/branch reuse | A fixed-learning-rate trunk can be shared by multiple schedule-aware cooldown branches. | Use readout_compute_attribution only for logical per-readout cost. Use unique_physical_job_compute, unique_physical_study_compute, and physical_compute_categories for additive physical totals. |
| Exact per-language exposure | Realized mixture exposure comes from exact blend replay and may not equal the legacy nominal D/K proxy. | Use data_exposure for language-level reuse and effective-epoch analyses. |
| Nested repeated measurements | Languages are nested in readouts and checkpoint readouts are nested in trajectories. | Do not treat all language/checkpoint rows as IID observations. |
| GPU-board energy boundary | Integrated nvidia-smi power telemetry estimates GPU-board energy, not total system or facility energy. | Label it board energy and do not add PUE/carbon claims without separate system-boundary data. |
| Recovery copies are not replicates | Primary, recovery, and offload evaluation artifacts can represent the same checkpoint/readout. | Use the selected canonical candidate and retain all alternatives only for provenance and validity auditing. |
| Observed/configured/planned/derived are distinct | Runtime observations, frozen settings, forecasts, and recomputed values have different evidentiary status. | Preserve provenance_class and avoid presenting planned/configured values as observed results. |
| Parquet is canonical | The Excel workbook is a convenience view. High-cardinality tables may be intentionally omitted from it. | Use the Parquet tables for complete analysis and consult ExcelCoverage for every workbook omission. |
| Zero-shot validation is available only for K1 | Every K1 readout evaluates all 200 languages: one trained and 199 zero-shot. K12, K50, and K200 readouts evaluate only their 12, 50, or 200 trained languages and contain no zero-shot rows. | Use validation_scope before comparing tiers. Cross-tier zero-shot comparisons are unavailable; only K1 supports a trained-versus-zero-shot contrast. |
| Some historical checkpoint directories are absent now | 144 of 400 readout checkpoint directories are not present in the current build-host filesystem ({'A': 64, 'B': 80}). Their selected evaluation reports, manifests, sufficient statistics, and hashes remain preserved in the release. | Existing outcomes remain analyzable, but checkpoint-level re-evaluation or new benchmarks for those readouts require checkpoint restoration or retraining. Current presence is not used as evidence that execution was valid. |
| Confirmatory sequence is pending | The A/B-frozen fit is observed; the untouched C/D M1 score has not yet been sealed, and the declared A-D refit remains locked until that score exists. | Treat current A-D summaries as descriptive; do not label this release confirmatory-complete. |
| Physical and attributed compute are distinct | Per-readout attribution includes the relevant shared trunk prefix, whereas physical totals count each training job and Slurm allocation once. | Never sum logical per-readout attribution to estimate total physical study compute. |
| Legacy language metadata is partial | Family, name, and resource metadata are joined only through a unique ISO-639-3 prefix; production scripts remain authoritative and unmatched values stay null. | Use the explicit join method and stale-script flag in language group analyses; do not impute the 20 unmatched languages. |

## Compute and environmental accounting

`hardware_contract` freezes the MFU denominator. Scheduler allocations, application log throughput/MFU, and GPU telemetry answer different questions and remain separate. `physical_compute_categories` reports deduplicated workload scope; logical readout attribution is not a physical total and must never be summed across readouts. Allocated GPU-hours do not imply utilization. Integrated GPU power telemetry is GPU-board energy only and excludes hosts, network, storage, cooling, and PUE.

## Validity, exclusions, and analysis status

Technical-validity decisions must be traceable to evidence and must not exclude a result merely because its loss is poor. Primary/recovery/offload copies of the same checkpoint are candidate artifacts, not replicates. This release is analysis-ready, not confirmatory-complete. The frozen C/D M1 score receipt must be sealed before the subsequently declared A-D refit. Observed/configured/planned and confirmatory/exploratory states must remain separate in `analysis_registry`; artifact build completeness is not scientific confirmatory completion.

The incomplete D/K200 long-horizon extension produced no admitted long-horizon validation result and is excluded from the Stage 1 scientific results. Its state is retained only as exploratory, resumable provenance; any continuation must use a new versioned manifest and predeclared extension protocol.

## NeurIPS-style artifact checklist

| Topic | Release support | Remaining action |
| --- | --- | --- |
| Claims and limitations | documented_with_limitations | Align each manuscript claim with a released outcome and carry the material limitations into the paper. |
| Analysis and confirmatory status | analysis_ready_not_confirmatory_complete | Use the release for descriptive analysis without claiming confirmatory completion; seal the C/D score before the A-D refit. |
| Assumptions and scope | documented | State analysis estimands and independence assumptions. |
| Theoretical claims and proofs | not_applicable_to_empirical_release | Reassess at manuscript freeze. |
| Experimental reproducibility | documented | Publish accessible instructions and verify all referenced paths are portable or accompanied by retrieval guidance. |
| Data and code access | release_artifacts_prepared | Provide the anonymized or public archive URL, license, and artifact-access instructions in the submission. |
| Training and evaluation details | documented | Cite the exact release version in the manuscript. |
| Statistical variation and uncertainty | documented_with_limitation | Do not use language/checkpoint row counts as a substitute for independent seed replication; report the hierarchical design. |
| Compute resources and efficiency | documented | Report hardware, count, wall time/GPU-hours, and utilization boundary; never sum logical readout attribution as physical cost, and disclose that GPU-board energy is not facility energy. |
| Dataset documentation and provenance | documented | Include corpus motivation, composition, licensing, filtering, deduplication, contamination, and access considerations. |
| Human subjects or crowdsourcing | not_assessed_by_release | Authors must determine whether consent, compensation, IRB, or personally identifiable information requirements apply. |
| Broader impacts, safeguards, and licenses | not_assessed_by_release | Document intended use, limitations, multilingual risks, licenses, and foreseeable misuse in the paper. |
| Convenience-view completeness | documented | Consult ExcelCoverage and its canonical_parquet_path before workbook-only analysis; use Parquet for complete analysis. |

This table is evidence support for the authors. It does not replace the paper-level checklist or ethics/licensing review.

## Excel coverage

Coverage basis: generated workbook coverage report.
| Canonical table | Canonical Parquet path | Workbook status | Reason |
| --- | --- | --- | --- |
| `model_configs` | `tables/model_configs.parquet` | omitted_excel_cell_limit | 24 cells exceed Excel's 32767-character cell limit |
| `validation_artifacts` | `tables/validation_artifacts.parquet` | canonical_parquet_only | not selected for the compact convenience workbook |
| `validation_provenance` | `tables/validation_provenance.parquet` | canonical_parquet_only | not selected for the compact convenience workbook |
| `training_metrics` | `tables/training_metrics.parquet` | canonical_parquet_only | not selected for the compact convenience workbook |
| `gpu_samples` | `tables/gpu_samples.parquet` | canonical_parquet_only | not selected for the compact convenience workbook |
| `training_artifacts` | `tables/training_artifacts.parquet` | canonical_parquet_only | not selected for the compact convenience workbook |
| `routing_layers` | `tables/routing_layers.parquet` | canonical_parquet_only | not selected for the compact convenience workbook |
| `production_artifact_verifications` | `tables/production_artifact_verifications.parquet` | canonical_parquet_only | not selected for the compact convenience workbook |
| `readout_training_bindings` | `tables/readout_training_bindings.parquet` | canonical_parquet_only | not selected for the compact convenience workbook |

## Path portability and generation code

Canonical release paths are relative to this release directory. Absolute HPC paths retained in provenance fields identify the build-host source artifacts; they are evidence locators, not portable runtime dependencies. Remap them with `source_roots` and verify the recorded hashes. The exact release-builder, extractor, notebook-builder, and focused test sources used for this build are copied under `code/` and sealed in the manifest's generation-code inventory.

## Integrity and citation

Verify the release manifest and file SHA-256 hashes before analysis. Cite the exact release name/schema and checksum; do not cite a mutable working directory as though it were sealed.
