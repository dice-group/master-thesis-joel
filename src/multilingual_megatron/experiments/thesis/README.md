# Thesis experiment ownership

This directory owns experiment configuration, execution and observation
collection. Statistical analysis and figures belong in `result_analysis/`.
Training, tokenization and evaluation implementations remain in their pipeline
stages. Follow `docs/engineering_contract.md` when adding code.

## Maintained owners

| Area | Owner / entry point |
|---|---|
| Larger-model production and evaluation | `stage1_l26_e32/`: `production`, `evaluation`, `evaluation_launch`, `parity` |
| Larger-model prediction analysis | `result_analysis/stage1_l26_e32/`: `prediction_comparison`, `diagnosis`, `evidence` |
| Exact language exposure | `stage1_release/exposure.py`; used by release assembly, composition checks and L26 evaluation |
| Validated release dataset | `result_analysis/study_setup/release_dataset.py`; observation loading without law fitting |
| Stage 1 observation release | `stage1_release/`; command `stage1_release.builder` and contracts `stage1_release.contracts` |
| Stage 1 scaling-law fitting | `stage1_fit/`; start with its README and `paper_refit` command |
| Stage 1 benchmark execution | `stage1_benchmarking/`; `stage1_benchmarking.api` provides the shared interface |
| Corrected routing evaluation | `stage1_routing_repair/`; see `docs/stage1_routing_repair.md` |
| Stage 1 training and confirmations | `stage1_training/`: `ab_production`, `c_production`, `d_production`, `cd_launch`, `seed_confirmation`, `lr_confirmation`, `lr_confirmation_a` |
| Stage 2 benchmarks | `stage2_benchmarking/`: `preparation`, `campaign`, `calibration`, `extended`, `flores` |
| Stage 2 preparation and training | `stage2_training/`: `native_tokenization`, `deepseek_preflight`, `lr_calibration`, `lr_runtime`, `production` |
| Qwen production and accounting | `qwen3/`: `production`, `calibration_accounting`, `budget_accounting`, `budget_overhead`, `budget_production`, `budget_trajectory` |
| Language-composition experiment | `language_composition/` |
| Original A/B data and execution contracts | `ab_v2/` |
| K16-to-K12 corpus lineage | `k12_migration/` with `workflow`, `corpus`, and `data_smoke` |
| Post-fit interaction diagnostics | `result_analysis/scaling_law_fit/interaction_diagnostics.py`; use the analysis module directly |

`stage1_release/training.py` and `validation.py` parse training and validation
observations. `stage1_release/` assembles observations and provenance from training,
validation and accounting receipts. Its presentation code documents and exports
that release; it does not own the paper's statistical analysis. The release CLI and shared contracts live in the same package.

## Package entry points

All current interfaces now live with their owning package:

| Previous root module | Current module |
|---|---|
| `ab_v2_spec` | `ab_v2.spec` |
| `ab_v2_workflow` | `ab_v2.workflow` |
| `k12_migration_workflow` | `k12_migration.workflow` |
| `migrate_ab_v2_k12_corpus` | `k12_migration.corpus` |
| `smoke_ab_v2_megatron_data` | `k12_migration.data_smoke` |
| `stage1_ad_release` | `stage1_release.contracts` |
| `stage1_ad_release_builder` | `stage1_release.builder` |
| `stage1_benchmark` | `stage1_benchmarking.api` |
| `stage1_jointmoe_benchmark` | `stage1_benchmarking.jointmoe` |
| `stage1_interaction_diagnostics` | `result_analysis.scaling_law_fit.interaction_diagnostics` |

Except for the analysis module, prefix these names with
`multilingual_megatron.experiments.thesis` for imports and `python -m`
commands. Current callers and new source inventories use these locations.
The root forwarding modules have been removed. This intentionally changes
the old import/CLI paths without changing scientific calculations.

Historical prepared campaigns execute their recorded source snapshots.
Historical contracts, configurations and hash-bound documents retain their
original paths and must be used with those snapshots, not the current checkout.
C and D adapters live in `stage1_training/c_v1/` and
`stage1_training/d_v1/`.

## Retired commands

`finalize_ab_v2_recovery` and `promote_ab_v2_recovery`, plus their dedicated
historical tests, were retired after checking tracked references. Their only
external references were the opt-in historical test list and archived research
notes. Canonical A/B audit and sealing logic remains in `ab_v2/`.

Their source is preserved at Git commit
`404aeaa3d5e94bb67d613b5ea9716027c6951375`. Recover a file to a separate directory
with `git show COMMIT:PATH`; historical corpus and result artifacts were not
deleted. The file-by-file inventory for this pass is under the ignored
`outputs/repository_cleanup/thesis_layout_20260925/` directory.

The release's H100 denominator document is now read from its byte-identical
Thesis Archive copy in the research vault. Its original SHA-256 and denominator
remain enforced; full release reconstruction therefore requires that archive.

## Grouped workflow commands

Use the owning package in module commands, for example:

```bash
python -m multilingual_megatron.experiments.thesis.stage2_training.production --help
python -m multilingual_megatron.experiments.thesis.stage2_benchmarking.extended --help
python -m multilingual_megatron.experiments.thesis.stage1_training.cd_launch --help
python -m multilingual_megatron.experiments.thesis.qwen3.production --help
```

Imports and maintained launch scripts use these canonical locations. Historical
signed Qwen contracts keep their original source paths and hashes: reproduce
those campaigns using their recorded source snapshots. Do not re-sign their
payloads merely to follow the new layout. Historical LR follow-ups likewise run
from their original snapshots; fresh calibration uses the grouped packages.
New production copies can refresh the grouped orchestration without modifying
the original calibration snapshot or its training kernels.

L26/E32 production, evaluation and parity commands now use
`multilingual_megatron.experiments.thesis.stage1_l26_e32.<module>`.
Prediction analysis commands use `result_analysis.stage1_l26_e32.<module>`;
see that package's README for the comparison-to-diagnosis replay order.

The C/D production protocol in `docs/stage1_cd_jointmoe_x1_production_protocol.md`
is hash-bound by the historical L26 production contract and retains its original
command spellings. For current code, use `stage1_training.c_production`,
`stage1_training.d_production` and `stage1_training.cd_launch` instead.
Historical contracts, manifests and source snapshots remain unchanged.

## Retired preliminary fitting workflows

The four root modules `stage1_scaling_fit`, `stage1_thesis_fit`,
`stage1_holdout_validation` and `stage1_scaling_readiness`, and the old
`result_analysis/scaling_law_fit/release_diagnostics.py`, are retired.
Their original implementations remain at commit
`1df49ad85a0f36cf03b0664c62ab044b54bb3a3b`.
The paper's maintained fitting implementation is `stage1_fit/`; observation
replay is `python -m multilingual_megatron.devtools.reproduce_paper`.

Exact blend exposure and validated release loading were extracted unchanged
numerically into the owners listed above. Dedicated tests of the retired
optimizers, simulation gates and old holdouts were removed; exposure checks
remain in the active scientific suite. The observed-release overview now uses
schema `stage1-ad-deep-analysis-v3` and omits the obsolete parameter-basis refits,
nested-model comparisons, the preliminary frozen-C/D fit claim, and old-fit
residual/calibration tables and plot.
Historical outputs and receipts were not edited. Reproducing those old reports
requires their original checkout; do not reinterpret them as current-law fits.

## A/B/C/D workflow retirement review

Retired the completed July A/B throughput and evaluation-microbatch tuning
launchers (`ab_v2_performance`, `ab_v2_validation_performance`) and the
manifest-specific C/K200 recovery launcher (`c_v1_recovery`), together with
their dedicated tests. Their implementations remain at commit
`b689a5950abbfe5db1c485413aeb9fb5822fc8d0`.

The retained owners are:

- `ab_v2/`, including `workflow` and `spec`: shared execution, provenance,
  corpus contracts and public worker/spec interfaces used by current variants.
- `stage1_training/c_v1/workflow.py`, `stage1_training/c_v1/spec.py`: C geometry and execution settings inherited by
  `stage1_training.c_production`.
- `stage1_training/c_v1/performance_report.py`: creates validated throughput reports consumed by
  C runtime planning; this is distinct from the retired one-off tuning jobs.
- `stage1_training/d_v1/` (`workflow`, `spec`, `readiness`): D execution settings and
  promotion-evidence validation, including dependencies of current production.

Performance receipts, calibration results, historical recovery records and
all configuration references to those artifacts remain unchanged. To rerun a
retired tuning/recovery campaign, use its recorded source snapshot or the
revision above; do not apply the old recovery tool to a new campaign.

## Retired setup utilities

`generate_thesis_scaling_manifest` generated the superseded K16 proposal grid;
`select_thesis_h100_local_configs` selected candidates for the completed early
H100 sweep; `reservation_preflight` was an unreferenced reservation diagnostic.
These tools and the selector's dedicated tests were retired. Their source is
preserved at commit `b689a5950abbfe5db1c485413aeb9fb5822fc8d0`.
June planning documents retain their historical references; they do not define
the submitted experiment. Current model/data configurations remain unchanged.

For current C/D commands use, for example:

```bash
python -m multilingual_megatron.experiments.thesis.stage1_training.c_v1.workflow --help
python -m multilingual_megatron.experiments.thesis.stage1_training.d_v1.readiness --help
```

Current JointMoE production still uses `stage1_training.c_production`,
`stage1_training.d_production` and `stage1_training.cd_launch`.
