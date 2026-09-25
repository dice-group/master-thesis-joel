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
| Stage 1 observation release | `stage1_release/`; public command `stage1_ad_release_builder` and shared contracts `stage1_ad_release` |
| Stage 1 scaling-law fitting | `stage1_fit/`; start with its README and `paper_refit` command |
| Stage 1 benchmark execution | `stage1_benchmarking/`; `stage1_benchmark` provides the public interface |
| Corrected routing evaluation | `stage1_routing_repair/`; see `docs/stage1_routing_repair.md` |
| Stage 1 training and confirmations | `stage1_training/`: `ab_production`, `c_production`, `d_production`, `cd_launch`, `seed_confirmation`, `lr_confirmation`, `lr_confirmation_a` |
| Stage 2 benchmarks | `stage2_benchmarking/`: `preparation`, `campaign`, `calibration`, `extended`, `flores` |
| Stage 2 preparation and training | `stage2_training/`: `native_tokenization`, `deepseek_preflight`, `lr_calibration`, `lr_runtime`, `production` |
| Qwen production and accounting | `qwen3/`: `production`, `calibration_accounting`, `budget_accounting`, `budget_overhead`, `budget_production`, `budget_trajectory` |
| Language-composition experiment | `language_composition/` |
| Original A/B data and execution contracts | `ab_v2/` |
| K16-to-K12 corpus lineage | `k12_migration/` and its existing command interfaces |
| Post-fit interaction diagnostics | `result_analysis/scaling_law_fit/interaction_diagnostics.py`; old command delegates there |

`stage1_release/training.py` and `validation.py` parse training and validation
observations. `stage1_release/` assembles observations and provenance from training,
validation and accounting receipts. Its presentation code documents and exports
that release; it does not own the paper's statistical analysis. The existing
release CLI and shared contract imports are preserved.

## Remaining consolidation work

These files are retained because they implement distinct experiment contracts
or have maintained callers. Their names or dates alone do not justify deletion.

| Current files | Next owner / required review |
|---|---|
| `ab_v2_*`, `c_v1_*`, `d_v1_*` | Historical experiment contracts; distinguish reusable data/audit logic from completed recovery tools individually |
| Manifest generation, H100 selection and reservation preflight | Experiment setup tools; retain until their configuration and source-snapshot callers are migrated |
| `smoke_ab_v2_megatron_data`, migration commands | Retain: A/B provenance and language-composition preparation still use them |

Do not introduce a generic `utils`, `misc` or `legacy` package to hide these
ownership decisions. Historical prepared campaigns execute their recorded
source snapshots; changing live source paths does not authorize rewriting them.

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
