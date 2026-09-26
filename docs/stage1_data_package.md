# Stage 1 numerical data package

The collaborator package is `result_analysis/stage1_data_v1/` (about 39 MiB).
The largest parquet is about 11 MiB. It contains ordinary
Parquet files, a short README, and a checksum/schema manifest. Load files with
`pandas.read_parquet`; the original experiment directories are not required.

The paper grid comes from **stage1_abcd_jointmoe_x1_v1**. The older
`stage1_abcd_v1` has the same grid shape but different measured losses and must
not be substituted. The exporter checks all 26,300 trained-language observations
against the current paper fitting inputs and retains all 46,200 validation rows.

| Parquet | Contents |
|---|---|
| `main_grid` | Checkpoint/language validation NLL, summed NLL and token count, adjusted loss, exact exposure, parameters, seed, MFU, throughput, attributed GPU-hours |
| `training_steps` | Every recorded training LM loss, learning rate and consumed tokens; restart duplicates remain identifiable |
| `training_runs` | 464 physical jobs, measured MFU, speed, memory, GPU-hours and energy coverage |
| `seed_comparison` | Three B-size seeds, all 162 readouts; primary-seed reuse is marked |
| `language_composition` | All 31,752 validation rows for reference/compact/diverse arms, including untrained languages |
| `composition_normalization` | Old/new unigram normalization constants and identities |
| `large_model` | L26 validation observations and fitting covariates |
| `fit_predictions` | Saved predictions for final laws, baselines, coverage and expert ablations; select a campaign explicitly |
| `fit_parameters` | Saved RN13, RN14 and M6-ND shared/local coefficients; coordinate indices follow the model's equation implementation |
| `fit_status` | Recorded fit certification, completeness and population counts; unknown status must not be treated as certified |
| `fit_membership` | Original train/test readout and trajectory membership and scoring languages |
| `benchmarks` | H100 per-checkpoint, per-task, per-language scores and counts, with evaluation batch, padding, precision and provenance |
| `routing_counts` | Corrected real-token expert counts by layer/language, padding counts |
| `routing_losses` | Corresponding corrected validation loss observations |
| `learning_rate` | Measured B-size LR-candidate results on H100 and Noctua2 |
| `languages`, `language_membership`, `model_configs`, `hardware` | Language sets, inventory, architecture and hardware/MFU definitions |

There are no saved coverage contrasts, RMSE tables, allocation decisions,
figures, training logs, model checkpoints, or corpus text in the package.
Saved fitted coefficients and predictions are retained as fitting experiment
outputs, so they can be rescored without rerunning optimizers.

## H100 benchmark revision (2026-09-26)

`benchmarks.parquet` now uses revision `h100_20260926`: 1,148 evaluations,
82 checkpoints, 14 tasks and 143,828 language/variety rows. All old row identities,
sample counts, language mappings, training metadata and validation losses are
preserved. The other 18 Parquets keep their original checksums.

The review verified sealed collection/metric files and all 1,148 scientific input
bindings, hardware receipts, successful launch receipts and recorded scoring
diagnostics. All jobs used H100, BF16 and the fixed batch assigned to their
architecture; all 840 MoE jobs recorded zero dropped assignments. The complete
item reductions are supported by the sealed collector. The refresh did not
rescore models or reread all 131 GiB of individual scores.

These are suitable replacement observations for the paper's descriptive
comparisons. Batches vary by architecture, and 56 OOM recoveries use sequence
widths padded to a multiple of eight; the other 1,092 jobs use a multiple of one.
Native parity validates scoring within those execution settings. It does not
establish invariance across batches/padding, and a single-rank replica check is
not an independent repetition. The `evaluation_*` columns preserve this scope.
Deduplicate `evaluation_job_id` before adding `evaluation_launcher_gpu_hours`;
those hours cover successful jobs and exclude failed attempts.

The [comparison report](../outputs/benchmark_review/stage1_h100_paper_comparison_20260926/report.md)
finds 83/84 unique primary interaction signs retained. Taxi1500 B/seed-1234 changes
from +0.375375 to -0.525526 pp; its B-seed interactions are no longer uniformly
positive. FLORES attenuation rounds to 22–57%, and some close expert rankings
change. The paper's old conditional bootstrap intervals, answer-transition
figures and quoted values need their own H100 refresh before publication.
They are not outputs stored in this numerical package.

The pinned audit receipt and extraction script live in
`outputs/stage1_data_validation/h100_benchmark_refresh_20260926/`.
`manifest.json` records the revision, source hashes, prior benchmark hash,
observed audit counts and limitations. The configured source is an audited
observation Parquet; future full exports also use it.
The refresh verification matched all 84 primary interactions and 12 external-loss
attenuations to the H100 report, executed the downstream notebook with reads
restricted to this package, verified all 19 file hashes, and confirmed that the
other 18 Parquets are unchanged. Eight focused package/downstream tests passed.

## Load and analyse

```python
from pathlib import Path
import pandas as pd

data = Path("result_analysis/stage1_data_v1")  # Or the directory copied by a collaborator.
grid = pd.read_parquet(data / "main_grid.parquet")
trained = grid.query("metric_role == 'trained'")
```

All six topic notebooks under `result_analysis/` now load these parquets.
Change their `DATA` directory and analysis settings to run new comparisons.
The existing topic commands also accept `--data`:

```bash
conda run -n bridge-train env PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m result_analysis.capacity_response \
  --data result_analysis/stage1_data_v1 --output outputs/stage1_capacity_from_parquet
```

Substitute `scaling_law_fit`, `compute_allocation`, `language_preservation`,
`downstream_evaluations`, or `routing_analysis` for the topic. These commands
compute tables from the package; the notebooks also render editable plots.
The original `--inputs` path still serves historical paper-evidence replay.

## Interpretation and scope

Losses are nats/token; adjusted loss subtracts the language's unigram NLL.
Use actual `D_total` and `D_t`. The main-grid MFU is the measured checkpoint
branch-job mean as a percentage of the configured hardware peak. Attributed
readout GPU-hours include shared trunk prefixes and are non-additive. Physical
costs in `training_runs` count each job once.

Seed 1234 in `seed_comparison` reuses main-grid observations. Composition
reference rows are a separate evaluation of reused training trajectories,
with their own target/normalization identities. Languages and checkpoints are
nested observations, not independent seed replicates.

Benchmark granularity is per-language scores/counts, as requested. This supports
the main benchmark comparisons; new per-example answer-transition or bootstrap
analyses require item scores outside this compact package. Routing totals support point estimates; sequence-block counts for conditional
evaluation-bootstrap intervals remain in the full local package.
Training-step and physical-cost exports cover the main grid. Coefficients for
RN13/RN14/M6-ND and saved comparator predictions are included; new optimizer
runs still use the fitting implementation and protocol settings in the repo.

## Rebuild and validation

The original full local export and ZIP in `outputs/stage1_data_v1*` are historical
archives with the earlier benchmarks. To compact that archive and then apply the
reviewed H100 replacement (use a fresh output directory):

```bash
conda run -n bridge-train env PYTHONPATH=src:. \
  python -m result_analysis.study_setup.data_package \
  --compact-from outputs/stage1_data_v1 --output NEW_COMPACT_DIRECTORY
conda run -n bridge-train env PYTHONPATH=src:. \
  python -m result_analysis.study_setup.data_package \
  --config configs/result_analysis/stage1_data_package.json \
  --update-benchmarks NEW_COMPACT_DIRECTORY
```

This drops routing sequence-block counts and detailed step telemetry, retaining
all training LM-loss observations. The compact manifest contains table checksums
and the full manifest's hash instead of its large source-file listing. All six
main analysis APIs use the retained columns. Push the compact directory with the
analysis code; the full ZIP is an optional local archive and need not be pushed.

To rebuild the full export:

```bash
conda run -n bridge-train env PYTHONPATH=src:. \
  python -m result_analysis.study_setup.data_package \
  --config configs/result_analysis/stage1_data_package.json --output NEW_DIRECTORY
```

Source locations live in that profile. Exporting needs the original sources;
loading and analysing the completed package does not. The exporter checks keys,
exact loss/exposure parity, routing count conservation, Parquet round trips,
and upstream seals. It never overwrites an existing output directory.
The explicit `--update-benchmarks` command checks the reviewed baseline and all
package hashes before replacing the benchmark table, manifest and README.

The local check receipts are in `outputs/stage1_data_validation/`: executed
notebooks and numerical parity, including coefficient replay, routing point
estimates, complete composition membership, and all six APIs restricted to
reading the new parquet directory.
