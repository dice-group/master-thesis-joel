# Stage 1 numerical data package

The Stage 1 data package is `data/stage1_data_v1/` (about 46 MiB).
The largest parquet is about 17 MiB. It contains ordinary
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
| `seed_comparison` | Three seeds at 190M (B, 162 readouts) and at 349M and 590M (C, D: E 1/32 x K 12/200, 0.5B-16B tokens, 96 new readouts); primary-seed reuse is marked |
| `language_composition` | All 31,752 validation rows for reference/compact/diverse arms, including untrained languages |
| `composition_normalization` | Old/new unigram normalization constants and identities |
| `large_model` | L26 validation observations and fitting covariates |
| `fit_predictions` | Predictions for all 30 adopted laws, optimizer controls and retained historical campaigns; select one revision/campaign/arm |
| `fit_parameters` | Every refitted shared/native-language coordinate and local coefficient, with bounds and normalization/donor context; historical coefficients retain their original scope |
| `fit_status` | Certification, completeness, population counts, optimizer/audit identities and numerical protocol; unknown historical status is not certification |
| `fit_membership` | Exact train/test readout and trajectory membership and scoring languages for all eight refit folds, plus historical primary memberships |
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
preserved. That benchmark update left the other 18 Parquets unchanged; the
subsequent fitting update below changes four of them.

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

The comparison report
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

## Adopted fitting revision (2026-09-26)

Commit `0b8a50c` adopted the full-paper L-BFGS-B refit. The package now includes
revision `lbfgsb_20260926`, bound to
`outputs/paper_refit/full_lbfgsb_20260926/paper_release_seal.json`.
The final adoption seal and its review gates authorize these values; the
earlier numerical report alone still says that paper adoption is pending.

Only `fit_predictions`, `fit_parameters`, `fit_status` and `fit_membership`
change. All 15 measured-data Parquets, including the H100 benchmarks, retain
their previous checksums. The new records contain 656,224 predictions and all
160 certified law/fold/optimizer cells: 144 adopted `lbfgsb_box` cells across
30 laws and 16 RN14 controls in `slsqp_box`/`slsqp_positive`. The eight folds
include the three primary holdouts, all-grid fit and four inner checks.

Previous rows remain exactly preserved with `fit_revision == 'historical'`
and `arm == 'historical'`. Historical campaigns retain their identities; this
does not repeat historical law selection or relabel its optimizer. Keeping
that history and the new coefficients/predictions adds about 6.7 MiB.

The scaling-law API, CLI and notebook default to the adopted revision and
arm recorded in `manifest.json`. They reproduce the eight main-paper laws
and expose all 30 models. Explicit selectors allow control and historical
comparisons without pooling their predictions:

```python
from analysis.scaling_law_fit import analysis
predictions = analysis.load_predictions(data)
controls = analysis.load_predictions(data, arm="slsqp_box")
historical = analysis.load_predictions(data, revision="historical", campaign="final_law")
parameters = pd.read_parquet(data / "fit_parameters.parquet")
record = analysis.parameter_record(parameters, "RN14-stored-reuse", "all_grid",
                                  revision="lbfgsb_20260926")
grid, endpoint, inventories, metadata = analysis.load_fit_inputs(data)
```

Coefficients retain full precision. Shared/local and native per-language
parameters have separate `scope` values. Native records include model specs,
donor languages, training minima, unigram offsets and Huber thresholds;
`fit_status` retains fold calibration, regularization and optimizer settings.
`optimizer` describes coefficient fitting; `audit_optimizer` describes the
independent check, including recorded recovery. These are sufficient for
prediction replay with the repository's equation implementations. New
optimizer experiments still require the fitting code and an explicit protocol.
`load_fit_inputs` uses the exact fitting family/script taxonomy in `large_model`,
normalizing missing families to `None`; the general corpus catalogue in
`languages` has older, incomplete family labels and must not replace it.

Verification is recorded under `outputs/stage1_data_validation/refit_20260926/`.
All 656,224 predictions and 160 coefficient sets match their sealed sources;
all historical rows remain exact. All 256 scoring cases reproduce from the
Parquets, including native laws, with zero coefficient-replay prediction error
and maximum rescoring error below `3e-16`. All six package APIs and all three
scaling-law notebook code cells ran with Parquet reads restricted to the
package. Sixteen focused tests passed; repeating the update left every package
file byte-identical. No derived RMSE tables, allocation decisions or plots are
added to the numerical package.

## Load and analyse

```python
from pathlib import Path
import pandas as pd

data = Path("data/stage1_data_v1")
grid = pd.read_parquet(data / "main_grid.parquet")
trained = grid.query("metric_role == 'trained'")
```

All six topic notebooks under `analysis/` now load these parquets.
Change their `DATA` directory and analysis settings to run new comparisons.
The existing topic commands also accept `--data`:

```bash
conda run -n bridge-train env PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m analysis.capacity_response \
  --data data/stage1_data_v1 --output outputs/stage1_capacity_from_parquet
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
Training-step and physical-cost exports cover the main grid. Coefficients and
saved predictions cover all 30 adopted laws and their optimizer controls;
historical fit coverage is preserved as recorded.

## Rebuild and validation

The original full local export and ZIP in `outputs/stage1_data_v1*` are historical
archives with the earlier benchmarks and fits. To compact that archive and
apply both reviewed updates (use a fresh output directory):

```bash
conda run -n bridge-train env PYTHONPATH=src:. \
  python -m analysis.study_setup.data_package \
  --compact-from outputs/stage1_data_v1 --output NEW_COMPACT_DIRECTORY
conda run -n bridge-train env PYTHONPATH=src:. \
  python -m analysis.study_setup.data_package \
  --config configs/analysis/stage1_data_package.json \
  --update-benchmarks NEW_COMPACT_DIRECTORY
conda run -n bridge-train env PYTHONPATH=src:. \
  python -m analysis.study_setup.data_package \
  --config configs/analysis/stage1_data_package.json \
  --update-fits NEW_COMPACT_DIRECTORY
conda run -n bridge-train env PYTHONPATH=src:. \
  python -m analysis.study_setup.data_package \
  --config configs/analysis/stage1_data_package.json \
  --update-seeds NEW_COMPACT_DIRECTORY
```

This drops routing sequence-block counts and detailed step telemetry, retaining
all training LM-loss observations. The compact manifest contains table checksums
and the full manifest's hash instead of its large source-file listing. All six
main analysis APIs use the retained columns. Push the compact directory with the
analysis code; the full ZIP is an optional local archive and need not be pushed.

To rebuild the full export:

```bash
conda run -n bridge-train env PYTHONPATH=src:. \
  python -m analysis.study_setup.data_package \
  --config configs/analysis/stage1_data_package.json --output NEW_DIRECTORY
```

Source locations live in that profile. Exporting needs the original sources;
loading and analysing the completed package does not. The exporter checks keys,
exact loss/exposure parity, routing count conservation, Parquet round trips,
and upstream seals. It never overwrites an existing output directory.
The explicit `--update-benchmarks` command checks the reviewed baseline and all
package hashes before replacing the benchmark table, manifest and README.
`--update-fits` likewise verifies the pinned adoption seal, source hashes,
certification, scoring populations and measured grid/endpoint parity before
replacing the four fitting tables, manifest and README. `--update-seeds` appends
the 349M and 590M seed runs to `seed_comparison`; it verifies all package hashes,
the recorded model and data seeds, complete evaluations and exact per-language
token exposures, and keeps every existing row unchanged. All three commands can
be repeated safely. Full exports use the pinned updates and the larger seed runs
automatically.

The local check receipts are in `outputs/stage1_data_validation/`: executed
notebooks and numerical parity, including coefficient replay, routing point
estimates, complete composition membership, and all six APIs restricted to
reading the new parquet directory.
