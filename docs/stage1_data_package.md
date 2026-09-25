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
| `benchmarks` | Per-checkpoint, per-task, per-language measured scores and sample/token counts |
| `routing_counts` | Corrected real-token expert counts by layer/language, padding counts |
| `routing_losses` | Corresponding corrected validation loss observations |
| `learning_rate` | Measured B-size LR-candidate results on H100 and Noctua2 |
| `languages`, `language_membership`, `model_configs`, `hardware` | Language sets, inventory, architecture and hardware/MFU definitions |

There are no saved coverage contrasts, RMSE tables, allocation decisions,
figures, training logs, model checkpoints, or corpus text in the package.
Saved fitted coefficients and predictions are retained as fitting experiment
outputs, so they can be rescored without rerunning optimizers.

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

The full local export remains in `outputs/stage1_data_v1/`. To create the compact
version (use a fresh output directory):

```bash
conda run -n bridge-train env PYTHONPATH=src:. \
  python -m result_analysis.study_setup.data_package \
  --compact-from outputs/stage1_data_v1 --output NEW_COMPACT_DIRECTORY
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

The local check receipts are in `outputs/stage1_data_validation/`: executed
notebooks and numerical parity, including coefficient replay, routing point
estimates, complete composition membership, and all six APIs restricted to
reading the new parquet directory.
