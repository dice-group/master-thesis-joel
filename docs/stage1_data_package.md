# Stage 1 numerical data package

The final selected RN12 coefficients and predictions are delivered separately in
[`stage1_selected_law_v1`](../result_analysis/stage1_selected_law_v1/README.md).
Use the [saved-law replay command](paper_reproduction.md#selected-law-and-baseline-reproduction)
for the final-law and JointMoE comparisons; the fit tables below retain their
original, earlier model identities.

The numerical package is `result_analysis/stage1_data_v1/` (about 46 MiB).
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
| `seed_comparison` | Three B-size seeds, all 162 readouts; primary-seed reuse is marked |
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
Training-step and physical-cost exports cover the main grid. Coefficients and
saved predictions cover all 30 adopted laws and their optimizer controls;
historical fit coverage is preserved as recorded.


## Versions and rebuilding

Use the package manifest to identify the observation, benchmark and fit
revisions. Do not pool historical fits with later refits or substitute the
earlier fixed-learning-rate release for the main JointMoE-LR grid.
The package is separate from the source checkout; verify its checksums
before analysis. Exact data availability is described in
[paper reproduction](paper_reproduction.md).

The exporter is `result_analysis.study_setup.data_package`, configured by
`configs/result_analysis/stage1_data_package.json`. Run it with `--help`
for full export, compaction and explicitly versioned benchmark/fit updates.
Exporting requires the original sources; analysing an existing package does not.
