# Stage 1 experiment inventory — 30 September 2026

## Audited counts

The 64 configurations describe the primary factorial grid, not the entire
training effort. Count a training trajectory once per campaign/model/mixture/
seed/LR setting; do not count its shared-prefix cooldown branches as separate
from-scratch experiments. Configuration IDs alone are insufficient for
deduplication because the historical and current grids reuse those IDs.

| Campaign | Training trajectories / experiments | Evaluated endpoints |
|---|---:|---:|
| Primary expert-aware-LR factorial grid | 64 | 400 |
| Additional 190M seeds (5678, 91011) | 18 | 108 |
| Compact and diverse K=12 mixtures | 18 | 108 |
| Larger 1.149B-active, 68.683B-token run | 1 | 1 |
| Subtotal: primary grid and targeted extensions | **101** | **617** |
| H100 learning-rate panel | 54 | 54 |
| A100 learning-rate panel | 54 | 54 |
| Subtotal including LR panels | **209** | **725** |
| Historical fixed-LR grid | 64 | 400 |
| Audited total including historical grid | **273** | **1,125** |

These are completed experiments represented in the audited evidence, not an
exhaustive lifetime count of all exploratory runs, startup probes, retries, or
superseded campaigns. In particular, 273 is a verified inventory lower bound,
not a claim that exactly 273 training processes were ever executed. Repeated
recipes with the same seed are not additional independent seed replications.

The primary grid and its seed/composition/large-model extensions contain 71
distinct architecture/mixture settings and 101 seeded trajectories. The nine
reference composition trajectories reuse the original grid/seed panel and
are not counted again. Likewise, the original seed's 54 endpoints are already
within the primary 400.

## Evaluation scale

- Primary scaling-law data: **26,300** trained-language loss observations,
  nested in **400** endpoints and **64** trajectories.
- External evaluation: **82** distinct final models, each evaluated on
  **14** benchmark families: **1,148 model–benchmark evaluations**.
- The external export contains **143,828** unique model/benchmark/language-
  variant rows and **146,064,058 model–example evaluations**. The same examples
  are reused across models; this is not 146 million distinct examples. The
  per-model suite contains 1,781,269 task-specific examples/windows/pairs.
- The primary grid's resource ledger records **3,513.155 allocated GPU-hours
  including retries**, versus **3,420.574 estimated productive GPU-hours**.
  These numbers exclude the seed, composition, LR, historical, and larger-model
  campaigns; they must not be presented as total study compute.

## Evidence and checks

Paths are relative to the repository root.

- `outputs/repository_cleanup/integration_20260925/evidence/release/tables/readouts.parquet`:
  400 unique readouts and 64 unique trajectories.
- `outputs/repository_cleanup/integration_20260925/evidence/scoring/grid.parquet`:
  26,300 rows; `scoring/endpoint.parquet` has 200 language rows for one larger
  model, with 1,148,878,848 active parameters and 68,682,776,576 tokens.
- `outputs/pipeline_runs/stage1_b_seed_confirmation_v1/control/seed_confirmation_summary.json`:
  status complete, 108 expected/observed results, no errors. The selected seed
  panel has 162 endpoints across three seeds, of which 108 are additional.
- `outputs/repository_cleanup/integration_20260925/evidence/study/composition_prediction/inputs/losses.parquet`:
  54 unique endpoints per arm (compact, diverse, reference), 9 trajectories per
  arm, and 196 language evaluations per endpoint. Only compact/diverse add
  training. `replay/composition_inputs.parquet` selects 756 observations on
  seven common targets from their 108 endpoints.
- `result_analysis/stage1_lr_confirmation_h100_v1/h100_results.csv` and
  `noctua2_reference.csv`: 54 rows each, six LR prescriptions × nine E/K cells.
  H100 has 54 unique training jobs, all with health status `ok`; its launch
  manifest records 54 trajectories and 108 trunk/branch training jobs.
  H100 LR job IDs do not overlap the current primary-grid training job IDs.
  The A100 panel uses seed 1729 and separate task identities.
- `result_analysis/stage1_abcd_v1/tables/readouts.parquet`: historical grid,
  400 endpoints/64 trajectories. Its checkpoint roots, training-manifest paths,
  training-manifest hashes, and evaluation-result hashes have zero overlap
  with the current grid. The historical matched-exposure control is traced by
  the paper's `scripts/generate_matched_exposure_robustness.py`.
- `outputs/benchmark_review/stage1_h100_publication_20260926/language_metrics_with_validation.csv`:
  82 models × 14 families, no duplicate model/benchmark/language keys.
  Summed sample counts agree exactly with
  `coverage_inventory.csv`'s per-model counts multiplied by 82.
- `outputs/repository_cleanup/integration_20260925/evidence/release/tables/unique_physical_study_compute.parquet`:
  unique-job resource accounting for the primary grid (64 trunks/400 branches).

Audit reads used the explicit bridge-train interpreter because `conda run -n
bridge-train` failed with `NoWritableEnvsDirError` in this session.

## Suggested paper framing

Lead with the controlled design and scope of replication, not scheduler jobs:

> We train a 64-configuration factorial grid and 37 additional runs for seed
> replication, alternative language mixtures, and larger-scale evaluation,
> yielding 617 evaluated checkpoints. We additionally assess 82 final models
> across 14 multilingual benchmark families.

An appendix inventory can additionally report the 108 LR experiments and the
64-trajectory fixed-LR control grid, with their separate scientific roles.
Keep 64/400/26,300 attached to the primary scaling grid; neither 617 nor 1,125
is the number of independent training runs or the scaling-law fitting set.
Following author approval, the introduction reports 101 runs, 617 checkpoints,
and 82 final models across 14 benchmark families. Appendix A contains the
273-experiment inventory, separating the primary grid from calibration and
fixed-LR controls. The primary 64/400/26,300 counts remain unchanged.
