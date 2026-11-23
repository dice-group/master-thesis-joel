# Data

Versioned result packages. The analyses in [`analysis/`](../analysis/README.md) read only these
files, so a fresh clone reproduces every result on a CPU. Raw corpora, checkpoints and benchmark
items are not included.

## Packages used for the reproduction

| Package | Contents |
|---|---|
| [`stage1_data_v1/`](stage1_data_v1/README.md) | Stage 1 grid: 26,300 per-language losses at 400 endpoints, fitted laws and predictions, benchmarks, routing counts, training jobs and GPU-hours (Parquet, 48 MB) |
| [`study_summaries_v1/`](study_summaries_v1/README.md) | Stage 2 benchmark scores, tests and training cost; Stage 1 benchmark aggregates and routing at 8B tokens |
| [`selected_law_v1/`](selected_law_v1/README.md) | Coefficients and held-out predictions of the selected scaling law |
| [`stage1_jointmoe_token_contrast_v1/`](stage1_jointmoe_token_contrast_v1/README.md) | Refit of JointMoE with training tokens per language |

## Records used by experiment configurations

| Record | Contents |
|---|---|
| `language_composition_selection_v2/` | Sealed selection of the compact and diverse 12-language sets |
| `stage1_lr_confirmation_h100_v1/` | Learning-rate confirmation across clusters |
| `stage1_abcd_v1/` | Metadata of the full Stage 1 release (bulk data kept outside Git) |
| `stage1_joint_capacity_response_20260912/` | Audit protocol and notes of the capacity-response analysis |
| `stage1_l26_e32_prediction_comparison_v2/`, `stage1_rn14_dependency_replay_20260921/`, `stage1_reviewer_revision_v1/` | Inputs of the paper's review analyses |

Files under this folder are immutable: manifests record their SHA-256 hashes.
