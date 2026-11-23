# Analysis

CPU analyses of the study. They read the versioned packages in [`../data/`](../data/README.md)
and write to `outputs/`. No analysis trains a model, reruns benchmark scoring or refits a law.

## Reproduce the thesis

[`multilingual_moe/`](multilingual_moe/README.md) recomputes every figure, table and reported number
of the thesis and the paper (about one minute):

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m analysis.multilingual_moe
```

| Module | Analysis |
|---|---|
| `data_design` | Language sets, model configurations, training grid |
| `loss_scaling` | Loss overview, accuracy of the scaling laws |
| `coverage_cost` | Cost of adding languages at equal tokens per language, robustness |
| `capacity_allocation` | Active parameters vs experts at a fixed total-parameter budget |
| `language_effects` | Individual languages: restored mean, expert gains, law-based preservation |
| `downstream` | Stage 1 benchmark scores and figures |
| `routing` | Language-dependent routing |
| `training_cost` | GPU-hours and MFU of Stage 1 |
| `architecture_comparison` | Stage 2 benchmarks and training cost |

## Paper topic modules

Six modules replay the paper's reviewer workflow (`mms-reproduce-paper`, see
[paper reproduction](../docs/paper_reproduction.md)). Each has a notebook, an analysis API and a CLI.
They read either `data/stage1_data_v1/` (`--data`) or the hash-verified paper evidence bundle
(`--inputs`).

| Module | Analysis |
|---|---|
| [`capacity_response`](capacity_response/) | Loss gaps at matched exposure, capacity gains and controls |
| [`scaling_law_fit`](scaling_law_fit/) | Law RMSE, coefficient replay, composition and ablations |
| [`compute_allocation`](compute_allocation/) | Observed switches, fitted allocation and policy regret |
| [`language_preservation`](language_preservation/) | Preservation policies and per-language losses |
| [`downstream_evaluations`](downstream_evaluations/) | Benchmark contrasts and the benchmark campaign analysis |
| [`routing_analysis`](routing_analysis/) | Routing contrasts and associations |

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m analysis.capacity_response \
  --data data/stage1_data_v1 --output outputs/paper/capacity_response
```

The [claim map](coverage.md) links every paper result to its analysis and inputs.

## Supporting modules

| Module | Purpose |
|---|---|
| `learning_curves.py` | Monotone smoothed learning curves shared by all analyses |
| `evidence.py`, `checks.py`, `cli.py`, `reproduce.py` | Evidence bundles, numerical checks, CLI and the paper replay |
| `study_setup/` | Building the data packages and the release reports |
| `stage1_l26_e32/` | Prediction checks on the larger 1.15B model |
| `stage1_lr_confirmation_*.py` | Learning-rate confirmation (hash-bound by the training configurations) |
