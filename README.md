# Scaling Multilingual Mixture-of-Experts

Code and analysis for *Scaling Multilingual Mixture-of-Experts: How Language
Coverage Changes Capacity and Compute Allocation*.

## Anonymous repositories

| Repository | Purpose |
|---|---|
| [Multilingual MoE scaling laws](https://anonymous.4open.science/r/multi-moe-scaling-laws/README.md) | Study configurations, scaling-law fitting, and result analysis |
| [Megatron Bridge](https://anonymous.4open.science/r/megatron-bridge-mmsl/README.md) | Training and native checkpoint evaluation |
| [LM Evaluation Harness](https://anonymous.4open.science/r/lm-evaluation-harness-mmsl/README.md) | External benchmark evaluation |

The training and evaluation repositories are needed for rerunning experiments;
CPU analysis of saved observations and predictions does not require them.

Author-side source revisions are represented by anonymous `snapshot-*` labels;
these are provenance identifiers, not Git references. Public dependency revisions
and data checksums are retained. Cluster paths are templates requiring local
configuration. The reviewer distribution excludes private Git history and retired
source archives; see [setup](docs/onboarding.md) for the anonymous dependency snapshots.
File bindings are refreshed for the anonymized copies; measured values and public
dataset pins are unchanged.

## Start here

- [Setup](docs/onboarding.md) and [environment dependencies](envs/README.md).
- [Paper reproduction](docs/paper_reproduction.md): saved-data analysis, model
  versions, fitting commands and required inputs.
- [Numerical data guide](docs/stage1_data_package.md) and
  [analysis modules](result_analysis/README.md).
- [Corpus construction](docs/multilingual_corpus_strategy.md) and
  [dataset and validation card](docs/stage1_dataset_validation_card.md).
- [Pipeline architecture](docs/architecture.md) and
  [smoke checks](docs/pipeline_smoke_runbook.md).

The source checkout does not itself include every observation, coefficient,
checkpoint or corpus required by these workflows. Use the matching data manifest
for each analysis. The reproduction guide distinguishes the selected
12-coefficient law from the older 14-coefficient replay profile.

## Repository layout

| Directory | Contents |
|---|---|
| `configs/` | Study definitions, language groups, fitting and execution profiles |
| `src/multilingual_megatron/pipeline/` | Sampling, tokenization, training and evaluation stages |
| `src/multilingual_megatron/experiments/thesis/` | Stage 1 experiment and fitting workflows |
| `result_analysis/` | Analysis of saved observations and predictions |
| `tests/` | Pipeline, scientific-contract and numerical checks |
| `envs/` | CPU and training environment specifications |

Raw corpus data, checkpoints and generated run directories are separate inputs.
The historical Python namespace `experiments.thesis` is retained for compatibility.

## Checks

Run from the repository root after installing the environment:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m \
  multilingual_megatron.devtools.validate_repo_config --scope portable
conda run -n bridge-train env PYTHONPATH=src:. python -m \
  multilingual_megatron.devtools.run_test_suite core_pipeline stage1_science
```

These checks do not train models or establish independent experimental replication.
Scientific protocols for training, mixture composition and fitting remain in
`docs/`; development discussions and internal status reports are omitted.
