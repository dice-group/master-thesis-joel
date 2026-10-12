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
- [Submission configurations](configs/README.md): retained workflows and
  required configuration dependencies.
- [Numerical data guide](docs/stage1_data_package.md) and
  [analysis modules](result_analysis/README.md).
- [Corpus construction](docs/multilingual_corpus_strategy.md) and
  [dataset and validation card](docs/stage1_dataset_validation_card.md).
- [Pipeline architecture](docs/architecture.md) and
  [smoke checks](docs/pipeline_smoke_runbook.md).

The source checkout includes the compact observation package, final selected-law
coefficients and predictions, and JointMoE token-comparison archive. See the
reproduction guide for their separate manifests and model identities. Raw
corpora, checkpoints and full optimizer campaign histories are separate inputs.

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
PYTHONPATH=src:. python -m \
  multilingual_megatron.devtools.validate_repo_config --scope portable
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m \
  multilingual_megatron.devtools.run_test_suite reviewer_cpu
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m \
  result_analysis.scaling_law_fit.submission_replay --output outputs/submission_replay
```

These checks do not train models or establish independent experimental replication.
The broader developer suites require additional training or historical inputs;
see [test scopes](tests/suites/README.md) before running them.
Scientific protocols for training, mixture composition and fitting remain in
`docs/`; development discussions and internal status reports are omitted.
