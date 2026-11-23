# Scaling Laws and Architecture Design for Massively Multilingual MoE Pretraining

Code, data and analyses of the master's thesis *Scaling Laws and Architecture Design for
Massively Multilingual Mixture-of-Experts Language Model Pretraining* and of the paper
[*Scaling Multilingual Mixture-of-Experts: How Language Coverage Changes Capacity and Compute
Allocation*](https://arxiv.org/abs/2610.20247).

The study pretrains more than 100 language models with up to 200 languages on Megatron Bridge:

- **Stage 1** crosses 4 model sizes (93M–590M active parameters), 4 numbers of experts
  (1–32) and 4 language sets (1–200 languages) in a 64-configuration grid with 400 endpoints,
  plus seed replicates, alternative language sets and a 1.15B model.
- **Stage 2** compares a baseline selected by the Stage 1 scaling law with Qwen-,
  DeepSeek- and Nemotron-style MoE architectures at about 1.15B active parameters.

## Main results

- A **repetition-aware joint scaling law** predicts the loss of each language from active
  parameters, training tokens per language, number of experts and number of languages. Its
  held-out error is 28% lower than the strongest adapted baseline and 65% lower than the
  strongest baseline in its original form.
- **Experts reduce the cost of adding languages.** With 32 experts, the loss increase from
  expanding 12 to 200 languages is 83% smaller than in comparable dense models.
- **Broader language coverage favors more experts** at a fixed total-parameter budget, up to
  1.62 times larger compute budgets.
- Restoring the mean loss after adding languages leaves many languages worse off.
  **Preserving every language** costs about 15–25% more compute.
- In Stage 2, all three modern architectures beat the scaling-law baseline on most of
  14 multilingual benchmarks, but none is consistently best at equal cost.

## Reproduce every figure, table and number

All results are recomputed on a CPU from versioned data in [`data/`](data/) (about one minute):

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m analysis.multilingual_moe
```

Figures, tables and numbers are written to `outputs/multilingual_moe/`. Each analysis prints
its numbers next to the reported values. See [`analysis/multilingual_moe/`](analysis/multilingual_moe/README.md)
for the modules and the mapping to the thesis chapters, and
[`docs/onboarding.md`](docs/onboarding.md) for the environment.

## Repository layout

| Folder | Contents |
|---|---|
| [`src/multilingual_megatron/`](src/multilingual_megatron/) | Training system: the staged data/training/evaluation `pipeline`, study `experiments` (Stage 1 and 2 recipes, scaling-law fitting, benchmarking) and `devtools` |
| [`analysis/`](analysis/README.md) | CPU analyses: the full reproduction (`multilingual_moe`) and the paper's topic modules |
| [`data/`](data/README.md) | Versioned result packages: Stage 1 losses, fits, benchmarks and routing; Stage 2 results |
| [`configs/`](configs/) | Pipeline profiles, model and data specifications, benchmark and fitting configurations |
| [`docs/`](docs/README.md) | Architecture, onboarding, data strategy and experiment designs |
| [`scripts/`](scripts/README.md) | Environment setup, GPU preflight checks and SLURM launchers |
| [`tests/`](tests/) | Unit and contract tests, grouped into maintained suites |
| [`envs/`](envs/) | Pinned environments for analysis and training |
| `external/` | Submodules: Megatron Bridge (training engine), LM Evaluation Harness, thesis sources |

## Training pipeline

The pipeline runs `sample -> tokenizer_train -> tokenize -> audit -> train ->
checkpoint_conversion -> final_loss -> benchmark -> baseline_eval -> summary`:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline --profile bridge_smoke --start-at tokenize --stop-after summary
```

Full training needs the FineWeb2 corpus, GPUs and a cluster profile. See
[`docs/architecture.md`](docs/architecture.md), [`docs/onboarding.md`](docs/onboarding.md) and
[`docs/pipeline_smoke_runbook.md`](docs/pipeline_smoke_runbook.md).

## Tests

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.devtools.run_test_suite core_pipeline stage1_science stage2_active
```

## Citation

```bibtex
@misc{dag2026scaling,
  title         = {Scaling Multilingual Mixture-of-Experts: How Language Coverage Changes Capacity and Compute Allocation},
  author        = {Joel Dag and Nikit Srivastava and Hamada M. Zahera and Axel-Cyrille Ngonga Ngomo},
  year          = {2026},
  eprint        = {2610.20247},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2610.20247}
}
```
