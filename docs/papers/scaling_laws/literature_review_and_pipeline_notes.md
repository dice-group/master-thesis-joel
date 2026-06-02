# Scaling Laws Literature And Pipeline Notes

This note maps the local scaling-law paper folder to the current Megatron Bridge
pipeline. The repository goal is massively multilingual pretraining, so the
useful reading lens is not just "bigger model is better"; it is how to allocate
compute across model size, token budget, expert structure, language mixture, and
evaluation coverage.

## Repo Pipeline Anchor

The active pipeline is:

```text
sample -> tokenizer_train -> tokenize -> audit -> train -> benchmark -> baseline_eval -> summary
```

For scaling-law work, each stage needs to preserve a different experimental
variable:

- `sample`: corpus release, source mix, language list, language-family grouping,
  per-language sampling ratio, unique-token availability, and repetition policy.
- `tokenizer_train`: tokenizer family and vocab size, because tokenizer choice
  changes effective token budgets and multilingual fertility.
- `tokenize`: Megatron GPT `bin/idx` prefixes plus `megatron_data_manifest.json`;
  this is the exact `dataset.blend` consumed by Bridge training.
- `audit`: token and document counts by language/family, blend weights, missing
  language checks, and contamination/quality gates.
- `train`: architecture family, total params, active params, non-embedding
  params, expert count, top-k, granularity, sequence length, global batch size,
  GPU count, token budget, and actual optimizer iterations.
- `benchmark`: per-language and per-family downstream metrics from exported
  checkpoints. Scaling-law conclusions should not rely only on train runtime.
- `baseline_eval`: cached baseline metrics for model-family comparisons.
- `summary`: aggregate loss, throughput, memory, cost, and per-language/family
  metrics into fit-ready tables.

The current throughput scaling path already has useful infrastructure:

- `configs/scaling/otus_scaling_matrix.yaml` defines sparse probes over
  architecture family, size label, GPU count, parallelism, and short run length.
- `src/multilingual_megatron/pipeline/backends/megatron_bridge/scaling_registry.py` tracks architecture families and scale
  labels such as `100m`, `300m`, `600m_active`, `1b3`, and `2b7`.
- `multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix` materializes train-stage probe
  rows, runs or submits them, classifies failures, and aggregates throughput.

What is still missing for true quality scaling laws is a fit-ready metric table
that joins token budget, validation loss, per-language/family evaluation, data
mix, tokenizer metadata, total/active params, and GPU-hours.

## Core Literature

### General LLM Scaling

1. Kaplan et al., "Scaling Laws for Neural Language Models" (2020)
   - Link: https://arxiv.org/abs/2001.08361
   - Main idea: language-model loss follows smooth power laws with model size,
     data size, and compute across many orders of magnitude.
   - Pipeline implication: keep architecture and data definitions clean enough
     that loss-vs-size/token curves can be fitted after the run.

2. Hoffmann et al., "Training Compute-Optimal Large Language Models" /
   Chinchilla (2022)
   - Local PDF: `02_training_compute_optimal_llms.pdf`
   - Link: https://arxiv.org/abs/2203.15556
   - Main idea: compute-optimal dense decoder training scales model size and
     training tokens roughly together; the common practical heuristic is about
     20 training tokens per parameter.
   - Pipeline implication: `training.train.token_budget_tokens` should be the
     primary large-run control, with `train_iters` derived from
     `global_batch_size * seq_length`.

3. Muennighoff et al., "Scaling Data-Constrained Language Models" (2023)
   - Link: https://arxiv.org/abs/2305.16264
   - Main idea: repeated data is usable for a few epochs, but the marginal value
     of repetition eventually decays.
   - Pipeline implication: multilingual low-resource experiments must log
     unique tokens and epoch/repetition count by language, not just total tokens.

4. Sardana et al., "Beyond Chinchilla-Optimal: Accounting for Inference in
   Language Model Scaling Laws" (2024)
   - Link: https://arxiv.org/abs/2401.00448
   - Main idea: if inference demand matters, smaller models trained longer can
     be preferable to pure Chinchilla-optimal training.
   - Pipeline implication: summary reports should estimate not only training
     GPU-hours, but also downstream serving/inference cost for candidate sizes.

### MoE Scaling

5. Krajewski et al., "Scaling Laws for Fine-Grained Mixture of Experts" (2024)
   - Local PDF: `SCALING LAWS FOR FINE-GRAINED.pdf`
   - Link: https://arxiv.org/abs/2402.07871
   - Main idea: MoE scaling depends on token count, model size, and expert
     granularity; expert shape should be treated as a scaling variable.
   - Pipeline implication: do not compare only dense vs sparse labels. Record
     expert count, expert size/granularity, top-k, active params, and total
     params for every MoE row.

6. Ludziejewski et al., "Joint MoE Scaling Laws: Mixture of Experts Can Be
   Memory Efficient" (2025)
   - Local PDF: `Joint MoE Scaling Laws.pdf`
   - Link: https://arxiv.org/abs/2502.05172
   - Main idea: dense and MoE models need a joint law over active parameters,
     dataset size, and number of experts under memory and compute constraints.
   - Pipeline implication: the existing throughput matrix is directionally
     right, but summary tables must report memory constraints alongside loss and
     active compute.

### Multilingual Scaling

7. He et al., "Scaling Laws for Multilingual Language Models" (ACL Findings
   2025)
   - Local PDF: `Scaling Laws for Multilingual Language Models_ye_family_based.pdf`
   - Link: https://aclanthology.org/2025.findings-acl.221/
   - Main idea: family-level scaling can simplify multilingual mixture fitting;
     optimal sampling ratios estimated from small models can transfer to larger
     models.
   - Pipeline implication: promote language-family metadata from a convenience
     grouping into a first-class field in sampling, audit, benchmark, and
     summary outputs.

8. Longpre et al., "ATLAS: Adaptive Transfer Scaling Laws for Multilingual
   Pretraining, Finetuning, and Decoding the Curse of Multilinguality" (ICLR
   2026)
   - Local PDF: `ATLAS Adaptive Transfer Scaling Laws for Multilingual Pretraining, Finetuning, and Decoding the Curse of Multilinguality.pdf`
   - Link: https://openreview.net/forum?id=0BkvUY61MX
   - Main idea: multilingual scaling should model transfer between languages,
     the performance cost of adding languages, and when finetuning beats
     pretraining from scratch.
   - Pipeline implication: for 200-to-500+ languages, the study should track
     cross-lingual transfer and interference explicitly instead of summarizing
     only average multilingual score.

## Practical Experiment Shape For This Repo

The first quality scaling-law pass should be smaller than the existing 12B/2B
training profiles and should reuse the current pipeline rather than bypassing
it.

Recommended first matrix:

- Architectures: `dense_gpt`, `generic_moe`, `qwen3_dense`,
  `qwen3_30b_a3b_moe`.
- Sizes: `100m`, `300m`, optionally `600m_active` after the first two pass.
- Token budgets: a short ladder around the Chinchilla ratio, for example
  `0.25x`, `1x`, and `4x` of a local proxy budget.
- Language mixtures: one balanced multilingual fixture, one FineWeb2 200-language
  alpha-smoothed profile, and later one capability-anchored blend.
- Metrics: validation loss, per-language benchmark score, per-family benchmark
  score, throughput, peak memory, GPU-hours, total params, active params, unique
  tokens, and repeated-token ratio.

Promotion rule:

1. First prove the fit table on fixture data.
2. Then run a 12/72-language development tier.
3. Only then use the 200-language FineWeb2 bootstrap for a serious scaling-law
   fit.
4. Treat 500+ languages as an extrapolation target until the 200-language curves
   have stable data quality and evaluation coverage.

## Implementation Gap Checklist

- Add a `scaling_quality_matrix.yaml` or extend the existing matrix with token
  budget ladders and language-mixture variants.
- Add summary extraction for validation loss from Bridge logs or trainer state.
- Extend `summary.csv` with total params, active params, non-embedding params,
  expert count, top-k, tokenizer id, token budget, actual tokens seen, GPU-hours,
  and peak memory.
- Add per-family aggregation for multilingual benchmarks.
- Add unique-token and repetition metadata from `sample`/`audit`.
- Keep throughput probes and quality scaling-law runs separate: throughput probes
  decide what is runnable; quality runs decide what scales in loss and metrics.

