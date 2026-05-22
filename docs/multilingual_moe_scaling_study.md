# Multilingual MoE Scaling Study

Status: `2026-05-22`

This document is the repository handoff for the first multilingual Switch-MoE scaling-law study. The goal is to turn the thesis plan into deterministic run configs, checkpoint metadata, evaluation outputs, and analysis scripts that can answer:

> Does expert capacity reduce the multilingual capacity penalty observed in dense multilingual scaling laws?

The fitted target is:

```math
L_t(N_{\mathrm{act}},D,E,K)
```

where `L_t` is validation loss on language `t`, `N_act` is active parameters per token, `D` is total training tokens, `E` is number of experts, and `K` is number of training languages. The comparison target is the dense ATLAS `K -> rK` multiplier, approximately `r^0.97`.

## Methodological Anchors

- Chinchilla: Hoffmann et al., *Training Compute-Optimal Large Language Models*, 2022, `https://arxiv.org/abs/2203.15556`
- Joint MoE: Ludziejewski et al., *Joint MoE Scaling Laws: Mixture of Experts Can Be Memory Efficient*, 2025, `https://arxiv.org/abs/2502.05172`
- ATLAS: Longpre et al., *ATLAS: Adaptive Transfer Scaling Laws for Multilingual Pretraining, Finetuning, and Decoding the Curse of Multilinguality*, 2026, `https://arxiv.org/abs/2510.22037`
- Fine-grained MoE: Krajewski et al., *Scaling Laws for Fine-Grained Mixture of Experts*, 2024, `https://arxiv.org/abs/2402.07871`

The run grid is not a fixed-compute comparison. Each trajectory is evaluated at token checkpoints, and every checkpoint becomes a compute point:

```math
F_{\mathrm{checkpoint}} \approx 6N_{\mathrm{act}}D_{\mathrm{checkpoint}}
```

The scaling law is then fit over the empirical surface. Compute-optimal choices are derived by slicing the fitted law at fixed `F`.

## Frozen Phase-1 Variables

The first study keeps these variables fixed:

| Component | Decision |
|---|---|
| Architecture | Decoder-only Transformer |
| MoE type | Switch MoE feed-forward layers |
| Routing | Top-1 routing |
| Active experts | One expert active per token |
| MoE placement | Replace every FFN with MoE FFN |
| Expert granularity | `G=1` |
| Expert hidden size | `3 * d_model`, SwiGLU |
| Router z-loss | `0.001` |
| Load-balancing loss | `0.01` |
| Initialization | Truncated normal with reduced scale `0.1` |
| Precision | BF16 mixed precision |
| High precision modules | Attention, RoPE, router |
| Context length | `2048` |
| Tokenizer | `64k` multilingual SentencePiece |
| Data | One fixed HQ-first multilingual corpus |
| Sampling | Uniform over active `K`; `p_t = 1/K` |
| Per-language tokens | `D_t = D_tot / K` |
| Batch ramp | `64K` tokens initially, `128K` after `0.5B`, `256K` after `1B` |
| LR schedule | `130M` token warmup, stable phase, linear decay over final `20%` |

Do not vary data mixture, tokenizer size, tokenizer training corpus, language sampling distribution, top-k routing, expert granularity, or data quality filters in phase 1.

## Generated Artifacts

The deterministic source of truth lives under:

```text
configs/scaling_law/multilingual_moe_v1/
```

Generated files:

| File | Purpose |
|---|---|
| `study_spec.json` | Study constants, formulas, A40 rollout policy |
| `language_sets.json` | Frozen `K={1,4,16,50,100}` language sets |
| `corpus_manifest.json` | HQ-first source and per-language manifest skeleton |
| `run_configs.jsonl` | Full config metadata for all 80 trajectories |
| `run_matrix.csv` | Compact trajectory table |
| `checkpoint_observations.csv` | 440 checkpoint compute points |
| `a40_rollout_plan.csv` | Concrete staged A40 subset plan |
| `a40_rollout_summary.json` | A40 planning assumptions and estimated GPU-hours |
| `validation_summary.json` | Determinism and formula validation summary |

Regenerate them with:

```bash
python3 pipeline_tools/generate_multilingual_moe_scaling_grid.py
```

Validate an existing generated set with:

```bash
python3 pipeline_tools/validate_multilingual_moe_scaling_grid.py
```

Build or refresh the A40 rollout subset plan with:

```bash
python3 pipeline_tools/plan_multilingual_moe_a40_rollout.py
```

## Run Matrix

The core set is:

```math
\{A,B,C,D\} \times \{E=1,4,16,32\} \times \{K=1,4,16,50,100\}
```

This gives 80 trajectories and 440 checkpoint observations.

| Ladder | Heads | Blocks | `d_model` | `N_act` | Checkpoints |
|---|---:|---:|---:|---:|---|
| A | 8 | 8 | 512 | `92,798,976` | `0.5B, 1B, 2B, 4B` |
| B | 10 | 10 | 640 | `135,168,000` | `0.5B, 1B, 2B, 4B, 8B` |
| C | 12 | 12 | 768 | `190,316,544` | `0.5B, 1B, 2B, 4B, 8B, 16B` |
| D | 16 | 16 | 1024 | `349,175,808` | `0.5B, 1B, 2B, 4B, 8B, 16B, 32B` |

Parameter counting follows Joint MoE with `d_vocab=64,000`:

```math
N_{\mathrm{total}}=2d_{\mathrm{model}}d_{\mathrm{vocab}}+(4+9E)N_{\mathrm{blocks}}d_{\mathrm{model}}^2
```

```math
N_{\mathrm{act}}=2d_{\mathrm{model}}d_{\mathrm{vocab}}+13N_{\mathrm{blocks}}d_{\mathrm{model}}^2
```

```math
N_{\mathrm{act}\setminus e}=13N_{\mathrm{blocks}}d_{\mathrm{model}}^2
```

Peak LR is assigned with:

```math
\mathrm{LR}=\exp(8.39 - 0.81\ln N_{\mathrm{act}\setminus e} - 0.25\ln E)
```

## Language Sets

The sets are nested by design:

```text
K=1 subset K=4 subset K=16 subset K=50 subset K=100
```

`K=50` is the ATLAS `50v0` short-code list from the thesis plan. `K=100` is `K=50` plus the 50 highest-document named FineWeb2 train subsets not already used by resolved `K=50` mappings; `und_*` undetermined-language buckets are excluded. The generated `language_sets.json` stores both the thesis short code and the FineWeb2 subset where available. Short-code languages without a FineWeb2 subset remain in the language set and must be filled from Wikipedia or native-source fallbacks before real training.

## Corpus Manifest

Phase 1 uses one fixed HQ-first corpus. The manifest priority order is:

1. Native high-quality source if available
2. `epfml/FineWeb2-HQ` for supported languages
3. `wikimedia/wikipedia` as curated native floor
4. `HuggingFaceFW/fineweb-2` for coverage languages
5. Capability anchors for English, Chinese, Japanese, Arabic, code, math, and STEM where explicitly approved

Before launch, replace placeholder source policies in `corpus_manifest.json` with exact dataset revisions, filters, splits, and validation-holdout rules. Data policy must remain fixed across all runs.

## Evaluation Outputs

Every checkpoint should write:

- validation loss and perplexity per language
- English loss `L_en`
- anchor-4 loss over `{de,en,es,fr}`
- coverage loss over active `K`
- tail loss for low-resource languages at `K=50` and `K=100`
- family, script, and resource-tier averages
- router diagnostics: expert entropy, load imbalance, dropped-token rate, router z-loss, per-language expert concentration, and `q(e|t)`

Run metadata must include `ladder`, `E`, `K`, `N_act`, `N_total`, `D_checkpoint`, `F_checkpoint`, `language_set_id`, and `corpus_manifest_id`.

## Analysis

Fit the full and ablated laws after losses are available:

```bash
python3 pipeline_tools/fit_multilingual_moe_law.py \
  --input outputs/path/to/checkpoint_losses.csv \
  --output-json outputs/path/to/multilingual_moe_fit.json \
  --holdout E32_K100
```

Slice the fitted law on isoFLOP budgets:

```bash
python3 pipeline_tools/slice_multilingual_moe_isoflops.py \
  --fit-json outputs/path/to/multilingual_moe_fit.json \
  --run-matrix configs/scaling_law/multilingual_moe_v1/run_matrix.csv \
  --output-json outputs/path/to/isoflop_summary.json \
  --output-csv outputs/path/to/isoflop_rows.csv
```

The key coefficients are `phi_1` and `psi_1`. The main hypothesis is `phi_1 < 0`, meaning more experts reduce the multilingual capacity penalty. The held-out condition `(E=32,K=100)` is the most important stress test.

## A40 Rollout Plan

Use A40 nodes for staged validation and pilots, not as the default target for the full empirical grid.

Known Otus A40 constraints from the current cluster check:

- partition: `gpu_a40`
- visible partition capacity: 10 nodes, 30 A40 GPUs total
- GPUs per node: 3
- max walltime: 7 days
- no visible hard per-user A40 GPU TRES cap in the checked Slurm association; practical caps are shared partition capacity and QoS submit limits

Staged rollout:

| Stage | Goal | Scope | Pass condition |
|---|---|---|---|
| `metadata` | Validate generated configs | all 80 trajectories, no GPU | generator and validator pass |
| `dryrun` | Bridge override sanity | representative dense and MoE rows | commands render with correct metadata |
| `a40_init` | CUDA and memory smoke | ladder A, `E={1,4}`, `K={1,100}`, tiny iters | no config, tokenizer, or launch failure |
| `a40_smoke` | Router/eval metadata smoke | ladder A, `E={1,4,16,32}`, `K={1,100}`, first checkpoint target only if approved | per-language loss and router diagnostics written |
| `a40_pilot` | Small scaling-law slice | ladder A core grid | 20 trajectories and 80 checkpoint rows are usable |
| `promotion` | Larger collection | ladder B/C/D or H100 | only after A40 pilots show stable throughput and no metadata gaps |

A40 defaults:

- Prefer 1 A40 per job for dense and small MoE configs.
- Use 2 A40 per job with expert parallelism for larger MoE configs that OOM on one A40.
- Avoid 3-way tensor parallel layouts for this grid because the 64k vocabulary and several head counts do not divide cleanly by 3.
- Avoid multi-node A40 until a single-node pilot demonstrates that communication overhead is acceptable.

The H100 estimate in the thesis plan remains a total empirical-grid collection estimate, not a fixed compute budget per comparison.

## Implementation Status

Implemented in this repository:

- deterministic language-set freezing, including `K=100`
- machine-readable corpus-manifest skeleton
- 80-run core matrix generation
- 440 checkpoint compute-point generation
- parameter, FLOP, checkpoint, and LR validation
- staged A40 rollout plan generation with planning GPU-hour estimates
- analysis scripts for full law, ablation, held-out reporting, isoFLOP slicing, and ATLAS dense-reference multipliers

Remaining before real training:

- replace manifest placeholders with exact dataset revisions and validation splits
- connect generated configs to the Bridge training launcher
- add checkpoint-resume segmented training for token checkpoints and batch ramp changes
- add concrete per-language validation and router diagnostic logging in training outputs
- run A40 smoke and pilot stages, then decide whether to promote larger ladders
