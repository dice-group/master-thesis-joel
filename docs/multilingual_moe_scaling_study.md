# Multilingual MoE Scaling Study

> Historical configuration reference: the retired scaling matrices in this document
> are preserved at Git revision `46775d9a23bc6b6934ebce0cd5180b4de832ef5c`.
> Recover them with `git show 46775d9a23bc6b6934ebce0cd5180b4de832ef5c:configs/scaling/<filename>`.
> Commands using those matrices require a separate checkout of that revision.

> Historical document. Referenced retired profiles, tools, and files are available
> at Git revision `cc245086924aa88bc78bb4f8407ef35cc72bd5b1`. Recover an individual file with
> `git show cc245086924aa88bc78bb4f8407ef35cc72bd5b1:<path>`, or use a separate checkout of that revision
> to run these historical commands. They are not current launch instructions.

> **Historical v1 handoff.** This file describes the completed first pilot and
> is not the A/B PoC-v2 source of truth. For new runs, use
> `configs/scaling_law/multilingual_moe_ab_v2/study_spec.json` together with
> `workflow_runtime.json` and
> `external/research/master_thesis/docs/stage1_experimental_design_decisions.tex`.

Status: `2026-06-02`

This is the repository handoff for the first real multilingual Switch-MoE
scaling-law study. The study asks whether expert capacity reduces the
multilingual capacity penalty observed in dense multilingual scaling laws.

The fitted target is:

```math
L_t(N_{\mathrm{act}},D,E,K)
```

where `L_t` is validation loss on language `t`, `N_act` is active parameters
per token, `D` is total training tokens, `E` is number of experts, and `K` is
number of training languages.

## Methodological Anchors

- Chinchilla: Hoffmann et al., *Training Compute-Optimal Large Language Models*, 2022, `https://arxiv.org/abs/2203.15556`
- Joint MoE: Ludziejewski et al., *Joint MoE Scaling Laws: Mixture of Experts Can Be Memory Efficient*, 2025, `https://arxiv.org/abs/2502.05172`
- ATLAS: Longpre et al., *ATLAS: Adaptive Transfer Scaling Laws for Multilingual Pretraining, Finetuning, and Decoding the Curse of Multilinguality*, 2026, `https://arxiv.org/abs/2510.22037`
- Fine-grained MoE: Krajewski et al., *Scaling Laws for Fine-Grained Mixture of Experts*, 2024, `https://arxiv.org/abs/2402.07871`

Every token checkpoint is a compute point:

```math
F_{\mathrm{checkpoint}} \approx 6N_{\mathrm{act}}D_{\mathrm{checkpoint}}
```

## Frozen Phase-1 Variables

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
| Context length | `2048` |
| Tokenizer | `64k` multilingual SentencePiece |
| Data | One fixed HQ-first multilingual corpus |
| Sampling | Uniform over active `K`; `p_t = 1/K` |
| Per-language tokens | `D_t = D_tot / K` |
| Batch ramp | `64K` tokens initially, `128K` after `0.5B`, `256K` after `1B` |
| LR schedule | `130M` token warmup, stable phase, linear decay over final `20%` |
| Target hardware | H100 only |

Do not vary data mixture, tokenizer size, tokenizer training corpus, language
sampling distribution, top-k routing, expert granularity, or data quality
filters in phase 1.

## Generated Artifacts

The deterministic source of truth lives under:

```text
configs/scaling_law/multilingual_moe_v1/
```

Generated files:

| File | Purpose |
|---|---|
| `study_spec.json` | Study constants, formulas, H100 optimization policy |
| `language_sets.json` | Frozen `K={1,16,50,200}` language sets |
| `corpus_manifest.json` | HQ-first source and per-language manifest skeleton |
| `run_configs.jsonl` | Full config metadata for all 64 trajectories |
| `run_matrix.csv` | Compact trajectory table with H100 rollout fields |
| `checkpoint_observations.csv` | 400 checkpoint compute points |
| `h100_rollout_plan.csv` | Concrete staged H100 optimization plan |
| `h100_rollout_summary.json` | H100 planning assumptions and estimated GPU-hours |
| `validation_summary.json` | Determinism and formula validation summary |

Regenerate and validate them with:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline.stages.sampling.tools.generate_multilingual_moe_scaling_grid
PYTHONPATH=src:. python -m multilingual_megatron.pipeline.stages.sampling.tools.validate_multilingual_moe_scaling_grid
PYTHONPATH=src:. python -m multilingual_megatron.pipeline.stages.sampling.tools.plan_multilingual_moe_h100_rollout
```

The H100 MFU screening matrix lives in:

```text
configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml
```

Render a cheap H100 shape-smoke dry-run with:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_smoke_local \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/thesis_switch_moe_scaling_law_h100_dryrun \
  --stage h100_thesis_shape_smoke \
  --max-gpus 4 \
  --limit 3 \
  --dry-run
```

## Run Matrix

The real core set is:

```math
\{A,B,C,D\} \times \{E=1,4,16,32\} \times \{K=1,16,50,200\}
```

This gives 64 trajectories and 400 checkpoint observations. Dense `E=1` runs
are baseline/control; MoE runs are the main study.

| Ladder | Heads | Blocks | `d_model` | `N_act` | Checkpoints |
|---|---:|---:|---:|---:|---|
| A | 8 | 8 | 512 | `92,798,976` | `0.5B, 1B, 2B, 4B, 8B` |
| B | 12 | 12 | 768 | `190,316,544` | `0.5B, 1B, 2B, 4B, 8B, 16B` |
| C | 16 | 16 | 1024 | `349,175,808` | `0.5B, 1B, 2B, 4B, 8B, 16B, 32B` |
| D | 20 | 20 | 1280 | `589,824,000` | `0.5B, 1B, 2B, 4B, 8B, 16B, 32B` |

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

The real language axis is:

```text
K=1 subset K=16 subset K=50 subset K=200
```

The frozen sets are loaded from:

```text
configs/language_groupings/thesis_fw2_k001.json
configs/language_groupings/thesis_fw2_k016.json
configs/language_groupings/thesis_fw2_k050.json
configs/language_groupings/thesis_fw2_k200.json
```

The generated `language_sets.json` stores FineWeb2 subset identifiers, metadata
from the local inventory where available, and fallback-source requirements for
any language not present in the local FineWeb2 inventory.

## H100 Optimization Plan

Optimize only 16 systems shapes first: one per `(ladder,E)`. The `K` variants
reuse the locked shape unless corpus/input throughput changes enough to move
MFU or memory materially.

Production gates:

- target hardware: H100 only, 1-4 GPUs per run for the first optimization pass
- MFU gate: `>=35%` of H100 peak before promotion
- capacity factor: no production config below `1.0`
- dropped assignments: `<=5%`
- zero-kept tokens: exactly `0`

Staged rollout:

| Stage | Goal | Scope | Pass condition |
|---|---|---|---|
| `metadata` | Validate generated configs | all 64 trajectories, no GPU | generator and validator pass |
| `dryrun` | Bridge override sanity | representative dense and MoE rows | commands render with correct metadata |
| `h100_shape_smoke` | Systems shape selection | 16 `(ladder,E)` cells at `K=1` | memory fits and MFU candidate is measurable |
| `h100_routing_gate` | Routing/drop validation | all MoE shapes at `K=200`, `0.5B` target | drop gate and zero-kept gate pass |
| `h100_pilot_a_all_k` | Smallest-scale study pilot | ladder A, all `E` and `K`, first checkpoint | per-language loss and router diagnostics written |
| `h100_pilot_d_endpoints` | Largest-scale endpoint check | ladder D MoE, `K={1,200}`, first checkpoint | largest active scale is launchable |

The early H100 candidate-selection sweep is complete; its standalone selector
has been retired. This section records the original planning process. Current
Stage 1 production uses the reviewed configurations under
`configs/scaling_law/multilingual_moe_{ab_v2,c_v1,d_v1}/` and the launchers in
`multilingual_megatron.experiments.studies.stage1_training`.
See `src/multilingual_megatron/experiments/studies/README.md` for current owners
and historical reproduction instructions.

## Evaluation Outputs

Every checkpoint should write:

- validation loss and perplexity per language
- English loss `L_en`
- anchor loss over stable high-resource anchors present in the active set
- coverage loss over active `K`
- tail loss for low-resource languages at `K=50` and `K=200`
- family, script, and resource-tier averages
- router diagnostics: expert entropy, load imbalance, dropped-assignment rate, zero-kept tokens, router z-loss, per-language expert concentration, and `q(e|t)`

Run metadata must include `ladder`, `E`, `K`, `N_act`, `N_total`,
`D_checkpoint`, `F_checkpoint`, `language_set_id`, and `corpus_manifest_id`.

## Analysis

Fit the full and ablated laws after losses are available:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline.stages.sampling.tools.fit_multilingual_moe_law \
  --input outputs/path/to/checkpoint_losses.csv \
  --output-json outputs/path/to/multilingual_moe_fit.json \
  --holdout E32_K200
```

Slice the fitted law on isoFLOP budgets:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline.stages.sampling.tools.slice_multilingual_moe_isoflops \
  --fit-json outputs/path/to/multilingual_moe_fit.json \
  --run-matrix configs/scaling_law/multilingual_moe_v1/run_matrix.csv \
  --output-json outputs/path/to/isoflop_summary.json \
  --output-csv outputs/path/to/isoflop_rows.csv
```

The key coefficients are `phi_1` and `psi_1`. The main hypothesis is
`phi_1 < 0`, meaning more experts reduce the multilingual capacity penalty. The
held-out condition `(E=32,K=200)` is the most important stress test.

## Implementation Status

Implemented in this repository:

- deterministic language-set freezing for `K={1,16,50,200}`
- machine-readable corpus-manifest skeleton over the `K=200` language universe
- 64-run core matrix generation
- 400 checkpoint compute-point generation
- H100 rollout plan generation with planning GPU-hour estimates
- selector for one locked local H100 config per `(scale,E)`
- analysis scripts for full law, ablation, held-out reporting, isoFLOP slicing, and ATLAS dense-reference multipliers

Remaining before real training:

- replace manifest placeholders with exact dataset revisions and validation splits
- run H100 shape-smoke probes and lock 16 production candidates
- add checkpoint-resume segmented training for token checkpoints and batch-ramp changes
- add concrete per-language validation and router diagnostic logging in training outputs
