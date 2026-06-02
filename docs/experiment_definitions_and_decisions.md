# Experiment Definitions And Decisions

This file records the current concrete choices for the first massively
multilingual MoE scaling PoC. It complements `docs/experiment_rationale.md`.

## Current Status

Most conceptual choices are now defined. The remaining work is mostly
implementation verification:

- generate language mixtures from existing repo language maps
- generate the run manifest
- search/count implementation-backed model shapes
- verify exact Bridge MoE config support
- run local H100 throughput and smoke probes
- generate the first plots and estimates

## Fixed Decisions

### Language Sets

Use the existing nested language groupings for now:

```text
configs/language_groupings/12_languages_grouping.json
configs/language_groupings/72_languages_grouping.json
configs/language_groupings/200_languages_grouping.json
```

Current counts:

```text
K12:  12 languages, 4 groups
K72:  72 languages, 10 groups
K200: 200 languages, 11 groups
```

This can be revisited later, but the first PoC should not spend time designing
new language sets.

### Unique-Token Counts

Use the FineWeb2 language distribution as the first proxy for available
language mass:

```text
data_prep/base_data/fineweb2-language-distribution.csv
```

These counts are acceptable for initial mixture weights and repetition-risk
estimates. Later, replace them with sampled-corpus audit counts.

### Corpus Source

Use real sampled FineWeb2 data, not synthetic data, for the PoC data path.

Synthetic-token benchmarking is still useful for model throughput isolation, but
at least one representative benchmark must use the real `K=200` dataloader.

### Hardware

Target one local H100 GPU for the first PoC.

This means:

- no expert parallelism for the first local runs
- MoE experts live on the same GPU
- throughput and memory are the immediate constraints
- multi-GPU all-to-all behavior is out of scope for the first local PoC

### Smoke Budget

Use:

```text
D_smoke = 50M tokens
```

The implementation may still start with a very short step smoke before the
50M-token smoke, but `50M` is the first meaningful local token-budget target.

### Language Sampling

Use fixed smoothing exponent:

```text
s = 0.3
p_l = U_l^s / sum_j U_j^s
```

Write:

```text
data/language_mixtures/K12_s03.json
data/language_mixtures/K72_s03.json
data/language_mixtures/K200_s03.json
```

For each language and checkpoint token budget, log:

```text
U_l
D_l = p_l * D
r_l = D_l / U_l
```

Flag high repetition. Do not adjust sampling in the first PoC.

## Tokenizer Findings

The relevant scaling-law papers do not all use the same tokenizer:

| Paper | Tokenizer choice | Notes |
| --- | --- | --- |
| ATLAS | 64k SentencePiece vocabulary | Also analyzes multilingual-vocabulary tax and vocabulary-insensitive loss. |
| He et al., Scaling Laws for Multilingual Language Models | `cl100k_base` | Uses family-level multilingual scaling over 23 languages. |
| Scaling Laws for Fine-Grained MoE | GPT-2 tokenizer | English C4 setting, not multilingual-specific. |
| Joint MoE Scaling Laws | GPT-2 tokenizer, vocab 50,257 | English FineWeb-Edu setting, Switch MoE. |

### Tokenizer Decision For This PoC

Use one fixed multilingual tokenizer for all dense and MoE runs:

```text
tokenizer_id = multilingual_sp_unigram_64k_k200_s03
mode = train_unigram
vocab_size = 64000
model_vocab_size = 64000
training_data = K200_s03 sampled FineWeb2 corpus
tokenizer_type = HuggingFaceTokenizer-compatible saved tokenizer
```

Rationale:

- ATLAS is the most directly relevant multilingual scaling-law reference and
  uses a 64k SentencePiece vocabulary.
- GPT-2 is used by the MoE scaling papers, but those are English-only scaling
  studies. GPT-2 would be a poor primary tokenizer for 200-language
  multilingual loss comparisons.
- He et al. uses `cl100k_base`, but the current repo has a validated path for
  training Hugging Face-compatible BPE/Unigram tokenizers from sampled shards;
  direct `tiktoken` support should not block the PoC.
- A fixed tokenizer trained once on `K200` keeps `K12`, `K72`, and `K200`
  comparable while avoiding per-K tokenizer confounds.

Optional later ablations:

- GPT-2 tokenizer for direct English-MoE-paper compatibility.
- `cl100k_base`-style tokenizer if a stable Megatron Bridge-compatible path is
  added.
- 128k byte-level BPE if tokenizer fertility is too poor at 64k.

## MoE Paper Configuration Findings

### Fine-Grained MoE Paper

The fine-grained MoE paper uses:

- decoder-only Transformers
- C4 data
- GPT-2 tokenizer
- sequence length 2048
- AdamW, weight decay 0.1
- mixed precision
- high precision attention and router
- Expert Choice routing
- group size 256 for autoregressive compatibility
- expansion rate `E`, often fixed at `64` in the main study
- granularity `G = d_ff / d_expert`
- number of experts `N_expert = G * E`
- constant active parameters by routing each token to `G` granular experts

The paper's key idea is:

```text
d_expert = d_ff / G
top_k = G
num_experts = E * G
active FFN capacity ~= d_ff
total FFN capacity ~= E * d_ff
```

Our earlier notation maps as:

```text
R = E
k = G
E_phys = R * k
d_expert = ceil(d_ff / k)
```

### Joint MoE Scaling Laws Paper

The Joint MoE paper uses:

- decoder-only Transformers
- FineWeb-Edu data
- GPT-2 tokenizer with vocabulary 50,257
- Switch MoE layers
- top-1 routing
- router z-loss `0.001`
- load-balancing loss `0.01`
- SwiGLU activation
- expert hidden size `3 * d_model`
- mixed precision
- high precision attention, RoPE, and router
- batch-size ramp-up from 64K to 128K after 0.5B tokens, then to 256K after 1B
  tokens
- learning-rate scaling that decreases with active non-embedding parameters and
  number of experts:

```text
LR(N_act_nonemb, E) = exp(8.39 - 0.81 * ln(N_act_nonemb) - 0.25 * ln(E))
```

The paper's parameter-count approximation is:

```text
N_total = 2 * d_model * d_vocab + (4 + 9E) * N_blocks * d_model^2
N_act   = 2 * d_model * d_vocab + 13 * N_blocks * d_model^2
```

It commonly uses:

```text
N_blocks = N_heads = d_model / 64
```

## Megatron Bridge Feasibility

### Supported Now

The current Bridge/Megatron stack supports the main knobs needed for a runnable
approximation:

```text
num_moe_experts
moe_ffn_hidden_size
moe_layer_freq
moe_router_topk
moe_router_load_balancing_type
moe_aux_loss_coeff
moe_z_loss_coeff
moe_token_dispatcher_type
expert_model_parallel_size
expert_tensor_parallel_size
```

Therefore, Bridge can represent the constant-active top-k design as:

```text
num_moe_experts = R * k
moe_router_topk = k
moe_ffn_hidden_size = ceil(d_ff / k)
moe_layer_freq = 1
```

This should be implementation-counted before launch, but the required config
fields exist.

### Not Exact Yet

The fine-grained MoE paper uses Expert Choice routing. The current repo path
does not expose an Expert Choice router for the generic GPT MoE recipe.

Therefore, for the first PoC:

```text
expert_choice_routing = false
bridge_routing = topk_token_choice
constant_active_topk = intended_true_but_verify_by_parameter_count
```

This is a close architectural approximation to the granularity idea, but it is
not an exact reproduction of the Fine-Grained MoE routing algorithm.

### Joint MoE Approximation

For the Joint MoE baseline-like setting, Bridge can approximate the paper with:

```text
moe_router_topk = 1
moe_router_load_balancing_type = aux_loss
moe_aux_loss_coeff = 0.01
moe_z_loss_coeff = 0.001
activation = SwiGLU
moe_ffn_hidden_size = 3 * d_model
```

This is the closest first-pass Bridge implementation of Switch-style MoE.

For the multilingual scaling experiment, use this as the default MoE family,
then add fine-grained `k in {2,4}` via `moe_ffn_hidden_size = ceil(d_ff/k)` and
`num_moe_experts = R*k`.

## Initial Model Config Defaults

Use decoder-only GPT-style models with:

```text
position_embedding_type = rope
normalization = RMSNorm or LayerNorm, to be fixed by implementation support
activation = SwiGLU for main MoE/dense matched family
seq_length = 2048
precision = bf16 on H100
dropout = 0.0
share_embeddings_and_output_weights = true unless implementation requires otherwise
```

For the first implementation, prefer one architecture family for both dense and
MoE:

```text
family = switch_swiglu_gpt
```

This avoids mixing Qwen/Gemma/Nemotron/Kimi architecture differences into the
first scaling-law experiment.

## Health Metrics

Track these as the minimum useful health signals.

### Training Health

- training loss
- validation loss
- loss slope over recent steps
- gradient norm
- learning rate
- skipped/NaN/inf step count
- tokens seen
- checkpoint write success
- resume success

### System Health

- global tokens/sec
- tokens/sec/GPU
- step time
- dataloader wait time if available
- max GPU memory allocated
- GPU utilization if available
- dense-equivalent TFLOP/s/GPU

### MoE Router Health

- load-balancing loss
- z-loss
- router entropy
- per-expert token counts
- expert load coefficient of variation
- fraction of inactive experts
- token drop rate if token dropping is enabled
- `P(expert | language)` for language-conditioned routing
- per-language router entropy

### Multilingual Health

- validation cross-entropy per language
- bits-per-byte or byte-normalized loss per language
- macro-average over languages
- macro-average over language groups/families
- repetition ratio by language
- missing/empty language flags

## Open Technical Checks

These are not conceptual blockers, but they must be verified before launch:

1. Confirm `train_unigram` can train and save a Bridge-compatible 64k tokenizer
   on the sampled K200 FineWeb2 corpus in the intended environment.
2. Confirm the generated Bridge recipe can set `moe_z_loss_coeff=0.001`.
3. Confirm `moe_ffn_hidden_size=ceil(d_ff/k)` works for `k in {2,4}` without
   hidden divisibility failures.
4. Confirm the selected dense and MoE shapes match `60M` and `150M` active
   non-embedding parameters within tolerance using actual model construction.
5. Confirm the one-H100 memory envelope at sequence length 2048.
6. Confirm router/load metrics are emitted to logs or add extraction hooks.
7. Confirm per-language validation loss can be computed from the tokenized
   language shards.

## Next Implementation Outputs

The next implementation pass should produce these files:

```text
data/language_mixtures/K12_s03.json
data/language_mixtures/K72_s03.json
data/language_mixtures/K200_s03.json
configs/run_manifests/manifest_pilot.csv
reports/parameter_matching.csv
reports/throughput_benchmarks.csv
reports/compute_estimates.csv
configs/generated/
```

The first nice plots should come from no-GPU and short-GPU outputs:

- language sampling weights by K
- repetition-risk heatmap by language and checkpoint budget
- full 60-row manifest grid with selected rows highlighted
- parameter matching error by candidate
- theoretical compute by run
- measured throughput by `(N_act, R, k)`
- estimated wall time and GPU-hours by run
- smoke loss curves
- expert load/entropy plots

