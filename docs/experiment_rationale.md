# Massively Multilingual MoE Scaling: First GPU-VM Experiment

## Purpose

This document defines the first compute-controlled experiment series for
massively multilingual dense and MoE decoder-only pretraining in this
repository.

Concrete decisions and paper-to-Bridge implementation mappings are tracked in:

```text
docs/experiment_definitions_and_decisions.md
```

The main research question is:

> Given a fixed compute, memory, and data budget, what MoE configuration and
> multilingual data mixture minimize loss and maximize per-language transfer
> across 200-to-500+ languages?

This first experiment will not answer the full question by itself. Its purpose
is to create a controlled, runnable starting point that keeps the configuration
space small enough to execute while still probing the most important axes:

- active non-embedding parameters
- training tokens
- number of languages
- MoE expansion rate
- routing top-k
- dense versus MoE at matched active compute

The experiment must use the existing Megatron Bridge pipeline rather than a
standalone training path:

```text
sample -> tokenizer_train -> tokenize -> audit -> train -> benchmark -> baseline_eval -> summary
```

## Core Scaling Axes

The intended first-stage axes are:

```text
N_act in {60M, 150M}
K     in {12, 72, 200}
R     in {1, 8, 16, 32}
k     in {1, 2, 4}
D     in {0.5B, 1B, 2B, 4B, 8B, 16B}
```

Where:

- `N_act` is active non-embedding parameter count.
- `K` is number of training languages.
- `R=1` is the dense baseline.
- `R in {8,16,32}` is MoE expansion.
- `k` is routing top-k.
- `D` is cumulative training tokens at checkpoint/evaluation time.

The target maximum training budget per launched run is:

```text
D_max = 16B tokens
```

## Design Rationale

The proposed experiment is a reasonable first scaling-law design because it
separates the largest sources of uncertainty instead of immediately launching a
large model.

The key choices are:

1. Use two active parameter scales first: `60M` and `150M`.
   These are small enough for GPU-VM iteration but large enough to expose dense
   versus MoE behavior beyond toy models.

2. Use nested language sets: `K12 subset K72 subset K200`.
   This makes the language-count axis interpretable. Loss degradation from
   `K=12` to `K=200` can be compared between dense and MoE models.

3. Fix the first sampling policy with smoothing exponent `s=0.3`.
   Sampling strategy is important, but changing it in the first matrix would
   multiply the run count. The first pass should measure architecture effects
   under one clear multilingual mixture policy.

4. Use `R in {1,8,16,32}`.
   This directly probes whether MoE expansion reduces the multilingual coverage
   tax at matched active parameters.

5. Keep `k=1` in the main grid and reserve `k in {2,4}` for a targeted
   ablation.
   This avoids a full top-k factorial explosion while still checking whether
   higher top-k routing changes the result for the strongest MoE settings.

6. Train once to `D_max` and evaluate checkpoints.
   This is more efficient than launching separate jobs for every token budget
   and creates loss curves over `D`.

## Important Constraint

The 32 selected runs to `16B` tokens are not the immediate local PoC launch.
They are the first-stage target after gates pass.

The local GPU-VM PoC should first prove:

- config generation
- parameter matching
- language-mixture generation
- one-step and short smoke training
- checkpoint save and resume
- validation-loss extraction
- router metric extraction
- throughput measurement
- compute estimation

Only then should the 32 selected full runs be launched.

## Language Mixtures

Use nested language sets:

```text
L12 subset L72 subset L200
```

For each `K`, use a fixed alpha-smoothed sampling distribution:

```text
p_l = U_l^s / sum_j U_j^s
s = 0.3
```

Where `U_l` is the number of available unique training tokens for language `l`.

Write mixture files to:

```text
data/language_mixtures/K12_s03.json
data/language_mixtures/K72_s03.json
data/language_mixtures/K200_s03.json
```

For every language and target checkpoint budget `D`, log:

```text
U_l
D_l = p_l * D
r_l = D_l / U_l
```

Do not change the sampling distribution in this first experiment. Flag high
repetition languages in reports rather than retuning the mixture mid-run.

## Architecture Matching

The architecture search must find decoder-only Transformer configurations for:

```text
N_act_target in {60M, 150M, 400M}
```

Only `60M` and `150M` are selected for first pilot launch. `400M` should be
searched now so the next scale is not designed from scratch later.

Use non-embedding active parameters as the matching target:

```text
N_act_nonemb
```

For every candidate, report:

```text
N_act_nonemb
N_total_nonemb
N_total_incl_emb
```

Target tolerance:

```text
abs((N_act_nonemb - N_act_target) / N_act_target) <= 0.03
```

If no valid implementation-backed configuration satisfies `3%`, relax to `5%`
and document why.

Search skeletons over:

```text
L in {8, 10, 12, 16, 20, 24, 28, 32}
d_model in {384, 512, 640, 768, 896, 1024, 1280, 1536}
d_ff / d_model in {2.67, 3, 4}
```

Prefer head dimensions in:

```text
{64, 80, 128}
```

Dimensions must be compatible with the actual Megatron Bridge implementation and
hardware-friendly divisibility constraints.

Parameter counts must come from the actual model implementation. Analytic
formulas may be used only for pre-filtering.

## MoE Parameterization

For a dense FFN hidden size `d_ff`, define the MoE expert hidden size as:

```text
d_expert = ceil(d_ff / k)
```

For MoE expansion `R` and top-k routing, set physical routed experts to:

```text
E_phys = R * k
```

This keeps active FFN capacity per token approximately constant:

```text
k * d_expert ~= d_ff
```

And makes total MoE FFN capacity scale approximately as:

```text
E_phys * d_expert ~= R * d_ff
```

This design makes top-k primarily a routing/granularity variable instead of an
active-compute multiplier.

If the current Megatron Bridge recipe path cannot implement constant-active
top-k in this form, set:

```text
constant_active_topk = false
```

Then recount `N_act` for every `k` and mark those comparisons as not
constant-active.

## Selected Pilot Matrix

### Main Grid

```text
N_act in {60M, 150M}
K     in {12, 72, 200}
R     in {1, 8, 16, 32}
k     = 1
```

This gives:

```text
2 * 3 * 4 = 24 runs
```

### Targeted Top-k Ablation

```text
N_act = 150M
K     in {72, 200}
R     in {16, 32}
k     in {2, 4}
```

The matching `k=1` runs are already in the main grid, so this adds:

```text
1 * 2 * 2 * 2 = 8 runs
```

### Selected First-Stage Pilot

```text
24 + 8 = 32 selected full runs
```

All selected runs target:

```text
D_max = 16B tokens
```

### Full Budgeting Manifest

The full first-stage factorial over all top-k values for MoE is:

```text
2 * 3 * (1 + 3 * 3) = 60 runs
```

Generate all 60 rows in `configs/run_manifests/manifest_pilot.csv`, but mark the non-selected
rows as:

```text
launch=false
```

## Local GPU-VM PoC Subset

Before the 32 full runs, run a smaller local proof set:

```text
N_act in {60M, 150M}
K     in {12, 200}
(R,k) in {(1,1), (8,1), (16,1), (32,1)}
```

This is 16 candidate smoke rows. The minimum launch gate should require at
least one successful run for each architecture type:

```text
dense
MoE-8
MoE-16
MoE-32
```

For local smoke, use a much smaller token budget than `16B`, for example:

```text
D_smoke in {10M, 50M}
```

The exact smoke token budget should be chosen from measured local throughput.

## Checkpoints And Evaluation

For full selected runs, train once to:

```text
D_max = 16B
```

Save and evaluate at:

```text
0.5B, 1B, 2B, 4B, 8B, 16B tokens
```

At each checkpoint, collect:

- validation cross-entropy per language
- tokenizer-normalized loss, preferably bits-per-byte or equivalent
- macro-average across languages
- macro-average across language clusters/families
- router entropy per language
- expert load distribution
- `P(e | language)`, expert distribution conditioned on language
- token drop rate, if token dropping is enabled
- load-balancing loss or auxiliary-loss-free routing statistics

The first implementation may start with validation loss and router/load metrics.
Benchmark expansion can follow once checkpoint export and evaluation are stable.

## Training Defaults

Use one fixed tokenizer, one fixed sequence length, and one fixed data pipeline
across all selected runs.

Defaults:

```text
sequence_length = 2048
D_max = 16B
precision = bf16 if supported, otherwise fp16
```

Use the same optimizer family for dense and MoE. Unless a better validated
Megatron Bridge recipe already exists, use AdamW:

```text
beta1 = 0.9
beta2 = 0.95
weight_decay = 0.1
gradient_clipping = 1.0
```

Use a token-based learning-rate schedule:

```text
warmup: first 2% of D_max
constant: until 90% of D_max
decay: final 10%, down to 10% of peak learning rate
```

Initial peak learning rates to test in smoke runs:

```text
eta_60M  = 6e-4
eta_150M = 4e-4
eta_400M = 3e-4
```

If loss diverges or router load collapses during smoke runs, reduce peak
learning rate by `2x` and document the change.

## Compute Estimation

Use the dense-equivalent training FLOP estimate:

```text
C_theory ~= 6 * N_act * D
```

For one full `16B` token run:

```text
C_60M  = 6 * 60M  * 16B = 5.76e18 FLOPs
C_150M = 6 * 150M * 16B = 1.44e19 FLOPs
```

For the selected 32-run first-stage pilot:

```text
12 * C_60M + 20 * C_150M = 3.5712e20 FLOPs
```

For the full 60-run factorial:

```text
30 * C_60M + 30 * C_150M = 6.048e20 FLOPs
```

These are only theoretical dense-equivalent estimates. They must be replaced by
measured throughput estimates before launch:

```text
h_wall = D_max / (T_tok_s * 3600)
h_GPU  = n_GPU * h_wall
```

For each run, write:

```text
run_id
N_act
K
R
k
D_max
N_total
T_tok_s
h_wall
h_GPU
C_theory
config_path
```

## Throughput Benchmarking

Before launching full runs, benchmark representative configurations:

```text
N_act in {60M, 150M}
(R,k) in {(1,1), (8,1), (16,1), (32,1)}
```

Plus targeted top-k benchmark rows:

```text
N_act = 150M
(R,k) in {(16,2), (16,4), (32,2), (32,4)}
```

Language count does not materially change model FLOPs, but it can affect
dataloader overhead. Therefore:

1. Run synthetic-token throughput benchmarks for all representative model
   configs.
2. Run at least one real-dataloader benchmark for:

```text
K = 200
N_act = 150M
R = 32
k = 1
```

Each benchmark must include forward pass, backward pass, gradient accumulation,
optimizer step, distributed communication, and MoE communication where
applicable.

Benchmark protocol:

```text
50 warmup optimizer steps
200 timed optimizer steps
```

If compilation or startup overhead is large, exclude it from the timed region
and report it separately.

Record:

- global tokens/sec
- tokens/sec/GPU
- step time
- max GPU memory allocated
- achieved dense-equivalent TFLOP/s/GPU
- MoE communication overhead, if available
- dataloader wait time, if available

## Required Repository Artifacts

Before full training launch, the agent must write:

```text
docs/experiment_rationale.md
configs/run_manifests/manifest_pilot.csv
configs/generated/
reports/parameter_matching.csv
reports/throughput_benchmarks.csv
reports/compute_estimates.csv
data/language_mixtures/K12_s03.json
data/language_mixtures/K72_s03.json
data/language_mixtures/K200_s03.json
```

Generated training configs should live under:

```text
configs/generated/
```

Parameter accounting should live at:

```text
reports/parameter_matching.csv
```

Throughput benchmark results should live at:

```text
reports/throughput_benchmarks.csv
```

Compute estimates should live at:

```text
reports/compute_estimates.csv
```

## Intended Commands

The following commands define the desired interface. They may be implemented as
new scripts or mapped onto existing `multilingual_megatron` package entrypoints if that keeps
the repo cleaner.

```bash
python scripts/search_architectures.py \
  --targets 60000000 150000000 400000000 \
  --tolerance 0.03 \
  --output reports/parameter_matching.csv

python scripts/generate_run_manifest.py \
  --targets 60000000 150000000 \
  --languages 12 72 200 \
  --expansion-rates 1 8 16 32 \
  --main-topk 1 \
  --ablate-topk 2 4 \
  --ablate-target-nact 150000000 \
  --ablate-k 72 200 \
  --ablate-expansion-rates 16 32 \
  --dmax 16000000000 \
  --checkpoints 500000000 1000000000 2000000000 4000000000 8000000000 16000000000 \
  --output configs/run_manifests/manifest_pilot.csv

python scripts/benchmark_throughput.py \
  --manifest configs/run_manifests/manifest_pilot.csv \
  --representative-only true \
  --output reports/throughput_benchmarks.csv

python scripts/estimate_compute.py \
  --manifest configs/run_manifests/manifest_pilot.csv \
  --throughput reports/throughput_benchmarks.csv \
  --output reports/compute_estimates.csv
```

Only after reports exist and launch gates pass:

```bash
python scripts/launch_trainings.py \
  --manifest configs/run_manifests/manifest_pilot.csv \
  --only-launch-selected true
```

## Launch Gate

Do not launch full training unless all of the following are true:

1. All selected configs match `N_act` within tolerance.
2. All selected configs fit in GPU memory with the intended global token batch.
3. Throughput benchmarks have completed and are written to disk.
4. Compute estimates have been generated.
5. One short smoke run per architecture type has completed without loss
   divergence: dense, MoE-8, MoE-16, MoE-32.
6. Router load is not collapsed in the MoE smoke runs.
7. Checkpoint saving and validation evaluation have been tested at least once.
8. The real-dataloader benchmark for the heaviest `K=200`, `150M`, `R=32`,
   `k=1` representative case has passed.
9. The selected run list has been reviewed against available GPU-hours.

## Rejected Alternatives

### Full factorial immediately

Rejected for the first launch. The full matrix over both sizes, all language
counts, all MoE expansion rates, and all top-k values is already 60 runs before
adding tokenizer, optimizer, sampling, or learning-rate variants. This would
make root-cause analysis difficult and would spend compute before proving the
pipeline.

### Tune language sampling in the same experiment

Rejected for the first launch. Language sampling is central, but adding multiple
sampling exponents or mixture policies would multiply the run count. The first
experiment fixes `s=0.3` and records repetition ratios so a later experiment can
modify the mixture with evidence.

### Launch only MoE without dense baselines

Rejected. The scientific claim is whether MoE reduces the multilingual coverage
tax under matched active compute. Dense baselines are required for every `N_act`
and `K`.

### Match total parameters instead of active non-embedding parameters

Rejected for the main comparison. MoE total parameters are intentionally larger
because expansion is the experimental axis. Active non-embedding parameters are
the fair compute target. Total parameters are still reported because memory and
serving cost matter.

### Treat top-k as a full factorial axis from the start

Rejected. Top-k is important, but the first pass should avoid multiplying every
MoE run by three. The targeted top-k ablation focuses on `150M`, `K in {72,200}`,
and `R in {16,32}` where routing behavior is most likely to matter.

### Use separate jobs for every token checkpoint

Rejected. Train each selected run once to `D_max` and checkpoint/evaluate at
token milestones. This is cheaper and gives consistent learning curves.

## Remaining Questions Before Implementation

These questions must be answered or converted into explicit defaults before the
first local PoC run:

1. Which tokenizer is the fixed tokenizer for all runs?
   The default should likely be the current tokenizer-aware Bridge path, but the
   exact tokenizer ID and vocab size must be fixed before parameter matching.

2. Which exact 12, 72, and 200 language sets should be used?
   They must be nested and should come from existing repo language maps where
   possible.

3. What is the source of `U_l` unique-token counts?
   FineWeb2 availability can seed this, but final mixture files need counts that
   match the actual sampled corpus release.

4. Can the current Bridge recipe implement `d_expert = ceil(d_ff / k)` and
   `E_phys = R * k` for constant-active top-k?
   If not, `constant_active_topk=false` must be documented for top-k runs.

5. What local GPU budget is available for PoC?
   The smoke `D_smoke` and representative benchmark set should be selected from
   measured throughput, not guessed.

6. Which validation-loss path is authoritative?
   The summary stage must extract per-language validation loss from Bridge logs
   or evaluation artifacts before full runs are useful.

7. Which router metrics are already exposed by Megatron Bridge for the selected
   MoE implementation?
   Missing metrics must be added before claiming language-conditioned expert
   specialization.

8. What global batch size is feasible at sequence length 2048 for the heaviest
   `150M`, `R=32`, `k=1` run?
   This should be decided by throughput and memory benchmarks.

9. Should token dropping be disabled for the first pass?
   Disabling token drop makes loss comparisons cleaner; enabling it may be
   necessary for throughput or stability. The choice must be fixed.

10. What is the minimum successful PoC before launching the 32 full runs?
    Recommended minimum: manifest generation, language mixtures, parameter
    matching, one dense smoke, one MoE smoke for each expansion rate, checkpoint
    save/eval, router metric extraction, throughput benchmark, and compute
    estimate.

## First Scientific Deliverable

After the first selected runs complete, fit preliminary scaling curves of the
form:

```text
L_l = c_l
    + A_l * N_act^(-alpha_l)
    + B_l * D^(-beta_l)
    + G_l * K^(rho_l)
    + H_l * R^(-eta_l)
```

Compare dense versus MoE using:

```text
Delta L_l(K,R) = L_l_dense(K) - L_l_MoE(K,R)
```

The primary scientific test is whether MoE reduces the multilingual coverage
tax:

```text
rho_l_MoE < rho_l_dense
```

Equivalently: does loss degradation from `K=12` to `K=200` become smaller for
MoE than for dense models at matched `N_act` and `D`?

## Final Launch Plan

The intended sequence is:

1. Generate nested language mixtures and repetition reports.
2. Search implementation-backed architecture candidates for `60M`, `150M`, and
   `400M`.
3. Generate all 60 manifest rows and mark the selected 32 with `launch=true`.
4. Generate Megatron Bridge configs under `configs/generated/`.
5. Run local smoke jobs with small `D_smoke`.
6. Run representative synthetic throughput benchmarks.
7. Run one representative real-dataloader benchmark at `K=200`, `150M`,
   `R=32`, `k=1`.
8. Generate compute estimates.
9. Review gates and select the actual local PoC subset.
10. Launch only the gated pilot subset first.
11. Expand to the 32 full selected runs only after PoC evidence supports it.
