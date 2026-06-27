# Stage 1 Batch Policy Decision

Date: 2026-06-27

## Decision

Stage 1 production runs use one shared token-based global-batch policy across
all A-D ladders, expert counts `E={1,4,16,32}`, and language counts
`K={1,16,50,200}`. Global batch size is not selected independently per row for
MFU.

With sequence length `2048`, use the following ramp:

| Token position in a trajectory | Global batch tokens | Megatron `global_batch_size` |
| --- | ---: | ---: |
| `<0.5B` tokens | `64K` | `32` sequences |
| `0.5B-1B` tokens | `128K` | `64` sequences |
| `>1B` tokens | `256K` | `128` sequences |

This applies equally to the A/B short horizons and to longer C/D training. For
C/D and optional `64B`, `96B`, or `128B` extensions, the run stays at
`256K` tokens per optimizer step after the first `1B` tokens unless a new
recipe-wide batch policy is explicitly approved.

## Rationale

The Stage 1 scaling law is meant to estimate loss as a function of
`N_act`, `D`, `E`, and `K`. The thesis proposal states that these are the only
intended variables and that other design choices are fixed to reduce
confounding effects. Global batch size changes the optimizer update count,
gradient-noise scale, and learning-rate schedule interaction, so it should be a
controlled recipe variable rather than a per-row throughput knob.

The current H100 calibration winners used different row-specific GBS values
because those runs were systems/MFU probes. That is valid for estimating
throughput and memory, but it is not the cleanest final recipe for scaling-law
loss observations. For production Stage 1, keep global batch comparable and use
microbatch size, gradient accumulation, and parallelism to make each row fit.

## How To Apply It

Megatron Bridge `global_batch_size` is measured in sequences. With
`seq_length=2048`:

```text
global_batch_tokens = global_batch_size * 2048
```

For a given row:

```text
global_batch_size = micro_batch_size * data_parallel_size * gradient_accumulation_steps
```

Production profiles should enable the policy explicitly under
`training.train`:

```json
"batch_policy": {
  "enabled": true,
  "mode": "token_ramp",
  "target_global_batch_size": 128,
  "schedule": [
    {"start_tokens": 0, "end_tokens": 500000000, "global_batch_size": 32},
    {"start_tokens": 500000000, "end_tokens": 1000000000, "global_batch_size": 64},
    {"start_tokens": 1000000000, "end_tokens": 0, "global_batch_size": 128}
  ]
}
```

Allowed systems tuning:

- Tune `micro_batch_size` per row to fit memory and improve utilization.
- Tune gradient accumulation to recover the fixed GBS.
- Tune tensor/expert/data parallelism when needed for memory or communication.
- Keep the token-based LR/warmup/cooldown schedule tied to tokens, not raw step
  count.

Not allowed for the main Stage 1 fit unless declared as a new recipe-wide
policy:

- Choosing larger GBS only for hard or efficient rows.
- Letting E32 use larger GBS than E1/E4/E16 to improve MFU.
- Letting C/D use larger GBS only because the model is larger.
- Changing top-k, capacity/drop policy, tokenizer, sequence length, data mix, or
  language sampling to win throughput.

## C/D And Long-Horizon Runs

C and D do not receive a special larger batch by default. They follow the same
trajectory-position rule:

- train from `0` to `0.5B` at `GBS=32`;
- resume from `0.5B` to `1B` at `GBS=64`;
- resume from `1B` onward at `GBS=128`.

Most C/D compute therefore happens at `GBS=128`. If this creates inefficient
utilization, optimize `micro_batch_size`, gradient accumulation fusion, MoE
fusions, dispatcher/parallelism, and memory headroom while keeping the effective
global batch fixed.

If later evidence shows that `GBS=128` is scientifically or operationally too
small for late C/D training, the only acceptable production change is a
predeclared recipe-wide extra ramp stage, for example `>8B -> 512K` tokens. That
would need short loss/optimization validation and would apply consistently to
all comparable Stage 1 rows, not only to selected configurations.

## Evidence

Local thesis/spec evidence:

- `external/research/master_thesis/proposal/sections/experimental_setup_appendix.tex`
  states that Stage 1 varies only active model size, training tokens, expert
  count, and language count; other design choices are fixed.
- `external/research/master_thesis/proposal/sections/goals.tex` repeats that
  optimizer setup and evaluation protocol are controlled factors.
- `external/research/master_thesis/docs/research_extraction/training_recipe_space.md`
  says to keep global batch size and learning-rate schedule comparable across
  recipes and to log global batch size in tokens.
- `external/research/master_thesis/docs/research_extraction/multilingual_moe_scaling_agent_handoff.md`
  and `docs/multilingual_moe_scaling_study.md` already encode the
  `64K -> 128K -> 256K` token batch ramp.
- `src/multilingual_megatron/experiments/thesis/generate_thesis_scaling_manifest.py`
  already implements this ramp in `BATCH_RAMP`.

Related research:

- Hoffmann et al. (Chinchilla) use scaling-law methodology in which compute
  points are interpreted through fixed training recipes and token budgets:
  https://arxiv.org/abs/2203.15556
- Joint MoE Scaling Laws is the closest MoE scaling reference and studies
  active parameters, data, and expert count under fixed compute/memory
  comparisons: https://arxiv.org/abs/2502.05172
- ATLAS motivates the multilingual language-count axis and fixed-compute
  multilingual scaling comparisons: https://arxiv.org/abs/2510.22037
- Batch-size-specific scaling work shows that global batch size itself affects
  convergence/generalization, so treating it as an uncontrolled systems knob
  would confound the loss fit: https://arxiv.org/abs/2412.01505

## Certainty And Remaining Uncertainty

Clear decision:

- The final Stage 1 scaling-law fit should not use independently optimized
  row-specific GBS values.
- A shared token-based GBS policy is the defensible choice because the study
  claims only `N_act`, `D`, `E`, and `K` are varied.
- Microbatch can vary as a systems implementation detail as long as the
  effective global batch follows the shared policy.

Remaining uncertainties before production launch:

- The current highest-MFU H100 locks were measured with row-specific GBS. We
  need a short fixed-GBS confirmation matrix to update throughput and memory
  estimates for the production policy.
- The training launcher must support segmented resume at `0.5B` and `1B`
  token boundaries, or an equivalent token-aware batch-ramp mechanism.
- The LR schedule and cooldown/readout forks must be token-based so that the
  batch ramp changes step count without changing the intended token schedule.
- If C/D at `GBS=128` are much less efficient, a larger late-batch ramp can be
  studied, but only as a recipe-wide ablation before being promoted.
