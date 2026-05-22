# Main Research Question

## Thesis-Level Question

Given a fixed compute, memory, and data budget, what MoE configuration and
multilingual data mixture minimize loss and maximize per-language transfer
across 200-to-500+ languages?

## Operational Question

How should we jointly choose model scale, active parameters, total experts,
top-k routing, expert granularity, token budget, and language-family sampling
ratios so that a massively multilingual MoE trains better than a dense model
under the same hardware and compute constraints?

## Axes Combined In This Question

- Model scale: total parameters, active parameters, non-embedding parameters.
- MoE structure: number of experts, expert size, expert granularity, top-k, and
  routing/load-balance policy.
- Training budget: total tokens, tokens per parameter, optimizer steps,
  GPU-hours, and wall-clock time.
- Hardware constraint: memory footprint, throughput, expert parallelism, and
  practical H100/cluster limits.
- Multilingual mixture: language-family sampling ratios, low-resource
  upsampling caps, English/capability-anchor share, and source quality.
- Transfer behavior: which languages help each other, which interfere, and how
  this changes as more languages are added.
- Baseline comparison: whether the MoE beats a dense model at matched compute,
  matched active parameters, and matched data.

## Why This Is The Right Main Question

This combines the key scaling-law questions into one decision problem:

- Chinchilla-style scaling asks how to balance model size and token budget.
- MoE scaling asks how to balance active parameters, total parameters, experts,
  top-k routing, memory, and compute.
- Multilingual scaling asks how to allocate data across language families.
- Transfer scaling asks whether adding languages helps or hurts each language.
- Data-constrained scaling asks how far low-resource repetition can go before it
  stops helping.
- Systems scaling asks which configuration is actually trainable within the
  available hardware budget.

The big model should only be configured after smaller scaling probes give
evidence for these axes.

