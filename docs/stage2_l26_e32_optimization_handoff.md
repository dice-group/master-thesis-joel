# L26/E32 MoE optimization handoff

## Current decision

The frozen Stage-1 L26/E32 Switch-style MoE baseline has a sealed systems
winner: **204,920.07 aggregate tokens/s** and **17.8445% logical 6N MFU** on
eight H100s. It uses BF16 with ordinary FP32 Adam state, GBS128, MBS8,
TP1/PP4/CP1/EP2/ETP1, dense-DP2/expert-DP1, the
`Et*6|t*7|t*7|t*6L` layout, standard all-to-all dispatch, Transformer Engine
operation fusion, and selective `core_attn` recomputation.

This is an accepted **unprofiled 768-step** late window (iterations 648--768),
not a production authorization. It has 0.635% late-window spread, 9.977 GiB
headroom, finite loss/gradients, and zero skips, NaNs, or token drops.

## Configuration map

The committed-style bundle is `configs/stage2/l26_e32/`:

- `architecture_stage1_l26_e32_v1.json`: frozen scaling-law model contract.
- `runtime_otus_h100_v1.json`: two-node H100 runtime and launcher guardrails.
- `optimization_base_v1.json`: campaign provenance, acceptance policy, and
  preserved decisions.
- `winner_pp4_ep2_mbs8_v1.json`: exact accepted system configuration, metrics,
  receipt hashes, and non-promotion boundary.
- `production_merlin_phase2_v1.json`: fail-closed handoff to the materialized
  K200 production plan; it does not submit a job.

The complete historical controller campaign remains at
`configs/scaling/otus_l26_e32_iterative_mfu_v2.json` because the controller
regression suite exercises its phase and launcher contracts. The compact Stage
2 bundle is the reviewed result authority. Superseded narrative and sealed-copy
records are archived under Git history and are intentionally absent from the
working tree.

## What produced the accepted result

- The measured PP4/EP2 layout replaced the historical PP1/EP8 control while
  preserving the model, optimizer, tokenizer, K200 mixture, and GBS128.
- MBS8, the balanced pipeline layout, TE operation fusion, standard all-to-all,
  and selective attention recomputation were retained because the 768-step
  unprofiled run met the complete health and plateau gates.
- The result is a systems configuration, not a scientific-model amendment.

## Negative results and evidence boundaries

- `model.batch_p2p_sync=false` reached a single 18.0877% MFU observation but
  improved only 1.36%; it failed the predeclared 2% promotion threshold.
- Attention-only CUDA-graph capture was healthy, but its 24-step startup and
  capture window is diagnostic-only, not a throughput or MFU promotion.
- Do not use profiled, short, altered-GBS, or altered-schedule observations as
  production evidence. New dispatcher work requires its own matched, unprofiled
  confirmation campaign.

## Lessons and guardrails

- Preserve Slurm's binary directory in `PATH` when using `--export=NIL`; the
  absence of `srun` is a launcher-environment failure, not a model failure.
- Use late unprofiled windows for throughput/MFU decisions. Require finite loss
  and gradients, zero skipped/NaN/drop counters, enough memory headroom, and
  repeated confirmation within 3%.
- Treat a gain below 2% as non-promoted even if its single observation is the
  numerical maximum.
- Keep topology, MBS, dispatcher, overlap, fusion, recomputation, and runtime
  changes separate from architecture, routing, optimizer, data, schedule, and
  evaluation semantics.

## Production handoff

The law-aligned K200 endpoint is 68,682,776,576 executable tokens. Scientific
readouts are at 25%, 50%, 75%, and final; the exact physical 500-H100-hour
checkpoint remains deliberately unresolved until GBS32/64/128 ramp and
checkpoint-cycle measurements are recorded.

Before launch, require the two GBS128 confirmations, ramp and checkpoint/resume
receipts, fresh K200/tokenizer hashes, materialized-profile dry runs, and
explicit approval. The reservation plan intentionally does not pre-submit the
long trunk or cooldown before those gates freeze the 500-hour readout.

## Preserved evidence

- Accepted receipt:
  `outputs/pipeline_runs/h100_stage2_baseline_allocation_2349063_v1/iterative_mfu_v2/stage3_to_stage2_layout_control768/metrics.json`.
- Effective-phase SHA-256:
  `e3667027bf3b434c1ecd6547265a216b5cfc959ee182d35e4b079bf78c069964`.
- Metrics SHA-256:
  `a14cdbf6b1bf78b7640416ffbb6ac4f693d6db42f5ab958e5cffbd82583adc08`.
- Archived detailed ledger: Git ref `recovery/pre-reset-untracked-20260811`.
- Archived sealed source record: commit
  `550f2a0c5ffb0cecdacfd1675cd07b2d74910c1d`.
- Bridge commit: `f79fe71e2093e65db3917d9e2ebed66456d4a3f2`.
- Megatron-LM commit: `d0b3b775498a8ae6870075f1a5fc32bc260aa1b3`.
