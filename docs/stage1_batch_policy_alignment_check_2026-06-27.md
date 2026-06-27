# Stage 1 Batch Policy Alignment Check

Date: 2026-06-27

This note checks the currently implemented Stage 1 experiment machinery against
the Stage 1 batch-size decision in
`docs/stage1_batch_policy_2026-06-27.md`.

## Decision To Align With

Stage 1 production training must use one shared token-position batch schedule
for all A-D ladders, expert counts, and language counts:

| Token position | Global batch tokens | Megatron GBS at seq=2048 |
| --- | ---: | ---: |
| `<0.5B` | 64k | 32 |
| `0.5B-1B` | 128k | 64 |
| `>1B` | 256k | 128 |

Micro batch size may be tuned for systems efficiency, but the effective global
batch size must follow this schedule. Row-specific GBS choices from H100
calibration are systems evidence, not final production recipes unless they are
confirmed under this schedule.

## Current Alignment Status

The core train-path repository code is now aligned for Stage 1 segmented
training:

- The thesis scaling manifest generator already encodes the ramp as
  `BATCH_RAMP` in
  `src/multilingual_megatron/experiments/thesis/generate_thesis_scaling_manifest.py`.
- Generated scaling-law manifests under
  `configs/scaling_law/multilingual_moe_v1/` already include a
  `training.batch_schedule` with GBS 32, 64, and 128.
- `src/multilingual_megatron/pipeline/stages/training/batch_policy.py`
  defines the shared token-ramp policy and the segment/step/token mapping.
- `src/multilingual_megatron/pipeline/stages/training/planner.py`
  materializes a policy-enabled run as one logical parent run with per-segment
  Bridge commands. Each segment uses the correct GBS/MBS, saves at the segment
  boundary, and later segments resume optimizer/RNG state from the previous
  segment.
- Training calibration now probes the plateau target GBS, currently `128`, and
  disables the segmented runner for short calibration probes.
- Cooldown/readout resolves checkpoint horizons against segmented training
  metadata instead of assuming one static GBS for the whole run.
- Checkpoint conversion and final-loss extraction read segmented-run metadata
  so downstream stages can still treat the segmented training as one logical
  run.

## Remaining Checks Before Production A-D Stage 1 Launch

1. Add or verify the production profile config sets
   `training.train.batch_policy.enabled=true` with the shared schedule.

2. Run a tiny segmented smoke on H100 or CPU fixture if available to verify
   segment resume creates and consumes boundary checkpoints as expected.

3. Run the fixed-policy H100 confirmation matrix before launching full A/B or
   A-D training. The short profiler/clean-confirmation rows should use the
   production plateau GBS 128 for efficiency evidence.

4. Update selector and budget scripts only where they still treat row-specific
   GBS winners as final production rows. Those historical rows remain useful
   systems evidence but are not the final Stage 1 recipe unless they satisfy
   this policy.

5. Keep monitoring LR/warmup/decay behavior in real Bridge logs. The planner
   now writes token-equivalent scheduler overrides per segment, but this should
   be verified in a short resumed run before spending Stage 1 compute.

## Immediate Configuration Guidance

For 50-step H100 profiler/calibration rows, use the long-run plateau condition:

- `global_batch_size: 128`
- `seq_length: 2048`
- tune only `micro_batch_size`, fusions, precision, dispatcher, overlap, and
  memory settings
- reject MBS candidates that do not divide `GBS / data_parallel_size`

For the current highest-MFU locks, keep them as systems evidence, but do not
launch them as Stage 1 production rows until equivalent fixed-policy rows have
been confirmed.
