# Routing repair: C/D microbatch sensitivity diagnosis

Status: both C and D GPU controls completed on 2026-09-08 and isolate the shift
to changing the model's microbatch size. Their independently recomputed
comparisons pass the declared recovery conditions. V3 preserves original
execution settings and loss tolerances; its fresh seal and pilot gates still
precede all production work. No original campaign artifact was rewritten.

## What failed

The three pilot checkpoints loaded successfully. B passed its full gate.
C and D completed all four evaluator variants but failed the historical-loss
comparison in the final, half-microbatch variant. The failed gate correctly
prevented all 60 production evaluations from starting.

| Pilot | Original -> alternate microbatch per rank | EP | Maximum raw NLL difference | Maximum relative NLL-sum difference |
| --- | ---: | ---: | ---: | ---: |
| B | 224 -> 112 | 1 | 3.2458840504290265e-8 | Passed 1e-7 limit |
| C | 8 -> 4 | 2 | 6.20041460663856e-6 | 2.426190416519363e-6 |
| D | 8 -> 4 | 4 | 2.985384810605396e-5 | 1.1700477171143013e-5 |

The unchanged declared limits are 1e-6 absolute raw NLL and 1e-7 relative
NLL-sum difference, with exactly equal scored-token counts. C fails on English
and Bambara; D fails on Bambara. Altered batch size also changes some real
expert-count vectors and recorded per-sample route fingerprints in C and D.

## Evidence separating padding collection from model execution

- At the original microbatch size, diagnostics-disabled, corrected, and
  extra-padding variants reproduce historical NLL sums and scored-token counts
  exactly on every pilot language: B has 13 languages, C/D have two each.
- Added all-padding batches leave real expert counts and the bounded first-two-
  sample fingerprints exactly unchanged on all pilot language/layer pairs.
- All 51 V2 routing-enabled language/variant artifacts have available routing evidence, exact
  real/padding/all count conservation, reconstructible sequence blocks, and
  zero dropped assignments. Their hashes and evaluation coverage were checked.
- Corrected versus alternate specifications differ only in microbatch size,
  output directory, and run ID. Checkpoint, corpus, tokenizer, precision,
  model overrides, and language list are the same.
- Running the frozen Bridge sampler on the actual C/D stream lengths proves
  exact, nonduplicated sample-ID coverage at both microbatch sizes for all
  eight checkpoint/language/batch-size cases. Halving microbatch changes rank
  ownership and grouping, not the set of real samples.
- Layer 0 has identical real expert-count vectors and bounded fingerprints at
  both batch sizes. Count differences begin at layer 1. This localizes the
  observed divergence after the first routing decision, without identifying
  a particular floating-point kernel.
- C's Bambara stream has exactly 176 padded samples at both batch sizes, yet
  its losses and later-layer routing differ. Therefore a changed total amount
  of padding is not necessary for this failure.
- The hook observes the original router's returned tensors; its operations do
  not modify the returned probabilities, assignments, or logits. The input
  validity metadata is removed from model inputs by the existing Bridge batch
  transfer. Loss masking is independent.

## New GPU results: C and D

Job 2906396 completed successfully on gpu1005 in 290 seconds. All three controls
ran at the frozen C/EP2 settings on English and Bambara, with fresh checkpoint
loads. Their artifact identities, language coverage, and selected steps were
validated independently of whether the original cross-batch tolerance passed.
Job 2906397 completed successfully on gpu1024 at 16:12:56 CEST in 452 seconds,
using four H100s and the frozen D/EP4 settings. It gives the same outcome below
on both languages. Combined allocation was approximately 0.6633 H100 GPU-hours.

| Comparison | Observed result on both languages |
| --- | --- |
| Original batch, diagnostics off, versus previous original-batch baseline | Exactly equal NLL sums and scored-token counts |
| Half batch, diagnostics off, versus half batch, diagnostics on | Exactly equal NLL sums and scored-token counts |
| New half-batch run versus previous half-batch run | Exactly equal NLL sums, scored-token counts, real expert counts, and bounded route fingerprints |
| Half versus original batch, with diagnostics off in both | Reproduces the same loss differences that failed the original pilot |

Thus both failures are reproducible without diagnostic collection, and each
fixed batch configuration is reproducible in these repeats. This directly
separates C/D model batch-size sensitivity from the collector. It does not
identify the individual numerical kernel or make a general claim that model
execution is invariant across hardware. Repeated half-batch sequence-block
counts also match exactly.

The nine original collector tests also passed against the frozen V2 code,
including fixed-assignment padding/partition invariance, rank ownership,
conservation, and observational-hook behavior. Those tests exercise collector
invariance while holding routing assignments fixed.

A further audit of all 60 production specs found that microbatch size,
GPU count, and model overrides already match across K and seeds within every
fixed ladder/E group (12 groups). Thus preserving historical per-checkpoint
execution settings also preserves matched execution for the planned K and seed
contrasts. Settings do differ across ladder/E groups; broad cross-size/expert
claims remain descriptive and must report their execution settings.

## Interpretation and uncertainty

The leading explanation is shape-dependent numerical behavior in the existing
BF16, fused, expert-parallel forward path, with small changes propagating to
later top-1 decisions. Router projection itself uses FP32, but its hidden-state
inputs come from the surrounding BF16 model. C and D both use EP/all-to-all;
B uses EP1/all-gather and much larger microbatches. C uses attention graphs;
D does not, so CUDA graphs cannot be a necessary common cause.

This is an inference, not a proven attribution to a specific GEMM or collective.
The C/D controls show that both shifts persist without diagnostics; full
activation traces remain absent.
The artifacts do not establish what fraction of individual token
assignments changed: count differences can cancel, and fingerprints cover only
two samples. Maximum total-variation distance between the observed per-language,
per-layer expert-usage distributions is about 0.0765% for C and 0.0719% for D.
These figures are not estimates of the original padding bias or evidence about
the complete 60-checkpoint panel.

PyTorch documents that changing batching or slicing can change floating-point
results even for mathematically equivalent computation. Thus exact model-route
identity across microbatch sizes is a stronger requirement than demonstrating
that a collector excludes padding and leaves a fixed forward unchanged.
Source: [PyTorch numerical accuracy](https://docs.pytorch.org/docs/2.14/notes/numerical_accuracy.html#batched-computations-or-slice-computations).
The source supports the numerical mechanism in general; the controls below
test attribution in this campaign.

## Smallest decisive GPU controls

Isolated output root:
`outputs/pipeline_runs/stage1_routing_batch_diagnosis_v1/`.

Two jobs reuse the original sealed source, selected checkpoints, precision,
EP layout, and English/Bambara streams. Each performs three fresh loads:

1. Original microbatch 8, diagnostics disabled: repeat the historical-loss anchor.
2. Microbatch 4, diagnostics disabled: determine whether the shift exists without
   diagnostic collection.
3. Microbatch 4, diagnostics enabled: repeat the failed variant on the same job's
   hardware and compare it directly with control 2 and its preserved old result.

C is Slurm job **2906396**, requesting two H100s; D is **2906397**, requesting four.
Each job has a 20-minute cap, giving an aggregate allocation ceiling of 2 H100
GPU-hours, with no retries. This is not a submission of the production campaign.
C completed in 4m50s (approximately 0.1611 H100 GPU-hours); D completed in 7m32s
(approximately 0.5022 H100 GPU-hours). Both scheduler exit codes are 0:0.
Six specs passed CPU preflight; scripts passed shell syntax checks. The control
reader was checked against the preserved successful and failed pilot artifacts.
Both jobs verify the frozen source and their checkpoint shards before evaluation.

The diagnostic manifest, source/spec hashes, sampler checks, scripts, submission
receipts, and reader self-check are preserved under the diagnostic output root.
The generated runner is `run_controls.py`; observations are written to
`receipts/pilot_c.json` and `receipts/pilot_d.json`. `execution_status=complete`
means the diagnostic ran, not that it passed or released the production gate.

## Recovery decision

The original-batch repeats reproduce their anchors, and both half-batch controls
agree with one another and reproduce the existing half-batch shift. The
user-approved conditional recovery therefore applies:

- Treat batch size and topology as part of the frozen evaluation contract.
- Keep production at each checkpoint's original microbatch and EP settings.
- Retain strict historical-loss parity, exact scored-token coverage, same-batch
  diagnostics on/off parity, padding invariance, and routing count/ownership
  conservation as release requirements.
- Validate collector partition/reduction invariance on fixed recorded router
  outputs, where the assignments themselves do not change; record the separate
  full-model microbatch sensitivity as an observation rather than requiring
  bit-identical model decisions after changing the forward's shape.
- Document this prospective gate correction in a new campaign/version. Preserve
  the failed V2 gate and all its receipts. Do not edit it into a success or widen
  its loss tolerances after observing the failure.

The V3 CPU control gate recomputes these comparisons from the original evaluator
artifacts before allowing any GPU task. It still fails if diagnostics on/off or
identical-setting repeats disagree. A completed diagnostic receipt alone cannot
release production.

The recovery fixes the observed operational issues: scheduler binaries are
explicit profile entries; accounting marks failed queries and stale snapshots;
GPU telemetry retains the complete attempt directory. Resource/retry settings
are honored, corrupt/missing results still produce a completeness report, and
definite scheduler rejections are distinct from ambiguous submission failures.

V3 uses the exact frozen V2 engine, evaluator and collector. Only nine explicitly
listed experiment/profile/executor files are overlaid. All 60 production specs
match V2 apart from run ID and output directory. The new campaign contains 207
specs and 256 Slurm nodes. Its three pilots each use original-batch disabled,
corrected and extra-padding variants. B has a 45-minute cap; C/D have 20 minutes.
All 60 production tasks wait for the control gate and all three new pilot gates.
The 256 scripts passed shell syntax checks; 28 campaign/runtime tests and the
nine original collector tests passed against the frozen V3 source. A further
32 stage/benchmark tests passed in the workspace. These are preparation checks,
not evidence that the remaining 57 checkpoints have loaded successfully.

## Recovery submission observed at 16:19 CEST

All 256 jobs were registered successfully and the held root was released only
after registration completed. The campaign SHA256 is
`5f67e8541fb5606fba16cf7c2e81f1ceea312442e211036f9e44556d744f920b`.

| Role | Slurm job |
| --- | ---: |
| CPU input seal | 2906652 |
| CPU C/D control gate | 2906653 |
| B / C / D first pilot attempts | 2906654 / 2906658 / 2906662 |
| Combined pilot gate | 2906666 |
| Final collection and analysis | 2906907 |

Live accounting and queue checks found one running job (the input seal) and
255 pending jobs, with no failed jobs or impossible dependencies. The seal log
showed continuing checkpoint hash progress. The control gate waits for the seal;
the completed D diagnostic dependency is satisfied. All three pilots wait for
the control gate, and production waits for the combined pilot gate. There are
no completed V3 production results yet. Scheduler registration is complete;
future execution and scientific success remain subject to those gates.

The frozen source contains 1,613 files: 1,604 original files were verified
unchanged, plus nine explicitly listed overlays/additions. Live registration,
resource and dependency evidence is in `submission_health.json`,
`submission_scheduler_details.json`, and `submission_queue.psv` under V3.

## Evidence

- Original campaign: `outputs/pipeline_runs/stage1_routing_repair_final_v2/`.
- Fresh status and per-layer comparisons:
  `health_audits/20260908T131112Z/{README.md,health_summary.json,pilot_comparison.json,accounting.psv}`
  relative to that campaign root.
- Exact failures: `attempts/pilot_c/1/receipt.json` and
  `attempts/pilot_d/1/receipt.json` relative to that campaign root.
- GPU controls and CPU ownership proof:
  `outputs/pipeline_runs/stage1_routing_batch_diagnosis_v1/`.
- C's decisive receipt: `receipts/pilot_c.json` under the diagnostic output root.
- D's decisive receipt: `receipts/pilot_d.json` under the diagnostic output root.
- Panel execution matching: `panel_runtime_matching.json` under that root.
- Recovery and independent control comparison:
  `outputs/pipeline_runs/stage1_routing_repair_final_v3/{campaign.json,preflight_controls.json,preflight_summary.json}`.
