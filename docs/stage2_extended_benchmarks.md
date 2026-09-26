# Stage 2 final checkpoints: fourteen benchmark families

## Current status: all 56 final-checkpoint benchmarks complete

Status preserved on 25 September 2026. All four models completed all fourteen
benchmark families on 24 September; all four CPU result collectors completed
successfully. Baseline's independent 14,480-request numerical validation and
production confirmation both passed before its full jobs ran. The final
baseline job (3403492) and collector (3403503) exited with code 0.

| Model | Full benchmark jobs | CPU collector | Status |
| --- | --- | --- | --- |
| Qwen | 3403344–3403356; XCOPA completed in validation allocation | 3403385 | 14/14 collected |
| DeepSeek | 3403357–3403370 | 3403386 | 14/14 collected |
| Nemotron | 3403371–3403384 | 3403387 | 14/14 collected |
| Baseline | 3403489–3403502 | 3403503 | 14/14 collected |

The canonical summaries are under
`outputs/stage2_benchmarks_20260924/final_parallel_h100_v2/summary/` for Qwen,
DeepSeek and Nemotron, and `baseline_final_h100_v3/summary/` under the same
parent for baseline. These are complete validated collections, not pilot
subsets. The earlier `final_benchmark_execution.json` is a historical queue
snapshot and must not be used as current status.

The comparison table, source hashes, per-language win counts and raw-accuracy
sensitivity are preserved in
`outputs/stage2_benchmarks_20260924/comparison/`. `comparison.md` explains the
metrics and `build_table.py` regenerates that exact analysis from the immutable
summaries. Generated outputs and the execution evidence remain outside Git.

The original six-task equal-language/equal-task normalized-accuracy average is
38.38% baseline, 41.62% Nemotron, 41.22% Qwen and 41.14% DeepSeek. These are
single-training-seed recipe comparisons at approximately 69B native tokens,
not equal-GPU-hour or isolated architecture comparisons. Every model scores
below the majority-label baseline on SIB200 and TAXI1500; retain that limitation
and the recorded normalization sensitivities when interpreting the table.

Full benchmark jobs used one H100 each. Their measured allocated runtime
sums to about 31.4 H100 GPU-hours, excluding diagnostic/smoke work and the
short Qwen XCOPA run in the validation allocation. No factor of four applies.

### Budget-checkpoint work: prepared, not submitted

**26 September correction:** the original prepared budget package selected
the older fixed-2e-4 baseline, not the JointMoE-LR baseline used by this final
campaign. Its job 3416810 is retained as a historical-LR control. A separate
correct JointMoE-LR cooldown was submitted as job **3441192**, targeting
approximately 500 cumulative H100-hours; see the
[cooldown runbook](stage2_baseline_budget_cooldown.md). New benchmark bindings
are required before the intended four-model budget comparison can run.

See [the compute-budget handoff](stage2_compute_budget_benchmarks.md).
Four audited checkpoints have 498.23 (baseline), 496.53 (Nemotron), 460.50
(Qwen), and 469.18 (DeepSeek) measured H100-hours. All 60 input/spec bindings
and the submission dry run passed, but the GPU smoke checks and 56 full
budget-checkpoint evaluations have not run. The prepared baseline selection
is an uncooled snapshot. A separate [baseline cooldown branch](stage2_baseline_budget_cooldown.md)
from the retained 34.34B checkpoint was submitted as training job **3416810**,
initially pending for priority. At submission, no cooled result was available.
The existing benchmark package still selects the uncooled baseline; evaluating
the new cooled checkpoint requires a separate validated binding and submission.

The following sections preserve the scoring contract and historical debugging
provenance. Statements about queued, rejected, or pending checks below describe
those earlier attempts; the completion summary above is authoritative.

### Scoring contract and accepted corrections

Final checkpoints, tokenizers, document populations, target tokens, context
limits and metric definitions remain fixed. Calibration panels contain about
14,500 likelihood requests per model, cover all fourteen families and 1,754
task/language entries, and include short and long inputs, audited truncations,
and complete choice/PMI document groups. These subsets measure scoring
consistency and runtime; they are not full benchmark performance results.

The unchanged acceptance criterion is a **0.01-nat maximum absolute
request-score difference** between fixed and automatic batching, together
with native/direct forward parity, finite scores and exact scored-token
coverage. Each full job also calibrates batches on its own inputs. FLORES
and NTREX use bits per byte across native tokenizers; per-token losses from
different tokenizers are not pooled.

| Model | Calibration requests | Largest fixed/automatic score difference, nats | Final launcher versus accepted calibration |
| --- | ---: | ---: | ---: |
| Qwen | 14,624 | 0.00004672 | 0 |
| DeepSeek | 14,456 | 0 | 0 |
| Nemotron | 14,458 | 0.00004554 | 0 |

Fused attention replaces the rejected unfused runtime. DeepSeek and Nemotron
also require a tensor width of at least 64: added padding is excluded from
scoring targets and valid-token masks. Qwen retains minimum width one.
All three accepted runtimes retain their checkpoint-compatible expert
implementations. Full XCOPA for Qwen completed all 12,000 requests, passed
aggregation, and matched overlapping calibration scores within 0.00000183
nats. This result is reused rather than submitted twice.

Baseline required a separate numerical correction. Its fixed reference completed
14,480 requests, but all larger automatic-batch candidates were rejected;
observed differences reached 7.0773 nats per request. Targeted controls found
exact repetition at unchanged shape, but changes with batching, padding and
future-token content. The first measured difference occurs in the initial
expert block while its attention input is unchanged. Sequential experts,
FP64 router arithmetic alone, replacement standalone normalization and
expert operation fusion did not resolve it. These diagnostics are not final
benchmark measurements. No tolerance was relaxed and the rejected runtime is
excluded from the submitted baseline profile.

The corrected baseline evaluates router and expert arithmetic in FP64 while
retaining the stored checkpoint weights and model output dtype. Targeted
batch, padding and causal-prefix controls then produced identical scores.
The complete automatic-batch run subsequently scored all 14,480 requests;
all 35 batch-size probes agreed exactly with their batch-2 references.
The independent fixed-batch-8 reference subsequently passed in job 3403487,
and the production confirmation passed in job 3403488. The initial reference
attempt had been stopped when the debug allocation lacked sufficient remaining
time. The accepted full-panel receipt is
`h100_baseline_precision_calibration_v6/release_validation.json`; the production
confirmation reports maximum request-score difference 0.0.

The FP64 option is explicit (`evaluation.moe_compute_dtype`) and restricted
to local, dropless, bias-free Top-1 SwiGLU inference. It restores router
configuration and expert forward methods after scoring, including on failure.
Checkpoint tensors and training settings are unchanged. Qwen, DeepSeek and
Nemotron retain their validated native arithmetic; the baseline precision
correction must be reported in the evaluation protocol.

### Evidence and reproduction

All paths below are relative to `outputs/stage2_benchmarks_20260924/`.

- `h100_calibration_final_v4/`: fixed/automatic specifications, scores,
  validation, metric comparisons and measured runtime estimates. Baseline's
  timing-only fixed result is not an accepted automatic scoring policy.
- `final_parallel_h100_v2/ready_models_confirmation_status.json`: all three
  actual production launchers and the complete Qwen XCOPA confirmation passed.
  The older `confirmation_status.json` remains blocked for the four-model set.
- `final_parallel_h100_v2/submit_ready_authorized.py`: the executed submission
  helper checks accepted calibrations, full inputs, completed scores and
  duplicate receipts, then releases independent jobs and schedules collectors.
  Do not rerun it after submission; inspect existing receipts first.
- `h100_baseline_expert_precision_v8/`: targeted FP32/FP64 expert controls.
- `h100_baseline_precision_calibration_v5/`: completed FP64 automatic run and
  the interrupted fixed reference. `h100_baseline_precision_calibration_v6/`
  preserves that automatic result and records the reference retry and explicit
  pass/fail release check. `release_validation.json` must exist and pass before
  baseline confirmation can run.
- `baseline_final_h100_v3/`: separate immutable baseline source, profile, native
  input references, mandatory validation scripts and submission receipts.
  `production_confirmation.json` records the final launcher comparison once run.
- `final_parallel_h100_v2/submit_authorized.py`: the original four-model helper
  was not run. Baseline instead uses the separate, dependency-gated campaign.
- `h100_calibration_fused_v3/`, `h100_padding_consistency_v1/`,
  `deepseek_padding_consistency_v2/`, `h100_short_input_controls_v1/`, and
  `h100_baseline_*`: preserved earlier calibration and diagnostic attempts.
  Rejected results are excluded from final benchmark reporting.

The stage-owned minimum-width and batching checks and existing preparation
checks passed **28 focused unit tests**, including comparison of the FP64
expert calculation with an independent tokenwise formula, preservation of
checkpoint tensors, restoration on error and rejection of unsupported models. The architecture guard permits
explicit dispatcher changes only for single-GPU inference and retains all
other model checks. Cross-hardware A40/H100 and EP1/EP4 score equivalence
remain unverified; the submitted campaign consistently uses H100/EP1 and
does not combine older scores. Interactive launch validation accepts Slurm's
`SLURM_NNODES` alias; confirmation steps supplied the verified one-node value
explicitly to the immutable production snapshot.

Runtime estimates weight measured forward times by each full native-token
length distribution. They include one model load and a five-minute I/O
allowance per benchmark. Submitted wall limits add 25% to the high timing
scenario and round upward to fifteen minutes. Low/high scenarios describe
measurement spread, not confidence intervals. Full-job calibration,
filesystem contention and performance drift can change actual runtime.
The suite contains about 6.14 million requests per model. Qwen's largest
full input, Global MMLU with 2,358,900 requests, passed CPU cache loading in
40 seconds at 10.7 GiB peak host memory.

Production uses
`multilingual_megatron.experiments.thesis.stage2_benchmarking.extended` and
`configs/benchmarks/stage2_extended_final_h100.json`; baseline uses
`configs/benchmarks/stage2_baseline_final_h100.json`. Prepared campaign
specifications and source snapshots remain immutable. The baseline entry in
the earlier four-model profile remains rejected and must not be launched.
The separate baseline profile has provisional per-task limits from measured
FP64 bucket timings, with 50% allowance and 20 minutes for startup, calibration
and I/O. These limits range from 30 minutes to 9.5 hours. The reference
validation job also regenerates the detailed runtime report. The calibration
entrypoint is
`multilingual_megatron.experiments.thesis.stage2_benchmarking.calibration`;
its original profile, `configs/benchmarks/stage2_h100_calibration.json`, records
historical starting configurations, not final approval. Keep it for reproducing
the calibration sequence; do not use its `validated_attempts` label as a claim
that those initial configurations passed the final checks. The A40 diagnostic
profile, `configs/benchmarks/stage2_single_gpu_checks_a40.json`, similarly
preserves hardware-check settings, not an approved full A40 campaign.
Accepted settings and results are those in the evidence above.
These preparation and calibration commands do not submit jobs themselves.

Repository preservation on 25 September passed 80 focused tests covering
batching, Stage 2 preparation, the three Stage 1 benchmark extensions,
endpoint analysis, runtime environment and the existing benchmark contract.
No checkpoint, score, token cache, generated figure or execution package is
staged with the source changes. Existing execution snapshots remain unchanged.

## Scope and existing results

| Group | Benchmarks | Frozen Stage 1 data |
| --- | --- | --- |
| Original six, now complete splits | Belebele, full Global MMLU, HellaSwag, Uhura ARC Easy, XCOPA/COPA, XStoryCloze | `stage1_full_final_h100_20260920/data/data_manifest.json` |
| Three additional reasoning/grammar tests | MultiBLiMP, XCOMPS, X-CSQA | `stage1_candidate_a40_20260921/data/full/data_manifest.json` |
| Five additional multilingual tests | FLORES monolingual, NTREX monolingual, ARC Easy EU20, SIB-200, Taxi1500 | `stage1_extension_full_a40_20260921/data/full/data_manifest.json` |

Paths in the last column are relative to `outputs/stage1_benchmark_jointmoe/`.
The campaign records hashes of all three manifests and uses their exact
questions, texts, labels, demonstrations, languages and approved exclusions.
No new data download or performance-based selection is involved.

The September 14 baseline and Nemotron evaluations used sampled six-task
populations. Those are valid historical results, but are not completion of
this full suite: both models now have all fourteen full evaluations in the canonical collections above.
In particular, full Global MMLU, English COPA/ARC and HellaSwag membership
changed. The old summaries and score files remain untouched.

The previously completed **conditional** FLORES evaluation measures target
likelihood given an English/other-language source. The new **monolingual**
FLORES test measures unconditional text likelihood. They are separate
experiments; completing one does not complete the other. The existing
conditional results for baseline and Nemotron remain available for a separate
four-model comparison when Qwen and DeepSeek are also scored on those requests.

## Checkpoint and inference contract

| Model | Required final update | Preparation source |
| --- | ---: | --- |
| Baseline L26, JointMoE learning rate | 269,634 | Validated September 14 benchmark campaign |
| Nemotron L35 | 263,485 | Validated `nemotron_recovery_v4` campaign |
| Qwen L33 | 263,220 | `qwen_final_training_v3` production bundle |
| DeepSeek L27 | 263,220 | `deepseek_final_training_v2` production bundle |

For incoming checkpoints, the completed 210,576-update checkpoint supplies
architecture/tokenizer metadata for CPU preparation only. It is never
substituted for the final model in GPU evaluation. Binding the final scoring
specification requires the actual final checkpoint, successful full-state
audit, matching production-bundle identity and the correct endpoint step.
The final model configuration and tokenizer must match the prepared metadata.

Qwen's final production job `2954465` completed successfully at 16:17:26 CEST
on September 21. DeepSeek's final job `2954381` completed at 03:55 CEST on
September 22. Both 263,220-update checkpoints passed their full-state audits
and now have final-checkpoint smoke results as documented above.

Final jobs use the single-H100 settings and numerical corrections specified
above. The old four-GPU parent profile is historical; its topology is not the
configuration that produced the final reported results.

## Comparable inputs and metrics

All models receive the same raw documents and prompts. CPU preparation
rebuilds caches with each model's native tokenizer; Hugging Face caches are
bound to hashes of every tokenizer JSON file, including special-token
configuration. Stage 1 token IDs and unigram counts are not transferred to
different tokenizers.

The input cap is 2,048 native tokens for this suite, matching Stage 1 and
remaining within every checkpoint's trained context. The model's saved
positional configuration and maximum context remain unchanged. For the six
original multiple-choice tasks, longer prompts retain their complete answer
and use standard left-context truncation. Exact per-request truncation counts
are audited before scoring and must match the result. Additional tasks keep
their original no-truncation condition. No answer target may be truncated.

NTREX documents are tokenized once per model and split into causal windows:
up to 2,048 targets initially, then up to 1,024 new targets with prior context.
Every document token is predicted exactly once and its UTF-8 bytes are counted
once. Native token and window counts may differ; document membership must not.
The same byte denominator supports cross-tokenizer comparison.

Collection reuses the Stage 1 metric implementations: character-normalized
option accuracy for the original six and ARC EU20, strict minimal-pair
comparisons for grammar/reasoning tests, the specified X-CSQA PMI sensitivity,
and raw label accuracy/F1 for SIB and Taxi. SIB and Taxi retain their three
fixed English training demonstrations. FLORES/NTREX use corpus-weighted
bits per UTF-8 byte for cross-tokenizer comparison. Token-normalized losses
are model-local diagnostics. There is no combined average of accuracy and
loss, and no transfer of Stage 1 unigram-adjusted loss to native tokenizers.

## Historical attempts and protocols

The unabridged pre-consolidation document, including September 22–24 debugging,
rejected settings and original four-GPU commands, is preserved byte-for-byte at
`outputs/repository_cleanup/documentation_20260925/docs/stage2_extended_benchmarks.md`.
The archive manifest records its hash; commit `7e20909` is the Git recovery source.
Historical execution packages retain their original protocol/source copies.
This maintained guide describes accepted settings; it does not replace those
immutable campaign records or authorize rerunning completed jobs.
