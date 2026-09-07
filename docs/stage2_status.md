# Stage 2 status

**Current preparation review:** 2026-09-08
**Historical production evidence below:** 2026-08-19
**Historical publication-boundary review:** 2026-08-29 (documentation only; no fresh
scheduler audit)
**Purpose:** central status entry point for the Stage 2 architecture,
tokenizer/data, systems, and production work. Detailed handoffs remain the
evidence records; update this page when a track changes state.

## Overall execution plan

**Agreed 2026-09-07.** Complete the Stage 2 recipe comparison at approximately
500 allocated H100 GPU-hours and at 25/50/75/100% of approximately 69B native
token positions. Keep the selected model shapes. The
[detailed specification](stage2_final_experimental_design.md) defines settings,
checkpoint steps, validation requirements and remaining uncertainties.

1. **Start DeepSeek data preparation:** train its tokenizer on the common
   100M training-only sentences, audit it, then tokenize and audit K200.
   Use the prepared [tokenizer workflow](stage2_native_tokenizers.md).
2. **Prepare the final runtimes in parallel:** Qwen already has tokenizer/data;
   verify its one-node balancing and gradients. Resolve DeepSeek's plain-RoPE
   implementation and precision settings. Validate masks, checkpoint recovery
   and the development evaluator before comparing learning rates.
3. **Calibrate both models:** Qwen at 1.5e-4/2e-4/3e-4; DeepSeek at
   1.65e-4/2.2e-4/3.3e-4. Use the specified 2048-update probes and common
   development metric; record each selected rate and calibration cost.
4. **Train each family as soon as ready:** measure real-data throughput and
   save/restore costs, finalize launch profiles, and train from scratch.
   Retain checkpoints near 17.25B, 34.5B, 51.75B and 69B tokens, plus the
   approximately 500-hour endpoint. Share the training prefix and use separate
   cooldowns for the 500-hour and 69B endpoints; budget the full campaign.
5. **Evaluate existing models alongside this work:** benchmark Nemotron and
   the corrected baseline when their checkpoints are available. Reconcile
   historical token milestones, LR phases and GPU-hours before comparison.
6. **Finish the comparison and thesis results:** run the same validation and
   benchmark protocol for all included models; report quality versus GPU-hours,
   quality versus native tokens, and task/language results. Report realized
   byte exposure because equal native tokens do not imply equal raw text.

**Immediate priorities:** DeepSeek tokenizer training and Qwen runtime
validation. Qwen calibration and main training need not wait for DeepSeek.
This is an execution plan; completed work and pending checks are recorded below.

## Evaluator and DeepSeek runtime fixes — September 8

The native benchmark and byte-loss evaluators now score only the main
next-token prediction head, retaining MTP weights for checkpoint loading.
They disable training CUDA graphs for inference batches. Optional routing
diagnostics no longer install hooks or reject hybrid configurations when
disabled; requested diagnostics check the actual expert layers, including
DeepSeek's dense prefix and Nemotron's finalized hybrid/MTP pattern.
The focused CPU checks pass, and all six prepared benchmark configurations
resolve with the corrected inference settings. Permanent coverage adds only
three regression tests for these fixes (routing layouts, optional diagnostics
and main-head evaluation), plus three assertions in the existing recipe test.
The mock profile-adaptation test was removed after the actual preflight's
source/runtime check passed. An independent reviewer found
no remaining blocker in these changes. Small-batch GPU score/gradient and checkpoint checks remain
necessary before calibration or final scoring.

DeepSeek's recipe now explicitly uses FP32 gradient reduction in both mixed
precision and DDP. The new
`configs/stage2/deepseek_v3_mla_moe/native_preflight_v1.json` selects unfused
plain RoPE and the locally trained tokenizer while retaining the other
optimized kernels. Its generated profile uses the clean preserved source
snapshot; the original optimization checkout contains extra uncommitted edits.
Local source/runtime checks pass. This is a mock-data preflight, not an LR
calibration or production configuration. The preparation and check receipts
are under `outputs/stage2_preparation_20260907/deepseek_plain_rope_preflight_v1/`.
The benchmark check is `outputs/stage2_preparation_20260907/evaluator_fix_cpu_validation.json`.
All 17 files pinned by the ongoing tokenizer workflow remain unchanged.
No GPU jobs were submitted for these fixes.

## DeepSeek tokenizer and corpus execution — September 8

**Observed at 00:28 CEST:** the 1M pilot completed successfully at 00:01:06.
Full job **2895828** then started on CPU node `cn1311` (64 cores, 224G RAM,
no GPU allocation) and entered training on all 100M sentences at 00:05:14.
It remains running, with approximately 74 GiB maximum RSS and no recorded
error or final tokenizer yet. The corpus jobs are waiting on their successful
predecessors. Tokenizer training has no reliable completion-percentage output;
the final multilingual/preprocessing audit and corpus tokenization are separate
remaining stages.

The complete CPU sequence is submitted with `afterok` dependencies:

| Stage | Job | State at this check |
| --- | --- | --- |
| 1M tokenizer pilot, multilingual and preprocessing checks | 2895827 | Completed, exit 0:0 |
| Fresh 100M tokenizer, the same checks, corpus-script preparation | 2895828 | Running |
| Corpus input verification and task planning | 2895829 | Waiting for full tokenizer |
| K200 tokenization: 200 tasks, at most 32 concurrent | 2895830 | Waiting for corpus plan |
| Merge and dataset validation | 2895831 | Waiting for all array tasks |
| Final training/validation manifests | 2895832 | Waiting for merge |

The pilot and full runs keep the same native DeepSeek graph, reserved IDs,
vocabulary size and trainer settings. Both check original validation text from
all 200 languages, plus Hugging Face and actual Megatron preprocessing behavior.
The downstream config rejects pilot tokenizers and missing/incomplete multilingual
checks. Fourteen focused CPU tests and both tokenizer dry runs passed before
submission. A failed predecessor prevents later stages from starting.

The launch scripts, source hashes and job receipt are under
`outputs/stage2_preparation_20260907/deepseek_tokenizer_pipeline/`; they remain
outside Git. The tokenizer jobs invoke the existing pipeline with a local
executor inside their CPU allocations; they do not submit nested jobs. The full
job prepares the corpus scripts after validating its tokenizer. The remaining
jobs are already queued, so no persistent login controller is required.
Do not submit a second copy of this workflow.

Success is the completed
`outputs/pipeline_runs/stage2_deepseek_native_k200_tokenization_v1/stage2_native_k200_tokenization_manifest.json`,
not merely a successful tokenizer job. See the
[tokenizer/data recipe](stage2_native_tokenizers.md) for checks and settings.

## September 7 preparation update

The current specification and exact remaining work are in
[Stage 2 final experiment preparation](stage2_final_experimental_design.md).
Nemotron's completed 69B checkpoint and Qwen's valid step-48,120 prefix were
rechecked locally. Qwen has no later successful segment receipt; neither Qwen
nor DeepSeek appeared in the current user's active/pending Slurm jobs.

The corrected-LR **Stage 2 baseline cooldown is pending as job `2887821`**.
The completed L26 run described below is the historical trajectory and must
not be confused with this corrected-LR baseline.

The September 7 Qwen and DeepSeek optimization commits preserve their measured
mock-data configurations and pass all recorded source/runtime hash checks from
clean snapshots. The author selected a fresh one-node Qwen run; the old prefix remains preserved.
Its final runtime still needs native-data correctness, timing, checkpoint recovery
and evaluator validation. DeepSeek will train its vocabulary on the common 100M
sentences; the dedicated CPU profile is prepared. The previous published-tokenizer
K200 job scripts are superseded and must not be submitted. DeepSeek's 4K
position encoding is corrected to unscaled RoPE; the preserved fused runtime
requires revalidation. No new training has been submitted during this review. Six benchmark specifications are prepared for existing
checkpoints, with GPU forward validation still pending.

The author now requires both an approximately 500-H100-hour endpoint and
25/50/75/100% of approximately 69B native tokens for the fresh runs. At the
fixed 262,144-position batch, the token milestones are updates 65,805,
131,610, 197,415 and 263,220 (69,001,543,680 final positions). Thus 500 hours
is a comparison point, not the total training cap. Use a shared constant-LR
prefix and separate final-20% cooldowns for 500 hours and 69B; quarter
milestones are ordinary checkpoints. The 500-hour branch horizon awaits
native-data timing. Historical Nemotron/baseline milestones, cost and LR phase
still need reconciliation; do not claim exact historical checkpoint matches.

Before launching: train/tokenize DeepSeek, resolve its plain-RoPE runtime,
validate each family's optimizer/masks/recovery/evaluator, calibrate three LRs
on each final runtime, then freeze both endpoint schedules and launch profiles.
Qwen recalibration uses 1.5e-4/2e-4/3e-4; DeepSeek uses
1.65e-4/2.2e-4/3.3e-4. Qwen work can proceed while DeepSeek data are prepared.
These requirements are documented; no new calibration or production job has
been submitted by this update.

## Executive status

| Track | State | Latest verified result | Next action |
| --- | --- | --- | --- |
| **Nemotron 3 Super L35 LatentMoE** | **Training complete** | Final full-state checkpoint at step **263,485**, exactly **69.071B** token positions; jobs `2462697` and `2462698` exited `0:0`. | Run evaluation/export/benchmarking, archive the checkpoint, and complete the report. |
| **Qwen L33 MoE** | **Historical run paused at 50%; fresh restart planned** | Immutable checkpoint `iter_0048120` (**48,120 / 96,240** steps; **12.614B** tokens) is valid. The next historical segment OOMed before step 1. | Preserve this checkpoint. Validate the one-node runtime, recalibrate LR, then prepare the fresh 69B and 500-hour endpoints. |
| **L26/E32 historical trajectory** | **Training complete; corrected-LR replacement separate** | Job `2439206` exited `0:0`; final full-state checkpoint at step **269,634** and **68,682,776,576** executed tokens. | Use job `2887821` for the current corrected-LR baseline cooldown; preserve the historical result separately. |
| **Native tokenizers/K200 data** | **Recipes and manifests tracked per model** | Native tokenizer authority and K200 handoff rules are documented; each model must retain its own tokenizer, manifest, and token-count lineage. | Do not mix model tokenizers or substitute mock-data receipts for production evidence. |

## Frozen study rules

- The scientific authority is
  `../external/research/master_thesis/docs/stage2_experimental_design_decisions.tex`
  (September 7 amendment and S2-D10--S2-D20), with current executable
  preparation detailed in `docs/stage2_final_experimental_design.md`. Keep architecture, routing, no-drop policy,
  optimizer semantics, tokenizer/data contract, and declared batch/schedule
  fixed within a comparison.
- Systems throughput/MFU measurements are not production claims unless the
  native-data, health, checkpoint/resume, and topology/scale gates are sealed.
- Every production segment must leave a full-state checkpoint audit, health
  receipt, lineage/contract hash, and retention receipt. Failed or zero-token
  launches remain in the accounting ledger and are not silently discarded.
- Stage 2 is thesis evidence and is excluded from the canonical Stage 1 paper
  and anonymized Stage 1 reviewer bundle.

## Track details and evidence

### Nemotron — complete

The frozen contract is
`../configs/stage2/nemotron3_super_l35/production_69b_wsd_rebranch_v1.json`.
The validated continuation was `iter_0093624` → reservation handoff
`254479` → tail `258848` → final `263485`, using the long-WSD rebranch and
native Nemotron/K200 data. The final checkpoint is:

```text
../outputs/pipeline_runs/otus_nemotron3_super_l35_69b_wsd_rebranch_v1_retry3/normal_queue/checkpoints/iter_0263485
```

The full-state audit and `.training_complete` marker are present. See the
[Nemotron handoff](stage2_nemotron3_optimization_handoff.md) for the complete
contract, health window, receipts, and continuation provenance.

### Qwen — 500 H100-hour trajectory

The runnable v2 authority is
`../configs/stage2/qwen3_l33/production_merlin_phase2_2node_500h_v1.json`.
The latest local receipt is
`../outputs/pipeline_runs/stage2_qwen3_l33_500h_production_v1/segments/segment_0042000_0048120/segment_receipt.json`:
it records a valid full state at step 48,120, endpoint loss 2.564873,
123,164.85 aggregate tokens/s, and zero skipped/NaN/drop events. The next
pending spec is `pending_segment_specs/from_48120.json`; scheduler state must
be checked before submitting or assuming that segment is running.

The registered trajectory has immutable readouts at 25%, 50%, 75%, and final:
steps `24060`, `48120`, `72180`, and `96240`. The reservation-free successor
`2465652` (`48120 -> 49000`) failed with Slurm OOM on `gpu1005,gpu1202`
before an optimizer step; controller `2465653` was canceled. See the [Qwen
handoff](stage2_qwen3_optimization_handoff.md) for the pause evidence and
[endpoint reconciliation](stage2_qwen3_500h_endpoint_reconciliation_2026-08-16.md)
for the 500H-versus-69B endpoint distinction.

### L26/E32 — production training complete

The law-selected L26/E32/K200 run completed on eight H100s from the audited
trunk checkpoint `iter_0217233` and exited cleanly:

- Slurm job `2439206`: `2026-08-15 12:47:10`--`2026-08-16 07:07:01`, exit `0:0`.
- Final checkpoint: `../outputs/pipeline_runs/stage1_l26_e32_k200_law_production_v1/cooldown_resume_v2/runs/stage1_l26_e32_k200_law_cooldown/segments/00_gbs128/checkpoints/iter_0269634`.
- Final state audit: model, optimizer, RNG, and scheduler present; `valid_full_state=true`, no errors.
- Exact endpoint: step `269634`, `33,536,512` samples, `68,682,776,576` tokens
  (nominal law target `68,682,514,430`, rounded to legal GBS128 updates).
- Required trunk milestones are retained and audited: 25%, 50%, 500-H100-hour,
  75%, and cooldown-parent checkpoints. W&B synced the final run and artifact.
- Final training summary: raw training `lm loss=1.66399`, LR `0`,
  load-balancing loss `1.00683`, z-loss `0.0418`; no CUDA/NCCL/OOM,
  skipped-step, or NaN failures.

The frozen M1 prediction is `-4.479478656` equal-language macro
ATLAS/Tao-adjusted **validation** loss. The logged `1.66399` is raw training
NLL and is not directly comparable. A validation-only pass is still required
to compute the observed adjusted loss and `Delta_L`; downstream benchmarks and
export are also separate. Exact token-drop telemetry was disabled, so routing
health is aggregate rather than a measured drop-rate claim. See the
[L26/E32 handoff](stage2_l26_e32_optimization_handoff.md), [final training
results](../outputs/pipeline_runs/stage1_l26_e32_k200_law_production_v1/cooldown_resume_v2/runs/stage1_l26_e32_k200_law_cooldown/train_results.json),
and [final checkpoint audit](../outputs/pipeline_runs/stage1_l26_e32_k200_law_production_v1/cooldown_resume_v2/runs/stage1_l26_e32_k200_law_cooldown/segments/00_gbs128/checkpoint_state_audit.json).

## Immediate next actions

1. **Nemotron:** preserve the final checkpoint and receipts, then run the
   downstream evaluation/export/benchmark/report path.
2. **Qwen:** preserve `iter_0048120`; validate the optimized one-node runtime,
   recalibrate LR, and start a separate fresh run with the new checkpoint plan.
3. **L26/E32:** run held-out validation/law-deviation analysis, then export and benchmark the final checkpoint.
4. **DeepSeek:** train/audit its tokenizer, tokenize K200, validate the corrected
   runtime, calibrate LR, and prepare the 69B and 500-hour endpoints.
5. **All tracks:** append new evidence here at the next state transition and
   keep detailed handoff documents as the authoritative receipt record.
