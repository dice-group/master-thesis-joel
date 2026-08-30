# Stage 2 status

**Evidence state last verified:** 2026-08-19
**Publication-boundary review:** 2026-08-29 (documentation only; no fresh
scheduler audit)
**Purpose:** central status entry point for the Stage 2 architecture,
tokenizer/data, systems, and production work. Detailed handoffs remain the
evidence records; update this page when a track changes state.

## Executive status

| Track | State | Latest verified result | Next action |
| --- | --- | --- | --- |
| **Nemotron 3 Super L35 LatentMoE** | **Training complete** | Final full-state checkpoint at step **263,485**, exactly **69.071B** token positions; jobs `2462697` and `2462698` exited `0:0`. | Run evaluation/export/benchmarking, archive the checkpoint, and complete the report. |
| **Qwen L33 MoE** | **Paused at 50%; no job active** | Immutable checkpoint `iter_0048120` (**48,120 / 96,240** steps; **12.614B** tokens) is valid. The next segment OOMed before step 1; no successor is queued. | Audit Slurm step-memory/cgroup allocation, then resume only from `iter_0048120` under the sealed v2 contract. |
| **L26/E32 baseline** | **Production training complete** | Job `2439206` exited `0:0`; final full-state checkpoint at step **269,634** and **68,682,776,576** executed tokens. | Run held-out validation/law-deviation analysis, then export/benchmark and archive the result. |
| **Native tokenizers/K200 data** | **Recipes and manifests tracked per model** | Native tokenizer authority and K200 handoff rules are documented; each model must retain its own tokenizer, manifest, and token-count lineage. | Do not mix model tokenizers or substitute mock-data receipts for production evidence. |

## Frozen study rules

- The scientific authority is
  `../external/research/master_thesis/docs/stage2_experimental_design_decisions.tex`
  (especially S2-D10--S2-D17). Keep architecture, routing, no-drop policy,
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
2. **Qwen:** remain paused until the OOM allocation issue is audited; then
   continue from `iter_0048120` only. Do not reuse the obsolete 69B endpoint.
3. **L26/E32:** run held-out validation/law-deviation analysis, then export and benchmark the final checkpoint.
4. **All tracks:** append new evidence here at the next state transition and
   keep detailed handoff documents as the authoritative receipt record.
