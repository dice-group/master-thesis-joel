# Stage 2 status

**Last verified Qwen/DeepSeek health snapshot:** September 13, 2026, 01:19 CEST.
Both first allocations are running. Loss trends decrease, all updates are
accounted for, and the logs show zero skipped/NaN updates or dropped expert
assignments. Checkpoint saves and recovery passed on all ranks, including
DeepSeek's 25 expert-bias buffers. This is a timestamped observation, not a
guarantee about later execution.

| Family | First job | Progress at the snapshot | Latest verified save/resume | Second job |
| --- | --- | --- | --- | --- |
| DeepSeek L27 | 2954380, running on gpu1006 | 22,793 updates; 5.975B native tokens | 18,000 updates | 2954381, dependency pending |
| Qwen L33 | 2954464, running on gpu1010 | 25,459 updates; 6.674B native tokens | 21,000 updates | 2954465, dependency pending |

## Current production plan

Each family uses **two seven-day allocations**, one four-H100 node per
allocation. Job 1 runs the shared prefix and the approximately 500-hour
cooldown; job 2 resumes the shared constant-LR checkpoint and completes the
69B path. Internal recovery segments run on the same node without rejoining
the queue. The second job becomes eligible automatically after successful
completion of the first. Both selected peak learning rates are **4.5e-4**.

| Family | Canonical configuration | Preserved execution package |
| --- | --- | --- |
| DeepSeek | `configs/stage2/deepseek_v3_mla_moe/final_training_20260911.json` | `outputs/stage2_preparation_20260911/deepseek_final_training_v2/` |
| Qwen | `configs/stage2/qwen3_l33/final_training_20260911.json` | `outputs/stage2_preparation_20260911/qwen_final_training_v3/` |

| Endpoint/quantity | DeepSeek | Qwen |
| --- | ---: | ---: |
| Compute cooldown parent, updates | 114,240 | 120,448 |
| Compute endpoint, updates | 142,800 | 150,560 |
| Compute endpoint, native positions | 37,434,163,200 | 39,468,400,640 |
| Compute endpoint, forecast GPU-hours | 474.99 | 474.98 |
| 69B path, forecast GPU-hours | 874.58 | 829.54 |
| Entire campaign, forecast GPU-hours | 969.35 | 924.38 |
| Entire campaign, serial node-days | 10.10 | 9.63 |

Both token paths retain updates 65,805 / 131,610 / 197,415 / 263,220
(25/50/75/100%) and the 210,576-update cooldown parent. Each update processes
262,144 native token positions. The complete endpoint is 69,001,543,680
positions. Startup checks at 128 and 512 updates and two rolling recovery
checkpoints per branch supplement the scientific milestones.

Forecasts exclude queue time, evaluation, calibration and failed prior
attempts. Count each physical allocation once; use measured segment timings
to attribute shared work to endpoint paths. Missing/in-progress timings stay
explicitly unattributed. Both execution packages expose `manage.sh account`.
The approximately 500-hour comparison point is not the total campaign cap.

The [scientific specification](stage2_final_experimental_design.md) records
geometry, training/data contracts and comparison boundaries. The
[Qwen launch guide](stage2_qwen_final_training.md) records its current recipe,
checkpoint table and maintained commands. Do not resubmit the active bundles.
The named launcher profile is
`configs/stage2/calibration/launcher_otus_h100_v1.json`; new preparations
embed it, while active jobs continue using their unchanged preserved sources.

## Learning-rate selection and preparation

Both families completed seven fresh-initialization 2048-update candidates
using seed 1234, 496 warmup updates, no probe cooldown, GBS64/MBS2 and
context 4096. Within each family, candidates share the same native stream
and development documents. Selection uses equal-language development
bits/UTF-8 byte and a 0.1% relative tie band favoring the lower LR.

- **DeepSeek:** 4.5e-4 scores **1.5169866**; adjacent 3e-4 and 6.75e-4
  score 1.5479594 and 1.5373951. The selected rate is interior.
- **Qwen:** the raw minimum is **1.498680935** at 6.75e-4, versus
  **1.500175512** at 4.5e-4. The difference is 0.099726%, so the predefined
  tie rule selects 4.5e-4. This is not the lowest raw score.

Reference/optimized/recovery checks passed on native data before selection.
They verify model counts, optimizer precision, finite loss/gradients and
zero routed-token drops. Main-head development evaluation at microbatch
sizes 1 and 2 matches per-language token/byte counts and scores within the
declared tolerance. These checks support the tested runtime, not universal
full-horizon LR optimality or downstream benchmark correctness.

The maintained LR configurations record the actual search stages:

| Search stage | Configuration | Evidence package |
| --- | --- | --- |
| Initial three rates | `configs/stage2/calibration/native_lr_20260908.json` | `outputs/stage2_preparation_20260909/native_lr_calibration_v4/` |
| Qwen 4.5e-4 boundary extension | `configs/stage2/calibration/qwen_lr_upper_extension_20260909.json` | `outputs/stage2_preparation_20260909/qwen_lr_upper_extension_v1/` |
| Parallel extension to seven rates | `configs/stage2/calibration/parallel_lr_extension_20260909.json` | `outputs/stage2_preparation_20260909/parallel_lr_extension_v1/` |
| Qwen missing-candidate retry | `configs/stage2/calibration/qwen_lr_retry_20260910.json` | `outputs/stage2_preparation_20260910/qwen_lr_retry_v1/` |

These are development experiments. Missing or failed candidates cannot be
silently excluded; an unresolved boundary cannot select a production LR.
Keep original receipts and all failed allocation time in the study ledger.

## Compact execution history

| Event | Outcome and evidence |
| --- | --- |
| September 8–9 initial GPU attempts | Fixed chained-optimizer inspection, precision-label adapters, DeepSeek MLA/dense-prefix construction and short worker IPC paths. Original v1–v3 artifacts remain under `outputs/stage2_preparation_20260908/`. Failed allocations cost 1.0733 Qwen / 1.1222 DeepSeek GPU-hours. |
| Shared debug holder 2908951 | Runtime/recovery/evaluator checks passed. The holder expired after the checks; all 16.0144 allocated GPU-hours, including 12.9133 idle hours, remain counted. Attribution is 8.1352 Qwen / 7.8793 DeepSeek; see `outputs/stage2_preparation_20260909/debug_holder_v1/accounting.json`. |
| Initial native LR runs | Qwen 2908984, Qwen boundary follow-up 2909380 and DeepSeek 2909266 completed. Both searches favored their upper tested boundary before the parallel extension. |
| Parallel LR arrays | Qwen 2916252 and DeepSeek 2916254 expanded the search; collectors 2916253/2916255 verified completed scores. The cumulative allowance became 72 GPU-hours per family. |
| Qwen retry | Only 6.75e-4 timed out (2916252_0, update 1856/2048). Fresh retry 2928211_0 completed at 06:48:37 CEST on September 11. Selector 2928212 and preparation 2928219 completed. Native calibration/debug cost through retry is approximately 66.7141 GPU-hours; historical eight-GPU calibration is separate. |
| First DeepSeek production attempt | Job 2928145 trained 128 updates and saved a checkpoint, then a post-save guard failed because Bridge omitted the scheduler from its callback context. The corrected guard uses the live scheduler captured at training start. All 52 dependent jobs were canceled. The original 0.7556 GPU-hours remain counted. |
| September 11 production | Two long allocations per family were submitted, with explicit Qwen authorization at 12:33:58 CEST. Both first jobs started on September 12 at 05:45:37 CEST. Checkpoint callback and recovery checks subsequently passed on GPUs. |

Superseded production definitions are preserved exactly in
`outputs/stage2_preparation_20260909/qwen_final_training_v1/bundle.json`,
`outputs/stage2_preparation_20260910/qwen_final_training_v2/bundle.json`, and
`outputs/stage2_preparation_20260910/deepseek_final_training_v1/bundle.json`
under `production.config`. They are historical evidence, not additional
maintained launch commands. Full source copies, logs, fit/selection receipts
and submission records remain in the corresponding ignored output packages.

## DeepSeek tokenizer and corpus

The fresh 100M-sentence tokenizer job 2895828 completed on September 8 at
00:45:12 CEST (44m06s), including multilingual and Megatron preprocessing
checks. The tokenizer and all K200 data use the native processing graph,
reserved IDs and common training-only corpus; the published tokenizer is
the format specification, not a fallback lexical vocabulary.

English replacement job 2896139 used 256 CPU workers across two nodes.
Encoding took 5m03s; source checks, encoding, ordered merging and validation
took 10m32s. It preserved 38,933,080 documents and produced 29,904,041,815
native tokens including EOD. The other 199 completed languages were reused.

Bin/idx outputs matched the unmodified preprocessing command byte for byte
on 2,051 real/edge-case documents. Handoff 2896143 additionally matched all
10,249,571,101 token IDs already written by the original worker. Contiguous
ranges were merged in source order. Merge/seal jobs 2895831/2895832 completed
at 01:43:01 CEST. The final corpus contains 90,414,024 training documents
(77,789,416,348 tokens) and 2,777,301 validation documents (2,777,494,015
tokens) across 200 languages.

Canonical handoff:
`outputs/pipeline_runs/stage2_deepseek_native_k200_tokenization_v1/stage2_native_k200_tokenization_manifest.json`.
Tokenizer scripts/receipts are in
`outputs/stage2_preparation_20260907/deepseek_tokenizer_pipeline/`; parallel
encoding and parity evidence are in
`outputs/stage2_preparation_20260908/deepseek_english_parallel_v1/`.
See [the tokenizer workflow](stage2_native_tokenizers.md) for reproducible
commands and exact data/tokenizer identities. Do not repeat completed preparation.

## Remaining work

1. Monitor production and retain both endpoint paths. The second allocations
   are already scheduled; no additional LR probes or manual launch is needed.
2. Score the scientific checkpoints on common raw documents. Existing
   LR-development documents are not an untouched final test.
3. Adapt the benchmark checkpoint/topology mappings to the new native models
   and validate their forward path before running the six-task evaluation.
4. Reconcile actual allocated costs, language/byte exposure and historical
   Nemotron/baseline milestones before making cross-family comparisons.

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

## Earlier tracks and evidence

The following records describe the earlier campaigns. They were not refreshed
by the September 13 Qwen/DeepSeek check. The corrected-LR baseline work
associated with job 2887821 remains separate from these historical results.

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

### Qwen — historical two-node trajectory

The historical configuration is
`../configs/stage2/qwen3_l33/production_merlin_phase2_2node_500h_v1.json`.
The latest local receipt is
`../outputs/pipeline_runs/stage2_qwen3_l33_500h_production_v1/segments/segment_0042000_0048120/segment_receipt.json`:
it records a valid full state at step 48,120, endpoint loss 2.564873,
123,164.85 aggregate tokens/s, and zero skipped/NaN/drop events. The old
`pending_segment_specs/from_48120.json` is retained as historical evidence;
the active fresh campaign above supersedes this continuation.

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
