# Stage 1 H100 benchmark execution and paper-impact audit

## Completed release (2026-09-26)

All **1,148 evaluations** (82 checkpoints × 14 benchmark families) and final
collection completed successfully: main 492/492, candidate 246/246, extension
410/410. Every selected attempt records NVIDIA H100, 95,830 MiB and driver
595.71.05. Collector `3441148` exited successfully at 10:23:57 on September 26.

The accepted collection combines 1,092 successful attempts from
`outputs/stage1_benchmark_jointmoe/stage1_paper_h100_efficient_20260925/`
with 56 successful retries from
`outputs/stage1_benchmark_jointmoe/stage1_paper_h100_recovery_20260926/`.
Use the latter package's `main/metrics.json`, `candidate/metrics.json` and
`extension/metrics.json`; its `collection_receipt.json` confirms completeness.
The original failed attempts and historical results remain immutable.

The original release consumed 95.16 H100 GPU-hours including failures;
recovery consumed another 10.61 H100 GPU-hours, excluding debug allocation time.

## Execution policy and reusable fix

Each attempt uses one H100, one scoring process, BF16, a 2,048-token context,
EP1 and unfused attention. Checkpoint, tokenizer, model recipe, request manifests,
token caches, prompts, valid examples, exclusions and metric definitions remain
bound to their original artifacts. The release seals source, engine files and
package versions and checks hardware/driver receipts.

The accepted policy uses fixed batches per size/expert architecture, shared
across tasks, K and seeds. This superseded the earlier shared-tier/batch4 proposal.

| Size tier | E1 | E4 | E16 | E32 |
| --- | ---: | ---: | ---: | ---: |
| A | 256 | 256 | 256 | 128 |
| B | 256 | 128 | 128 | 128 |
| C | 128 | 128 | 128 | 128 |
| D | 128 | 128 | 128 | 64 |

These are conservatively selected tested batches, not proof of the largest
possible batch. Accepted evaluations have no automatic batch enlargement or
silent OOM fallback. Memory-fit calibration is not numerical validation.

All 56 failures occurred in Transformer Engine's FP32 PyTorch softmax fallback
on irregular sequence widths. The earlier full-width capacity probes missed
this case: the lower-memory softmax kernel has alignment requirements, including
width divisibility by eight.

The reusable score-spec option `evaluation.sequence_width_multiple` rounds the
batch width upward. It defaults to **1**, preserving existing behavior; the
retries explicitly used **8**, adding at most seven right-padding positions.
Real tokens, labels, loss masks and valid-token routing masks are preserved.
The option must be a positive integer dividing the model sequence length.
It is applied consistently in normal scoring, calibration and parity checks.

Six affected architecture groups passed 512-request, full-width stress checks
at their original batches, using 45.8–69.2% of GPU memory. Complete B/E1 and
D/E16 NTREX checks each scored all 15,821 requests. Native parity and replica
gates passed, and MoE diagnostics reported zero dropped assignments.

Padding and batch changes can change floating-point scores and decisions.
Retained and recovered attempts differ in padding policy; neither identical
execution shapes nor numerical invariance is claimed. The high-batch pilot and
matched padding controls measured sensitivity explicitly. Full-corpus impact
is summarized below, rather than inferred from small probes alone.

## Impact on the current paper

The pre-update paper snapshot referenced
`outputs/benchmark_review/stage1_complete_diagnostics_20260921_v2/report_final`:
492 original H100 evaluations plus 246 candidate and 410 extension A40
evaluations. The manuscript evidence was refreshed on 2026-09-26 using the
completed H100 release.

The [completed comparison](../outputs/benchmark_review/stage1_h100_paper_comparison_20260926/report.md)
reproduced all six old paper tables before comparing results, checked all 1,148
scientific input bindings and identical sample counts across 143,828
language/variety rows, and independently re-reduced 32 HellaSwag/XStoryCloze
raw-score jobs. Cohorts and variety-then-language weighting are unchanged.

The **main conclusions survive**; the numerical refresh accounts for these changes:

- Main-seed interaction signs agree in 55/56 cells. The exception is Taxi1500
  B/seed-1234: +0.375 to -0.526 accuracy percentage points. Its B-seed range now
  crosses zero.
- FLORES, NTREX and MultiBLiMP retain positive interactions across sizes and B
  seeds; HellaSwag and XStoryCloze retain negative primary-accuracy interactions.
- Rounded FLORES coverage-penalty attenuation changes from 22–58% to **22–57%**;
  NTREX remains **20–62%**. SIB settings above majority change from 21/60 to
  22/60; Taxi1500 remains 0/60.
- Some close expert rankings change (12/224 winner sets). The largest
  fixed-cohort primary accuracy change is 1.426 percentage points on Taxi1500;
  all accuracy benchmarks except SIB/Taxi change by at most 0.400 points.
- The separate validation-loss scaling-law fit and its 83% matched-exposure
  estimate were not altered. Benchmark endpoints corroborate direction at
  equal final training tokens; they do not reproduce that estimator.

The paper's benchmark snapshot, interaction table, both benchmark figures,
quoted decision rates and execution-method description have now been refreshed.
The publication replay in
`outputs/benchmark_review/stage1_h100_publication_20260926/` recomputed the
paired 2,000-resample source-block intervals, verified all 356 selected raw-score
jobs and reproduced all 48 B/D accuracy interactions. The compiled manuscript
was visually checked. The scaling-law fit remains unchanged.
The comparison measures the combined execution-policy change, not an
isolated causal effect of GPU model. Language rows and repeated readouts are
not independent training replications.

## Evidence and maintenance

All paths below are repository-relative ignored experiment artifacts; preserve
these packages with the research evidence rather than adding generated outputs
to Git.

| Artifact | Purpose |
| --- | --- |
| `outputs/benchmark_review/stage1_h100_standardization_20260925/` | Original GPU audit, batch selection and sensitivity diagnostics |
| `outputs/benchmark_review/stage1_h100_recovery_20260926/alignment_gate.json` | Capacity, complete-task and matched padding controls |
| `outputs/stage1_benchmark_jointmoe/stage1_paper_h100_recovery_20260926/` | Sealed source, specs, submission journal, recovered scores and combined collections |
| `outputs/benchmark_review/stage1_h100_paper_comparison_20260926/` | Reproducible old/new comparison, CSV deltas, raw-score audit and figures |
| `outputs/benchmark_review/stage1_h100_maintenance_cleanup_20260926/` | Previous detailed operational document and removed recovery helper/test |

The completed recovery package contains hash-verified frozen copies of its
campaign-specific orchestration. Its `collect.sh --require-complete` uses that
frozen source; the one-off recovery module is not maintained in `src/`.
Do not resubmit the completed campaign. Keep the reusable alignment option,
its mask/target-preservation tests and this evidence summary in the repository.
