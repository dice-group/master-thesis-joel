# Complete Stage 1 final-checkpoint benchmarks on H100

Date: 2026-09-20. Status: **complete**. All **492 GPU jobs**, Slurm IDs
**3302678–3303169**, completed successfully by **10:41:19 CEST**. Automatic
CPU collection, job **3303170**, finished at **11:09:29 CEST**; the monitor,
job **3303180**, confirmed completion and exited at **11:09:34 CEST**.
There are **492 benchmark summaries**, **18,532 language metric rows** and
**zero incomplete jobs**. Live accounting, score-file presence, both CSV row
counts and the metrics manifest hash were verified after completion.

Actual campaign allocation usage was **164.312 H100-hours**, versus the
original **231–244 H100-hour forecast** and **370 H100-hour reserve**,
for 82 final checkpoints × six complete benchmarks. This includes the extra
model loads required by one independent job per checkpoint and benchmark.
Calibration consumed an additional **3.777 H100-hours**, including startup and
idle allocation time, within the authorized eight-hour pilot cap.
The combined GPU allocation usage was therefore **168.089 H100-hours**.
The campaign evaluated **83,798,670 question instances**, retaining the
approved 55 source-question exclusions and no sampling caps. The completion
receipt is `monitoring/completion_receipt.json` in the campaign directory.

## Submit once, then collect automatically

The command used from the repository root on the login host was:

```bash
bash outputs/stage1_benchmark_jointmoe/stage1_full_final_h100_20260920/submit.sh
```

The command validates sealed sources, data and job specifications; submits all
**492 independent jobs**, each requesting **one H100**; then submits one CPU
collection job that waits for the GPU jobs. There are no dependencies between
GPU jobs and no application concurrency cap. Slurm controls allocation. Every
GPU job contains all languages of its benchmark.

Submission succeeded on 2026-09-20 at about 03:36 CEST. Do not submit this
package again. `submission.json` is the authoritative journal of all 492 GPU
jobs and the collector. A separate one-CPU, 1 GB monitor polls Slurm every
60 seconds, records `monitoring/status.json`, `monitoring/history.jsonl` and
`monitoring/failures.json`, and exits when the campaign and collection are
terminal. Its seven-day wall limit is an observation limit, not GPU usage.
`monitoring/slurm_job_id.txt` records the monitor allocation. It reports
failures and does not automatically retry or alter scientific settings.

The full-size result-collection audit is under `monitoring/coverage_audit/`.
CPU job **3303185** completed in one minute and validated 31 jobs and 990
language metric rows across all six families, including full Global MMLU.
Every audited job has the expected complete document and language counts.
The first full Global MMLU result, A/E1/K50, completed all 2,358,900 requests
in 541.15 seconds of wrapper runtime. This is a small dense checkpoint,
not a campaign-wide runtime measurement. The audit's `partial` status
correctly reflects jobs that were still running or queued. The automatic
final collector writes canonical reports at the package root after all GPU
jobs terminate. An earlier small-result audit is retained under
`monitoring/startup_audit/`.

The prepared package is
`outputs/stage1_benchmark_jointmoe/stage1_full_final_h100_20260920/`.
It contains `campaign.json`, `h100_budget.json`, frozen `source/`, full `data/`,
reusable benchmark `inputs/`, 492 `specs/`, 492 `jobs/`, `excluded_questions.csv`,
`collect.sbatch`, and `README.md`. Its `validate.sh` checks the package without
submitting; `collect.sh` can rebuild reports manually.

`submission.json` records submitted Slurm IDs after each successful submission.
A second submission is refused to prevent duplicates. If submission is
interrupted, inspect the journal before retrying; automatic partial resubmission
is intentionally absent. Preserve the package and its referenced checkpoint,
data, environment and external-engine paths while jobs are queued or running.
Changed sealed source or input files fail validation.

The automatic CPU collector writes these files in the package directory:

- `benchmark_metrics.csv`: 492 checkpoint-benchmark summaries, with accuracy
  and normalized accuracy, both macro-averaged over languages and micro-averaged
  over examples.
- `language_metrics.csv`: 18,532 checkpoint-benchmark-language rows.
- `metrics.json`: metrics, provenance, completeness and missing-job IDs.

The collector waits for terminal job states, including failures. Missing GPU
results produce a partial report and nonzero collection exit; invalid score
artifacts fail validation. No GPU is reserved for metric collection. The normal
CPU partition request is four CPUs, 96 GB host RAM and four hours.

GPU jobs request 16 CPUs and 48–96 GB host RAM, depending on benchmark. Individual
wall limits are 10 minutes to nine hours, based on 1.5× the larger runtime
estimate, five extra minutes and five-minute rounding. The sum of those limits
is **424 H100-hours**; it is a sum of timeout allowances, not expected usage or a
370-hour campaign spending cap. The inspected H100 association allowed 50,000
submitted jobs, so this layout fits its submission-count limit. Queue wait and
resource availability remain scheduler-dependent.

## Complete evaluation population

The historical campaign sampled **100 questions per benchmark and language**.
This replacement has **no sampling caps**. It evaluates every valid question in
the selected labeled evaluation splits; it does not concatenate training,
development and test splits or add unrelated task families.

| Benchmark | Languages | Valid questions per checkpoint | Option likelihood requests | Approved exclusions |
|---|---:|---:|---:|---:|
| Belebele | 122 | 109,800 | 439,200 | 0 |
| Full Global MMLU | 42 | 589,725 | 2,358,900 | 39 |
| HellaSwag: 31 Okapi translations + original English | 32 | 294,676 | 1,178,704 | 16 |
| Uhura ARC Easy + full original English | 7 | 5,113 | 20,449 | 0 |
| XCOPA + author's English COPA test | 12 | 6,000 | 12,000 | 0 |
| XStoryCloze | 11 | 16,621 | 33,242 | 0 |
| **Total** | **226 task-language cells** | **1,021,935** | **4,042,495** | **55** |

The user approved excluding exactly 55 source questions with missing or empty
answer options. Each exclusion records benchmark, language, source row, reason,
document hash and source-file hash. The freeze rejects unexpected exclusions;
there is no blanket filter that silently removes further questions. The raw
population was 1,021,990 questions before these exclusions.

Full Global MMLU replaces the 15-language Lite subset and has 14,042 raw test
questions in each of 42 languages. Its revision is
`0e619dbeb34206cd48705a1a0ea7fb21cae09993`. HellaSwag adds Chinese and original
English. English ARC Easy now uses all 2,376 test examples at revision
`210d026faf9955653af8916fad021475a3f00453`, alongside all six Uhura translation
test sets. English COPA now uses the author's 500 labeled test examples,
replacing the previous 100-example SuperGLUE validation population. The author
archive and extracted XML are sealed by SHA-256. These population changes must
be distinguished from the older sampled results in paper tables.

All 82 final checkpoint identities were checked against completed training and
evaluation receipts: 64 canonical A–D × E1/4/16/32 × K1/12/50/200 checkpoints
at seed 1234, plus 18 additional B checkpoints at seeds 5678/91011,
E1/16/32 and K1/12/200. The paper's D-ladder cohort contains 16 of these.
Intermediate checkpoints are excluded. Every K1 checkpoint now receives the
complete multilingual suite, expanding the old English-only policy.

The scoring contract remains zero-shot, full-option continuation likelihood,
the sealed study tokenizer, BF16 and a 2,048-token context. The complete input
audit found **62 option requests requiring standard left-context truncation**;
no answer continuation is truncated, and the longest target is 607 tokens.
Raw and normalized accuracy use the pinned task definitions, including their
original answer-option character lengths and first-maximum tie behavior.

## Measured H100 budget

Completed campaign usage from Slurm allocation elapsed times was **164.312
H100-hours**: A **9.626**, B **31.273**, C **47.413**, and D **76.000**.
The tables below retain the original calibration forecasts for comparison;
they are not measurements of the completed campaign.

| Final-checkpoint cohort | Forecast, H100-hours | 50% reserve above upper estimate |
|---|---:|---:|
| All 82 | 231.0–243.7 | 365.6; round to **370** |
| Canonical 64 | 204.3–214.1 | 321.1 |
| Paper D-ladder 16 | 100.6–103.8 | 155.7 |

| Complete benchmark, all 82 checkpoints | Forecast, H100-hours |
|---|---:|
| Belebele | 26.7–27.5 |
| Global MMLU | 128.5–135.4 |
| HellaSwag | 64.2–69.0 |
| Uhura ARC Easy | 3.8–3.9 |
| XCOPA | 3.3–3.4 |
| XStoryCloze | 4.4–4.6 |

Global MMLU and HellaSwag account for most of the cost. No per-benchmark caps
have been selected. A 370-hour reserve is equivalent to 46.3 hours at eight
continuously occupied H100s or 23.1 hours at 16, excluding queue delays,
scheduling gaps and the long tail of uneven job durations.

The estimate uses actual final K200/seed1234 checkpoints for all **16
architecture cells**, A–D × E1/4/16/32, on one H100 each. The expanded timing
set contains 64 questions per task-language cell, 54,912 likelihood requests;
this sample is for timing only. Full evaluation uses the entire frozen data.
CUDA reported 99,951,706,112 bytes of GPU memory on the allocated H100s. The
largest model, about 9.73 billion stored parameters, passed the single-GPU and
2,048-token context gates at EP1.

Two extrapolations are retained: interpolation of measured per-request forward
time by batch width against the **complete** token-width histogram, and simple
request-count scaling. Timings are smoothed in 32-token bins; widths beyond the
measured range receive a conservative quadratic extension. Measured Python-loop
overhead is retained. Each benchmark job gets measured startup overhead with a
120-second floor, plus its request-weighted share of a 300-second full-suite
I/O allowance. The reserve is 50% above the larger estimate.

One seed and one K value per architecture were calibrated. Routing differences
across K/seeds, large-file I/O, simultaneous checkpoint loading, and shared
storage contention remain extrapolations. The reserve is not a guaranteed upper
bound. The earlier A40 estimates, hypothetical H100 speedup table and 82-job
combined-suite draft are superseded by this measured 492-job plan.

## Hardware optimization decisions

The accepted layout uses one H100 per model-benchmark job, EP1, pretokenized CPU
input caches, and measured fixed microbatches. The caches eliminate repeated
request tokenization while preserving input IDs, continuation masks and scores.
A and B control runs had **exactly equal complete score vectors** with and
without the caches. Fixed microbatches are:

| Ladder | E1 | E4 | E16 | E32 |
|---|---:|---:|---:|---:|
| A | 64 | 64 | 64 | 64 |
| B | 64 | 64 | 64 | 32 |
| C | 16 | 32 | 16 | 8 |
| D | 16 | 16 | 8 | 8 |

Automatic batch calibration was implemented and tested, but is **disabled in
this campaign**: larger batches improved A/B scoring throughput by about
2.1×/2.8× while changing some full-vector answer predictions. Small numerical
probe checks alone did not establish benchmark-level equivalence. Two scoring
processes per GPU preserved scores but gave no aggregate speedup, so that
configuration was also rejected. All trials and rejected candidates remain in
the audit artifacts.

A complete A-E32 Belebele pilot evaluated 109,800 questions across all 122
languages: 439,200 option requests took 313.3 seconds of scoring and 359.7
seconds for the complete wrapper, with all correctness gates passing. A
45-second telemetry sample averaged 55.8% GPU utilization (46–61%). Thus this
package has validated efficiency improvements, but **does not establish full
GPU saturation or the maximum achievable throughput**.

### Live utilization audit, 2026-09-20 around 04:53 CEST

Two running B/E16 full Global MMLU jobs were sampled for 45 seconds each via
read-only steps within their existing single-H100 allocations:

| Job | Node | Mean GPU utilization | Range | GPU memory used | Mean power |
|---|---|---:|---:|---:|---:|
| 3302901, K200/seed1234 | gpu1007 | 44.8% | 41–47% | 4,860 MiB | 217 W |
| 3302913, K200/seed91011 | gpu1011 | 38.8% | 38–40% | 4,854 MiB | 193 W |

Both samples cover active scoring, with the SM clock steady at 1,980 MHz.
They establish headroom on these B models; they do not measure tensor-core
MFU or the larger C/D models. NVIDIA's installed tool defines GPU utilization
as time with one or more kernels executing, so its inverse is not a measured
speedup factor.

Source inspection identifies concrete optimization targets: fixed small
microbatches, synchronous CPU batch construction and score transfer, explicit
CUDA synchronization around every forward, unfused attention, disabled CUDA
graphs, and extensive same-forward routing diagnostics. The diagnostic loop
groups length-sorted requests by their original 128-request source blocks and
launches separate indexing/reduction/update operations for each block in every
MoE layer. Across the complete Global MMLU input, a batch of 64 touches an
average of 31.8 source blocks (median 29; 95th percentile 53). This strongly
motivates profiling and vectorizing the diagnostic accumulation. The bounded
exact routing traces copy only the first two source requests to CPU; those
copies are not an every-batch cost. These are code-level candidates, not a
profiled attribution of elapsed time.

The previous A/B large-batch trials demonstrate potential 2.1×/2.8× scoring
speedups, but changed 0.36%/0.45% of raw answer predictions and 0.37%/0.59% of
normalized predictions in their 19,600-question controls. Such changes require
a numerical-reference investigation; prediction changes alone do not prove
that larger batches are incorrect. The current campaign retained its fixed
protocol. A next optimization should first reduce diagnostic and scheduling
overhead while preserving the exact batches, then validate larger batches
against an appropriate reference. The whole-campaign gain remains unmeasured:
C/D account for about 70% of the original forecast, and the prior automatic
batch trial did not show comparable speedups for them.

Raw telemetry, CPU receipts and the exact batch-structure calculation are in
the campaign's `monitoring/utilization_audit/`, including `summary.json`.

### Longest-first queue ordering, 2026-09-20 05:13 CEST

At the user's request, existing pending jobs were reordered by descending
calibrated upper runtime using small nonnegative Slurm `Nice` offsets (0–102).
The prepared plan covered 196 pending jobs; 192 received a changed offset and
the four longest retained `Nice=0`. No jobs were resubmitted or requeued.
Original IDs, submission/eligible times, accumulated queue age, resources,
benchmark specifications and collector dependencies remain intact. Running
jobs were excluded from the updates.

The final live check verified descending duration order across all 192 jobs
still pending; four other planned jobs had started. The Slurm age component is
recomputed when updating `Nice`, so the unchanged zero-offset tier was also
refreshed before verifying. The queue can still backfill shorter jobs where
resource availability prevents a longer job from starting.

The campaign's `monitoring/queue_priority/` records the original queue, planned
offsets, exact update commands and final verification. Its ETA helper now uses
live priorities and retains submission order as a counterfactual. At 05:13,
with 25 H100s continuously available, it forecast results including one hour
of collection at 13:25–13:44 CEST, versus 17:07–17:29 under submission order.
This is a scheduling simulation, not a guaranteed finish time; Slurm's current
wall-limit-based plan remained conservative, with the last short jobs ending
around 02:00 CEST on September 21 before collection.

## Validation and evidence

The final package validation reports 492 jobs, 1,021,935 questions and 4,042,495
requests per checkpoint. Source, input and specification hashes match. All
job scripts pass Bash syntax checks. The focused native batching, full-suite,
Stage 1 benchmark and Stage 2 preparation tests pass: **35 tests**. Submission
tests verify 492 independent GPU submissions, one dependent CPU collector and
duplicate-submission rejection.

The full CPU token-cache audit validates all 4,042,495 request windows and
compares 641 selected windows directly with tokenizer output. It peaks at
23.08 GiB host RSS. Prompt rendering matches 67,600 compatible requests from
the previous manifests exactly; the changed Lite/English populations are
explicitly excluded from that comparison. Metric checks match the actual
pinned harness `ConfigurableTask.process_results` in 1,356 cases spanning all
226 task-language cells. Native scoring retains checkpoint parity, replica and
dropless-routing gates, finite-score checks and exact option coverage.

The audit root is
`outputs/stage1_benchmark_jointmoe/stage1_full_final_budget_20260920/`:

- `h100_pilot/final_receipt.json` and `slurm_accounting.txt`: 34 completed
  measurements, optimization decisions, charged 3.777 H100-hours and released
  allocation IDs 3302496, 3302511, 3302512 and 3302513. Parent allocations show
  cancellation because they were deliberately released after their steps.
- `h100_pilot/scores/`: raw timing, scores, hardware and correctness receipts.
- `h100_pilot/cache_and_context_validation.json`, `concurrency_comparison.json`
  and `full_belebele_gpu_telemetry.csv`: optimization and long-context evidence.
- `full_data_issues.json`, `full_rendering_parity.json`,
  `harness_metric_parity.json`, `full_cache_validation.json`: data and metric
  audit receipts.
- `final_unit_tests.log`, `prepare_submission_492.log` and
  `submission_validation_492.log`: preparation and final checks.
- `superseded_82_job_draft/`: retained planning history; do not submit it.

Maintained code is in
`src/multilingual_megatron/experiments/thesis/stage1_benchmarking/full_suite_{data,budget,campaign}.py`;
native batching and token-cache helpers live in the benchmarking stage. Cluster
paths and resource settings are in
`configs/benchmarks/stage1_full_final_h100.json`. Generated data, snapshots and
pilot outputs remain ignored artifacts. The paper and historical result tables
are not overwritten by preparation; replacing reported metrics requires the
completed full-campaign outputs.
