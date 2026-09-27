# Supplementary Stage 1 benchmark pilot on A40

Prepared on 2026-09-21 following the
[candidate assessment](../result_analysis/stage1_full_benchmark_scaling_20260920/candidate_benchmarks.md).
Scope: eight final checkpoints, A/D × E1/E32 × K12/K200, seed 1234.
Each benchmark × checkpoint is a separate single-A40 job: 24 pilot jobs.
Four short startup/scoring checks cover the four A/D × E1/E32 architectures
at K200 before pilot submission is allowed. This is an exploratory supplement;
the historical six-family campaign and manuscript remain unchanged.

Profile: `configs/benchmarks/stage1_candidate_pilot_a40.json`.
Campaign: `outputs/stage1_benchmark_jointmoe/stage1_candidate_a40_20260921/`.

## Expansion to all final checkpoints

The user subsequently authorized expansion to all 82 final checkpoints. The
separate package is
`outputs/stage1_benchmark_jointmoe/stage1_candidate_full_a40_20260921/`, configured
by `configs/benchmarks/stage1_candidate_full_a40.json`. Its 246 evaluation cells
reuse the 24 pilot jobs and submit the remaining 222 as separate single-A40
jobs. The matrix includes the 64 main-study finals and all 18 existing B-scale
seed-repeat finals, across K=1/12/50/200 and E=1/4/16/32. It does not add
intermediate training checkpoints. The original six benchmark families are
already complete for all 82 finals and need no rerun.

The frozen questions, supported languages, exclusion ledger, tokenizer, score
normalization and batch sizes are preserved. A40 checks cover all 16 A/B/C/D ×
E1/E4/E16/E32 architectures: four checks are reused and 12 new checks must pass
before submission of the remaining evaluations. Reused scoring specs and score
directories retain their original provenance; the full collector validates them
alongside new results. Source parity checks permit orchestration changes while
requiring the pilot's scoring implementation and external engines to match.

The full package exposes `submit.sh --phase smoke`, `submit.sh --phase full`,
`validate.sh`, and `collect.sh`. Submission orders jobs by measured A40 startup
timings weighted by the full input-length distributions; Slurm controls
concurrency. `a40_budget.json` separates the predicted cost of 222 new jobs
from the 24 reused jobs. Timeout allowances total 273 A40-hours for new full
evaluations, plus four hours for the 12 new startup checks; these are upper
allocation allowances, not expected consumption.

Expected final coverage is 246 model/benchmark results, 738 cohort summaries,
and 7,708 model/benchmark/language cells over the same 66 distinct supported
languages. Every remaining valid question is evaluated; MultiBLiMP languages
outside the study's K200 language set are outside this frozen campaign.

**Completed at 02:33 CEST on 2026-09-21:** all 246 evaluations completed with
exit code zero, collector `3315390` completed, and the monitor verified all
738 cohort summaries and 7,708 language cells with no failures. Slurm accounting
records 28.48 A40-hours for the evaluations, including 3.59 hours of reused
pilot jobs and 24.89 hours of newly submitted jobs; startup checks are separate.
The completion receipt is `monitoring/completion_receipt.json`. Final outputs
are `metrics.json`, `benchmark_metrics.csv`, `language_metrics.csv`, and
`category_metrics.csv` in the full campaign directory. The forecasts and
partial snapshots below are historical and are superseded by this receipt.

Launch receipt: all 12 additional checks (`3315049`–`3315060`) completed with
exit code zero and passed scoring checks. The 222 new evaluations were submitted
as `3315066`–`3315287`, with dependent collector `3315288` and read-only CPU
monitor `3315289`. At 01:18 CEST on 2026-09-21, 21 new evaluations were running
and 201 were queued, with no detected failures. The original pilot finished
all 24 evaluations and its collector produced all 72 summaries and 752 language
cells. The full campaign reuses those results without submitting them again.

Collection correction at 01:49 CEST: XCOMPS has no English, so its K1
trained-language cohort is empty. The CPU summary now records zero languages
and samples with null accuracy/margin and an explicit not-applicable status.
It previously indexed an empty list. Collector `3315390` replaces pending
collector `3315288`; monitor `3315289` follows the updated submission journal.
The replacement uses `collection_revision_v2/source/`, with its sole source
change and submission recorded in that directory. GPU jobs, frozen scoring
sources, inputs, scoring specs and campaign manifests are unchanged. Sixteen
focused candidate/full-suite tests passed, including the empty-cohort case.
For manual collection, use the recorded replacement script rather than the
original `collect.sh`, which still points to the original frozen source.

The first [candidate-results analysis](../result_analysis/stage1_full_benchmark_scaling_20260920/candidate_results.md)
freezes 49 completed evaluation cells at 01:53 CEST. Its main comparisons use
the balanced, complete 24-job pilot; the additional finished jobs are reported
separately. It does not treat queue completion order as a representative sample.

The measured startup forecast is 29.95 additional A40-hours for the 222 jobs,
with a broad 20.97–56.03-hour range. The 12 additional startup checks consumed
about 0.20 A40-hours. At 21 concurrent GPUs the central completion forecast is
around 02:45 CEST, with approximately 04:00 CEST as a conservative allowance;
changes in queue availability can extend it. This is a launch-time estimate,
not a completed-runtime measurement. See `a40_budget.json` and
`monitoring/launch_receipt.json` in the full package. The monitor records
reused and newly submitted jobs separately and verifies final coverage.

## Pilot launch and observations

Launch receipt: all four A40 checks (`3314335`–`3314338`) completed with exit
code zero. The largest D/E32 model peaked at 29.85 GiB; parity and dropless
routing checks passed. All 24 full pilot jobs were submitted as
`3314340`–`3314363`, followed by dependent CPU collection job `3314364`.
Slurm initially ran 21 GPU jobs and queued three; all subsequently started.
At the first full-run check, nine had completed with exit code zero and the
others were running. Current status must be refreshed from Slurm/score receipts.

Follow-up at 00:44 CEST on 2026-09-21: 18 pilot jobs completed and passed the
CPU result collector's hash, coverage, scoring-parity, truncation, and routing
checks; six D/E32 jobs remained running, with no detected failures. The user
confirmed finishing this eight-checkpoint pilot before any expansion to the
82-checkpoint matrix. The measured-progress estimate was 01:15–01:45 CEST for
all pilot results, allowing for the longer inputs at the end and CPU reduction;
collector queue delays can extend that estimate. The timestamped estimate and
progress evidence are in `monitoring/pilot_followup_receipt.json`.

Read-only monitor job `3314382` is running on one CPU, with no GPU allocation.
It checks the scheduler every 60 seconds and writes `monitoring/status.json`,
`monitoring/failures.json`, and `monitoring/history.jsonl`. It stops when all
pilot jobs and the collector are terminal; a successful final check requires
24 distinct model/benchmark results, all three reporting cohorts, and all 752
model/benchmark/language cells. Failed jobs are recorded, not automatically
resubmitted. The monitor uses its own source snapshot under `monitoring/`;
the submitted scoring snapshot remains unchanged.

The startup timing extrapolation is about 4.2 A40-hours for the 24 jobs, with
a broad approximately 3–7.5-hour range; the slowest D/E32 XCOMPS job is forecast
at about 46 minutes (roughly 32–71 minutes). These estimates discard warmup
batches and weight the measured length buckets by the complete request-length
histograms. They remain extrapolations. See `a40_pilot_forecast.json`; full-run
timings supersede these forecasts when available.

## Frozen evaluation contract

| Benchmark | Training languages covered at K200 | Valid questions/checkpoint | Likelihood requests/checkpoint | Primary metric |
|---|---:|---:|---:|---|
| MultiBLiMP | 61 | 97,950 | 195,900 | Strict preference for grammatical sentence, raw sentence log probability |
| X-CSQA | 16 | 15,972 | 159,720 | PMI answer accuracy on the complete labeled validation splits |
| XCOMPS | 17 | 241,920 | 483,840 | Strict preference for acceptable sentence, raw sentence log probability |
| Total | 66 distinct languages | 355,842 | 839,460 | Report tasks separately |

All eight models use the same questions. Supported K200 languages are evaluated
even when untrained at K12, with training-membership labels. The collector
reports all-supported, fixed-common-K12, and trained-at-current-K summaries.
Common-K12 support is 9/12/7 for MultiBLiMP/X-CSQA/XCOMPS respectively. Those
cohorts are fixed within each task when comparing K12 with K200.

The source audit contains 358,206 rows. Under the user's existing policy of
excluding invalid questions and recording every exclusion, it removes:

- 28 X-CSQA questions with empty answer options;
- 6 XCOMPS pairs with an empty sentence;
- 2,330 XCOMPS pairs with exactly identical acceptable/unacceptable strings.

No MultiBLiMP row is excluded. Every excluded row retains its source ID,
language, reason, group, and document hash in `data/excluded_questions.csv`
and `data/invalid_source_audit.json`. No question is sampled from the remaining
full splits. The 559-question startup subset is explicitly diagnostic only;
it selects first, last, and longest examples across all 94 task-language cells.
It is not used as a benchmark result.

Minimal-pair inputs preserve complete source sentences without an added prompt
or leading space. An empty context uses the study tokenizer's declared context
token. All sentence tokens are scored. Exact score ties count as incorrect,
matching strict probability preference; reporting a first-argmax score with
gold always first would inflate these results. Raw margins and token/byte
normalization sensitivities are retained. XCOMPS also reports an explicit
sensitivity that restores identical pairs as deterministic strict-comparison
failures, making the denominator effect inspectable.

X-CSQA uses `Question: {stem}\nAnswer:` followed by the space-prefixed answer.
PMI subtracts the same answer's log likelihood under `Answer:`. Raw, token-
normalized, and byte-normalized accuracy remain diagnostics. This frozen
English-label cloze/PMI template is a declared pilot protocol, not a claim of
exact replication of every FineWeb2 language-specific prompt.

The current MultiBLiMP author scorer sums token log probabilities and uses a
strict comparison, consistent with the paper's sentence-probability metric:
`jumelet/multiblimp`, commit `e05dba5385d825a9e2e0aaad67e8803e42dd36a3`,
`src/lm_eval/score.py` and `scripts/lm_eval/eval_model.py`. This was checked
directly; the local harness README's normalization warning concerns a different
implementation/version. Dataset revisions come from the frozen coverage audit
and are recorded with file hashes in `data/source_inventory.json`.

## Runtime and evidence

The profile uses the existing A40 CUDA 12.6 environment and native Megatron
checkpoint scorer, one GPU with EP1 per job. It preserves checkpoint/model
contracts, the study tokenizer, BF16 settings, scoring parity checks, and
zero-dropped-assignment routing checks. Inputs are pretokenized and length
sorted. Any context truncation, missing label, unsupported long target, score
coverage mismatch, or failed runtime check prevents collection as a valid result.

Fixed starting microbatches are A/E1=64, A/E32=64, D/E1=16, D/E32=8. Startup
checks establish A40 feasibility. Automatic enlargement remains disabled:
earlier full-vector tests changed some close answer rankings, so this pilot
does not claim adaptive batching is numerically interchangeable. The launcher
attempts GPU utilization/memory/power logging every five seconds, but those
CSVs were empty at the follow-up check. An independent read-only query inside
the running allocation confirmed A40 activity (55–59% utilization and 31,409
MiB used in the short XCOMPS probe); this is a spot check, not an average over
the campaign. Native forward timings and request progress remain available.
A40 throughput must be measured; H100 timings are not an A40 estimate.

Timeout allowances are 45 minutes per A job, 120 minutes per D job, and
20 minutes per startup check. Their sums are 33 A40-hours for the pilot and
1.33 additional A40-hours for startup checks. These are upper allocation
allowances, not expected runtime. Jobs are submitted with the longer ones
first, without modifying scheduler priority. Slurm handles concurrency.

The campaign snapshots orchestration sources, validates external engine
hashes, and refuses repeated submissions of the same phase. The pilot phase
requires completed, validated startup results. A dependent CPU job collects
the complete pilot automatically. Missing results produce a partial report and
a nonzero collection status.

## Commands and artifacts

The canonical preparation commands, through `conda run -n bridge-train`, are:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_benchmarking.candidate_data download \
  --profile configs/benchmarks/stage1_candidate_pilot_a40.json \
  --output outputs/stage1_benchmark_jointmoe/stage1_candidate_a40_20260921/data
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_benchmarking.candidate_data freeze \
  --profile configs/benchmarks/stage1_candidate_pilot_a40.json \
  --output outputs/stage1_benchmark_jointmoe/stage1_candidate_a40_20260921/data
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_benchmarking.candidate_campaign prepare \
  --profile configs/benchmarks/stage1_candidate_pilot_a40.json \
  --output outputs/stage1_benchmark_jointmoe/stage1_candidate_a40_20260921
```

The actual preparation used the explicit `bridge-train` conda prefix. GPU
scripts use the A40 environment pinned in the profile. Prepared packages expose
`validate.sh`, `submit.sh --phase smoke`, `submit.sh --phase pilot`, and
`collect.sh`. Do not rerun a submitted phase; inspect its journal first.

Inspect `campaign.json`, `specs/`, `source_manifest.json`, and
`submission_smoke.json` / `submission_pilot.json` for precise job/checkpoint
bindings. Startup evidence is in `a40_smoke_gate.json`. Final outputs are
`metrics.json`, `benchmark_metrics.csv`, `language_metrics.csv`, and
`category_metrics.csv`. Per-question likelihoods and timing/health evidence
remain under `scores/`.

Validation: focused candidate and existing full-suite tests cover exact
sentence handling, strict ties, PMI subtraction, missing-label rejection,
score/token binding, serialization stability, submission gating, and shared
Slurm-launcher routing. Source exclusions are verified against every source
row before freezing. No pretraining-data contamination audit or independent
training-seed replication is implied by this pilot.
