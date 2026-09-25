# Stage 1 paper benchmark execution audit

**Current release: submitted on 2026-09-25.** All 1,148 jobs are queued in
`gpu_h100`; collector `3418460` is queued with dependencies on all jobs.
The submission and queue receipts are in the package directory below. The user-approved efficient
policy uses fixed model-specific batches 64–256 on H100. All 24 larger-batch
diagnostics and all 1,148 full job specs passed execution validation; 44 tests
and three Slurm test-only checks passed. Estimated cost: **162.1 H100 GPU-hours**
(about 10.1 compute-hours at 16 GPUs, plus queue time). The September 25 scheduler
dry run estimated H100 starts on September 28; scheduling may change.

Package: `outputs/stage1_benchmark_jointmoe/stage1_paper_h100_efficient_20260925/`.
Submission was explicitly requested and completed; do not rerun `submit.sh`. See
`submission.json` for all accepted job IDs.
Its README documents the fixed batch matrix, commands, cost assumptions and
numerical sensitivity. Larger batches changed 51/576 sampled classification
cells; the largest change was two answers out of 16, and the largest sampled
E/K contrast change was 18.75 percentage points. This establishes execution
readiness under the requested efficient policy, not cross-batch invariance or
unchanged full-corpus conclusions. Historical paper evidence is still unchanged.

Audit date: 2026-09-25. **The current paper benchmark evidence does not satisfy
the requested common-GPU/common-execution policy.** The user selected H100 for
all benchmark evaluations. Replacement results are not yet available.

## Verified paper lineage

The paper's `scripts/benchmark_evidence_metrics.json` points to
`outputs/benchmark_review/stage1_complete_diagnostics_20260921_v2/report_final`.
All six portable source-table hashes match that report. Its analysis receipt
binds three metric collections, whose hashes also match:

| Campaign under `outputs/stage1_benchmark_jointmoe/` | Evaluations | GPU |
| --- | ---: | --- |
| `stage1_full_final_h100_20260920` | 492 | H100 |
| `stage1_candidate_full_a40_20260921` | 246 | A40 |
| `stage1_extension_full_a40_20260921_ready` | 410 | A40 |

All 1,148 referenced score-spec file hashes verify. All 1,148 launcher receipts
report completion with return code zero. The H100 campaign's saved Slurm
accounting contains 492 single-H100 allocations; supplementary accounting and
GPU telemetry identify A40 allocations. This is historical execution evidence,
not an inference from profile filenames.

The audit and per-evaluation inventory are in
`outputs/benchmark_review/stage1_h100_standardization_20260925/`:
`audit.py`, `audit.json`, and `inventory.csv`. Reproduce with the `bridge-train`
Python interpreter. The audit reads historical evidence without changing it.

## Conditions that match and differ

Across campaigns, each checkpoint has identical checkpoint bindings and model
recipe payloads. All use the same tokenizer SHA-256
`54a25a061df0cfba143ca8af3380e4d6c4caccf2ea1c80d25ff011c407c187e8`,
one scoring process/GPU, 2,048-token context, BF16 mixed precision, EP1 and
unfused attention. Engine commit identifiers agree across the three source
manifests.

Hardware and Python environment paths differ: `bridge-train` for H100 versus
`bridge-train-a40-cu126` for A40. These paths alone do not establish exact
installed-package versions. Several native runner/spec/token-cache source
hashes also differ; differences require semantic inspection before asserting
equivalence. The current checkout differs from the historical snapshots too.

Configured microbatches were:

| Size | Main suite and candidate suite, E1/E4/E16/E32 | Extension suite, all E |
| --- | --- | ---: |
| A | 64 / 64 / 64 / 64 | 32 |
| B | 64 / 64 / 64 / 32 | 16 |
| C | 16 / 32 / 16 / 8 | 8 |
| D | 16 / 16 / 8 / 8 | 4 |

Within each campaign and fixed size/expert configuration, batch sizes were
consistent across K and seeds. Across expert counts and task suites they were
not universally equal. Task-specific prompts, demonstrations and scoring rules
are intentional protocol differences and must remain fixed within each task.

## Batch policy for the replacement

Using one batch size for every model is sufficient for matching that setting,
but is not inherently required for a scientifically valid evaluation. Different
batch sizes are acceptable only with disclosed settings and evidence that
numerical sensitivity does not materially affect the reported comparisons.
Changing batch size is not a training intervention during inference, but can
change floating-point results and subsequent MoE decisions.

Do not treat automatic memory-fit calibration as numerical validation. Earlier
A/B H100 controls changed 0.37%/0.59% of normalized answer predictions over
19,600 questions. Those are prediction disagreement rates, not accuracy drops,
and do not establish which configuration is more accurate. See
`docs/stage1_full_final_benchmark_budget.md`, Hardware optimization decisions.

User-selected policy: calibrate before scoring, then freeze the highest
commonly supported batch size per A/B/C/D size tier, shared across E, K and seeds.
Keep request ordering, padding/bucketing policy and treatment of the final
batch fixed. No silent OOM-driven batch reduction or periodic recalibration
during an accepted evaluation. An execution-setting change requires a separate
attempt and renewed validation.

Before a full rerun:

1. Seal one H100 runtime: scorer source, engine revisions, Python packages,
   CUDA/driver/Transformer Engine versions, precision, attention backend,
   topology and deterministic settings. Record the actual H100 model per job.
2. Preserve all 82 checkpoint bindings, task manifests, tokenization, valid
   examples, exclusions, prompts, metric definitions and reporting cohorts.
3. Exercise all 16 size/expert architectures on representative tasks and
   longest inputs. Calibrate from memory and timing, never favorable scores.
4. Declare numerical acceptance limits before the pilot. Compare full score
   vectors, answer disagreement, per-task/per-language metrics, and paired
   expert/coverage contrasts against a common reference batch. Check language
   likelihood metrics as well as multiple-choice accuracy. A small probe
   cannot certify the complete suite, and identical batch size alone does not
   establish cross-hardware equivalence.
5. Determine reuse only after comparing the full frozen execution contract.
   At least 656 A40 evaluations require replacement. Altering the accepted
   H100 batch/source/environment contract may require replacing its 492
   evaluations as well; do not silently retain incompatible old results.
6. After scoring and collection pass, regenerate analysis and paper assets
   from an explicitly H100-only accepted inventory and verify its lineage.

## Capacity pilot submitted

The user requested trying the highest common batch size. A bounded H100 pilot
was submitted as jobs **3413358–3413373**, one GPU for each of the 16 A/B/C/D ×
E1/4/16/32 architectures at K200/seed1234. Each job has a 30-minute limit:
**8 H100-hours maximum allocated time** across the pilot. All 16 were pending
at the initial scheduler check; no capacity measurements were available then.

Profile: `configs/benchmarks/stage1_h100_batch_calibration.json`.
Package: `outputs/stage1_benchmark_jointmoe/stage1_h100_batch_calibration_20260925/`.
Implementation: experiment-owned `stage1_benchmarking/batch_calibration.py`.
Sixteen focused CPU tests passed (calibration selection and existing native
batching tests); native score-spec validation and generated shell syntax checks
passed for every prepared job.

The pilot uses 512 long, frozen NTREX requests, retaining complete document
windows and original cached token IDs. It pads to 2,048 positions, probes powers
of two from reference batch 4 up to 512, and retains 15% GPU-memory headroom.
It uses the existing native scorer's bounded probes, with a 600-second
calibration cap per job. Its 0.01 absolute log-likelihood probe tolerance is
only a preliminary rejection gate, not the paper's metric/contrast acceptance
criterion. The reported tier candidate is the largest batch explicitly measured
as passing on every expert configuration; a memory projection may stop growth
before a larger size is attempted. This establishes a conservative tested
candidate, not the absolute maximum integer batch size. Full-width padding is
a stress-test setting, not an implicit change to the final scoring policy.

Full reruns and paper replacement still require the benchmark-level numerical
gate above. Historical results and the paper remain unchanged; the requested
common-execution standard is not yet achieved.

## Submission-readiness validation in holder 3413356

The capacity pilot completed on all 16 H100 architectures. Its provisional
common batches were A/B=128 and C/D=4. The user subsequently authorized the
remaining validation and package preparation using the existing one-H100
allocation `3413356` on `gpu1203`; production submission was not requested.

Live inventory confirmed an idle NVIDIA H100, 95,830 MiB reported memory and
driver `595.71.05`, with no unexpected steps. All GPU work uses `srun --jobid`
inside that holder. The holder itself must not be cancelled by this workflow.

The representative panel contains 1,537 likelihood requests from all 14
benchmark configurations, two language variants each and 16 document-length
quantiles per language. All answer options and document windows are retained;
token IDs, prompts and scoring definitions come from the sealed full inputs.
It covers all 16 architectures at K200 and all eight E1/E32 endpoints at K12,
seed1234. This supports paired expert/coverage numerical comparisons; it is not
a new scientific seed replication or exhaustive full-corpus invariance proof.

Predeclared acceptance: zero changed answer decisions, maximum absolute
request log-likelihood difference 0.01 and maximum per-scored-token difference
1e-5, relative to fixed batch4. Task metrics and E/K contrast changes are also
reduced with the existing canonical collectors. Production will have no
automatic batch changes.

The first A/E1 K12 and K200 comparisons rejected batch128, with maximum request
score differences 1.746 and 1.562 respectively. Step `3413356.1` was stopped;
the holder and all evidence were preserved. A descending shared-tier search
tests smaller batches against the same reference, followed by the complete
24-checkpoint paired panel at the selected fixed sizes. A single failed
architecture is sufficient to reject a shared-tier candidate. Batch4 is a
declared reference protocol, not a claim of exact-arithmetic ground truth.

Evidence and scripts:
`outputs/benchmark_review/stage1_h100_standardization_20260925/` contains
`rejected_initial_batches.json`, `validation/`, `batch_search/`, and the fresh
`validation_final/` panel when generated. The new experiment-owned
`stage1_benchmarking/h100_release.py` prepares and checks a 1,148-job replacement
without mutating historical artifacts. It requires a passed numerical receipt,
seals the software/runtime, preserves source checkpoint/data bindings, provides
task-specific collection, and refuses duplicate submission journals. No
production jobs have been submitted by this readiness work.

### Final batch policy and PMI panel completion

The descending A/B screen rejected every tested larger power-of-two candidate
through batch8. Together with the C/D capacity-pilot rejections, this selects
**A=B=C=D=4**. This is the largest accepted tested shared policy, not a proof
that every intermediate integer batch fails. Memory capacity alone is not the
limiting criterion: the larger batches changed likelihoods beyond tolerance.

The initial panel collector exposed two issues before release sealing:

- Two GlobalMMLU request windows already had source-context truncation. The
  collector now requires exactly the sealed token-cache truncation for every
  request, rather than incorrectly requiring zero truncation everywhere.
- The panel sampler selected conditional X-CSQA rows by document ID but omitted
  160 unconditional rows whose source document IDs use an offset. These are
  required by the primary `acc_pmi` metric. A supplementary panel scores both
  copies at batch4 for each of the same 24 checkpoints, with separate diagnostic
  request/document identities. Token IDs and source mapping are preserved.
  The complete metric check combines these scores with the original panel;
  historical score files are never edited. The supplementary repeat is within
  one checkpoint load; the main paired panel uses separate loads.

The full production request manifests already contain the unconditional rows;
this was a diagnostic-panel construction issue. The readiness check must pass
all 14 primary metrics, including X-CSQA PMI, before sealing the release.
Evidence is in `pmi_completion/`, `validation_final/acceptance.json` (when
complete), and `finalize.log` under the audit directory above. Failed diagnostic
attempts retain their logs separately. No tolerances were relaxed.

### User policy revision: prefer efficient model-specific batches

After reviewing the batch4 projection, the user explicitly preferred larger
batches per model configuration to save GPU-hours. This supersedes the shared
A/B/C/D batch policy and the tight request-level comparison to batch4 as a
release requirement. The batch4 finalization process was stopped before any
production submission. Its results remain diagnostic reference evidence.

The revised target is a measured memory-safe batch per size/expert architecture,
fixed across K, seeds and benchmark tasks, on the same H100/software/scoring
contract. Batch4 is not numerical ground truth. Larger-batch sensitivity must
be reported at the primary-metric/comparison level, rather than automatically
rejecting every request-score difference. Runtime estimates must be recomputed
for the revised policy; the 1,059 GPU-hour batch4 projection is superseded.

For context, summing all 1,148 historical launcher receipts gives 318.05 actual
GPU-hours: 162.35 main H100, 27.89 candidate A40, 127.81 extension A40. Historical
main/candidate batches ranged from 8 to 64; extension batches were A32/B16/C8/D4.
These are measured launcher runtimes, whereas the new budget is an extrapolation.
See `historical_runtime_comparison.json` in the audit directory.

Measured candidates for the efficient policy (E columns are expert counts):

| Tier | E1 | E4 | E16 | E32 |
|---|---:|---:|---:|---:|
| A | 256 | 256 | 256 | 128 |
| B | 256 | 128 | 128 | 128 |
| C | 128 | 128 | 128 | 128 |
| D | 128 | 128 | 128 | 64 |

The six C/D MoE candidates completed fixed-batch, full-2048-width stress tests
on the reserved H100. The remaining candidates come from the measured original
capacity receipts. These are conservatively selected tested powers of two with
15% memory headroom, not an exhaustive maximum-batch proof. All production jobs
will use one frozen value for their tier/expert architecture across K, seeds,
and benchmark tasks, with no adaptive enlargement or implicit fallback.

`efficient_validation/` contains a fresh complete panel including the previously
omitted PMI rows. Four diagnostic copies provide more width-bucket timing
samples at the larger batches; primary metrics are computed only from the
original 1,697 requests. Its metric/contrast comparisons to batch4 are a
sensitivity report, not an invariance gate. Runtime acceptance still requires
finite scores, complete source request/token coverage, identical source
truncation, native scoring parity, replica agreement, zero routing drops, and
memory headroom. These diagnostics do not replace full paper evaluations.
