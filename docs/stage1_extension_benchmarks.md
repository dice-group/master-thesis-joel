# Stage 1 additional multilingual benchmarks

Prepared on 2026-09-21 after the
[DICE implementation assessment](../result_analysis/stage1_full_benchmark_scaling_20260920/candidate_benchmarks.md).
The package evaluates five additional benchmark families on all 82 final
checkpoints: the 64 main-study finals and 18 existing B-scale seed-repeat
finals. Each benchmark family × checkpoint is one independent single-A40 job,
giving **410 full evaluation jobs**. All available valid test items are retained.

Profile: `configs/benchmarks/stage1_extension_full_a40.json`.
Ready package:
`outputs/stage1_benchmark_jointmoe/stage1_extension_full_a40_20260921_ready/`.
Frozen data are shared from the adjacent
`stage1_extension_full_a40_20260921/data/` directory; that earlier preparation
directory is not the submission package.

## Submit and wait

Completion update, 2026-09-21: all 410 evaluations and final collection are
complete. Two original jobs failed at torchrun startup with `EADDRINUSE`;
their unchanged sealed scripts succeeded as retries 3337753 and 3337754.
Collector 3337755 completed at 10:53:20 CEST. Failed attempts and retry
commands are preserved in `monitoring/recovery_20260921T0840Z/receipt.json`.
The original `monitoring/status.json` describes the initial failed attempts;
consult the recovery receipt and final `metrics.json` for recovered completion.

Future generated campaigns no longer derive rendezvous ports from Slurm job
IDs. The native benchmark launcher uses torchrun `--standalone` for single-node
jobs, allowing the rendezvous store to bind an OS-assigned port directly.
Multi-node launches retain their explicit shared endpoint. Existing sealed
campaign scripts and scientific results were not rewritten for this fix.

Run this once from the repository root on the login host:

```bash
bash outputs/stage1_benchmark_jointmoe/stage1_extension_full_a40_20260921_ready/submit.sh
```

The command verifies all frozen inputs and scripts, then submits the complete
evaluation matrix, a dependent CPU collector, and a CPU monitor. Slurm controls
concurrency. Jobs with the longest measured runtime projections are submitted
first. Every full job requests one A40; the monitor and collector request none.
No job submits another job.

Sixteen bounded startup checks cover A/B/C/D × E1/E4/E16/E32. If they have
already completed, submission verifies and reuses their results. On a fresh
package, the same command queues these checks and a CPU validation dependency
before releasing the full jobs. Failed startup checks cancel dependent jobs
instead of allowing invalid evaluations to run. All full jobs require a
successful startup receipt bound to this exact campaign.

`submission_full.json` records every submitted job and dependency. Submission
uses a lock and refuses a second journal, preventing accidental duplicate
campaigns. If submission is interrupted, inspect that journal and Slurm before
repairing it; do not remove the journal and blindly rerun. Use the command
above, without a `--phase` override, for the complete unattended workflow.

The CPU monitor records `monitoring/status.json`, `monitoring/failures.json`,
and `monitoring/history.jsonl`. Failed evaluations are reported explicitly and
are not automatically resubmitted. Collection requires complete score coverage,
verified hashes, valid scoring checks, zero truncation, and zero dropped MoE
assignments. Success requires **410 benchmark results, 1,640 cohort summaries,
and 117,588 model/benchmark/language-variant cells**.

Final artifacts in the ready directory:

- `metrics.json`: complete, hash-sealed metrics and cohort summaries.
- `language_metrics.csv`: one row per model/benchmark/language variety.
- `benchmark_metrics.csv`: fixed reporting cohorts for scaling analysis.
- `monitoring/status.json`: final completion and scheduler-accounting evidence.

For read-only preparation validation, run the adjacent `validate.sh`. The
adjacent `collect.sh` can repeat CPU collection after evaluations finish.

Readiness verified at 03:04 CEST on 2026-09-21: startup jobs
`3319419`–`3319434` all completed with exit code zero, using 0.164 allocated
A40-hours in total. All 16 scoring checks passed. The complete NTREX cache
passed a separate CPU check of 15,821 windows and 12,572,158 target tokens with
zero truncation. Thirty-four focused tests passed. A dry run exercised all
410 full submissions plus collection and monitoring without submitting them;
Slurm's `--test-only` accepted representative GPU, collector and monitor
scripts. Receipts are `a40_smoke_gate.json`, `submission_dry_run.json`, and
`scheduler_readiness.json`. These checks preceded the full submission below.

Submitted at 03:12 CEST on 2026-09-21 following explicit user authorization:
all 410 evaluations were accepted as `3319493`–`3319902`, with dependent CPU
collector `3319903` and CPU monitor `3319904`. Startup checks were reused.
Initially 21 single-A40 evaluations were running and 389 were pending; the
longest projected jobs entered first. The monitor is running and refreshes
every 60 seconds. Live state, errors and launch health evidence are under
`monitoring/`; consult these receipts rather than treating the initial counts
as current. Do not run the submission command again for this package.

Launch follow-up at 03:16 CEST confirmed scoring progress in all 21 running
jobs across two observations, no detected native/Slurm errors and no scheduler
failures. GPU telemetry over the latest approximately one-minute window averaged
73.5% utilization across these jobs; maximum reported memory use was 31,397 MiB
of 46,068 MiB. This is early execution evidence, not final score validation.
The monitor had refreshed repeatedly and the collector retained its dependency
on all 410 evaluations. `monitoring/launch_receipt.json` records exact job IDs,
progress, telemetry, queue state and limits. The launch estimate is approximately
11:30–17:30 CEST on 2026-09-21 if roughly 21 A40s remain available; queue changes
or collection delays can extend it.

## Complete input inventory

Counts are per checkpoint. A language/script variety is a dataset evaluation
unit; it is not necessarily a distinct training-language identity.

| Family | Released varieties evaluated | Matched K200 training languages | Valid evaluation items | Likelihood requests |
|---|---:|---:|---:|---:|
| FLORES monolingual | 204 | 144 | 206,448 sentences | 206,448 |
| NTREX monolingual | 128 | 99 | 15,744 documents | 15,821 |
| ARC Easy EU20 | 20 | 20 | 47,448 questions | 189,749 |
| SIB-200 | 205 | 144 | 41,820 texts | 292,740 |
| Taxi1500 | 877 | 76 | 92,032 verses | 552,192 |

The four reporting cohorts are all available varieties, conservatively matched
K200 training languages, the fixed common-K12 languages, and languages trained
at the checkpoint's K. Regional references receive one combined language weight
in study cohorts. Unresolved mappings are excluded from those study cohorts;
an unmatched variety is not evidence that its language was absent from training.
Empty cohorts have null metrics and an explicit not-applicable status.

Sources and revisions, original files, normalized rows, prompts, example IDs,
tokenizer, token caches, training-unigram references, and exclusions are frozen
before GPU execution. Jobs run without dataset downloads. The data directory
contains `source_inventory.json`, `exclusions.json`, `taxi_edition_audit.json`,
and per-language records that retain provenance and hashes.

## Scoring decisions

FLORES uses every original devtest sentence with empty context and the shared
tokenizer's context token 2. It preserves source whitespace. All 1,012 sentences
in each of 204 varieties fit within 2,048 tokens, so no rolling windows or
truncation are needed.

NTREX retains 123 news documents in each primary reference variety and joins
their sentences with newlines. Each document is tokenized once. The first
window predicts up to 2,048 tokens; later windows predict at most 1,024 new
tokens and retain preceding context within the 2,048-token input limit. Every
target is scored exactly once and each document's UTF-8 bytes are counted once.
Token windows are hash-bound to the cached sequences, without decoding and
retokenizing chunks. The optional second Spanish reference is not a separate
language evaluation.

Text results include corpus-weighted token NLL, bits per UTF-8 byte, and token
and byte perplexity. Unigram-adjusted loss uses the same frozen training
reference as the validation analysis where a verified mapping exists. These
are normalizations of one likelihood evaluation, not independent experiments.
Whitespace-based word perplexity is omitted because it would not define a
comparable multilingual word metric.

ARC Easy preserves the existing Question/Answer likelihood template and uses
character-normalized answer accuracy as its primary metric. Raw, token, and
byte-normalized accuracy remain available as sensitivities.

SIB and Taxi use DICE label-likelihood templates with **three fixed,
label-diverse English training demonstrations**, shared across target
languages. This is a declared prompting protocol, not an exact reproduction
of the Taxi paper. Selection is deterministic and never uses evaluation
performance. Raw label accuracy is primary; macro-F1, support-weighted F1,
majority baselines, label counts, margins and ties are retained. Alternate
length normalizations are diagnostics.

Only mechanically invalid or unavailable data are excluded. ARC has 72 rows
with empty answer options. Taxi records 15,194 unavailable/empty test verses
across the audited edition groups, plus 89 group-level exclusions with no
usable test verse. Of the 877 included varieties, 5,315 of their expected
97,347 test verses are unavailable; all remaining 92,032 are evaluated. FLORES,
NTREX and SIB have no exclusions. These counts are an availability audit, not
score-based filtering.

Taxi's published download URL returned 404 during preparation. A local copy of
the released v3.0 archive was found, copied into the campaign cache and verified
by SHA-256, UTF-8 decoding and every ZIP member's CRC. All 1,384 text editions
were audited. Edition selection uses ISO identity plus observed Unicode script,
then labeled-verse overlap and deterministic tie-breaking. This yields 877
usable language/script varieties, **not 1,500 complete language tests**. The
official 111-item test remains small even when every available item is used.

## GPU execution and interpretation

The native scorer loads the original checkpoints, using one GPU and EP1.
Inputs are pretokenized and length-sorted. Microbatches are fixed at
32/16/8/4 for the A/B/C/D ladders and checked on the longest inputs. Automatic
enlargement remains disabled because earlier batching comparisons changed
some close answer rankings. The startup checks retain parity, replica,
dropless-routing and truncation checks and record measured forward timings.

`a40_budget.json` weights those timings by the full input-length distributions.
It provides an extrapolation and range, not a guaranteed completion time.
When startup results already exist, the submitter sets each job's time limit
from its high runtime projection plus ten minutes, bounded by the prepared cap.
The aggregate 2,040 A40-hour maximum allowance in the manifest is a sum of
generous failure caps, not the expected cost.

The completed startup measurements project **170.3 A40-hours**, with a broad
119.2–276.0-hour range for the full 410 jobs. By family, the central projections
are FLORES 28.5, NTREX 8.5, ARC Easy 30.2, SIB 33.5 and Taxi 69.6 A40-hours.
Taxi is the largest component; its slowest D/E32 job is projected at 2.95 hours
(4.47 hours at the upper estimate). With 21 GPUs continuously available, plan
roughly 8–14 hours plus queue delays and CPU collection. Availability is not
reserved. Measured time-limit overrides total 347.83 A40-hours, including
per-job safety allowances; the largest is 279 minutes. These caps exceed
expected runtime and are not an additional cost estimate.

These final-checkpoint comparisons measure downstream and out-of-domain
generalization. They do not reproduce a matched-target-language-exposure
comparison by themselves. A-to-D contrasts change both model size and training
tokens; expert comparisons retain the prescribed learning-rate recipes.
Languages, sentences and checkpoints from one training run are nested
observations, not additional training seeds. FLORES, SIB and Belebele share a
source family, whereas NTREX supplies a separate news source.
