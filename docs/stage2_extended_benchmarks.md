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

See [the compute-budget handoff](stage2_compute_budget_benchmarks.md).
Four audited checkpoints have 498.23 (baseline), 496.53 (Nemotron), 460.50
(Qwen), and 469.18 (DeepSeek) measured H100-hours. All 60 input/spec bindings
and the submission dry run passed, but the GPU smoke checks and 56 full
budget-checkpoint evaluations have not run. The prepared baseline selection
is an uncooled snapshot. A separate baseline cooldown branch from the retained
34.34B checkpoint has been discussed but has **not** been configured or
launched. Do not describe the prepared baseline as cooled or automatically
submit it while that comparison decision is unresolved.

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
`multilingual_megatron.experiments.thesis.stage2_extended_benchmarks` and
`configs/benchmarks/stage2_extended_final_h100.json`; baseline uses
`configs/benchmarks/stage2_baseline_final_h100.json`. Prepared campaign
specifications and source snapshots remain immutable. The baseline entry in
the earlier four-model profile remains rejected and must not be launched.
The separate baseline profile has provisional per-task limits from measured
FP64 bucket timings, with 50% allowance and 20 minutes for startup, calibration
and I/O. These limits range from 30 minutes to 9.5 hours. The reference
validation job also regenerates the detailed runtime report. The calibration
entrypoint is
`multilingual_megatron.experiments.thesis.stage2_benchmark_calibration`;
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

The following dated sections preserve historical attempts. Their readiness
and submission descriptions do not authorize reusing rejected scores or
restarting obsolete jobs.

### Five-hour interactive debugging allocations, September 23

At the user's request, **3398033** (one H100) and **3398034** (one A40) each
request five hours, 16 CPUs and 128 GiB host memory. Both were pending when
submitted. The maximum new allocation budget is ten GPU-hours. These holders
have no automatic smoke controller: unlike 3391697, they are intended to remain
available for interactive diagnosis and retries, up to their five-hour limits
or explicit release. Use `srun --jobid=3398033` or `srun --jobid=3398034` only
after confirming that the respective allocation is running.

The immediate priorities are Qwen's direct/Bridge scoring discrepancy,
DeepSeek's grouped-expert implementation, and matched H100/A40 scoring checks.
Final checkpoints, tokenizers and benchmark populations remain unchanged.
The request receipt is
`outputs/stage2_benchmarks_20260923/interactive_debug_5h/allocations.json`.

### A40 debugging session, September 23

Interactive allocation **3391697** received **one A40 on fpga1704** at
15:01:15 CEST and released it at 15:16:10 CEST on September 23. Its three-hour
limit was not exhausted: actual allocated time was 14 minutes 55 seconds,
approximately **0.249 GPU-hours**. Slurm records `CANCELLED` because the
controller explicitly released the allocation after all four checks.

| Model | Bounded A40 outcome | Detail |
| --- | --- | --- |
| Baseline | Passed | 416 requests; peak PyTorch allocation 43.64 GiB |
| Nemotron | Passed | 414 requests; peak PyTorch allocation 17.49 GiB |
| Qwen | Failed scoring parity | Direct versus Bridge forward loss differs by 0.05747 nats/token on 15 scored tokens |
| DeepSeek | Failed model construction | TE fused GroupedMLP rejects the selected configuration |

Baseline's previous CUDA handle allocation failure did not recur. Successful
checks validate bounded scoring and target coverage; the H100 and EP4 reference
comparisons remain pending, and no full benchmark results are established.
Qwen's tolerance was not relaxed. DeepSeek's configuration and CUDA preflight
passed, but its gated expert implementation additionally requires the CuTe
grouped-MLP setting that this A40 profile disables. A supported implementation
must be verified before retrying its checkpoint.

The bounded controller in
`outputs/stage2_benchmarks_20260923/a40_debug_v2/` checked its GPU and source
inventory and ran Qwen, Nemotron, DeepSeek and baseline sequentially with a
40-minute limit per model. It recorded failures, continued to the other models,
and released the allocation afterward. It submitted no additional jobs.
`status.json`, `session.jsonl`,
per-model `session.log`, and `validation/` record progress and outcomes.

The new specifications explicitly select unfused attention. Nemotron and
DeepSeek restore `use_transformer_engine_op_fuser=true`, as required by their
saved single-grouped-weight configuration. DeepSeek also clears the inactive
NCCL-EP backend selection for its existing EP1 all-to-all dispatcher. Native
scoring converts named attention backends to MCore enums and releases unused
checkpoint-loading CUDA buffers before reporting available inference memory.
Checkpoint weights, tokenizers, requests, native token caches, routing
semantics and microbatch size remain unchanged. These are runtime corrections;
Qwen and DeepSeek still need successful GPU scoring; hardware/topology
agreement remains unverified for every model.

All four launcher dry runs and 32 existing CPU tests passed. Actual runtime
configuration finalization and CUDA preflight subsequently passed for all four
models inside the allocation.
The known-invalid H100 checks **3365462** (Nemotron) and **3376967** (DeepSeek)
are held pending corrected replacements; they must not be released unchanged.
Baseline and Qwen H100 checks remain queued. Full A40 benchmarks are not submitted.

### Historical A40 attempts, September 22

Four additional one-A40 checks were submitted at 21:06 CEST using
`configs/benchmarks/stage2_single_gpu_checks_a40.json`. The existing H100
checks remain queued and use separate output directories.

| Model | A40 check | Observed failure |
| --- | ---: | --- |
| Baseline | 3378008 | CUDA library handle allocation failed at first scoring forward |
| Nemotron | 3378009 | Single grouped weights require the operator fuser |
| Qwen | 3378010 | Automatic attention selection conflicted with NVTE settings |
| DeepSeek | 3378011 | Single grouped weights require the operator fuser |

All four attempts failed before producing validated scores. Their original
specifications and logs are preserved; the new session uses separate outputs.

Each check requests one A40, 16 CPUs, 128 GiB host memory and one hour:
at most four A40 GPU-hours in total. The package is
`outputs/stage2_benchmarks_20260922/a40_single_gpu_checks_v1/`; `prepare.py`
accepts the profile above, and `submit.py` refuses duplicate submission.
Launch dry runs and specification checks passed for all four models.

These checks preserve the H100 EP1 model specifications, final checkpoints,
native tokenizers, request manifests, token caches and microbatch size of two.
They use A40-compatible libraries and request unfused attention through NVTE
environment settings, with
Hopper-specific expert-communication overlays disabled. The Nemotron/DeepSeek
Transformer Engine binary includes SM86 kernels. Baseline model weights alone
occupy approximately 39.6 GiB in BF16, so its remaining activation and loading
memory must be measured; the corresponding estimates are 14.3, 15.7 and
26.0 GiB for Nemotron, Qwen and DeepSeek.

The post-run check validates score membership, exact target-token counts,
truncation and native scoring checks. When the matched H100 EP1 result exists,
it additionally compares every request score at the unchanged 0.01-nat
tolerance. Until then, hardware agreement is reported as pending. Full A40
benchmarks have not been submitted; selecting hardware still requires
successful scoring, memory measurements and the outstanding topology and
hardware comparisons. Scheduler receipts and per-model validation outputs
remain in the package.

### H100 checks and earlier preparation

At the user's request, **all 52 jobs 3362879–3362930 were cancelled** on
September 21. Accounting confirms every cancellation. DeepSeek training job
**2954381** subsequently completed successfully at 03:55 CEST on September 22;
its final step 263,220 checkpoint passed the full-state audit. Benchmark tooling
does not alter training jobs or checkpoints.
The submission/dependency descriptions below are historical, not active jobs.

Four bounded tests now cover the final checkpoints: baseline **3365461**,
Nemotron **3365462**, Qwen **3365463**, and DeepSeek **3376967**. Each requests
**one H100**, 16 CPUs, 128 GiB host memory and 40 minutes. The first three
retain their original gpu1002 exclusion. Their package is
`outputs/stage2_benchmarks_20260921/single_gpu_validation_v1/`. It reuses the
frozen v2 source, final checkpoints, and fourteen-family smoke caches.
EP and world size are both one; Qwen additionally changes the Flex dispatcher
to all-to-all for local execution. All other model fields are preserved,
including Nemotron's deterministic settings and reduction precision.

Spec validation, input-cache hashes, allowed model-field changes and shell
syntax checks passed. The scheduler audit at 18:07 CEST found all three tests
pending for priority. Slurm's provisional start estimate was September 30 at
21:50 CEST; backfill and queue changes can move that estimate.
**Single-GPU loading, memory, and scoring have not yet been verified.**
The native forward-parity check does not establish EP1-versus-EP4 equivalence;
that comparison remains a separate requirement before adopting EP1 broadly.
No full benchmark jobs or automatic admission/collection jobs were resubmitted.
`preparation.json`, `submissions.json`, `cancellation_sacct.txt`, and
`job_*_receipt.txt` preserve configuration, cancellation and scheduler evidence.

### DeepSeek check and full-suite preparation, September 22

The new package is
`outputs/stage2_benchmarks_20260922/single_gpu_final_v1/`.
It adds DeepSeek's one-H100 check and prepares **56 full jobs: fourteen for
each of baseline, Nemotron, Qwen and DeepSeek**. It references the existing
three smoke specifications, so no duplicate checks were submitted.

DeepSeek uses its actual final checkpoint, native tokenizer and production
runtime. EP/world size become one, and the Flex dispatcher becomes all-to-all
for local execution, as in Qwen's existing EP1 check. The NCCL-EP eager-receive
flags are unset because that communication backend is not used in this check.
The new job has no gpu1002 exclusion now that training has finished. Its
native launcher dry run and specification validation passed; GPU execution
remains a separate check.

All full specifications preserve their parent checkpoint, tokenizer, raw
request manifest and native token cache exactly. No documents, choices,
demonstrations, target tokens or metrics were regenerated. `preparation.json`
records the 56 specifications, script hashes, parent references and all four
smoke references; `deepseek_submission.json` records the new job.

The full jobs are **prepared, not submitted**. Before full submission:

1. Complete each model's one-GPU check and verify memory, loading, numerical
   parity, request membership, finite scores and exact target-token coverage.
2. Compare its matched smoke request scores against the original EP4
   specification. The generated `verify.py --model MODEL --require-reference`
   checks matching model/input identities and a maximum absolute request-score
   difference of 0.01 nats. Missing reference results or larger differences
   stop validation; the tolerance is not relaxed automatically. A successful
   one-GPU forward check alone does not establish this equivalence.
3. Estimate per-benchmark wall times from measured one-GPU performance. The
   prepared full scripts retain seven-day ceilings only; these are not cost
   estimates or recommended requests. Submit with measured `--time` overrides.

Every prepared full `run.sh` repeats the smoke/reference check before scoring.
The original EP4 smoke scripts remain available in the v2 package for that
comparison; no additional four-GPU jobs were submitted in this update.
After all fourteen results complete, run the new package's `collect.py --model
MODEL` with the bridge-train Python. It validates each result and uses the
existing Stage 1 aggregators to write `summary/MODEL.json`, keeping accuracy
and text-loss metrics separate.

## Historical four-GPU submission

Submitted September 21, 2026. This extends evaluation to the **same complete
fourteen-family populations used in Stage 1**. The scientific configuration is
`configs/benchmarks/stage2_extended_final_h100.json`. Original input preparation
is under `outputs/stage2_benchmarks_20260921/extended_final_v1/`; the submitted
execution package is `outputs/stage2_benchmarks_20260921/extended_final_v2/`.
This campaign evaluates checkpoints and does not launch or alter training.

CPU preparation is complete: **56 full inputs and four smoke inputs**, with
all cache files hash-verified. Baseline, Nemotron and Qwen have 42 full and
three smoke specifications bound to their actual final checkpoints. DeepSeek's
15 inputs and job scripts are ready; final checkpoint binding is pending.
**Baseline, Nemotron and Qwen are submitted:** 42 independent full benchmark
jobs, three GPU scoring checks and seven CPU admission/collection/status jobs.
DeepSeek is prepared but is not included in this submission. The scheduler
audit at 17:04 CEST found all 52 jobs pending, with GPU checks waiting for
priority and the remaining jobs waiting for their dependencies. GPU scoring
health has therefore not yet been established for this expanded suite.

## Submitted execution and automatic checks

| Model | GPU scoring check | CPU admission | Fourteen full benchmarks | CPU collection |
| --- | ---: | ---: | --- | ---: |
| Baseline | 3362879 | 3362880 | 3362881–3362894 | 3362895 |
| Nemotron | 3362896 | 3362897 | 3362898–3362911 | 3362912 |
| Qwen | 3362913 | 3362914 | 3362915–3362928 | 3362929 |

Final status collection is CPU job **3362930**. The exact benchmark-to-job
mapping, submission commands and script hashes are in `execution_plan.json`
and `submissions/` within the v2 execution package. `health/submission_verified.json`
records the successful audit of all dependencies and four-H100 GPU requests.

Each model follows this dependency chain:

1. Its GPU check loads the actual final checkpoint and scores the bounded
   fourteen-family input. Numerical parity, replicated scores, checkpoint and
   tokenizer identities, request membership and audited truncation must pass.
2. CPU admission verifies that result, estimates each full benchmark's duration
   from the measured forward times and its native input-length histogram, and
   updates all fourteen pending time limits before exiting successfully.
3. The fourteen full jobs become independently eligible for scheduling. Each
   repeats the scoring validations and verifies every scored target-token count
   against its native cache. A failed prerequisite cancels dependent work.
4. CPU collection validates the complete fourteen-family result set and writes
   `summary/MODEL.json`. The final status job runs after all three collectors
   end, including failed or cancelled collectors, and records scheduler states
   and available summaries in `health/final_status.json`.

These are automatic runtime and result checks. They do not establish successful
GPU execution before the checks run, and a failed check requires investigation
before a retry. Existing partial attempts and previously completed results are
preserved; jobs cannot silently overwrite them.

The scheduling revision reuses all 60 immutable native inputs without
retokenization or changes to documents, prompts, labels, answer options,
demonstrations or metrics. `data_reuse.json` links every v2 receipt to its v1
preparation receipt. The original three queued checks (3362372–3362374) were
replaced before starting; their submission records remain in v1.

The original 24-hour full-job allowance could be too short for full Global
MMLU at the previously measured fixed-batch throughput. The v2 execution
profile therefore permits the partition's seven-day maximum as an **upper
ceiling only**. No full job can start under this uncalibrated ceiling: its
CPU admission dependency must first set a benchmark-specific limit from the
new GPU check. The estimate uses a monotone envelope of the 90th-percentile
forward time in each input-length bucket, measured scoring overhead, a 1.75
safety multiplier and 30 minutes of startup allowance, rounded to 15 minutes.
Estimates exceeding the ceiling stop admission for that model. These are
conservative scheduling estimates, not measured full-evaluation costs.

`admission/MODEL.json` will record those estimates and scheduler updates.
Allocated GPU-hours are four times GPU-job wall time. CPU admission, collection
and status jobs request no GPUs. The scheduling-only override profile is
`outputs/stage2_benchmarks_20260921/extended_final_v2_profile.json`.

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
this full suite: all fourteen full evaluations are needed for both models.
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

The parent campaign's inference topology is one node, four H100s, TP1/PP1/EP4 and fixed
microbatch 2. Each model retains its saved routing semantics and native
tokenizer. Nemotron retains its verified all-gather dispatcher, pre-import
Mamba deterministic settings and FP64 cross-GPU expert reduction. Qwen and
DeepSeek retain their own runtime libraries and saved flex-dispatch backends.
Training-only expert overlap and the blanket fused-MLP assertion are disabled
for likelihood scoring. The operator fuser itself must remain enabled for
Nemotron and DeepSeek's checkpoint parameter representation. MTP parameters
load normally; only the main prediction head is evaluated. The successful
checks above use EP1; they do not yet verify the parent EP4 execution path.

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

## Historical four-GPU preparation and execution commands

These commands describe the parent four-GPU campaign. The active one-GPU
checks and the prepared, unsubmitted full jobs are documented at the top of
this page. Their generated helpers and hashed specifications remain in the
recorded execution packages; changing repository source does not update them.
GPU requests, worker counts and smoke GPU-hour limits in newly prepared
campaigns are derived from the scoring profile's `expected_world_size`.

The experiment module is
`multilingual_megatron.experiments.thesis.stage2_extended_benchmarks`.
Use `conda run -n bridge-train env PYTHONPATH=src:. python -m ...` for initial
preparation; the resulting entrypoints use its frozen source snapshot.

1. `prepare-data.sh --phase smoke --workers 4` builds one bounded combined
   input per model. It covers all fourteen families, including the longest
   documents and complete answer/PMI groups. These are runtime checks, not
   benchmark performance estimates.
2. `prepare-data.sh --phase full --workers 4` prepares all 56 complete inputs
   using CPUs. This can happen while the remaining model finishes training.
3. `bind.sh --model MODEL --phase smoke` verifies a completed final checkpoint
   and writes its native scoring specification. Incoming endpoints remain
   explicitly pending until their completion audits exist.
4. Run that model's `jobs/MODEL/smoke/all/job.sbatch`, or its `run.sh` inside an
   available four-H100 allocation. The three submitted models already have
   these jobs; do not submit duplicates.
   Verify forward parity, cross-rank scores, checkpoint identity, cache
   coverage and truncation; inspect runtime and memory before selecting
   full-job time limits.
5. Bind and submit each `jobs/MODEL/full/BENCHMARK/job.sbatch` independently.
   In v2, CPU admission sets the measured time limits on the already submitted
   dependent jobs; keep the hashed scripts unchanged. Their job IDs and
   time-limit updates are recorded separately.
   All full jobs require that same final checkpoint's successful smoke.
   A failed check stops execution; completed scores cannot be overwritten.
6. `collect.sh --model MODEL` verifies complete results for all fourteen
   families and writes their language metrics to `summary/MODEL.json`.

There are **56 prepared full model/benchmark jobs and four prepared smoke
jobs**, of which 42 and three respectively are submitted. Only Slurm determines
how many run concurrently. The original v1 scripts have provisional 24-hour
limits; the submitted v2 jobs use the admission procedure described above.
Evaluation costs remain separate from training budgets.

The preparation module itself does not submit jobs. The generated v2
`submit_authorized.py` recorded the complete dependency graph before releasing
the initial scoring checks. It refuses duplicate submissions. The CPU
`execution.py` only validates results, updates pending time limits and collects
outputs; it never submits nested GPU jobs. `validate.sh` remains a preparation
check; its historical `jobs_submitted: 0` field is not a live scheduler status.
Use `execution_plan.json` and Slurm for actual submission state.

## Preparation checks

All four native launcher dry runs passed. Actual CPU configuration checks
also passed for baseline, Nemotron and Qwen. DeepSeek's preserved Transformer
Engine library requires the CUDA driver library from a GPU node, so its
configuration import must be completed there as part of the GPU smoke.

The focused CPU suite passed 33 tests, including three added checks for
Hugging Face cache identity, exact NTREX target coverage and intact answer/PMI
groups. The rebuilt baseline token, offset and metadata arrays match the
original Stage 1 arrays across **all fourteen families**. Receipts are in
`cpu_checks/summary.json` and `cpu_checks/baseline_stage1_cache_parity.json`
inside the execution package. These checks establish input and configuration
consistency; GPU scoring validation remains pending.

Each model receives 1,781,269 evaluation items. Native NTREX windows explain
the small request-count differences below; document membership is identical.

| Model | Likelihood requests | Audited left-context truncations |
| --- | ---: | ---: |
| Baseline | 6,138,905 | 62 |
| Nemotron | 6,138,917 | 40 |
| Qwen | 6,139,015 | 112 |
| DeepSeek | 6,138,931 | 40 |

All truncations are in the original six-task group and preserve every answer
token. The eight added families have no truncated requests.
