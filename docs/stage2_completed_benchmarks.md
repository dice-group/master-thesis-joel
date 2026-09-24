# Completed Stage 2 models: parallel benchmark campaign

This page records the earlier sampled six-task and conditional-FLORES
campaign. The final fourteen-family evaluation is documented in
[Stage 2 extended benchmarks](stage2_extended_benchmarks.md); completing this
earlier campaign does not complete that suite.

## Recorded status: September 14, 2026

The baseline's **14 jobs completed successfully** (`2982919`–`2982932`).
All 20 score specifications and 486,872 requests passed identity, membership,
finiteness, truncation and numerical checks. Collection is complete:
`outputs/stage2_benchmarks_20260914/parallel_full_v2/summary/baseline_l26_jointmoe_lr_69b.json`.
English and multilingual equal-task macro `acc_norm` are 0.45833 and 0.38490.
FLORES equal-language bits per byte are 1.62580 from English and 0.88239 to
English. These metrics have separate populations and denominators.
Slurm recorded **15.46 allocated GPU-hours**, including startup.

Nemotron required a checkpoint-reader repair and a numerical inference repair.
The launcher now normalizes engine paths so that the selected Megatron-Core
reader takes precedence over the bundled reader. GPU job `2983573` confirmed
checkpoint loading and reproduced the earlier pilot scores exactly. Evaluation
also now copies the saved all-gather dispatcher and router settings instead of
inheriting a later recipe default.

Mamba deterministic mode must be enabled before import. That correction alone
was insufficient: verification `2984523` failed with a 0.01267-nat replica
difference, and dependent jobs `2984539`–`2984552` plus collection `2984565`
were cancelled without running.

Interactive allocation **2987305**, four H100s on **gpu1016**, reproduced the
failure and isolated the remaining precision problem:

| ARC experiment, same 400-request population | Maximum replica difference |
| --- | ---: |
| Original expert reduction | 0.01267 nats; fails early check |
| FP32 local expert accumulation only | 0.11440 nats; fails early check |
| FP64 cross-GPU reduction, original local arithmetic | 0.00000 nats; all 400 pass |

The selected fix changes only expert reduce-scatter to FP64 and returns its
output to the original activation dtype. Model weights and local arithmetic
remain unchanged. It is an explicit evaluation setting,
`evaluation.moe_reduction_dtype = "float64"`, implemented in a scoped inference
context. Other evaluations default to their original reduction. CPU tests check
precision, dtype preservation, restoration after an exception and invalid
configuration handling; all 29 relevant tests pass. Prototype evidence is in
`outputs/stage2_benchmarks_20260914/interactive_fix_2987305/diagnosis.json`.

The final launcher verification **passed** inside that allocation under
`outputs/stage2_benchmarks_20260914/nemotron_verification_v4/`.
All 4,584 requests passed with zero cross-GPU discrepancy and no truncation:
two fresh full ARC launches, the complete English cohort, the multilingual
smoke population and the FLORES pilot. The ARC launches produced identical
log-likelihoods and answers. `verification_passed.json` records the results. The full
benchmark package is `outputs/stage2_benchmarks_20260914/nemotron_recovery_v4/`;
submission requires all verification results, unchanged numerical tolerances,
no truncation and repeated-ARC answer agreement. Every full job independently
checks the verification files before scoring.

The complete ARC benchmark also passed inside the allocation: 400 English and
2,800 multilingual requests, all with zero replica discrepancy and no
truncation. It is complete in the recovery package and is not resubmitted.
The remaining **13 jobs were submitted as `2987356`–`2987368`**. CPU collection
**2987371** waits for those jobs to succeed, then assembles all 14 benchmarks
and shards, including the completed ARC results. The interactive allocation
was released after 26m47s, using approximately 1.79 allocated GPU-hours including
debugging, verification, full ARC and preparation time. The final scheduler
snapshot has the remaining benchmarks queued and collection dependency-blocked.

Earlier recovery packages are superseded and must not be resubmitted. Original
scores, failed attempts and pilot evidence remain unchanged. The original
profiles remain unchanged because the existing packages hash-reference them.
Generated requests, execution snapshots, diagnostic scripts, logs and scores
remain outside Git. Qwen and DeepSeek production jobs are not modified.

## Models and scientific scope

| Model | Selected endpoint | Checkpoint context length |
| --- | ---: | ---: |
| Nemotron L35 | 263,485 updates | 8,192 tokens |
| Baseline L26, JointMoE learning rate | 269,634 updates | 2,048 tokens |

The baseline is the corrected-learning-rate run, not the historical fixed-LR
checkpoint. Each model uses its own checkpoint tokenizer. Geometry, positional
embeddings, routing semantics and Mamba/MTP settings come from that checkpoint's
training configuration. Inference scores the main prediction head and skips MTP
computation while retaining all checkpoint parameters. Actual training-token
exposure and training GPU-hours remain separate comparison coordinates.

Both models receive identical frozen text requests from the pinned harness
revision `a5e45891a17dbd0d460090f25266b0e616bfad41`. The six benchmarks are
Belebele, HellaSwag, XStoryCloze, XCOPA, ARC-Easy and Global-MMLU. They are
zero-shot, with 600 English and 19,600 multilingual task documents per model:
2,000 and 74,000 candidate-answer requests, respectively. All choices and the
original task/document IDs are preserved. These are the established sampled
benchmark populations, not every example in each upstream dataset.

English and multilingual cohorts have separate specifications and output
namespaces. The multilingual cohort retains its original task-language
memberships, including English where already present. English-only results
are reported separately and are not appended to the multilingual composite.
Languages are averaged within each benchmark, followed by an equal average
of the six benchmarks. The original harness computes both accuracy and
length-normalized accuracy; the primary composite is equal-task macro
`acc_norm`. Tasks, languages and examples are not independent training seeds.
No new benchmark-contamination audit is claimed.

## FLORES scope and metric

Use the original FLORES-200 release: 204 language/script entries, including
English, with 1,012 aligned devtest sentences each. All 203 non-English entries
are scored in both English directions: **410,872 reference requests per model**.
Sorted language codes are distributed round-robin across eight shards; both
directions of a language stay together. Both models use exactly the same shards.
The prompt and normalization match the accepted pilot and the local
`flores_en_perplexity` task.

FLORES measures reference-target likelihood conditioned on the source sentence,
not generated translation quality. Sum target negative log likelihood and
UTF-8 bytes within each language/direction, divide to obtain bits per byte,
then average languages equally. Report English-to-other and other-to-English
separately. Keep FLORES outside the six-task accuracy composite. Every shard
must contain all 1,012 sentences for each assigned direction before collection.

There are 139 exact language/script-code matches between the FLORES inventory
and the baseline's trained K200 inventory, including English. The full FLORES
population therefore includes entries outside that exact intersection. Do not
call all 204 entries trained languages or silently merge script/dialect aliases.
Cross-tokenizer comparisons use bytes, not token perplexity. Generated chrF++
or spBLEU would require a separate generation experiment and cost estimate.

## Jobs, resources and cost

There are **28 independent jobs**, with no dependency chain or concurrency cap:

- 12 jobs: six benchmarks × two models. Each job scores its English and
  multilingual specifications sequentially, with separate outputs.
- 16 jobs: eight FLORES shards × two models.

Each job requests one H100 node, four GPUs, 64 CPUs and 512 GB memory under
`hpc-prf-merlin` / `gpu_h100`. The validated inference topology is TP1/PP1/EP4,
with microbatch size 2. Actual overlap depends on scheduler availability;
starting all jobs together would require 28 nodes / 112 GPUs.
Four GPUs are the validated topology, not an established memory minimum or
the outcome of a one-versus-four-GPU efficiency comparison. This repair keeps
the validated topology; a lower-GPU configuration needs a separate score-parity
and throughput check.

| Workload | Baseline GPU-h | Nemotron GPU-h | Both GPU-h |
| --- | ---: | ---: | ---: |
| Expected full campaign, including measured startup | 39.1 | 31.8 | **70.9** |
| Sum of requested job time limits | 66.0 | 56.0 | **122.0** |

About 100 GPU-hours remains a reasonable planning allowance. The 122 GPU-hours
is the sum of conservative time limits, not an expectation that all jobs will
consume their full allocation. Expected runtime across all nodes sums to
17.7 node-hours; time limits sum to 30.5 node-hours. Do not multiply the GPU-hour
numbers by four again. Parallel submission changes elapsed completion time,
not this total resource accounting.

The completed baseline campaign actually used **15.46 allocated GPU-hours**,
including startup. The original failed Nemotron attempts used **0.66 GPU-hours**.
These are Slurm measurements, separate from the original forecasts above;
`original_campaign_accounting_final.txt` records the underlying accounting.

Each time limit is `1.3 × estimated runtime + 10 minutes`, rounded upward to
15 minutes, with a 30-minute minimum. Six-task estimates use model-specific
pilot batch-time fits and the full token-width distributions. FLORES estimates
use measured reference-scoring throughput. Startup is the largest observed
non-scoring time in that model's accepted Slurm pilot steps. These forecasts
are not confidence intervals. Repeated startup, length variation and caching
can change actual cost.

The longest job is baseline Belebele: about 3.1 hours expected, with a 4h15
limit. Nemotron Belebele has a 1h30 limit. FLORES limits are 1h–1h15 per shard.
The native scorer also has a GPU-hour stop guard tied to the enclosing job's
time limit. Allocation, failed-attempt and idle costs should be reported from
Slurm separately from scorer timing.

## Inference settings established by the pilots

All six pilots passed: one English smoke, one multilingual smoke and one
FLORES pilot per model. The six-task smokes use 160 requests / 48 documents
per cohort. FLORES uses four aligned sentences per direction for all 203
non-English entries, or 1,624 requests per model. They establish runtime
readiness, not benchmark performance estimates.

The accepted attempts under `outputs/stage2_benchmarks_20260914/pilots/` are:

- Baseline: `baseline_english_v5`, `baseline_multilingual_v2`, `baseline_flores_v1`.
- Nemotron: `nemotron_english_v7`, `nemotron_multilingual_v3`, `nemotron_flores_v2`.

`pilot_summary.json` links their scores, hashes and timings. The actual pilot
execution source is `pilots/source_v5/`. Allocation 2981007 was released after
41m03: 2.74 allocated GPU-hours including debugging, failed attempts and idle
time. Qwen and DeepSeek production jobs were not modified.

The parallel package preserves the accepted model overrides and runtime
libraries. Both models disable fused permutation to handle empty expert ranks,
and disable the training-only fused-MLP requirement. Nemotron also uses Bridge
deterministic mode, unfused cross entropy, `NCCL_ALGO=Ring`,
`CUBLAS_WORKSPACE_CONFIG=:4096:8` and `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`.
The original Nemotron pilots actually inherited all-to-all dispatch; their
success did not establish consistency on full ARC. The current recovery
restores checkpoint all-gather dispatch, enables Mamba deterministic mode
before import, and uses FP64 expert reduction, as described above. Baseline retains its verified all-to-all
configuration. Per-job and per-rank temporary/cache directories prevent
concurrent cache writes; cache isolation alone does not enforce identical
Mamba kernel selection.

## Validation, submission and collection

Preparation is CPU-only. All 40 score specifications validate, all generated
shell scripts pass syntax checks, and full token-length checks find **zero
truncated requests** for both models, including all FLORES sentences. The two
family launchers also pass CPU dry runs. A supplied port is used only for the
sandboxed dry run; real jobs choose a free local rendezvous port.

Focused tests cover complete choice groups, partition coverage, cohort/model
identity, duplicate/missing scores, hashes, numerical gates, UTF-8 denominators,
FLORES aggregation parity and submission retries. CPU replay of existing real
scores reproduces the original per-language and macro metrics exactly for all
six English benchmarks and multilingual Global-MMLU/XCOPA. This regression
check produces no new Stage 2 model results.

The original preparation profiles describe the historical pilot configuration.
The stronger checkpoint-field checks in the current builder correctly reject
those older pilot contracts. Do not regenerate or overwrite the original
packages with the current builder. The recovery's `campaign.json`, preparation
script and source manifest record the corrected settings and exact inputs;
`requirements.json` records the separate GPU verification contract.

For the existing package, use its preserved execution source:

```bash
campaign_dir=outputs/stage2_benchmarks_20260914/parallel_full_v2
conda run -n bridge-train env PYTHONPATH="$campaign_dir/source/src" python -m \
  multilingual_megatron.experiments.thesis.stage2_benchmark_campaign validate \
  --campaign "$campaign_dir/campaign.json"
```

For status, use the maintained module with `PYTHONPATH=src:.` to inspect outputs,
launcher failures and saved submission IDs. Missing scores are reported as
`incomplete`, not as a claim about Slurm queue state. Check `squeue`/`sacct` for
current scheduler state. The original snapshot retains its older status code.
Only an explicit `submit` invocation queues jobs. Inspect existing receipts
before considering any resubmission.
`submit --job <id>` selects a particular job, while an unqualified `submit`
queues all unsubmitted jobs independently. `--retry-failed --job <id>` allows
retrying a terminal job after inspecting the failure. Active scheduler jobs
and validated complete outputs are skipped. Submission receipts are saved
immediately; an ambiguous receipt blocks automatic resubmission until its
scheduler identity is resolved. No complete accepted result is overwritten.

The baseline summary is already complete in `parallel_full_v2/summary/`.
Collection is scheduled after all corrected retries succeed. The equivalent
manual command, if collection needs to be repeated, is:

```bash
campaign_dir=outputs/stage2_benchmarks_20260914/nemotron_recovery_v4
conda run -n bridge-train env PYTHONPATH="$campaign_dir/source/src" python -m \
  multilingual_megatron.experiments.thesis.stage2_benchmark_campaign collect \
  --campaign "$campaign_dir/campaign.json" --model nemotron_l35_69b
```

For a two-model package, optional `--model` selects one completed model without
waiting for the other. Collection requires every job
for the selected model to be complete with exact request membership, unchanged
model/specification hashes, finite untruncated scores and all numerical gates
passed. It replays the six-task scores through the pinned harness and writes
separate cohort composites plus two FLORES direction means under `summary/`.
