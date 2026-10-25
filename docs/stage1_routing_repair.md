# Stage 1 final-checkpoint routing repair

For the separately submitted common-8B panel, see
[matched-horizon preparation, 24 October 2026](stage1_routing_8b_preparation_20261024.md).
It reuses the 12 corrected A checkpoints and submits the 48 missing B/C/D
and B-seed evaluations with larger walltime margins. The runbook below
describes the historical final-only campaign. In the current common-8B
campaign, production runs concurrently with pilots; passing pilots remain
mandatory before final scientific acceptance.

Status is recorded in the campaign artifacts, not inferred from a successful
preparation or submission. The original loss and routing releases are immutable
inputs. Recovery output lives in
`outputs/pipeline_runs/stage1_routing_repair_final_v3/`. The failed V2 campaign
and the separate C/D batch-size diagnostic remain preserved. See
[`ROUTING_BATCH_SENSITIVITY_DIAGNOSIS_2026-09-08.md`](stage1_routing_batch_sensitivity_2026-09-08.md)
for the observations and prospective gate correction.

## Scientific panel

The campaign evaluates 60 sparse final checkpoints on every language in each
model's training set (4,008 checkpoint-language streams):

| Panel | Experts | K | Seeds | Checkpoints | Actual consumed tokens |
| --- | --- | --- | --- | ---: | ---: |
| A | 4, 16, 32 | 1, 12, 50, 200 | 1234 | 12 | 8,000,372,736 |
| B | 4, 16, 32 | 1, 12, 50, 200 | 1234 | 12 | 16,000,483,328 |
| C | 4, 16, 32 | 1, 12, 50, 200 | 1234 | 12 | 32,000,442,368 |
| D | 4, 16, 32 | 1, 12, 50, 200 | 1234 | 12 | 32,000,442,368 |
| B replication | 16, 32 | 1, 12, 200 | 5678, 91011 | 12 | 16,000,483,328 |

There are 64,201,922,812 real input positions and 64,142,756,068 scored target
tokens across this panel. These are full sealed validation streams, not a
fixed number of randomly selected documents. A sequence contains at most 2,048
positions. Existing dense final-checkpoint losses remain controls.

Compare common12 across K=12/50/200 and common50 across K=50/200 at matched
ladder, E, seed and training horizon. Weight languages equally. Own-K summaries
are descriptive; final horizons differ across sizes. Independently trained
trajectories are the experimental units. The replicated B cells support
three-seed comparisons; other cells have one seed. Final-only routing does not
reproduce the paper's matched-language-exposure attenuation estimator or prove
that routing causes loss improvements.

## Repair contract

`ExactLanguageDataset` emits a Boolean `input_valid_mask` and stable `sample_id`.
The mask is built from the number of constructed inputs. The deliberately
inserted first context token and real special tokens count as valid inputs;
synthetic padding does not. The final target is not an extra input. The mask
never comes from token IDs or the target loss mask.

The stage-owned iterator wrapper captures the actual batch before Bridge
selects fields. It flattens validity in sequence-major order to match router
logits, and clears context after every forward, including exceptions. Model
arguments, routing decisions and target loss masks remain unchanged. Training
and unrelated forwards do not activate diagnostic collection.

V2 uses integer real/padding/all expert counts, additive score and z-loss
statistics, and 128-sequence blocks. Counts must reconstruct exactly. Sample
ownership must cover each sample once per layer. Supported final-loss topology
is TP=PP=CP=1, sequence parallelism off; attention-only graphs are allowed.
EP/DP ranks own distinct samples. Native benchmark callers explicitly declare
replicated requests, which must then have identical discrete evidence. No
histogram-similarity heuristic determines ownership. Expert IDs belong only to
one checkpoint and layer; total assignment counts do not pool expert identities.

## Commands

Use the repository environment. If the named environment is not discoverable
on this machine, use its explicit prefix as below.

```bash
conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_routing_repair prepare \
  --profile configs/benchmarks/stage1_routing_repair_final_v3.json

conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_routing_repair validate \
  --campaign outputs/pipeline_runs/stage1_routing_repair_final_v3

conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_routing_repair submit \
  --campaign outputs/pipeline_runs/stage1_routing_repair_final_v3
```

Submission runs on the login host, never inside another allocation. It registers
256 jobs before releasing a held CPU input-seal job: 63 logical GPU tasks with
up to three attempts and a CPU completion gate each, the shared seal, the pilot
gate, the recovery-control gate, and final collection. There is no campaign concurrency cap. Slurm resource
limits determine admission. Conditional retries that are no longer needed are
cancelled with `--kill-on-invalid-dep=yes`; there is no Slurm requeue.

The seal hashes shared validation inputs, frozen code and all selected checkpoint
shards. A successful seal proves file integrity, not loadability. Every checkpoint
must load successfully at its frozen step during its own GPU evaluation.

The recovery-control CPU gate waits for the seal and termination of the external
D diagnostic job declared in the profile. It independently reads C/D evaluator
artifacts: original-batch repeats must match their anchors, half-batch
diagnostics-off/on losses must agree, and repeated half-batch routing counts,
sequence blocks and bounded fingerprints must agree. The disabled controls must
reproduce the observed batch-size sensitivity. The gate also reruns the nine
frozen collector tests with fixed assignments. Missing, failed or inconsistent
controls block recovery. GPU tasks verify the resulting campaign-bound control
seal themselves.

After both CPU gates pass, all three pilots become eligible together. B/E32/K200
(one H100) evaluates common12 plus Bambara. C/E32/K200 (two H100s, attention
graphs) and D/E32/K200 (four H100s) evaluate English plus Bambara. Each pilot separately loads diagnostics-disabled,
corrected and extra-empty-batch variants at its original microbatch size. All
must retain the historical loss and scored-token counts. Corrected real routing
counts and bounded per-sample route hashes must agree after adding padding.
All three pilots must pass before any of the 60 production tasks can start.
The legacy V2 policy still requires its fourth, half-microbatch variant and is
not reinterpreted as successful. V3 treats batch size as part of model execution,
and tests collector partition invariance while holding assignments fixed.

Every language/layer requires exact count conservation, full ownership and
layer coverage, finite values and zero drops. Historical raw NLL absolute
tolerance is 1e-6 and NLL-sum relative tolerance is 1e-7. Both must pass;
denominators match exactly. No automatic tolerance, precision, topology or
scientific configuration changes are allowed.

The recovery freezes the original V2 execution source and overlays only the
listed experiment modules, recovery profile and executor monitor-path repair.
It does not import unrelated later training-code changes. Every production spec
must match V2 apart from its run ID and output directory. Batch size, GPU count
and model settings must also match across K and seeds within each ladder/E.

Time limits are profile-controlled: seal 60 minutes, control gate 15 minutes,
B pilot 45 minutes, C/D pilots 20 minutes, completion/pilot gates 10 minutes,
and collection 2 hours. Production limits retain the historical estimate rule
(twice estimated runtime plus 15 minutes, rounded up to 15 minutes). Resource
overrides and the configured one-to-three attempt limit are honored explicitly.

## Attempts, recovery and results

`submission.json` journals unique scheduler identities under a filesystem lock.
Repeating `submit` reuses registered jobs. An interruption between submission
and receipt is recovered by its unique Slurm comment; an unresolved receipt
fails closed rather than creating a duplicate. Definite resource/account
rejections are journaled separately and may be resubmitted; communication
timeouts remain ambiguous. The held root remains held
until the complete graph is registered. Preserve incomplete preparations and
failed attempts; a code/configuration repair requires a new campaign output root.

At most two retries are permitted, only after NODE_FAIL, BOOT_FAIL, PREEMPTED,
or an explicitly observed stale/timeout filesystem error. Scientific failures,
loss drift, missing coverage, OOM, time limits, generic FAILED and unknown states
do not trigger another model evaluation. A retry restarts the whole checkpoint;
partial language output is never mixed into a completed attempt.

Logs are under `logs/attempts/<logical-task>.a<attempt>/`. The profile explicitly
models separate attempts under `attempts/<task>/<attempt>/<variant>/`.
`results/<task>.json` selects exactly one independently revalidated successful
attempt. Old output directories are never reused. Source snapshots execute from
`source/`; subsequent workspace edits do not change queued jobs. GPU telemetry
stays in the full dotted attempt directory, so later attempts cannot overwrite it.

Use the same CLI with `status` to refresh scheduler accounting, or `collect` to
refresh the completeness report. The registered collector runs after all task
gates terminate, including failures. It always produces `completeness.json` and
an analysis status report, including corrupt or missing receipts; a complete
scientific release requires all 60 tasks. Scheduler command paths come from the
profile. `scheduler_status.json` records query time, snapshot identity, missing
jobs and query failures; failed queries never label an older snapshot current.
An aggregation failure leaves an explicit `analysis_failure.json` and report.

Successful collection generates `analysis/`:

- `routing_languages.parquet`: layer-language usage and real/padding/all counts.
- `cohort_summary.parquet`: equal-language MI, entropy/effective experts, and
  historical-v1/new-all/new-valid comparisons on the same cohort.
- `language_pair_js.parquet`: pairwise JS with language labels, within a layer.
- `paired_K_comparisons.parquet`: paired block-bootstrap K contrasts.
- `B_seed_summary.parquet`: three individual seeds in the cohort table and
  their mean/range here.
- `common12_by_layer.pdf` and `.png`, `README.md`, `release_manifest.json`.

Bootstrap intervals use 1,000 deterministic paired draws of 128-sequence blocks
within each language. They describe evaluation-sample uncertainty conditional on
a trained checkpoint, not independent-seed uncertainty. K=1 language/expert MI
is undefined. Raw MI in nats and MI/log(E) are both reported, with no ranking
claim from normalization alone. No manuscript files are rewritten.

The historical estimate is approximately 38.8 H100 GPU-hours for the 60 final
runs. A 50 GPU-hour planning allowance includes technical pilots and overhead;
it is neither a measured corrected runtime nor a hard cap. Logs and scheduler
accounting preserve observed timing, including failures.

## Reporting the completed release

The [completed report](../result_analysis/stage1_routing_report_v2/README.md)
contains four figures and standalone draft text. The
[verification receipt](../result_analysis/stage1_routing_report_v2/verification/receipt.json)
records the 2026-09-11 checks: 389 Stage1 science tests, 20 focused report/repo
tests, exact numerical replay of all six tables, and independent reconciliation
of all 1,928 language-distinctness values with the sealed pairwise-JS table
(maximum difference 1.12e-16). All 60 checkpoints and 4,008 language streams
retain exact historical scored-token counts and NLL sums.

The CPU-only `report` action consumes the sealed V3 release and writes a
separate report. It does not call `collect`, refresh the scheduler, or rewrite
evaluation artifacts. Use a fresh output directory; an existing directory is
never overwritten.

```bash
conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m multilingual_megatron.experiments.thesis.stage1_routing_repair report \
  --campaign outputs/pipeline_runs/stage1_routing_repair_final_v3 \
  --output result_analysis/stage1_routing_report_v2
```

Repeat the command with `--verify` to check input, code and output hashes without
writing files. Add `--replay` to recompute every numerical table in memory and
require exact agreement. This reads the stored counts and loss artifacts; it
never loads model weights or needs GPUs. CPU bootstrap work is bounded to the
common cohorts, processing one checkpoint at a time.

The main figure compares common12 within each ladder/E; common50 and individual
B-seed contrasts are companions. Checkpoint summaries use the median across
layers, recomputed within every paired block-bootstrap draw. Full trained-cohort
summaries are descriptive and have no block intervals. Per-language loss gains
match dense controls at the same K, seed and consumed tokens. Correlations are
within-checkpoint/cohort Spearman descriptions, without p-values or causal
claims. The report is explicitly exploratory after preliminary inspection.

`input_sha256` in a language loss artifact incorporates the observed NLL; it is
not a model-independent stream hash. Joins instead verify scored target hashes,
unigram reference, special-token policy, tokenizer, validation prefixes, context
and sequence layout. The actual evaluator batch is read from its spec/backend;
the selected model's `micro_batch_size` describes training. All historical
scored-token counts and NLL sums must remain exactly unchanged for this report.

Generated CSV/Parquet tables, four PDF/PNG figures, a report, standalone LaTeX
findings and a hash manifest live under the separate output root. The manuscript
is not edited. The old paper generator remains historical: its matched-8B
readouts, token weighting and geometric-mean breadth differ from this report.

## Compact paper figure

The [Inferno two-panel export](../result_analysis/stage1_routing_report_v3_figure/fig_routing_summary_inferno.pdf)
reuses the former paper figure's E-color/K-marker design. It uses the current
paper's STIX typography, 16 cm width and Inferno positions E4=.32, E16=.62,
E32=.82. Its 36 common12 primary-seed points come directly from the verified
report, with MI and its bounds divided by log(E). Bars remain 95% block
intervals, not the former layer IQRs. Non-embedding parameter counts and final
training horizons are shown separately. It does not overwrite the historical
figure or insert anything into the manuscript.

```bash
conda run -n bridge-train env PYTHONPATH=src:. \
  python -m multilingual_megatron.experiments.thesis.stage1_routing_repair.paper_figure \
  --report result_analysis/stage1_routing_report_v2 \
  --output result_analysis/stage1_routing_report_v3_figure
```

Use a fresh output directory. The adjacent point CSV, caption and figure
manifest preserve the source-table hash and exact rendering settings.

## Focused validation commands

```bash
conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONPATH=src:. python -m unittest \
  tests.test_per_language_checkpoint_eval tests.test_routing_diagnostics_v2 \
  tests.test_stage1_routing_repair tests.test_stage1_routing_report tests.test_validation_metrics \
  tests.test_stage1_jointmoe_benchmark tests.test_megatron_bridge_runtime_env -q
```

The maintained Stage-1 science suite includes the routing contracts. GPU gates
provide the actual checkpoint-load, loss-parity and distributed-routing evidence;
CPU tests or mock scheduler receipts are not substitutes for those gates.
