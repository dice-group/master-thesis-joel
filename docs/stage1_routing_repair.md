# Stage 1 final-checkpoint routing repair

Status is recorded in the campaign artifacts, not inferred from a successful
preparation or submission. The original loss and routing releases are immutable
inputs. Corrected output lives in
`outputs/pipeline_runs/stage1_routing_repair_final_v2/`.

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
  --profile configs/benchmarks/stage1_routing_repair_final_v2.json

conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_routing_repair validate \
  --campaign outputs/pipeline_runs/stage1_routing_repair_final_v2

conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_routing_repair submit \
  --campaign outputs/pipeline_runs/stage1_routing_repair_final_v2
```

Submission runs on the login host, never inside another allocation. It registers
255 jobs before releasing a held CPU input-seal job: 63 logical GPU tasks with
up to three attempts and a CPU completion gate each, the shared seal, the pilot
gate and final collection. There is no campaign concurrency cap. Slurm resource
limits determine admission. Conditional retries that are no longer needed are
cancelled with `--kill-on-invalid-dep=yes`; there is no Slurm requeue.

The seal hashes shared validation inputs, frozen code and all selected checkpoint
shards. A successful seal proves file integrity, not loadability. Every checkpoint
must load successfully at its frozen step during its own GPU evaluation.

After the seal passes, all three pilots become eligible together. B/E32/K200
(one H100) evaluates common12 plus Bambara. C/E32/K200 (two H100s, attention
graphs) and D/E32/K200 (four H100s) evaluate English plus Bambara. Each pilot separately loads diagnostics-disabled,
corrected, extra-empty-batch and half-microbatch variants. All must retain the
historical loss and scored-token counts. Corrected real routing counts and
bounded per-sample route hashes must agree across padding/batch variants.
All three pilots must pass before any of the 60 production tasks can start.
The initial submission used a B-first schedule. The user-approved parallel-pilot
amendment is recorded under `schedule_amendments/` in the campaign output root;
the original frozen source and scientific manifests are preserved.

Every language/layer requires exact count conservation, full ownership and
layer coverage, finite values and zero drops. Historical raw NLL absolute
tolerance is 1e-6 and NLL-sum relative tolerance is 1e-7. Both must pass;
denominators match exactly. No automatic tolerance, precision, topology or
scientific configuration changes are allowed.

## Attempts, recovery and results

`submission.json` journals unique scheduler identities under a filesystem lock.
Repeating `submit` reuses registered jobs. An interruption between submission
and receipt is recovered by its unique Slurm comment; an unresolved receipt
fails closed rather than creating a duplicate. The held root remains held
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
`source/`; subsequent workspace edits do not change queued jobs.

Use the same CLI with `status` to refresh scheduler accounting, or `collect` to
refresh the completeness report. The registered collector runs after all task
gates terminate, including failures. It always produces `completeness.json` and
an analysis status report; a complete scientific release requires all 60 tasks.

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

## Focused validation

```bash
conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONPATH=src:. python -m unittest \
  tests.test_per_language_checkpoint_eval tests.test_routing_diagnostics_v2 \
  tests.test_stage1_routing_repair tests.test_validation_metrics \
  tests.test_stage1_jointmoe_benchmark -q
```

The maintained Stage-1 science suite includes the routing contracts. GPU gates
provide the actual checkpoint-load, loss-parity and distributed-routing evidence;
CPU tests or mock scheduler receipts are not substitutes for those gates.
