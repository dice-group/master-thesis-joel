# Stage-1 JointMoE benchmark campaigns

This is the maintained native-Megatron benchmark path for the Stage-1
JointMoE-x1 study. It scores checkpoints directly; no Hugging Face export is
used.

## Final-checkpoint campaign

The campaign contains 82 independent training trajectories:

- all 64 final checkpoints in the canonical `A-D x E={1,4,16,32} x
  K={1,12,50,200}` release (seed 1234); and
- 18 additional final checkpoints from the sealed B-ladder seed cohort
  (`E={1,16,32}`, `K={1,12,200}`, seeds 5678 and 91011).

Models are resolved from sealed release and seed-confirmation artifacts rather
than copied into the profile by hand.

## Scientific contract

- The independently trained trajectory is the statistical unit. Tasks,
  languages, and examples are nested benchmark readouts.
- Only final checkpoints are evaluated. This campaign cannot identify when a
  capability emerged during training.
- `K=1` uses the English-only six-task request set. `K={12,50,200}` use the
  same frozen multilingual request set. Do not compare their all-language
  macro averages directly; use English or an explicit common-language slice.
- Three-seed inference is limited to B-ladder `E={1,16,32}` and
  `K={1,12,200}`. Other cells remain descriptive one-seed results.
- Preparation validates source hashes, final steps, realized tokens, seeds,
  tokenizer, learning rate, model recipe, and source expert-parallel topology.
- Requests are sampled once from pinned datasets. Native scores must cover the
  complete frozen manifest and pass the lm-evaluation-harness parity checks.
- No pretraining-corpus benchmark-contamination audit is claimed. Report this
  limitation with downstream results.

## Prepare

Run from the repository root:

```bash
PROFILE=configs/benchmarks/stage1_abcd_jointmoe_final_a40.json
SLURM_CONFIG=configs/benchmarks/stage1_abcd_jointmoe_final_a40_slurm.json
LM_EVAL_PYTHON="$(jq -r '.lm_eval_python' "$PROFILE")"

PYTHONPATH=src:external/lm-evaluation-harness:. \
  "$LM_EVAL_PYTHON" \
  -m multilingual_megatron.experiments.thesis.stage1_jointmoe_benchmark \
  --profile "$PROFILE" validate

PYTHONPATH=src:external/lm-evaluation-harness:. \
  "$LM_EVAL_PYTHON" \
  -m multilingual_megatron.experiments.thesis.stage1_jointmoe_benchmark \
  --profile "$PROFILE" prepare
```

`prepare` writes two immutable request manifests, 82 score specifications, and
a preparation receipt. Generated campaign outputs are ignored by Git and must
not be edited by hand.

## Measure runtime first

The timing wave contains eight real campaign jobs: the D final checkpoint for
each expert count, once with the English requests (`K=1`) and once with the
multilingual requests (`K=12`). Planning performs complete launcher dry-runs
but submits nothing:

```bash
scripts/slurm/submit_stage1_jointmoe_benchmark.sh \
  plan-calibration "$PROFILE" "$SLURM_CONFIG"
```

After review, submit only the timing wave:

```bash
scripts/slurm/submit_stage1_jointmoe_benchmark.sh \
  submit-calibration "$PROFILE" "$SLURM_CONFIG"
```

Each completed job records full execution time from runner start through
metric aggregation. After all eight finish, derive the campaign estimate:

```bash
PYTHONPATH=src:external/lm-evaluation-harness:. \
  "$LM_EVAL_PYTHON" \
  -m multilingual_megatron.experiments.thesis.stage1_jointmoe_benchmark \
  --profile "$PROFILE" estimate-runtime
```

`runtime_estimate.json` reports measured calibration cost, extrapolated serial
job-hours and GPU-hours for all 82 models, the remaining 74-model cost, and a
1.25x planning estimate. It excludes scheduler queue time; calendar time still
depends on A40 concurrency. The D-based extrapolation is a planning estimate,
not a measured runtime for the smaller ladders.

## Run the remaining checkpoints

The remaining cohort cannot be submitted until the runtime estimate exists:

```bash
scripts/slurm/submit_stage1_jointmoe_benchmark.sh \
  plan-remaining "$PROFILE" "$SLURM_CONFIG"
scripts/slurm/submit_stage1_jointmoe_benchmark.sh \
  submit-remaining "$PROFILE" "$SLURM_CONFIG"
```

Jobs preserve each checkpoint's sealed expert-parallel world size: A and B use
one GPU; C/E32 uses two; D/E16 uses two; and D/E32 uses four. Every job records
scheduler context, input hashes, native scores, replayed metrics, and a stable
runtime receipt. Duplicate submission and output overwrite are rejected.

## Final report

After all 82 jobs complete:

```bash
PYTHONPATH=src:external/lm-evaluation-harness:. \
  "$LM_EVAL_PYTHON" \
  -m multilingual_megatron.experiments.thesis.stage1_jointmoe_benchmark \
  --profile "$PROFILE" report
```

The machine-readable handoff is `comparison_report.json` under the campaign
output root. It retains ladder, expert count, language count, training seed,
source cohort, and per-model metric lineage.

## Complete checkpoint-grid campaign

The all-readout extension evaluates every checkpoint in the released scaling
grid, including the full replicated B-seed learning curves:

- 400 canonical readouts: all `A-D x E={1,4,16,32} x K={1,12,50,200}`
  checkpoints at each ladder's declared token horizons; and
- 108 replicated B readouts: `E={1,16,32} x K={1,12,200} x
  seed={5678,91011}` at all six B horizons.

This is 508 benchmark jobs over 82 independent training trajectories. The
checkpoint readouts within each trajectory are dependent repeated measures.
The profile inherits and hash-pins the final-campaign task, request-sampling,
tokenizer, Bridge, harness, A40, and parity contracts while changing the
checkpoint selection and scientific claim boundary.

Prepare and validate the complete cohort:

```bash
PROFILE=configs/benchmarks/stage1_abcd_jointmoe_all_readouts_a40_v2.json
SLURM_CONFIG=configs/benchmarks/stage1_abcd_jointmoe_final_a40_slurm.json
LM_EVAL_PYTHON="$(jq -r '.lm_eval_python' configs/benchmarks/stage1_abcd_jointmoe_final_a40.json)"

PYTHONPATH=src:external/lm-evaluation-harness:. \
  "$LM_EVAL_PYTHON" \
  -m multilingual_megatron.experiments.thesis.stage1_jointmoe_benchmark \
  --profile "$PROFILE" validate

PYTHONPATH=src:external/lm-evaluation-harness:. \
  "$LM_EVAL_PYTHON" \
  -m multilingual_megatron.experiments.thesis.stage1_jointmoe_benchmark \
  --profile "$PROFILE" prepare

scripts/slurm/submit_stage1_jointmoe_benchmark.sh \
  plan-all "$PROFILE" "$SLURM_CONFIG"
```

`plan-all` performs launcher dry-runs for all 508 score specifications and
submits nothing. After it passes, the whole campaign is submitted by one
command:

```bash
scripts/slurm/submit_stage1_jointmoe_benchmark.sh \
  submit-all "$PROFILE" "$SLURM_CONFIG"
```

Each model ID, Slurm name, score directory, metric directory, runtime receipt,
and submission-receipt row includes the nominal token horizon. The preparation
receipt also writes an analysis-ready model inventory under
`analysis_inputs/`. Progress can be materialized without changing jobs:

```bash
PYTHONPATH=src:external/lm-evaluation-harness:. \
  "$LM_EVAL_PYTHON" \
  -m multilingual_megatron.experiments.thesis.stage1_jointmoe_benchmark \
  --profile "$PROFILE" status
```

After all 508 runtime receipts are complete, run `report` as above. In addition
to `comparison_report.json`, it writes normalized CSV and JSONL tables under
`analysis_tables/`:

- `model_readouts`: one row per checkpoint, including the equal-task macro;
- `benchmark_metrics`: one row per checkpoint and benchmark; and
- `language_metrics`: one row per checkpoint, benchmark, and language.

The table manifest records row counts, columns, paths, and SHA-256 hashes. Raw
per-request likelihood scores remain available in the per-model `scores/`
directories for later margin or onset analyses.
