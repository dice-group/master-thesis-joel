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
  -m multilingual_megatron.experiments.thesis.stage1_benchmarking.jointmoe \
  --profile "$PROFILE" validate

PYTHONPATH=src:external/lm-evaluation-harness:. \
  "$LM_EVAL_PYTHON" \
  -m multilingual_megatron.experiments.thesis.stage1_benchmarking.jointmoe \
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
  -m multilingual_megatron.experiments.thesis.stage1_benchmarking.jointmoe \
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
  -m multilingual_megatron.experiments.thesis.stage1_benchmarking.jointmoe \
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
  -m multilingual_megatron.experiments.thesis.stage1_benchmarking.jointmoe \
  --profile "$PROFILE" validate

PYTHONPATH=src:external/lm-evaluation-harness:. \
  "$LM_EVAL_PYTHON" \
  -m multilingual_megatron.experiments.thesis.stage1_benchmarking.jointmoe \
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
  -m multilingual_megatron.experiments.thesis.stage1_benchmarking.jointmoe \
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

## Scientific all-readout analysis bundle

After `report` succeeds for all 508 readouts, build the maintained seed-aware
result bundle:

```bash
PYTHONPATH=src:external/lm-evaluation-harness:. \
  "$LM_EVAL_PYTHON" \
  -m multilingual_megatron.experiments.thesis.stage1_benchmarking.jointmoe \
  --profile "$PROFILE" analyze
```

The command fails closed on source hashes, canonical table row counts, frozen
request choice counts, the common-English request intersection, submission/job
identity, trajectory count, and the replicated B panel. It writes
`scientific_analysis_v1/manifest.json` under the campaign output root, plus:

- checkpoint-level scores with chance baselines derived from the frozen
  multiple-choice requests;
- one-row-per-trajectory learning-curve summaries and discrete post-hoc
  threshold-crossing brackets;
- all 82 endpoints and the canonical 64-cell final grid;
- 54 three-seed B cell summaries with mean, sample SD, and range;
- matched seed-wise E32-minus-E1, K200-minus-K12, and common-English
  K200-minus-K1 contrasts with direction stability; and
- a machine-readable integrity receipt, initial findings JSON, and bounded
  initial Markdown analysis.

The primary six-task composite remains within-request-set only. Cross-`K`
comparisons involving `K=1` use the four exact benchmark-language requests
that are byte-identical across the English and multilingual manifests. The
threshold grid and trajectory slopes are descriptive; they are not capability
onset estimates or independent replications. No significance tests are emitted
from the three-seed panel, and no contamination audit is claimed.

## Benchmark-scaling figures

Render the optional paper-ready visualization extension from the sealed
scientific bundle with the Bridge environment, which provides Matplotlib:

```bash
PYTHONPATH=src:external/lm-evaluation-harness:. \
  conda run -n bridge-train python \
  -m multilingual_megatron.experiments.thesis.stage1_benchmarking.jointmoe \
  --profile "$PROFILE" visualize
```

This writes PNG and vector PDF versions of the absolute-score grid, the
within-trajectory change-from-0.5B grid, and the slope heatmap under
`scientific_analysis_v1/figures/`. The same command also renders the compact
paper views: task signal and learning, the bounded B-seed task curves, the
four-panel full-grid compute curves, and the chance-adjusted slope map. The
adjacent CSV/JSONL tables contain the exact plotted values.
`visualization_manifest.json` seals the source-analysis manifest, every
implementation module, table, and figure by SHA-256.

The plots retain the experimental hierarchy: ribbons are observed min--max
ranges over the three independent B seeds only for
`E={1,16,32}, K={1,12,200}`. Every other curve is explicitly single-seed and
descriptive; readout checkpoints are not treated as replications.

Benchmark analysis and plotting live exclusively under
`result_analysis/downstream_evaluations/campaign/`.
The existing campaign `analyze` and `visualize` commands delegate there;
`analysis.py` owns analysis orchestration;
`analysis_artifacts.py`, `analysis_scores.py`, `analysis_replication.py`, and
`analysis_reporting.py` respectively own artifact contracts, score
derivations, bounded seed comparisons, and reports. For visualization,
`analysis_plots.py` owns the sealed bundle, `visualization_data.py` owns pure
plot-table derivations, and `visualization_plots.py` plus `paper_plots.py` own
the audit and compact renderers. There is no duplicate paper-only analysis
command.


Execution, task definitions, request construction, scoring specifications and
score collection remain in `src/.../stage1_benchmarking/`, shared with Stage 2.
Moving the analysis preserves numerical definitions and existing result
artifacts. New analysis receipts hash the relocated source files. Exact replay
of source-bound historical bundles requires their recorded Git revision.
