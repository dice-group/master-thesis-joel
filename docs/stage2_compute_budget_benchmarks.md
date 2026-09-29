# Stage 2 cooled compute-budget checkpoint benchmarks

## Completed campaign: 27 September 2026

The corrected four-model comparison uses the JointMoE-LR baseline and the
preselected cooled Nemotron, Qwen and DeepSeek budget endpoints. The profile is
`configs/benchmarks/stage2_compute_budget_cooled_h100.json`; the execution package
is `outputs/stage2_benchmarks_20260927/compute_budget_cooled_h100_v1/`.
All 60 checkpoint/input bindings and the submission dry run passed.
**All 56 full benchmarks, four smoke checks and four collectors completed
successfully (64 jobs, exit code 0).** The final collector finished on
27 September at **21:46:58 CEST**. Each model has all fourteen families and
2,014 language-metric rows including subgroup rows. Collected summaries are
in the package's `summary/` directory; `completion_verification.json` records
scheduler exits, summary identities, family membership and score-file checks.
The full evaluations consumed **32.045 H100-hours**, or **32.425833 hours**
including smoke checks. Evaluation cost is separate from training cost.
Execution receipts are in `submissions/`; do not submit the package again.

`smoke_validation_observation.json` records independent validation of 14,480
baseline, 14,456 DeepSeek, 14,458 Nemotron and 14,624 Qwen smoke requests.
All passed native/direct parity and exact token coverage. Maximum observed
batch-score differences were 0, 0, 0.00000692 and 0.00001507 nat respectively,
all below 0.01 nat. Full benchmark validation and collection also passed.
The read-only `monitor.py --watch` records scheduler changes in
`monitor_status.json` and `monitor_history.jsonl`; it stops on a terminal
failure or campaign completion and does not submit, cancel or repair jobs.

The original `stage2_compute_budget_h100.json` profile and
`outputs/stage2_benchmarks_20260924/compute_budget_h100_v1/` package are historical:
they select an uncooled fixed-2e-4 baseline, not the intended JointMoE baseline.
Do not submit that package for this comparison. Its inputs and receipts remain
unchanged. The separately cooled fixed-2e-4 checkpoint from job 3416810 is a
historical control and is excluded from this four-model preparation.

## Verified cooled endpoints

| Recipe | Checkpoint step | Native tokens | Measured H100-hours | Difference from 500 | Final LR |
|---|---:|---:|---:|---:|---:|
| Baseline L26, JointMoE LR | 176,348 | 44,228,411,392 | 504.72 | +0.94% | 0 |
| Nemotron L35 | 124,832 | 32,723,959,808 | 496.53 | -0.69% | 4.5e-6 |
| Qwen L33 | 150,560 | 39,468,400,640 | 460.50 | -7.90% | 3.375e-6 |
| DeepSeek L27 | 142,800 | 37,434,163,200 | 469.18 | -6.16% | 3.375e-6 |

All four passed fresh full-state inspection (model, optimizer, scheduler, RNG,
step and consumed samples). Every shard referenced by checkpoint metadata is
present and nonempty. Saved scheduler progress equals the decay endpoint.
All four checkpoint-specific GPU smokes subsequently passed loading and
numerical validation.
Evidence and the reproducible CPU audit are in
`outputs/stage2_benchmarks_20260927/compute_budget_audit/`.

Checkpoint paths relative to this repository:

- Baseline: `outputs/stage2_preparation_20260926/baseline_l26_jointmoe_lr_target500_v2/train/checkpoints/iter_0176348`
- Nemotron: `outputs/pipeline_runs/otus_nemotron3_super_l35_merlin_phase2_2node_production_v1/train/checkpoints/iter_0124832`
- Qwen: `outputs/stage2_preparation_20260911/qwen_final_training_v3/compute_0150560/checkpoints/iter_0150560`
- DeepSeek: `outputs/stage2_preparation_20260911/deepseek_final_training_v2/compute_0142800/checkpoints/iter_0142800`

## Accounting and interpretation

Baseline job 3441192 completed successfully on 27 September at 02:49:13 CEST.
Its eight-H100 allocation lasted 52,607 seconds: 116.904444 H100-hours. Adding
the measured 387.815556-hour parent prefix gives **504.72 H100-hours**. Startup,
checkpoint saving and shutdown are included. The old continuation and the
separate historical-LR control are not charged to this checkpoint; they remain
separate study expenditures. See the [cooldown runbook](stage2_baseline_budget_cooldown.md).

Nemotron uses the complete eight-H100 allocation 2417789. Qwen and DeepSeek
use their complete four-H100 allocations 2954464 and 2954380, respectively.
Each contains the shared prefix and its compute-endpoint cooldown, including
startup/checkpoint/shutdown overhead. Later 69B branches, queue time, benchmark
work and calibration are excluded. DeepSeek's failed earlier attempt cost
another 0.755556 H100-hours, reported separately (469.94 including that attempt).
Fresh Slurm accounting confirms successful completion and these costs.

These are single-training-seed recipe comparisons **near a shared budget**,
not exactly equal-compute or isolated architecture comparisons. Keep actual
hours and native tokens beside results. Qwen and DeepSeek finished 6–8% below
the target; no endpoint was changed based on benchmark scores. Baseline uses
linear final-20% decay to zero, while the others use final-20% minus-sqrt decay
to a nonzero minimum. All are cooled, but their LR schedules are not identical.

## Fourteen-family scoring contract

The suite contains Belebele, Global MMLU, HellaSwag, Uhura ARC Easy,
XCOPA/COPA, XStoryCloze, MultiBLiMP, XCOMPS, X-CSQA, monolingual FLORES,
monolingual NTREX, ARC Easy EU20, SIB200 and Taxi1500.

The package reuses the completed final-token campaigns' exact native-token
caches, raw document populations, prompts, labels, metrics, 2048-token context
limit and model-specific scoring settings. Baseline retains its validated
FP64 expert/router arithmetic; other models retain native arithmetic. Weights
are unchanged. Final-checkpoint scores are not reused as budget results.
The [final benchmark guide](stage2_extended_benchmarks.md) defines the accepted
protocol, task sources, truncation and byte-normalized loss metrics.

Four checkpoint-specific smoke checks gate 56 independent full jobs, fourteen
per model. Native/direct parity, finite scores, exact token coverage and
fixed/automatic batch agreement within 0.01 nat remain required. Every full
job additionally calibrates batching on its own inputs. Four CPU collectors
depend on their respective fourteen full tasks. Dependencies use `afterok`
and cancel on invalid dependencies. Every GPU job requests **one H100**.

Per-task wall limits reuse measured final-checkpoint runtimes with a 50%
allowance plus 15 minutes, rounded up to 15 minutes with a 30-minute minimum.
The completed final-token full suite consumed about 31.4 H100-hours, excluding
smoke/calibration and Qwen's short XCOPA execution in a debug allocation.
The cooled-budget campaign measured 32.045 H100-hours for its full suite.

## Results and reproduction

The following tables use equal weight per language/script variant within each
family and exclude subgroup rows to avoid double counting. Language sets,
sample counts and byte denominators match across all eight summaries. Accuracy
is percent (higher is better), bits per byte is lower-is-better, and bold marks
the best unrounded score. These are single-seed recipe comparisons; the two
checkpoints are paired readouts, not independent training replicates. Native
tokenizers imply different text exposure per token. FLORES and NTREX measure
monolingual likelihood, not translation. Classification scores near chance or
below majority-label baselines require cautious interpretation.

## Cooled budget checkpoints

| Benchmark | Metric | Languages/variants | Baseline | Nemotron | Qwen | DeepSeek |
|---|---|---:|---:|---:|---:|---:|
| Belebele | acc_norm | 122 | 27.73 | **29.19** | 29.11 | 29.00 |
| Global MMLU | acc_norm | 42 | 25.90 | **26.25** | 26.19 | 26.18 |
| HellaSwag | acc_norm | 32 | 31.32 | 34.71 | **35.26** | 34.71 |
| Uhura ARC Easy | acc_norm | 7 | 31.08 | 33.13 | 33.22 | **33.37** |
| XCOPA/COPA | acc_norm | 12 | 53.73 | 55.60 | **56.03** | 55.60 |
| XStoryCloze | acc_norm | 11 | 58.43 | 61.52 | **62.13** | 61.67 |
| MultiBLiMP | acc | 61 | 90.50 | **93.04** | 92.56 | 92.65 |
| XCOMPS | acc | 17 | 55.54 | 56.67 | 56.60 | **56.74** |
| X-CSQA | acc_pmi | 16 | 26.44 | **28.32** | 27.57 | 27.93 |
| ARC Easy EU20 | acc_char | 20 | 33.37 | **36.57** | 36.49 | 36.42 |
| SIB200 | acc | 205 | 14.23 | **33.73** | 32.55 | 12.22 |
| Taxi1500 | acc | 877 | 17.38 | 14.24 | **25.28** | 14.52 |
| FLORES mono | bits_per_byte | 204 | 1.838 | **1.679** | 1.694 | 1.681 |
| NTREX mono | bits_per_byte | 128 | 1.085 | 0.999 | **0.994** | 1.005 |

## Final approximately 69B-token checkpoints

| Benchmark | Metric | Languages/variants | Baseline | Nemotron | Qwen | DeepSeek |
|---|---|---:|---:|---:|---:|---:|
| Belebele | acc_norm | 122 | 27.85 | **29.84** | 29.67 | 29.57 |
| Global MMLU | acc_norm | 42 | 25.95 | **26.56** | 26.45 | 26.55 |
| HellaSwag | acc_norm | 32 | 31.93 | **37.38** | 37.27 | 36.75 |
| Uhura ARC Easy | acc_norm | 7 | 31.17 | **34.09** | 32.96 | 33.81 |
| XCOPA/COPA | acc_norm | 12 | 54.13 | **58.23** | 57.10 | 57.03 |
| XStoryCloze | acc_norm | 11 | 59.23 | 63.59 | **63.85** | 63.12 |
| MultiBLiMP | acc | 61 | 90.31 | **93.24** | 92.86 | 92.72 |
| XCOMPS | acc | 17 | 56.20 | **57.85** | 57.40 | 57.57 |
| X-CSQA | acc_pmi | 16 | 27.21 | **29.73** | 28.85 | 29.04 |
| ARC Easy EU20 | acc_char | 20 | 33.55 | **39.30** | 38.55 | 38.60 |
| SIB200 | acc | 205 | 12.53 | **24.58** | 18.80 | 13.53 |
| Taxi1500 | acc | 877 | 16.22 | 14.47 | **20.63** | 14.43 |
| FLORES mono | bits_per_byte | 204 | 1.861 | **1.652** | 1.680 | 1.672 |
| NTREX mono | bits_per_byte | 128 | 1.089 | **0.968** | 0.976 | 0.987 |

## Descriptive comparison

The six-task composite averages only the original six normalized-accuracy tasks, with equal task weight. It does not combine all fourteen metrics.

| Model | Budget six-task mean | Final six-task mean | Change (percentage points) |
|---|---:|---:|---:|
| Baseline | 38.03 | 38.38 | +0.34 |
| Nemotron | 40.07 | 41.62 | +1.55 |
| Qwen | 40.32 | 41.22 | +0.90 |
| DeepSeek | 40.09 | 41.14 | +1.05 |

Nemotron leads 7/14 primary metrics at the budget endpoint, Qwen 5/14 and
DeepSeek 2/14. At the final-token endpoint Nemotron leads 12/14 and Qwen 2/14.
These counts are descriptive, not significance tests. SIB200 drops by 9.15
percentage points for Nemotron and 13.75 for Qwen between these endpoints;
baseline FLORES/NTREX bits per byte worsen slightly. Preserve these declines
alongside gains; additional training does not uniformly improve this suite.

The canonical table calculation is
`result_analysis/downstream_evaluations/stage2.py`, with eight summary checksums,
model/campaign identities and explicit metric choices in
`configs/result_analysis/stage2_endpoint_comparison.json`. Source summaries are
ignored local evidence, required for replay; they are not bundled in Git.
Use a fresh output directory:

```bash
conda run -n bridge-train env PYTHONPATH=src:. \
  python -m result_analysis.downstream_evaluations.stage2 \
  --profile configs/result_analysis/stage2_endpoint_comparison.json \
  --inputs . --output outputs/stage2_endpoint_comparison_replay
```

This writes both endpoint CSVs, the six-task composite and input provenance.
The preservation replay matched every unrounded value in the original tables
and composite. Focused tests cover equal-language averaging, subgroup exclusion,
changed checksums, mismatched populations, duplicate rows and nonfinite scores.
The earlier scripts and tables in ignored execution directories remain immutable
historical artifacts; this module is the maintained reproduction entrypoint.
Raw-accuracy and majority-label sensitivity from the original comparison remains
in `outputs/stage2_benchmarks_20260927/comparison/accuracy_sensitivity.csv`.

## Historical validation and submission

The package contains source and engine hashes, fresh checkpoint audits,
checkpoint-bound specifications, reused-input provenance, per-task wall limits,
submission safeguards and CPU collection scripts. The focused preparation and
batching suite passes 30 tests. Independent parity checks confirm all 60
specifications retain the accepted model recipe, ordered overrides, evaluation
settings and tokenizer/input identities. `recipe_parity.json`, `readiness.json`
and `submission_dry_run.log` record success for the sealed package. GPU smoke
success is not implied by CPU preparation.

From the repository root:

```bash
conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONPATH=outputs/stage2_benchmarks_20260927/compute_budget_cooled_h100_v1/source/src:outputs/stage2_benchmarks_20260927/compute_budget_cooled_h100_v1/source \
  python outputs/stage2_benchmarks_20260927/compute_budget_cooled_h100_v1/submit.py
```

This is a dry run. The authorized `--execute` submission has already run;
do not repeat it. Use the
login host, not a training allocation. The launcher refuses duplicate attempts;
reconcile any interrupted submission against its receipts and Slurm first.
Do not edit the bound execution inputs or source. Completed results are under
the package's `summary/` directory.
