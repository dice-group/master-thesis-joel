# Stage-1 JointMoE all-readout benchmark: initial results

Date: 2026-08-31
Campaign: `stage1_abcd_jointmoe_all_readouts_a40_v2`
Scientific status: complete campaign; exploratory full grid; descriptive
three-seed confirmation only for the declared B subset.

## Completion and sealed bundle

All 508 submitted jobs completed with Slurm state `COMPLETED` and exit code
`0:0`. Artifact reconciliation independently found 508 complete, zero partial,
and zero pending readouts. The results cover 82 independently trained
trajectories: 400 canonical A-D checkpoint readouts and 108 additional B-seed
readouts.

The canonical result bundle is:

```text
outputs/stage1_benchmark_jointmoe/
  stage1_abcd_jointmoe_all_readouts_a40_v2/
  scientific_analysis_v1/manifest.json
```

Manifest payload SHA-256:
`1b213141c610b9d7c7538d2a007e87bfb043fdfe14673d8b600c56584aa07d7f`.
Manifest file SHA-256:
`fbe8c5e3051f6417a770fb3596233cbed7da733c46da86948acefde0a1f34f41`.

The bundle validates source payload and file hashes, canonical CSV/JSONL row
counts, all 508 submission-to-runtime job identities, frozen request choice
counts, the exact common-English request intersection, the 82-trajectory grain,
and the full replicated B panel. It contains paired CSV/JSONL tables, an
integrity receipt, machine-readable findings, and a bounded Markdown analysis.

Measured benchmark execution was 132.66 A40 GPU-hours and 90.24 serial
job-hours, excluding queue time. The A/B/C/D contributions were 11.17, 35.51,
25.92, and 60.06 GPU-hours respectively.

## Metric and comparison contract

The primary score is `acc_norm`, first averaged equally over languages within
each benchmark and then equally over the six benchmark families. Frozen request
multiplicity gives four choices for Belebele, HellaSwag, ARC Easy, and Global
MMLU and two choices for XStoryCloze and XCOPA. The resulting task-equal random
choice baseline is 33.333%.

K1 uses the English-only request set; K12/K50/K200 use the multilingual request
set. Their six-task composites are not compared directly. Cross-K comparisons
with K1 use four exact benchmark-language slices whose frozen request contents
are identical in both manifests: Belebele `eng_Latn`, XStoryCloze `en`, ARC
Easy `en`, and Global MMLU `en`.

## Benchmark-scaling visualization

The deterministic visualization extension is sealed at
`scientific_analysis_v1/visualization_manifest.json`. Its exact plot data are
available as paired CSV/JSONL tables alongside three PNG/vector-PDF figure
pairs under `scientific_analysis_v1/figures/`:

- `benchmark_scaling_grid_absolute` shows the full 4-by-4 ladder/K grid;
- `benchmark_scaling_grid_change` subtracts each trajectory's 0.5B readout;
- `benchmark_scaling_slope_heatmap` summarizes each trajectory's OLS score
  slope per actual-token doubling.

The slope view is broadly positive but sharply differs in magnitude: 80/82
trajectory slopes are positive. The positive counts and median slopes are
21/22 and +1.023 pp/doubling for K1, 22/22 and +0.200 for K12, 16/16 and
+0.218 for K50, and 21/22 and +0.243 for K200. These are descriptive curve
summaries, not repeated-measures significance evidence. K1 and K>=12 use
different six-task request sets, and single-seed grid cells do not establish
seed-general scaling behavior.

## Initial findings

### A ladder

At 8B tokens, the A/K1 primary scores are 41.00%, 41.00%, 44.50%, and 44.17%
for E1/E4/E16/E32. From the first 0.5B readout, E16 improves by 6.00 percentage
points and E32 by 4.83 points. The corresponding A/K>=12 endpoint changes are
small: -0.30 to +1.05 points across the twelve cells. Thus A has clear observed
English learning-curve movement, but the one-seed A grid does not establish
seed-general capability or a robust multilingual expert effect.

For canonical E32 endpoints, K1 rises from 44.17% at A/8B to 47.17% at B/16B,
50.83% at C/32B, and 52.33% at D/32B. The K>=12 primary composites remain in
the narrower 36.09%-38.32% band. These ladder comparisons jointly change model
size and terminal tokens; they are descriptive scale trajectories, not isolated
parameter or token effects.

### Three-seed B expert contrasts at 16B

| Scope | Mean E32-E1 | Sample SD | Seed range |
| --- | ---: | ---: | ---: |
| K1 English six-task | +2.000 pp | 2.000 pp | 0.000 to +4.000 pp |
| K12 multilingual six-task | +0.064 pp | 0.469 pp | -0.355 to +0.570 pp |
| K200 multilingual six-task | +0.136 pp | 0.242 pp | -0.117 to +0.366 pp |

Across all six B horizons and three seeds, E32-E1 is positive in 14/18 K1,
13/18 K12, and 14/18 K200 comparisons. The English effect recurs, but the final
multilingual means are small relative to seed variation and their directions
are not stable across all three seeds.

### Three-seed B language contrasts at 16B

| Experts | K200-K12 multilingual | K200-K1 common English |
| --- | ---: | ---: |
| E1 | +0.093 pp (SD 0.043) | -4.250 pp (SD 2.179) |
| E16 | -0.221 pp (SD 0.477) | -4.250 pp (SD 0.661) |
| E32 | +0.165 pp (SD 0.349) | -4.417 pp (SD 1.876) |

K200 has no stable overall six-task advantage over K12. The common-English
K200-K1 contrast is negative in all 18 E16 and all 18 E32 seed-by-horizon
comparisons. This is a consistent observed trade-off under a coupled change in
language count and corpus mixture; it does not identify language count alone as
the cause.

### Capability onset

All 82 trajectories are already above the task-equal random-choice point
estimate at the first 0.5B readout. Therefore onset at that weakest threshold is
left-censored: the campaign shows that benchmark signal is present by 0.5B, not
when it first emerged. Higher post-hoc chance-adjusted thresholds are provided
as discrete sensitivity brackets and must not be presented as inferential
capability-onset estimates.

## Claim boundary and next analysis

- Checkpoints, tasks, languages, and examples are nested observations, not
  independent replications.
- The full A-D grid is one seed per cell. Only the declared B panel has three
  independent training seeds.
- With three seeds, report means, sample SDs, ranges, and matched directions;
  do not claim significance or full-grid seed invariance.
- No benchmark-contamination audit of the pretraining corpus is available.
- Per-task/per-language decomposition and longitudinal models are appropriate
  next, but formal claims need trajectory-clustered or seed-wise inference and
  multiplicity control.
