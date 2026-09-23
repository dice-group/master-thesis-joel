# Stage 1 JointMoE-x1 interaction findings

Scope: the M2 interaction campaign completed on 2026-08-28, not the current
RN14 selection. For current paper results, see
[analysis coverage](../result_analysis/coverage.md).

Status: exploratory model development. The registered M2 selection remains
the authoritative result and is not replaced by this analysis.

## Findings

- Expert gains diminish after E16 in all 16 ladder-by-K cells.
- The matched K200-minus-K12 loss penalty grows with `D_t` in all 16
  ladder-by-E trends.
- E32 attenuates that multilingual penalty relative to E1 at all 17 matched
  ladder-by-horizon readouts.
- Adjacent-ladder `N_act` gains are larger at K200 than K12 in all 12
  ladder-pair-by-E cells.
- On the K200 holdout, M2 is worse than M1 for A/B but better for C/D. This
  crossover is consistent with missing K-dependent `N_act` and `D_t`
  exponents, not with an absence of language-count modeling in M2.

These are descriptive consistency counts, not independent significance tests:
languages and checkpoints are nested within 64 training trajectories.

## Recommended nested family

The new K interaction uses multilingual K12 as its reference and does not use
English-only K1 as evidence for a multilingual slope.

| Model | Change relative to M2 | Shared parameters |
|---|---|---:|
| M2 | Registered baseline | 10 |
| M2-KN | Add one K-dependent `alpha` term | 11 |
| M2-KD | Add one K-dependent `beta` term | 11 |
| M2-KND | Add both terms | 12 |

Each language also has three profiled nuisance coefficients: `L_inf`, `A`, and
`B`. Thus a 200-language fit has 610, 611, 611, or 612 total fitted
coefficients respectively; the scientific complexity comparison concerns the
10--12 shared structural parameters. The 50-language K200-common fold has
160, 161, 161, or 162 total fitted coefficients respectively.

Do not add saturation, E-by-K slopes, or triple interactions in this round.
The present grid has only four E levels and one interior multilingual K level,
which is insufficient to identify those additions cleanly.

## Fitting and comparison cost

The previous M2 campaign used 59,049 starts per fold. Across the three primary
folds it consumed approximately 4,579 CPU-hours. A naive three-level Cartesian
grid would require 177,147 starts for either 11-parameter model and 531,441 for
the 12-parameter model per fold, or approximately 75,000--90,000 CPU-hours for
all three candidates over the same folds. This is not recommended.

Because the candidates nest M2 at zero-valued new coefficients, use retained
M2 basins plus explicit starts only along the one or two new dimensions. A
defensible staged estimate is:

- three-fold exploratory comparison: about 25--60 CPU-hours including basin,
  boundary, and direct-fit audits;
- balanced 4-outer-by-3-inner grouped comparison: about 150--400 CPU-hours,
  depending on retained basin count and audit repeats;
- expected wall time with broad CPU allocation: hours rather than days, but
  scheduler availability remains the main uncertainty.

No GPU training is required. Implementation is moderate: add the three model
forms, analytic Jacobians and bound checks, nested trajectory manifests,
warm-start generation, reduction/reporting, and focused nesting/Jacobian/
membership tests. A practical engineering estimate is one to two focused days
for implementation and tests, followed by roughly half a day for campaign
execution, reduction, and audit if CPU scheduling is favorable.

Any same-grid improvement remains exploratory because these forms were
motivated after inspecting all three existing primary holdouts. Promotion over
M2 requires a prospectively sealed fresh panel spanning multiple `N_act`, E,
multilingual K, and seed regimes.

## Bounded campaign result (2026-08-28)

The bounded screen selected M2-KN, the one-shared-parameter extension in which
the model-size exponent `alpha` varies with multilingual K. Its equal-fold
held-out RMSE was `0.05012777`, versus `0.05066808` for M2, `0.05184395` for
M2-KD, and `0.05055301` for M2-KND. M2-KN was the only candidate admitted by
the frozen paired one-standard-error rule.

The subsequent leakage-controlled nested check made each model choice using
only the corresponding outer training split. It retained M2 for outer ladders
A and B and selected M2-KN for C and D. On the untouched outer trajectories,
M2-KN reduced RMSE by `0.00014494` on C and `0.00124780` on D. Across all 64
outer trajectories, the nested-selected procedure reduced RMSE from
`0.06030197` to `0.05998379`: an absolute change of `-0.00031818` and a relative
change of `-0.5276%`. A paired 10,000-replicate whole-trajectory bootstrap put
the central 95% interval at `[-0.00060529, -0.00003008]` and favored the nested
procedure in `98.57%` of replicates.

The frozen promotion rule nevertheless fails because M2-KN was selected in
only two of four inner loops, below the required three. The decision is
therefore `retain_registered_m2`. M2-KN is the leading simple candidate for a
future prospectively sealed panel, not a replacement for the registered M2
result in the current study. Its fitted negative `gamma_n` on C and D is
consistent with a weaker model-size decay exponent at high K, but this remains
an exploratory mechanistic interpretation.

All smoke, screen, nested, and numerical-audit jobs completed without scheduler
or fit failures. The campaign executed 3,377 numerical starts in 321 Slurm
tasks. Every retained fit was interior, all effective exponents remained
positive, all basin checks found three equivalent starts, and all direct-fit
equivalence checks resolved.

## Paper-table handoff

This section is the table-ready source for a later paper-writing agent. Values
below are copied from the sealed JSON reports, not transcribed from notebook
display output. The metric is trajectory-balanced held-out RMSE of adjusted
language loss; lower is better.

### Registered model-selection context

| Model | Shared structural parameters | Equal-fold RMSE | Selected by frozen rule |
|---|---:|---:|---|
| M0 | 4 | 0.09538144 | No |
| M1 | 8 | 0.05236211 | No |
| M2 | 10 | **0.05066808** | **Yes** |

M1 allows the model-size and data exponents `alpha(E)` and `beta(E)` to vary
with expert count, but keeps the language-count exponents `phi` and `psi`
constant across expert counts. M2 adds `phi(E)` and `psi(E)`, introducing the
E-by-K interaction. This registered M0/M1/M2 comparison preceded the
exploratory K-dependent extensions.

### Exploratory interaction screen

| Model | Additional effect relative to M2 | Shared parameters | Equal-fold RMSE | Delta vs M2 | Relative delta | One-SE eligible |
|---|---|---:|---:|---:|---:|---|
| M2 | Registered baseline | 10 | 0.05066808 | 0.00000000 | 0.000% | No |
| M2-KN | K-dependent `alpha` | 11 | **0.05012777** | **-0.00054031** | **-1.066%** | **Yes** |
| M2-KD | K-dependent `beta` | 11 | 0.05184395 | +0.00117587 | +2.321% | No |
| M2-KND | K-dependent `alpha` and `beta` | 12 | 0.05055301 | -0.00011507 | -0.227% | No |

The screen aggregated the three frozen primary holdouts equally:
`largest_N_act`, `E32`, and `K200_common_languages`. All four models, including
all three new candidates, were fitted and compared in the screen. M2-KN was the
only model retained by the paired 10,000-replicate one-standard-error rule.

### Leakage-controlled nested selection

| Untouched outer ladder | Inner observed-best model | Inner selected model | Inner M2 RMSE | Inner M2-KN RMSE |
|---|---|---|---:|---:|
| A | M2-KN | M2 | 0.04108310 | 0.04092069 |
| B | M2-KN | M2 | 0.05135420 | 0.05129894 |
| C | M2-KN | M2-KN | 0.07273714 | 0.07208616 |
| D | M2-KN | M2-KN | 0.05069604 | 0.04989313 |

For A and B, M2-KN had the lowest observed inner RMSE but M2 remained within
the paired one-standard-error set, so the simpler registered M2 was selected.
No outer-ladder score was accessed before making these choices. M2-KD and
M2-KND were included in every inner comparison but were never selected for an
outer fit.

### Untouched outer evaluation

| Outer ladder | Inner-selected model | M2 RMSE | Selected-procedure RMSE | Absolute delta | Relative delta |
|---|---|---:|---:|---:|---:|
| A | M2 | 0.09557885 | 0.09557885 | 0.00000000 | 0.000% |
| B | M2 | 0.03359930 | 0.03359930 | 0.00000000 | 0.000% |
| C | M2-KN | 0.02911734 | **0.02897240** | **-0.00014494** | **-0.498%** |
| D | M2-KN | 0.05859403 | **0.05734623** | **-0.00124780** | **-2.130%** |
| Aggregate, 64 trajectories | Nested-selected procedure | 0.06030197 | **0.05998379** | **-0.00031818** | **-0.528%** |

The paired whole-trajectory bootstrap used 10,000 replicates with seed
`20260828`. For procedure-minus-M2 RMSE, its percentiles were:

| Percentile | 2.5% | 10% | 50% | 90% | 97.5% |
|---|---:|---:|---:|---:|---:|
| RMSE difference | -0.00060529 | -0.00050382 | -0.00032095 | -0.00013932 | -0.00003008 |

The empirical bootstrap probability that the nested-selected procedure had
lower RMSE was `0.9857`. This is an uncertainty analysis over the 64 outer-held
out trajectories, not evidence from independent training replications.

### Decision and permitted wording

The frozen promotion rule required all three conditions: M2-KN selected in at
least three of four inner loops, a lower observed aggregate outer RMSE, and a
paired 10th-to-90th percentile interval wholly below zero. The latter two
conditions passed, but selection frequency was only two of four. The recorded
decision is therefore **retain registered M2**.

Recommended paper wording:

> A post-hoc, leakage-controlled nested-resampling sensitivity analysis found
> that the one-parameter M2-KN extension reduced aggregate held-out RMSE by
> 0.53% relative to M2. The paired trajectory bootstrap interval excluded zero,
> but M2-KN was selected in only two of four inner loops and therefore failed
> the prespecified promotion criterion. We retain M2 as the registered model
> and treat M2-KN as a candidate for prospective validation.

Do not write that M2-KN is the confirmed, compute-optimal, or significantly
superior law. The candidate family was motivated after inspecting this dataset,
and trajectories share corpus, language, and recipe structure. The bootstrap
supports an exploratory within-grid difference, not prospective model-law
validation.

### Optimization and numerical scope

M2-KN was not fitted with the naive 177,147-start Cartesian grid. Each decisive
fit used 24 targeted starts: eight retained M2 basins crossed with three
`gamma_n` seeds. All 24 starts converged for the outer C and D fits. Each fit
was interior, three independent basin starts reproduced the optimum, and a
direct joint fit agreed with the retained objective to at most `4.8e-10`
relative difference. Maximum prediction disagreement was below `4.8e-6` for
M2-KN. Thus the present limitation is independent identification and selection
stability, not evidence of optimizer failure. A full Cartesian rerun is not a
prerequisite for reporting the exploratory result.

Canonical artifact seals:

- Screen report: `2b9f8dd0ee9c4deb5e58d809d29eaf67efae579287d6d8b65d0802dad508ffd8`
- Nested inner selection: `d801056f66d84876d822bac3dcde380d5ca2a1688d3db0a63eeff5dfaa176d29`
- Nested outer numerical audit: `bbb3704f2625c6eca2ad74de89e17d22afe7c068c5215f804dcf854743bdb286`
- Nested final report: `822fbd3ef3dc3d4e035cd4b811d93661e84cc8ebf92bc1a60341adda63f41b9b`

## Evidence

- Full generated report:
  `result_analysis/stage1_jointmoe_x1_interaction_diagnostics_v1/interaction_diagnostics_report.md`
- Signed generated manifest:
  `result_analysis/stage1_jointmoe_x1_interaction_diagnostics_v1/analysis_manifest.json`
- Registered selection:
  `result_analysis/stage1_scaling_fit_jointmoe_x1_v1/reports/candidate_selection.json`
- Bounded screen report:
  `result_analysis/stage1_m2_k_interaction_v1/reports/screen_report.json`
- Nested final report:
  `result_analysis/stage1_m2_k_interaction_v1/reports/nested_final_report.json`
- Nested numerical audit:
  `result_analysis/stage1_m2_k_interaction_v1/reports/nested_outer_numerical_audit.json`
