# Stage 1 JointMoE-x1 interaction findings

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
