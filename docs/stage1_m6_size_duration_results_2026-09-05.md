# M6 size-duration result: substantial gain, incomplete behavioral fit

The CPU campaign is complete. **The extension improves all three primary
heldout RMSEs and the aggregate score, but fails the frozen overall gate
because both specified long-horizon E32 tails worsen.** It is a promising
development result, not a universal best law or independent confirmation.

The tested function is

\[
L_\ell=L_{\infty,\ell}+A_\ell C_6+
B_\ell T_6\left(\frac{N}{10^8}\right)^\zeta.
\]

The one shared exponent ζ was fitted with all existing coefficients, using
training rows only. All data, memberships, weights, Huber scales, original M6
bounds and λ = 0.01 were preserved. See the
[campaign protocol](stage1_m6_size_duration_campaign.md) for the frozen rules.

## Primary scores

Trajectory-balanced RMSE, nats per validation token; lower is better.

| Law | Largest model | E32 | K200, common languages | Equal-fold mean |
|---|---:|---:|---:|---:|
| Chinchilla-form target-token control C0 | 0.072498 | 0.114016 | 0.099944 | 0.095486 |
| Audited harmonized JointMoE J0 | 0.050989 | 0.039888 | 0.060004 | 0.050294 |
| Retained study law M2 | 0.058594 | 0.038299 | 0.055112 | 0.050668 |
| Original M6, λ = 0.01 | 0.057949 | 0.037903 | 0.053042 | 0.049631 |
| Same-optimizer M6, ζ fixed to zero | 0.057946 | 0.037903 | 0.053041 | 0.049630 |
| Size-duration extension M6-ND | **0.035157** | **0.030221** | **0.043550** | **0.036309** |

M0 and M1 are also included in the complete machine-readable comparison; neither
beats the extension on these primary scores. No faithful ATLAS refit is claimed.

Label correction (2026-09-06): C0 was previously described here as total-token;
the fitter and original comparison use D_t. J0 uses D_t and raw log(E), not
the published transformed-expert/total-token JH sensitivity. Numerical scores
and immutable historical receipts are unchanged. The expanded comparison is
specified in `docs/stage1_atlas_comparison.md`.

Relative to original M6, RMSE drops **26.84% overall**, **39.33% on largest-size
extrapolation**, **20.27% on E32**, and **17.89% on K200**. Largest-size RMSE is
**31.05% below J0**, the strongest retained comparator on that fold.

The same-optimizer M6 control changes its mean RMSE by only about 0.00000129.
Thus the gain of about 0.01332 is an equation benefit, not merely numerical
polishing. The shared-union whole-trajectory bootstrap gives the extension
minus same-optimizer M6 mean-RMSE difference as −0.013321, with a descriptive
95% interval [−0.016549, −0.010524]. These intervals condition on the fitted
laws, preserve overlapping-fold dependence, and do **not** correct for prior
model search or estimate independent-seed uncertainty.

## Why the frozen overall gate still fails

All three primary-fold thresholds, the aggregate threshold, positive ζ and
the early size-contrast requirement pass. Both predeclared late E32 checks fail:

| Largest model, approximately 32B tokens | Original M6 RMSE | Extension RMSE | Change |
|---|---:|---:|---:|
| E32 / K12 | 0.104382 | 0.127532 | **22.18% worse** |
| E32 / K50 | 0.103648 | 0.122101 | **17.80% worse** |

These are overoptimistic predictions: mean prediction-minus-observation errors
change from −0.08790 to −0.11452 for K12 and from −0.05975 to −0.08710 for K50.
The largest-model RMSE averaged over all E/K cells at 32B also rises, from
0.05620 to 0.06034. The extension is strongest early: at approximately 0.5B,
largest-model RMSE falls from 0.11032 to 0.03148. At 8B, 16B and 32B it is
worse than both M6 and J0 in the horizon-specific aggregate. Aggregate success
must not obscure that crossover.

The exact matched-exposure C→D size contrast reveals the remaining shape error:

| Total tokens, nominal | Observed size benefit | Original M6 | Extension |
|---|---:|---:|---:|
| 0.5B | 0.040389 | 0.090293 | 0.021025 |
| 2B | 0.057970 | 0.090293 | 0.061074 |
| 8B | 0.075914 | 0.090293 | 0.085898 |
| 16B | 0.080001 | 0.090293 | 0.094507 |
| 32B | 0.077765 | 0.090293 | 0.101285 |

Original M6 predicts a constant size benefit. The extension captures the
duration-dependent direction, but makes the change **too steep**: too little
size benefit early and too much late. Its early absolute contrast error drops
from 0.04990 to 0.01936, but that does not establish the correct full-curve shape.

The fitted decomposition makes this concrete. The extension's model-implied
C→D capacity gap, with its data-error term taken to zero, is **0.126375**,
compared with M6's **0.090293**. At the early horizon its data term subtracts
**0.105350**, leaving the predicted benefit **0.021025**. As that subtraction
decays, the benefit grows toward an overly large fitted capacity gap relative
to the observed late-range gains. This is the equation's mathematical limit,
**not** a measurement of the true infinite-training limit. It motivates checking
the capacity/data tradeoff rather than simply making the same coupling stronger.

## The E32 pressure check is a different quantity

Pressure means K200-minus-K12 loss at matched target-language exposure, not
prediction error. Both observed and predicted curves use the same interpolation
in log target exposure on observed common support; no extrapolation is used.
For heldout ladder D:

| K200 total tokens, nominal | Observed pressure | M6 pressure | Extension pressure |
|---|---:|---:|---:|
| 2B | −0.088818 | −0.063385 | −0.138373 |
| 4B | −0.026076 | −0.036343 | −0.086497 |
| 8B | −0.003382 | −0.014288 | −0.045623 |
| 16B | +0.008432 | +0.003700 | −0.013416 |
| 32B | +0.017070 | +0.018370 | +0.011961 |

The extension predicts the transition to positive pressure too late and has
larger absolute mean-pressure error than M6 at all five displayed horizons.
Consequently, **adding size-duration dependence did not resolve the heldout
expert/breadth/horizon behavior**. These are descriptive means across matched
language/readout observations in one retained trajectory pair, not independent
training replicates or new significance tests. A reasonably close pressure
difference at an endpoint also does not guarantee accurate absolute losses.

## Numerical validity, execution, and costs

- Final candidate: **144/144 successful starts**, **12/12 healthy audits**.
- Same-optimizer M6 control: **24/24 successful starts**, **12/12 healthy audits**.
- ζ = 0 exact parity and analytic derivatives validated; **64 focused tests pass**.
- Fitted ζ: 0.174074 (largest-size fold), 0.155285 (E32), 0.155595 (K200).
- All candidate audits have shared-Jacobian rank 15, positive effective decay
  exponents and no rejected shared-bound contacts. There are no saturated
  nuisance floors or zero A/B contacts in the selected candidate fits.
- Maximum candidate audit prediction discrepancy: 3.40e-8, versus the unchanged
  1e-4 requirement. Objective and gradient certificates also pass unchanged.
- The earlier failed v1/v2 numerical receipts are preserved. v3 fixes numerical
  termination, not the scientific model, bounds, or acceptance thresholds.
- **0.9464 allocated CPU-core-hours**, including every v1/v2/v3 job and the
  baseline control; **zero GPU allocations**. Local implementation, tests,
  preparation and reporting are excluded. Accounting has 174 allocations:
  172 completed and the two explicitly preserved failed v2 audit allocations.
  Every final v3 allocation completed successfully.

## Conclusion and next decision

This is the strongest **aggregate predictor among the audited comparisons in
this campaign**, and the size-duration interaction is a well-supported direction
for further development. It is **not** an all-regime winner: the conservative
frozen gate correctly says **FAIL**, despite large aggregate gains.

The next targeted investigation should explain why the predicted size benefit
keeps growing while the observed benefit levels off, and why long-horizon
overoptimism concentrates in high-expert multilingual cells. Compare possible
capacity-limit misspecification and insufficiently flexible size-duration
coupling before choosing another equation. The present evidence alone does not
identify which extra expert/breadth interaction, if any, is necessary. Do not
loosen the existing gate or add terms merely to erase inspected residuals.

A defensible current paper statement is:

> A one-parameter size-duration extension substantially improves prediction on
> the three inspected primary extrapolation folds, with gains surviving a
> same-optimizer M6 control, but introduces long-horizon regressions and does
> not yet capture the heldout E32 multilingual-pressure transition accurately.

These remain post-diagnosis development results on the same one-seed,
recipe-conditional dataset. Fresh independent confirmation is required before
stronger generality claims. The registered retained law and manuscript are not
automatically replaced by this experiment.

## Evidence and review entry points

- [Main report and frozen gate](../result_analysis/stage1_m6_size_duration_v3/reports/report.json)
- [Same-optimizer M6 comparison](../result_analysis/stage1_m6_size_duration_v3/null_control/report.json)
- [Largest-model horizon figure](../result_analysis/stage1_m6_size_duration_v3/reports/largest_horizon.png)
- [Matched size contrasts](../result_analysis/stage1_m6_size_duration_v3/reports/matched_sizes.csv)
- [E32 matched-exposure pressure rows](../result_analysis/stage1_m6_size_duration_v3/reports/e32_pressure.csv)
- [Complete prediction table](../result_analysis/stage1_m6_size_duration_v3/reports/predictions.parquet)
- [Slurm accounting, including numerical overhead](../result_analysis/stage1_m6_size_duration_v3/accounting.json)

Main report seal: `2598430d89c697eea1ff887d40079a6695982c4bc3261bc9fb28099c060ffe8a`.
Control report seal: `0a02a731a9d9c624f6c4769a41a62afa38cc7212f0fd4d0f7701c9ca2e77a603`.
Final fitting source: `06c86ad`; null-control source: `c837f17`.
Final jobs: pilot `2871086`, grid `2871090`, null control `2871165`, audits `2871166`.
