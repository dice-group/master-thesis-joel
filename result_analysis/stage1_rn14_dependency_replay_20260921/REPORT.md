# RN14-stored-reuse: paper dependency replay

Historical decision record: the selected/exploratory designations below refer
to 21 September 2026. The maintained manuscript subsequently adopted
RN14-stored-reuse as its final loss predictor. Numerical results are unchanged;
the [README](README.md) distinguishes current use from this development history.

2026-09-21. Fixed saved coefficients; no training, neural evaluation, law
refitting, coefficient selection, or manuscript changes.

## Decision

Retain **RN14-stored-reuse as the exploratory prediction lead** and
**RN13-psi-tied as the inner-selected procedure**. The replay supports adding
the new predictor to the comparison, but not transferring the existing
allocation or composition claims to it.

RN14-stored-reuse improves overall loss prediction and composition-study
absolute-loss prediction. It is weaker on the mixture contrast and the broader
allocation check. The empirical findings in Results 1 and 3 remain intact.

## Inputs are available

The sibling checkout's `docs/stage1_best_law_handover.md` is a sufficient
entry point for the new law. The existing paper evidence package supplies
the historical estimators, observations, and comparison fits. One additional
input was needed for composition: the **side release's unique-token inventory**.
It was recovered from its original, hash-verified unigram-count receipts.
The inventory is not the physical repeated corpus size and is not copied
from the historical main grid. No further input is needed from the user.

The [dependency table](README.md#claim-dependencies) separates measured
findings from fitted-law claims. The [protocol](PROTOCOL.md) fixes the scoring
populations and estimators before this replay.

## Composition prediction

Seven shared targets, E1/E16/E32, three seeds, 16B tokens. Each seed score
averages the three retained coefficient-split scores; fits and seeds receive
equal weight. The replay also retains every earlier horizon.

| Predictor | Mixture-contrast RMSE | Absolute-loss RMSE |
|---|---:|---:|
| Current full law, M6-ND | **0.012998** | 0.028983 |
| Current law without composition, M5-ND | 0.017076 | 0.028930 |
| RN14-stored-reuse, exploratory lead | 0.017079 | **0.026499** |
| RN13-psi-tied, inner-selected | 0.017082 | 0.027219 |
| RN14-no-ridge, active-reuse reference | 0.017082 | 0.027278 |
| Zero mixture-shift control | 0.016689 | — |

Stored reuse reduces absolute-loss RMSE by 8.6% relative to M6-ND, but its
mixture-contrast RMSE is 31.4% higher. Its contrast error is slightly worse
than predicting zero shift, and worse than M6-ND in every seed. Thus the
paper's **23.9% composition-contrast improvement remains evidence about
M6-ND versus M5-ND**, not RN14-stored-reuse. The new law has no explicit
family/script terms.

Source: `composition_primary.csv`, `composition_seed_metrics.csv`, and
`composition_fit_metrics.csv` in the output directory. Original M6-ND/M5-ND/M6
metrics reproduce to within 9.9e-17 nats. Unigram-coordinate changes are
applied before absolute scoring and cancel in the paired mixture contrast.

## Allocation decisions within observed support

The broader test retains all 16 K200-held-out configurations, 81 budgets,
three storage caps, and the original exposure mapping and observed references.

| Predictor | Common-50 primary max regret, 0.4B cap | Correct primary choices | Max regret over both cohorts and all three interpolation methods/caps |
|---|---:|---:|---:|
| M6-ND | **0.003871** | **71/81** | **0.007290** |
| M5-ND | 0.006708 | 64/81 | 0.009887 |
| RN14-stored-reuse | 0.011166 | 53/81 | 0.013255 |
| RN13-psi-tied | 0.007924 | 61/81 | 0.010890 |
| RN14-no-ridge | 0.007518 | 62/81 | 0.010563 |

All listed predictors have zero regret at the 0.7B and 2.2B caps in this
test. The weakness is the 0.4B allocation boundary. At the largest observed
RN14-stored-reuse regret, around 4.02e18 FLOPs, it still chooses A/E16 while
the observed common-50 reference prefers B/E4. It therefore **does not
inherit the paper's below-0.01-nat statement**. This tolerance is practical,
not a significance threshold.

The separate, narrower **common-12 eight-knot test remains 8/8 with zero
regret** for all three new laws. Both the original saved-endpoint interpolation
and direct fixed-coefficient evaluation give that result. It does not override
the common-50, denser-budget result.

Sources: `policy_metrics.csv`, `policy_decisions.csv`, `knots_metrics.csv`.
Historical policy metrics reproduce to within 3.3e-15. The raw observed
allocation reversal, crossover estimates, 18/50 preservation count, and
1.92x/2.32x preservation budgets are independent of this fitted-law replay.

## Continuous fitted allocation

The replay retains the original E32 coefficient split, native-language means,
active-size interval, stored-size interpolation, three caps, and FLOP range.
Only the predictor changes. All 36 curves and all 65 detected switches are
saved, including reversals at long extrapolated horizons.

At the 5.1B cap, the first E32-to-E16 switch is:

| Predictor | K1 FLOPs | K200 FLOPs | K200/K1 delay |
|---|---:|---:|---:|
| Current M6-ND | 4.512e19 | 1.218e20 | **2.70x** |
| RN14-stored-reuse | 4.503e19 | 6.297e19 | **1.40x** |
| RN13-psi-tied | 4.621e19 | 1.829e20 | 3.96x |
| RN14-no-ridge | 4.531e19 | 1.883e20 | 4.16x |

The qualitative K1-to-K200 delay persists for stored reuse, but the paper's
2.70x fitted delay does not transfer to it. Both sides of its new switch fall
within the original interpolated token-horizon envelope; they still use
continuous-size predictions, not two observed trained configurations.
The old M6-ND K200 switch and the active-reuse RN K200 switches exceed that
envelope. Other far-extrapolated switches, including later returns to E32
under the active-reuse laws, remain in the output rather than being discarded.
K12 has no E32-to-E16 switch at this cap for RN13-psi-tied over 1e18--1e23
FLOPs. Hence a single universal delay multiplier is not supported.

Sources: `continuous_switches.csv`, `continuous_winners.csv`,
`continuous_candidates.parquet`, and `switch_delay_summary.csv`.
The historical analytic optimum reproduces to within 8.9e-16 nats.
Independent frozen-equation evaluation at 135 optimized points agrees to
within 1.4e-15; denser active-size checks agree within 4.5e-16.
Numerical agreement verifies implementation, not the extrapolated science.

## Interaction limitations retained

The recorded round-3 largest-size diagnostic gives pre-repeat E-by-K contrast
RMSE **0.072515** for stored reuse versus **0.070585** for active RN14.
Post-pass size-change RMSE improves from **0.028371** to **0.016184**.
These are different targets: improved absolute or late-training size
prediction does not establish calibrated multilingual interaction prediction.

Neither this replay nor the older comparisons supplies new independent
training runs. The larger-model outcome was already known during refinement.
No new significance, seed-uncertainty, causal-mechanism, or prospective-test
claim follows from these calculations.

## Artifacts

All numerical outputs and source bindings are under
[`outputs/stage1_rn14_dependency_replay_20260921`](../../outputs/stage1_rn14_dependency_replay_20260921/).
`receipt_core.json` and `receipt_continuous.json` record source hashes,
prediction and historical-score checks, and manuscript preservation.
`independent_final_checks.json` contains the additional numerical audit.
`manuscript_before.json` binds all 20 original paper source/figure files;
all remain byte-identical.

The replay command and its scope are in [README.md](README.md#reproduction).
