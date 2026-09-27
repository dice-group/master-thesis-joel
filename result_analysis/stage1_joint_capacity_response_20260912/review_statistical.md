# Statistical review of the joint capacity response

This is an independent review of `stage1_multilingual_pressure/derive.py`, the matched-point export and exposure-progression analysis, plus a fresh replay from the manifest-verified primary tables. No manuscript or existing analysis files were changed.

## Main assessment

Result 1 should jointly describe active size, expert expansion and the response to expanding the multilingual mixture. “Attenuation” is one positive-gap regime of the result, not an adequate name for the full phenomenon. A negative coverage gap is meaningful: the broader mixture has lower loss at matched target exposure. The raw-NLL and unigram-adjusted contrasts agree because the language-specific unigram baseline cancels.

Do not collapse three different findings:

1. Larger active models or more experts lower absolute loss.
2. They make the **coverage response** more favorable, beyond their general loss improvement.
3. Their joint benefit is additive, complementary or diminishing. This requires an additional interaction contrast; it does not follow from 1 and 2.

## Estimands that answer the question

For target language `t`, exposure `d`, size `N`, and expert count `E`, define

`gap(N,E) = L(t,N,E,K_high,d) - L(t,N,E,K_low,d)`.

Positive is a loss penalty; negative is a benefit associated with the broader mixture. Then report:

- Expert effect on the coverage response: `R_E(N) = gap(N,1) - gap(N,32)`.
- Active-size effect on the coverage response: `R_N(E) = gap(A,E) - gap(D,E)`.
- Joint interaction: `T = R_E(D) - R_E(A) = R_N(32) - R_N(1)`.

Positive `R` is favorable even when both gaps are negative. Negative `T` means that the additional coverage relief from one capacity axis is smaller after increasing the other. Call this diminishing additional relief, with descriptive evidence of partial substitution; it does not identify a routing mechanism or a general architectural law.

Keep absolute gains `L(E1)-L(E32)` and `L(A)-L(D)` available alongside these contrasts. Otherwise a nearly zero expert–coverage contrast can incorrectly suggest that experts no longer help loss.

## Required matching and weighting

For each incumbent language and coverage transition, intersect observed `D_t` support over all four sizes, all four expert settings and both coverage levels. Interpolate only inside that common window, linearly in log exposure. Use the same window and language weights for every entry of the resulting `N × E` comparison. Average language-specific log-exposure integrals equally, rather than weighting by checkpoint density.

The full common windows exist for all 12 languages in K12→50 and K12→200, and all 50 languages in K50→200. Their exposure ratios are approximately 8.211, 4.693 and 9.145, respectively. However, there is **no single absolute exposure interval shared by all languages** for K12→200 or K50→200. A curve averaging normalized progress through individual windows must therefore be labeled relative supported exposure, not a common `D_t` axis.

The all-size window is limited by the smallest model’s horizon. Preserve a separate within-size exposure view for later supported checkpoints of the larger models. Those longer curves are useful, but cannot be pooled as though all sizes had matching late exposure.

For comparison across nested transitions, add a common-12 cohort using the intersection over K12/K50/K200 together. At identical language, size, experts and exposure, verify the closure identity `gap(12→200) = gap(12→50) + gap(50→200)`. Retain all 50 incumbents for the broader K50→200 descriptive analysis, but do not compare its magnitude with common-12 results as a pure change in language count. K1 transitions are English-only.

## Independent numerical checks

I evaluated 101 log-spaced points per language-specific common window and integrated by the trapezoid rule. Numbers below describe the primary seed and this explicitly matched estimator; they do not replace the original checkpoint-weighted 83% estimate.

| Transition | Expert relief at A | At B | At C | At D | Three-way contrast, D minus A |
|---|---:|---:|---:|---:|---:|
| K12→50 | .03478 | .04201 | .03039 | .00429 | −.03048 |
| K12→200 | .08609 | .09412 | .06962 | .03244 | −.05365 |
| K50→200 | .04261 | .04448 | .04325 | .03660 | −.00600 |

All values are nats. The E1→E32 coverage relief is smaller at D than A, but is not strictly monotonic through A/B/C/D. The three-way contrast is negative for all 12 languages in both K12-based transitions, versus 30/50 languages for K50→200. Thus the diminishing-return interpretation is strongest for the K12-based expansions and heterogeneous for K50→200.

Replacing linear interpolation with PCHIP gives three-way means −.03021, −.05327 and −.00585, with the same corresponding language counts. This supports interpolation robustness of this particular descriptive interaction; it does not supply seed uncertainty.

A separate simple average over the 101 grid positions illustrates the sign changes for K12→200:

| Active size | Dense gap | E32 gap |
|---|---:|---:|
| A: 92.8M | .14111 | .05500 |
| B: 190.3M | .09991 | .00578 |
| C: 349.2M | .04706 | −.02255 |
| D: 589.8M | −.00516 | −.03759 |

These grid means differ slightly from the integral estimator above and are illustrative, not proposed headline estimates. The important result is that active scale and expert expansion both move the response toward zero and then into negative gaps. Experts remain useful after the gap becomes negative: for K200 on this common-12 support, the absolute E1→E32 loss gains are approximately .257/.240/.189/.158 nats for A/B/C/D.

## Code and statistical cautions

- `matched_pressure` correctly matches language, size, expert count and exposure; uses no fitted scaling law; excludes extrapolation; checks equality of raw and adjusted contrasts.
- The earlier progression analysis correctly holds language/size strata fixed within each early/late comparison. Its exposure normalization is **separate for each size**, so it should not be used to estimate active-size interactions without the new common-window matching.
- The original 83% statistic averages all matched endpoints within size, then sizes equally. It remains a legitimate summary of that estimator, but combines different exposure supports. It is neither a universal percentage over training nor a controlled common-exposure comparison across sizes.
- Percentage attenuation is unstable or misleading when the dense gap is small or negative. Use absolute nats for the joint analysis.
- Interpolated points are numerical integration samples, not extra measurements. Checkpoints and languages share training trajectories. Do not turn their counts into independent replication or standard-error sample sizes.
- Show heterogeneity across languages separately from seed uncertainty. A language bootstrap would characterize the chosen-language aggregate, not full training variation or uncertainty over arbitrary language sets. The existing three seeds concern the targeted 190M subset.
- Increasing `E` expands stored capacity under the fixed active-size architecture; increasing `N_act` also changes stored/shared capacity. These are architecture-scale comparisons, not separate causal interventions on active and inactive parameter counts.
- Matched target exposure does not match total tokens or logical/hardware compute. Result 1 can establish a response pattern; relative efficiency belongs in the separately budget-matched allocation result.

## Recommended conclusion

“Both active model size and expert expansion make broader multilingual training more favorable at matched target-language exposure. Depending on size and exposure, they reduce a positive coverage penalty or strengthen an existing benefit. The additional coverage relief from expert expansion is generally smaller at the largest active size, especially for expansions from K12, while experts continue to improve absolute loss. These effects vary over exposure and across the studied nested mixtures.”

This is more comprehensive and more directly supported than either “experts attenuate the penalty by 83% everywhere” or “active and expert capacity act synergistically.”

## Final audit of the completed joint analysis

Audited `analyze.py` with SHA-256 `7ff534ac8c39409791a5bc6816bff3596b20f85fd4407b94165c17d26b03f3b4` and its output tables. I found no error in the contrast signs, per-language common-window matching, language weighting, or exact log-exposure integrals. The independent `scipy.integrate.quad` replay of 30 randomly selected language/window/configuration means per interpolation method agreed with saved outputs within `1.8e-15` for linear-log, PCHIP-log and linear-token interpolation. The analytical linear-token integral correctly integrates loss with respect to log exposure, rather than changing the averaging measure. Use the script’s exact-integral output tables for reported values in preference to the approximate illustrative calculations above.

The common-12/all-K analysis has zero closure error. Adjacent-size analyses correctly use their own wider common windows and should remain distinct from the all-four-size estimator. Unsupported K1→200/all-four-size comparisons are omitted; the explicitly labeled B/C/D alternative is appropriate. A single common exposure point has zero integration width and is correctly excluded from this estimator rather than treated as a curve.

**Exposure claims require one refinement.** The mean signed coverage response rises from early to late in all 48 size/expert/transition cells for the three multilingual transitions, but only 46/48 rise monotonically across all five sampled stages. The two exceptions are K50→200 at A/E32 and B/E1. Therefore say “rises from early to late on average within each setting,” not “always increases with exposure.” These cells are descriptive comparisons, not independent replications.

The E1→E32 improvement in coverage response does **not** invariably shrink with exposure. It increases early→late in four of the twelve size/transition means: K12→200 at A and D, K12→50 at D, and K50→200 at A. In particular, K50→200 changes its three-way contrast from `+.01057` early to `−.02480` late. Larger active size therefore increases additional expert relief early in that transition but decreases it late. This is a useful qualification to the exposure-integrated diminishing-return result, not a contradiction or fitting error.

Final reviewer judgment: the completed analysis is appropriate for a descriptive, matched-exposure Result 1. Present **jointly changing coverage responses**, with positive-gap attenuation and negative-gap benefit as two regimes. State that diminishing additional expert relief is clearest in the integrated K12-based comparisons; avoid universal claims about complementarity/substitution, monotonicity, or the direction of change over exposure.
