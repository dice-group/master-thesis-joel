# Independent scientific review: Result 1 as a joint capacity response

The broader interpretation is scientifically better than treating every comparison as attenuation. Result 1 should establish how **active size and expert expansion change the signed response to broader training**, at matched target-language exposure. The existing 83% estimate remains one useful summary of K12→200; it is not a law that applies at every size or exposure.

## What the inspected data already establish

- The response can be negative. In the existing all-checkpoint, equal-size summaries, K12→50 changes from +0.02329 nats at E1 to −0.00321 at E32; K50→200 changes from +0.03589 to −0.00462. Calling the E32 values “smaller penalties” misses that the broader mixture now has lower mean loss. K12→200 remains positive on this estimator (+0.07955 to +0.01354).
- E32 has a lower signed response than E1 in 226/252, 199/204, and 1,040/1,050 matched observations for K12→50, K12→200, and K50→200, respectively. These are descriptive nested observations, not independent trials. Strict ordering over E1/E4/E16/E32 occurs in only 68/252, 146/204, and 459/1,050, so “every increase in E helps” is too strong.
- Size changes the picture substantially. In the existing early-exposure K12→200 summaries, the response is +0.1006/+0.0221 for A/E1 and A/E32, compared with −0.0568/−0.0888 for D/E1 and D/E32. These illustrate why active size belongs in the interpretation. The support must be explicitly aligned before using cross-size estimates as the primary comparison; the existing late summaries have different maximum exposures by size.
- The existing within-stratum progression analysis finds both E1 and E32 responses increase on average from early to late exposure. The E32 response remains lower, but its absolute advantage narrows on average in all transitions. Some individual sizes show the opposite change. Exposure therefore changes the magnitude and sometimes the sign; neither constant attenuation nor a universal decreasing expert advantage is supported.
- The sealed geometry records exactly the same declared N_act at all four E settings within each size. Increasing E increases stored parameters. Increasing N_act also changes shared/active architecture and total stored parameters, so this is a comparison of two capacity expansion directions, not isolated interventions on active and inactive parameter counts.

Sources: `result_analysis/stage1_coverage_dt_projection_20260912/{matched_points.csv,attenuation_transition_summary.csv,attenuation_progression_by_size.csv,analyze_attenuation.py}` and manifest-verified `load_primary` in `result_analysis/stage1_multilingual_pressure/derive.py`.

### Independent exact common-support check

I additionally pivoted `matched_points.csv` on `(reference_K,target_K,language,D_t)`, with columns `(ladder,E)`, retained only complete 16-configuration rows, averaged exposures within each language, then languages equally. This keeps **exactly the same observed target-language exposures across all active sizes and expert counts**, with only the existing reference-trajectory interpolation. It yields 48 language/exposure cells for K12→50, 36 for K12→200 and 200 for K50→200. These remain 12, 12 and 50 languages, respectively; they are not independent replications.

| Transition | A/E1 response | A/E32 response | D/E1 response | D/E32 response | Expert-response benefit A | Expert-response benefit D | D-minus-A expert-response benefit |
|---|---:|---:|---:|---:|---:|---:|---:|
| K12→50 | .05552 | .02037 | −.02210 | −.02647 | .03514 | .00437 | −.03077 |
| K12→200 | .14030 | .05298 | −.00673 | −.03943 | .08732 | .03270 | −.05462 |
| K50→200 | .06469 | .02109 | −.00553 | −.04261 | .04360 | .03708 | −.00652 |

A is 92.8M active parameters; D is 589.8M. All entries are nats. Both capacity expansion directions make the mean coverage response more favorable. Active expansion can turn a positive response into a negative one, after which expert expansion can further strengthen the benefit. The expert effect on the response is smaller at D than A in these aggregate comparisons: this supports **partial substitution for the coverage response**, not positive synergy. It does not imply experts cease improving absolute loss at larger active size.

Intermediate E settings are not universally monotonic. For K12→50 at A the mean response is .01186 for E16 versus .02037 for E32; at D dense has −.02210 versus −.00894 for E4. For K50→200 at B, E16 has −.01911 versus +.00187 for E32. The full factorial analysis should preserve these deviations.

This is an independent support sensitivity, not a replacement definition of the 83% result. The original number includes later endpoints that are available only at larger active sizes. Once common support is imposed, its weighting and target quantity change. Do not attach the old 83% label to a new joint-support plot without recomputing and clearly defining its estimator.

## The estimands needed for a defensible joint conclusion

For a fixed language, exposure, active size and expert setting, define the **coverage response**

Δ_K(N,E,D_t) = L(N,E,K_high,D_t) − L(N,E,K_low,D_t).

Positive values are an expansion penalty; negative values are an expansion benefit. This contrast is identical in raw and unigram-adjusted loss because the fixed language baseline cancels.

Keep three questions separate:

1. **Absolute capacity benefit at a particular K:** G_E(K,N,D_t) = L(N,E_low,K,D_t) − L(N,E_high,K,D_t), with an analogous G_N for active size. This establishes that a configuration has lower loss, but alone does not establish an interaction with coverage.
2. **Changed response to coverage:** R_E(N,D_t) = Δ_K(N,E_low,D_t) − Δ_K(N,E_high,D_t). Positive R_E means expert expansion makes the broader mixture relatively more favorable. Algebraically, R_E = G_E(K_high) − G_E(K_low): the expert benefit is larger in the broader mixture. Define R_N similarly. These measures remain interpretable when either response crosses zero.
3. **How the two capacity directions interact:** H = R_E(N_high,D_t) − R_E(N_low,D_t). Positive H means expert expansion has a larger effect on the coverage response at larger active size; negative H means its effect is smaller. A negative value suggests partial substitution for this response, not that experts stop helping absolute loss. Do not infer “synergy” from both capacities improving loss.

The old percentage 1−Δ_K(E32)/Δ_K(E1) becomes unstable near a zero dense response and misleading when its denominator is negative. Use nats for the joint analysis. Preserve 83% only with its exact K12→200 weighting and support definition.

## Smallest sufficient analysis

1. Use the measured trajectories and interpolation in log D_t only within observed support. For each language and K transition, intersect support across all N×E configurations being compared. Choose exposure locations using support alone. Interpolate both K trajectories to the same locations so N/E contrasts are exactly matched.
2. Report the complete 4×4 N×E signed-response matrix for each multilingual transition, at early/middle/late points of this common support. Keep the same languages and weights at every compared point. If exposure windows are language specific, call the resulting axis “position within each language's common exposure range,” not one common absolute D_t.
3. Report R_E, R_N and H alongside absolute G_E and G_N. Include adjacent E and N contrasts so extrema do not hide non-monotonic intermediate settings. A compact main figure can show the signed responses; detailed interaction matrices can stay in the analysis/appendix.
4. Keep natural incumbent populations (12/12/50 languages) for within-transition claims, but use common-12 languages and common support as a cross-transition sensitivity. Otherwise transition magnitude also changes language population and exposure support. K1 is English-only and has much narrower support; it should remain a separate check.
5. Test sensitivity to target-endpoint anchoring and reasonable interpolation, and report language heterogeneity. Retain the targeted three-seed result as training-seed robustness for its actual subset. Neither language/checkpoint counts nor smooth bands provide full-grid seed uncertainty.

This analysis needs no new scaling-law fit or training campaign to answer the user's immediate question.

## Suggested Result 1 presentation and interpretation

Suggested subsection title: **Active and expert capacity shape the response to broader multilingual training.**

Suggested prose, conditional on the new common-support checks:

> At matched target-language exposure, expanding the training mixture can either raise or lower validation loss. Larger active models and expert expansion generally make broader training more favorable in the studied mixtures. Expert expansion can therefore reduce a positive expansion penalty or strengthen an existing benefit. Its additional effect depends on active size and training exposure.

After this statement, show the joint N×E evidence and exposure changes, then give the 83% primary-grid estimate and three-seed result as a concrete, replicated case. Only add a statement about diminishing returns or reinforcement if the matched H contrasts support it across the stated settings.

Avoid “both more active and more non-active parameters independently help”: expert expansion increases conditional stored capacity, and active expansion changes several architecture properties. Avoid “negative gaps prove transfer,” because matching self-exposure does not equalize total donor exposure, compute or mixture composition. Also avoid comparing the efficiency of the two capacity directions here; equal-exposure loss responses are not fixed-compute or fixed-storage allocation comparisons.

## Reviewer judgment

This reframing strengthens the empirical contribution rather than weakens it. It explains sign changes and uses the whole factorial design without forcing every curve into an attenuation story. The essential remaining requirement is exact common support: a pooled curve or summaries evaluated at different late exposures can make an apparent active-size interaction reflect differing exposure instead. Once matched, describe heterogeneous effects directly instead of demanding a single universal sign for every E/N increment.

## Final audit of the completed common-window analysis

Checked `response_summary.csv`, `expert_contrast_summary.csv`, `active_contrast_summary.csv` and `three_way_summary.csv` against `analyze.py`, selecting `linear_log`, `log_mean`, and the three native multilingual transitions. The shared-window, equal-language log-integral estimator resolves the principal support concern and agrees closely with my independent observed-anchor check above.

**Supported joint result.** For K12→200, A/E1 and A/E32 responses are +.14116 and +.05507 nats; D/E1 and D/E32 are −.00504 and −.03747. The E1→32 response improvement falls from .08609 at A to .03244 at D. The corresponding A→D improvement is .14620 at E1 and .09254 at E32. The difference of these contrasts is −.05365, in the same direction for all 12 language means. K12→50 and K50→200 aggregate triple contrasts are also negative (−.03049, −.00600), although the last direction holds for only 30/50 language means. These support partial substitution in the measured coverage response, not a universal monotonic dependence on N or a claim about parameter efficiency.

**Experts still help when the response does not improve.** Every adjacent E and N comparison lowers target-mixture loss for every included language under this log-mean estimator. Several adjacent changes nevertheless worsen the coverage response. For example, B/E16→32 at K50→200 improves K200 loss by .03770 nats while worsening the response by .02167; the K50 improvement is simply larger. At K12→50, A→B with E16 and C→D with E32 similarly improve absolute loss but slightly worsen the expansion response. This distinction directly answers the user's concern and belongs in Result 1.

**Exposure correction.** Across all 48 transition×N×E means, the signed response rises from early to late common-window exposure while both reference- and target-mixture losses decrease. E1→32 absolute loss gains in the broader mixture increase in all 12 transition×N conditions. Its extra benefit for the coverage response can either increase or decrease: K12→200 increases at A and D, and K12→50 increases at D. Do not state that expert usefulness or expert relief universally declines with D_t. Earlier size-specific full-horizon estimates answer a different question and cannot substitute for these matched-window trends.

**Language heterogeneity matters.** K50→200 at D/E1 has a negative mean response, but only 15/50 language means are negative; D/E32 has 48/50. A negative population mean is not equivalent to a majority of languages benefiting.

Most useful short Result 1 wording:

> Active size and expert capacity jointly shape the response to broader multilingual training. At matched target-language exposure, both can reduce an expansion penalty or strengthen an existing benefit. Experts continue to lower loss even where their additional effect on this response is small. Across the studied mixtures, the response also changes with exposure, and intermediate capacity increases are not uniformly monotonic.

For maximum precision, follow this with one sentence distinguishing the absolute loss gain from the coverage-response contrast, then show the N×E matrices and exposure slices. The data support making the signed joint response the main message; “83% attenuation” remains a concrete summary of the original K12→200 estimator.
