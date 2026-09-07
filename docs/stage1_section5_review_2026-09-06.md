# Section 5 review and visualization options

Reviewed 2026-09-06. This is an assessment and a set of review prototypes, not a manuscript revision. Sections 1–4 and all manuscript sources are unchanged. No training or scaling-law fitting was performed. The protection prototype replays the existing learning-curve smoother at its frozen penalty.

**Recommendation.** Keep the three scientific findings and their order: expert expansion changes multilingual pressure; a joint model predicts the resulting scaling behavior; coverage and the protected population change allocation decisions. Section 5 has appropriate main findings, but its present emphasis undersells the multilingual predictive contribution and makes the reader work too hard to understand the decisions. The highest-return change is to connect measured behavior, model prediction, and allocation visibly. Replacing selected panels and condensing audit prose is preferable to adding every analysis below.

The central statement can be:

> Broadening the tested multilingual mixtures changes the value of expert capacity. A joint scaling model helps predict that change and select low-regret allocations, while the compute required to preserve quality depends on which languages must be protected.

This keeps the scaling law a main contribution. It also gives it a concrete scientific job beyond improving a fit leaderboard.

**Evidence and inspection scope.** We inspected the current Section 5 source, rendered manuscript pages 6–9, all three main figures, retained policy/seed/LR/physical/downstream analyses, and actual figures from ten scaling papers: Kaplan, Chinchilla, Joint MoE, Fine-Grained MoE, Parameters vs FLOPs, Towards Greater Leverage, ATLAS, He et al., Fernandes et al., and ShapleyLaw. Current primary-source searches also checked adjacent multilingual-mixture work. This is a targeted audit of the closest and most useful work, not a claim to exhaust all scaling-law literature.

Reproducible review outputs, source hashes, curve tables, primary-paper renders, and three independent audit notes are in [the review directory](../outputs/reviews/stage1_section5_20260906/). The 37 frozen reviewer-revision artifact hashes and 17 breadth-review hashes were checked against their manifests. The manuscript source SHA-256 at review start was `4d156dc588b9e1895f0b6b8774550df320bded26ef72890a9c0d826ef5abb449`.

**Which results belong in the main paper?**

| Evidence | Placement and scientific role |
|---|---|
| 83% attenuation of the common-12, exposure-matched K200−K12 penalty | Keep as a headline measured finding; retain exact three-seed confirmation and continuous-duration evidence. |
| Joint prediction across largest-size, E32, and K200 holdouts | Keep as a main contribution. Lead with joint multilingual prediction, then explain duration, coverage, and composition ablations. |
| Coverage moves the active-versus-expert allocation crossover | Keep as a headline implication with its stored cap, common cohort, loss margins, and supported architectures. |
| Incumbent mean versus individual preservation | Keep prominent. This is an especially clear multilingual consequence, not merely an allocation caveat. |
| Held-out prediction of the allocation switch | Promote from the final paragraph to a central bridge between the law and allocation results. |
| Marginal returns to expert expansion | Strong candidate for a supporting main panel or a short bridge sentence. Keep its common-horizon sensitivity. |
| Detailed family/script composition gains | Keep as an ablation/refinement and appendix analysis; the extra terms need not be sold as a separate discovery. |
| Smoother comparisons, numerical starts, historical gates, full cap-variant inventory | Supporting appendix/ledger. Preserve relevant outcomes, but remove repeated campaign chronology from the results narrative. |
| LR, physical-resource, and downstream panels | Supporting evidence. The present side studies do not validate the exact allocation boundary or loss-preserving downstream utility. |

**Section 5.1: a strong result, with more explanation available.**

The current pressure figure already communicates the E×coverage interaction, training-duration behavior, and replication. Its main weakness is explanatory labeling: “Original estimator” describes project history, A/B/C/D require a lookup, and the 83% change is not marked on the plot. Use a scientific panel title, active sizes in the legend, and an explicit E1→E32 annotation. Retain the distinction between the checkpoint-weighted headline and the common-window curves. Observation/support markers may be added only where their aggregation matches the plotted estimand; the two estimands should not be overlaid as though identical.

The most useful extra explanation is what exposure matching controls. On the same matched-row support, the fixed-total-token K200−K12 penalty falls from 0.28239 to 0.25610 nats, while the matched-exposure penalty falls from 0.07955 to 0.01354. These correspond to about 9.3% and 83.0% attenuation, respectively. Matching target exposure uses approximately 3.409× as many total tokens in K200 as in its K12 reference. This does not contradict the main result: it distinguishes residual multilingual pressure at matched target exposure from the full cost of broadening coverage at a fixed total budget. The reference-curve decomposition is algebraic, not a causal decomposition into interference and dilution.

The retained data also show why later expert increments matter more in broader mixtures. Using the same five total-token horizons for every active size (approximately 0.5, 1, 2, 4, and 8B), the E16→E32 loss gain is 0.019075 nats at K12 and 0.028414 at K200: 49.0% larger. Equal-ladder aggregation over every available horizon gives 0.018034 and 0.031396, or 74.1% larger. These are different averaging targets, not an uncertainty interval. K50 slightly exceeds K200 on the common-horizon estimate, and not every individual ladder has diminishing returns. Therefore the supported message is that later expert expansion retains more value under broad coverage than under K12, rather than a universal monotone dependence on K or an identified optimal E.

The first two expert intervals, E1→E4 and E4→E16, each span two doublings; E16→E32 spans one. Normalize accordingly. These marginal-return comparisons fix total training tokens within each contrast; they do not additionally equalize target exposure across mixtures.

See [pressure and expert-return prototype](../outputs/reviews/stage1_section5_20260906/pressure_and_expert_returns.pdf). It is an explanatory option, not a recommendation to replace the existing seed and continuous-pressure panels wholesale.

**Section 5.2: change the emphasis more than the evidence.**

The present title, “Duration coupling improves structured prediction,” is narrower than the joint law introduced in Section 4. A better working title is **“Joint multilingual modeling improves held-out prediction.”** Development-conditioned structured validation can be specified once, as already done in Section 4; normal empirical model construction need not become a repeated apology. The concrete remaining late-training errors must still be reported.

The ablations support a more informative account than “most improvement comes from generic duration coupling”:

| Predictor | Mean RMSE | K200/common-50 RMSE |
|---|---:|---:|
| Harmonized JointMoE | 0.050294 | 0.060004 |
| JointMoE + duration coupling | 0.044209 | 0.063702 |
| Coupled coverage model | 0.036962 | 0.045066 |
| Coupled composition model | 0.036309 | 0.043550 |

Generic coupling almost accounts for the largest-size improvement and is slightly better there (0.035118 versus 0.035157), but worsens the K200 score by 6.2%. Adding coverage to that coupled baseline reduces K200 RMSE by 29.3%; composition adds a further 3.4% K200 reduction and 1.8% mean reduction. The full model improves mean error by 17.9% and K200 error by 31.6% relative to generic coupling. These sequential ablations are conditional comparisons, not an order-independent attribution of each term's causal contribution.

Keep the 26.8% improvement over the separable composition model, but put it beside comparisons that directly answer the joint scientific question. A compact main comparison table can separate harmonized controls, ablations, and native literature refits. “All eleven completed cap variants” belongs in a sensitivity note, not as eleven independent conceptual baselines. Before a future manuscript update, reconcile the frozen v8 comparison with the newer v10 campaign: 42/53 variants are now certified, including all 12 nonnegative full-ATLAS variants and He; 11 signed variants remain unresolved. Do not change headline numbers or completeness wording from different versions independently. Native ATLAS refits also differ in nonlinear pooling, so the harmonized coupled controls remain important for interpreting the equation.

Visually, current Figure 2 gives its first panel to an observed size benefit that the full law undershoots early and overshoots late; its second shows nearly overlapping multilingual variants and late errors; only the third clearly displays the coverage advantage. The figure is scientifically useful but functions primarily as an adequacy diagnostic. It never shows an actual held-out loss curve with its predictions.

The [held-out curve prototype](../outputs/reviews/stage1_section5_20260906/heldout_curve_slices.pdf) shows all four active sizes at E32 in the K200 fold, always using the same 50 languages. Observed points and predicted curves look close; residual strips reveal meaningful differences. This is exactly why a large pooled parity plot or a large R-squared is inadequate: language offsets, duration trends, and averaging can hide the errors of interest. The displayed residuals are signed common-language means, not language-wise RMSE. The existing fold RMSE table and late-tail diagnostics remain necessary. This full eight-panel prototype is useful as a review/appendix view; a main-text version should be smaller and include the known late-tail case rather than select only favorable slices.

The strongest missing bridge is already computed. At the 0.4B stored cap, K200/common12, using the same log-linear observed reference throughout:

| Model/reference | A/E16→B/E4 switch, EFLOPs | Maximum additional observed loss |
|---|---:|---:|
| Observed reference | 2.94248 | — |
| JointMoE, with or without coupling | No switch over 1.77–4.45 | 0.01587 nats |
| Coupled coverage | (3.29992, 3.33822] | 0.00439 nats |
| Coupled composition | (3.04384, 3.07917] | 0.00130 nats |

The model switch intervals are brackets on the retained decision grid, not continuous fitted roots. This result makes the multilingual terms' practical value visible: they recover a measured architectural transition missed by the generic baseline. Composition improves timing, while both multilingual variants meet the 0.01-nat decision tolerance. The [existing prediction-to-decision prototype](../outputs/reviews/stage1_paper_structure_20260906/predictive_contribution.pdf) displays these results. Do not compare its log-linear 2.94-EFLOP reference silently with the main figure's smoothed 2.75-EFLOP reference.

For a revised main Figure 2, prioritize one direct held-out adequacy view and this predicted-versus-measured choice, with a visible late-tail inset or accompanying diagnostic panel. Fold-wise scores can remain in the table. The current complete horizon figure can move to the appendix. The current “Can the law choose well?” paragraph naturally belongs at the end of 5.2 or at the 5.2→5.3 transition.

**Section 5.3: keep the findings and make their units actionable.**

The loss-difference crossover plot is already well chosen. Label the negative region with “92.8M active / E16” and the positive region with “190.3M active / E4,” mark the crossing locations, and show a ±0.005-nat near-tie band. This communicates both the choice and its loss margin; a table showing only points far from the boundary is less helpful for understanding boundary sensitivity. A shaded tolerance is not a confidence interval.

The generic fact that more compute can favor less sparsity at fixed stored size is established by [Abnar et al., Figure 4](https://proceedings.mlr.press/v267/abnar25a.html). Our contribution is that coverage moves that transition. Keep the K12/K50/K200 comparison and the fixed stored cap central, rather than presenting the E16→E4 switch alone as new. Likewise, stable E32 winners at larger caps do not locate an interior optimum beyond the largest expert count tested.

The current expansion plot varies the baseline budget; the headline text then selects 2 EFLOPs without marking it. Either mark that operating point and the relevant multiplier intersections directly, or replace this main panel with **fraction of incumbents protected versus added compute at the fixed 2-EFLOP reference**. The reference-budget sweep remains valuable in the appendix.

The [allocation and protection prototype](../outputs/reviews/stage1_section5_20260906/allocation_and_protection.pdf) demonstrates the latter. It replays the published B/E32 curves, K50→K200, fixed reference and 50-language cohort. It exactly reproduces the released mean/all operating-point losses within 1e-10 nats. The same-recipe mean is preserved at 1.917102× compute and all incumbents at 2.318727×. The second value is a feasible solution, not a certified minimum over every recipe. Shading spans smooth, log-linear, and PCHIP estimators, with each reference evaluated by the corresponding estimator; it is not training-seed uncertainty.

This plot also exposes the intermediate trade-off. On the displayed grid, protecting at least 90% of incumbents first occurs at approximately 2.16–2.20× compute across the three estimators (grid resolution 0.0015 in the multiplier). This is a descriptive fixed-recipe result; it should not be advertised as a new globally optimal allocation rule.

The individual-language snapshot remains informative. At mean preservation, 32/50 languages regress; the median change is +0.00751 nats and the worst is Thai at +0.04006. Croatian improves by −0.15089 nats, with other large gains offsetting many small regressions. Labeling both the large improvement and the binding regression explains how a preserved mean can coexist with most incumbents getting worse. Keep the full distribution visible if adding a positive-tail inset; do not hide the negative outlier or infer a causal family/resource mechanism from the language labels.

The main plot should continue to call the budget logical compute. A separate wording correction is warranted later in the Discussion: the reported 1.69× physical-cost statistic is a median of 100 matched readout-attributed E32/E1 productive-GPU-hour ratios, not an aggregate physical-total ratio. The unique-job total gives a slightly different ratio. Neither is a general conversion for the plotted allocation boundary.

**What the literature contributes to the presentation.**

| Source and inspected figures | Useful idea | What to avoid importing |
|---|---|---|
| [Kaplan et al.](https://arxiv.org/abs/2001.08361), simple scaling, learning-curve, and suboptimal-model figures | Make the measured relation and practical tolerance readable; directly annotate operating consequences. | Assuming a power law across untested architectures, or plotting negative adjusted losses on a log-loss axis. |
| [Chinchilla](https://arxiv.org/abs/2203.15556), Figures 2–4 and curvature appendix | Show observed points, an envelope or iso-compute slice, and the allocation it implies. Multiple analyses address the same question. | Smooth interior minima require support on both sides; our four sizes and E32 boundary do not justify a continuous architecture optimum. |
| [Joint MoE](https://proceedings.mlr.press/v267/ludziejewski25a.html), Figures 1–2, 4–5 | Put predicted allocation beside measured confirmation; label winning expert regimes. | Treating every smooth architecture curve as empirical support. |
| [Fine-Grained MoE](https://proceedings.mlr.press/v235/ludziejewski24a.html), Figures 5–7 | Distinguish observation markers and fitted curves; keep visual encodings stable across duration panels. | Transferring granularity conclusions to our fixed G=1 design or conflating GPU-hours and logical FLOPs. |
| [Parameters vs FLOPs](https://proceedings.mlr.press/v267/abnar25a.html), Figures 3–4, 6 | Show the allocation question directly with marked choices and held-out architecture validation. | Selling a compute-dependent sparsity switch as novel without the multilingual shift. |
| [Towards Greater Leverage](https://proceedings.iclr.cc/paper_files/paper/2026/file/32b640528f5b67975562210f00c131ed-Paper-Conference.pdf), Figures 1, 3–5 | Explain an equal-quality compute ratio graphically before reporting derived multipliers. | Copying its activation/granularity optimization or broad extrapolation. |
| [ATLAS](https://arxiv.org/html/2510.22037v1), Figures 1, 4–5 | Mark the token/model multiplier coordinates and the selected operating point. | Its 3D surfaces add little here; its uniform-sampling expansion exponent is not a matched comparison to our sampler or objective. |
| [He et al.](https://arxiv.org/abs/2410.12883v2), Figures 1 and 5 | Fixed-condition headings, axis slices, and distinct fitting/validation markers. | A pooled multilingual parity plot as the primary validation. |
| [Fernandes et al.](https://proceedings.mlr.press/v202/fernandes23a.html), Figures 2–3 and 7 | Compare predicted and empirical performance trade-offs, not only scalar fit error. | Interpreting our family/script factors as literal allocated parameters or transferring NMT mixture-weight results directly. |
| [ShapleyLaw](https://arxiv.org/html/2603.17945v2), Figures 3–4 | Show a controlled observation on which competing predictors make visibly different predictions. | Claiming our nested mixtures identify its fixed-target-share composition intervention, or copying its outlier exclusions. |

Most useful ideas are simple: fixed-condition labels, observed markers, visibly different predictions, marked crossings, and explicit protected populations. The current three figures are already more appropriate than a generic 3D scaling surface. The task is to improve what they explain, not make them resemble other papers.

**Position in the literature.**

Sparse-capacity benefits, multilingual transfer/interference, compute-dependent sparsity, and language-expansion advice each have precedents. The useful gap is the controlled intersection: how nested multilingual broadening changes the value of stored expert capacity at fixed active size and realized exposure, whether a joint model predicts that response, and what allocations preserve a stated incumbent objective. The expert-by-coverage measurement and its allocation consequences distinguish this work from a simple application of a dense multilingual law or a monolingual MoE law.

Avoid saying the interaction is mathematically impossible under all prior models: composing existing expert and coverage factors can already imply some interactions. The stronger claim is that this dependence was measured and quantified in this crossed setting, and that generic coupled predictors miss an observed decision within it. Likewise, [Revisiting Multilingual Data Mixtures](https://arxiv.org/abs/2510.25947) reports settings where broadening does not degrade performance. That is useful context for a regime-dependent pressure result, rather than a contradiction demanding a universal curse claim.

**Recommended next edit, in order.**

1. Rename and rewrite 5.2 around joint multilingual prediction. Organize its comparisons by scientific purpose; consolidate repeated numerical/development history.
2. Rebuild Figure 2 around direct held-out adequacy and the measured/predicted architecture switch, preserving visible late-tail evidence.
3. Improve Figure 3's decision labels and reference point. Prefer the protection-versus-compute view for explaining the protected-population objective; retain the distribution and budget sweep at appropriate sizes/locations.
4. Make Figure 1's headline and active-size labels explicit. Add the fixed-budget/exposure distinction and marginal expert-return explanation selectively, keeping seed and continuous-duration evidence.
5. Reconcile the literature campaign version and physical-cost estimator wording when Section 5/Discussion are next edited.

The current rendered manuscript reaches its conclusion on page 9. [ARR currently allows eight content pages](https://aclrollingreview.org/cfp), excluding the post-conclusion limitations/ethics sections and references. Earlier advice that two content pages were unused no longer matches this draft. Treat these changes as substitutions and consolidation, not additions to the present layout. Sections 1–4 remain sealed for this review; later global space decisions can be made separately.

These changes make the scientific contribution easier to assess. They do not turn the current model-development holdouts into untouched tests or supply cross-ladder seed uncertainty for allocation boundaries. Neither limitation requires hiding the strong measured results, and neither is repaired by more elaborate graphics.

**Reproduction.** Run from the repository root in the `bridge-train` environment:

```bash
PYTHONPATH=src:. python outputs/reviews/stage1_section5_20260906/plot_options.py
```

The script reads retained CSV/parquet inputs and the frozen smoothing strength, verifies the published preservation points, and writes PNG/PDF prototypes plus machine-readable supporting tables and a source manifest. Review notes from the parallel audits are [multilingual literature](../outputs/reviews/stage1_section5_20260906/multilingual_visual_audit.md), [MoE literature](../outputs/reviews/stage1_section5_20260906/moe_visual_audit.md), and [retained evidence](../outputs/reviews/stage1_section5_20260906/evidence_audit.md).


## Implementation, 2026-09-06–07

The approved Section 5 revision is implemented in
`external/research/master_thesis/stage1_paper_naacl2027_scaling_laws`.
Sections 1–4 are preserved byte-for-byte (prefix hash in the build audit).
Section 5.2 now presents joint prediction and recipe selection, with the
29.3% coverage-only and 31.6% full K200 improvements beyond generic coupling
beside the original 26.8% mean improvement over M6. The main three-result
structure and known late failures remain.

Figure 1 retains the exact original and bounded-seed estimators with clearer
size labels. Figure 2 combines held-out curves/residuals, the grid-bracketed
allocation choice, and the late size-benefit limitation. Figure 3 replaces
the reference-budget sweep with the proportion of incumbents protected as
compute increases; the complete sweep remains in the appendix. Thai and
Croatian label both extremes. All active-size E32 curves and common-horizon
expert returns are new appendix exports. The logical-compute/physical-cost
text now uses the correct median matched-readout GPU-hour estimator.

The newer v10 baseline snapshot is integrated consistently: 42 completed
variants, 11 unresolved, 12 deferred; 18,900 retained local fits and 795,438
predictions independently replay. Shared versus language-local nonlinear
pooling remains explicit. The archived v8 evidence is preserved separately.

The current PDF has eight complete main-content pages, with all main figures
and the conclusion inside the limit, and 32 pages total. All 60 generated
outputs and every PDF page reproduce exactly from a fresh extraction of the
202-file archive. The revised scripts introduce no law fitting or training.
The audit retains the 10 missing citations, four unresolved references, and
Section 3 equation overflow from the sealed draft, without adding new ones.

Use `SUBMISSION_READINESS.md` for the exact current PDF/archive hashes,
verification receipts, regeneration commands, and outstanding author work.
This canonical report supplies the handoff; no duplicate vault note was added.

## Practitioner terminology and transformed expert count, 2026-09-07

At the author's request, Sections 4–5 now describe the full law and its ablations
by their scientific differences. Main text, the primary validation table, and
main figure legends use Full law, No composition, Separable law, MoE + interaction,
and MoE baseline. Section 4 defines the size–data interaction and removes the
internal C6/T6 factor suffixes. Allocation text gives active/total parameters and
expert counts rather than A/B recipe codes or conditional-capacity shorthand.
Sections 1–3 remain byte-identical; a few occurrences of the older terminology
remain there for the eventual author-approved consistency pass. Appendix F
maps the reader-facing names to retained IDs. No fitted model or result changed.

The local JointMoE arXiv TeX source and
[official full text](https://arxiv.org/html/2502.05172v2) agree on Eq. 4: its
transformed expert count starts at E_start and saturates at E_max. The published
values are 2.0732 and 290.4521. This also changes small-count behavior; it should
not be dismissed because our maximum is only 32 (JointMoE also tests through 32).
At E={1,4,16,32}, the transformation yields {2.0732,5.0005,16.1386,29.7042}.
Normalized log positions are {0,0.33072,0.77084,1}, versus {0,0.4,0.8,1} for raw E.

The existing published-form JointMoE comparator already uses this map through
`stage1_fit.fit.transformed_experts` and `expert_log_coordinate`. Its worse
RMSE does not identify the better expert transformation: total versus target
exposure and per-language versus shared nonlinear coefficients also differ.
The adapted MoE baseline is now named explicitly instead of being presented
under an unqualified JointMoE label.

Recommended bounded next analysis, not yet executed: compare raw E with the
fixed published map in the full law, no-composition law, and MoE + interaction
control on all three existing folds. Normalize transformed log E to the same
E1/E32 endpoints, use it consistently in every expert-dependent amplitude and
exponent, and refit all shared/language coefficients. Keep exposures, memberships,
weights, regularization, bounds, and numerical checks matched. Report each fold,
late E32 tails, and decision regret. Fixing the map adds no free parameters;
freely fitting both saturation parameters is a separate identifiability question
on four expert settings. Actual E remains in architecture, LR, and compute
accounting. This ablation would be further internal model development, not
independent confirmation. No substitution of notation can retain the old fits.

The current review PDF and source audit are under
`build/terminology_revision_20260907/` in the paper directory. The previously
verified anonymous archive is retained as a separate wording snapshot.
