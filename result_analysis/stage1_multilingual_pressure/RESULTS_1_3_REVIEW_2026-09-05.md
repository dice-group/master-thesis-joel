# Results 1 and 3: the cost of multilingual breadth

Reviewed 2026-09-05 for `external/research/master_thesis/stage1_paper_naacl2027_scaling_laws`.
This is an analysis and presentation recommendation, not a manuscript revision.
Result 2 fitting, its baselines, and its selection rules remain the author's separate workstream.

**Implemented analysis:** the [current report](outputs/smooth_analysis/ANALYSIS.md)
and [seven-figure gallery](outputs/smooth_analysis/index.html) now provide the
full-trajectory reanalysis described below. Run `python -m
result_analysis.stage1_multilingual_pressure.smooth_analysis` with the repository
environment and `PYTHONPATH=src:.`. The main reader notebook now loads its
allocation, preservation, and held-out policy tables.

**Assessment.** There is a credible empirical paper here. Its most valuable question is:
*How do exposure, active capacity, and conditional capacity change the cost of expanding multilingual coverage?*
The strongest narrative connects a replicated phenomenon, a predictive model, and a concrete allocation consequence.
Main-conference acceptance cannot be assigned a defensible probability from local or simulated reviews.
My judgment is that clarifying these scientific questions and confirming one consequential prediction has higher value than adding more descriptive subgroups.

The starting point was the manuscript, evidence ledger, figure catalog, maintained pressure/allocation implementation, and the earlier [scientific review](../../../external/research/master_thesis/docs/stage1_naacl_astra_review_2026-09-05.md).
I independently reproduced its exposure decomposition and marginal expert gains from hash-checked source tables, then added observed iso-loss inversion, exhaustive discrete-cap decisions, interpolation sensitivities, and figure prototypes.
The 64 training trajectories, 400 readouts, and 26,300 trained-language rows are verified input inventories; language rows and readouts are not independent replications.

**The literature gap should be stated more narrowly.**

| Closest work | What it already establishes | The distinction to emphasize here |
| --- | --- | --- |
| [ATLAS](https://arxiv.org/abs/2510.22037) | Multilingual exposure/transfer modeling and capacity/data requirements when adding languages. | Test how those breadth costs depend on sparse expert configuration in a crossed decoder pretraining grid. Do not sell the addition of a scalar K term as the novelty. |
| [Joint MoE](https://arxiv.org/abs/2502.05172) | Joint active-size, data, and expert scaling, including allocations under compute and stored-capacity constraints. | Test whether multilingual breadth changes allocation preferences. A generic sparse-versus-dense win is already known. |
| [He et al.](https://aclanthology.org/2025.findings-acl.221/) | Multilingual scaling with model size, data size, and sampling ratios informed by language families. | Exact realized exposure and expert-by-breadth comparisons provide the additional experimental axes. |
| [Chang et al.](https://aclanthology.org/2024.emnlp-main.236/) | Benefits and costs of multilingual data depend on data regime and model capacity. | Show how expert configuration changes those empirical relative learning curves. A horizon-dependent sign change alone is not a new phenomenon. |
| [X-ELM](https://aclanthology.org/2024.emnlp-main.604/) and [Group then Scale](https://arxiv.org/abs/2506.12388) | Language-group experts already mitigate multilingual competition; X-ELM includes fixed-compute comparisons, and Group then Scale studies extension to 128 languages. | Explain the from-scratch factorial, target-exposure-accounted experiment. Group then Scale has a bibliography entry here but is not discussed in the inspected main text. |
| [Revisiting Multilingual Data Mixtures](https://arxiv.org/abs/2510.25947) | Reports no significant coverage curse at its tested 1.1B/3B scales with sufficiently supplied languages and selected mixtures. | Treat breadth penalties as regime dependent. This counterpoint makes exposure and scale essential to the question, rather than assuming a universal curse. |

This targeted literature check supports the proposed intersection; it does not certify an exhaustive first-ever claim. The more recent [comprehensive MoE scaling study](https://arxiv.org/abs/2509.23678) also belongs in the routed-scaling context if the paper presents that literature as comprehensive. [Multilingual Routing in MoE](https://arxiv.org/abs/2510.04694) includes inference-time router interventions, not only correlations; acknowledge that accurately while distinguishing its question from this pretraining experiment. New adaptation/routing work such as [Khandelwal et al.](https://arxiv.org/abs/2605.29714) is adjacent, rather than a replacement for the factorial evidence.

**Result 1: make the exposure distinction the central explanation.**

For an incumbent language, a fixed ladder and E, let B be a K200 total-token readout and b the K12 horizon with the same realized target exposure. Then:

```text
L200(B) - L12(B) = [L200(B) - L12(b)] + [L12(b) - L12(B)]
fixed-budget cost = matched-exposure residual + K12 exposure-curve component
```

This is an exact algebraic decomposition along the reference curve, not causal mediation into dilution and interference. The residual can include composition, transfer, repetition, and optimization history. It should not be renamed an isolated capacity or interference penalty.

Fresh results on exactly the original 816 matched rows (204 per E), with the same 12 languages and equal-ladder weighting:

| E | Fixed-total-token penalty | Matched-exposure residual | K12 exposure-curve component |
| ---: | ---: | ---: | ---: |
| 1 | 0.282391 | 0.079551 | 0.202840 |
| 4 | 0.290814 | 0.064790 | 0.226024 |
| 16 | 0.273023 | 0.032110 | 0.240913 |
| 32 | 0.256099 | 0.013537 | 0.242562 |

Units are nats per scored token. The 83.0% attenuation is valid for the matched residual; the fixed-budget attenuation is 9.3% and is not monotone across all E. Matching exposure pairs K200 with 3.40916–3.40931 times the total tokens/logical compute of its K12 comparator. The headline concerns incumbent languages, not average benefit to all 200 languages.

Suggested finding: **Expert expansion strongly attenuates the exposure-matched breadth residual, while fixed-budget incumbent-language costs remain substantial.** This is more informative than reporting the 83% number alone. The unigram offset cancels in these within-language contrasts; treating raw-NLL agreement as independent corroboration would be misleading.

Expose horizon dependence next. B/E32 goes from −0.04390 at the 2B K200 horizon to +0.05547 at 16B; D/E32 goes from −0.08882 at 2B to +0.01707 at 32B. This concerns relative curves; it does not mean absolute loss worsens with more training. A/B/C/D contribute different numbers of supported horizons. At the shared 2/4/8B horizons, the equal-ladder E32 residual is −0.001072 rather than +0.013537. Preserve the original estimator and show this standardized-support sensitivity before attributing average differences solely to size.

The current exact three-seed estimator remains the confirmation panel. These new decompositions and horizon views use the primary one-seed grid and have not been independently seed-replicated here. Do not automatically transfer the three-seed confirmation label to them.

**Marginal expert returns provide the bridge to Result 3.**

The correct denominator is `log2(E_high / E_low)`: the first two increments contain two doublings each; the final increment contains one.

| Coverage | E1→E4 gain/doubling | E4→E16 gain/doubling | E16→E32 gain/doubling |
| ---: | ---: | ---: | ---: |
| K12 | 0.043820 | 0.033839 | 0.018034 |
| K50 | 0.038456 | 0.035962 | 0.029289 |
| K200 | 0.041828 | 0.040724 | 0.031396 |

These use the same incumbent cohort and all paired total horizons, average within ladders, then equally over ladders. Average returns diminish, but the last expert doubling retains more value at K200. This supports a local statement about marginal returns, not a universal E16 optimum or saturation law.

**Result 3: distinguish a larger advantage from a changed decision.**

All eight existing pair-by-compute contrasts have positive K200-minus-K12 amplification. However, P3 is exactly P2+P4 at each compute slice, and the slices share training trajectories. Do not use 8/8 as a binomial trial count or as the main argument for independent corroboration. A tighter 2% stored-parameter mismatch retains P1 and P2, whose amplifications remain positive.

The most legible decision example is P2: A/E16 (375.9M stored, 92.8M active) versus B/E4 (381.4M stored, 190.3M active).

| Logical compute | A/E16 advantage at K12 | At K200 | Consequence |
| ---: | ---: | ---: | --- |
| 2 EFLOPs | −0.00810 | +0.02078 | Preference reverses with broader coverage. |
| 4 EFLOPs | −0.03591 | −0.01175 | B/E4 remains preferable; the disadvantage narrows. |

The reversal at 2 EFLOPs and its absence at 4 survive PCHIP in log compute and linear-compute interpolation. Exhaustive selection across all 16 observed configurations and every stored-parameter breakpoint finds one changing cap interval: **[0.38142B, 0.67790B) stored parameters at 2 EFLOPs**. K12 selects B/E4; K200 selects A/E16, with 0.02078 nats/token regret from carrying over the K12 choice. No tested cap changes its K12-versus-K200 choice at 4 EFLOPs. The CSV has two changing breakpoint rows representing the same interval; these are not two distinct confirmations.

Thus coverage can matter for allocation, but the inspected grid does not support saying it changes optimal allocations everywhere. Give this concrete example visual prominence and keep the complete pair audit in the appendix.

A second practical endpoint is compute required to restore a declared loss target. I inverted each strictly decreasing empirical K200 common-12 mean-loss curve, only inside its observed support, against every observed K12/E1 reference checkpoint. Of 100 targets/configurations, 73 are bracketed and 27 are unreached by the last available readout; no extrapolated number is substituted.

For the illustrative 2B-token K12 dense reference, using E32 at K200 restores that cohort-mean loss at **1.77–1.86 times logical compute** across A–D. Across linear-log, PCHIP-log, and linear-token interpolation, the range is 1.75–1.89. Dense K200 requires 5.52× on C and 4.01× on D; A and B do not reach the target within their respective 8B/16B supports. The complete target grid is retained to expose horizon selection.

This comparison uses E1 as the K12 reference and E32 as the K200 candidate. It therefore differs from the same-E exposure-matching experiment and purchases additional stored capacity. It establishes neither a hardware saving nor a fixed-memory optimum, and restoration of the cohort mean does not guarantee restoration of every language. A more general minimum-compute claim would require minimizing over the feasible discrete architectures under an explicit stored-capacity cap, then independent validation.

**Keep the remaining outcomes subordinate to these questions.**

The existing resource-tier mean gains are useful, but their 152/20/28 language counts, fallback labels, and shared trajectories do not justify a resolved low-resource interaction. A compact companion analysis should show median, lower quantile, fraction regressing, and a fixed-horizon sensitivity, with label provenance stated. Avoid adding family/script narratives from exploratory subdivisions to the main text.

The benchmark composite gain of 0.54 percentage points is heterogeneous and small. The existing shared-language −2.62 pp versus added-language +0.59 pp view connects much better to the breadth-cost story than the pooled composite. These average over experts/tasks as declared in the benchmark report and are not evidence of a benchmark E×K interaction. Keep per-task outcomes and chance-level context visible in the appendix. No training-seed significance or fitted-law validation follows from the benchmark language bootstrap. Routing remains outside this paper's evidence until the padding issue is repaired; it is not needed to make the empirical contribution valuable.

**Recommended main-paper sequence and next evidence.**

1. Result 1 / Figure 1: paired fixed-budget and matched-exposure effects, plus the existing exact seed confirmation. Put the 3.41× accounting in the caption. Include a compact empirical horizon view if space permits.
2. Result 2 / Figure 2: the author's predictive-law comparison. Keep its modeling and evaluation work independent of this descriptive audit.
3. Result 3 / Figure 3: a real allocation reversal and bracketed restoration cost, with its memory/compute contract explicit. The expert-return panel is a natural short bridge.
4. Move the all-data fitted loss/gain surfaces to the appendix. They visualize Result 2's fitted geometry and should not carry the visual weight of independent allocation evidence. Retain them as optional explanatory figures rather than deleting their provenance.

Suggested working title: *The Cost of Multilingual Breadth: Exposure and Conditional Capacity*. The current more technical title is defensible, but the abstract should make the practical question immediately apparent.

The first priority is to formalize these existing-data estimands, labels, and figure captions. If additional training is feasible, a bounded independent replication of the P2 decision is directly valuable for Result 3: freeze the E4/B versus E16/A, K12/K200, 2-EFLOP endpoint and compare independent seeds, retaining the 4-EFLOP non-reversal as a declared sensitivity. These four cells are not covered by the existing B/E1/E16/E32 seed panel as a complete paired test. Two additional seeds would require eight trajectories if none is reusable under exact lineage.

For a stronger claim about generalizing breadth effects, an unseen mixture test has greater scope value. At fixed total tokens, preserve exposure shares for a declared subset of incumbent languages and redistribute the remaining probability mass across the other languages; otherwise exposure and total history remain coupled. Preserving *all* K12 shares while adding probability mass is impossible. The existing compact/diverse study's primary zero-shot `unseen_177` endpoint is a different question; do not silently relabel it as replication of incumbent matched exposure or as a positive-D_t law test. Coordinate any prospective endpoint with that workstream before outcomes, rather than expanding training by default.

**Artifacts and verification.**

- [Generator](review_breadth_cost.py), which reuses the maintained hash-verifying loader and allocation functions.
- [Exposure and expert-return prototype](outputs/breadth_cost_review_20260905/fig_breadth_cost_and_expert_returns.pdf).
- [Empirical horizon prototype](outputs/breadth_cost_review_20260905/fig_pressure_horizon.pdf).
- [Allocation and restoration prototype](outputs/breadth_cost_review_20260905/fig_allocation_and_restoration.pdf).
- [Output/source manifest](outputs/breadth_cost_review_20260905/manifest.json); CSVs beside it retain all comparisons, censoring, and interpolation sensitivities. PNG copies were visually inspected.

Regenerate from the repository root with `PYTHONPATH=src:. MPLCONFIGDIR=/tmp/stage1-breadth-cost-mpl conda run -n bridge-train python -m result_analysis.stage1_multilingual_pressure.review_breadth_cost`. In this session name resolution failed with `NoWritableEnvsDirError`; the same environment ran successfully via `conda run -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train`.

Validation: the generator completed, checked primary inventory and support, verified algebraic closure, checked inverse/forward loss recovery for all 73 bracketed inversions, and verified the allocation identity. All seven existing pressure/allocation tests passed using `python -m unittest -q tests.test_stage1_multilingual_pressure`; this environment lacks pytest. No manuscript source, fit, frozen result, corpus, or training configuration was edited. These figures remain post-hoc review prototypes pending author integration.

**Compute-based allocation follow-up: how sparse should you go?**

The follow-up question should become the purpose of Result 3. Two useful decision problems are distinct:

\[
a^*(F,P,K)=\arg\min_{a\in\mathcal A:\,N_{\rm total}(a)\le P}
\overline L_{\mathcal S}\left(a,\frac{F}{6N_{\rm act}(a)},K\right),
\]

which chooses among the actual architecture recipes at fixed logical compute and stored-parameter cap, and

\[
F^*(\ell,P,K)=\min_{a,D}\{6N_{\rm act}(a)D:
\overline L_{\mathcal S}(a,D,K)\le\ell,\ N_{\rm total}(a)\le P\},
\]

which buys a fixed quality target as cheaply as possible. The observed analysis constrains every trajectory to its trained support. In a future fitted analysis, the optimization domain and architecture-to-stored-parameter mapping must also be specified; an arbitrary continuous active size does not uniquely determine a model layout or stored count.

For language expansion, compare `F*(ell,P,K_new)/F*(ell,P,K_old)` at the same target loss and language cohort. Alternatively start from the best observed old-mixture allocation at a declared compute budget and use its loss as the target. Starting from an arbitrary inefficient dense model would mix the benefit of correcting that allocation with the cost of adding languages. The earlier 1.77–1.86× restoration illustration uses a declared dense reference; it should not be promoted to an optimal-to-optimal coverage multiplier.

Compute alone does not resolve the sparsity question. Under `F=6*N_act*D`, adding experts at fixed active size is free in the cost function. If loss keeps improving, the solution runs to the largest allowed expert count. A meaningful interior choice requires a stored-capacity constraint, a storage penalty, or measured systems cost. E32 winning an unconstrained comparison is a boundary result over E≤32, not evidence of saturation at E32. Report both E and `R=N_total/N_act` or the inactive parameter pool `N_cond=N_total-N_act`: the active fraction of the whole model is not `1/E` because shared weights and embeddings matter.

**What ATLAS's multiplier actually assumes.** Its capacity section reports `F'/F ≈ r^0.97`, where `r=K'/K`: doubling languages gives about 1.96× compute, and quadrupling gives about 3.84×. The appendix explicitly derives the simple ratios from a compute-optimal starting allocation under the two-term law and uniform sampling. These are model-derived allocations, not a universal accounting identity. Source: [ATLAS, Section 5 and Appendix B.7](https://arxiv.org/html/2510.22037v2).

For a fixed E and a separable count law with unchanged exponents, an extension follows directly. Write

\[
L=L_\infty+a(E)K^{\phi(E)}N^{-\alpha(E)}
+b(E)K^{\psi(E)}[p_t(K)D_{\rm total}]^{-\beta(E)}.
\]

Let `q=p_t(K)/p_t(K')` denote the exposure dilution factor. From a compute-optimal baseline with no newly binding storage constraint, the optimum-to-optimum ratios are

\[
\frac{N'}{N}=r^{\phi(E)/\alpha(E)},\qquad
\frac{D'_{\rm total}}{D_{\rm total}}=q\,r^{\psi(E)/\beta(E)},\qquad
\frac{F'}{F}=q\,r^{\phi(E)/\alpha(E)+\psi(E)/\beta(E)}.
\]

The stationary balance is `alpha * capacity_error = beta * data_error`. With a fixed incumbent cohort, common exponents, unchanged relative sampling weights, and language-specific amplitudes/intercepts, averaging gives the same two-term structure. These conditions matter: an arbitrary initial allocation, changed exponents, nonseparable composition terms, a changing E, or a binding memory cap requires numerical optimization rather than blindly applying these ratios.

ATLAS has `q=r` because its capacity experiment samples uniformly. Our frozen policy has approximately `q=1.95` for K12→K50, `q=1.75` for K50→K200, and `q=3.41` for K12→K200, from the realized exposure shares. Under unchanged inventories these are ratios of alpha-sampling normalizers. Thus adding four times as many languages does not imply four times as much exposure dilution in this study. A smaller compute multiplier than ATLAS cannot be attributed to MoE across these different protocols. The useful new quantities are expert-dependent residual scaling after this exposure accounting, and how K shifts optimal allocation boundaries.

Once E can change, optimize jointly using the final Result 2 predictor and the explicit stored-capacity constraint. A universal single power of K need not describe this envelope: the preferred E/active-size combination may switch. Since the observed tiers are 1/12/50/200, no exact language-doubling transition is measured. A 2×-K rule would be a model implication; test the actual 12→50 and 50→200 transitions first.

**Fresh observed decision evidence.** The separate [compute allocation generator](compute_allocation_review.py) loads no fitted law. It evaluates all 16 architectures, all stored-count breakpoints, seven illustrative caps, and 43 compute slices across the common 1.770–4.455 EFLOP support. It repeats the decision calculation with PCHIP in log compute and retains runner-up gaps. Of 2,967 comparable cap/compute/coverage decisions, 26 change with interpolation; this is a numerical sensitivity count on a sampled grid, not statistical uncertainty.

At a 0.4B stored-parameter cap, the selection boundary from A/E16 to B/E4 occurs at:

| Coverage | Linear-log crossover | PCHIP-log crossover |
| ---: | ---: | ---: |
| K12 | 1.782 EFLOPs | 1.706 EFLOPs |
| K50 | 2.753 EFLOPs | 2.632 EFLOPs |
| K200 | 2.942 EFLOPs | 2.842 EFLOPs |

The crossover calculation uses the complete cap-feasible set's common 1.048–4.455 EFLOP interval, rather than excluding the K12/PCHIP crossover using the unnecessarily larger all-architecture lower bound. The full feasible-set winner on either side is checked. **Broader coverage extends the compute regime favoring the more conditional allocation.** This is the multilingual-specific finding; a generic memory/compute tradeoff between sparse and active capacity is already part of prior MoE work.

At this cap, doubling compute from 2 to 4 EFLOPs for K200 changes the selected configuration from 92.8M active / E16 / 3.59B tokens to 190.3M active / E4 / 3.50B tokens. Active size grows 2.05×, expert count falls 4×, and tokens change by 0.975×. The inactive parameter pool decreases from 283.1M to 191.1M. At K12 the selected B/E4 architecture remains constant and tokens double instead. This is concrete, coverage-dependent allocation advice within the studied design, conditional on the numerical loss estimates and recipe family.

At a 2.2B stored cap, B/E32 is the best observed configuration at both 2 and 4 EFLOPs for K12/K50/K200. Here the observed advice for doubling compute is to train longer. These regimes should appear together, so a reader sees why a universal expert multiplier is unsupported.

**Language expansion: mean preservation and individual protection give different costs.** For the B/E32 K50 reference at 2 EFLOPs, maintaining the same active size, E, and stored capacity while changing to K200 requires:

| Objective | Compute multiplier | Interpretation |
| --- | ---: | --- |
| Preserve mean over the common 12 languages | 1.958× | Same cohort used in the broad decision map. |
| Preserve mean over all 50 incumbent languages | 1.904×; 1.918× with PCHIP | A fuller incumbent-language objective. |
| Preserve every incumbent language's interpolated loss | 2.258× | Fixed B/E32 recipe; not a proven joint minimum over architectures. |

The all-50 mean restoration is 3.807 EFLOPs and is reached inside the common support of every feasible candidate. At that point 33/50 languages still have positive loss changes, with a maximum of 0.0400 nats/token. On the same B/E32 curve all 50 cross their respective reference losses by 4.515 EFLOPs. This follows from monotone per-language curves and verified bracketed inversions; it is a point-estimate statement, not a training-seed guarantee.

Mean-preserving advice should never be worded as preserving every language. If the final objective is per-language protection, replace the mean constraint with `max_t[L_t(new)-L_t(reference)] <= delta` for a predeclared tolerance. This is also a useful practical extension of the conventional mean-loss allocation analysis.

A same-quality comparison further separates architecture savings from changed quality targets. At a 2.2B cap, use the mean loss of the best dense-only K50 recipe at 2 EFLOPs as a common target, scored on all 50 incumbents. The dense-only observed route is B/E1→C/E1: 2.000→4.562 EFLOPs (2.281×). Allowing experts gives A/E32→B/E32: 1.015→1.778 EFLOPs (1.752×). PCHIP gives 2.305× versus 1.728×. This is a useful exploratory matched-protocol example, not yet a universal exponent: at a 0.4B cap the expert-allowed growth ratio is actually larger than the dense-only ratio (2.447× versus 2.281×), despite lower absolute compute. Retain all caps and observe trajectory limits when interpreting minima.

Some restoration policies require compute beyond the end of the A trajectories. Their CSV rows explicitly list candidates whose unobserved continuations could undercut the reported observed-support winner. These are feasible observed recipes, not fully resolved global optima. In particular, the 0.7B-cap long-horizon switch from A/E32 to B/E4 should not be used to claim that the A recipe fundamentally cannot reach the target; its training ends sooner.

**Visualization recommendation.**

- [Compute-by-cap decision map](outputs/compute_allocation_review_20260905/fig_compute_capacity_map.pdf): x is logical compute, rows are declared stored-parameter caps, panels are K12/K50/K200. Color encodes E and labels give active size. Hatching marks interpolation-sensitive choices. This answers “how sparse?” directly; the unchanged regions are part of the result.
- [Expansion cost and concrete recipes](outputs/compute_allocation_review_20260905/fig_compute_expansion_and_recipes.pdf): show the mean and worst-language loss changes as extra compute is supplied, alongside the different responses to doubling compute at the tight cap. State that the left panel uses all 50 incumbents and fixed B/E32, while the right uses common-12 allocation selection. These are two declared objectives, not a pooled endpoint.
- [Observed storage/loss Pareto view](outputs/compute_allocation_review_20260905/fig_storage_compute_pareto.pdf): show all configurations at fixed compute and mark the nondominated observed choices. This makes the extra parameter cost and configurations with worse loss visible. It is appendix support if space is tight.

For the final fitted law, add 2D iso-loss contours in active size versus total tokens, with one panel per expert choice, memory-infeasible regions masked, empirical support marked, and constant-compute diagonals. The cheapest supported contact point explains the recommended recipe. Show old/new coverage choices with arrows and numerical N/E/D/F multipliers. Prefer this to a 3D surface, which obscures tradeoffs and makes unsupported continuous regions appear measured. The empirical map can be a compact main figure; detailed contours can follow the stabilized final estimator.

The appropriate next validation is **decision validation**: freeze the predictor, objective, caps, candidate set, and any 2×-K prediction; measure held-out selection regret and bootstrap stability of the chosen recipe/compute multiplier using trajectory-level units; then prospectively test a consequential configuration near the K-dependent boundary. A lower global RMSE alone does not establish accurate gradients, minima, or allocation advice. The current maps and calculations establish that this workstream is worth doing and provide empirical anchors; they do not require changing or refitting the author's active Result 2 model.

All new outputs are under `outputs/compute_allocation_review_20260905/`, with source/output hashes in its manifest. Regenerate via `PYTHONPATH=src:. MPLCONFIGDIR=/tmp/stage1-allocation-mpl conda run -n bridge-train python -m result_analysis.stage1_multilingual_pressure.compute_allocation_review` (the explicit environment prefix described above was used here). The generator checks monotonicity, interpolation bounds, inverse/forward agreement, preservation of the common loss target, aggregation parity, and feasible-set winners on both sides of the computed boundary. No new GPU work or fitted-law estimation was performed.

The final follow-up audit verified all 16 output hashes and the generator hash, Python syntax, a known analytical inverse and an unreached-target fixture, plus stored-capacity and `6*N_act*D_total` compliance for all 5,934 decision rows. The final PNG prototypes were visually inspected.

**Smoothing follow-up: estimate the loss surface before deriving decisions.**

Yes: the paper should explain trends over compute, exposure, and capacity, with selected budget examples serving as illustrations. The current log-linear and PCHIP curves interpolate individual trajectories. PCHIP makes the drawing continuously differentiable but still passes through its input values; it does not statistically pool observations or reduce noise by itself ([SciPy documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html)). A dense plotting grid adds evaluated locations, not independent evidence.

Use two complementary analyses. For Result 1, estimate smooth, low-complexity learning curves from all available horizons and construct matched-exposure contrasts on common support; assess smoothing choices without requiring the final multilingual law to be correct. Preserve paired language comparisons and declared cohort/ladder weighting. Smooth the component losses before taking contrasts, and do not force the pressure contrast to be monotone: it may change with training horizon even when both underlying losses decline. A descriptive regularized smoother is a sensitivity analysis, with its complexity chosen using held-out data rather than appearance. Omitting a readout assesses local curve sensitivity, not independent-run generalization.

For Result 3, consume the final independently selected Result 2 predictor as a pooled response surface. Optimize `L_hat(N_act,E,p_t(K)*F/(6*N_act),K)` under the explicit stored-capacity and observed-support constraints. This uses the full dataset to estimate curves instead of basing a recommendation on the two closest readouts. It supports continuous compute and active-size recommendations along a declared architecture family. Expert count remains an implementable discrete choice; an intermediate E or K prediction must be labeled as untested. Arbitrarily interpolating language count also requires specifying which languages are added and their exposure shares.

The new [pooled-fit preview](outputs/compute_allocation_review_20260905/pooled_fit_preview/fig_pooled_loss_and_allocation.pdf) demonstrates why smoothing requires validation. It reads the same audited all-data M2 artifact used by the existing manuscript surface generator, checks source/audit hashes, and calls the maintained evaluator. No estimator is refitted. Top panels show measured checkpoints and the existing pooled fit; bottom panels compare the fitted pairwise allocation margin with log-linear and PCHIP margins over the full common 0.4B-cap feasible compute interval.

For `Delta = loss(A/E16) - loss(B/E4)` at 4 EFLOPs, scored on the common 12 languages:

| Coverage | Log-linear Delta | PCHIP Delta | Existing pooled M2 Delta |
| ---: | ---: | ---: | ---: |
| K12 | +0.03591 | +0.03657 | -0.01479 |
| K50 | +0.01194 | +0.01277 | -0.03613 |
| K200 | +0.01175 | +0.01232 | -0.05806 |

Positive values favor B/E4; negative values favor A/E16. Both interpolators show one crossover within 1.048–4.455 EFLOPs for every K. The existing pooled M2 snapshot shows none. Its pairwise margin errors at 4 EFLOPs are about 0.049–0.070 nats/token, large enough to reverse the decision. This is a local, in-sample decision diagnostic, not proof of a particular missing mechanism or a rejection of the author's ongoing model revisions. It shows that good-looking individual loss curves can conceal errors in small allocation differences. The earlier empirical crossover remains a conditional observation; it is not presently corroborated by this fitted snapshot.

The preferred main visual is a smooth **loss or regret surface**, with empirical checkpoints overlaid and unobserved regions masked. For each feasible recipe `a`, show `regret(a)=L_hat(a)-min_b L_hat(b)` and a near-optimal set `regret <= epsilon`, where the loss tolerance is declared and sensitivity to it is reported. This distinguishes a consequential recommendation from almost tied options. The optimum over a finite set may legitimately jump; smoothing the chosen E labels would invent an intermediate architecture. A second panel can show compute required to preserve a fixed incumbent-language quality target across coverage tiers, with mean and individual-language objectives kept distinct. A few 2×-compute examples can then illustrate these curves.

Validation should assess the quantities used for advice: held-out pairwise margins, ranking regret, iso-loss compute ratios, and boundary stability. Keep all readouts and language rows of a trajectory together in resampling/held-out evaluation where the goal is trajectory generalization; retain the experimental strata and compare paired policies within each replicate. This does not create missing training seeds. Report seed variation from the bounded replicated cells separately, and do not interpret resampling of languages as a confidence interval for a fixed cohort's training-seed variability. Compare plausible predictor/smoother families; across-method spread is sensitivity, not a confidence interval. For the current one-seed grid, uncertainty about a near-tie must remain visible.

Regenerate the diagnostic with `PYTHONPATH=src:. MPLCONFIGDIR=/tmp/stage1-allocation-mpl conda run -n bridge-train python -m result_analysis.stage1_multilingual_pressure.compute_allocation_review --pooled-fit-preview`, using the explicit environment prefix above if name resolution fails. The separate preview manifest records the fit identity, result/source hashes, evaluator hash, common cohort, and output hashes. These are analysis artifacts only; the active Result 2 fitting work and manuscript source are unchanged.

Verification: all 26,300 sealed rows match the fit input on active size, self exposure, total tokens, E, K, and adjusted loss. A separately evaluated explicit M2 formula agrees with the maintained evaluator on 201 sampled rows to absolute tolerance 2e-14. Both generators completed; all 16 observed-review and five preview output hashes match their manifests and current generator hash. Seven existing pressure/allocation tests passed, and the final preview PNG was visually checked. The preview's residual score is explicitly in-sample, not additional validation of M2.

**Implemented full-trajectory workflow.** `smooth_analysis.py` now owns the
descriptive smoothing, complete-support allocation and regret sweeps, joint
incumbent-protection search, and the post-hoc K200 holdout policy diagnostic.
`smoothing.py` owns the bounded curve estimator, censoring-aware inversion, and
recipe-ranking metrics. The source/output manifest and CSVs retain all
estimator comparisons and unresolved training continuations. Fifteen focused
tests cover interpolation contracts, smoothing, nonmonotone inversion, joint
language protection, and decision regret; the new tests are registered in the
Stage 1 science suite.

The nested omitted-horizon check gives RMSE 0.00602 for regularized smoothing,
0.00570 for PCHIP, and 0.02305 for log-linear interpolation. Smoothing is not
claimed to outperform PCHIP. Both approaches support the compute-boundary
finding: at the 0.4B cap the smoothed A/E16→B/E4 crossover is 1.700 EFLOPs for
K12, 2.557 for K50, and 2.750 for K200. K200 extends the more conditional
allocation's preferred compute range by 1.62× relative to K12; the range over
six estimators is 1.61–1.67×, not a confidence interval or a universal K law.

For K50→K200 from 2 EFLOPs with a 2.2B cap, the smoothed incumbent-mean
preservation cost is 1.917× compute; 36% of languages individually match or
improve at that mean-restoring point. Protecting every incumbent's point
estimate has a feasible B/E32 solution at 2.319× (2.258–2.319× across methods).
The latter extends beyond A-trajectory support, so its global minimum remains
unresolved even after searching every observed recipe. These distinct costs
are now plotted across reference compute, rather than only at this example.

The new frozen-holdout diagnostic evaluates all 50 registered K200 incumbent
languages and all 16 held-out recipes. At the 2.2B cap, mean decision regret is
0.00232 nats for M1 and 0.03335 for M2. Thus the original overall RMSE preference
does not establish the best policy predictor. This diagnostic does not change
the author's active Result 2 fits or selection rule.

Ten of the 1,792 analyzed language/recipe curves have observed loss increases;
the largest is +0.1738 nats for Bambara at D/E32/K50. These are explicitly
audited with unconstrained smoothing and raw interpolation. They cannot be
declared noise from the available one-seed evidence. The first feasible
preservation point is found by checking polynomial roots when an interpolated
curve is nonmonotone. Figures and captions distinguish method sensitivity,
variation across languages, near-optimal tolerances, and missing support.

Final verification checked all 31 output hashes, four analysis-source hashes,
and eight fit/input/evaluator hashes. All 84,708 allocation rows obey stored
capacity and logical-compute constraints; all 1,404 preservation policies pass
their objective checks, including the ordering of mean and individual costs.
The updated notebook reader executes and displays the expected tables. All
seven figure pairs were generated and their PNG versions visually inspected.
