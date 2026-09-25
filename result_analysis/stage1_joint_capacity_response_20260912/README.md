# Result 1: active size, expert expansion and the response to broader training

Current implementation: [`capacity_response/grid`](../capacity_response/grid/). Supplementary allocation generators are mapped in [cleanup.md](../cleanup.md). Historical reports and artifact paths below are preserved.

For current study navigation use the [analysis index](../../docs/stage1_analysis_index.md).
Dated figure-selection suggestions below are historical; the author retained
the current manuscript plots on 24 September 2026. Retained generators also
produce numerical evidence and presentation inputs.

The current manuscript uses the [two-panel capacity-response figure](../../external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/figures/main/fig_joint_capacity_response.pdf),
which is generated from the retained native learning curves and interaction
audit. The earlier [three-panel candidate](../../outputs/result1_main_capacity_interactions_20260914/Main_result1_capacity_interactions.pdf)
remains available with its [numerical tables and verification](../../outputs/result1_main_capacity_interactions_20260914/README.md).

**14 September update:** the completed [factorial interaction audit](interaction_audit_20260914.md)
adds all expert/size pairs, shared-language controls, budget sensitivity and a
ranked claim ledger. At 590M the common12 expert–breadth contrast changes sign
between the observed 4B and 8B total-token budgets, while remaining positive
in the matched-target-exposure window average. Read this audit before selecting
the Result 1 figures or interpreting the earlier native-mean plots.

**Recommendation: include both capacity axes jointly in Result 1.** The broader finding is that active size and expert expansion change whether expanding a multilingual mixture raises or lowers validation loss. “Attenuation” describes a positive penalty becoming smaller; it misses cases where broader training already helps and experts increase that benefit.

This analysis uses the sealed primary observations and three independent reviewer checks. It creates review artifacts only. No manuscript, previous figure, or Overleaf file was changed.

The subsequent [literature and interpretation audit](literature_interpretation.md) ([PDF](literature_interpretation.pdf)) maps these findings to prior research, checks the total-token differences at matched target exposure, and incorporates the completed compact-law comparison. It distinguishes the measured expert–coverage response from evidence that a particular expert-dependent coverage exponent is necessary.

## Working interpretation and next step — recorded 13 September 2026

The following records the conclusions of the 12 September literature audit for the next paper revision:

- **Established findings:** larger active models can mitigate multilingual penalties; expert or modular capacity can help multilingual training; expert gains depend on active size and training duration. Chang et al., ATLAS, X-MOD, Group then Scale, and JointMoE provide the main precedents. Exact sources are in the linked audit.
- **Contribution to emphasize:** quantify how active size, expert capacity, coverage, and realized target exposure jointly change the response to multilingual expansion, then show the consequences for capacity allocation. No verified predecessor in the audit covers this same controlled joint response; avoid an unconditional priority claim.
- **Result 1 framing:** broader training can help or hurt. Active-size and expert expansion generally make that response more favorable in the studied mixtures, through either penalty reduction or a stronger existing benefit. Keep exposure dependence, intermediate-setting exceptions, and language heterogeneity visible. The original 83% remains a scoped example, not a summary of the entire surface.
- **Exposure qualification:** matching D_t controls target exposure, but K200 receives approximately 3.41× the total tokens of K12. Known duration-dependent expert gains are a possible contributor, not an established explanation of the measured effect. Language count, composition, and total duration are not independently varied here.
- **Predictor qualification:** the measured E×K interaction does not establish that a particular expert-dependent coverage exponent is necessary. In the restricted compact-law screen, removing that exponent changes mean RMSE from 0.043814 to 0.043690; this does not settle its value in the richer law.
- **Next analysis:** compare a combined predictor of established MoE and multilingual effects against the proposed additional interactions, retaining the same fitting protocol and separating added coverage terms. Include target/total exposure sensitivity and score both loss and matched interaction contrasts. This comparison is proposed; no new refit or manuscript change follows from documenting it.

## What the data show

For a fixed language and exposure, define the coverage response as the loss under the broader mixture minus the loss under the narrower mixture. Positive means expansion raises loss; negative means expansion lowers loss. This difference is identical for raw and unigram-adjusted loss because the language-specific unigram baseline cancels.

For K12→200, the following means use the same per-language exposure window across **all four active sizes and all four expert counts**. Each language receives equal weight; its curve is averaged uniformly in log exposure. These are new joint-support estimates, not the original 83% estimator.

| Active parameters | E1 response | E4 response | E16 response | E32 response |
|---|---:|---:|---:|---:|
| 92.8M | +0.1412 | +0.1301 | +0.0675 | +0.0551 |
| 190.3M | +0.1000 | +0.0579 | +0.0280 | +0.0059 |
| 349.2M | +0.0472 | +0.0196 | −0.0014 | −0.0225 |
| 589.8M | −0.0050 | −0.0046 | −0.0229 | −0.0375 |

All values are nats. At the smallest size, experts reduce a positive expansion penalty. At the largest size, the dense mean is already slightly negative and expert expansion increases the benefit. The largest-size E32 mean is negative for 10/12 language-specific window averages; the mean is not a guarantee for every language.

### Both directions improve model quality, but that is a separate finding

We also checked the underlying absolute losses. On the shared windows, all adjacent expert increases and all adjacent active-size increases lower the higher-K, window-averaged loss for every included language. This does **not** mean every increase improves the coverage response.

For example, at 190M in K50→200, increasing E16→E32 improves K200 loss by **0.0377 nats**, but improves K50 loss by **0.0594 nats**. The coverage response therefore worsens by **0.0217 nats**. Experts help the model while helping the narrower mixture more. This is why absolute gains and coverage interactions must be reported separately.

For K12→200, the absolute E1→E32 gain at K200 remains **0.1578 nats at 590M**, despite its smaller effect on the coverage response. Increasing active size from 93M to 590M improves K200 loss by **0.4681 nats at E1** and **0.3691 at E32**. These are matched-exposure comparisons, not matched-compute efficiency comparisons.

### The expert–coverage interaction persists, but is not universally monotonic

Define expert improvement in the coverage response as the E1 response minus the E32 response. Algebraically, this equals the expert loss gain at higher K minus the expert loss gain at lower K. A positive value means experts are more useful in the broader mixture, whether the original response was positive or negative.

| Transition | Languages | Expert improvement at 93M | At 190M | At 349M | At 590M |
|---|---:|---:|---:|---:|---:|
| K12→50 | 12 | 0.0348 | 0.0420 | 0.0304 | 0.0043 |
| K12→200 | 12 | 0.0861 | 0.0941 | 0.0696 | 0.0324 |
| K50→200 | 50 | 0.0426 | 0.0445 | 0.0433 | 0.0366 |

E1→E32 improves the aggregate response at every active size in these three transitions. The effect is smaller at 590M than at 93M, especially for expansions from K12, but does not decrease at every intermediate size. Individual E increments can also reverse direction.

The difference between the last and first columns is a three-way N×E×K contrast: **−0.0305, −0.0537 and −0.0060 nats**. This supports diminishing additional expert benefit for the *coverage response*, especially in the K12 transitions. It does not establish universal substitution or synergy. The contrast is negative for 12/12 language averages in each K12 transition but only 30/50 in K50→200. In K50→200 it is positive at earlier shared exposure and negative later, so even its sign depends on exposure.

### Exposure changes the interpretation

With the same languages and exposure windows throughout:

- All **48** mean responses (three transitions × four sizes × four expert counts) rise from the earlier to the later endpoint. Broader training becomes relatively less favorable across these budgets, while absolute loss **falls in both mixtures**. Forty-six of these 48 means rise at every one of the five sampled exposure positions; avoid claiming universal monotonicity.
- The absolute E1→E32 gain at higher K grows early→late in all **12** transition/size settings. Experts become more useful for loss even when their coverage-specific advantage narrows.
- The expert improvement in the coverage response grows in **4/12** settings and shrinks in eight. It therefore does not have one universal exposure trend.
- Example: at 590M, the K12→200 dense response changes from **−0.0637 to +0.0298**, whereas E32 changes from **−0.0959 to −0.0034**. Experts preserve a favorable mean response over more of this supported exposure range.

These are descriptive comparisons across cooled readouts at different budgets. The counts are not independent training replications. The existing targeted three-seed evidence remains useful for its 190M subset; it does not replicate the whole joint response surface.

## How the matching avoids misleading conclusions

1. For each language and transition, intersect observed D_t support over all 4×4 N/E configurations and both K settings. Select the windows using support only, without examining losses. Interpolate losses linearly in log D_t inside that support; never extrapolate or use the fitted scaling law.
2. Use these identical windows for both capacity axes. Compute earlier/later responses and exact log-exposure integrals. Average languages equally, so checkpoint density cannot change the weights. Numerical interpolation positions are not new observations.
3. Keep three quantities distinct: absolute loss gains; improvements in the signed coverage response; and how the latter change when the other capacity axis grows. These answer different scientific questions.
4. Keep natural incumbent populations for each expansion: 12, 12 and 50 languages. For cross-transition comparisons, additionally use the common twelve languages and one shared window over K12/K50/K200. The three response contrasts then satisfy Δ12→200 = Δ12→50 + Δ50→200 exactly, up to floating-point precision.
5. Report language heterogeneity and preserve the targeted seed analysis. Do not treat language variation, endpoint variation or a smooth curve as training-seed confidence intervals.

All twelve languages in each K12 transition and all fifty in K50→200 have full N×E support. However, there is no single absolute D_t interval shared by **all languages** in the latter two transitions. Earlier/later therefore means the endpoints of **each language's** shared window, not one universal token count.

| Transition | Range of earlier per-language D_t | Range of later per-language D_t | Window width factor |
|---|---:|---:|---:|
| K12→50 | 17.14M–96.89M | 140.72M–795.57M | about 8.21× |
| K12→200 | 17.14M–96.89M | 80.43M–454.71M | about 4.69× |
| K50→200 | 0.324M–49.73M | 2.96M–454.71M | about 9.14× |

The full-four-size comparison ends where the smallest size's coverage support ends. It cannot summarize the larger models' extra 16–32B-token endpoints. To retain that evidence, the analysis also checks adjacent-size pairs on their wider shared windows: 35/36 mean coverage-response contrasts favor larger N, and all 36 absolute higher-K loss contrasts do. The exception is 93M→190M at E16 for K12→50. Existing within-size full-support exposure plots remain useful alongside this controlled comparison.

The common-12 cross-transition check also shows why cohort labels matter: for K50→200 at 590M, the common-12 shared-window dense response is **+0.0220**, while the native-50 window mean is **−0.0020**. These differ in both language cohort and exposure support. Neither should be presented as a universal scalar effect of adding 150 languages. The native-50 negative dense mean also hides that only **15/50** language averages are negative; at E32, **48/50** are negative.

K1 transitions concern English only. K1→200 has no full-four-size common exposure window; a separate B/C/D check is provided. It should not drive the multilingual headline.

## Robustness and reviewer checks

The common-support pattern survives PCHIP interpolation in log D_t and linear interpolation in tokens. The three-way mean contrasts remain negative under all three methods. A stricter sensitivity retaining only target readouts observed at exactly matching D_t across all 16 N/E settings gives **−0.0308, −0.0546 and −0.0065 nats**. Thus the principal joint pattern does not depend on interpolation of the target trajectory or on one integration rule.

The statistical reviewer independently checked integration against numerical quadrature, agreeing within 1.8×10⁻¹⁵. The scientific reviewer independently recovered the pattern from shared observed target anchors. The visual reviewer inspected the old plots and the new draft. Full memos:

- [Statistical review](review_statistical.md)
- [Scientific review](review_scientific.md)
- [Visual review](review_visual.md)

## Suggested Result 1 and figure

Suggested subsection title: **Active and expert capacity shape the response to broader multilingual training.**

Suggested opening in simple publication prose:

> At matched target-language exposure, expanding the training mixture can either raise or lower validation loss. Larger active models and expert expansion generally make broader training more favorable in the studied mixtures. They can reduce an expansion penalty or strengthen an existing benefit. These changes depend on exposure: the coverage response becomes less favorable across larger exposure budgets, even as both mixtures improve in absolute loss. The additional effect of experts also depends on active size and is smaller at the largest size in our window-averaged comparisons.

Then explain the two capacity contrasts, preserve intermediate-setting exceptions, and show the existing three-seed result as a focused replication. Keep the original **83%** only as its explicitly defined checkpoint-averaged K12→200 result. It is valid for that estimator, but should not summarize the new joint figure or the whole phenomenon.

Preferred review figure: [joint_capacity_early_late.pdf](joint_capacity_early_late.pdf), a **2×3** display. Columns are the three multilingual expansions; rows are earlier/later shared exposure. X is active size, four inferno curves show E, and y is the signed coverage response. Every point compares the same language-specific exposure across N/E/K. Lines connect measured size settings as visual guides, not fitted laws. Zero separates higher and lower loss under expansion. There are no confidence bands because this plot does not estimate full-grid seed uncertainty.

This should replace, rather than accompany, the existing pooled overview if selected for the main paper. The reviewer preference is for explicit N/E encoding over dominant expert-only pooled curves. Alternatives:

- [One-row window-averaged version](joint_capacity_integrated.pdf): more compact, but hides exposure-dependent sign changes.
- [Same 12 languages and joint K support in all columns](joint_capacity_early_late_common12.pdf): cleaner cross-transition comparison; retain the native-50 view as supporting evidence.

At fixed exposure, E expands stored expert capacity at unchanged declared N_act, while increasing N_act also changes shared and stored capacity. Describe **active-size expansion and expert expansion**, not independently controlled active/inactive parameter counts. These comparisons do not identify a pure language-count intervention, a transfer mechanism, or efficiency at equal compute. Those restrictions leave the central joint empirical finding intact.

## Reproduction and outputs

### Visual selection booklet — 13 September 2026

The superseded selection booklet, its figure files, and its dedicated generator
were removed on 24 September 2026 after the author retained the current paper plots.
Numerical exports and historical verification receipts remain in
`outputs/result1_visual_review_20260913_final/`.

The removed builder replayed `analyze.py` for matched-exposure results. For the new
equal-compute views it interpolates each language's loss linearly in log
`F = 6.0 * N_act * D_total`, within observed support, then averages the same
12 incumbent languages equally. Floating-point FLOP arithmetic avoids int64
overflow. The full active-size grid shares approximately 1.77–4.45 EFLOPs;
2 and 4 EFLOPs are supported snapshots. Within-size plots also retain their
larger supported compute ranges. Interpolated display nodes are not additional
observations, and the curves do not fit a scaling law.

The compute plots change the interpretation materially: in this common range,
93M→590M can worsen loss because the larger model trains on fewer tokens. At
4 EFLOPs this comparison improves the mean for E1 but worsens it for E32 at
all three K values. This is a supported finite-grid, primary-seed comparison;
it does not establish a universal size optimum. E1→32 improves mean loss
throughout the displayed within-size compute ranges. The declared active-FLOP
proxy omits storage and hardware overhead, so this is not a GPU-hour result.

`manifest.json` binds source/output hashes, exact-anchor recovery, unigram-offset
invariance, the expert/coverage difference-in-differences identity, and checks
that plotted line/scatter points are inside their axes. `validation.json`
records an independent scalar reconstruction of both compute snapshots,
canonical-table replay checks, and PDF inspection. The numerical inputs are
retained in `matched_exposure/` and `compute_*.csv`. No manuscript figure or
fitting campaign is changed by this review.

### Original matched-exposure replay

The superseded five-page learning-curve booklet and its generator were removed
on 24 September 2026. Numerical curves, exposure origins, and provenance remain
in `outputs/result1_learning_curves_20260913/`.

For the multilingual mean, use `q = D_t / D_0,t` on a logarithmic x-axis, with each
language's origin taken from its full N/E/K common-support window. All 12 languages
advance by the same factor over `1 <= q <= 4.692849`; every within-language
comparison remains matched. This avoids labelling a language-specific exposure
average as a universal absolute token count. It differs from the earlier relative
log-window-position estimator: the multiplier is shared across languages and
the least-wide window sets the endpoint. Means, per-language curves, origins,
provenance, and the canonical early-response check are retained in that output directory.

Run in the repository's `bridge-train` environment:

```bash
conda run -n bridge-train python result_analysis/capacity_response/grid/analyze.py --output outputs/result1_review
conda run -n bridge-train python result_analysis/capacity_response/grid/plot.py --directory outputs/result1_review
```

In this session the conda wrapper returned `NoWritableEnvsDirError`; both scripts were run with the same environment's interpreter at `/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python`.

Primary outputs: `main_response_matrix.csv`, `response_summary.csv`, `expert_contrast_summary.csv`, `active_contrast_summary.csv`, `three_way_summary.csv`, `support_windows.csv`. Language-level versions retain all contrasts and support. `observed_target_anchor_sensitivity.csv`, `interpolation_sensitivity.csv`, `exposure_audit.json` and `verification.json` record the checks. The source release and analysis script hashes are recorded in `verification.json`.

### Maintenance and evidence preservation

`analyze.py` owns the calculations and reuses the existing sealed-release loader in `capacity_response/tables.py`. `plot.py` only renders the resulting table. Neither modifies pipeline or training code. The analysis requires a new output directory and refuses to overwrite an existing run; choose a new directory for each rerun. Generated tables and figures belong under `outputs/`, outside the source commit.

The JSON receipts and reviewer notes beside these scripts document the original September 12 analysis. Their hashes describe that historical snapshot, not later command-line changes. New runs write their own receipts. The literature audit records a research interpretation and proposed follow-up, not a new confirmatory experiment.

Staging validation (13 September 2026): a fresh CPU replay reproduced all 14 CSV tables and all three PNG figures byte-for-byte against the retained original outputs. The exposure receipt was unchanged; the verification receipt differed only in the expected builder hash. Reusing the output directory raised `FileExistsError` and left the result tables intact. The calculation and rendering changes only make output paths explicit; they do not change the estimators or styling.

### Additional-value audit — 15 September 2026

[Completed analysis](additional_value_audit_20260915.md) evaluates saved-law interaction prediction, held-out decision regret, language-level harm, capacity equivalence, and prefix-only duration forecasts. [Diagnostic PDF](../../outputs/stage1_additional_value_audit_20260915/Additional_value_diagnostics.pdf). The full law improves several outcomes but misses the observed 590M expert–breadth crossover; mean-optimal predictions do not establish protection of individual languages. This audit makes no new paper edits or training launches.

### Plot-source cleanup — 24 September 2026

The author retained the existing paper figures. The previously archived 12
obsolete generators and 36 superseded output folders were hash-verified and
deleted, along with the rejected September 24 candidates and three older
visual-review generators. The two older review folders retain their numerical
tables and historical receipts; their PDF/image drafts were removed.
Current manuscript figures, their generation dependencies, and substantive
analysis and audit evidence remain unchanged. Historical manifests describe
the original complete review exports, not the cleaned directory contents.
