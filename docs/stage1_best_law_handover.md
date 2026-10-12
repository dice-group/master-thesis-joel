# Stage 1 law: decision, scores and evidence

## Current decision

**Superseded on 11 October 2026:** the author selected RN12-stored-common-K,
the stored-repetition law with tied phi/psi endpoints (12 shared coefficients).
Its certified primary mean is 0.03319371 and developmental L26 RMSE 0.17297775.
See `outputs/paper_refit/final_coverage_ablation_20261011/report` and the paper's
`docs/paper_review_campaign/campaign.md` in the thesis subrepo. The RN14 equations
and decision history below describe the prior unrestricted variant; do not use
them as the current selected-law specification.

Use **raw-E RN14-stored-reuse** as the main-paper law: 14 shared coefficients
plus three per language (614 for the 200-language all-grid fit).
RN13-psi-tied remains the original inner-selected model. RN14 was adopted
through subsequent empirical refinement; the selection receipt is unchanged.
L26 was excluded from coefficient fitting, but its outcomes were known during
later development. It is not a new blind forecast.

| Law | Largest active size | E32 | K200/common50 | Mean RMSE | L26–E32 |
|---|---:|---:|---:|---:|---:|
| RN14-stored-reuse, main law | 0.02912373 | 0.02587042 | 0.04496448 | 0.03331954 | 0.17279937 |
| RN14-no-ridge, active-reuse control | 0.03210986 | 0.02928149 | 0.04459975 | 0.03533037 | 0.19054146 |
| RN13-psi-tied, inner-selected | 0.03213552 | 0.02929053 | 0.04463180 | 0.03535262 | 0.19113876 |

Primary RMSE balances configurations; the mean averages the three primary
RMSEs. L26 uses the all-grid fit and equal weighting of 200 languages from one
larger training run. RN14 improves mean/L26, not every internal comparison:
RN13 has better inner scores and K200; transformed RN16 has slightly better
outer scores but worse inner E16. Missing certifications are not baseline losses.

## Equation

For target language t:

```text
L_t = L_inf,t
    + A_t E^delta K^phi(E) n^[-alpha(E)-gamma_N*g(K)]
    + B_t E^omega K^psi(E) n^zeta s^[-beta(E)]

n = N_act/1e8; m = observed N_total/1e8
h = log(E)/log(32)
q(E) = (1-h)*q_1 + h*q_32       for alpha, beta, phi, psi
g(K) = max(log(K/12),0)/log(200/12)
r = lambda*m^rho; s = S(D_t,U_t;r)/1e9
S = D_t                                      if D_t <= U_t or r = 0
S = U_t*[1+(1-exp(-r*(D_t/U_t-1)))/r]          otherwise
```

Stored size changes only repetition; the other size terms use active size.
Use observed N_total and realized D_t, not E*N_act or D_total/K. Each holdout
has its own training-only fit. Receipt `bounds[*].name` aligns with
`selected.coordinates`; five fixed zeros in the 19-slot embedding are not
free parameters. `selected.language_coefficients` supplies L_inf/A/B.

## Evidence and limitations

- [All-law scorecard](../outputs/law_search/law_improvement_round3_v1/report/comparison.csv),
  [full metrics](../outputs/law_search/law_improvement_round3_v1/report/metrics.csv),
  [predictions](../outputs/law_search/law_improvement_round3_v1/report/predictions.parquet)
  and [comparison status](../outputs/law_search/law_improvement_round3_v1/report/gates.csv).
- RN14 coefficients/certification:
  [all-grid](../outputs/law_search/law_improvement_round3_v1/results/certify--all_grid--RN14-stored-reuse.json),
  [largest size](../outputs/law_search/law_improvement_round3_v1/results/certify--largest_N_act--RN14-stored-reuse.json),
  [E32](../outputs/law_search/law_improvement_round3_v1/results/certify--E32--RN14-stored-reuse.json),
  [K200](../outputs/law_search/law_improvement_round3_v1/results/certify--K200_common_languages--RN14-stored-reuse.json).
- [Inner selection](../outputs/law_search/law_improvement_round3_v1/selection.json),
  [plan](../outputs/law_search/law_improvement_round3_v1/plan.json) and
  [source snapshot](../outputs/law_search/law_improvement_round3_v1/source/stage1_fit/coverage_laws/).
- Round 3 certified 55/56 cells. Simpler stored-RN13's all-grid audit missed
  the unchanged KKT threshold; its L26 score is unavailable.
  [Failure receipt](../outputs/law_search/law_improvement_round3_v1/results/certify--all_grid--RN13-psi-tied-stored.json).
- Stored reuse improves the post-pass size-change diagnostic
  (0.02837132 → 0.01618371 versus active RN14), but not pre-repeat E×K error
  (0.07058470 → 0.07251509). Better global RMSE is not a mechanism test.
  [Diagnostics](../outputs/law_search/law_improvement_round3_v1/diagnostics/).
- [Expert transformation](stage1_expert_transform_results.md),
  [coverage exponents](stage1_coverage_exponents_results.md) and
  [allocation doubling](stage1_allocation_doubling_results.md) retain the
  appendix comparisons and their support/certification limits.

## Reproduction

[Main-table refitting](stage1_paper_refit.md) reproduces the fixed eight-law
panel; [analysis commands](../result_analysis/README.md) regenerate results
from saved observations/predictions. The v2 evidence profile pins paper
`aa9de18b`. Main allocation remains attributed to M6-ND; RN13 and RN14
sensitivities must keep their own labels. See [claim coverage](../result_analysis/coverage.md).

Saved fits, source snapshots and outputs are separate from Git; preserve their
bound inputs when transferring. The [cleanup record](stage1_repository_cleanup.md)
locates the archived development notes. No significance or independent-training
replication claim follows from languages, checkpoints or optimizer restarts.
