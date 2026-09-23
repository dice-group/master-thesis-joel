# Stage 1 A–D analysis status

Status date: 2026-07-31

Scope: the fixed-LR release at that date. For current paper results, see
[analysis coverage](../result_analysis/coverage.md).

This document records the current scientific-analysis state outside the sealed
`stage1_abcd_v1` data release. It supersedes that release only as a status
pointer; it does not modify or reinterpret the release itself.

## Evidence sequence

| Step | Current state | Evidence |
|---|---|---|
| Central A–D release | Sealed and analysis-ready | `result_analysis/stage1_abcd_v1/` |
| Frozen A/B model tested on untouched C/D | Complete | `result_analysis/stage1_abcd_analysis_outputs/scaling_fit/frozen_cd_m1_score.json` |
| A–D thesis-form refit | Complete, exploratory | `result_analysis/stage1_abcd_analysis_outputs/scaling_fit/exploratory_ad_thesis_fit.json` |
| Structured-holdout hardening | Complete, exploratory | `result_analysis/stage1_abcd_analysis_outputs/scaling_fit/structured_holdout_validation.json` |
| Mechanism-led deep analysis | Complete | `docs/stage1_abcd_deep_analysis_report.md` and `result_analysis/stage1_abcd_deep_analysis_outputs/analysis_manifest.json` |
| Confirmatory extension runs | Not scheduled | A new versioned and predeclared protocol is required before launch. |

The release README records
`pending_frozen_cd_m1_score_then_locked_ad_refit` because that was the correct
state when the release was sealed. The receipts above are later, additive
evidence. Do not edit the sealed release to make its historical status appear
current.

## Frozen C/D score

The frozen receipt has schema `stage1_cd_frozen_score/v1`, was recorded at
`2026-07-30T11:27:49.524959+00:00`, and reports
`real_C_and_D_scored_with_frozen_A_B_model`. It contains real C/D outcomes,
uses no synthetic inputs, and did not refit coefficients.

| Slice | Trajectories | Rows | Weighted RMSE |
|---|---:|---:|---:|
| C | 16 | 7,364 | 0.083562 |
| D | 16 | 7,364 | 0.105152 |
| C and D combined | 32 | 14,728 | 0.094972 |

The combined mean error recorded by the receipt is `-0.049602`. Unfavorable
scores are retained as valid out-of-sample evidence. The frozen receipt, its
recorded source hashes, and its predecessor freeze receipt define the
confirmatory evidence; later fits must not replace them.

## Exploratory A–D fit

The A–D receipt was recorded at
`2026-07-30T11:29:23.101590+00:00`. It uses 64 training trajectories, 400
readouts, and 26,300 trained-language observations. Because the final thesis
equation was fitted after observing A–D outcomes, this result is exploratory.

| Candidate | Mean structured-holdout RMSE | Decision |
|---|---:|---|
| Thesis main effects | 0.042770 | Selected |
| Thesis full interactions | 0.042892 | Not retained |

The predeclared selection rule chooses the simpler nested model when its mean
trajectory-balanced structured-holdout RMSE is within 5% of the best
candidate. The two candidates are therefore practically tied under this rule;
the result does not establish that interaction terms are absent.

## Hardened structured-holdout analysis

The primary six holdout scores reproduce the predecessor receipt within
`1e-7`. The five expert, language-count, and largest-model views have zero
train/test trajectory overlap; the terminal-token view intentionally retains
earlier checkpoints from the same 64 trajectories and is labelled a dependent
horizon diagnostic.

The paired 2,000-replicate trajectory-cluster bootstrap gives a conditional
95% interval of `[-0.000693, 0.000920]` for mean
full-interaction-minus-main-effects RMSE around the observed difference
`0.000122`. Main effects remain selected under non-embedding active parameters
and Huber loss. All full and holdout optimizers succeeded with no boundary
hits. The hardest primary axis is the largest model-size ladder D
(`0.056021`); K200 is close (`0.054448`), and E16 is easiest (`0.027928`).

These intervals condition on the fitted split models and sampled design
trajectories. They exclude fit-reestimation and training-seed variability and
therefore do not support seed-general uncertainty.

## Mechanism-led deep analysis

The final deep-analysis notebook was executed end to end with the `merlin`
Conda Python kernel: all 11 code cells have sequential execution counts and no
error outputs. The schema-v2 bundle contains 27 tables, 8 figures, and 43
scientific artifacts. Its manifest SHA-256 is
`79134af0f8c12faecf5bccb16b40b6280d5b017b7f89e661c501a90968628a68`.
Cache validation passed against the implementation, source, receipt, and
artifact hashes. The focused test suite passes 12/12 tests, and Ruff passes.

## Evidence labels

Every table, figure, and written conclusion derived after the frozen C/D score
must use one of these labels:

- **Frozen evidence** — a result computed by the sealed A/B model on untouched
  C/D outcomes and preserved in the frozen score receipt.
- **Exploratory association** — a post-outcome A–D fit, subgroup contrast,
  routing association, matched-exposure analysis, or other analysis not
  protected by the frozen test.
- **Descriptive systems result** — an observed runtime, memory, MFU, queue,
  board-energy, or physical-compute summary without a causal claim.
- **Proposed confirmation** — a hypothesis or experiment that requires a new,
  versioned protocol and independent runs.

## Immutable release boundary

- Treat `result_analysis/stage1_abcd_v1/` as read-only. New notebooks, receipts,
  tables, figures, and manifests belong outside it.
- Use actual consumed tokens and exact realized target-language exposure where
  available. Do not substitute nominal token labels.
- Treat the 64 trajectories as the independent experimental units. Languages
  and checkpoints are nested repeated measurements; recovery copies are not
  replicates.
- K1 zero-shot evaluation is a separate analysis. Do not compare its 199
  untrained languages with the trained-language cohorts of K12, K50, or K200
  as though they shared the same estimand.
- Logical readout compute attribution is non-additive. Use unique physical
  compute tables for study totals.
- Board-energy telemetry is not facility energy.
- Exact repetition analyses are restricted to the 74 languages with exact
  unique-token inventories. Treat the other 126 inventories as censored.

## Claim boundary

The current data support the frozen C/D predictive score, descriptive
learning and systems summaries, and explicitly exploratory analyses of
multilingual capacity pressure, expert gains, language heterogeneity, routing,
repetition, and observed-support Pareto frontiers.

Without new independent seeds or interventions, they do not support
seed-general uncertainty, causal transfer claims, a universal compute-optimal
law, arbitrary expert-identity alignment across runs, facility-energy claims,
or inference and KV-cache conclusions.

The mechanism-led notebook and its output manifest are the presentation layer
for the current analysis. Any paper or thesis claim should link to a generated
table or figure and repeat its evidence label. The structured-holdout receipt
and report are the presentation layer for scaling-law form selection.
