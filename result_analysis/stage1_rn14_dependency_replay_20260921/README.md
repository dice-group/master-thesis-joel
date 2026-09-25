# RN14 dependency audit and saved-coefficient replay

Current entry point, 25 September 2026: the manuscript now uses RN14-stored-reuse
as its final loss predictor. The report and protocol below retain the
21 September development decisions. Their numerical composition, policy, and
allocation comparisons remain relevant; their earlier selected/exploratory
labels are historical. The fitted 2.70x allocation illustration still belongs
to M6-ND, not RN14. See the [analysis index](../../docs/stage1_analysis_index.md).

Date: 2026-09-21. The manuscript is unchanged. RN14-stored-reuse is an
exploratory predictor; RN13-psi-tied remains the inner-selected procedure.

The [protocol](PROTOCOL.md) fixes the comparisons before recomputation.
Detailed outputs are in
[`outputs/stage1_rn14_dependency_replay_20260921`](../../outputs/stage1_rn14_dependency_replay_20260921/).
The numerical assessment is [REPORT.md](REPORT.md).

## Claim dependencies

References below refer to the current paper's `my_content.tex` and
`my_appendix.tex`; no source text or asset is replaced by this audit.

| Existing claim | Dependency | Treatment |
|---|---|---|
| Main multilingual response and alternative-K12 attenuation | Observed losses and matched-exposure interpolation | Retain; not a fitted-law result |
| 0.4B-cap observed allocation reversal; 1.70e18 to 2.75e18 crossover | Observed common-12 curves | Retain; independent of which law predicts best |
| Mean preservation at 1.92x versus all-language preservation at 2.32x; 18/50 preserved at the mean point | Observed language-level curves | Retain; not a law prediction |
| Main validation RMSE table | Specific fitted law and split | Keep model identities; new rows belong to the exploratory comparison |
| Composition contrast RMSE 0.01300 versus 0.01708 | M6-ND/M5-ND, three retained fits and three seeds | Replay with each new law and side-release inventories; do not transfer the original composition claim |
| 8/8 K200 configuration choices under 0.4B | Saved endpoint predictions, common-12, eight knots | Repeat exact estimator; report direct-coefficient variant separately |
| Maximum primary allocation regret 0.0039; all sensitivities below 0.01 | K200-held-out fits, common-50/common-12, 81 budgets, three caps/interpolators | Repeat original estimator and check historical score parity |
| Fitted E32-to-E16 switch delayed 2.70x at 5.1B | E32-held-out M6-ND fit, continuous active size and long-token extrapolation | Recompute every new-law switch; retain support/extrapolation flags |
| Largest-size multilingual-interaction calibration | Held-out contrast diagnostic | Preserve the adverse round-3 result alongside any allocation improvements |

## Inputs and scope

The sibling checkout's `docs/stage1_best_law_handover.md` supplies the new
equation, coefficients, prediction receipts, and selection history. Existing
paper evidence supplies the exact historical estimators. The composition
release's own unigram-count receipts supply **unique** token inventories;
physical repeated-token counts and main-grid inventories are not substitutes.

The replay performs no training, neural evaluation, scaling-law refit, or
coefficient selection. Numerical minimization chooses active size under a cap
using fixed coefficients. Reconstruction of the historical observed smoothing
reference retains its saved penalty without retuning.

## Reproduction

Use the `bridge-train` environment. Pass explicit roots to avoid introducing
machine-specific paths into the implementation:

```bash
python result_analysis/stage1_rn14_dependency_replay_20260921/replay.py \
  --campaign /path/to/simpler_law/outputs/law_search/law_improvement_round3_v1 \
  --scoring /path/to/simpler_law/outputs/law_search/law_search_v1/scoring \
  --evidence /path/to/paper/build/conference_revision_20260920/evidence_package/evidence \
  --composition-original /path/to/main/result_analysis/stage1_language_composition_v1 \
  --fitted-source outputs/result1_fitted_weights_10b_1e23_20260915 \
  --paper external/research/master_thesis/stage1_paper_naacl2027_scaling_laws \
  --output outputs/stage1_rn14_dependency_replay_20260921
```

Use `--stage core` for composition and observed-support decision checks;
`--stage continuous` for the separate fitted-curve illustration. Original
bundles remain immutable. Receipts bind inputs and verify manuscript hashes.
