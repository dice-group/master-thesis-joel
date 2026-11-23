# Selected scaling law (v1)

Coefficients and held-out predictions of the repetition-aware joint law
(`RN12-stored-common-K`, 12 shared and 3 per-language coefficients), copied
unchanged from the paper supplement so that the analyses need no private submodule.

| File | Contents |
|---|---|
| `selected_law_coefficients.json` | Four certified fits (`all_grid` and the three held-out configurations): shared coefficients, bounds, per-language coefficients |
| `selected_validation_predictions.csv` | 18,939 held-out predictions of the three holdout fits |

Predictions use the equation oracle in
`src/multilingual_megatron/experiments/studies/stage1_fit/coverage_laws/replay.py`.
