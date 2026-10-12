# Zero-ridge sensitivity refit — 2026-10-05

Status: completed. All 12 fits passed certification; the manuscript is unchanged.

The author requested 16 local workers to refit the appendix ablations without
regularization. This is a sensitivity analysis, not automatic manuscript adoption.

## Matched protocol

- Models: M5-ND (size–data + coverage), M6 (composition without size–data),
  M6-ND (size–data + composition).
- Folds: largest active size, E=32, K=200 on previously fitted languages,
  and all-grid fitting for the larger-model evaluation: 12 fits total.
- Frozen inputs: `outputs/paper_refit/full_20260926_inputs/manifest.json`.
- Same training-only Huber calibration, configuration weights, language-specific
  constraints, parameter bounds, 48 initializations, L-BFGS-B policy, and
  training-objective-only start selection as the existing full-paper refit.
- Only scientific change: ridge strength set to zero. Original calibration
  packets remain unchanged; the override is explicit in each fit receipt.
- Preserve the existing direct joint-fit audit, stationarity and independent
  equation-replay checks. Failed certification is reported, not relaxed.
- Score validation and larger-model populations only after fitting. These retain
  their existing development/validation status; this is not a new blind test.

## Execution and artifacts

`outputs/paper_refit/zero_ridge_20261005/` contains frozen numerical source and
input snapshots, `plan.json`, the local orchestrator, per-start results and
per-task receipts. Preparation verifies identical starts, bounds and weights,
and exactly zero penalty/gradient at all starts.

Local execution is explicitly requested by the author: maximum 16 subprocesses,
one numerical-library thread each, and 20 minutes per task. The existing
Slurm-only production worker and its guard are unchanged; the separate local
orchestrator uses the same numerical API and records its actual host/process.
No original fit artifacts or paper files are overwritten.

Invocation (bridge-train interpreter):

```sh
python outputs/paper_refit/zero_ridge_20261005/run_local.py run
```

Compare with the regularized L-BFGS-B receipts in
`outputs/paper_refit/full_lbfgsb_20260926/recovery/v2/report/` on identical
populations. Historical manuscript values may come from earlier campaigns;
keep that comparison separate from the matched optimizer sensitivity.

Before adopting unregularized composition fits, recompute any affected allocation
surfaces and composition diagnostics. The final repetition-aware law and core
law already use zero ridge and are not refitted here.

## Results

All **576/576 starts converged**, and all **12/12 fits passed** the joint-fit
and independent-equation audits. For every fit, all 48 starts agree with the
selected training objective within the existing relative tolerance of 1e-6.
Effective endpoint exponents remain positive. No additional restarts, modified
bounds, relaxed tolerances, or outcome-based tuning were needed.

Mean configuration-balanced RMSE across the three primary validation folds:

| Model | Ridge 0.01 | No ridge | Relative change |
|---|---:|---:|---:|
| M5-ND | 0.03696164 | 0.03694940 | -0.033% |
| M6 | 0.04963000 | 0.04956421 | -0.133% |
| M6-ND | 0.03630928 | 0.03629635 | -0.036% |

Larger-model RMSE (all-grid fits):

| Model | Ridge 0.01 | No ridge |
|---|---:|---:|
| M5-ND | 0.31586261 | 0.31580180 |
| M6 | 0.28025591 | 0.28033128 |
| M6-ND | 0.31540803 | 0.31537247 |

The campaign used at most 16 workers and took approximately 4.8 minutes
for fitting/certification (summed task wall time 1.09
hours, not measured CPU time). All 58,767 scored prediction rows match the
regularized comparison populations and targets exactly. Equation replay agrees
to at most 2.7e-15.

**Interpretation:** zero ridge is numerically stable under the current fitting
procedure. Prediction differences are negligible: mean primary RMSE changes by
less than 0.14% for every model, with small mixed changes on individual folds.
This supports simplifying the fitting objective; it is not evidence of a
meaningful predictive improvement. The size–coverage ablation remains a 29.3%
reduction on the K=200 fold relative to J0-ND.

The regularized comparison is the current certified L-BFGS-B campaign, whose
scores also reproduce the manuscript ablation rows. The numerical source differs
from its initial snapshot only by an optional tighter audit-ftol capability,
which was not activated here. Source and input hashes were checked again at
completion.

### Evidence and adoption boundary

- `report/comparison.csv`: every fold and larger-model comparison.
- `report/summary.csv`: primary mean and all-grid larger-model scores.
- `report/diagnostics.json`: certification, stationarity and replay diagnostics.
- `report/predictions.parquet`: independently replayed predictions.
- `results/144.json` through `results/155.json`: selected coefficients,
  language coefficients, all 48 starts and the joint audit for each fit.
- `completion.json`: completion counts, timing and integrity checks.

No paper text, tables, figures, original results or Overleaf files changed.
Before adopting these coefficients, regenerate the composition contrasts and
allocation/regret analyses that depend on M6-ND; similar loss RMSE alone does
not establish identical allocation thresholds. The measured RQ1/RQ3 results
and final repetition-aware law are unaffected by this refit.
