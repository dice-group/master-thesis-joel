# Full-grid E4 expert-coordinate validation — 2026-10-06

Status: completed; all four selected fits certified and independently verified.

This extends the completed E16 audit in `stage1_expert_E16_refit_20261006.md`.
The user authorized a matched full-grid E4 holdout with 16 local workers.
Existing E16 and E32 evaluations are retained; they are not rerun.

## Frozen protocol

- Fit on E=1,16,32 at all four sizes and K=1,12,50,200; evaluate E=4
  across the same size/coverage grid. This is 48 fitting and 16 withheld
  configurations. All 200 evaluated languages occur in fitting mixtures.
- Compare RN14-stored-reuse (raw E) with RN16-stored-reuse-ehat (learned
  transform), using the same frozen numerical source as the E16 audit.
- L-BFGS-B is primary; SLSQP is an optimizer-sensitivity check. Each law/solver
  receives 48 starts, totaling 192 fits. Raw/transformed starts share all
  17 embedded non-transformation coordinates; both solvers receive identical
  starts. Existing bounds, stationarity and certification tolerances remain.
- Calibrate the Huber threshold using fitting data only, with the existing
  weighted-LS/MAD and M2/M6-ND anchor routine. Share this threshold across both
  candidate laws and solvers. Candidate-law ridge penalties are zero;
  calibration anchor settings are unchanged.
- Select by converged fitting objective, then start index; seal results before
  held-out scoring. Retain every failed start and report near-optimal restart
  sensitivity at relative objective tolerances 1e-6, 1e-5 and 1e-4.
- Use configuration-balanced RMSE, plus descriptive size/coverage breakdowns.
  Compare predictions against independent equation replay and verify the
  numerical selection and configuration weights.
- Developmental validation on existing training runs, not a blind test or
  independent training-seed replication. No manuscript changes or automatic
  law selection are part of this run.

## Execution and artifacts

Local login4, maximum 16 subprocesses with one numerical thread each.
Fresh preflight: 192 available CPU affinity entries; system load approximately
2.9. Per-task timeout 20 minutes; conservative total fitting guard 4 core-hours.
No GPU training or Slurm submission.

Run directory: `outputs/paper_refit/expert_E4_audit_20261006/`.
Use the bridge-train Python interpreter for these sequential commands:

```sh
python outputs/paper_refit/expert_E4_audit_20261006/run_local.py prepare
python outputs/paper_refit/expert_E4_audit_20261006/run_local.py calibrate
python outputs/paper_refit/expert_E4_audit_20261006/run_local.py seal
python outputs/paper_refit/expert_E4_audit_20261006/run_local.py run
python outputs/paper_refit/expert_E4_audit_20261006/score_results.py
python outputs/paper_refit/expert_E4_audit_20261006/verify_results.py
```

Training-only Huber threshold: **0.09411034915048348**. All M0, M2 and
M6-ND calibration fits certified. The split contains 19,725 fitting and
6,575 evaluation language/endpoint observations. The 52-task plan (48 fit
shards plus four certification tasks) and all initializations were sealed
before candidate fitting.

## Results

Configuration-balanced E4 RMSE (lower is better):

| Optimizer | Raw E (RN14) | Transformed E (RN16) | Relative reduction |
|---|---:|---:|---:|
| L-BFGS-B, primary | 0.02679793 | 0.02210684 | 17.5% |
| SLSQP, sensitivity | 0.02679793 | 0.02163504 | 19.3% |

The primary transformed fit improves RMSE within each of the four size groups
and within K=1,50,200; it is slightly worse within K=12 (0.01827 versus
0.01765). These are descriptive breakdowns, not independent replications.

Together with the retained primary-optimizer results:

| Expert-count holdout | Raw E | Transformed E | Interpretation |
|---|---:|---:|---|
| E4, train E1/16/32 | 0.02680 | 0.02211 | Interpolation; transformed improves 17.5% |
| E16, train E1/4/32 | 0.02357 | 0.02329 | Interpolation; transformed improves 1.2% |
| E32, train E1/4/16 | 0.02587 | 0.02613 | Extrapolation; transformed worsens 1.0% |

Thus the dedicated full-grid interpolation checks favor the transformed law.
The new evidence does not support describing it as generally worse at unseen
expert counts. Its advantage is not uniform across evaluation regimes, and
its numerical identifiability remains weaker than the raw law's. The older
auxiliary E16 result (training only E1/4) addresses a different, more restricted
extrapolation problem; it should not replace these full-grid comparisons.

## Numerical sensitivity and verification

- All four selected fits passed joint certification, independent equation
  replay (maximum discrepancy 2.22e-15), and original-coordinate stationarity
  checks (maximum residual 3.15e-9). Training-only selection, frozen hashes,
  disjoint trajectories, and equal configuration weights were verified.
- 179/192 starts converged successfully. All 13 unsuccessful starts are
  retained; none had a meaningfully lower training objective than the
  selected accepted fit.
- The raw law agrees across solvers to 1.50e-8 in held-out predictions.
  Transformed-law training predictions agree to 1.89e-8, but held-out
  predictions differ by up to 0.01261. Nearly identical training objectives
  therefore do not uniquely determine transformed-law interpolation.
- Among converged starts within 1e-6 relative objective difference of the
  selected fit, raw RMSE remains 0.02679793. Transformed RMSE ranges from
  0.02206613 to 0.02350621 for L-BFGS-B (15 starts), and 0.02163504 to
  0.02349795 for SLSQP (9 starts). All these near-best transformed fits improve
  on raw E4 RMSE. These ranges describe numerical restart sensitivity,
  not statistical confidence intervals or training-seed uncertainty.

The calibration and fitting stages took 7.81 and 3.57 minutes respectively
(11.39 minutes combined), using 0.961 CPU core-hours in total. This excludes
preparation and scoring overhead. Candidate fitting used at most 16 workers.

## Evidence and follow-up

Canonical outputs under the run directory:

- `protocol.json`, `plan.json`, `fit_completion.json`: frozen inputs,
  initializations, selected-result hashes and execution receipts.
- `report/metrics.csv`, `report/restart_sensitivity.csv`: selected fits and
  restart sensitivity.
- `report/expert_holdout_comparison.csv`: E4/E16/E32 primary comparison.
- `report/axis_metrics.csv`, `report/configuration_metrics.csv`: descriptive
  size/coverage and individual-configuration errors.
- `report/verification.json`, `final_verification.json`: independent replay,
  weighting, selection, source-parity and resource checks.
- `report/predictions.parquet`, `report/selected_coefficients.json`: exact
  predictions and fitted coefficients.

The manuscript was not changed. The next targeted paper update can add the
E4 row to the expert-coordinate table and revise the interpretation to reflect
improved interpolation with persistent transformed-law sensitivity. These
checks are developmental validation on existing runs, not independent evidence
from new model training or a blind test of functional-form selection.
