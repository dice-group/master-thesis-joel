# Expert-count E16 stability and holdout audit — 2026-10-06

Status: completed. All eight selected fits certified and independently verified.
The full-grid result changes the interpretation of the earlier E16 comparison:
the learned transformation slightly improves RMSE on the new full-grid holdout.

## Question and scope

The appendix's transformed-expert RMSE of 0.07197 is reproducible from the
selected current fit, but saved restarts give materially different E16
predictions at nearly equal training objectives. The historical 0.055167
belongs to an earlier numerical procedure and is not disproved by the new
score. See `stage1_jointmoe_code_audit_20261006.md` for the discovery and evidence.

This audit separates two questions:

1. Repeat the existing auxiliary split: train on A/B/C × E1/4 × K1/12/50;
   score A/B/C × E16 × K1/12/50 (18/9 configurations; 2,268/1,134 observations).
2. New full-grid E16 holdout: train on E1/4/32 across all four active sizes and
   K1/12/50/200; score E16 on the same size/coverage grid
   (48/16 configurations; 19,725/6,575 observations).

Both are developmental validation, not new blind tests or independent neural
training runs. The first extrapolates from two expert counts; the second has
training expert counts below and above the withheld value.

## Frozen comparison

- Raw RN14-stored-reuse versus learned-transform RN16-stored-reuse-ehat.
- L-BFGS-B and SLSQP with identical individual bounds and no coupled positivity
  constraints: eight law/fold/solver cells, 48 starts each (384 starts).
- Existing frozen paper numerical implementation. The existing calibration
  worker is additionally copied because the original fitting-only snapshot
  excludes it; source hashes are sealed before launching fitted-law tasks.
- Auxiliary split reuses its exact training-only Huber calibration and historical
  initializations. The new split uses the existing M0 weighted-least-squares/MAD
  calibration and M2/M6-ND training-only anchor procedure. Its threshold is shared
  by all compared laws/solvers. Candidate RN14/RN16 penalties are zero; the
  inherited anchor-calibration procedure is unchanged.
- Full-grid raw/transformed starts share the same first 17 embedded coordinates;
  only the two transformation coordinates differ. Each solver receives identical
  starts. Auxiliary starts reproduce the prior 48-start design exactly.
- Select only by converged training objective, then start index. Score only after
  all fitting and certification receipts are sealed. No held-out selection of a
  favorable restart or choice between solvers.
- Retain original-coordinate KKT, direct joint-fit audit, and independent equation
  replay checks with existing thresholds. Record all failures without treating
  them as evidence against a functional form.
- Report restart sensitivity at relative training-objective tolerances of
  1e-6, 1e-5 and 1e-4. These are numerical neighborhoods, not confidence intervals.

## Execution

Authorized local execution on login4: at most **16 subprocesses**, one numerical
thread each; 20-minute per-task limit. Expected 1–2 core-hours, conservative
4-core-hour diagnostic budget. No GPU training, Slurm submission or modification
of original results. CPU time and summed task elapsed time are recorded separately.

Artifacts: `outputs/paper_refit/expert_E16_audit_20261006/`.

Commands through the bridge-train interpreter:

```sh
python outputs/paper_refit/expert_E16_audit_20261006/run_local.py prepare
python outputs/paper_refit/expert_E16_audit_20261006/run_local.py calibrate
python outputs/paper_refit/expert_E16_audit_20261006/run_local.py seal
python outputs/paper_refit/expert_E16_audit_20261006/run_local.py run
```

## Results

Configuration-balanced held-out RMSE; each optimizer selects by its training
objective only:

| Split | Optimizer | Raw E | Learned transformed E |
|---|---|---:|---:|
| Original auxiliary: train E1/4 | L-BFGS-B | 0.03455175 | 0.07197025 |
| Original auxiliary: train E1/4 | SLSQP | 0.03465453 | 0.06227335 |
| Full grid: train E1/4/32 | L-BFGS-B | 0.02357458 | 0.02328894 |
| Full grid: train E1/4/32 | SLSQP | 0.02357458 | 0.02278893 |

The original L-BFGS-B results reproduce. The historical 0.055167 was not
reproduced from its original coefficients because that campaign's raw receipts
are absent here; it remains a historical result, not an invalid number.

On the full-grid holdout, the learned transform reduces RMSE by approximately
1.21% under L-BFGS-B and 3.33% under SLSQP. These are point comparisons, not
statistical significance claims. Do not choose SLSQP retrospectively because
its held-out score is lower; the current paper procedure is L-BFGS-B.

### Stability and interpretation

For the transformed auxiliary fit, the two solvers attain training objectives
equal to about 1e-13 relative precision and training predictions differing by
at most 5.23e-8, yet individual E16 predictions differ by up to 0.26534. Across
converged starts within 0.01% of the best training objective, auxiliary RMSE
ranges from 0.02966–0.08202 (L-BFGS-B) and 0.02937–0.07053 (SLSQP).
This is strong numerical evidence that E1/4 training support does not determine
the extrapolated transformed-expert response.

The full-grid transformed fit is much more stable but still not uniquely
determined off training support. The two solvers produce training predictions
within 4.34e-8 and objectives within 1.4e-14 relative difference, while their
held-out predictions differ by up to 0.00996. Among starts within 1e-6 relative
training-objective gap, RMSE ranges are 0.02309–0.02329 for L-BFGS-B and
0.02279–0.02307 for SLSQP. In contrast, the full-grid raw-law RMSE agrees across
the two solvers to 3e-10, with near-best starts also agreeing closely.

Three training expert counts better constrain the response than two, but the
two learned transformation parameters remain weakly identified separately from
the exponent levels/slopes. This diagnostic is about predictive stability;
do not interpret fitted saturation constants mechanistically.

**Consequence for the paper:** the existing auxiliary numbers are accurate, but
they must not justify an unqualified claim that transformed E predicts E16
worse. The full-grid check favors the transformed version slightly. Retaining
raw E can be justified as a parsimonious, more stable parameterization with a
small prediction trade-off, while reporting the transformed variant's gain.
Do not silently substitute full-grid numbers for auxiliary numbers without
changing the split description. No manuscript edits were made by this audit.

## Verification and resource use

- Eight of eight selected fits passed the existing joint optimization,
  stationarity and independent prediction checks. All have positive effective
  exponents at the recorded endpoints.
- 362/384 starts met the stationarity criterion. The 22 other starts remain
  archived; no failed start found an objective meaningfully below the selected
  accepted fit under the unchanged 1e-6 relative-objective guard.
- Freshly recomputed stationarity is at most 6.26e-9 (threshold 1e-8).
  Independent held-out prediction replay agrees within 2.23e-15
  (threshold 1e-10). Recomputed training objectives and the training-only
  selection rule match the saved records.
- Fitting/evaluation configuration sets are disjoint; each fitting
  configuration has identical total weight. Original auxiliary starts reproduce
  exactly; full-grid raw/transformed shared starting coordinates are identical.
- New training-only Huber threshold: 0.1261293078150952; auxiliary threshold
  unchanged at 0.07007636954782755. Calibration selected fits all certify;
  one of its M2 starts failed the unchanged inner-solver check and was retained.
- Measured fitting/certification CPU time: 0.906 core-hours; calibration:
  0.114 core-hours; total approximately **1.02 core-hours**, excluding minor
  startup/scoring overhead. Parallel fitting took **3.91 minutes** with at most
  16 single-threaded workers. Sequential calibration took **6.88 minutes**.

Key artifacts under the run directory:

- `protocol.json`, `plan.json`: frozen inputs, membership, starts, source hashes.
- `fit_completion.json`: result hashes sealed before scoring, CPU/elapsed times.
- `report/metrics.csv`: all eight comparisons and successful-start counts.
- `report/restart_sensitivity.csv`, `report/restart_metrics.csv`: all scored
  converged starts and predeclared near-objective neighborhoods.
- `report/verification.json`, `report/solver_prediction_comparison.json`:
  independent replay, fresh stationarity and solver comparison.
- `report/selected_coefficients.json`, `report/expert_shapes.json`:
  exact selected fits and expert-coordinate diagnostics.
- `report/failed_starts.json`: retained numerical failures.
- `report/predictions.parquet`: 30,836 selected-fit evaluation predictions.

No GPU training, full-paper refit, changes to original fit artifacts, or automatic
paper-law selection occurred.
