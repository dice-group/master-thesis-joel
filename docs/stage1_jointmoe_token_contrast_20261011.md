# Base JointMoE: matched total-token and target-token refits

Completed 11 October 2026. No manuscript, existing campaign, or staged files were changed.

## Result

Lower RMSE is better; both arms use the same base additive JointMoE form and transformed expert count.

| Evaluation | Total tokens D | Target tokens D_t |
|---|---:|---:|
| Largest active size | 0.08942820406726401 | 0.042409927468206134 |
| 32 experts | 0.08668110814464555 | 0.03342432063208034 |
| 200 languages, 50 calibrated targets | 0.20957298622942552 | 0.06267314334517120 |
| Mean of three holdouts | 0.12856076614711168 | 0.04616913048181922 |
| Larger-model stress, all-grid coefficients | 0.25268866954839997 | 0.24732520117778228 |

The target-exposure baseline is substantially stronger than the total-token baseline.
Against its mean 0.0461691, the selected RN12 mean 0.0331937 is approximately
28.1% lower. This is a different comparison from 34% against J0 or 59% against
adapted ATLAS; those percentages must not be reassigned to this baseline.
The target-exposure base JointMoE is distinct from the previously available
powered-sum control (mean 0.0427218) and raw-E shared-coefficient J0 (0.0502938).

## Exact comparison contract

The published additive form is

    L_t = c_t + a_t Ehat^delta_t N^(alpha_t + gamma_t log Ehat)
                + b_t Ehat^omega_t X^(beta_t + zeta_t log Ehat),
    1/Ehat = 1/[E - 1 + (1/E_start - 1/E_max)^(-1)] + 1/E_max,
    X = D or D_t.

The existing baseline uses an equivalent normalized expert coordinate and
endpoint exponent parameterization, scaled N/1e8 and X/1e9, with nine fitted
coefficients per language. Both new fits retain exactly this implementation,
including bounds and loss-floor convention. E_start=2.0732 and E_max=290.4521
are fixed at the published values used by the existing baseline: **these two
transformation parameters are not refitted**. This is a matched token-input
contrast of the existing adaptation, not a reproduction of the authors' optimizer
or an eleven-parameter unrestricted JointMoE fit.

Both arms use identical training memberships, per-language Huber objectives,
configuration weights, training-calibrated thresholds, 16 deterministic starts
with the existing escalation to 64, numerical audits and recovery rules.
The final models were selected by training objectives and numerical certification
only. All training fits finished before evaluation responses were loaded.

For D_t the wrapper copies the native five-column exposure packet, retaining
column zero and zeroing the four non-target columns. Native JointMoE uses only
the sum of these columns, so this changes precisely X and no functional terms.
Original packets and the frozen numerical source are unchanged. An independent
literal equation uses the original, unmodified columns for verification.

## Verification and scope

- All 1,300 language fits certified (650 per token convention; 200/200/50/200
  languages across size/expert/coverage/all-grid fits).
- Training and evaluation predictions agree with the independent literal equation
  within 1e-10.
- Every total-token RMSE reproduces the historical baseline within 5.6e-17.
- Focused checks passed: analytic versus finite-difference Jacobians for both
  inputs; packet immutability; identical predictions when total equals target
  exposure.
- Fit plus scoring time: 54.4 seconds with 16 workers, one numerical thread each,
  excluding input verification/import preparation. No neural training was run.
- These are the established structured development-validation splits and an
  existing developmental stress model, not a newly untouched test set. Neither
  token variant was tuned using the new evaluation scores.
- Gap-prediction and allocation-regret evaluations have not been recomputed for
  this new baseline. No claim of improved decisions follows from these RMSEs.

## Files and reproduction

Runner: `result_analysis/scaling_law_fit/jointmoe_token_contrast.py`.
Frozen source and inputs: `outputs/paper_refit/full_lbfgsb_20260926/`.
Results: `outputs/paper_refit/jointmoe_token_contrast_20261011/`.
Results contain `protocol.json`, frozen `runner.py`, 1,300 detailed `fits/*.json`,
`metrics.csv`, `comparison.csv`, `predictions.parquet`, and `verification.json`.

Run from the repository root, selecting a fresh output directory:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
conda run -n bridge-train python result_analysis/scaling_law_fit/jointmoe_token_contrast.py \
  --campaign outputs/paper_refit/full_lbfgsb_20260926 \
  --output outputs/paper_refit/jointmoe_token_contrast_rerun \
  --workers 16
```

This environment's conda launcher failed with `NoWritableEnvsDirError`; the actual
run used `/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python` directly,
with the same single-thread environment variables. Generated results are kept
under ignored `outputs/`; the runner and this report are unstaged source files.
