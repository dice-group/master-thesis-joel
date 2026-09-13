# Compact scaling-law screen

This package preserves the completed comparison of three restricted scaling
laws. It reuses the existing fitter, parameter bounds, regularization, and scoring
code. No new fit or training run is needed to preserve these results.

## Models and decision

With n = N_act / 10^8 and d_t = D_t / 10^9:

    S8: L_t = c_t + A_t E^delta K^(phi + theta log E) n^(-alpha)
                   + B_t E^omega K^psi n^zeta d_t^(-beta)
    S7-no-ND: zeta = 0
    S7-no-EK: theta = 0

S8 has eight shared coordinates; the restrictions have seven. Every fitted
language retains three training-only coefficients. Endpoint coordinates
phi_E1/phi_E32 preserve the original bounds and exact chain-rule gradient.

| Model | Shared coordinates | Mean RMSE across three folds |
|---|---:|---:|
| Historical full M6-ND | 15 | 0.036309 |
| Historical coverage-only M5-ND | 12 | 0.036962 |
| S8 | 8 | 0.043814 |
| S7-no-ND | 7 | 0.055140 |
| S7-no-EK | 7 | 0.043690 |

S8 is 20.67% worse than the full law. Within this restricted family, removing the
explicit E×K exponent changes mean RMSE by −0.28%, while removing size–data
coupling worsens it by 25.85%. This does not establish that E×K interactions are
unnecessary in richer laws or alter the directly measured interaction.

All compact candidates beat the 42 certified published-form variants on the
three primary folds. They do not beat the strongest original controls or resolve
the retained endpoint extrapolation failure. Shared-versus-language-local
parameter pooling differs between comparator families, so these are comparisons
of complete predictors, not isolated equation shapes. Keep the full law; this
screen does not justify replacing it.

## Ownership and inputs

- `simplification_model.py`: restrictions, mapped gradients, predictions, and
  independent joint-optimizer checks.
- `simplification_campaign.py`: frozen preparation and bounded CPU workers.
- `simplification_reporting.py`: complete scorecard; no law selection.
- `configs/stage1_fit/simplification_v1.json`: runtime profile and input paths.
- `tests/test_stage1_simplification.py`: twelve scientific invariant checks,
  included in the existing Stage 1 science suite.

The modules live in
`src/multilingual_megatron/experiments/thesis/stage1_fit/`.
The [engineering contract](engineering_contract.md) keeps this work outside the
training pipeline. Cluster settings are in the profile.

Inputs come from the frozen repetition/ablation campaigns referenced by that
profile. The completed screen is at `result_analysis/stage1_simplification_v1/`.
Its sealed plan binds packets, source snapshots, starts, environment, comparators,
and execution script. The existing L26 forecasts are retained diagnostics;
this package makes no changes to the separate L26 evaluation work.

## Protocol and reproduction

Three whole-configuration folds each have 48 fitting and 16 scoring configurations.
The K200 fold scores common50. Preserve target exposures, trajectory weights,
Huber loss, nuisance constraints, and mapped regularization. Choose the lowest
successful training objective among 24 deterministic starts per law/fold.
Workers only load their training packet; scoring is separate.

This is post-observation model development. Folds and endpoint outcomes were
already inspected. Neither the three folds nor language/readout rows are
independent training replications.

From the repository root in the `bridge-train` environment:

```bash
PYTHONPATH=src:. conda run -n bridge-train python -m unittest tests.test_stage1_simplification
```

The canonical CLI is
`python -m multilingual_megatron.experiments.thesis.stage1_fit.simplification_campaign`.
It provides `prepare --profile PATH`, `worker --plan PATH --task INDEX`, and
`report --plan PATH`. Preparation and reporting require new destinations;
completed workers cannot be rerun. Workers require a one-core Slurm allocation.
The retained submission and its lock are historical evidence and must not be
reused. Use the configured interpreter if the conda wrapper is unavailable.

Keep `plan.json`, `source/`, `packets/`, `attempts/`, `cells/`, and
`report/` together. Bulk evidence stays outside Git. The report preserves all
starts, all 51 original comparators, separately labeled repetition candidates,
per-horizon errors, and domain-invalid endpoint predictions.

## Verification and preservation — 13 September 2026

All twelve tests passed. A report-only replay reproduced five CSV tables
byte-for-byte and predictions exactly. Retained input/output bindings verified,
and all three source modules match the frozen campaign snapshot.

Independent explicit-equation recomputation checked all 18 candidate cases and
306 original comparator entries, including incomplete endpoints. Maximum
prediction discrepancy was 1.78e-15 nats; maximum RMSE discrepancy was 2.50e-16.
All nine fits passed their original gates: 204 of 216 starts succeeded, with the
12 original BVLS failures preserved. No retry or new optimization was performed.

The complete original report, historical resource accounting, and earlier
conceptual audit are preserved in
`outputs/paper_artifacts/stage1_simplification_before_staging_20260913/`.
This guide is the maintained summary; numerical reports and independent-review
artifacts remain under the completed screen directory.
