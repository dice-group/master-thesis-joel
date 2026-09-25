# Coverage-dependent size and data exponents

## Result

Keep RN14-stored-reuse with coverage in the size exponent only. The registered
inner comparison selects it, and the completed comparisons show no useful
primary-mean gain from moving, sharing or adding the data-side interaction.
This supports the asymmetric form empirically, not a universal mechanism.

| Variant | Shared parameters | Largest active size | E32 | K200/common50 | Mean RMSE | L26 all-grid |
|---|---:|---:|---:|---:|---:|---:|
| RN14, size-only | 14 | 0.029124 | 0.025870 | 0.044964 | 0.033320 | 0.172799 |
| Data-only | 14 | 0.030335 | 0.026015 | 0.045452 | 0.033934 | 0.172860 |
| Shared size/data effect | 14 | 0.029954 | 0.026034 | 0.045474 | 0.033821 | 0.172769 |
| Separate size/data effects | 15 | unavailable | 0.025873 | 0.044977 | unavailable | 0.172829 |

All forms have three additional coefficients per language. Data-only and shared
effects worsen mean RMSE by 1.84% and 1.50%. The shared-effect L26 gain is
0.000030 nats; it is a numerical difference, not a significance result.

## Inner comparison and interpretation

| Variant | Size C | E16 | K50 | Terminal, diagnostic |
|---|---:|---:|---:|---:|
| RN14 | 0.031892093 | 0.034551759 | 0.032902176 | 0.021955124 |
| Data-only | 0.032886196 | 0.034540578 | 0.032902176 | 0.021390347 |
| Shared effect | 0.032978594 | 0.035066923 | 0.032902174 | 0.021121754 |
| Separate effects | 0.032614686 | 0.034472274 | 0.032902176 | 0.021670068 |

Only the first three views select. Inner K50 trains on K<=12, so the coverage
slopes are fixed to zero there; nearly equal scores do not identify their
effect at larger K. All-grid separate effects give gamma_N=-0.01682288 and
gamma_D=+0.00070803, but inner E16 gives -0.00350254 and +0.01342652.
Coefficients vary across folds and trade off with repetition; their sizes
alone do not measure data versus capacity importance. The
[doubling analysis](stage1_allocation_doubling_results.md) compares full predicted gains.

## Certification limit

31/32 cells certified. The separate-effects largest-size fit failed the direct
audit: physical KKT 2.22494e-8 exceeds the unchanged 1e-8 threshold despite
objective agreement. Tightening direct-optimizer ftol to 1e-14 and 1e-16 did
not recover certification. No scores were released for that cell; its mean
ranking remains unknown. The agreed decision was to stop this optional recovery,
not relax the threshold.

All four all-grid fits are certified and usable for the doubling diagnostic.
No new significance test was performed. Outer/L26 outcomes were already known
during broader development, and languages/checkpoints are not training replicates.

## Reproduce and inspect

All forms use the same packets, weights, zero ridge, 48 starts and numerical
checks. The [frozen protocol](stage1_coverage_exponents_protocol.md) contains the
equations, restrictions, starts and selection rule; it stays unchanged because
the saved plan verifies its checksum. Use the [ablation workflow](stage1_coverage_laws_v1.md)
with `configs/stage1_fit/coverage_exponents_v1.json` and a new output root.

- [Campaign and source](../outputs/law_search/coverage_exponents_v1/),
  [selection](../outputs/law_search/coverage_exponents_v1/selection.json),
  [comparison](../outputs/law_search/coverage_exponents_v1/report/comparison.csv),
  [paired scores](../outputs/law_search/coverage_exponents_v1/report/paired_ablation.csv)
  and [fit diagnostics](../outputs/law_search/coverage_exponents_v1/report/fit_diagnostics.json).
- [Failed cell](../outputs/law_search/coverage_exponents_v1/results/certify--largest_N_act--RN15-stored-separate-exponents.json)
  and [failed recovery](../outputs/law_search/coverage_exponents_recovery_v1/certification.json).

The paper appendix records the beta(E,K) comparison; missing largest-size and
mean scores remain explicit.
