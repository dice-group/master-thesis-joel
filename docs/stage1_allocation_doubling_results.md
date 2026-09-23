# Size-versus-exposure allocation diagnostic

## Finding

Four certified all-grid laws—RN14 size-only, data-only, shared and separate
coverage-exponent forms—give nearly identical preferences within interpolation
support. Extra exposure has the larger mean predicted benefit before repetition;
the small supported subset crossing into repetition favors extra active size.
This is an appendix interpretation check, not independent validation.

| K | Regime | Size gain | Exposure gain | Rows / configurations |
|---|---|---:|---:|---:|
| 12 | Before repetition | 0.136953 | 0.145620 | 316 / 8 |
| 50 | Before repetition | 0.143698 | 0.163025 | 336 / 8 |
| 200 | Before repetition | 0.153016 | 0.176824 | 336 / 8 |
| 12 | Crossing repetition | 0.130941 | 0.103772 | 20 / 4 |

RN14 loss reductions in nats; larger is better. Crossing comparisons cover only
five of the common12 languages, with none supported at K50/K200. These are
different populations, not a controlled causal before/after comparison.
Before-repetition size preferences still span 42–51% of balanced RN14 panels:
an average exposure advantage is not a unanimous preference.

Cross-law preference agreement is 98.96%, 99.13%, 99.05% before repetition for
K12/K50/K200, and 100% in the small crossing subset. These are agreement rates,
not confidence levels.

## Observation-based check

No exact size doubling exists in the grid. Recorded A→B, B→C, C→D transitions
increase logical compute by 2.05085, 1.83471, 1.68919; compare each against the
same exposure multiplier at the smaller model. Observed loss is interpolated
with bounded linear-log/PCHIP-log curves, never extrapolated.

| K | RN14 preference agreement, linear / PCHIP | Mean regret, linear / PCHIP |
|---|---:|---:|
| 12 | 93.08% / 92.85% | 0.000495 / 0.000582 |
| 50 | 91.90% / 91.44% | 0.000907 / 0.000957 |
| 200 | 91.16% / 90.19% | 0.000940 / 0.001012 |

Each K has 672 nested language/readout comparisons across 12 base configurations.
Maximum individual regret is 0.055987 nats. The same observations informed the
fits; this is not held-out validation or an allocation comparison with baselines.

## Design and support limits

- Common12 languages at K12/K50/K200, all original readouts, no K1/L26.
  Both arms approximately double logical compute, not necessarily GPU-hours.
- Size changes follow observed active/stored geometry at fixed E; stored size
  is not E*N_act or twice the original stored count.
- Exposure changes hold unique inventory and sampling fractions fixed and
  recompute useful exposure. Before: 2D<=U; crossing: D<U<2D; repeated: D>=U.
- Support requires bracketing architectures and their language-specific
  exposure ranges for both arms. Average languages within readout, readouts
  within configuration, then configurations equally.
- Only 1,008/3,600 base points have both arms supported. **Every already-repeated
  doubling requires extrapolation.** RN14 predicts negative size gains on
  208 unsupported points (worst -0.059798 nats), none inside support.
  Do not infer that larger measured models hurt, clip these predictions, or
  claim a universally validated post-repetition switch.

## Reproduce and inspect

```bash
conda run -n bridge-train env PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -m result_analysis.compute_allocation.doubling --config configs/result_analysis/allocation_doubling_v1.json
```

Use a new output root for another run. Inputs, source, support labels,
independent equation replay and artifacts are recorded in the
[receipt](../outputs/paper_results/allocation_doubling_v1/receipt.json).

[Output bundle](../outputs/paper_results/allocation_doubling_v1/):
[summary](../outputs/paper_results/allocation_doubling_v1/summary.csv),
[cross-law agreement](../outputs/paper_results/allocation_doubling_v1/robustness.csv),
[neighboring-architecture check](../outputs/paper_results/allocation_doubling_v1/observed_pair_summary.csv)
and [figure](../outputs/paper_results/allocation_doubling_v1/doubling.pdf).
Paper appendix: `sec:size-data-doubling`. Original allocation exports retain
their own predictor labels.
