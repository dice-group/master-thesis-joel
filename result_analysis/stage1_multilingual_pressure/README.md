# Stage 1 multilingual pressure

Small, experiment-owned derivations for two descriptive Stage 1 results:

1. For every K200 observation, interpolate the same language's K12 loss at the
   same realized target exposure, within the observed K12 support. The primary
   estimator uses no fitted loss law and never extrapolates.
2. At 2 and 4 logical EFLOPs, compare every loss-blind pair whose configured
   total parameters differ by at most 10% but whose stored expansion
   `R = N_total / N_act` differs.

The inputs are hash-checked before use: the sealed 64-trajectory A--D release
and the separate three-seed B-ladder sidecar. The primary K12-to-K200 contrast
contains 816 nested language/readout rows from 32 source trajectories; its four
active-size summaries are weighted equally. The seed sidecar is reported
separately and is never pooled into the main grid.

Run the one maintained command from the repository root:

```bash
PYTHONPATH=src:. conda run -n bridge-train \
  python -m result_analysis.stage1_multilingual_pressure
```

Regenerable CSV, JSON, PDF, and PNG outputs are written below `outputs/` and
are ignored by Git. The main audit tables are `pressure_points.csv`,
`pressure_summary.csv`, `allocation_pairs.csv`, and
`allocation_contrasts.csv`.

Interpretation boundaries:

- The pressure contrasts control exact target-language exposure `D_t`, but
  expert count still indexes the full expert-expanded training recipe.
- The allocation audit is empirical interpolation over observed support, not
  a fitted-law projection or a globally optimal sparsity rule.
- Logical compute is `6 * N_act * D_total`; it deliberately excludes
  hardware and communication overhead.
