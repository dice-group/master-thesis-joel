# Stage 1 multilingual pressure

The implemented full-trajectory analysis is in
[`smooth_analysis`](smooth_analysis.py): regularized learning curves,
matched-exposure pressure, allocation regret and near-optimal recipes,
incumbent-language preservation costs, and held-out policy diagnostics.
It retains the original coefficient-free estimator below as the frozen audit.

```bash
PYTHONPATH=src:. conda run -n bridge-train \
  python -m result_analysis.stage1_multilingual_pressure.smooth_analysis
```

Start with the generated [figure gallery](outputs/smooth_analysis/index.html)
and [analysis](outputs/smooth_analysis/ANALYSIS.md). Seven PDF/PNG figure pairs,
CSV calculations, and the source/output manifest are stored beside them.
The main reader notebook links to these artifacts. This workflow reads the
existing M0/M1/M2 K200 holdout fits without changing Result 2 selection or fits.
The regularized smoother and PCHIP are both retained: the nested omitted-horizon
check slightly favors PCHIP, while the main allocation finding survives both.

The bands show estimator sensitivity, not independent-seed uncertainty.
Observed individual-language loss reversals are explicitly audited. Dashed
expansion curves identify unresolved continuations of shorter training runs.
Continuous architecture optima remain conditional on a validated final pooled
predictor; the implemented choices enumerate actual recipes.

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

The separate [2026-09-05 Results 1/3 review](RESULTS_1_3_REVIEW_2026-09-05.md)
contains post-hoc exposure-cost, expert-return, discrete-allocation, and iso-loss
diagnostics plus figure prototypes. Its `review_breadth_cost` module writes
only to `outputs/breadth_cost_review_20260905/`; it does not replace the
primary estimator or regenerate manuscript artifacts.

Its compute-allocation follow-up uses `compute_allocation_review` to compare
observed recipes under explicit compute and stored-capacity constraints,
derive bracketed language-expansion costs, and visualize decision boundaries.
That module writes to `outputs/compute_allocation_review_20260905/`; the same
review document explains the ATLAS comparison and limits of policy claims.

Adding `--pooled-fit-preview` reads the existing audited all-data M2 snapshot
and compares its smooth allocation margins with checkpoint interpolation.
It performs no refit and writes a separate `pooled_fit_preview/` subdirectory.
This diagnostic currently exposes a missed allocation crossover; consult the
review before using that snapshot for policy recommendations.

## Current paper integration

joint_story.py binds original smoothing to the completed M6-ND and two
fixed-ablation campaigns without refitting. It verifies K200 checkpoint
predictions, uses a single exposure interpolation, and writes policy regret,
primary scores, horizon diagnostics, and exposure-dilution references to
../stage1_joint_story_v1/.

From the repository root:

    PYTHONPATH=src:. conda run -n bridge-train python -m result_analysis.stage1_multilingual_pressure.joint_story

Then run the paper's generate_joint_story_artifacts.py.
See [the revision report](../../docs/stage1_joint_story_revision_2026-09-06.md).
Earlier smoothing outputs and sealed fits remain immutable inputs.
