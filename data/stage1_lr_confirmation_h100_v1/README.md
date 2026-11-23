# Stage-1 JointMoE LR confirmation: H100 and Noctua2 comparison

## Result

JointMoE x1 is the equal-cell aggregate leader on both clusters. The H100
preregistered decision is nevertheless **inconclusive**, because x4 wins the
outer-boundary B/E1/K1 cell. The result therefore supports x1 as the strongest
global candidate, but does not satisfy the frozen rule needed to claim full
confirmation without a targeted boundary follow-up.

## Candidate aggregates

| Candidate | H100 mean regret | H100 mean rank | H100 wins | Noctua2 mean regret | Noctua2 mean rank | Noctua2 wins |
|---|---:|---:|---:|---:|---:|---:|
| x025 | 0.046180547 | 4.778 | 0 | 0.039792275 | 4.556 | 0 |
| x050 | 0.007634248 | 2.111 | 2 | 0.005359529 | 2.111 | 2 |
| x100 | 0.001160113 | 1.556 | 5 | 0.002351464 | 1.333 | 6 |
| x200 | 0.028654040 | 3.000 | 1 | 0.026694967 | 3.222 | 1 |
| x400 | 0.475156187 | 4.889 | 1 | 0.504298250 | 5.333 | 0 |
| fixed2e4 | 0.056673874 | 4.667 | 0 | 0.054810447 | 4.444 | 0 |

## Cell winners

| Cell | H100 seed 1234 | Noctua2 seed 1729 | Same winner | H100 x1 regret |
|---|---|---|:---:|---:|
| B/E1/K1 | x400 | x050 | no | 0.007262705 |
| B/E1/K12 | x200 | x200 | yes | 0.002570001 |
| B/E1/K200 | x100 | x100 | yes | 0.000000000 |
| B/E16/K1 | x050 | x100 | no | 0.000481411 |
| B/E16/K12 | x100 | x100 | yes | 0.000000000 |
| B/E16/K200 | x100 | x050 | no | 0.000000000 |
| B/E32/K1 | x050 | x100 | no | 0.000126901 |
| B/E32/K12 | x100 | x100 | yes | 0.000000000 |
| B/E32/K200 | x100 | x100 | yes | 0.000000000 |

## Agreement and limits

- Exact cell winner agreement: 5/9.
- Pooled within-cell rank Spearman: 0.879.
- x1 is top-two in 8/9 H100 cells and 9/9 Noctua2 cells.
- x1 beats the historical fixed 2e-4 control in all nine cells on both clusters.
- Both campaigns resolve to the same sealed 1,012-file corpus payload.
- Seed and hardware/topology changed together, so this comparison cannot isolate a hardware effect.
- The primary adjusted loss may be negative; lower remains better by construction.

## Files

- `STATISTICAL_ANALYSIS.md`: Friedman and exact paired Wilcoxon results,
  including the two-sided and one-sided protocols and why they differ.
- `h100_results.csv`: tidy 54-row H100 table.
- `boundary_e1_k1_diagnostics.csv`: health and metric audit for the boundary cell.
- `noctua2_reference.csv`: portable 54-row A100 reference table.
- `cross_cluster_comparison.csv`: aligned 54-row comparison.
- `candidate_summary.csv`: candidate-level aggregate diagnostics.
- `cell_winners.csv`: nine cell-level winner comparisons.
- `comparison_summary.json`: machine-readable conclusion and provenance.
- `analysis_manifest.json`: SHA-256 inventory of this analysis package.
