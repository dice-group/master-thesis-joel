# Stage-1 JointMoE LR confirmation: statistical analysis

## Scope and conclusion

This note records the two statistical analyses discussed for the completed
Noctua2 A100 and Otus H100 B-ladder panels. It keeps their hypotheses and
multiplicity families separate because they answer different questions.

JointMoE x1 is the aggregate leader on both clusters. The LR rule materially
affects adjusted validation loss on both clusters under either omnibus
definition. The strongest statement common to both analyses is:

- x1 is significantly better than x0.25, x2, and x4 on both clusters;
- x1 and x0.5 are not significantly different on Noctua2;
- on Otus, x1 versus x0.5 is significant under the one-sided directional
  analysis, but not under the two-sided analysis after Holm correction.

The Otus result supports the same aggregate trend as Noctua2, but it is not an
exact replication at every cell. The frozen H100 decision remains
`inconclusive_boundary` because x4 wins B/E1/K1. Promoting x1 for the A- and
B-sized Stage-1 reruns is therefore a best-supported global policy decision,
not a claim that x1 is optimal in every configuration.

## Data and inferential unit

- Primary metric: `equal_language_atlas_tao_adjusted_loss`; lower is better.
  Negative values are valid.
- Blocks: the nine matched `(E, K)` B-ladder cells.
- Noctua2: A100-40GB, seed 1729.
- Otus: H100, seed 1234.
- LR rules: JointMoE x0.25, x0.5, x1, x2, x4, plus historical fixed `2e-4`.
- Tests: Friedman omnibus and exact paired Wilcoxon signed-rank tests.
- Threshold: alpha = 0.05.

The nine blocks are configurations, not independent training seeds. These
tests measure consistency across this fixed grid. They do not establish
seed-population superiority, long-horizon superiority, or a hardware effect;
hardware and seed changed together between clusters.

## Analysis A: conservative two-sided factor analysis

This is the protocol implemented in
`../stage1_lr_confirmation_panel_statistics.py`:

1. Friedman omnibus over the five JointMoE factors; `fixed2e4` is excluded.
2. Exact two-sided paired Wilcoxon tests comparing x1 with each of the other
   four JointMoE factors.
3. Holm family-wise correction over those four comparisons.
4. x1 versus `fixed2e4` is a separately labelled secondary comparison.

### Friedman omnibus

| Cluster | Statistic | df | p-value | Kendall's W |
|---|---:|---:|---:|---:|
| Noctua2 | 25.6889 | 4 | 3.656e-5 | 0.7136 |
| Otus | 21.1556 | 4 | 2.950e-4 | 0.5877 |

### Exact two-sided Wilcoxon, x1 versus JointMoE factors

| Comparison | Noctua2 raw p | Noctua2 Holm p | Otus raw p | Otus Holm p |
|---|---:|---:|---:|---:|
| x1 vs x0.25 | 0.003906 | 0.015625 | 0.003906 | 0.015625 |
| x1 vs x0.5 | 0.300781 | 0.300781 | 0.054688 | 0.054688 |
| x1 vs x2 | 0.019531 | 0.039063 | 0.011719 | 0.023438 |
| x1 vs x4 | 0.003906 | 0.015625 | 0.007812 | 0.023438 |

The secondary exact two-sided x1-versus-`fixed2e4` comparison has raw
`p = 0.003906` on each cluster. It is not part of the four-comparison Holm
family above.

Under this analysis, x1 significantly beats x0.25, x2, and x4 on both
clusters. The x1-versus-x0.5 comparison is not significant on either cluster.

## Analysis B: directional six-prescription confirmation analysis

The directional confirmation analysis uses a different, internally
reproducible protocol:

1. Friedman omnibus over all six prescriptions, including `fixed2e4`.
2. Exact one-sided paired Wilcoxon tests with alternative hypothesis
   `loss(x1) < loss(candidate)`.
3. Holm correction over all five x1-versus-alternative comparisons.

### Friedman omnibus

| Cluster | Statistic | df | p-value | Kendall's W |
|---|---:|---:|---:|---:|
| Noctua2 | 31.0317 | 5 | 9.233e-6 | 0.6896 |
| Otus | 27.9841 | 5 | 3.666e-5 | 0.6219 |

### Exact one-sided Wilcoxon, x1 lower than alternative

| Comparison | Noctua2 raw p | Noctua2 Holm p | Otus raw p | Otus Holm p |
|---|---:|---:|---:|---:|
| x1 vs x0.25 | 0.001953 | 0.009766 | 0.001953 | 0.009766 |
| x1 vs x0.5 | 0.150391 | 0.150391 | 0.027344 | 0.027344 |
| x1 vs x2 | 0.009766 | 0.019531 | 0.005859 | 0.011719 |
| x1 vs x4 | 0.001953 | 0.009766 | 0.003906 | 0.011719 |
| x1 vs fixed2e4 | 0.001953 | 0.009766 | 0.001953 | 0.009766 |

Under this directional analysis, x1 significantly beats every alternative on
Otus, including x0.5. On Noctua2, x0.5 remains the sole nonsignificant
comparison.

## Why the numbers differ

The two result sets are both numerically correct for their stated protocols;
they are not conflicting calculations of the same test.

| Choice | Analysis A | Analysis B | Consequence |
|---|---|---|---|
| Friedman family | Five JointMoE factors | All six prescriptions | Different df, statistic, p-value, and W |
| Wilcoxon direction | Two-sided | One-sided: x1 has lower loss | Different null and alternative hypotheses |
| Holm family | Four factor comparisons | Five comparisons including fixed control | Different adjusted p-values |
| Intended role | Conservative factor analysis | Directional confirmation/sensitivity analysis | Different claim strength and provenance requirement |

A one-sided analysis is confirmatory only if the directional x1-superiority
hypothesis and comparison family were fixed before examining the confirmation
outcomes. Otherwise it must be labelled a post-hoc sensitivity analysis.
Selecting only the empirically best two rules after observing the same panel
would not be a clean confirmatory test. If the H100 campaign is documented as a
prospective confirmation of the earlier Noctua2 x1 trend, Analysis B can be
reported as the directional H100 confirmation while Analysis A remains the
two-sided sensitivity analysis.

## Paper-safe wording

The following wording is supported:

> JointMoE x1 achieved the best aggregate performance on both clusters, and LR
> choice had a significant omnibus effect. In two-sided Holm-corrected
> comparisons, x1 significantly outperformed x0.25, x2, and x4 on both
> clusters, while x0.5 remained statistically indistinguishable. In the
> directional Otus confirmation, x1 also outperformed x0.5 after Holm
> correction; this comparison remained nonsignificant on Noctua2.

Do not write that x1 significantly outperformed every alternative in both
experiments: that is false under both protocols because x1 versus x0.5 is
nonsignificant on Noctua2.

## Provenance

- H100 panel: `h100_results.csv`
- Noctua2 panel: `noctua2_reference.csv`
- Aggregate and cell analysis: `comparison_summary.json`
- Frozen H100 gate:
  `../../outputs/pipeline_runs/stage1_lr_confirmation_h100_v1/control/lr_confirmation_gate.json`
- Reproducible two-sided implementation:
  `../stage1_lr_confirmation_panel_statistics.py`

The values in this note were independently reproduced from the two 54-row CSV
panels with SciPy 1.17.1 on 2026-08-20.
