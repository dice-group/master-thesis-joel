# Routing within fixed model sizes: corrected final-checkpoint analysis

## Outcome

Broader coverage does not have a universal effect on language-dependent routing.
At 349M and 590M, K=12→200 decreases language–expert mutual information (MI)
and increases within-language expert breadth for every tested expert count.
The smaller sizes show mixed responses. At 190M, the additional benefit of
E=16→32 under broader coverage is positive across three seeds, although the
corresponding routing changes reverse direction across seeds. These observations
do not establish a causal routing mechanism for the loss gains.

## Scope and verification

CPU-only analysis; no training, GPU inference, or manuscript changes.
We use corrected valid-input-token Top-1 histograms, excluding padding, from
`outputs/pipeline_runs/stage1_routing_repair_final_v3/analysis/`.
All comparisons use the same 12 languages and equal language weights.

- Primary panel: 36 sparse checkpoints, four sizes × E={4,16,32} × K={12,50,200}, seed 1234.
- Additional replication: eight 190M checkpoints, E={16,32} × K={12,200} × two additional seeds.
- Within each size, total training tokens are fixed: approximately 8B, 16B,
  32B, and 32B for 93M, 190M, 349M, and 590M respectively.
- These are **not matched target-language-exposure comparisons**. Across K,
  training exposure to each target changes. Comparisons across sizes additionally
  change horizons except for 349M versus 590M.
- Release hashes verified for raw routing histograms and the reused checkpoint,
  loss, and paired-bootstrap tables. Recomputed MI, breadth, and pooled effective
  fraction match the corrected report exactly (maximum absolute difference 0).
- 528 language/checkpoint rows have paired dense controls with matching seeds;
  target-token hashes are identical across checkpoints for each language.
- Historical routing validity and local load-balancing implementation are
  documented in `docs/stage1_historical_routing_validity_20261010.md`.

## Metrics and questions

For each layer, p_t is the normalized histogram of valid expert assignments
for language t. We calculate:

1. Language-dependent routing: I = H(mean_t p_t) - mean_t H(p_t).
2. Within-language breadth: F = mean_t exp(H(p_t))/E.
3. Pooled effective fraction: exp(H(mean_t p_t))/E.
4. Mean pairwise Jensen–Shannon divergence across all 66 language pairs.

Checkpoint summaries are medians across layers. The entropy decomposition
holds **per layer**; separately taking medians need not preserve its identity.
F is an effective fraction, not the literal proportion of experts receiving
any tokens. Each token still activates one expert per layer. Pooled utilization
refers to the equal-weight evaluation cohort, not training-batch utilization.

We ask whether expanding coverage changes routing, whether more experts alter
that response, whether routing changes track loss changes, and whether language
assignment distributions become more similar in middle layers. No expert IDs
are aligned between independently trained models. Only invariant summary
statistics and within-model language-pair comparisons are compared.

## 1. Coverage response at fixed size and expert count

Below are K=200 minus K=12 changes. Breadth is reported in percentage points.

| Active parameters / tokens | E | Δ MI (nats) | Δ breadth (pp) |
|---|---:|---:|---:|
| 93M / 8B | 4 | −0.0820 | +4.47 |
| | 16 | +0.1056 | −5.06 |
| | 32 | −0.0162 | −2.50 |
| 190M / 16B | 4 | −0.0858 | +6.92 |
| | 16 | +0.1373 | −7.20 |
| | 32 | +0.1024 | −5.21 |
| 349M / 32B | 4 | −0.0618 | +3.76 |
| | 16 | −0.1379 | +10.53 |
| | 32 | −0.0431 | +3.24 |
| 590M / 32B | 4 | −0.0936 | +8.03 |
| | 16 | −0.0398 | +2.63 |
| | 32 | −0.0440 | +3.74 |

**Implication:** broader multilingual training can coincide with either stronger
or weaker language-dependent expert assignments. Even within a size, E matters.
K=50 provides a useful intermediate check: at E=32, MI peaks at K=50 for both
93M and 190M, rather than increasing monotonically with coverage.

The 93M/E32 case illustrates why pooled utilization is important: breadth and
MI both fall, while pooled effective fraction falls from 0.9856 to 0.8477.
Lower MI therefore does not automatically mean broader within-language use.
Pairwise JS also increases slightly there despite lower MI; the summaries are
related but not interchangeable.

## 2. Expert–coverage interaction and loss

We compute ΔK M(E32) − ΔK M(E4), where ΔK denotes K200 minus K12.
For loss, a positive entry below means the loss reduction from E4→32 is larger
at K200 than at K12. All loss comparisons match total tokens within each size.

| Active parameters | MI interaction | Breadth interaction (pp) | Extra E4→32 loss benefit at K200 (nats) |
|---|---:|---:|---:|
| 93M | +0.0658 | −6.97 | +0.0697 |
| 190M | +0.1882 | −12.13 | +0.0440 |
| 349M | +0.0186 | −0.52 | +0.0480 |
| 590M | +0.0496 | −4.29 | +0.0941 |

There is a consistent primary-seed interaction in these summaries: the coverage
response in MI is more positive at E32 than E4, and the breadth response less
positive. This **does not mean K200 always has stronger language separation**:
at 349M and 590M both MI coverage changes are negative. Nor does it show the
routing change causes the additional loss benefit. Raw MI has a different
attainable ceiling across E; fixed-E K contrasts remain the primary diagnostic.

## 3. Seed replication is the strongest interpretive check

At 190M/E32, K12→200 changes MI by +0.1024, +0.0886, and −0.0610 for seeds
1234, 5678, and 91011. Existing paired evaluation-bootstrap intervals exclude
zero in all three cases, including the opposite sign. Thus the reversal is
not explained by evaluation resampling uncertainty alone.

For E16→32, which is replicated in all three seeds:

| Seed | MI interaction | Breadth interaction (pp) | Extra loss benefit at K200 (nats) |
|---|---:|---:|---:|
| 1234 | −0.0349 | +1.99 | +0.0216 |
| 5678 | +0.0890 | −5.07 | +0.0284 |
| 91011 | −0.0753 | +4.55 | +0.0260 |

**Implication:** the additional expert benefit under broader coverage survives
these three seeds, while neither the sign of the MI interaction nor that of the
breadth interaction is consistent. A particular directional routing change is
not a consistent empirical accompaniment of this loss improvement. This is
narrower than proving specialization unnecessary or sharing causally beneficial.
E4 lacks additional seed replication, so the E4→32 interaction above cannot be
claimed seed-robust.

## 4. Per-language association and layer depth

Across the 12 primary size/E comparisons, we correlate per-language K12→200
routing changes with changes in the matched dense-to-MoE loss gain. Spearman
correlations range from −0.31 to +0.57 for breadth (8 positive, 4 negative) and
−0.60 to +0.36 for mean pairwise JS (6 positive, 6 negative).
There is no consistent directional language-level relationship. These are
exploratory descriptive correlations over 12 fixed languages, not independent
replications or a multiple-testing-adjusted significance analysis. Paired
changes avoid interpreting raw differences in loss between languages as an
expert-effect measure; target exposure and language properties still vary.

For a coarse depth diagnostic, we divide ordinal MoE-layer positions into
thirds. Mean pairwise JS in the middle third is lower than the average of the
early and late thirds in **29/36** primary checkpoints (8/9, 8/9, 7/9, 6/9
by size). All 12 E16 settings show this pattern; E4 is mixed. This supports
frequent greater similarity of middle-layer assignment frequencies, not a
universal U-shaped layer profile or evidence of aligned semantic content.
The 36 checkpoints are related settings, not 36 independent replications.

## Relation to previous research and boundaries

- [LOLA](https://aclanthology.org/2025.coling-main.428/) motivates studying
  language-related structure in expert activation frequencies. Our MI analysis
  is not a replication of its language-family correlation analysis.
- [Bandarkar et al.](https://arxiv.org/html/2510.04694v2) motivates the
  layer-specific sharing question. Their parallel-content, soft-routing
  comparisons and interventions differ from our hard-assignment histograms
  on nonparallel validation text. Our JS is ordinary JS in nats, not their
  entropy-normalized measure.
- [ST-MoE](https://arxiv.org/pdf/2202.08906) and
  [Qiu et al.](https://aclanthology.org/2025.acl-long.249/) motivate interpreting
  specialization conditional on balancing design. Low language MI does not
  exclude token-category or other specialization.

Our auxiliary balancing statistics are computed over the local forward
microbatch (TP=CP=1), not the accumulated global training batch. Training
microbatch sizes at E4/E16/E32 are 64/64/64, 64/64/32, 32/16/8, and 16/8/8
for A/B/C/D. They are constant across K at fixed N/E but sometimes change
across E. Expert-aware learning rate also changes with E. These are comparisons
under the implemented training recipe, not isolated routing interventions.
Existing bootstrap intervals describe evaluation uncertainty conditional on a
trained checkpoint; the three training seeds are a separate source of variation.
No new confidence intervals are claimed for interaction, JS, or depth summaries.

## Recommended paper takeaway

> At fixed model size and training-token horizon, increasing language coverage
> changes language-dependent routing differently across configurations. At 190M,
> the larger loss benefit from E=16 to E=32 under broader coverage persists across
> three seeds, while the corresponding routing changes vary in direction.
> These diagnostics do not identify a consistent language-separation mechanism
> underlying the observed expert gains.

Keep this separate from the matched-target-exposure result: this analysis uses
fixed total training tokens within each size and cannot explain the headline
83% attenuation causally.

## Reproduction and artifacts

Script and all derived CSVs, verification hashes, and figures:
`outputs/routing_review/within_size_20261010/`.

```bash
MPLCONFIGDIR=/tmp/routing-mpl-cache XDG_CACHE_HOME=/tmp/routing-xdg-cache \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
outputs/routing_review/within_size_20261010/analysis.py
```

- `within_size_routing.pdf` / `.png`: compact MI and breadth panels;
  y axes vary between sizes to expose within-size differences.
- `layerwise_js.pdf`: all 36 primary layer profiles.
- `checkpoint_metrics.csv`, `layer_metrics.csv`, `per_language_metrics.csv`.
- `coverage_contrasts.csv`, `routing_interactions.csv`,
  `paired_change_associations.csv`, `depth_summary.csv`.
- `existing_paired_evaluation_intervals.csv`: existing release intervals,
  explicitly not new seed intervals.
- `verification.json`: replay errors and exact input/script hashes.
