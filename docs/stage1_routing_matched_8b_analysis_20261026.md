# Stage 1 routing at a common 8B horizon

The padding-corrected common-8B analysis is complete. The broad difference in
expert use between the smallest and largest recipes survives matching total
training tokens. The existing three-seed loss interaction also survives,
while its routing counterpart changes sign across seeds. Routing therefore
remains descriptive evidence rather than an established loss mechanism.

The complete report is
[`result_analysis/stage1_routing_matched_8b_20261026_v2/README.md`](../result_analysis/stage1_routing_matched_8b_20261026_v2/README.md).
It contains CSV/Parquet tables, seven figure families in PDF/PNG, conditional
paired-bootstrap intervals, source/input hashes and a verification receipt.
The generated report uses verified computation caches in
`result_analysis/stage1_routing_matched_8b_20261026_v1/base_8b/` and `base_final/`;
retain these alongside the report. V1's figure/report draft is superseded.

No GPU evaluations, training, or manuscript changes were made in this CPU
analysis workstream. Interpretations below are suggestions for author review.

## Scope and method

- 60 sparse configurations and 4,008 trained-language streams, including the
  twelve reused A checkpoints and twelve additional B-seed configurations.
- Every new-panel endpoint is cooled at exactly 8,000,372,736 consumed tokens,
  step 38149. The earlier corrected reference uses A/B/C/D endpoints at
  8/16/32/32B.
- Primary common12 panel: four sizes × E={4,16,32} × K={12,50,200}, seed 1234.
  Common50 checks K50/200 on the same 50 languages. Languages receive equal
  weights; own-training-language populations are not used to compare K.
- All original evaluation batches, precision and expert-parallel execution
  settings are retained. Target hashes, real sequence-block layouts, exact
  historical losses, counts and 22 matched dense controls are verified.
- Checkpoint metrics are medians across layers. Effective fraction is the
  arithmetic mean over languages of exp(H(p(expert|language)))/E, then the
  layer median. It is not the fraction of experts receiving any token.
- Uncertainty uses 1,000 paired 128-sequence-block bootstrap draws, sharing
  draws across layers and compared configurations. The layer median is
  recomputed per draw; marginal interval endpoints are not subtracted.
- These intervals describe evaluation-sample uncertainty conditional on the
  trained checkpoints. They are not training-seed intervals or simultaneous
  inference over all comparisons.

## 1. The broad size contrast survives equal training tokens

For E32/K200 on common12, seed 1234:

| Active-size ladder | MI at 8B (nats) | Within-language effective fraction at 8B | Fraction at prior final endpoint |
| --- | ---: | ---: | ---: |
| A, 93M | 0.5887 | 53.69% | 53.69% (8B, identical anchor) |
| B, 190M | 0.5318 | 60.60% | 60.42% (16B) |
| C, 349M | 0.0990 | 90.67% | 91.94% (32B) |
| D, 590M | 0.0792 | 91.60% | 92.29% (32B) |

Across all nine primary E/K settings at 8B, D relative to A has lower loss,
lower MI and broader within-language expert use in 9/9 settings. The same
three directions hold in 6/6 common50 settings. Unequal training horizons
therefore do not explain away this broad size pattern.

Do not turn this into a monotonic law for every size pair. D relative to C
has lower loss in 9/9 settings, but lower MI and broader use in only 8/9.
At E32/K12, D has **higher** MI by 0.01169 nats. Architecture dimensions,
expert-aware LR and compute still change across recipes.

See `figures/matched_size_common12.pdf` and
`tables/matched_size_contrasts.csv` in the report.

## 2. Broader coverage has mixed routing effects

At E32, the common12 K12→200 MI changes at 8B are:

| Ladder | MI change (nats) |
| --- | ---: |
| A | −0.01622 |
| B | +0.01810 |
| C | −0.04225 |
| D | −0.07366 |

Across all expert counts, MI decreases in 9/12 primary cells and increases
in 3/12. C/D show lower MI and greater within-language breadth for all three
expert counts. A/B depend on E. These are fixed-total-token comparisons;
per-language training exposure changes across K.

All twelve primary K12→200 MI directions match the earlier final-endpoint
analysis. The broad qualitative conclusion survives, but not every magnitude.
For B/E32, the effect is +0.01810 at 8B versus +0.10235 at 16B, approximately
5.7 times larger at the later endpoint. This increase mostly reflects K12
MI falling from 0.51371 to 0.43484; K200 MI changes only from 0.53181 to 0.53719.

For the identical K50→200 contrast, common12/common50 agree in MI direction
in 9/12 cells and breadth direction in 10/12. Consequently, routing conclusions
should name their evaluation cohort.

## 3. The replicated loss interaction lacks a consistent MI counterpart

For B, define the additional E16→32 benefit at K200 as

`[L(E16,K200) - L(E32,K200)] - [L(E16,K12) - L(E32,K12)]`.

L is the equal-language common12 mean loss. A positive value means adding
experts helps more at broader coverage. The corresponding MI interaction is
`[MI(E32,K200)-MI(E32,K12)] - [MI(E16,K200)-MI(E16,K12)]`.

| Seed | Additional loss benefit at 8B (nats) | MI interaction at 8B (nats) |
| --- | ---: | ---: |
| 1234 | +0.01600 | −0.10602 |
| 5678 | +0.02315 | +0.03979 |
| 91011 | +0.01654 | −0.08042 |

The loss interaction is positive in all three seeds; the MI and breadth
interactions reverse direction across seeds. Conditional MI intervals exclude
zero for all three signs. Thus, evaluation resampling uncertainty alone does
not account for these opposite observed directions. This is evidence against
a uniform directional MI explanation of the replicated benefit, not proof
that routing or specialization is unnecessary.

Paired per-language K12→200 changes also give mixed associations with changes
in matched dense-to-MoE gain: Spearman rho ranges from −0.531 to +0.552 for
breadth (7/12 positive) and −0.455 to +0.427 for routing distinctness (5/12
positive). These are descriptive coefficients over twelve fixed languages,
without p-values or an independent-language replication claim.

## 4. Middle-layer similarity is frequent and cohort-dependent

Mean pairwise routing JS is lower in the middle third than in the early/late
third average for **29/36** common12 primary configurations at 8B, exactly the
same count as the prior mixed-horizon analysis. This does not mean every
individual depth profile is U-shaped.

On identical K50/K200 support, the count is **18/24 on common12 versus 13/24
on common50**. The intermediate-layer pattern is weaker on the broader cohort.
Retain it as a bounded descriptive observation, rather than a universal routing
hierarchy or evidence of shared semantic computation.

## 5. Longer horizons change routing, but not uniformly toward separation

Across the 27 primary B/C/D common12 cells, later cooled endpoints have lower
MI in 21/27 and broader within-language expert use in 22/27. Matching the 8B
horizon was scientifically useful: the old endpoints combine size differences
with routing changes over training. However, this comparison also changes the
budget-specific cooldown history; it is not an unbranched learning curve or
an isolated intervention on router updates/z-loss.

On primary common12 summaries, synthetic padding changes MI by up to 0.01202
nats. Historical all-position and newly recollected all-position median MI
agree exactly in this panel. The report retains the distinct valid/all and
historical/new-all audits; historical reconciliation differences must not be
attributed automatically to padding in other releases.

## Recommended use in the paper

Use the common-8B panel for comparisons across sizes. Retain later endpoints
as a separate horizon-sensitivity check. Update numerical routing contrasts
and figures from this report, while retaining the bounded conclusion that
stronger language-dependent routing does not consistently accompany the
expert–coverage loss interaction. State the common12 scope of the depth claim
and its weaker common50 result. Avoid causal claims about transfer, semantic
specialization, or reduced interference.

The existing full final-endpoint report's six numerical tables were reproduced
with maximum absolute difference **0.0**. The earlier within-size and depth
analyses were also independently reproduced. Both new and reference panels
retain exact historical NLL sums and scored counts; the reused A anchor has
exactly zero horizon changes. Ninety matched-size and 72 horizon/cohort
contrasts are retained, including all predeclared pairs, not only the selected
examples above.

## Reproduce and verify

From the repository root:

```bash
conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m multilingual_megatron.experiments.thesis.stage1_routing_repair.matched_reporting \
  --campaign outputs/pipeline_runs/stage1_routing_repair_8b_v2 \
  --reference outputs/pipeline_runs/stage1_routing_repair_final_v3 \
  --reference-report result_analysis/stage1_routing_report_v2 \
  --previous-within outputs/routing_review/within_size_20261010 \
  --output result_analysis/stage1_routing_matched_8b_replay
```

An optional `--cache-root result_analysis/stage1_routing_matched_8b_20261026_v1`
reuses the verified input computations and bootstrap draws. Use a fresh output
for a new report. To verify an existing report, supply `--output <directory>
--verify`; no generation arguments are needed. The legacy final-horizon report
renderer still rejects matched-token campaigns to prevent incorrect labels.

The implementation and focused tests are preserved in Git. Generated reports,
base caches, corrected routing release tables, source copies and verification
evidence are archived under
`outputs/routing_preservation/20261026_matched8b_analysis/analysis_bundle.tar.gz`,
with a SHA256 sidecar and restore/scope notes. This is a local analysis backup;
raw per-language evaluator artifacts, training checkpoints and corpora remain
at their recorded source paths and are not duplicated in this small bundle.
