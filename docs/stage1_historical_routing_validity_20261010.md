# Historical routing: validity and reuse audit

The historical routing aggregates are useful for qualified descriptive analyses,
but are not interchangeable with corrected real-token routing measurements.
The confirmed defect is inclusion of padding. A fresh CPU audit found no
aggregation discrepancy in the overlap with corrected final-checkpoint results.
No model forwards, training, manuscript changes, or Overleaf changes were made.

## Scope and verification

- Historical release: `result_analysis/stage1_abcd_jointmoe_x1_v1/`.
  All **300 sparse-model readouts**, **34,650 language/readout streams**, and
  **504,504 layer/language rows** are present. These are related endpoint
  branches from 48 primary sparse configurations, not 300 independent runs.
- Verified release hashes for the readout/routing tables, all 300 evaluation
  manifests and specs, and one original English JSON per readout. All streams
  have the declared language coverage and number of layers. Non-English source
  JSONs were not individually reread in this audit.
- Every histogram conserves Top-1 assignments, reports zero dropped
  assignments, and sums to the forwarded-token count. For every stream, that
  count equals the independently reconstructed padded evaluation-batch length.
  All specs reference the same authenticated validation-token inventory.
- Corrected release:
  `outputs/pipeline_runs/stage1_routing_repair_final_v3/analysis/`.
  All **54,408** corrected layer/language records reproduce their recorded
  historical expert histograms exactly when padding is included. Direct joins
  to the primary historical table also match all **44,184** overlapping rows
  from **48** final checkpoints; the other 12 corrected checkpoints are extra
  training seeds. Real plus padding histograms equal all-position histograms.
- This supports aggregation correctness in the checked overlap. Conservation
  and final-checkpoint replay do not prove every unreplayed token assignment.
  The old collector's heuristic rank reconciliation is a theoretical risk,
  not an observed additional error in these checks.

## Padding impact

Fractions below are padding divided by all forwarded positions. All-stream
figures include trained and zero-shot language evaluations.

| Size setting | Median, all streams | Maximum, all streams | Maximum, trained common12 |
|---|---:|---:|---:|
| A (~93M) | 0.268% | 40.801% | 0.269% |
| B (~190M) | 0.355% | 23.887% | 0.917% |
| C (~349M) | 0.106% | 11.202% | 0.269% |
| D (~590M) | 0.106% | 11.202% | 0.269% |

At corrected final checkpoints, removing padding changes common12 median
language/expert mutual information by up to **0.021346** (median absolute
change **0.001799**). Expert breadth changes by up to **0.008500**, or 0.85
percentage points. Small padding fractions therefore do not justify treating
small routing contrasts as exact. The historical histograms contain no
separate padding assignments, so subtracting the total padding count or
renormalizing cannot recover the exact real-token distribution.

## What can be established without new GPU evaluation

Recomputed common12 statistics use equal language weights, fixed expert count,
and medians across layers, matching the corrected report's definitions. The
analysis covers all 225 historical readouts with K=12/50/200. It does not reuse
older plots that pool different horizons or changing language cohorts.

Conservative bounds were calculated allowing padding to have gone to any
experts consistent with each saved histogram. These are **padding sensitivity
bounds, not confidence intervals**. Of 75 matched K=12 versus K=200 comparisons,
71 retain the mutual-information contrast's sign and 73 retain the breadth
contrast's sign. Directions vary across settings; these counts indicate
robustness to padding, not agreement with one universal coverage effect.

The previously unresolved duration question can already be examined at a common
8B horizon (exactly 8,000,372,736 tokens in every displayed model). For E=32,
K=200, and the same 12 evaluated languages:

| Active parameters | Historical expert breadth | Allowed real-token breadth | Historical MI | Allowed real-token MI |
|---|---:|---:|---:|---:|
| ~93M | 53.85% | 53.20–53.99% | 0.5863 | 0.5745–0.6020 |
| ~190M | 60.97% | 59.16–61.53% | 0.5255 | 0.4942–0.5691 |
| ~349M | 90.68% | 90.58–90.75% | 0.0988 | 0.0977–0.1007 |
| ~590M | 91.64% | 91.36–91.82% | 0.0790 | 0.0759–0.0828 |

These differences exceed the possible padding effect. Different final token
budgets therefore cannot be the sole explanation for this particular pattern.
This remains a descriptive comparison: architecture, prescribed learning rate,
and evaluation execution settings differ across sizes. Intermediate size
comparisons do not all have the same direction across every E/K setting.

For duration changes within each fixed size/E/K, the first-to-final contrast
retains its sign under the padding bounds in 30/36 cases for MI and 32/36 for
breadth. Breadth increases in 23 and decreases in 13 historical comparisons;
longer training does not invariably spread language tokens across more experts.
These are cooled endpoint branches, not successive snapshots of one
uninterrupted trajectory, and the main historical grid has one seed.

### Bound calculation and checks

For old expert counts c_e, known real-position count R, and unknown padded
assignments, the real probabilities satisfy 0 <= p_e <= c_e/R and sum(p)=1.
The minimum entropy fills the largest caps first; the maximum is a capped
uniform distribution. Allowing fractional counts gives conservative bounds.
For the equal-language pooled distribution, mean(c_e/R) provides another set
of coordinate caps. Combining pooled and conditional entropy extrema bounds
MI; exponentiating conditional entropy bounds gives breadth bounds. Layer-wise
lower/upper bounds also bound the median. Contrast bounds subtract opposite
endpoints. They cover unknown padding allocation only.

All bounds contain the actual corrected values on 504 overlapping common12
layers. A separate exhaustive check of 750 small three-expert count problems
confirms that entropy bounds contain every feasible integer-count solution.
No historical sequence-block data or additional training seeds are created by
this calculation. Evaluation and training uncertainty remain separate.

## Recommended use

- Retain corrected final-checkpoint measurements as the authoritative values
  for the current appendix, including their sequence-block intervals.
- Reuse historical common12 data for matched-horizon exploration and for
  qualitative statements explicitly supported by padding sensitivity bounds.
  Preserve fixed cohorts and equal language weights; compare fixed E. Matching
  total training tokens across K does not match target-language exposure.
- Do not reuse high-padding short-language streams, small unresolved contrasts,
  router auxiliary/z-loss values, or old pooled plots as corrected evidence.
  This audit validates count-based metrics only, not padding-corrected router
  auxiliary losses.
- For a publication figure of exact intermediate-horizon values with sampling
  intervals, replay only the chosen checkpoints with the corrected collector.
  Retraining is unnecessary. Preserve each checkpoint's original evaluation
  microbatch/topology, as documented in
  `docs/stage1_routing_batch_sensitivity_2026-09-08.md`.

## Reproduction

Generated artifacts and audit script (local, Git-ignored):
`outputs/routing_review/historical_validity_20261010/`.
Run `audit.py` from the repository root using the bridge-train interpreter with
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. It verifies input hashes and records
its own hash in `audit_results.json`. Key outputs are
`padding_summary.csv`, `common12_checkpoint_padding_bounds.csv`,
`common12_contrasts_padding_bounds.csv`, `final_common12_padding_effect.csv`,
and `bounds_check.json`. The earlier root-cause analysis remains in
`docs/stage1_routing_repair_audit_2026-09-07.md`.

## Follow-up: selecting data for the routing analyses

Fresh checks on 10 October confirm that all 64 primary configurations have
retained 8B checkpoint directories and loss measurements, with exactly
8,000,372,736 consumed tokens. Historical routing covers all 48 sparse
configurations. At 8B, corrected routing currently covers the 12 size-A sparse
models; corrected B/C/D final readouts are at 16/32/32B instead.

All 64 inspected 8B manifests identify a cooldown branch from 6,400,245,760
tokens to the endpoint, with the same 20% linear decay and 130M-token warmup
rule. Their checkpoint state audits pass. The concern that the larger models'
8B readouts are uncooled intermediate snapshots is therefore inapplicable to
these selected readouts. Peak learning rates still differ by N/E as prescribed.
At fixed K, realized training exposure for every language is exactly equal
across the 16 N/E configurations at 8B. Across K, it differs: English has
1,550,219,264 tokens at K12 versus 454,711,296 at K200.

The recipe selects `moe_router_load_balancing_type="aux_loss"`, coefficient
0.01, and router z-loss coefficient 0.001
(`src/multilingual_megatron/pipeline/backends/megatron_bridge/study_recipes/generic.py`).
The inspected Megatron router flattens sequence and local batch dimensions,
and its ordinary auxiliary loss reduces counts over the tensor/context
parallel group, not the whole accumulated global batch. The recorded TP/CP
sizes are one. Thus the relevant population is a local forward microbatch.
This code path is also present in the frozen routing-repair source snapshot.

At the 8B E32 branches, training microbatch sizes are 64/32/8/8 for A/B/C/D.
For E4 they are 64/64/32/16; for E16, 64/64/16/8. Each is fixed across K at
fixed N/E. Global batch size 128 does not erase this difference in the
balancing population. The observations do not establish how much this explains
the routing pattern, or the realized number of languages in each microbatch.

Recommended analysis order (proposal, not a new completed routing study):

1. Use the 36 N/E/K combinations at 8B with E=4/16/32 and K=12/50/200,
   always evaluating the same 12 languages. Report layer-wise MI and effective
   expert breadth, plus pooled entropy to interpret their relationship.
   Retain fixed-E comparisons and show relative depth across architectures.
   K1 is an English-only comparison; E1 supplies loss controls, not a
   meaningful specialization baseline.
2. Use historical endpoint routing joined to `data_exposure.parquet` to match
   realized target exposure within each N/E/language. Begin with per-language
   entropy or effective breadth and interpolate scalar metrics only within
   shared support, checking interpolation sensitivity. In all 144 common12
   comparisons (4 sizes x 3 sparse expert counts x 12 languages), K200 at 8B
   is bracketed by K12 at 2B and 4B. Do not construct a purported checkpoint MI
   by pooling language distributions taken from different endpoints. Cohort MI
   needs a separately defined joint exposure match at actual model states.
3. Relate routing changes to paired loss changes or matched dense-to-MoE loss
   gains, rather than pooling raw loss across languages and sizes. These are
   associations, not evidence that a routing pattern caused improved loss.
4. Use corrected B/16B seed results for training-seed robustness, and C/D at
   32B for a second common-horizon size comparison. These check specific
   settings; they do not provide seed uncertainty for the whole 8B grid.

Historical count-based trends can be investigated with the existing padding
bounds. A fully corrected common12 8B panel would require 27 additional
checkpoint evaluations (B/C/D x 3 E x 3 K), reusing the nine corrected A models.
This is a coverage count, not a GPU-cost estimate or launch authorization.

Literature connections verified against primary papers:

- [LOLA, Section 5.2](https://aclanthology.org/2025.coling-main.428.pdf):
  expert-activation vectors and language-pair distances provide the closer
  precedent for aggregate language-routing analysis. Its auxiliary coefficient
  is also 0.01. A language-family analysis is optional, not implied by MI alone.
- [Bandarkar et al., Section 4.3](https://arxiv.org/html/2510.04694v2):
  averages continuous softmax routing weights per parallel sentence and then
  compares paired sentence distributions. Our aggregate hard-assignment
  histograms allow language-distribution JS divergence, not a replication of
  that analysis or its per-token router entropy.
- [ST-MoE, Section 7.3](https://arxiv.org/pdf/2202.08906) and
  [Qiu et al.](https://aclanthology.org/2025.acl-long.249/): balancing scope
  matters for specialization. Neither establishes that our observed differences
  are caused by balancing. Low language MI does not rule out specialization
  in features shared across languages.

Checks for this follow-up are saved alongside the audit in
`analysis_design_checks.json`. No figures or manuscript wording were changed.
