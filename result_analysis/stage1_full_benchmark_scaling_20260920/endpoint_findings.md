# New benchmarks: external-loss alignment and task-dependent transfer

Historical partial snapshot. The [analysis index](README.md) links the
complete fourteen-family results and their reproduction commands.

Analysis snapshot: **2026-09-21 05:43 CEST**. The original six benchmark
families are complete (492 model–benchmark jobs), as are MultiBLiMP, X-CSQA
and XCOMPS (246 jobs). The latest five-family extension is represented by a
frozen **35-completed-job snapshot**, not a completed campaign or current
scheduler status. Partial comparisons below use only complete paired cells.

**We have enough evidence for a more informative paper interpretation.**
MultiBLiMP accuracy reproduces coverage-penalty attenuation across four model
scales and three B-scale seeds. Partial FLORES likelihood reproduces the
validation-loss interaction closely. Other tasks remain mixed, and apparent
classification improvements can be misleading. These findings support
task-dependent transfer, not a universal downstream accuracy scaling law.

## Comparison contract

K denotes training-language coverage; E denotes expert count. We compare
K12 and K200 on a fixed intersection of benchmark languages with the twelve
K12 training languages. Regional varieties are averaged within corpus language
before language-macro averaging. English-excluded sensitivity is separate.
Each benchmark therefore has its own fixed supported subset; these are not
identical language panels across tasks.

For accuracy, the interaction is
`[accuracy(E_high,K200) − accuracy(E_low,K200)] −
 [accuracy(E_high,K12) − accuracy(E_low,K12)]`, in percentage points.
A positive interaction means expert expansion becomes more beneficial at
broader coverage. For loss, improvements use the opposite sign. Where an
actual coverage penalty exists, a positive interaction attenuates that penalty.

These are final-checkpoint, fixed-total-training-budget comparisons. They do
**not** match target-language exposure, and do not re-estimate the paper's 83%
matched-exposure attenuation. Languages and benchmark items are not independent
training replications. Three-seed evidence below is restricted to model scale B.

## Complete new tasks

Primary accuracy interaction, E1→E32, seed 1234:

| Benchmark | Supported common languages | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| MultiBLiMP | 9 | +2.219 | +1.306 | +0.344 | +0.499 |
| X-CSQA | 12 | +0.854 | −0.205 | +0.987 | +0.013 |
| XCOMPS | 7 | −0.568 | −0.402 | +0.144 | +0.698 |

MultiBLiMP uses strict raw pairwise accuracy, X-CSQA PMI accuracy, and XCOMPS
raw pairwise accuracy, following their declared primary metrics.

**MultiBLiMP is the clearest completed corroboration.** Its coverage penalty
shrinks from 5.638 to 3.419 points at A, 3.354 to 2.048 at B, 1.760 to 1.417
at C, and 1.210 to 0.711 at D. The interaction remains positive at every scale
excluding English and with token- or byte-normalized accuracy. B-seed
interactions are +1.306, +0.926 and +1.056 points. Positive language-level
interactions occur in 9/9, 7/9, 6/9 and 7/9 languages at A–D, respectively.

This is not metric-independent confirmation. Raw mean likelihood-margin
interactions are negative at C and D. At D/K12, accuracy is already about
96.2%; E1→E32 changes it by only 0.020 points despite a larger mean margin.
At K200, accuracy improves by 0.519 points from a lower baseline. Thresholds
and ceiling effects affect accuracy; the grammar result does not establish
that every continuous discrimination measure follows validation loss.

**X-CSQA is mixed:** the D interaction is practically flat, and B interactions
change sign across seeds (−0.205, +0.665, +1.268). Some smaller configurations
are only slightly above the 20% uniform-guessing baseline.

**XCOMPS supplies a reproducible counterexample at B:** its three interactions
are −0.402, −0.526 and −0.218 points. Experts improve main-seed accuracy at
both K values, but the coverage interaction reverses between A/B and C/D.
Some small-model scores are close to the 50% baseline. Neither low headroom
above chance nor larger positive D effects justify discarding the negative B
result.

## FLORES: promising direct external-loss alignment, still partial

The snapshot contains a complete D/E16,E32 × K12,K50,K200 comparison on all
twelve common languages, seed 1234. For K200−K12:

| Measure | Coverage penalty E16 | Coverage penalty E32 | Penalty reduction |
|---|---:|---:|---:|
| Validation NLL, nats/token | 0.15611 | 0.10174 | 34.8% |
| FLORES NLL, nats/token | 0.12298 | 0.07811 | 36.5% |
| FLORES bits/byte | 0.04786 | 0.03102 | 35.2% |

This comparison uses the same checkpoints and language cohort for validation
and FLORES. FLORES has a positive interaction in 11/12 languages, including
all eleven non-English languages. Raw and unigram-adjusted NLL interactions
are identical because the reference offset cancels within each language.

The agreement includes a nonmonotonic ordering: E32 has *higher* FLORES NLL
than E16 at K12 (2.81241 versus 2.77414), but slightly lower NLL at K200
(2.89052 versus 2.89712). Validation loss has the same ordering. Thus the
result supports the interaction; it does not show E32 wins everywhere.

This is one scale, one seed, and E16→E32. Wait for the full E1 baseline,
remaining scales and NTREX before generalizing. FLORES, SIB200 and Belebele
share a source family and cannot count as three independent data replications.

## ARC Easy, SIB200 and TAXI-1500

**ARC Easy EU20:** at D, E4→E32 gives +0.513 points at K12 and +1.293 at
K200: a +0.780-point interaction across six common non-English languages
(four positive, two negative). Accuracy is about 33–36%, above roughly 25%
uniform chance. This is encouraging but partial: no complete E1 contrast,
other scales or repeated seeds yet. The original ARC common12 panel was
English-only, so these panels cannot be interpreted as an exact reversal.

**SIB200:** the available D/E32 comparison has accuracy 24.84% at K12 and
25.25% at K200, against a 25% majority baseline. Macro-F1 is only 0.091 and
0.124. There is no paired expert contrast in this snapshot. Per-language
dominant-label prediction shares average 83.9% and 61.6%, respectively.
Above-uniform-chance accuracy alone is insufficient evidence of useful topic
classification or of the paper's expert interaction.

**TAXI-1500:** D/E4→E16 appears favorable by raw accuracy: expert gains are
4.204 points at K12 and 7.057 at K200, a +2.853-point interaction. But:

- E16 accuracy rises from 17.79% to 25.75%, still below the 26.13% majority
  baseline. Coverage already improves E4 and E16 accuracy; there is no positive
  coverage penalty being attenuated in these cells.
- Macro-F1 expert gains change from +0.733 points at K12 to −2.337 at K200,
  giving a **−3.071-point interaction**.
- Direct inspection of all common12 predictions shows E16/K200 predicts
  the majority label, “Recommendation,” on **97.15% of examples on average
  across languages**, including 100% in six languages.

This is descriptive evidence of label concentration, not proof of whether
model capacity, demonstrations or label wording causes it. Keep these results
as protocol/capability diagnostics; do not use raw accuracy as affirmative
evidence for the scaling claim. Any later protocol comparison needs explicit
versioning and the same treatment of favorable and unfavorable outcomes.

## Why the original benchmark behavior is compatible with better loss

The earlier full-suite [answer-score diagnostic](interpretation.md) gives a
concrete HellaSwag example at D on ten fixed languages. The E32-over-E1
correct-answer NLL reduction grows from 0.04356 at K12 to 0.10994 at K200.
But incorrect-answer NLL reduction also grows, from 0.00444 to 0.08929.
Consequently the gain in the correct-versus-mean-incorrect score gap shrinks
from 0.03912 to 0.02066, and normalized-accuracy gains shrink from 2.803 to
1.490 points. Better predictive likelihood does not necessarily produce a
larger improvement in choosing the right answer over plausible alternatives.
Mean gaps also do not determine how many examples cross an accuracy threshold.

The new diagnostics expose three distinct behaviors: external predictive-loss
alignment (FLORES), task-dependent discrimination and threshold effects
(grammar versus commonsense), and classification dominated by label preference
(TAXI/SIB). These observations explain why a single pooled downstream average
cannot stand in for the loss-law estimand; they do not identify a universal
causal mechanism.

## Implication for the paper

The original full-suite rerun preserves modest aggregate expert gains and
inconsistent coverage interactions; it does not overturn the validation-loss
measurements. The current manuscript already distinguishes those claims.
The new evidence supports a more precise interpretation:

> Expert expansion attenuates multilingual predictive-loss penalties within
> the studied training regime. External text likelihood provides preliminary
> corroboration, while completed grammar evaluations show a consistent accuracy
> interaction. Transfer to commonsense and reasoning accuracy is task- and
> scale-dependent; classification protocols can be dominated by label bias.

Retain the original counterexamples and report new families separately. Include
MultiBLiMP as completed supporting evidence, X-CSQA/XCOMPS as mixed evidence,
and finalize FLORES/NTREX after the complete matrix arrives. ARC EU20 is a
promising pending check. SIB/TAXI are currently informative limitations, not
headline confirmations. The present endpoint analysis cannot establish the
paper's matched-exposure benchmark analogue; that would require a comparison
explicitly controlling realized target-language exposure.

## Artifacts and checks

Numerical artifacts and figure:
`outputs/benchmark_review/stage1_endpoint_diagnostics_20260921_v1/`.
`snapshot_inventory.json` freezes availability before outcome analysis;
`analysis_receipt.json` records source hashes, checkpoint bindings and result
receipts. `coverage_interactions.csv` and `cohort_metrics.csv` hold the results;
`endpoint_interactions.png` compares the nine completed families.
`classification_diagnostic_receipt.json` records the additional prediction audit.

The analysis verifies canonical campaign seals, checkpoint identity, complete
language/document counts, score validity and matching validation endpoints.
Independent arithmetic checks reproduced all 24 original primary interactions
to <2e-14 points and all six MultiBLiMP scale/seed summaries to <3e-14 points;
FLORES raw/adjusted-NLL contrast identity also passed. See
`independent_checks.json`. These are integrity/arithmetic checks, not statistical
significance tests. No manuscript or running evaluation protocol was changed.

Reproduce into a **new** output directory (availability may have advanced):

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/stage1-mpl \
conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
python -m result_analysis.stage1_full_benchmark_scaling_20260920.endpoint_diagnostics \
  --output outputs/benchmark_review/stage1_endpoint_diagnostics_NEW
```
