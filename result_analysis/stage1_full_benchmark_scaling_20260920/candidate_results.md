# First results from the supplementary multilingual benchmarks

Historical partial snapshot. The [analysis index](README.md) links the
complete fourteen-family results and their reproduction commands.

Snapshot: **2026-09-21 01:53:15 CEST**, 49 of 246 evaluation cells available:
18 MultiBLiMP, 11 X-CSQA and 20 XCOMPS. Numerical validation and reduction
finished at 01:53:57. There are 1,614 model/task/language rows in this snapshot.
The main comparisons below use the fully completed, balanced pilot: eight
final checkpoints, A/D × E1/E32 × K12/K200, seed 1234, on all three tasks.
The other 25 completed cells reflect queue order and are not a representative
sample of the full matrix. The remaining campaign is still running.

**The new tasks reveal clear grammatical-agreement learning and smaller
semantic/commonsense gains. Better validation loss generally accompanies
better accuracy, but the expert-by-coverage interaction remains task dependent.**

Reproducible analysis: [candidate_results.py](candidate_results.py).
Frozen outputs: `outputs/benchmark_review/stage1_candidate_partial_20260921_0153/`.
`snapshot_inventory.json` records the completed identities before reduction;
`analysis_receipt.json` records their scoring receipts and source bindings.
The complete pilot's hash-verified reduction is reused. New receipts pass the
canonical score/spec/request, parity, replication, truncation and MoE routing
checks before canonical CPU aggregation. Main-study validation losses come
from the sealed release and match the exact evaluated checkpoint paths.

## Task scores on the same languages

These are percentages averaged equally over the benchmark's fixed common-K12
languages: MultiBLiMP 9 languages/22,755 pairs, X-CSQA 12/11,972 questions,
and XCOMPS 7/99,872 pairs. Language membership and questions are unchanged
between K12 and K200 or between expert settings. Primary metrics are strict
raw sentence-likelihood preference for minimal pairs and PMI accuracy for
X-CSQA. Random-choice reference levels are 50%, 20% and 50%, respectively.

| Regime | Experts | Training languages | MultiBLiMP | X-CSQA | XCOMPS |
|---|---:|---:|---:|---:|---:|
| A | 1 | 12 | 90.97 | 22.37 | 52.93 |
| A | 32 | 12 | 92.98 | 22.91 | 53.97 |
| A | 1 | 200 | 85.34 | 21.32 | 51.45 |
| A | 32 | 200 | 89.56 | 22.71 | 51.92 |
| D | 1 | 12 | 96.18 | 28.34 | 57.94 |
| D | 32 | 12 | 96.20 | 28.80 | 59.23 |
| D | 1 | 200 | 94.97 | 25.64 | 54.54 |
| D | 32 | 200 | 95.49 | 26.11 | 56.53 |

A is approximately 93M active parameters trained for 8B tokens; D is
approximately 590M active parameters trained for 32B tokens. A-to-D contrasts
therefore combine model and training-budget changes; they do not identify a
pure size effect.

MultiBLiMP measures grammatical agreement, not general reasoning. It gives
a strong signal already at A, with E32−E1 gains of +2.00 pp at K12 and
+4.22 pp at K200. All nine shared languages improve in both A comparisons.
D approaches the accuracy ceiling: its K12 gain is only +0.02 pp, with three
languages improving and six declining. Its larger mean likelihood margin
(7.20 to 8.28 nats) therefore should not be described as a widespread accuracy
improvement. The D K200 gain is +0.52 pp, with seven of nine languages improving.

X-CSQA at A is close to its 20% reference; D is more informative at 25.6–28.8%,
but its expert gains remain about half a percentage point. XCOMPS also has
limited headroom above chance at A. At D it provides a clearer, modest signal:
E32 gains +1.29 pp at K12 and +1.99 pp at K200; the latter improves all seven
shared languages. No significance or training-seed robustness is inferred
from these point estimates.

## Relation to validation loss and multilingual coverage

All twelve pilot E32−E1 comparisons have positive mean primary-accuracy gains
and lower mean validation NLL on the exact same task-language cohorts.
Across the eight pilot configurations, Spearman correlation between negative
mean NLL and accuracy is 0.952 for MultiBLiMP, 0.976 for X-CSQA and 1.000 for
XCOMPS. These are descriptive rankings of eight related configurations,
including the A/D regime difference; they are not scaling-law fits or eight
independent training replications.

The more specific coverage-attenuation claim is less consistent. The table
reports the change in the expert accuracy gain from K12 to K200; a positive
value means E32 reduces the observed accuracy penalty relative to E1.

| Task | A interaction, pp | D interaction, pp |
|---|---:|---:|
| MultiBLiMP | +2.22 | +0.50 |
| X-CSQA, PMI | +0.85 | +0.01 |
| XCOMPS | −0.57 | +0.70 |

Mean NLL shows positive attenuation in all six corresponding contrasts.
Accuracy does not: D X-CSQA shows essentially none, and A XCOMPS has the
opposite sign. All twelve K12-to-K200 accuracy changes on the shared cohort
are negative. These endpoints hold the total training budget fixed within
a regime; they do not hold target-language exposure fixed and cannot separate
exposure dilution from interference or mixture changes. They are not the
paper's matched-exposure estimator.

Broader training also helps the newly included languages. For D, comparing
K12 and K200 on the same languages outside K12 gives:

| Task | Newly included languages | E1 gain, pp | E32 gain, pp |
|---|---:|---:|---:|
| MultiBLiMP | 52 | +22.42 | +22.95 |
| X-CSQA | 4 | +3.40 | +4.38 |
| XCOMPS | 10 | +2.42 | +3.72 |

For grammatical agreement, this broad gain accompanies only −1.21 pp at E1
and −0.71 pp at E32 on the nine original shared languages. This is a useful
breadth/depth trade-off, not a general decline in multilingual ability.
Across all 61 supported MultiBLiMP languages, D rises from 71.39% to 90.33%
at E1 and from 71.51% to 90.96% at E32. Keep this broader question separate
from the fixed incumbent-language question.

## Sensitivity and counterexamples

The grammatical-agreement pattern survives token and byte normalization.
On the common cohort, D token-normalized accuracies are 91.85–94.26%, still
well above the reference. The positive MultiBLiMP coverage interaction holds
under all three scoring choices. On languages outside K12, D's K12 raw
scores around 67% fall to 54–55% with token normalization; untrained-language
raw accuracy alone is therefore an unreliable measure of transfer. No length
baseline or contamination audit is established by this analysis.

X-CSQA is more sensitive to answer scoring. For A, its positive PMI
coverage interaction changes sign under raw, token and byte scoring. The
primary metric was frozen before these results; retain this sensitivity
instead of selecting whichever metric supports the desired claim. PMI mean
margins also worsen with experts in both A cells and D/K12 despite slightly
higher accuracy. Correct-answer likelihood and answer discrimination need
not improve in the same way. `primary_margin` in these analysis outputs uses
PMI margins for X-CSQA; the campaign's generic margin summary uses raw margins.

XCOMPS performance differs by distractor type. On the common languages,
D/E32 at K200 scores 64.38% against random negatives, 56.22% against overlap
negatives, 53.80% against taxonomic negatives and 51.67% against co-occurrence
negatives. Its aggregate does not establish uniformly strong semantic
discrimination. A's adverse coverage interaction also persists under token
and byte normalization; D's favorable interaction shrinks to +0.12 pp under
token normalization, compared with +0.70 pp raw.

Newly completed intermediate configurations do not imply a monotonic expert
curve. MultiBLiMP D/E16 exceeds D/E32 at K12 (96.53% versus 96.20%) and K200
(95.67% versus 95.49%). At K200, E32 still has lower NLL. These small
differences need the full grid and seed evidence before any winner claim.
In the available C XCOMPS comparisons, E32 exceeds E16 at K12, K50 and K200.

## Implication for the paper

These exploratory tasks make the interpretation more informative: models learn
grammatical agreement well before they obtain strong commonsense and semantic
discrimination. MultiBLiMP is useful at the smaller regime and as a breadth
probe; D accuracy is close to its ceiling. X-CSQA and XCOMPS remain task-specific
supporting evidence, with their weak small-model and difficult-category results
reported explicitly. Preserve the original six benchmark families; these
post-analysis additions should not replace unfavorable results.

The defensible claim is improved general model quality with task-dependent
accuracy transfer. The results do not establish a universal benchmark scaling
law or uniform expert mitigation of multilingual coverage costs. Full item
evaluation removes the earlier 100-question subsampling limitation, but does
not resolve one-seed uncertainty, task construction, scoring sensitivity,
unequal per-language item counts, or training-data contamination.

The frozen campaign covers all valid questions in the selected splits for
61/16/17 benchmark languages, spanning 66 distinct study languages. MultiBLiMP
languages outside the study's K200 set are not included. Seed-1234 pilot
findings remain provisional pending all 82 finals and the existing B-scale
seed repeats. The manuscript and historical tables have not been changed.

An unrelated CPU collection edge case was repaired during this inspection:
XCOMPS has no English, so its K1 trained-language summary is not applicable.
The replacement collector records null values rather than crashing or
reporting zero accuracy. GPU scoring and submitted evaluation jobs are
unchanged; the operational receipt is documented in the
[campaign report](../../docs/stage1_candidate_benchmark_pilot.md).
