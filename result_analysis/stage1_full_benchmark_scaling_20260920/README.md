# Complete benchmarks versus validation-loss scaling

Current implementation: [`downstream_evaluations/endpoints`](../downstream_evaluations/endpoints/). Supplementary allocation generators are mapped in [cleanup.md](../cleanup.md). Historical reports and artifact paths below are preserved.

## Paired decision accounting (2026-09-22)

`outputs/benchmark_review/stage1_transfer_accounting_20260922_v3/findings.md`
adds exact corrected/broken-answer decompositions for all 12 accuracy
configurations at D and three B seeds (48 interactions). All inputs are
hash-verified, language varieties are collapsed before macro averaging, and
each interaction is checked against the sealed complete report. It distinguishes
mean-distractor NLL from strongest-distractor decision margins and preserves
all normalization/cohort sensitivities. Earlier unversioned/v2 attempts did
not complete; v3 is the verified output.

Reproduce using the bridge-train environment:

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
MPLCONFIGDIR=/tmp/stage1-full-mpl conda run --no-capture-output -n bridge-train \
python -m result_analysis.downstream_evaluations.endpoints.transfer_accounting \
  --analysis outputs/benchmark_review/stage1_complete_diagnostics_20260921_v2 \
  --output outputs/benchmark_review/stage1_transfer_accounting_NEW
```

The manuscript now uses this evidence in a dedicated benchmark-results
subsection and an appendix figure. HellaSwag retains positive expert gains
but corrects fewer errors at broader coverage; XStoryCloze is normalization
sensitive. Mean margins do not determine accuracy, including for MultiBLiMP.
The exact causal effects of exposure, interference, size, and prompting remain
unidentified; no new GPU evaluation was run.

## Complete 14-family analysis (2026-09-21)

The end-to-end analysis uses all 1,148 completed model–benchmark evaluations,
including the 18 additional B-scale seed checkpoints. Canonical output is
`outputs/benchmark_review/stage1_complete_diagnostics_20260921_v2/`:

- `report_final/findings.md`: complete findings, counterexamples and inference limits.
- `report_final/proposed_paper_text.md` and `report_final/proposed_benchmark_table.tex`:
  proposed material, **not applied to the manuscript**.
- `report_final/figures/`: PNG and standalone PDF figures, with loss and accuracy
  units separated; `report_final/tables/`: numerical tables and exclusion audit.
- `examples/`: independently reduced D/B example diagnostics, paired bootstrap
  intervals, and classification confusion matrices for all 82 checkpoints on
  the fixed common-language panel.
- `report_final/verification.json`: independent arithmetic checks and artifact hashes.

The `report/` directory is the pre-review rendering; `report_final/` is the
reviewed version and makes the retrospective study scope explicit. Numerical
results are unchanged between these renderings.

Reproduce with the three commands below, using a fresh output directory. This
is CPU analysis of existing scores; it does not launch evaluations. The first
stage fails on incomplete campaigns. Source snapshots are preserved with the
generated evidence. The earlier complete `_v1` directory is a development
attempt whose example audit stopped at the original MMLU context-truncation
policy; use `_v2`. The `stage1_endpoint_diagnostics_..._v1` directory mentioned
below is the separate historical 35-job partial snapshot.

```bash
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/stage1-full-mpl
analysis_output=outputs/benchmark_review/stage1_complete_diagnostics_NEW
conda run --no-capture-output -n bridge-train python -m \
  result_analysis.downstream_evaluations.endpoints.endpoint_diagnostics \
  --require-complete --output "$analysis_output"
conda run --no-capture-output -n bridge-train python -m \
  result_analysis.downstream_evaluations.endpoints.example_diagnostics \
  --analysis "$analysis_output" --output "$analysis_output/examples"
conda run --no-capture-output -n bridge-train python -m \
  result_analysis.downstream_evaluations.endpoints.complete_report \
  --analysis "$analysis_output"
```

The example audit retains the 62 original Global MMLU left-context truncations
specified in its frozen protocol, verifies identical scoring/truncation counts
across paired models, and retains zero-truncation gates for the newer suites.
Bootstrap intervals are conditional on fixed models and within-language source
blocks; there is no pooled multilingual or training-seed population interval.

Focused checks: `python -m unittest tests.test_stage1_endpoint_analysis -q`
through the same environment. These tests also belong to the Stage 1 science
suite. Historical analyses below retain their original scope and dates.

**2026-09-21 update:** [New endpoint findings](endpoint_findings.md) analyze
all 246 completed MultiBLiMP/X-CSQA/XCOMPS jobs and a frozen 35-job extension
snapshot. They add grammar and external-loss corroboration, mixed commonsense
interactions, and direct classification label-concentration diagnostics. This
supersedes the limited candidate-results snapshot for those completed tasks;
the original six-family analysis below remains the historical reference.

Analysis date: 2026-09-20. **General model-quality scaling transfers to
benchmark accuracy, with strongly task-dependent effect sizes. The specific
expert-by-coverage interaction does not transfer consistently.** This supports
the current paper's cautious downstream interpretation; it does not establish
a benchmark version of the fitted loss law or its matched-exposure attenuation.

This analysis reads the completed full-benchmark campaign and existing loss
evidence. It launches no evaluations and does not change the manuscript or
historical result tables.

Canonical numerical output:
`outputs/benchmark_review/full_final_scaling_20260920_v2/`.
The earlier directory without `_v2` is the initial diagnostic calculation;
the canonical version adds non-English and full-suite sensitivities. Final
figures are under `figures_final/`; `figures/` contains the first plot layout.

The [literature and benchmark-suitability review](interpretation.md) adds a
CPU analysis of correct/incorrect answer losses and token normalization on the
four D E1/E32 × K12/K200 configurations. It explains why task likelihood and
answer discrimination can differ, compares FineWeb/FineWeb2 protocols, and
identifies the smallest useful follow-up. Its verified numerical outputs are
under `score_diagnostics/` in the canonical directory.

The [additional-benchmark audit](candidate_benchmarks.md) ranks multilingual
linguistic, semantic, commonsense, and external-loss candidates against the
sealed K12/K50/K200 language inventories. It records exact overlap, labeled
split availability, sample-size limits, and a proposed final-checkpoint pilot.
Its frozen metadata and coverage outputs are under `candidate_audit_20260920/`
in the canonical directory. That audit preceded the candidate evaluations.
The [first candidate-results analysis](candidate_results.md) now reports the
complete eight-checkpoint pilot and a frozen partial snapshot of the expanded
A40 campaign. It keeps those new tasks separate from the historical six-family
evaluation and does not modify the manuscript.

## Direct comparison with the paper's 100-question results

**The main qualitative downstream conclusions survive. Aggregate expert gains
are similar, but several task effects and appendix numbers need revision.**
This comparison uses the paper's exact 16 D checkpoints (approximately 590M
active parameters, 32B tokens, seed 1234); K1 is excluded from the multilingual
summaries. It does not substitute averages over the A–D model sizes below.
The 100-question cap applied to the downstream benchmarks, not the validation
losses used to fit the paper's scaling law. Those loss measurements and fitted
results are unchanged by this benchmark rerun.

For E32 minus E1, averaging trained languages within tasks and the six tasks
equally, normalized-accuracy gains are:

| Training languages | Paper: 100 questions/language | Full evaluation, original language sets | Full evaluation, expanded language sets |
|---|---:|---:|---:|
| K12 | +1.638 pp | +1.537 pp | +1.683 pp |
| K50 | +0.687 pp | +0.645 pp | +0.580 pp |
| K200 | +0.684 pp | +0.623 pp | +0.607 pp |

The original-language column retains the paper's exact task-language membership
policy. All 2,352 historical multilingual rows have a counterpart in the new
evaluation. It controls language composition, but is **not a pure sample-size
intervention**: full Global MMLU replaces Lite, and English ARC expands its
question population. The expanded column additionally includes the newly
supported languages and the documented Estonian alias correction. It has
44/117/203 trained task-language cells at K12/K50/K200, versus 38/99/172 before.
The same selected labeled evaluation splits are fully evaluated for every
checkpoint, except the 55 approved invalid source questions.

The paper's claims of positive average expert gains, positive raw-accuracy
gains, and positive gains after omitting any single task all still hold.
**E32 now has the highest normalized aggregate at all three K settings**;
the old statement that E16 ranks highest at K50 no longer holds. Intermediate
expert settings remain nonmonotonic, including E4 exceeding E16 at K200.

Per-task E32−E1 normalized gains, **paper → full expanded evaluation**:

| Benchmark | K12 | K50 | K200 |
|---|---:|---:|---:|
| Belebele | +0.250 → +0.111 | −0.302 → −0.080 | −0.390 → −0.218 |
| Global MMLU, Lite → full | +0.444 → +0.204 | +0.533 → +0.270 | +0.733 → +0.117 |
| HellaSwag | +2.000 → +2.803 | +1.750 → +1.443 | +0.867 → +0.970 |
| ARC Easy / Uhura | +4.000 → +3.662 | +2.500 → +0.215 | +2.167 → +2.001 |
| XCOPA | +2.333 → +1.900 | +1.143 → +1.250 | +1.000 → +0.255 |
| XStoryCloze | +0.800 → +1.416 | −1.500 → +0.384 | −0.273 → +0.517 |

Units are percentage points. Signs agree in 16/18 task-by-K comparisons.
Both sign changes are XStoryCloze, whose negative K50/K200 point estimates
become positive on the same languages. ARC's K50 estimate is much smaller;
Global MMLU's gains also shrink. These are observed effect changes, not
significance statements. Similar aggregate gains do not imply unchanged
individual-task evidence. The six-panel comparison is
`paper_comparison/paper_vs_full_expert_gains.pdf` (also PNG).

The paper's central downstream caution also survives: normalized benchmark
accuracy does not consistently reproduce the loss-based coverage attenuation.
For K12→K200 on the **same original K12 benchmark-language cohort**:

| Measure | Paper | Full evaluation, original languages |
|---|---:|---:|
| E1 normalized-accuracy change | −1.763 pp | −1.162 pp |
| E32 normalized-accuracy change | −3.467 pp | −1.823 pp |
| E32 minus E1 coverage-change interaction | −1.704 pp | −0.661 pp |
| E1 validation-loss increase | +0.19485 nats | unchanged |
| E32 validation-loss increase | +0.12254 nats | unchanged |

The normalized-accuracy discrepancy remains but is smaller. **Under raw
accuracy, the new original-cohort declines are essentially equal:** −1.666 pp
at E1 and −1.653 pp at E32 (interaction +0.014 pp). Thus the rerun does not
support a metric-independent claim that experts amplify the accuracy decline.
With the expanded fixed K12 benchmark cohort, normalized declines are −1.315
and −2.170 pp (interaction −0.855 pp); the raw interaction is −0.086 pp.
None of these fixed-total-token endpoint contrasts is the paper's matched-
target-exposure loss estimator.

The breadth/depth directions also survive, with changed magnitudes. Averaging
equally across expert settings, tasks and languages within tasks, newly
trained languages gain +1.917 pp versus the old +0.594 pp on the original
language sets; the incumbent cohort declines −1.807 pp versus −2.621 pp.
Expanded sets give +1.937 and −1.971 pp, respectively. These changes cannot
identify interference separately from target exposure and mixture composition.

The manuscript still contains the historical evaluation. Updating it should
replace the benchmark numbers, figures, coverage table, Lite/split/sample
description, K50 winner, breadth/depth magnitudes, and small-sample limitation.
Retain the modest-gain and non-transfer conclusions, and the one-seed and
exposure limitations. Complete evaluation reduces question-subsampling
uncertainty; it does not add independent training seeds to the paper's D grid.

Reproducible comparison outputs are under the canonical output's
`paper_comparison/`: `expert_gains_equal_task.csv`,
`expert_gains_by_task.csv`, `equal_task_means.csv`, `task_means.csv`,
`fixed_cohort_coverage_changes.csv`, `fixed_cohort_interactions.csv`,
`leave_one_task_out.csv`, the figure, and `verification.json`.
Source/table hashes and all 16 exact checkpoint paths and token counts were
checked. The three paper headline gains and both original-cohort declines
were reproduced; the new aggregates also match the independent full-suite
analysis. The figure was visually inspected.

## What is compared

All 82 final checkpoints and all six complete benchmark families are retained:
492 benchmark results, 18,532 language rows, and 83,798,670 question evaluations.
The only source exclusions are the previously approved 55 invalid questions.
The source metrics payload and sealed campaign hashes are checked. All 492
benchmark specifications match the original checkpoint paths and actual token
counts. The primary validation-loss release and additional B-seed loss reports
are hash-verified.

For the primary loss/accuracy comparison, each benchmark uses its fixed
intersection with the original K12 training languages. The same languages have
measured trained-language validation loss at K12, K50, and K200. This gives
**48 primary configurations**: four active sizes × four expert counts × three
multilingual K settings, seed 1234. Language weights are equal within each task.
All evaluation questions in each included language are used.

This cohort has 12 languages in Belebele, 12 in full Global MMLU, 10 in
HellaSwag, **only English in ARC Easy / Uhura**, four in XCOPA, and five in
XStoryCloze. ARC's primary-cohort result therefore says nothing by itself about
African-language scaling. Full-suite, trained-at-current-K, non-English shared,
and fixed-English sensitivities are retained separately. Fixed-English analysis
also includes K1, giving all 64 primary endpoints. Cohorts are never silently
changed within a K contrast.

The primary accuracy is the existing length-normalized continuation-likelihood
metric, `acc_norm`. Raw `acc` is a sensitivity throughout. Raw validation NLL is
averaged over exactly the same language cohort as accuracy. The language-specific
unigram subtraction is constant on this fixed cohort, so it changes neither
loss differences nor loss/accuracy correlations.

The A/B/C/D endpoints have approximately 92.8M/190.3M/349.2M/589.8M active
parameters and 8B/16B/32B/32B training tokens. A→D comparisons jointly change
size and duration. The C→D contrast below holds total tokens at the identical
observed 32,000,442,368 tokens, expert count, K and evaluation languages fixed.
It is a comparison of the observed recipes, not a new isolated parameter
intervention.

## General quality scaling is visible, but magnitudes differ

Here ρ is Spearman correlation between **negative validation NLL** and
normalized accuracy across the 48 configurations. Expert gain is E32−E1,
averaged equally over the 12 size-by-K cells. C→D is averaged over the 12
expert-by-K cells. Gains are percentage points (pp), not relative percentages.

| Benchmark | Shared languages | ρ | E32−E1, shared cohort | Positive expert contrasts | C→D gain at fixed 32B | E32−E1, all benchmark languages |
|---|---:|---:|---:|---:|---:|---:|
| Belebele | 12 | 0.875 | +0.051 pp | 7/12 | +0.333 pp | −0.055 pp |
| Full Global MMLU | 12 | 0.863 | +0.169 pp | 10/12 | +0.140 pp | +0.074 pp |
| HellaSwag | 10 | 0.982 | +1.436 pp | 12/12 | +1.419 pp | +0.618 pp |
| ARC Easy / Uhura | 1, English | 0.982 | +2.308 pp | 12/12 | +1.256 pp | +0.064 pp |
| XCOPA | 4 | 0.941 | +1.167 pp | 10/12 | +1.200 pp | +0.635 pp |
| XStoryCloze | 5 | 0.958 | +0.792 pp | 10/12 | +0.799 pp | +0.540 pp |

Validation loss improves in all 12 E1→E32 contrasts and all 12 C→D contrasts
for every benchmark's shared cohort. Accuracy is less uniform: adjacent expert
increases improve normalized accuracy in 20/36, 26/36, 32/36, 28/36, 25/36 and
23/36 settings in the table's order. Thus a general association is not a
guarantee that adding experts improves every task or setting.

The association is not solely an artifact of pooling different K settings:
within-K correlations range from 0.785–0.870 for Belebele, 0.818–0.912 for MMLU,
0.982–0.988 for HellaSwag, 0.971–0.985 for English ARC, 0.876–0.944 for XCOPA,
and 0.921–0.974 for XStoryCloze. Excluding English from the shared cohort gives
overall correlations 0.849, 0.792, 0.980, 0.875 and 0.944 for the five remaining
tasks respectively. There is no non-English ARC language in the K12 intersection.

Individual languages remain heterogeneous. Median per-language correlations
are 0.703, 0.573, 0.971, 0.982, 0.833 and 0.923. Hindi Belebele has −0.176;
Hindi and Vietnamese MMLU have −0.057 and −0.124. These are descriptive values
over dependent configurations, not separate significance tests.

### Interpretation within each benchmark

- **HellaSwag:** the clearest multilingual transfer of general quality scaling.
  It has positive endpoint expert gains in all 12 primary shared-cohort cells,
  consistently positive C→D gains, and high correlations in every shared
  language. Both raw and normalized accuracy support this finding.
- **XStoryCloze:** strong general loss/accuracy alignment and positive C→D gains
  in all 12 cells, but intermediate expert settings and the coverage interaction
  depend more on scoring normalization.
- **XCOPA:** meaningful average expert and size gains, with larger irregularity
  and seed sensitivity than HellaSwag. The expert–coverage interaction changes
  sign across the three B seeds.
- **Belebele:** model ordering broadly follows loss, but extra experts have
  almost no average normalized-accuracy benefit. Full-language expert gains
  average slightly below zero. Larger active size transfers more clearly than
  expert expansion, although neither is universally beneficial by language.
- **Global MMLU:** model ordering tracks loss, but absolute accuracy differences
  are small. The D/E32/K200 full 42-language mean is **25.707% normalized** and
  **24.161% raw**, versus a 25% uniform-choice baseline. A high rank correlation
  here should not be described as strong demonstrated MMLU capability.
- **ARC Easy / Uhura:** English scales clearly. That result does not extend
  uniformly to the multilingual suite: the full seven-language mean expert gain
  is only +0.064 pp normalized (+0.575 pp raw), compared with +2.308 pp on English.
  The K12 shared-cohort analysis cannot establish African-language loss/accuracy
  scaling because those languages are outside that cohort.

The all-language column uses each benchmark's entire evaluation population,
including languages absent from narrower training mixtures. It is a sensitivity
for complete-benchmark performance, not the same estimand as incumbent-language
performance. Neither column substitutes a changing language cohort across K.

## The coverage interaction generally differs from the loss result

Define the accuracy interaction as

`I_acc = (Acc[E32,K200] − Acc[E1,K200]) − (Acc[E32,K12] − Acc[E1,K12])`.

Define the loss interaction with improvement positive:

`I_loss = (L[E1,K200] − L[E32,K200]) − (L[E1,K12] − L[E32,K12])`.

Both positive means expert expansion helps more at broader coverage. A positive
loss interaction and negative accuracy interaction therefore represent opposite
responses under the same endpoint comparison. The latter does not imply that
experts are harmful at K200: their gain can remain positive but be smaller.

| Benchmark | Mean accuracy interaction over A–D | Positive accuracy interactions | Positive loss interactions |
|---|---:|---:|---:|
| Belebele | −0.352 pp | 1/4 | 4/4 |
| Global MMLU | −0.062 pp | 1/4 | 4/4 |
| HellaSwag | −1.042 pp | 0/4 | 4/4 |
| ARC Easy / Uhura, English | −0.242 pp | 2/4 | 2/4 |
| XCOPA | −0.425 pp | 1/4 | 4/4 |
| XStoryCloze | −1.231 pp | 0/4 | 4/4 |

The primary endpoint loss interaction is positive in **22/24** task-by-size
comparisons; the normalized-accuracy interaction is positive in **5/24**.
These are descriptive dependent comparisons, not 24 training replications.
The negative mean interactions persist without English for Belebele, MMLU,
HellaSwag and XStoryCloze; XCOPA becomes mixed (mean +0.117 pp).

At the replicated B size, three-seed results are:

| Benchmark | E32−E1 gain at K12 | Gain at K200 | Mean interaction | Seed interaction range | Positive seeds |
|---|---:|---:|---:|---:|---:|
| Belebele | +0.793 pp | +0.265 pp | −0.528 pp | −0.565 to −0.500 | 0/3 |
| Global MMLU | +0.263 pp | +0.055 pp | −0.208 pp | −0.400 to −0.068 | 0/3 |
| HellaSwag | +1.784 pp | +0.632 pp | −1.152 pp | −1.188 to −1.091 | 0/3 |
| ARC Easy / Uhura, English | +1.922 pp | +1.852 pp | −0.070 pp | −1.684 to +1.010 | 2/3 |
| XCOPA | +1.250 pp | +2.100 pp | +0.850 pp | −0.500 to +2.200 | 2/3 |
| XStoryCloze | +1.553 pp | +0.207 pp | −1.346 pp | −1.549 to −1.231 | 0/3 |

The loss interaction is positive in all three B seeds for all six shared
cohorts. For Belebele, MMLU and HellaSwag, the accuracy interaction is negative
in every B seed under **both** raw and normalized accuracy. XStoryCloze's raw
interaction is mixed across seeds despite the uniformly negative normalized
interaction. ARC and XCOPA do not give a consistent positive interaction.

These are **fixed-total-token final endpoints**, not matched target-language
exposure. Broader K reduces incumbent exposure and changes mixture composition.
The paper's 83% matched-exposure loss attenuation is a different estimand.
The full final-checkpoint benchmarks cannot confirm or refute a matched-exposure
benchmark interaction without additional benchmarked training horizons.

## Limits and implication for the paper

The primary 64-cell grid has one seed; independent replication is restricted to
B/E={1,16,32}/K={1,12,200}. Correlations are in-sample descriptive associations
across configurations, not held-out predictive validation of a benchmark law.
No benchmark power-law exponents or formal significance claims are fitted.
Languages, translated questions, benchmark families and settings are dependent.
Complete evaluation eliminates the previous 100-question cap, not training-seed
uncertainty, mixture/exposure confounding, or potential pretraining contamination.

Suggested interpretation: **Full evaluations corroborate broad quality scaling
and task-dependent expert benefits, especially on HellaSwag and story/causal
completion. They do not show that the coverage-penalty attenuation measured in
validation loss generally appears in final-checkpoint accuracy.** Retain the
paper's distinction between modest downstream gains and its stronger loss-based
interaction claim. A direct downstream test of the latter needs common-language
benchmarks at matched target exposure, not interpolation from these endpoints.

## Reproduction and checks

Run from the repository root in the bridge-train environment:

```bash
PYTHONPATH=src:. conda run -n bridge-train python -m result_analysis.downstream_evaluations.endpoints.analyze \
  --campaign outputs/stage1_benchmark_jointmoe/stage1_full_final_h100_20260920 \
  --source-campaign outputs/stage1_benchmark_jointmoe/stage1_abcd_jointmoe_all_readouts_a40_v2 \
  --membership-map external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/tables/benchmark_training_membership_map.json \
  --output outputs/benchmark_review/full_final_scaling_new

PYTHONPATH=src:. conda run -n bridge-train python -m result_analysis.downstream_evaluations.endpoints.plot \
  --source outputs/benchmark_review/full_final_scaling_new \
  --output outputs/benchmark_review/full_final_scaling_new/figures

PYTHONPATH=src:. conda run -n bridge-train python -m result_analysis.downstream_evaluations.endpoints.compare_paper \
  --paper external/research/master_thesis/stage1_paper_naacl2027_scaling_laws \
  --analysis outputs/benchmark_review/full_final_scaling_new \
  --output outputs/benchmark_review/full_final_scaling_new/paper_comparison
```

All three commands require a fresh output directory. This session used the same
environment through `conda run -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train`.
`analyze.py` owns source validation, language mapping, matched contrasts and
summaries; `plot.py` reads hash-verified tables only. `compare_paper.py` owns
the historical versus full D-endpoint comparison. Existing benchmark and loss
artifacts remain unchanged.

The new Global MMLU short-code mappings explicitly use the study's corpus IDs,
including `fa→fas_Arab` and `fil→fil_Latn`. Belebele retains the paper's
`zho_Hans→cmn_Hani`, exclusion of `zho_Hant` from one-to-one loss joins, and adds
`est_Latn→ekk_Latn`. Unmatched benchmark variants remain in full-suite accuracy
but have no invented validation loss. The complete map is exported.

The source receipt is `verification.json`. An additional direct calculation
from the original metric CSV checked all **72 raw/normalized, task/seed/size
four-corner interactions**, with error below 1e-10 pp. It also verified that
primary realized exposure is identical across E, sums to total tokens, and
raw/unigram-adjusted loss contrasts coincide (`independent_checks.json`).
All three rendered figures were visually inspected.

Key tables: `benchmark_summary.csv`, `cohort_metrics.csv`,
`loss_accuracy_correlations.csv`, `language_correlations.csv`,
`expert_contrasts.csv`, `size_contrasts.csv`, `coverage_interactions.csv`,
`b_seed_interactions.csv`, and `b_seed_summary.csv`. Language-level joined
inputs, checkpoint bindings and mapping membership are also retained.

Figures: `loss_accuracy_by_benchmark.pdf`, `expert_scaling_by_benchmark.pdf`,
and `loss_vs_accuracy_interaction.pdf`, each with a PNG preview and a hash
manifest under the canonical output's `figures_final/` directory.
