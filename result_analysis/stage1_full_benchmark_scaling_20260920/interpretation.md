# Interpreting benchmark scaling and benchmark suitability

Date: 2026-09-20. This report combines the completed benchmark analysis with
primary literature and a new CPU analysis of saved answer scores. It does not
change the manuscript, scoring protocol, training data, or benchmark results.

## Assessment

The benchmark families are defensible. The evidence supports **better language
modeling and modest, task-dependent downstream gains**, but does not establish
that expert capacity mitigates the multilingual accuracy penalty. These are
different claims. Uneven transfer is consistent with related research, but that
precedent cannot establish the cause of our results or excuse an absent effect.

The full evaluation preserves the original paper's positive aggregate expert
gains. On the paper's D grid, E32 minus E1 is +1.683/+0.580/+0.607 percentage
points at K12/K50/K200 on the expanded, trained-language equal-task aggregate.
The corresponding old estimates were +1.638/+0.687/+0.684 points. See the
[direct paper comparison](README.md#direct-comparison-with-the-papers-100-question-results)
for the original-language sensitivity and variant/split changes.

The main qualification concerns the specific interaction. A better average
validation loss need not imply a proportionally better multiple-choice score.
Nor does a positive correlation across model sizes imply that an E-by-K
interaction transfers. Even a monotone nonlinear loss-to-accuracy mapping can
change differences of differences because its slope varies across regimes.
Moreover, our final checkpoints hold total training tokens fixed across K;
they do not hold each language's exposure fixed. Their interaction is not the
paper's matched-target-exposure attenuation estimator.

## What related studies establish

| Primary source | Relevant evidence | Implication and boundary for this study |
|---|---|---|
| [Abnar et al., ICML 2025, Parameters vs FLOPs, section 4](https://arxiv.org/html/2501.12370v3#S4) | Several task groups track pretraining loss closely, but sparser models transfer worse on reading comprehension at comparable pretraining loss. | A direct MoE precedent for task-dependent transfer. Their proposed inference-compute explanation is a hypothesis; our expert contrasts hold active size fixed, so it cannot simply be imported. |
| [Clark et al., ICML 2022, Unified Scaling Laws for Routed Language Models, appendix E](https://proceedings.mlr.press/v162/clark22a/clark22a.pdf) | Expert and size scaling coefficients differ across downstream datasets. | Validation-loss gains need not have one universal task conversion. Their appendix analyzes downstream likelihood; it does not demonstrate our multilingual accuracy interaction. |
| [Schaeffer et al., ICML 2025](https://proceedings.mlr.press/v267/schaeffer25b.html) | Across five model families and twelve multiple-choice tasks, successive transformations from loss to answer selection reduce predictability. Correct and incorrect answer scores both matter. | Analyze conditional answer loss, distractors, margins, and accuracy together. Smooth metrics alone are not a guaranteed solution. |
| [Bhagia et al., COLM 2025, model ladders](https://arxiv.org/html/2412.04403v2) | Predicts task loss first, then accuracy; performance varies by task, with successful MMLU/HellaSwag predictions and larger errors elsewhere. | Task losses are useful intermediate measurements. Neither universal predictability nor universal unpredictability is justified. Their English, five-shot setup and much larger target training budgets differ from ours. |
| [ATLAS](https://arxiv.org/abs/2510.22037) and [He et al., multilingual scaling](https://arxiv.org/abs/2410.12883) | Their central multilingual scaling analyses concern held-out language-modeling loss. | Our loss law should be judged on its own identification and predictive validation. A benchmark version is an additional empirical claim, not an automatic consequence of that literature. |

None of these is a replication of our expert-count-by-language-coverage
experiment. Similar qualitative behavior is context, not external confirmation.

## FineWeb and multilingual evaluation practice

**FineWeb is English; FineWeb2 is the relevant multilingual comparison.**
FineWeb selects CommonsenseQA, HellaSwag, OpenBookQA, PIQA, SIQA, WinoGrande,
ARC, and MMLU for informative early evaluation. It uses 1.71B dense models,
roughly 28B-token filtering ablations and 350B-token confirmation runs, with
two training/data seeds. It caps large benchmarks at 1,000 examples during
training; full evaluation and independent training replication address
different uncertainties. [FineWeb, section 3.1](https://arxiv.org/html/2406.17557v2#S3.SS1)

FineWeb2 selects 84 of 197 **task-language combinations** across nine canary
languages using reference-model signal, noise, and above-chance criteria.
Ordering consistency is discussed but not a hard selection threshold. It
uses zero-shot continuation scoring, generally token normalization and PMI for
some knowledge tasks; Arabic Belebele is a character-normalized exception.
Its aggregates adjust for chance and balance task categories. Models are
separate 1.46B dense monolingual runs trained for 29/100/350B tokens.
[FineWeb2, sections 3 and A.5](https://arxiv.org/html/2506.20920v1)

XGLM also evaluates multilingual reasoning and understanding with tasks such
as XCOPA and XStoryCloze. These families are established choices; a familiar
name still does not guarantee informative measurements for every language and
training scale. [XGLM, EMNLP 2022](https://aclanthology.org/2022.emnlp-main.616/)

Our largest ladder has 589.824M active parameters, with 9.732B total parameters
at E32, and 32B total training tokens shared across up to 200 languages. At
K200, the original twelve languages receive a median 0.697B tokens each
(range 0.322–1.819B). Tokenizers also differ, so token counts are not identical
text budgets across studies. A similar total training-token headline therefore
does not imply comparable per-language exposure or active capacity. This makes
weak task performance plausible; it does not prove undertraining is the cause.

## New analysis: answer learning versus answer discrimination

`score_diagnostics.py` reanalyzes the four D/seed-1234 configurations
E={1,32} × K={12,200}. It uses every available question in each benchmark's
fixed intersection with the K12 languages: 44 task-language cells, 284,874
questions per configuration, and 1,139,496 question evaluations overall.
No new GPU work or question sampling was needed. ARC in this cohort is English
only. The full expanded language sets are a different descriptive scope.

For a question with correct option y, we measure
`gold_nll = -log p(y | context) / scored_tokens(y)`. We also retain each
incorrect option's loss, the correct-minus-best-incorrect score margin,
option-softmax cross entropy, and raw/character/token-normalized accuracy.
Character/token option softmaxes are diagnostic distributions, not calibrated
generative probabilities. Correct-answer loss is not corpus validation loss.

Define loss expert gain as `L(E1) - L(E32)` and accuracy expert gain as
`A(E32) - A(E1)`. The interaction is expert gain at K200 minus expert gain at
K12. Positive values mean more expert benefit at broader coverage.

| Fixed benchmark-language cohort | Corpus loss interaction, nats | Correct-answer loss interaction, nats/token | Character accuracy interaction, pp | Token accuracy interaction, pp |
|---|---:|---:|---:|---:|
| Belebele, 12 languages | +0.0861 | +0.0711 | −0.426 | +0.287 |
| Global MMLU, 12 | +0.0861 | +0.0203 | +0.094 | −0.217 |
| HellaSwag, 10 | +0.0770 | +0.0664 | −1.314 | −1.082 |
| ARC Easy, English | −0.0222 | −0.1334 | −1.347 | +0.421 |
| XCOPA, 4 | +0.0904 | −0.1265 | −1.200 | −0.350 |
| XStoryCloze, 5 | +0.0809 | +0.0464 | −0.940 | −0.754 |

The greater broad-coverage expert benefit appears in correct-answer loss for
four tasks. ARC's interaction is negative in both corpus and answer loss;
XCOPA disagrees. Thus answer loss shares the corpus interaction's sign in five
of these six dependent task summaries, but it is not a universal transfer law.

**HellaSwag illustrates the distinction particularly clearly.**

| E32 improvement over E1, same ten languages | K12 | K200 |
|---|---:|---:|
| Correct-answer loss reduction, nats/token | 0.04356 | 0.10994 |
| Mean incorrect-answer loss reduction, nats/token | 0.00444 | 0.08929 |
| Improvement in correct-versus-mean-incorrect token score gap | 0.03912 | 0.02066 |
| Character-normalized accuracy gain, pp | 2.803 | 1.490 |

Correct answers improve more at K200, but incorrect answers improve much more
too. Consequently the gain in the mean relative score gap is smaller. This
supports distinguishing learning answer continuations from discriminating
answers. It is consistent with a general fluency contribution, but does not
identify fluency as the causal mechanism. A mean gap also does not determine
how many individual questions cross the decision boundary.

XCOPA supplies a counterexample in the other direction: at K200, experts
increase correct-answer NLL by 0.0928 nats/token, yet improve raw accuracy by
1.95 points and character accuracy by 0.70 points. Incorrect-answer NLL rises
more. Better conditional correct-answer loss is therefore neither a necessary
nor sufficient description of every observed accuracy improvement.

**Changing normalization does not resolve the discrepancy.** Token scoring
changes the interaction signs for individual tasks, but only two of six
interactions are positive, versus one under character scoring and three under
raw scoring. Retain all original metrics; these sensitivities are exploratory,
not grounds to choose whichever metric favors the hypothesis. PMI would
require additional unconditional answer scores; it cannot be reconstructed
from the saved conditional scores alone.

This diagnostic is one D seed. The existing B three-seed analysis already
finds negative accuracy interactions for Belebele, MMLU, and HellaSwag under
both raw and character scoring in all three seeds. The present findings do
not turn those observations into a positive downstream interaction. There
are no new significance claims, independent-language assumptions, or fitted
downstream scaling coefficients here.

## Which benchmarks should we keep or change?

| Current family | Evaluated languages | Recommended role |
|---|---:|---|
| HellaSwag / Okapi | 32 | Keep as a strong observed scaling signal. Retain likelihood, relative-score, and accuracy views; translation variants require explicit provenance. |
| XStoryCloze | 11 | Keep as a useful continuation task. The full data changed two old negative expert-gain estimates to positive, demonstrating why complete evaluation mattered. |
| XCOPA including English COPA | 12 | Keep as a complementary causal-choice task. Show raw and normalized sensitivities; its answer-loss counterexample is informative. |
| Belebele | 122 | Keep for broad reading coverage. Gains are small; task loss and margins complement accuracy, and prompt/normalization sensitivity needs independent validation. |
| Full Global MMLU | 42 | Keep as a knowledge probe and disclose limited discrimination at this scale. Do not use it as the principal early-capability measurement without protocol validation. |
| ARC Easy / Uhura | 7 | Keep, reporting English and African-language results separately. The common-K12 scaling cohort contains only English. |

At D/E32/K200, full Global MMLU's equal-language character-normalized accuracy
is 25.71%, against a 25% uniform-choice baseline; 30 of 42 languages are at or
below 26%. Raw accuracy is 24.16%. These descriptive floor observations are
not tests of statistical indistinguishability from chance and do not establish
absence of useful knowledge. They show why this protocol provides little
accuracy separation in much of the current regime.

Across the suite, only **103 distinct K200 training language identifiers** have
benchmark coverage under the audited mappings. More questions and translated
copies do not create coverage of all 200 training languages, nor independent
training replications. The conclusions must retain that scope.

I would not replace the suite after observing its results. For a future,
independently validated extension, pilot XWinograd and multilingual
CommonsenseQA/PIQA variants, plus native-language reading or extractive QA in
a small diverse language panel. These are candidates, not guaranteed stronger
signals. A generative/extractive probe can add capabilities not directly
tested by selecting a supplied option, but first establish usable signal in
these base models. Adding substantially harder reasoning exams alone would
not address the present floor issue.

## Smallest useful follow-up and paper implications

1. Preserve the complete suite and publish task-level results alongside the
   current aggregate. Keep fixed language cohorts for cross-K comparisons;
   separately show all supported languages and newly trained languages.
2. Extend the saved-score analysis to the remaining sizes and B seeds before
   promoting this four-configuration diagnostic to a headline claim. Evaluate
   uncertainty with paired questions and independent training seeds; account
   for shared passages and translated instances when estimating question
   uncertainty.
3. Freeze a small independent protocol pilot for MMLU/Belebele: existing
   continuation format, token normalization, and a documented PMI variant.
   Judge informativeness against training progression, independent seeds,
   task validity, and above-chance discrimination, **not whether E32 wins**.
   Disclose any resulting protocol change and retain the original results.
4. If the intended claim is specifically downstream mitigation of the
   multilingual penalty, evaluate the same E-by-K contrasts at matched
   realized target exposure. The final-only 32B-total-token grid does not
   isolate this. More benchmark families cannot repair that mismatch.
5. Add chance-adjusted/category-balanced aggregation only as an explicitly
   labeled sensitivity, using the actual choice counts. ARC has variable
   numbers of options. Avoid silently clipping negative scores or replacing
   the established primary aggregate after seeing the results.

The defensible paper interpretation is: expert capacity improves multilingual
predictive modeling and produces modest average benchmark gains; the size of
those gains and the coverage interaction depend on the task and scoring
metric. The new answer-score evidence offers a concrete explanation for part
of the loss/accuracy gap, while retaining counterexamples. It supports a more
precise boundary on practical claims, not a universal benchmark scaling law.

## Reproduction and verification

Canonical numerical directory:
`outputs/benchmark_review/full_final_scaling_20260920_v2/`.
The additional tables and provenance are in `score_diagnostics/`:
`language_diagnostics.csv`, `benchmark_diagnostics.csv`, `expert_gains.csv`,
`coverage_interactions.csv`, `paired_answer_changes.csv`, `verification.json`,
and `interpretation_checks.json`.

The score analysis validates frozen payload hashes, request/score bindings,
complete option coverage, fixed scored-token counts, parity/replica gates,
and dropless routing. All 24 raw and character macro accuracies reproduce the
existing analysis. An independent scalar reconstruction reproduces all 16
XCOPA language-model gold/distractor losses; all 264 paired corrected/broken
answer counts reproduce their language-level accuracy gains. Source and CSV
hashes are recorded. No selected question was context-truncated.

Run with a fresh output directory (the command refuses to overwrite one):

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  conda run --no-capture-output -n bridge-train python \
  -m result_analysis.stage1_full_benchmark_scaling_20260920.score_diagnostics \
  --campaign outputs/stage1_benchmark_jointmoe/stage1_full_final_h100_20260920 \
  --analysis outputs/benchmark_review/full_final_scaling_20260920_v2 \
  --output /tmp/stage1_answer_score_diagnostics
```

The live run used this cluster's explicit `bridge-train` environment prefix.
The existing [README](README.md) documents the complete campaign and paper
comparison; this report supplies interpretation and the new diagnostic only.
