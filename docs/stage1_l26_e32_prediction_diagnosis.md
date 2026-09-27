# L26/E32 prediction diagnosis — 2026-09-12

## Conclusion

**ATLAS's endpoint advantage is dominated by mean-bias cancellation, not better
modelling of expert-count effects.** Both ATLAS and M6-ND predict an improvement
from the smaller D/E32 model at 32B tokens that the new L26/E32 endpoint does not
deliver. ATLAS starts from a pessimistic error on that smaller E32 model; this
partly cancels its excessive predicted improvement.

The clearest remaining lead is an exposure/repetition-associated performance
shift. Every language where the new endpoint is worse than D/E32 at 32B has an
exposure-to-unique-inventory ratio above four. This is consistent with a
repeated-data/overtraining limitation, but does not prove it: size, duration,
LR and execution topology change together, and there is only one L26 endpoint.
It does **not** establish local overfitting of the fitted law specifically.

All numerical comparisons below use the frozen E32-fold coefficients and the
same 200 languages unless stated otherwise. Other folds and all-data M2 remain
separate in the machine-readable outputs. Nothing was refitted or resubmitted.

## 1. Comparability audit

Verified from actual artifacts:

- All 200 validation target-token hashes, unigram hashes and sums, special-token
  masks, vocabularies and token denominators match the D/E32 evaluation exactly.
- Validation sequence length 2048, microbatch 8, initial context token 2, seed,
  and validation/corpus manifests match.
- Saved training prefixes, order and mixture weights, tokenizer and RNG config
  match. Saved Adam settings, weight decay, clipping and precision match;
  peak LR is the size-specific difference: D `0.0001895110971453413`, L26
  `0.00010017337354820424`.
- All eight cooldown ranks attest to restoring step 217233 and 26,829,184
  samples before updating. The selected parent is not the excluded failed
  cooldown. Final full-state audit: step 269634 and 33,536,512 samples.
- Across all eight trunk/cooldown segments, sample increments equal step
  increments times the segment's GBS; scheduler sample counts agree. Every
  resumed segment enables optimizer and RNG loading.
- All eight logs contain finite loss/gradient measurements and zero observed
  NaN/skip counters. This audits logged measurements, not every optimizer step.
- Warmup remains 130M tokens, batch ramp 32→64→128, and the saved WSD cooldown
  fractions are 0.20000492 for D and 0.20000076 for L26.

Still unresolved:

- D uses PP1/EP4 and expert overlap; L26 uses PP4/EP2 and selective recomputation.
  Shape-dependent BF16/top-1 differences are possible; independent L26
  cross-topology loss parity has not been measured.
- Frozen evaluator source review confirms shifted causal targets, padding and
  special-target exclusion, eval/no-grad execution, float64 sufficient-statistic
  accumulation, and selection of pipeline-last, DP-reduced statistics. Static
  review and matching targets cannot prove identical GPU logits.
- L26 routing diagnostics are disabled for PP4. There is no new routing-health
  claim. Following the LR prescription also does not demonstrate LR optimality.

The complete saved-config diff, segment-state table, hash bindings and explicit
pass/unresolved ledger are retained. No checked evidence indicates a wrong
checkpoint, different validation population, or broken resume; this is not a
blanket certification of every training/evaluation implementation detail.

## 2. Why ATLAS wins this endpoint

Bias is prediction minus observation; negative means overly optimistic loss.

| Predictor | Endpoint RMSE | Mean bias | Bias-centered RMSE, diagnostic only |
|---|---:|---:|---:|
| Full active ATLAS, positive T100/L10 | 0.243523 | −0.040347 | 0.240158 |
| Full M6-ND | 0.333671 | −0.232023 | 0.239795 |

The identity `MSE = squared mean bias + residual variance` reproduces exactly.
M6-ND has slightly *lower* residual variance, so its larger mean bias explains
the entire RMSE disadvantage. Centering uses the observed answers and is **not**
an improved deployable forecast or evidence that language errors are small.

The bias bridge from the observed D/E32/32B point explains the cancellation:

| Predictor | Bias at D/E32/32B | Predicted improvement to L26 | Actual improvement | Final bias |
|---|---:|---:|---:|---:|
| Full active ATLAS | +0.127207 | +0.155857 | −0.011697 | −0.040347 |
| M6-ND | −0.037121 | +0.183206 | −0.011697 | −0.232023 |

`Final bias = starting bias − (predicted improvement − actual improvement)`.
Both forecast excessive gains. ATLAS's starting pessimism offsets that error.
Its advantage is genuine for the fixed endpoint score, but does not mean it
correctly explains why this model achieved that loss.

At the new endpoint, M6-ND's mean floor/capacity/data contributions are
−5.250902/+0.366014/+0.358742. ATLAS's are
−4.886122/+0.140598/+0.411054. The terms reconstruct their predictions; they
are coupled fitted coordinates, not independently measured causal mechanisms.
The existing M6/M5-ND/J0-ND comparisons and local size/duration slopes are
retained without switching terms off or fitting new coefficients.

## 3. Expert-count sensitivity is a different test

On the exact matched D/K200/32B E1→E32 contrast:

| Predictor | Predicted expert benefit | Observed benefit |
|---|---:|---:|
| Full active ATLAS | 0.000000 | 0.182158 |
| M2 | 0.221191 | 0.182158 |
| Published-form, language-local JointMoE | 0.219829 | 0.182158 |
| M6-ND | 0.253184 | 0.182158 |

Actual N, total and target exposure, family/script/remainder exposure, and
language coverage are matched exactly. Missing, duplicate or exposure-mismatched
pairs fail the diagnostic. Both train and held-out sides are labelled in the
underlying pair records; these are descriptive contrasts from the existing grid.

Active ATLAS is exactly E-invariant when its other inputs are fixed. Stored-N
ATLAS responds indirectly when E changes stored capacity; it still has no
explicit expert coordinate. Thus our expert-aware laws describe this contrast
better, although M6-ND overstates its size. Baseline language-local nonlinear
fitting versus shared nonlinear coefficients also remains a comparison
difference; the existing fits cannot isolate pooling from equation structure.

## 4. Where the new run fails to improve

Use `R = exact cumulative D_t / unique original training-token inventory`, with
the inventory bound to the same frozen ATLAS packets. R is an exposure ratio,
not proof that every document was seen exactly R times.

| Final R | Languages | Worse than D/E32/32B | Mean L26 minus D loss |
|---|---:|---:|---:|
| ≤1 | 1 | 0 | −0.127715 |
| 1–4 | 62 | 0 | −0.123117 |
| >4 | 137 | 79 | +0.073725 |

The >4 group accounts for 95.38% of M6-ND's endpoint squared error. The
descriptive Spearman association between R and L26-minus-D loss is +0.844;
between R and M6-ND residual it is −0.836. These are neither causal estimates
nor independent-seed significance tests. R, language identity, corpus size and
other characteristics are correlated, and the subgroup analysis is post hoc.

The largest regressions include Norwegian Nynorsk (+0.633 nats, R≈15.46),
Cantonese (+0.567, R≈13.04), Kinyarwanda (+0.559, R≈15.53), and Danish
(+0.553, R≈14.60). We do not remove them from the headline score.

ATLAS includes repetition saturation; M6-ND uses ever-increasing effective
exposure without a unique-inventory saturation coordinate. This is a plausible
reason ATLAS is more conservative, but not a proved attribution of its win:
both still predict a positive mean size/duration gain, and neither comparison
isolates data repetition from the other simultaneous changes.

## Hypothesis assessment and next step

- **Supported:** ATLAS's endpoint advantage is largely a mean-bias cancellation;
  the expert-aware laws better represent the observed matched expert contrast.
- **Supported as association:** the observed regression and law error are
  concentrated at high exposure/inventory ratios.
- **Not supported by the checked artifacts:** wrong validation population,
  wrong final checkpoint, broken cooldown resume, or logged NaN/skip failures.
- **Unresolved:** repetition-driven model overtraining, architecture/LR effects,
  cross-topology evaluator behavior, and local overfitting/identification of the
  law. No single one is established as the causal explanation.

The smallest operational uncertainty to remove next is a **same-checkpoint,
two-language forward control**: English as the low-R control and Nynorsk as the
largest regression, using the complete frozen streams, comparing the existing
PP4 path with a PP1 reference at unchanged weights, precision and microbatch.
Checkpoint-resharding feasibility must pass first. A proposed single eight-H100
allocation with a 30-minute ceiling would cap cost at 4 GPU-hours; this is a
resource ceiling, not a measured runtime or a submitted job. Report raw sums,
denominators and language-wise differences, without retuning tolerances to the
observed result. Even agreement would not establish the training-side cause.

If GPU parity holds, locating *when* L26 validation deteriorates requires a
properly cooled earlier L26 horizon; uncooled trunk losses are not substitutes.
That is a separately scoped follow-up, not part of this CPU-only workstream.
Keep the held-out forecasts unchanged, and do not infer that a refit on this
endpoint would be independent confirmation.

The follow-up objective, baseline scope, acceptance criteria and execution gates
are registered in the [Stage 1 law generalization task](stage1_law_generalization_task.md).
This registration does not start refits or authorize GPU submissions.

## Implementation and reproduction

The diagnostic entrypoint owns numerical analysis; its evidence module owns
artifact and run-contract checks. It reuses the existing predictors, exposure
packet builder, log parser and learning-slope helper. It writes one create-only
output directory, retains its source files, and records dependency/input/output
hashes. No core training code or paper/submodule files were changed.

First replay the comparison using the command in
`docs/stage1_l26_e32_prediction_comparison.md`. Historical comparison manifests
bind the original implementation path and require that source checkout; keep
them unchanged. Then run in `bridge-train` with one-thread BLAS:

```bash
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m result_analysis.stage1_l26_e32.diagnosis \
  --comparison outputs/reproduction/l26_e32/comparison \
  --grid-release result_analysis/stage1_abcd_jointmoe_x1_v1 \
  --output outputs/reproduction/l26_e32/diagnosis
```

The retained v2 output adds an explicit bias bridge and frozen diagnostic source
to the initial v1 exploratory output. Use a fresh empty output path for replay.
`language_errors.csv` joins predictions with exposure/family/script metadata;
the original grid loss can be joined by language from the manifest-bound
`fit_rows.parquet`, filtering D/E32/K200 and the 32B horizon, to reproduce the
regression/repetition table above. Other tables retain all folds, expert pairs,
term contributions, observed neighbors, learning slopes and group errors.

Validation: 34 relevant tests passed, covering the diagnostic, comparison,
evaluation, validation metrics and checkpoint state. Diagnostic-specific cases
cover MSE decomposition, term reconstruction, E invariance, exact pairing and
fail-closed validation/resume evidence. Existing comparison outputs and all
training/checkpoint artifacts remain unchanged; no fits or GPU jobs were run.
