# Coverage-dependent size and data exponents: frozen question-1 protocol

Prepared 2026-09-22 before fitting these variants. Scope is the matched exponent
ablation only: no GPU training, allocation/doubling study, statistical test, or
automatic manuscript/paper-law replacement. RN14-stored-reuse remains the current
author-chosen main predictor until the results are assessed separately.

## Equations and variants

Keep the existing raw-E stored-reuse law:

```
L_t = L_inf,t + A_t E^delta K^phi(E) n^[-alpha(E)-gamma_N*g(K)]
              + B_t E^omega K^psi(E) n^zeta s_t^[-beta(E)-gamma_D*g(K)]
n = N_act/1e8; m = observed N_total/1e8
g(K) = max(log(K/12),0)/log(200/12)
s_t = S(D_t,U_t; lambda*m^rho)/1e9
```

S is the unchanged finite-inventory exponential repetition kernel. All other
exponents use the existing log(E)/log(32) endpoint interpolation. Composition
terms stay zero. Each target language has three local coefficients.

| Form | Restriction | Nominal shared count |
|---|---|---:|
| RN14-stored-reuse | gamma_D=0 | 14 |
| RN14-stored-data-exponent | gamma_N=0 | 14 |
| RN14-stored-shared-exponent | gamma_D=gamma_N | 14 |
| RN15-stored-separate-exponents | independent gamma_N, gamma_D | 15 |

gamma_D uses the same inherited signed bounds as gamma_N. Both are fixed to zero
where training support has K<=12 throughout. Require alpha and beta at both
E endpoints and K200 to be >=1e-6, together with inherited positive K12
endpoints; this ensures positivity on 1<=E<=32, 1<=K<=200. Do not infer
positivity outside this tested domain. Parameter counts can reduce on folds
where a covariate has no support; nominal counts are not per-fold effective rank.

The data-side change acts on **effective target exposure**, not raw D_t. Its
derivative with respect to the repetition rate must therefore use beta(E,K).
Signed gamma_D is allowed: its direction is an empirical question.

## Matched fitting and selection

Reuse the parent law-search training packets and exact memberships: four inner
views, largest active size, E32, K200/common languages, and all-grid fitting for
the separately scored L26 endpoint. Same fold-local calibration, training-only
anchors, configuration weights, physical floors, zero ridge and 48 starts in
all four arms. No outer/L26-selected coefficient warm starts.

Starts reuse the inherited core coordinates. The data-only arm moves the
initial gamma_N into gamma_D and fixes gamma_N=0; shared ties both to the
inherited gamma_N. The separate arm uses gamma_D=0 for its first 12 anchors and
36 loss-blind signed Sobol coordinates in [-0.05,0.05]. If an added beta
positivity constraint is violated, reset gamma_D to zero (and gamma_N too for
the tied arm), without looking at losses. Unsupported coordinates are fixed by
the existing reduction. Seeds and formulas are frozen in the plan/source bundle.

Use the existing profiled SLSQP fitter, direct audit, KKT thresholds and
independent equation replay. Numerical failures remain visible, never scored
as bad models or waived. All four procedures are eligible for the registered
inner comparison: minimum worst RMSE ratio to fresh RN14-stored-reuse over
inner size C, E16 and K50; 1% simplicity band, 2% view/reference guards, then
shared count, mean ratio and declared order. Inner terminal is diagnostic only.
Seal the comparison before outer scoring; do not change the rule after results.
Report every variant and split, not only the selected procedure.

This remains developmental: previous research has inspected these grid/L26
outcomes. L26 is one training run, excluded from coefficient fitting but not
historically unknown. Language/checkpoint rows are nested; optimizer restarts
are numerical searches, not independent training seeds. Point estimates of
gamma_N and gamma_D are not significance/equivalence tests or measures of
relative importance. The resource-allocation question is deferred.

## Execution and evidence

Owner: `experiments/thesis/stage1_fit/coverage_laws`; no core pipeline changes.
Create-only profile: `configs/stage1_fit/coverage_exponents_v1.json`.
32 fit cells, 1,536 single-restart CPU tasks (up to 1,536 concurrent), 32
certification tasks, then selection and reporting. Each CPU task requests 4 GiB
and up to eight hours; analysis jobs up to two hours. No GPUs. Maximum reserved
core-hours: 12,548 (ceiling 12,600), not predicted usage. Slurm priority and
individual optimization cost determine wall time; no minutes-scale guarantee.

```bash
conda run -n bridge-train env PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -m multilingual_megatron.experiments.thesis.stage1_fit.coverage_laws prepare --profile configs/stage1_fit/coverage_exponents_v1.json
bash outputs/law_search/coverage_exponents_v1/verify.sh
bash outputs/law_search/coverage_exponents_v1/submit.sh --test-only
bash outputs/law_search/coverage_exponents_v1/submit.sh
bash outputs/law_search/coverage_exponents_v1/status.sh
```

Use frozen wrappers outside an existing allocation; never blindly resubmit.
The output root contains plan/source hashes, scheduler intents and receipts,
all starts and certifications, `selection.json`, `inner_metrics.csv`, and
`report/{comparison.csv,paired_ablation.csv,predictions.parquet,fit_diagnostics.json}`.
In `paired_ablation.csv`, the inherited generic column `transformed` means the
candidate exponent variant, **not** transformed experts; raw E is used throughout.
Certification geometry records gamma_N/gamma_D, endpoint exponents, rank and
boundary contacts. Assess primary mean, each main holdout, all-grid L26 and inner
scores separately; compare coefficient behavior across folds descriptively.
