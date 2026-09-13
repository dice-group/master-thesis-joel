# L26/E32 held-out law comparison — 2026-09-12

## Finding

The longer run is a useful external stress test, but it does **not** support a
claim that M6-ND extrapolates best. Frozen ATLAS variants predict this endpoint
better. Both M6-ND and the separately audited all-data M2 predict overly low
(optimistic) loss. No coefficients, baselines, donor choices, or bounds were
refitted or selected using the new results.

Observed endpoint: L26/E32, K200, 1,148,878,848 active parameters,
21,234,450,432 stored parameters, 68,682,776,576 tokens, checkpoint 269634,
seed 1234, completed prescribed cooldown. Equal-language mean adjusted loss:
**−4.29412303 nats**. Evaluation job 2965290 completed successfully.

## Frozen-fold comparisons

Entries are equal-language RMSE in nats; lower is better. Each column uses its
own pre-existing training-fold coefficients. The first two columns score all
200 languages; the last scores only the 50 languages with fitted coefficients
when K200 was withheld. Do not compare scores across these different cohorts,
average overlapping folds as independent trials, or call these all-data fits.

| Model | Largest-size-fold fit, 200 languages | E32-fold fit, 200 languages | K200-fold fit, 50 languages |
|---|---:|---:|---:|
| ATLAS OTHER, active, positive, T100/L100 | 0.239993 | 0.240326 | 0.102571 |
| Full ATLAS, active, positive, T100/L10 | 0.241238 | 0.243523 | 0.096035 |
| Full ATLAS, stored, positive, T100/L10 | 0.256020 | 0.262457 | 0.111682 |
| Published-form JointMoE, language-local | 0.251997 | 0.267662 | 0.159305 |
| Harmonized Chinchilla C0 | 0.250744 | 0.253105 | 0.118345 |
| Harmonized JointMoE J0 | 0.299391 | 0.281553 | 0.142799 |
| Registered M2 | 0.320876 | 0.288310 | 0.151537 |
| Separable M6 | 0.319047 | 0.290795 | 0.153029 |
| J0-ND | 0.324256 | 0.323847 | 0.175171 |
| M5-ND | 0.346372 | 0.334153 | 0.186853 |
| Full M6-ND | 0.346455 | 0.333671 | 0.190628 |

The complete output retains nine shared laws and all 42 previously certified
literature variants. The numerically lowest 200-language RMSEs are ATLAS OTHER
positive variants at approximately 0.240; tiny differences between their caps
do not establish a meaningfully better variant. On the 50-language cohort,
full active ATLAS variants reach approximately 0.096. These are descriptive
rankings across an already large panel, not a new model-selection procedure.

Eight model/fold combinations of signed ATLAS leave the allowed positive
effective-exposure domain for some new languages. They remain explicitly
unscored; we do not clip their predictions or silently score a smaller subset.
The 11 historically uncertified literature models remain excluded.

For the E32-fold coefficients, M6-ND bias (prediction minus observation) is
−0.232023 nats, optimistic in 188/200 languages. The paper's full-active ATLAS
T100/L10 comparator has bias −0.040347 and smaller absolute errors in 141/200
languages. Baseline nonlinear coefficients are language-local, while our laws
share them: this comparison does not isolate equation shape from pooling.

## Previously issued all-data M2 forecast

This is a separate comparison, not mixed into the fold ranking:

- Original recorded mean forecast: −4.4458608665 nats.
- Same coefficients at exact executable per-language exposures: −4.4458604640.
- Observed mean: −4.2941230340.
- Bias: −0.1517374301; per-language RMSE: **0.2787961772**;
  MAE: **0.1893143396** nats.

Thus token rounding/exposure approximation does not explain the discrepancy.
No all-data M6-ND or full-ATLAS fit was created for this analysis. A later
all-data comparison would be explicitly post-observation development.

## Verification and interpretation limits

The implementation verifies exported input hashes, reproduces historical
shared-law and certified native predictions to at most 8.9e−16 nats, and checks
the new endpoint's validation token counts and unigram offsets against the
fitting rows. It uses the existing repository predictors and composition
builder, exact global-stream D_t, frozen language-local donor choices and K200
unique inventories, and the original training-only baseline floor normalizers.
The all-data M2 result is bound to its matching completed numerical audit, and
its original mean forecast is replayed before evaluating exact exposures.

This remains **one independent training run**, with correlated language
observations. No training-seed confidence interval, universal winner, or causal
explanation follows. It extends both model size and duration beyond the fitting
grid; the endpoint alone cannot separate their contributions. Its 68.68B-token
duration is about 2.15 times the grid's 32B ceiling. Routing diagnostics were
disabled for PP4, so this analysis is not routing validation.

For the paper: report this result transparently as a held-out extrapolation
limitation. Preserve the frozen forecasts; do not retune on this endpoint and
then present the revised score as independent confirmation. Additional cooled
horizons could help diagnose the discrepancy, but none are launched here.

## Reproduction and outputs

Run using `bridge-train`, with `PYTHONPATH=src:.`, `OPENBLAS_NUM_THREADS=1`, and
`OMP_NUM_THREADS=1`:

```bash
python -m multilingual_megatron.experiments.thesis.stage1_l26_e32_prediction_comparison \
  --evaluation outputs/pipeline_runs/stage1_l26_e32_k200_jointmoe_lr_production_v1/evaluation/retry1 \
  --shared-bundle external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/build/joint_story_supplement_final \
  --literature external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/build/evidence/literature_v10 \
  --architecture configs/stage2/l26_e32/architecture_stage1_l26_e32_v1.json \
  --all-data-report result_analysis/stage1_scaling_fit_jointmoe_x1_v1/reports/l26_e32_m2_prediction.json \
  --output result_analysis/stage1_l26_e32_prediction_comparison_v2
```

Output creation is one-shot: use a new empty path for replay. `metrics.csv`
contains all model/fold scores, `predictions.csv` contains per-language values
and failures, `endpoint_inputs.parquet` records exact exposure components, and
`manifest.json` binds inputs, implementation, outputs, and replay evidence.
The earlier v1 output contains only the frozen-fold comparison; v2 adds the
separate all-data M2 check. Paper/submodule files are read-only inputs and were
not modified.
