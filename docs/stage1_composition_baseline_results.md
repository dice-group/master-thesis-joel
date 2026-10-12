# Frozen-law transfer to changed K=12 mixtures

Completed 27 September 2026. RN14-stored-reuse predicts absolute loss more
accurately than all four published-law adaptations on the two changed mixtures.
At 16B tokens its mean RMSE is 0.026499, versus 0.102460 for the strongest
published baseline, JointMoE: a 74.1% reduction. This ordering holds separately
for every training seed and every coefficient fit, and at all six evaluated
training horizons. RN14 is not the best predictor of the difference between
mixtures; the composition-aware M6-ND is stronger for that estimand.

## Evaluation

The [protocol](stage1_composition_baseline_evaluation.md) was fixed before
computing the additional baseline scores. Coefficients are the certified
`lbfgsb_box` fits used for the current paper, from
`outputs/paper_refit/full_lbfgsb_20260926/recovery/v2/report/`.
Each law uses its three original coefficient fits (`largest_N_act`, `E32`,
`K200_common_languages`) without refitting or donor reselection.

The test panel contains the compact and diverse K=12 mixtures, seven shared
target languages, E=1/16/32, three training seeds, and six token horizons
(0.5/1/2/4/8/16B), at the 190M active-parameter model size. There are 756
observations per law/fit and 15,876 predictions in total. The primary endpoint
is 16B. All predictions use the same evaluation unigram normalization.

Each RMSE is first computed within a coefficient-fit/training-seed cell, then
averaged across the three fits and three seeds. Fits are sensitivity analyses;
the nine cells are not nine independent neural-training replications. Mixture
contrast means diverse minus compact, paired by language, expert count, seed,
and token horizon. Smaller errors are better. Units are nats/token.

## Primary results at 16B

| Predictor | Absolute-loss RMSE | Mixture-contrast RMSE |
|---|---:|---:|
| Chinchilla, target-language tokens | 0.124841 | 0.017141 |
| JointMoE | 0.102460 | 0.016689 |
| ATLAS, active parameters | 0.259743 | 0.320217 |
| ATLAS, total parameters | 0.229382 | 0.330194 |
| M5-ND, coverage-aware control | 0.028930 | 0.017076 |
| M6-ND, composition-aware control | 0.028983 | **0.012998** |
| RN14-stored-reuse, selected repetition-aware law | **0.026499** | 0.017079 |
| Zero mixture shift | — | 0.016689 |

RN14 also has lower absolute-loss error in each mixture separately: 0.028804
for compact and 0.023972 for diverse, compared with 0.101583 and 0.103328 for
JointMoE. Its advantage is therefore not an averaging reversal between arms.

| Training seed | RN14 absolute RMSE | JointMoE absolute RMSE | RN14 contrast RMSE | M6-ND contrast RMSE |
|---|---:|---:|---:|---:|
| 1234 | 0.025818 | 0.102235 | 0.017713 | 0.013346 |
| 5678 | 0.026717 | 0.102345 | 0.017549 | 0.013846 |
| 91011 | 0.026961 | 0.102800 | 0.015975 | 0.011801 |

## Training-duration sensitivity

Absolute-loss RMSE, averaged using the same estimator:

| Predictor | 0.5B | 1B | 2B | 4B | 8B | 16B |
|---|---:|---:|---:|---:|---:|---:|
| Chinchilla | .05251 | .07180 | .08862 | .10273 | .11517 | .12484 |
| JointMoE | .14970 | .13213 | .11992 | .11136 | .10614 | .10246 |
| ATLAS active | .61106 | .51128 | .42624 | .35596 | .30142 | .25974 |
| ATLAS total | .55174 | .47089 | .39650 | .32946 | .27384 | .22938 |
| M5-ND | .02592 | .02091 | .01989 | .01970 | .02516 | .02893 |
| M6-ND | .02272 | .01872 | .01901 | .01924 | .02498 | .02898 |
| RN14 | .02479 | .02135 | .02056 | .01865 | .02288 | .02650 |

RN14 beats each published baseline in all 54 fit/seed/horizon cells. Among the
internal controls, M6-ND has the lowest mean absolute error at the first three
horizons; RN14 has the lowest at the last three. M6-ND has the lowest mean
mixture-contrast error at every horizon. These are repeated observations along
the same training trajectories, not 54 independent tests.

## Interpretation for the paper

The supported finding is **more accurate absolute-loss prediction on changed
language mixtures without refitting**, at the tested K=12 and model size. This
adds evidence of mixture transfer to the existing size/expert/coverage tests.
It does not establish transfer to arbitrary compositions or other K values.
The published baselines here are the paper's fitted adaptations, not scores
reported by their original authors.

RN14's contrast RMSE is slightly above the zero-shift control; it should not be
described as learning composition effects. JointMoE matches zero shift because
its inputs do not change between paired arms at fixed total exposure, size,
and expert count. M6-ND supplies the evidence for explicit composition-effect
prediction. The large ATLAS errors persist with its original frozen donors
and verified exposure/inventory mappings; this comparison does not identify
which part of that adaptation causes the transfer error.

No manuscript text or tables were changed. A possible concise scientific
statement, for author review, is:

> Without refitting, the repetition-aware law predicts loss on two additional
> K=12 language mixtures with an RMSE of 0.0265 at 16B tokens, compared with
> 0.1025 for the strongest published-law baseline.

## Artifacts and verification

Canonical output directory:
`outputs/stage1_composition_baselines_20260927_v2/`.

- `primary.csv`, `horizon_metrics.csv`, `seed_metrics.csv`, and `fit_metrics.csv`
  contain the headline and disaggregated scores.
- `predictions.parquet`, `contrasts.parquet`, `evaluation_inputs.parquet`, and
  `inventories.csv` retain observation-level evidence and source inventories.
- `protocol.md`, `evaluation_spec.json`, and `receipt.json` bind the protocol,
  source code, coefficients, data, and output hashes. No fitting or new neural
  evaluation occurred.
- `parity.csv`: all 7,464 matched native-baseline grid predictions reproduce
  exactly; all 6,804 shared-law composition predictions reproduce within
  8.9e-16. Native and shared predictions also pass independent equation checks.
- `validation.json`: all 12 output hashes verified; independent recalculation
  of all 378 fit/seed/horizon metric cells agrees within 2.3e-16.
- Twenty unit tests pass, including absent frozen donors, separate mixture
  inventories, response-free source assembly, pairing completeness, and
  averaging scores rather than predictions.

The first output directory without `_v2` contains only a protocol snapshot
from an incomplete execution stopped by a regularization-serialization adapter
error. It contains no results and is not evidence. The corrected run retained
the identical scientific protocol and coefficients.

Reproduce in a new, nonexistent output directory:

```bash
PYTHONPATH=src:. conda run -n bridge-train python \
  result_analysis/scaling_law_fit/composition_baselines.py \
  --refit-root outputs/paper_refit/full_lbfgsb_20260926 \
  --fit-report outputs/paper_refit/full_lbfgsb_20260926/recovery/v2/report/report.json \
  --composition-root result_analysis/stage1_language_composition_v1 \
  --replay-root outputs/paper_refit/full_lbfgsb_20260926/review/fresh_prediction_checks_v2 \
  --protocol docs/stage1_composition_baseline_evaluation.md \
  --output outputs/stage1_composition_baselines_reproduction
```

This session used the same `bridge-train` environment's explicit Python binary
because the conda wrapper could not resolve a writable environment directory.
Tests ran with `PYTHONPATH=src:.:tests python -m unittest
test_composition_baseline_evaluation test_language_composition_analysis
test_language_composition_analysis_bindings` in that environment.
