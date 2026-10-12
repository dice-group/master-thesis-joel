# JointMoE expert-parameterization audit — 2026-10-06

## Outcome

**Updated after targeted refits:** see
`stage1_expert_E16_refit_20261006.md`. The full-grid E16 holdout slightly favors
the transformed law. The original auxiliary score remains reproducible but
must not support a general claim of worse E16 prediction. Retaining raw E is
a parsimony/stability trade-off, not a uniform prediction advantage.

The mathematical verification of the current expert parameterization stands.
Endpoint coefficients are an exact reparameterization of an intercept and slope;
they do not replace fitting by a fixed interpolation. A learned JointMoE expert
transformation adds two global shape parameters while retaining those coefficients.
Our transformed-law implementation agrees with the published transformation and
uses it in both exponent functions and expert prefactors.

**Verification boundary:** the original 2025 JointMoE scaling-law fitter was not
located in the inspected public code. The claims below distinguish the published
equations, our verified implementation, and older authors' fitting code. This is
not a reproduction or code-level verification of the authors' final fitted model.

## Official sources and search coverage

- [Final ICML/PMLR paper](https://proceedings.mlr.press/v267/ludziejewski25a.html),
  Section 3, Equation 4, Equation 6, Appendix B/Table 3.
  Its first-page links explicitly point to the GitHub and Hugging Face repositories
  below. The downloaded final PDF agrees with the local arXiv source on the
  expert transformation and separate intercept/slope pairs.
- [Authors' training repository](https://github.com/llm-random/llm-random),
  cloned at `810e6451a402f9a37c2f6f43c1bb75bc00f37140` (2025-08-08).
  Local clone: `tmp/jointmoe_code_audit_20261006/llm-random/`.
- Inspected the default branch and 20 additional scaling-law/constrained-scaling
  branch tips. Exact branch commits are in
  `tmp/jointmoe_code_audit_20261006/inspected_branches.txt`; the full remote
  branch/tag listing is `remote_refs.tsv` in the same directory. This was a
  targeted branch-tip search, not an exhaustive search of every historical commit.
- The branches `scaling_laws`, `scaling_laws_ANON`, `scaling_laws_jk`, and
  `scaling_laws_paper` contain older fitting code. The last is commit
  `6d74c9f9695fc869969d870ee22872c37adcb455` (2024-05-24).
  Its configuration concerns **granularity** with expansion rate fixed at 64.
  It has no identified JointMoE saturating expert-count implementation.
  Do not attribute its Huber defaults, optimization settings, or fitted
  coefficients to the 2025 JointMoE experiment.
- [Official checkpoint/inference release](https://huggingface.co/maciek-pioro/joint-moe-scaling-laws/tree/main)
  describes inference code; its root lists `benchmark.py`, `checkpointing.py`,
  `harness_wrapper.py`, `model.py`, and checkpoint directories. No fitter was
  identified there. Checkpoint weights were not downloaded.
- The public organization repository listing and targeted web searches did not
  identify a separate official JointMoE fitting repository.

## Mathematical comparison

JointMoE explicitly introduces `mu(E) = alpha + gamma ln(E)` and
`nu(E) = beta + zeta ln(E)` before introducing the saturating transformation.
Its final equation uses `ln(Ehat)` in both exponent functions and uses
`Ehat^delta` and `Ehat^omega` as prefactors. The same `E_start` and `E_max`
define this common expert coordinate. They do not replace the intercept/slope
coefficients. JointMoE attributes the transformation to Clark et al. (2022).

For our raw expert coordinate:

```
q(E) = q1 + (q32 - q1) ln(E) / ln(32)
     = a_q + b_q ln(E)
a_q = q1; b_q = (q32 - q1) / ln(32).
```

For the transformed coordinate, write `u(E) = ln(Ehat(E))`:

```
b_q = (q32 - q1) / (u(32) - u(1))
a_q = q1 - b_q u(1).
```

Thus the transformed endpoint form is also affine in `ln(Ehat)`. `q32` is
an endpoint value, not the slope. Changing notation does not change flexibility;
when comparing actual fitting procedures, parameter bounds must be mapped too.
Our denominator exponents also have the opposite sign convention to direct
signed powers in JointMoE's final equation. The multilingual coverage and
repetition terms remain our extensions rather than parts of JointMoE.

## Implementation and numerical verification

Relevant local source files, under
`src/multilingual_megatron/experiments/thesis/stage1_fit/`:

- `coverage_laws/expert_transform.py`: literal-equivalent harmonic transform,
  endpoint normalization, prefactor and exponent corrections, analytic gradients.
- `coverage_laws/model.py`: one shared pair of extra transform coordinates,
  `log_E_start` and `E_start_over_E_max`; physical stored counts retained.
- `coverage_laws/contracts.py`: bounds and transformation scope. The raw law is
  nested exactly at `log_E_start=0`, `E_start_over_E_max=0`, corresponding to
  `E_start=1` and infinite `E_max`.
- `coverage_laws/replay.py`: independent reciprocal-equation implementation.
- `fit.py`: separate published-value baseline transform, fixing
  `E_start=2.0732`, `E_max=290.4521`.

The selected repetition-aware law has 14 shared coefficients; its learned
transformed counterpart has 16. Fixing the published transformation values adds
zero fitted shape parameters. These are different comparisons.

Three existing targeted tests passed: literal equation/endpoints/monotonicity;
raw-law nesting/parameter counts/stored metadata; all free/tied gradients and
independent prediction replay. Log: `tmp/jointmoe_code_audit_20261006/numerical_checks.log`.
An additional numerical check over 100 transformation shapes and 101 expert
counts per shape confirmed endpoint/affine equivalence (maximum absolute error
`3.77e-15`) and agreement with the literal published transformation.
Receipt: `tmp/jointmoe_code_audit_20261006/equivalence_checks.json`.
These are equation/implementation checks, not new fits or generalization evidence.

## Existing validation evidence and interpretation

Rechecked the certified L-BFGS-B rows in
`outputs/paper_refit/full_lbfgsb_20260926/recovery/v2/report/metrics.csv`:

| Evaluation | Raw E | Learned transformed E |
|---|---:|---:|
| Largest active size | 0.02912 | 0.02848 |
| E=32 | 0.02587 | 0.02613 |
| K=200 | 0.04496 | 0.04433 |
| Mean of primary splits | 0.03332 | 0.03298 |
| Auxiliary inner E=16 | 0.03455 | 0.07197 |
| All-grid-fit larger-run evaluation | 0.17280 | 0.17198 |

The transformed variant improves primary mean RMSE by approximately 1%, with
a slight worsening on E=32, and worsens the auxiliary E=16 score. The E=16
result is an inner development diagnostic, not an untouched independent test.
`docs/stage1_full_paper_refit.md` also documents distinct stationary solutions
for auxiliary E=16 fits; these results do not establish global optimality.

Defensible rationale: retain the simpler expert coordinate over the studied
range because extra shape flexibility does not consistently improve validation.
Do not claim that two extra coefficients are intrinsically excessive, that the
transformation is implemented incorrectly, or that E=16 proves a particular
overfitting mechanism. Endpoint-vs-slope notation cannot explain that difference:
it is mathematically equivalent. The expert coordinate and resulting fitted
solution change between the raw and transformed variants.

No manuscript, fitting code, coefficients, or predictions were changed by this audit.

## Follow-up: E=16 value freshness and actual split

Recomputed configuration-balanced RMSE directly from the current recovery-v2
`report/predictions.parquet`, grouping squared errors by `trajectory_id` before
averaging across configurations. For `inner_E16`, `lbfgsb_box`, `case=grid`:

- RN14: `0.034551754692217454`.
- RN16: `0.07197024942927996`.
- Each scores the same 1,134 observations from nine trajectories.

These agree with the current appendix and `metrics.csv`. The older campaign
summary `docs/stage1_expert_transform_results.md` reports RN16 `0.055167`;
that is the historical result, not the current appendix value. The later
fixed-LR campaign does not fit RN16, and the October 5 zero-ridge campaign fits
only M5-ND, M6 and M6-ND; neither supersedes this paired comparison.

**Important interpretive qualification:** the actual frozen input membership
(`outputs/paper_refit/full_lbfgsb_20260926/inputs/manifest.json`,
`memberships.inner_E16`) trains on A/B/C × E1/4 × K1/12/50 (18 configurations)
and scores A/B/C × E16 × K1/12/50 (nine configurations). E32 is absent from
both training and evaluation. This is extrapolation from two expert-count
values inside the primary-training intersection, not a full-grid interpolation
test trained on E1/4/32.

The selected raw and transformed fits have training objectives
`9.393227544320336e-05` and `9.393227544321482e-05`, respectively: effectively
identical. With only two distinct expert counts and freely fitted exponent
levels/slopes, the training data cannot identify expert-response curvature
separately from those coefficients. Different transformations can agree at
the fitted expert counts and diverge at E16. This explains why the observed
failure is informative about this sparse-support extrapolation but cannot
establish that transformed E is generally worse for interpolation.

Keep the numerical result, but describe it as an auxiliary E16 extrapolation
from E1/4. A full-grid E16 holdout fitted on E1/4/32 would answer a different
question and would require a separate fit. No such fit was launched here.

## Follow-up: selected score versus stability across saved restarts

The historical value should not be described as scientifically invalid or
obsolete merely because the newer procedure selected another fit. The old
campaign's original receipt directory is absent from this checkout; its
`0.055167` is recoverable from the historical report, but its coefficients and
training objective were not independently replayed in this audit. The new
campaign changed optimizer, starts, and coupled constraints (see the full-refit
protocol), so chronology alone does not establish a superior estimate.

Independently rescored all 48 successful saved attempts for each current inner
E16 fit using `coverage_laws/replay.py` and the frozen evaluation membership.
This was prediction evaluation only: no optimization, selection change, or
manuscript update. Receipt:
`tmp/jointmoe_code_audit_20261006/E16_saved_restart_sensitivity.csv`.

| Model | Selected E16 RMSE | E16 RMSE range across 48 converged starts |
|---|---:|---:|
| RN14 raw | 0.03455175 | 0.03455175–0.03467077 |
| RN16 transformed | 0.07197025 | 0.02965617–0.08202184 |

All 48 attempts for each model lie within `1e-4` relative training-objective
gap (0.01%) of that model's selected objective. This is a descriptive numerical
tolerance, not a statistical confidence interval or proof of equivalent fits.
Some transformed attempts predict E16 better than the raw fit; they must not
be retrospectively selected using that held-out score.

**Updated interpretation:** 0.07197 is a correctly reproduced score of the
current selected fit, but is not a stable estimate of transformed-law
performance across nearly equal training fits. The strongest demonstrated
contrast here is prediction instability under two-expert-count training
support, not intrinsic inferiority of the transformed family. Use this
qualification when interpreting the existing manuscript rationale.

Recommended bounded follow-up: audit training-only selection/tie handling and
solver sensitivity on the same split; separately fit raw and transformed laws
on a full-grid E16 holdout with E1/4/32 available, keeping observations, Huber
calibration rule, bounds and starts matched. Freeze fit selection before scoring
and report restart sensitivity. More restarts on the original E1/4-only split
cannot supply missing information about curvature. No refits were launched.
