# Stage 1: why the largest-model predictions fail

## Decision

**The leading development target is a model-size × training-duration interaction,
not another composition term or a looser numerical audit.** The current laws
separate capacity and data additively. On the matched study inputs, they predict
the same loss benefit from increasing size at every training horizon. The
observed size benefit changes substantially with training duration.

This is a demonstrated predictive restriction, **not proof that learning rate,
warmup, or an intrinsic capacity mechanism caused it**. No new law was fitted,
no training was launched, and no registered selection decision was changed.

## Reproduced evidence

The diagnostic reader reproduced all 18 model/fold comparisons, including all
training objectives and fixed M6 at lambda 0.01. Maximum held-out metric
difference was `1.3877787807814457e-17`, against a `1e-12` reproduction tolerance.
It writes 383,400 labelled train/test prediction rows from the same 64 training
trajectories, 400 nested readouts, and 26,300 original language/readout rows.
These expanded prediction rows are **not additional experimental replicates**.

| Law | Largest-size RMSE | Equal-fold mean RMSE |
| --- | ---: | ---: |
| Harmonized JointMoE | 0.05098924 | 0.05029375 |
| Our registered M2 | 0.05859403 | 0.05066808 |
| Our development M6, lambda 0.01 | 0.05794895 | 0.04963129 |

M6's mean is 1.32% lower than JointMoE's, but its largest-size RMSE is 13.65%
higher. The descriptive 95% paired interval for M6 minus JointMoE mean RMSE is
`[-0.00203521, +0.00078765]`; it includes zero and does not correct for the
previous model search. This is not evidence for a universal or confirmed winner.
The ATLAS comparator remains its count/capacity form, not full adaptive-transfer
and repetition ATLAS.

### 1. The failure is concentrated, but not confined, to short training

At the actual 500,039,680-token readout of size D:

| Law | Mean prediction minus observation | Readout RMSE | Share of largest-fold squared error |
| --- | ---: | ---: | ---: |
| JointMoE | -0.09479 | 0.10156 | 56.7% |
| M2 | -0.10818 | 0.11261 | 52.8% |
| M6 | -0.10546 | 0.11032 | 51.8% |

M6 is overly optimistic in **every one of the 16 expert-count × language-count
cells** at this horizon, including the K1 English-only control. Additional
multilingual composition alone therefore cannot explain the common failure.
Size C, which is in the fitting data, also has an early negative residual;
this is not solely a surprise beyond the largest observed fitting size.

The shortest size-D readout has 0.848 total tokens per active parameter, below
the minimum 1.432 in the A–C fitting support. However, errors persist at later
readouts within that ratio's fitting range. A ratio plot alone cannot establish
a universal collapse or identify the mechanism.

### 2. The mathematical restriction is visible on exact matched support

For a language, expert count and language count, the existing laws have the
structure

\[
L_\ell=L_{\infty,\ell}+A_\ell C(N,E,K)+B_\ell T(D_\star,E,K).
\]

M6 enriches the composition and K dependence, but its effective data term does
not depend on N. On the actual matched inputs, target, family, script and other
exposures are identical across sizes. Its composition capacity multiplier is
also unchanged for the size-D fit (`gamma_other=0`). Thus the predicted
size benefit is independent of training duration.

This is not a comparison of different language cohorts: every C–D horizon has
1,052 exactly matched language rows from 16 whole-trajectory pairs, with 100%
coverage and identical realized exposure components.

| Total tokens | Observed C→D loss reduction | M6 predicted reduction |
| --- | ---: | ---: |
| 0.5B | 0.04039 | 0.09029 |
| 1B | 0.05079 | 0.09029 |
| 4B | 0.06755 | 0.09029 |
| 16B | 0.08000 | 0.09029 |
| 32B | 0.07777 | 0.09029 |

Between 0.5B and 1B tokens, size D's observed loss/log-token slope is -0.35908;
M6 predicts -0.28967. Its early learning curve improves faster than the fitted
law predicts. These are secants between cooldown endpoints sharing a trunk,
not independent training runs or instantaneous optimizer derivatives.

### 3. Several alternative explanations can be narrowed

| Explanation | Assessment | Evidence and remaining limit |
| --- | --- | --- |
| An unresolved optimizer basin explains the scores | Not supported for the accepted fits | Accepted JointMoE recovery and fixed-M6 numerical audits pass; predictions and training objectives reproduce. This does not prove a global optimum or global parameter identification. |
| Huber largely ignores short-training rows | Not supported as the main explanation | At the shortest training horizon, M6 clips only 0.9% of language rows; trajectory-balanced mean influence ratio is 0.99953. Squared-error and Huber-loss shares are both about 31.5%. A small clipping effect remains possible. |
| The active release used one fixed LR for all sizes/experts | Contradicted | This is the JointMoE-x1 release with size- and expert-dependent LRs, not the older fixed-LR campaign. |
| Logged failure, NaNs or skipped steps explain the pattern | Not supported in the available logs | All 400 readouts have parsed branch telemetry; observed NaN/skip counter maxima are zero and branch logging coverage is 1.0. Logged samples are not every optimizer step. |
| LR or warmup is suboptimal despite healthy training | Unresolved | No randomized LR/warmup comparison exists in this release. Healthy logs and following a prescription do not establish optimality. |
| Missing size–duration dependence | Supported as a predictive deficiency | Size gains change with duration on exact exposure-matched inputs, whereas the fitted forms predict a fixed gain. Its causal origin remains unresolved. |

Configured warmup is 130M tokens at all sizes: about 26.0% of the shortest
readout versus 0.406% of the longest. Cooldown fraction is 0.2. Configured peak
LRs agree with observed peaks to relative error below `2.24e-7`. This establishes
recipe execution, not recipe optimality. Telemetry joins stop the shared parent
at the branch fork and the branch at the selected readout; future parent data
are excluded.

### 4. Do not lose the long-horizon failure

At 32B tokens M6's overall bias is only +0.00374, but RMSE is still 0.05620,
contributing 13.4% of the largest fold's squared error. Opposing group errors
cancel: E32/K12 bias is -0.08790, while E1/K200 bias is +0.06173. A correction
must be checked against these tails, not merely against average bias. The
shortest readout must remain in the primary score.

## Next-fit proposal — specified, not executed

Start with **candidate 1**. Candidate 2 is a predeclared alternative requiring
a separate, more difficult nonlinear coefficient solver. These are proposed
development forms, not claims of mathematical novelty; any paper novelty claim
still needs the corresponding literature comparison.

Let `u = A_l C_M6(N,E,K)` and `v = B_l T_M6(D_star,E,K)` denote the existing
nonnegative M6 terms, including its composition features. Keep `N0 = 1e8`.

1. **Size-dependent finite-training penalty:**
   `L = L_inf,l + u + v * (N/N0)^zeta`, with one shared `zeta` in `[0, 0.5]`.
   `zeta=0` exactly recovers M6. A positive value lets the data-limited penalty
   offset more of the capacity benefit at large N and short training; the extra
   data contribution vanishes as exposure grows. This retains linear nuisance
   coefficients and the current variable-projection structure. It is only a
   bounded-domain model; do not extrapolate it to arbitrarily large N.
2. **Smooth capacity/data bottleneck:**
   `L = L_inf,l + (u^p + v^p)^(1/p)`, with one shared `p` in `[1, 4]`.
   `p=1` exactly recovers M6. For `p>1`, a dominating data term reduces the
   short-training benefit of additional capacity. Refitting all coefficients
   is essential; simply transforming retained predictions is not a valid fit.
   The nuisance problem is no longer the original linear/convex inner solve.

Both have 15 shared parameters versus M6's 14, with no extra language-specific
parameters. Do not implement both by quietly changing the historical `fit.py`.

### Frozen protocol for the proposed development round

- Reuse the exact input snapshot, three primary memberships, target exposure,
  trajectory weighting, training-only M0 Huber scales, language coefficient
  bounds, original M6 shared bounds and lambda 0.01 penalty/reference objectives.
- Refit base and added coefficients on training rows only. Keep M2, fixed M6,
  and accepted JointMoE as unchanged comparators; also retain C0/M0 context.
- Initialize from the eight best successful retained M6 attempts per exact fold,
  ordered by training objective then start ID. Cross with
  `zeta={0,.01,.03,.1,.3,.5}` for candidate 1, or
  `p={1,1.1,1.25,1.5,2,3,4}` for candidate 2. No new lambda search.
- Before any fitting launch, seal the implementation, analytic gradients,
  solver settings and start list in a new manifest. Use the existing conditioned
  Huber solve where applicable. For candidate 2, validate its new nuisance solve
  against direct joint optimization; do not assume the old convex guarantees.
- Require at least three equivalent successful basin checks and projected/direct
  agreement at the existing `1e-6` relative-objective and `1e-4` absolute-prediction
  thresholds. Check effective exponents, coefficients, bounds and local rank.
  The nested-null endpoint is allowed; an unresolved new upper-bound contact or
  new rank deficiency stops promotion rather than automatically expanding bounds.
- A development advance requires mean RMSE below fixed M6 (0.04963129),
  largest-size RMSE below JointMoE (0.05098924), and no worsening of M6's E32 or
  K200 primary RMSE. Report descriptive shared-trajectory 95% intervals and all
  group/tail errors regardless of pass/fail; a point-score pass is not confirmation.
- Mechanism falsification: if the added coordinate remains at its nested-null
  endpoint, does not reduce the 0.5B C–D size-gap overprediction, or worsens the
  existing 32B E32/K12 or E32/K50 RMSE, it does not solve the diagnosed failure.
  Failure is an acceptable result; do not drop horizons or launch an open-ended
  search to force a win.

Review this diagnosis before implementing candidate 1. Even a successful round
uses already inspected data. Freeze the eventual winning procedure before
genuinely new trajectories are used for final confirmation.

If causal attribution to LR/warmup is needed, the smallest factorial design that
separates those two interventions here is C/D × LR multiplier {0.5,1} × warmup
{65M,130M}, fixing E16/K12, corpus and batch policy, and evaluating matched
0.5B/2B cooldown endpoints. Use two fresh seeds for 16 trajectories; the
endpoints remain repeated measures. This is a proposed follow-up, not launch
authorization or a claim that two seeds exhaust seed uncertainty.

## Source boundaries and artifacts

The current predictor/core bundle is byte-identical to the preserved source
snapshot at commit `eed285937c21949b79e7e03e7e893d238f581374`, with source hash
`1b0b8b9d59e5d8b50711c00a5a62353e2c44593f801bd8a5c8cb61035ee8557c`.
The component builder also matches its original receipt. However, the old
component receipt's **orchestration runner** hash (`6790286b...`) matches neither
the preserved monolithic runner (`69545589...`) nor the modular successor.
This additional provenance limitation is recorded, not silently repaired.
Numerical/prediction reproduction is established; full original orchestration
replay is not certified. The separate historical nested-amendment checker and
its source-refactor issue remain unchanged.

Canonical generated artifacts:

- [Numerical report and source receipt](../result_analysis/stage1_extrapolation_diagnostics_v1/report.json)
- [Readable metrics](../result_analysis/stage1_extrapolation_diagnostics_v1/metrics.md)
- [Matched-size evidence](../result_analysis/stage1_extrapolation_diagnostics_v1/matched_sizes.csv)
- [Size-benefit figure](../result_analysis/stage1_extrapolation_diagnostics_v1/matched_size_gain.pdf)
- [Training evidence](../result_analysis/stage1_extrapolation_diagnostics_v1/training_evidence.csv)

Run through the `bridge-train` environment:

```bash
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m multilingual_megatron.experiments.thesis.stage1_fit.extrapolation_diagnostics \
  --profile configs/stage1_fit/extrapolation_diagnostics_v1.json --dry-run
```

Omit `--dry-run` only for a new, empty diagnostic output root. The run is
create-only and cannot overwrite historical results or an existing diagnostic
root. On this account `conda run -n bridge-train` failed with
`NoWritableEnvsDirError`; the run used that environment's existing interpreter
at `/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python` instead.

Focused validation: `tests.test_stage1_extrapolation_diagnostics`, plus the
baseline-recovery, M5/M6 and M6-modularity regression tests. This review adds no
corpus, tokenizer, sampling, model-training, or manuscript changes.
