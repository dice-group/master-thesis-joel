# Task: Stage 1 law generalization and 69B prediction

Task ID: `STAGE1-LAW-GENERALIZATION`

Registered: 2026-09-12

Status: CPU rounds v1 and v2 complete. M6-ND-RN has the lowest RMSE on all six
scored primary cases, but its size/repetition exponent hits the upper bound in
every fold. This is development evidence, not completion of the all-cases task.
The same-checkpoint control reproduced PP4 exactly for two languages, but PP1
failed during optimizer allocation; cross-topology parity remains unmeasured.

## Objective

Develop one parsimonious, expert-aware multilingual scaling law that achieves
**lower aggregate RMSE than every registered eligible baseline on each held-out
comparison separately and the cooled L26/E32 ~69B-token endpoint**. Use one law
form and fitting/selection procedure, with coefficients fitted separately on
each permitted training partition; do not choose a different law per test.

Confirmed acceptance choice: win each comparison overall, not every individual
language. Language-level failures remain visible in the results; they are not
grounds for removing observations or changing the comparison weights.

This is the research target, not an assured result, proof of global optimality,
or guarantee of conference acceptance. Record an unmet target honestly rather
than changing the evaluation population, metric, or baseline panel to obtain
a win. Registration does not change the paper's current claims.

## Evidence and comparison contract

- Preserve the [frozen comparison](stage1_l26_e32_prediction_comparison.md) and
  [diagnosis](stage1_l26_e32_prediction_diagnosis.md), including their manifests
  under `result_analysis/stage1_l26_e32_prediction_comparison_v2/` and
  `result_analysis/stage1_l26_e32_prediction_diagnosis_v2/`.
- The long-run target is checkpoint 269634, seed 1234, K200, **68,682,776,576
  tokens**, with completed prescribed cooldown and the frozen 200-language
  evaluation. Uncooled trunk checkpoints are not comparable target endpoints.
- Enumerate and freeze the complete existing holdout battery before refitting.
  It must include `largest_N_act`, `E32`, and `K200_common_languages`, plus the
  registered secondary generalization diagnostics. Keep dependent horizon /
  compute readouts labelled separately from whole-trajectory holdouts.
- Retain all nine shared laws and 42 historically certified literature
  variants from the frozen comparison, including ATLAS and JointMoE forms.
  Freeze model IDs, training memberships, language coverage and eligibility
  per case. Retain uncertified or domain-invalid cases in the failure ledger;
  never silently drop languages, clip predictions, or call a missing score a win.
- Primary score: adjusted-loss RMSE in nats, using the same frozen evaluation
  rows and weights for every predictor within a case. The L26 endpoint uses
  equal-language RMSE. Report MAE, signed bias, coverage and language-wise
  errors alongside it. Never compare a 50-language score to a 200-language
  score or substitute bias-centred errors for deployable predictions.
- Separate historical frozen-fold forecasts from new fold refits and from
  new all-grid fits. Any all-grid L26 comparison must refit every eligible
  comparator on the same old-grid data, excluding L26 observations; it must
  not compare an all-data candidate against fold-only baselines.

## Planned research work packages and gates

These stages define the complete task. The bounded first round below begins the
research work without treating an initial pilot as completion of all gates.

1. **Freeze the execution protocol.** Bind input hashes, all comparison cases,
   baseline IDs, metric weights, numerical tolerances, selection rule and
   bounded CPU budget. Audit baseline fit convergence and compare matched
   coefficient-pooling controls so equation changes are not confounded with
   language-local versus shared fitting. Preserve published-form baselines
   separately; give them adequate, documented optimization budgets.
2. **Resolve measurement uncertainty.** Prepare the same-checkpoint English /
   Nynorsk PP4-versus-PP1 evaluation control described in the diagnosis. Check
   resharding feasibility and freeze tolerances before running. Agreement is
   a measurement check, not proof of the training-side cause. GPU submission
   needs separate approval; the proposed 4-GPU-hour ceiling is not a runtime
   measurement or reservation.
3. **Run a bounded CPU candidate study.** Reuse the existing fitter and sealed
   training grid. Start with existing-law controls and at most two explicitly
   specified expert-aware finite-inventory/repetition extensions. Freeze their
   equations and parameter bounds before fitting; select using training-side
   inner splits only. Check identifiability and matched expert-count benefits.
   Saturating useful exposure does not itself explain worsening validation;
   do not add an overtraining penalty without supporting evidence.
4. **Evaluate the complete comparison matrix.** Score the single selected
   procedure on every registered case and the L26 endpoint. Retain all candidate
   attempts, failures, residual groups and numerical audits. Any further change
   after inspecting these scores is a new documented development round, not
   another independent test. Do not continue an unbounded search until it wins.
5. **Freeze and confirm prospectively.** Freeze the final equation, fitting
   procedure and predictions before obtaining fresh confirmation results.
   Propose the smallest discriminating independent-seed / size / exposure
   package, using properly cooled endpoints; obtain approval before training.
   A large-grid rerun is not the default.

## Acceptance and scientific claim boundary

- **Numerical target achieved:** the same selected procedure has lower aggregate
  RMSE than the best eligible baseline on every registered case, including the
  L26 endpoint, by more than the predeclared numerical tolerance, with complete
  required coverage and valid, audited fits. A tie, loss or unresolved required case
  means the all-cases target has not been demonstrated. Report each comparison;
  an average improvement cannot hide a failed case.
- **Generalization claim supported:** fresh prospective confirmation after
  freezing the procedure, with uncertainty assessed at the independent
  training-run / trajectory level as appropriate. Language rows, checkpoints
  and optimizer restarts are not independent training-seed replications.
- The old holdouts and L26 results have already been inspected and motivated
  this redesign. Even if excluded from coefficient fitting, they are now
  development evidence for the revised law, not untouched confirmation data.
  The original frozen predictions retain their original evidence status.
- If the target is unmet, deliver the best supported bounded-domain result,
  remaining failure modes and a decision on whether further work is justified.
  Do not claim universal superiority or statistical significance from a small
  numerical win on one training seed.

## Deliverables and scope

Deliver one frozen protocol/input manifest, measurement-control receipt,
audited fit and prediction artifacts, per-case baseline scorecard, and compact
decision report with a separately budgeted confirmation proposal. Extend the
existing experiment-owned code only where necessary; add focused tests for
training/test split isolation, prediction parity, scoring correctness and
complete coverage, not speculative infrastructure.

The follow-up request authorizes bounded CPU fits and the English/Nynorsk
same-checkpoint PP4/PP1 control, capped at 4 H100 GPU-hours. New training remains
unapproved. No paper/submodule edits, staging or commits are included.

## First bounded round: repetition v1

Implementation: `stage1_fit.repetition_campaign` and its model/report owners.
Profile: `configs/stage1_fit/repetition_round_v1.json`.

- Test M6-R and M6-ND-R: multiply the existing data-error term by
  `(S_lambda(D_t,U_t)/D_t)^(-beta(E))`, reusing the repository's ATLAS saturation.
  Preserve the capacity term and raw composition ratios. Lambda is shared
  across languages, bounded to [0, 10]; lambda=0 exactly recovers the parent.
  M6-R fixes zeta=0; M6-ND-R retains zeta in [0, 0.5]. This is an explicit
  target-repetition approximation, not saturation of individual donor sources.
- Refit all free coefficients on each original primary training fold, with
  unchanged weights, Huber scales and ridge policy. Initialize from the matching
  training-only parent at lambda={0, 0.1, 1}; choose optimizer starts by training
  objective only. Do not choose between law forms using the reported outcomes.
- Run 18 single-core starts and six independent direct audits, at most eight
  concurrent CPUs, with 40-minute limits: **16 allocated core-hours maximum**.
  No retries or numerical-threshold relaxation are registered for this round.
- Freeze training inputs, baseline predictions and executable fitter source
  before submission. Subsequent working-tree/commit changes cannot change a
  queued worker's code. Workers never load endpoint targets; only the reporting
  action scores the already-inspected endpoint and original holdouts.
- Report all 51 baseline/control forms, numerical failures, and both candidate
  laws on three primary holdouts plus three separately labelled fold-specific
  L26 forecasts. The 50-language and 200-language cases remain separate.
  An RMSE gap <=1e-6 nats is not a numerical win.
- This is a first-round development screen, not the task's final selection or
  all-data forecast. Secondary holdouts, matched-pooling controls, training-only
  form selection, GPU parity and fresh confirmation remain required follow-up
  gates; a favorable primary score cannot waive them.

Prepare in `bridge-train`, with `PYTHONPATH=src:.` and one-thread BLAS:

```bash
python -m multilingual_megatron.experiments.thesis.stage1_fit.repetition_campaign prepare \
  --profile configs/stage1_fit/repetition_round_v1.json
```

The frozen output owns `fit.sbatch`, `audit.sbatch`, `plan.json`, fit/audit
receipts and a separate create-only report. Audit submission follows completion
of all fit receipts; reporting follows all audit receipts. No automatic training
or GPU submission is part of this workflow.

Newly prepared campaigns group logs under
`logs/attempts/fit-<plan-hash-prefix>/` and `logs/attempts/audit-<plan-hash-prefix>/`.
The existing `fit/`, `audit/`, `report/` and `source/` artifact paths are unchanged.
Completed v1/v2 campaigns retain their frozen code, original logs and hashes;
this launch-layout cleanup does not rerun fits or change their protocol.

## Bounded amendment: size-dependent repetition v2

V1 is retained at `result_analysis/stage1_repetition_round_v1/report/`. It used
14 successful starts and four recorded failed starts; all six direct audits
completed, but the M6-R largest-size cell lacks a second basin member. M6-ND-R
passes its numerical checks and all three primary RMSE comparisons. Its E32-fold
L26 RMSE is 0.323593 versus ATLAS 0.240325: the full target remains unmet.

Before any v2 results, freeze one additional hypothesis:
`lambda(N) = lambda_0 * (N/1e8)^rho`, with rho in [-2, 2]. This permits either
direction of the size effect; rho=0 exactly nests v1. Test M6-ND-RN against a
same-optimizer M6-ND-R control, with identical training folds and objectives.
Warm starts use only matching v1 training-fit coefficients; rho starts are
{-1, 0, 1}; control rate multipliers are {0.5, 1, 2}.

V2 uses constrained SLSQP to avoid trial points with nonpositive effective
capacity exponents, and the existing strict IRLS fallback for the observed BVLS
initialization-box exception. No acceptance tolerances or loss observations
change. Its 18 starts and six audits have 30-minute limits (12 core-hours cap),
keeping the total below the original 16-core-hour budget after v1's small
observed cost. Profile: `configs/stage1_fit/repetition_round_v2.json`.

This is a second declared development round prompted by v1, not independent
confirmation or permission for an open-ended search. It still cannot complete
the whole task without the remaining validation gates.

### Observed v2 result

Frozen receipts: `result_analysis/stage1_repetition_round_v2/`; fit array
2966788 and direct-audit array 2966828 completed. All 18 fits converged; all six
cells passed the constrained numerical audit, direct-fit parity, shared-Jacobian
rank and at least two agreeing starts. These checks do not prove global
optimality or identify a stable interior repetition exponent.

| Scored case | Best frozen comparator RMSE | M6-ND-RN RMSE |
| --- | ---: | ---: |
| Largest-size holdout | 0.035118 | 0.032071 |
| E32 holdout | 0.030221 | 0.029063 |
| K200 common-language holdout | 0.043550 | 0.043144 |
| L26 forecast, largest-size-fold fit | 0.239993 | 0.206459 |
| L26 forecast, E32-fold fit | 0.240325 | 0.237598 |
| L26 forecast, K200-fold fit (50 languages) | 0.095855 | 0.082149 |

The three endpoint comparators above are eligible native ATLAS variants.
The same-optimizer M6-ND-R control reproduces v1, so this improvement is not
explained merely by switching optimizers. Full comparator identities, weights,
coverage, metrics and predictions remain in `report/`; no rows were discarded.

**Unresolved:** rho=2 (the declared upper bound) in every M6-ND-RN fold. Do not
promote it as an identified universal exponent or select/extend that bound to
improve the observed test scores. Secondary holdouts, matched-pooling controls,
training-only form selection, matched all-grid forecasts, GPU parity and fresh
prospective confirmation remain open. In particular the E32-fold L26 margin is
small (0.002728 nats RMSE); it is not a significance or robustness claim.

### Authorized measurement control

Job **2966877** ran on 2026-09-13 from 04:54:38 to 04:57:29 CEST and failed
during the PP1 setup. Actual allocated cost: **0.38 H100 GPU-hours**. Evidence root:
`outputs/pipeline_runs/stage1_l26_e32_k200_jointmoe_lr_production_v1/evaluation/parity_v1/`.
The exact submitted profile and launcher are preserved in that root's frozen
`source/` snapshot. This attempt is evidence, not a production-ready retry recipe.

- One two-node/eight-H100 allocation, 29-minute scheduler limit (3.867 allocated
  GPU-hours), no requeue or automatic retry; within the approved 4-GPU-hour cap.
- Same final checkpoint 269634 and complete frozen English/Nynorsk streams,
  evaluation microbatch 8, sequence length 2048, BF16 and EP2. Repeat original
  PP4 first, then PP1 with no pipeline layout. PP1 changes the DP partition;
  exact scored-token hashes, token denominators and normalization must agree.
- Predeclared absolute raw-NLL tolerance: 1e-4 nats per language, separately for
  PP4 versus original, PP1 versus original and PP1 versus PP4. Failure is retained,
  not corrected by relaxing the threshold or editing the original observations.
- Frozen source is copied from the successful original evaluation, with only
  the diagnostic launcher/profile and explicit subset support overlaid. The
  base/submodule commits, submitting checkout commit, overlay hashes, inputs,
  checkpoint metadata and shard size/mtime inventory are recorded. Later
  checkout/commit changes cannot alter the queued code. Shard inventory is not
  a newly computed full-weight checksum.
- CPU preflight built both actual recipe configurations, checked evaluation-only
  flags and read checkpoint metadata. All 58 relevant CPU tests passed, but this
  did not exercise GPU memory allocation.
- PP4 completed and reproduced both original raw losses exactly (delta 0 nats):
  English 2.5929679850691505 and Nynorsk 3.275402800754751. Target hashes, unigram
  normalization and token counts also matched. See `pp4_vs_original.json` and
  `pp4/diagnostic_manifest.json`.
- PP1 exhausted GPU memory while `setup_optimizer` created FP32 parameter
  copies. Disabling optimizer **loading** did not disable optimizer **creation**.
  No PP1 losses or complete parity report exist; see `failure.json` and the job
  log. The checkpoint was not modified, and no training was performed.
- A diagnostic receipt cannot become a full 200-language release. Passing these
  two languages is a bounded consistency check, not proof of all-language parity
  or of the training-side reason for the prediction residuals.

Do not rerun the failed recipe unchanged or remove its submission lock.

Retry **2974668** was submitted on 2026-09-13 using profile
`configs/stage2/production/stage1_l26_e32_parity_v2.json` and a separate
`evaluation/parity_v2/` evidence root. At the post-submission check it was pending
for priority; GPU memory feasibility and cross-topology parity remain unverified.

- The benchmark runner's existing inference-only setup is now shared by loss
  evaluation: no optimizer, scheduler or DDP gradient buffers are allocated.
  Training-only gradient accumulation fusion is disabled. Bridge's checkpoint
  loader, model weights, streams and scoring implementation remain unchanged.
- Repeat PP4 first, then PP1, retaining the original 1e-4 tolerance and token
  identity checks. No original observations or failure artifacts are overwritten.
- Scheduler accounting records the prior 0.38 GPU-hours. Eight H100s with a
  26-minute limit and no requeue cap this retry at 3.4667 GPU-hours and the
  cumulative allocation at **3.8467 GPU-hours**, below the approved four hours.
- All 67 focused CPU tests and both frozen recipe/configuration preflights
  passed. These checks do not establish successful GPU loading or scoring.
- The retry snapshot explicitly includes the shared inference helper, evaluator,
  launch builder, diagnostic entrypoint and profile overlays. Submission commit
  and source hashes are recorded; later checkout edits cannot change this job.

## Maintenance boundary

- Keep the experiment-owned evaluation, comparison and diagnosis implementations,
  compact evidence manifests, and focused identity/scoring tests. The frozen
  diagnosis source copies are provenance artifacts, not alternative entrypoints;
  never edit or import them as maintained code.
- Keep the repetition model/campaign/report separation as an explicitly bounded
  research workflow. Round v1 is not obsolete: v2 initializes from its training
  fits. Neither round is selected for production or silently substituted into
  the original paper laws. Large frozen run snapshots and derived tables stay
  outside the source commit.
- Keep the repaired PP1 diagnostic entrypoint, v2 profile and focused tests. Its
  shell/Slurm/worker commands reuse the evaluation launch builder; inference-only
  setup belongs to the shared Bridge backend, not a duplicated stage setup.
  Preserve the frozen v1 failure evidence rather than reuse its launch recipe.
- Other agents' composition, simplification, figure and workspace-cleanup work
  is outside this staging review. It is neither declared obsolete nor discarded.
