# Full-paper refit and release review, 26 September 2026

Status: all 160 fitting cells certified; downstream and manuscript review passed.
The reviewed result is `recovery/v2/report/report.json` inside the run directory.
`paper_release_seal.json` is the final adoption receipt; the initial `report/`
remains an immutable record of the two initially failed checks.
This is an explicitly authorized numerical-method experiment, not a cleanup
that silently changes the historical fits. RN14-stored-reuse remains the main
law. Results, including failures and adverse changes, are retained regardless
of whether they support the existing narrative.

## Scope

One coordinated CPU campaign covers **30 named laws, 144 law/fold cells** used
by the main paper and appendix or needed as their matched controls. The six
repetition/expert/coverage alternatives also retain four inner checks. Sixteen
additional RN14 cells provide paired optimizer/domain controls: **160 cells**
in total. This is not 160 independent training experiments.

The executable inventory is
[`paper_refit_workflow/protocol.py`](../src/multilingual_megatron/experiments/thesis/stage1_fit/paper_refit_workflow/protocol.py).

| Paper result | Refit models |
|---|---|
| Main eight-law table and L26 | Chinchilla-target-local, JointMoE-JH-local, adaptive ATLAS active/stored, J0, M2, M5-ND, RN14-stored-reuse |
| Published-form appendix | Additional total-token Chinchilla, ATLAS capacity, He-family |
| Pre-repetition ablations and composition/allocation | C0, J0-ND, M5-ND, M6-ND, M6; M0 retained as capacity control |
| Core expert–coverage interaction | M1, M1-PhiE, M1-PsiE, M2 |
| Shared-coefficient baselines | Pooled JointMoE, pooled ATLAS active/stored, JointMoE-Skaling powered sum |
| Repetition and interaction diagnostics | RN (17 shared), RN13-psi-tied, RN14-no-ridge, RN14-stored-reuse |
| Expert-transform and coverage-exponent appendix | RN16-stored-reuse-ehat, data-only, shared and separate coverage exponents; matched RN14 |

Every law has largest-size, E32, K200/common-language and all-grid fits. The
six named repetition/transform/exponent alternatives in `INNER_MODELS` also
have inner-size-C, inner-E16, inner-K50 and inner-terminal fits. Primary-fit
predictions on L26 are exported as well as the all-grid L26 forecasts.

“Full paper” means its named fitted-law results and their downstream claim
dependencies. It does not repeat discarded historical model searches, every
ATLAS bound/sign variant, neural training, checkpoint scoring, or independent
seed experiments. Measured findings and unrelated benchmark/routing evidence
must be replayed and bound during the release review, not described as newly
trained observations. Existing bootstrap intervals may not be attached to new
coefficients without recomputation or an explicit unchanged-input proof.

## Scientific choices held fixed

- Same response, realized exposures, sampled unique-pool inventories, design
  parameter counts, language cohorts and train/test membership.
- Same configuration-balanced Huber objective and inherited training-fold
  thresholds. Native primary per-language thresholds and all-grid calibration
  remain distinct as in the saved protocol.
- Same individual coefficient bounds, local floors and positive amplitudes.
  Model equalities are eliminated exactly, not ignored by L-BFGS-B.
- Same model-specific ridge: zero for final RN14 and its matched coverage/
  expert variants; retained inherited penalties for historical composition/
  duration/RN ablations. Shared native and powered-sum controls retain zero ridge.
- The same historical training-only calibration and parent anchors are reused.
  This is fresh coefficient optimization, not a from-scratch calibration campaign.
- No law reselection, use of test losses to choose restarts, or change to the
  historical RN13 inner-selection record. L26 remains developmental evidence.

These decisions follow the rationale in the two thesis decision registers.
[Chinchilla](https://arxiv.org/abs/2203.15556) and
[JointMoE](https://arxiv.org/abs/2502.05172) motivate explicit parametric fitting,
robust residual objectives and multistart local optimization. We retain the
deliberate multilingual adaptations rather than claiming exact replication.
[ATLAS](https://arxiv.org/abs/2510.22037) supplies distinct capacity and
transfer/repetition formulations. Its inspected paper does not establish an
optimizer requirement. Local source projects and the detailed decision
comparison are linked from [the design review](stage1_design_review_2026-09-26.md).

## Numerical amendment to D10–D11

The candidate uses **L-BFGS-B for outer shared-parameter optimization**, and
for joint optimization of the nonseparable powered-sum control. The native
positive-form controls already use L-BFGS-B for their outer fits; any joint
recovery optimizer uses L-BFGS-B in this new campaign. Their bounded numerical
recovery and independent least-squares/Newton checks remain recorded.

Small per-language convex Huber problems retain their conditioned robust
least-squares/IRLS solvers. Calling these L-BFGS-B would misdescribe the method.
The powered-sum control is not conditionally linear in its amplitudes and uses
joint fitting, with an analytic gradient and an independent equation replay.

The candidate drops the coupled effective-exponent inequalities and their
implicit rejection in function evaluation. It retains the individual positive
alpha/beta endpoint bounds. Hence this tests whether **coverage-adjusted**
exponents stay positive, not whether all positivity assumptions are unnecessary.
Negative fitted effective exponents remain valid numerical outcomes. They are
recorded and prevent automatic adoption under the proposed interpretation.

RN14 is run in three arms on identical inputs and starts:

1. `slsqp_positive`: coupled positivity enforced, SLSQP.
2. `slsqp_box`: coupled positivity relaxed, SLSQP.
3. `lbfgsb_box`: coupled positivity relaxed, L-BFGS-B; proposed final procedure.

This separates solver effects from domain effects. Both constrained and relaxed
evaluators can compute infeasible trial points; explicit inequalities, rather
than a hidden exception, enforce the domain in the constrained arm.

All shared laws use **48 predetermined starts**. Existing structured/parent
starts supply the first 32; the final 16 are deterministic full-box Sobol starts
in free coordinates (seed 2026092601). Fixed slots and equalities are eliminated.
The relaxed region is explored explicitly; the campaign is not merely a warm
restart of the published optimum. The same points are supplied to all RN14 arms.
Native language-local fits retain their 16/64 training-only escalation.

This is a deliberate restart-budget amendment: it does **not** reproduce the
original 59,049-start M2 search or constitute a pure optimizer comparison for
every historical baseline. RN14's matched arms isolate the solver/domain change
within the new start design; saved predictions supply the historical comparison.
No finite set of local starts proves a global optimum.

The outer objective is scaled by 10,000. L-BFGS-B uses analytic gradients,
`ftol=1e-15`, scaled `gtol=1e-5`, `maxiter=20000`, `maxls=50`, `maxcor=20`.
SLSQP controls use `ftol=1e-12`, `maxiter=4000`. Acceptance checks the unscaled
physical-coordinate KKT residual at `1e-8`, relative objective agreement at
`1e-6`, prediction agreement at `1e-4`, and independent equation replay at
`1e-10`. A successful optimizer flag alone is insufficient. Tolerances are not
relaxed to obtain the old table. Failed starts with a better objective are not
discarded merely to certify a worse result.

## Inputs, preparation and one submission

Profiles keep all source/runtime paths out of numerical code:

- [`paper_refit_full_inputs_otus.json`](../configs/stage1_fit/paper_refit_full_inputs_otus.json)
- [`paper_refit_full_lbfgsb_otus.json`](../configs/stage1_fit/paper_refit_full_lbfgsb_otus.json)

Run from the repository root with the bridge-train environment. All destinations
are create-only; use a new output path for any revised protocol.

```bash
fit_module=multilingual_megatron.experiments.thesis.stage1_fit.paper_refit
conda run -n bridge-train env PYTHONPATH=src:. python -m "$fit_module" prepare --profile configs/stage1_fit/paper_refit_full_inputs_otus.json
conda run -n bridge-train env PYTHONPATH=src:. python -m "$fit_module" plan --profile configs/stage1_fit/paper_refit_full_lbfgsb_otus.json
conda run -n bridge-train env PYTHONPATH=src:. python -m "$fit_module" submit --plan outputs/paper_refit/full_lbfgsb_20260926/plan.json --dry-run
conda run -n bridge-train env PYTHONPATH=src:. python -m "$fit_module" submit --plan outputs/paper_refit/full_lbfgsb_20260926/plan.json --test-only
conda run -n bridge-train env PYTHONPATH=src:. python -m "$fit_module" submit --plan outputs/paper_refit/full_lbfgsb_20260926/plan.json
```

Only the final command submits. One submission schedules fitting arrays,
dependent certification and the report. Libraries use one thread; profile
limits bound combined fit-array concurrency below 128 CPU cores. No GPUs are
requested. Reservation totals are ceilings from job time limits, not measured
runtime estimates. Existing missing or ambiguous submission intents require
reconciliation rather than resubmission.

The current machine's conda launcher cannot resolve a writable environment
directory; the already installed bridge-train interpreter in the runtime profile
is an equivalent way to run these commands with `PYTHONPATH=src:.`.

## Outputs and sealing

The report exports every cell's status, coefficients, bounds, effective-exponent
diagnostics, population-matched predictions, comparison tables, paired solver
scores and differences from saved reference predictions. Missing cells remain
missing; no mean is computed from only two primary folds. The report does not
overwrite manuscript tables or claim an unchanged story by itself.

Before final paper adoption, complete and bind these six gates:

1. **Solver recovery:** all planned fits certified; relaxed RN14 exponents
   positive; compare paired training objectives and predictions. Treat changes
   beyond `1e-6` relative objective / `1e-4` prediction as changes to investigate,
   not permission to tune toward the old result.
2. **Composition and uncertainty:** recompute absolute and mixture-contrast
   errors and affected configuration-bootstrap intervals using the new fits.
3. **Interactions:** recompute the held-out expert–coverage and expansion-gap
   diagnostics; preserve adverse calibration findings.
4. **Allocation:** recompute supported regret, fitted surfaces, crossovers and
   any doubling results with each explicitly named predictor. RN14 must not
   inherit M6-ND's 2.70× result.
5. **Measured evidence:** replay/bind empirical response, preservation, LR/seed,
   benchmark and routing artifacts. These do not become new independent data.
6. **Manuscript review:** check every affected number, ranking, caption and
   qualification. Similar absolute RMSE alone is not proof of unchanged claims.

Record the review as canonical JSON with `report_sha256`, `story_unchanged`,
and `gates` keyed by `solver_recovery`, `composition_and_uncertainty`,
`interaction_diagnostics`, `allocation_and_regret`, `measured_evidence_replay`,
`manuscript_claim_review`. Each gate needs `passed`, a concrete `rationale`, and
nonempty `evidence` entries containing paths relative to the run directory and
SHA-256 hashes. Use `execution.write_json_once` to write canonical JSON.

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m "$fit_module" seal --plan outputs/paper_refit/full_lbfgsb_20260926/plan.json --report outputs/paper_refit/full_lbfgsb_20260926/recovery/v2/report/report.json --review outputs/paper_refit/full_lbfgsb_20260926/paper_review.json
```

The seal verifies complete numerical/scoring results, positive relaxed RN14
exponents, the reviewed report and all downstream evidence hashes. It does not
assert that human judgments are automatically proven by Boolean flags. Every
attempt remains archived even if a gate fails. If claims change, revise the
paper transparently and version the adoption decision rather than hiding the
new result or selectively retaining favorable old coefficients.

## Submitted campaign

Run directory: `outputs/paper_refit/full_lbfgsb_20260926/`.
The plan binds a frozen source snapshot, portable inputs, reference predictions
and preparation-time copies of this protocol and manuscript sources.

| Stage | Slurm job | Tasks |
|---|---:|---:|
| Native language-local fitting | 3442548 | 4,550 |
| Shared-law restart shards | 3442549 | 1,584 |
| Certification | 3442550 | 160 |
| Reporting | 3442551 | 1 |

Preflight: 153 focused tests passed; all 23 shared laws passed independent
equation replay on real inner-E16 training inputs (maximum discrepancy below
5.7e-14); a synthetic C0 fit recovered its generating coefficients and passed
the joint audit; isolated snapshot loading and four Slurm test-only checks
passed. Verification receipts are in the run's `verification/` directory.
These checks do not establish empirical optimizer equivalence. The fitting
arrays allow 126 concurrent cores; the separate certification phase allows 128.
The full job-duration reservation ceiling is 17,357 core-hours, not a forecast.

Inspect completion with `paper_refit status --plan
outputs/paper_refit/full_lbfgsb_20260926/plan.json --scheduler` through the
documented module. Do not submit this plan again.

## Completed review and adoption

The main loss predictor remains **RN14-stored-reuse**, with L-BFGS-B and
individual bounds, without coupled effective-exponent positivity constraints.
All eight main-law fits recover positive effective exponents; the smallest
reported endpoint is 0.19704. This is an empirical domain diagnostic, not a
guarantee that the complete size/data-coupled law is globally monotone.

| Result | Reviewed value or outcome |
|---|---|
| Main-law primary mean RMSE | 0.03331954, displayed 0.03332 |
| Main-law all-grid L26 RMSE | 0.17279937, displayed 0.17280 |
| Main-law maximum change from matched historical predictions | 2.14e-8 nats |
| Matched L-BFGS-B/SLSQP primary and all-grid prediction difference | at most 1.24e-7 nats |
| Auxiliary E16 RMSE, main law | 0.03455 L-BFGS-B; 0.03465 SLSQP |
| Transformed-expert variant | primary mean 0.03298; E16 0.07197 |
| Separate coverage exponents | all three primary fits now available; mean 0.03351 |
| Composition improvement over M5-ND | 0.000652 nats; paired 95% interval [0.000356, 0.000933] |
| Composition mixture contrast at 16B | 0.01708 to 0.01300; 23.9% reduction |
| Main fitted allocation example | M6-ND, 2.70x delay; predictor now explicit in main text/caption |
| Repetition-law allocation sensitivity | RN13 3.96x; RN14 1.40x |
| Measured allocation and preservation | retained 1.62x crossover; 18/50 preserved at the mean-preserving point |

The auxiliary E16 fits reach distinct stationary solutions: L-BFGS-B has a
lower training objective, but individual predictions can differ by 0.07764
nats. These outcomes are retained. This review does not claim identical fits
everywhere, prove global optimality, or retroactively rerun model selection.

Two numerical failures were repaired without changing acceptance thresholds:

- The stored-parameter ATLAS all-grid language fit had an amplitude one floating
  point unit below its lower bound after undoing conditioning. Projection onto
  the exact original bounds restores feasibility; original-coordinate KKT
  remains the criterion. Only that failed language group was recomputed.
- The RN14 largest-size SLSQP-box winner was already stationary, but its joint
  SLSQP audit drifted above the KKT threshold. Two tighter SLSQP audits still
  failed. An independent L-BFGS-B joint audit certifies the **unchanged SLSQP
  winner**, with the actual audit optimizer recorded. It is not relabeled as
  an L-BFGS-B fit.

Recovery v1 and the original failed receipts remain archived. Recovery v2
(Slurm 3450755) supplies three hash-bound replacement receipts, including the
ATLAS aggregate. The amended report certifies 160/160 cells and scores every
registered case. Plan content hash:
`ebf0cd1c2530c758968e22050c664a6740a6589fd3d3a5171758a6771cafac5b`;
reviewed report content hash:
`289f961270c96f59d140b701f539d785970d213e71494601cc0c28f78aa04aaf`.

### Downstream evidence and reproducibility

Paths below are relative to `outputs/paper_refit/full_lbfgsb_20260926/`:

- `review/fresh_prediction_checks_v2/completion.json`: complete fixed-coefficient
  replay of composition, paired configuration bootstrap, interaction diagnostics,
  discrete/continuous allocation and the size-versus-duration sensitivity.
  Job 3451097 ran from the frozen `review/source_v2` directory. The earlier
  review attempt failed on a relocated legacy path; its partial outputs remain
  archived and are not the adoption authority.
- `review/manuscript_diagnostics/receipt.json`: independent equation replay,
  all four expansion-gap predictors, the earlier policy-table controls,
  eight-knot decisions, duration diagnostics, and L26 reuse-error buckets.
  Adverse interaction calibration and late-duration errors remain visible.
- `review/table_claim_checks.json`: 186 displayed numerical table cells checked
  against the new results. The two six-decimal core-ablation means change to
  0.051170 and 0.050980; the main table remains unchanged at displayed precision.
- `review/measured_replay/summary.json`: 195 input files verified and 845 saved
  evidence checks passed. This binds existing measured results; it is not new
  neural training, checkpoint evaluation or a raw-router bootstrap.
- `review/render_main/`, `review/render_appendix/`, and the duration rendering
  receipt bind the three regenerated fitted figures to the new predictions.
- `review/final_tests.log`: 72 fitting/execution/ATLAS/allocation tests passed.
- `review/final_manuscript/` and its manifest preserve the exact reviewed source,
  figures and compiled PDF. Later live manuscript edits do not alter the seal.

The appendix and both decision registers now describe the actual optimizer,
domain, starts, tolerances and audit policy. Prior numerical settings remain
explicitly historical. The paper compiles; remaining TeX warnings concern
layout, not missing references or citations. A pre-existing Taxi1500 citation
key was connected to its existing bibliography entry, and the updated expert
ablation table's headers were shortened to fit the column.

The scientifically unchanged story is conditional loss prediction, measured
expert--coverage interaction, predictor-dependent allocation, and the distinction
between mean and individual-language preservation. L26 remains developmental;
configuration, language, horizon and budget dependence are unchanged.
