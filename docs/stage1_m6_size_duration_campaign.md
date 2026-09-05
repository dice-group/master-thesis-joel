# M6 size-duration development campaign

**Completed:** see [results and conclusions](stage1_m6_size_duration_results_2026-09-05.md).
The final v3 candidate and same-optimizer M6 control pass their numerical audits.
The candidate improves all primary scores but fails the frozen no-tail-regression
gate. Earlier numerical failures are preserved, not overwritten.

This campaign tests **one shared extra parameter**, not a new training recipe:

\[
L_\ell=L_{\infty,\ell}+A_\ell C_6(N,E,K,\mathrm{composition})
+B_\ell T_6(D_\star,E,K)(N/10^8)^\zeta,\qquad 0\leq\zeta\leq0.5.
\]

At ζ = 0 the features, first 14 feature derivatives, and ridge penalty are
exactly M6. Positive ζ allows the larger model's fixed-exposure data penalty
to be greater early and to shrink as training exposure grows. This is a bounded
development hypothesis, not a universal asymptotic scaling law. No new GPU
training, data sampling, LR tuning, or corpus mutation is involved.

## Frozen design

- Same three primary folds, exact training/test membership, training-language
  coverage, trajectory-balanced weights, original M0-derived Huber scales,
  original M6 coefficient bounds and nuisance constraints; fixed λ = 0.01.
- Eight best successful original M6 attempts per fold, ordered by **training
  objective, then start ID**, crossed with ζ starts `0,.01,.03,.1,.3,.5`.
  All 15 shared and all language-specific parameters are refitted on training
  observations only. The anchor IDs may converge to the same basin; they are
  numerical starts, not independent scientific replicates.
- 144 starts in 72 two-start tasks. Pilot tasks 0–2 are the six ζ starts from
  the best largest-size-fold anchor and are reused, not counted twice.
- Pilot gate: all six starts successful, projected-gradient residual ≤ 1e-8,
  finite outputs, and `2 × slowest pilot seconds × 156 / 3600 ≤ 20` core-hours.
  This conservative projection does not benchmark every fold/direct solver,
  and is not a hard billing cap. One hour per task is a scheduler safety limit.
- After complete task coverage, select each fold's three best successful grid
  start IDs by training objective. Run three basin checks plus one independent
  joint solve per fold: 12 checks. No bounds or tolerances expand automatically.
- Require relative objective agreement ≤ 1e-6 and maximum absolute prediction
  difference ≤ 1e-4, positive effective exponents, no rejected active bounds,
  and full rank 15 of the bound-scaled shared prediction Jacobian. Lower null
  contacts for ζ and composition coefficients are numerically allowed. This
  Jacobian check is local with fixed nuisance coefficients, not proof of global
  identifiability. A ζ null fails the scientific improvement gate.

## Frozen improvement gate

All of these must pass:

| Measurement | Requirement |
|---|---:|
| Equal-fold mean RMSE | < M6 0.049631289555012066 |
| Largest-size RMSE | < audited JointMoE J0 0.05098924060389545 |
| E32 RMSE | ≤ M6 0.037903055080416984 |
| K200 common-language RMSE | ≤ M6 0.05304186691098596 |
| ζ | > 1e-8 in each fold |
| Early C→D size-gain error | absolute error smaller than M6 |
| Largest-model E32/K12 and E32/K50 tails | neither RMSE worse than M6 |

The exact retained short/long horizons are 500,039,680 and 32,000,442,368 total
tokens, not rounded nominal labels. The size-gain comparison requires exact
language/E/K/exposure matching. Shared-union whole-trajectory paired bootstrap
intervals use 10,000 draws and preserve overlapping-fold dependence.

The **secondary E32 pressure check** reports K200-minus-K12 loss at matched
target exposure. It uses the maintained `matched_pressure` procedure: linear
interpolation in log target exposure within observed reference support only.
Apply the same operator to observed and predicted curves. It is distinct from
prediction residuals. No new smoothing fit or post-hoc selection gate is added;
ladder D is size-heldout, A–C are training trajectories. M6 can already express
a horizon-dependent pressure; ζ tests the additional size-duration interaction.

## Implementation and source authority

Entry point:
`multilingual_megatron.experiments.thesis.stage1_fit.m6_size_duration`.
The isolated `m6_size_duration_workflow/` package owns model, planning, execution,
and reporting. Historical fit files and accepted baseline artifacts are unchanged.
The core recovery's conditioned convex inner solver is reused. The independent
direct check jointly optimizes shared parameters and transformed nuisance
parameters; it never calls the profiled inner solver inside its objective.

Every packet seals the exact profile, components, parent manifests/results,
accepted baseline predictions, runtime versions, full relevant source inventory,
and a source archive. All fitting source bytes must match the recorded local
Git commit and live bytes; unrelated dirty files and later unrelated commits do
not invalidate a packet. Generated outputs are create-only under a separate
ignored result root. Never overwrite an old packet to repair a scientific change.

## Execution

Use the bridge-train environment, with `PYTHONPATH=src:.` and all BLAS/OpenMP
thread counts set to 1. Profile:
`configs/stage1_fit/slurm_cpu_otus_m6_size_duration_v1.json`.

```bash
python -m multilingual_megatron.experiments.thesis.stage1_fit.m6_size_duration \
  prepare --profile configs/stage1_fit/slurm_cpu_otus_m6_size_duration_v1.json
python -m multilingual_megatron.experiments.thesis.stage1_fit.m6_size_duration \
  --plan result_analysis/stage1_m6_size_duration_v1/plan.json verify
```

Preparation verifies the accepted baseline comparison and M6 audit, null parity,
real-row basis derivatives, exact task coverage, and all six shell scripts. It
does not optimize the new law or submit jobs. Synthetic model, gradient, direct
solver, leakage, gate, coverage, pressure and bootstrap tests live in
`tests/test_stage1_m6_size_duration.py`.

Submission is stagewise under the user's execution authorization:

1. `slurm/pilot.sbatch` (3 tasks, 6 starts); wait for all tasks.
2. Run `pilot-gate`; inspect convergence/timing only. Stop on a failed gate.
3. `slurm/grid.sbatch` (69 remaining tasks, at most 12 concurrent); wait.
4. Run `reduce` (training-only). Missing tasks block; failed optimizer attempts
   are retained. Fewer than three successful starts in a fold blocks auditing.
5. `slurm/audit.sbatch` (12 tasks); wait and audit every identity and tolerance.
6. Run `report`. Failed numerical audits produce a blocked receipt without
   scoring heldouts. Healthy audits produce tables, plots, paired intervals,
   and the frozen gate decision. A scientific gate failure is a valid result.

Gate/reduce/report each also have their own CPU Slurm script. CLI action arguments
follow `--plan ...`. The CLI never submits recursively. Record every job ID and
submission command in the campaign output; query only those IDs when monitoring.
No GPU resources are requested and existing allocations/training jobs are untouched.

## Interpretation

This is **development evidence on already inspected holdouts**, conditional on
the retained one-seed, size/expert-aware LR recipe and nested readouts/languages.
Do not describe even a pass as independent confirmation, universal optimality,
or proof that the paper will be accepted. No faithful ATLAS refit is claimed by
this campaign. C0/J0 are literature-derived comparators; M1/M2/M6 are developed
study laws. A decision-changing success would motivate a fresh confirmation.

## Numerical pilot repair (same scientific protocol)

The v1 source commit `9ebd30a` and job `2870935` are preserved. Its pilot gate
blocked: one of six starts succeeded; five stopped at trial points with inner
normalized KKT residuals between 1.4e-9 and 4.1e-9, exceeding the unchanged
1e-9 requirement. No heldout scores were computed. All three Slurm tasks exited
normally because they successfully recorded those failed optimizer attempts.

The v2 profile is `configs/stage1_fit/slurm_cpu_otus_m6_size_duration_v2.json`;
its output root ends in `_v2`. It binds the failed pilot and verifies identical
protocol and all 144 start identities/coordinates. The only solver change is
an inner fallback: bounded iteratively reweighted least squares refines the
**same convex Huber objective** to normalized KKT ≤ 1e-10 if the original inner
solver fails. Original weights, bounds, ridge and outer settings are untouched.
The fallback is tested against the original objective and records its use.
The six failed-version pilot attempts are additional numerical-development
overhead, not counted as six extra scientific replicates or silently reused.

Final results and execution receipts are linked in the results document above.

### v3: scaled optimizer stopping correction

The complete v2 grid (`2870982`) retained 142 successful starts and two
line-search failures. Its 12 audits (`2871069`) yielded ten healthy checks;
K200 basin task 8 and direct task 11 returned `ABNORMAL` at effectively
unchanged solutions. Their prediction differences were 0 and 1.78e-15, relative
objective differences 0 and 1.33e-15, and normalized outer KKT about 1.20e-10.
They failed on the optimizer success flag, not the frozen numerical tolerances.
The blocked v2 report is preserved and has **no heldout scores**.

The original optimizer requested `gtol=1e-10` on a 10000x scaled objective:
effectively 1e-14 in the unscaled objective, substantially stricter than its
declared acceptance certificate. v3 uses `gtol=1e-5` scaled, or **1e-9 unscaled**,
still ten times stricter than the unchanged **1e-8 acceptance threshold**.
Objective agreement (1e-6 relative), prediction agreement (1e-4 absolute),
inner KKT requirement (1e-9), bounds, ridge, data, start coordinates, and
scientific gates are unchanged. Optimizer success flags are not waived.

The v3 profile binds the blocked report and all 12 prior audits and verifies
that each prior failure is precisely this stationary line-search case. It
reruns the complete unchanged 144-start grid and 12 audits in `_v3`, avoiding
an implicit replacement of selected results. v1/v2 compute remains disclosed
as numerical-development overhead. Active profile:
`configs/stage1_fit/slurm_cpu_otus_m6_size_duration_v3.json`.

### Same-optimizer M6 null control

Before opening any M6-ND heldout scores, a training-only diagnostic re-solved
M6's nuisance coefficients at its retained shared coefficients. The maximum
training prediction changes were 6.95e-5 (largest size), 9.88e-4 (E32), and
3.21e-5 (K200). The objectives changed by only 1.84e-12, 2.58e-10, and 6.16e-13,
respectively; these are not heldout improvement estimates.

To separate an equation benefit from numerical polishing, the source-bound
`m6_null_control.py` sidecar refits the **original M6 equation** with the same
conditioned solver and corrected stopping. ζ is fixed exactly to zero and
there are 14 free shared parameters. It uses the same eight original M6
anchors per fold, followed by three basin checks and a direct check: 24 fit
starts plus 12 numerical checks. Every original data, weight, bound, exposure,
Huber-scale and λ contract is unchanged. The local Jacobian must have rank 14;
the objective/prediction/KKT thresholds remain unchanged.

This supplementary comparison is frozen before candidate heldout scoring,
preserves the original headline thresholds, and reports both retained M6 and
same-optimizer M6 scores. It runs as three single-CPU tasks after the main grid,
not on top of the 12-task grid cap. No baseline result or historical audit is
overwritten. Artifacts live under the active campaign's `null_control/`.
