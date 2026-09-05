# M6 size-duration development campaign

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

Campaign results and execution receipts will be linked here after completion.
