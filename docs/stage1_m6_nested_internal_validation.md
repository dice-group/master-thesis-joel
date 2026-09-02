# Stage 1 M6 nested internal-validation runbook

Status: completed 2026-08-31 with decision **`retain_registered_m2`**. This is
a CPU-only, permanently review-only analysis of the already-inspected 64
trajectories; it is not prospective confirmation.

## Interpretation of post-hoc model development

Post-hoc development of a scaling-law form is normal in empirical scaling-law
work; it does **not** make M6 invalid or exclude it from the paper's principal
results.  For example, ATLAS states that it tested several law variations and
settled on its reported form using empirical fit and interpretability
criteria.  The appropriate response is transparent reporting—not an
artificial requirement that every useful law must have been specified before
the data were observed.

M6 and ridge lambda `0.01` were selected in the earlier screen using the same
64-trajectory grid, including aggregate and K200 results from the three
structured axis holdouts.  Its axis-holdout RMSEs are nevertheless directly
comparable with M0--M2 because all candidates were fitted and scored on the
same three memberships.  They may be reported prominently in one table, with
M6 labelled as post-registration model development rather than preregistered
confirmation.

The later four-ladder analysis provides a separate robustness view.  Within
each outer-ladder split, the outer score is hidden from the inner choice
between M2 and the already fixed M6 candidate.  The M6 formula and ridge were
**not** reinvented using only the other three ladders: they remain fixed from
the full-grid screen.  Thus this is valid post-selection nested sensitivity,
but not a completely untouched test of M6's invention.

The remaining limitation is scope, not legitimacy: this is evidence within
the observed nested mixtures, rather than a claim that M6 has already been
validated on a newly trained, alternative same-$K$ language composition.

## Frozen method and claim boundary

The method is **post-selection, winner-only nested internal validation on the
same 64 trajectories, with outer-ladder scores isolated from inner
M2-versus-M6 selection**. The only candidate is the exploratory-screen winner,
M6 at ridge lambda `0.01`. No M5 variant, alternate lambda, or outer result may
enter selection.

M6 keeps the 14-parameter composition-aware form documented in
`docs/stage1_m5_m6_exploratory_screen.md`. Every M6 fit starts from the eight
best successful exact-membership M2-KN anchors crossed with the locked
`{0, 0.03, 0.1}^3` composition seeds: 216 starts. All ten M2 coordinates and
all four M6 extension coordinates are reoptimized. Each fitted language also
profiles the same three nuisance coefficients as the predecessor laws; these
are not outer search dimensions.

This design reuses the sealed 16 nested memberships, M0 scale decisions, and
M2 comparator results only after exact profile, file-hash, membership,
objective, delta, fit-row, inner-health-report, and outer-audit bindings pass.
The historical manifests retain their original source provenance; they are not
regenerated against the current worktree. A new confirmation receipt instead
rederives the loss-blind
composition snapshot and binds the current facade, campaign helper, component
builder, profile, and all historical parents. Review-only planning does not
require a clean Git commit, but the exact current fitter and runner bytes are
hashed. Freeze those bytes before `prepare` and do not edit them until every
fit, reduction, audit, and report is complete.

The independent resampling unit is a whole training trajectory. Checkpoints
and language rows are never treated as independent replicates. This package
can nominate M6 for a later fresh prospective trajectory panel, but it cannot
replace registered M2 or itself establish prospective confirmation.

## Locked analysis

For each of four outer ladder holdouts, three inner memberships compare exact
historical M2 with fixed M6 using the existing paired 10,000-bootstrap
whole-trajectory one-standard-error selector in simplicity order `M2, M6`.
The four outer memberships are inaccessible to this selection report. Only
after that report is sealed does the facade plan all four 216-start outer M6
refits. Fitting all four preserves both:

- the primary nested-selected M2-or-M6 procedure; and
- a secondary fixed-M6 diagnostic on every outer ladder.

The exact-membership M1 comparator is mandatory for the final K200 conclusion.
It is a separable wave of four definitive 6,561-start M1 grids using the same
outer memberships and exact M0 objective/delta. It may execute in parallel
with the anchor and inner work, but its held-out scores are not read until the
inner report and outer plan are sealed.

Every inner M6, outer M6, and outer M1 fit must pass a three-start equivalent-
basin audit, a resolved direct-equivalence audit, positive effective alpha and
beta, and full bound-scaled shared-prediction-Jacobian rank. Only lower-bound
contacts on M6's nested-null `eta_family`, `eta_script`, and `gamma_other`
coordinates are allowed. Audit manifests always use two starts per task,
including audits of the 12-start-per-task M1 grid.

The final decision is `candidate_for_prospective_confirmation` only when all
of these predeclared gates pass:

1. M6 is selected in at least three of four inner loops.
2. The nested-selected procedure has lower observed RMSE than exact-membership
   M2 over all 64 outer trajectories, and the paired 90th percentile of its
   RMSE difference is below zero.
3. The same two M2 gates pass on the 16 outer K200 trajectories restricted to
   the common-language population.
4. Fixed M6 has lower observed K200 RMSE than exact-membership M1, and the
   paired 90th percentile of `RMSE(M6) - RMSE(M1)` is below zero.
5. Every required M6 and M1 numerical audit is healthy.

Failure of any gate returns `retain_registered_m2`. R-squared and fitted
coordinates remain descriptive.

## Observed nested result

M6 was selected in all four inner loops, and all required outer M6 and
exact-membership M1 numerical audits were healthy. The nested procedure also
had lower observed RMSE than M2 on every outer ladder. Aggregated over all 64
outer trajectories, however, its improvement was only 0.51%: RMSE changed
from `0.06030197` for M2 to `0.05999677` for M6. The paired whole-trajectory
bootstrap probability of a lower M6 RMSE was `0.893`, but the frozen 90th
percentile of `RMSE(M6) - RMSE(M2)` was `+0.00001085`. Because that percentile
is not below zero, the mandatory overall gate failed.

The K200 result was materially stronger. On the 16 outer K200 trajectories in
the common-language population, M6 reduced RMSE from `0.07147263` for M2 to
`0.06960197`, a 2.62% reduction. Its paired 90th-percentile difference was
`-0.00091736` and its bootstrap probability of lower RMSE was `0.9991`.
Against the exact-membership M1 comparator, M6 reduced K200 RMSE from
`0.07326894` to `0.06960197`, a 5.00% reduction, with paired 90th percentile
`-0.00113093` and bootstrap probability `0.9745`. Both frozen K200 gates
therefore passed.

The original registered inner numerical audit remains preserved as failed for
one marginal basin cell. A disclosed, one-shot post-observation
strict-convergence amendment reproduced all three basin solutions within the
unchanged `1e-4` prediction and `1e-6` relative-objective tolerances, without
changing the retained fit or reading outer scores. This restored numerical
eligibility but does not turn the analysis into prospective confirmation.

The authoritative disclosure is
`result_analysis/stage1_m6_nested_v1/reports/nested_final_disclosure-29d0ed874252.json`
(`173a8c4dfe15cff19bf07d7b0ce3cf096ac3f0bfbd40e416742b48129af2f705`,
canonical embedded hash). The underlying report is
`result_analysis/stage1_m6_nested_v1/reports/nested_final-29d0ed874252.json`
(`a5f1d45e45a4ee1110cfa6bab7821dd7b459aa1a18a5daade9ceb9e01b323409`,
canonical embedded hash). The result supports M6 as a strong candidate for a
fresh prospective panel, especially for K200, but it does not establish M6 as
the replacement for registered M2.

The repository has one general nested campaign facade: `m6_nested.py`.
`m6_nested_amendment.py` is the evidence-specific one-shot executor for the
failed numerical cell, while `m6_nested_amended.py` only consumes its accepted
lineage and emits the amended report/disclosure. They are not competing
general implementations. These public modules are now thin command and import
facades; cohesive implementation ownership is split across
`m5_m6_workflow/` and `m6_nested_workflow/`, with fail-closed source-bundle
verification before new receipts or plans are written.

The completed artifacts still bind the original fitted source bytes, preserved
by Git commit `eed285937c21949b79e7e03e7e893d238f581374`. They must be
interpreted or reproduced from that commit. The modular maintenance successor
was checked for exact deterministic formula, grid, regularization, gate,
Slurm, and CLI parity, but it is not claimed to have generated the completed
artifacts and cannot replace their sealed lineage. Any future execution must
create a new source-bound receipt and output lineage.

## Workload and execution graph

The canonical profile is
`configs/stage1_fit/slurm_cpu_otus_m6_nested_v1.json`; generated artifacts live
under ignored root `result_analysis/stage1_m6_nested_v1/`. BLAS is fixed to one
thread. The CLI emits Slurm scripts but never submits them.

| Wave | Manifests | Starts | Array tasks |
|---|---:|---:|---:|
| exact-membership M2-KN anchors | 16 | 384 | 192 |
| inner M6 | 12 | 2,592 | 1,296 |
| inner M6 audits | 24 | 48 | 36 |
| outer fixed M6 | 4 | 864 | 432 |
| outer M6 audits | 8 | 16 | 12 |
| outer full-grid M1 | 4 | 26,244 | 2,188 |
| outer M1 audits | 8 | 16 | 12 |
| **Total** | **76** | **30,164** | **4,168** |

Anchor and M1 fits can launch together. Inner fits wait for reduced anchors;
inner audits and the inner report then form a hard barrier before outer M6
planning. M1 audits can proceed independently, but final reporting waits for
both healthy outer audit reports.

## Submission runbook

Use the repository environment explicitly:

```bash
PYTHON=/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python
MODULE=multilingual_megatron.experiments.thesis.stage1_fit.m6_nested
AMENDMENT_MODULE=multilingual_megatron.experiments.thesis.stage1_fit.m6_nested_amendment
AMENDED_MODULE=multilingual_megatron.experiments.thesis.stage1_fit.m6_nested_amended
PROFILE=configs/stage1_fit/slurm_cpu_otus_m6_nested_v1.json

env PYTHONPATH=src:. "$PYTHON" -m "$MODULE" inspect --profile "$PROFILE"
env PYTHONPATH=src:. "$PYTHON" -m "$MODULE" prepare --profile "$PROFILE"
env PYTHONPATH=src:. "$PYTHON" -m "$MODULE" plan-anchors --profile "$PROFILE"
env PYTHONPATH=src:. "$PYTHON" -m "$MODULE" plan-m1-outer --profile "$PROFILE"
env PYTHONPATH=src:. "$PYTHON" -m "$MODULE" emit-slurm --index ANCHOR_INDEX
env PYTHONPATH=src:. "$PYTHON" -m "$MODULE" emit-slurm --index M1_INDEX
```

Submit all returned anchor and M1 scripts through the authorized scheduler
workflow. For each completed index, run `status` and then `reduce-index`.
After anchors reduce:

```bash
env PYTHONPATH=src:. "$PYTHON" -m "$MODULE" plan-inner --profile "$PROFILE" --anchor-index ANCHOR_INDEX
env PYTHONPATH=src:. "$PYTHON" -m "$MODULE" emit-slurm --index INNER_INDEX
```

After inner fits reduce, plan, emit, execute, and reduce their audits, then seal
selection without outer scores:

```bash
env PYTHONPATH=src:. "$PYTHON" -m "$MODULE" plan-audits --index INNER_INDEX
env PYTHONPATH=src:. "$PYTHON" -m "$MODULE" emit-slurm --index INNER_AUDIT_INDEX
# Submit every returned audit script, then wait for all tasks.
env PYTHONPATH=src:. "$PYTHON" -m "$MODULE" status --index INNER_AUDIT_INDEX
env PYTHONPATH=src:. "$PYTHON" -m "$MODULE" reduce-index --index INNER_AUDIT_INDEX
env PYTHONPATH=src:. "$PYTHON" -m "$MODULE" audit --index INNER_INDEX --audit-index INNER_AUDIT_INDEX
```

For a healthy original audit, seal the normal inner report with:

```bash
env PYTHONPATH=src:. "$PYTHON" -m "$MODULE" inner-report --index INNER_INDEX --audit INNER_AUDIT
```

The completed run instead preserved the original failed audit and used the
single disclosed amendment branch below. The `plan` command emits but does not
submit its three-task Slurm script. This branch is one-shot and refuses a
second plan for the same failed audit:

```bash
env PYTHONPATH=src:. "$PYTHON" -m "$AMENDMENT_MODULE" plan \
  --index INNER_INDEX --audit-index INNER_AUDIT_INDEX --failed-audit INNER_AUDIT
# Submit the returned script through the authorized scheduler workflow.
env PYTHONPATH=src:. "$PYTHON" -m "$AMENDMENT_MODULE" status --plan AMENDMENT_PLAN
env PYTHONPATH=src:. "$PYTHON" -m "$AMENDMENT_MODULE" finalize --plan AMENDMENT_PLAN
env PYTHONPATH=src:. "$PYTHON" -m "$AMENDED_MODULE" inner-report \
  --index INNER_INDEX --failed-audit INNER_AUDIT --acceptance AMENDMENT_ACCEPTANCE
```

Only now plan the four outer M6 fits. A healthy original audit uses
`$MODULE plan-outer`; the completed amended lineage must use the following
source-bound consumer. Execute/reduce the resulting fits and audits with the
same `$MODULE` `emit-slurm`, `status`, `reduce-index`, `plan-audits`, and
`audit` commands:

```bash
env PYTHONPATH=src:. "$PYTHON" -m "$AMENDED_MODULE" plan-outer --profile "$PROFILE" \
  --anchor-index ANCHOR_INDEX --inner-report AMENDED_INNER_REPORT
```

Plan and execute the M1 audits after its base index has reduced. The final
report refuses to run without both exact bound audit artifacts:

```bash
env PYTHONPATH=src:. "$PYTHON" -m "$MODULE" final-report \
  --index OUTER_INDEX --audit OUTER_AUDIT \
  --m1-index M1_INDEX --m1-audit M1_AUDIT
env PYTHONPATH=src:. "$PYTHON" -m "$AMENDED_MODULE" final-disclosure \
  --final-report FINAL_REPORT --outer-index OUTER_INDEX \
  --inner-report AMENDED_INNER_REPORT
```

Retain scheduler job IDs and submission receipts outside this facade.
