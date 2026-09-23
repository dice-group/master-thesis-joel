# Expanded ATLAS comparison — frozen implementation contract

This workstream implements the approved CPU-only baseline plan. The existing
`stage1_atlas_full_pilot_v1/v2` pilots and their failed gates remain unchanged. This is a new
predictive comparison, not a retroactive identification or numerical pass.
The original campaign lives at `result_analysis/stage1_atlas_comparison_v1/`;
the retained numerical implementation was sealed in `result_analysis/stage1_atlas_comparison_v2/`.
The v3 internal-stopping experiment is archived and rejected (see below).
**Current authority: v10, with 42/53 variants fully certified and 69 unresolved
fits across eleven signed full-ATLAS settings. The subsequent six-case
precision pilot certified no additional cases; its full rerun was not launched.**
The original 65-variant panel remains incomplete; its 12 constructed variants
are deferred, not defeated. Earlier v1--v9 sections below are historical records,
not alternative current results.

## Maintenance and evidence retention

Following `docs/engineering_contract.md`, the maintained comparison entrypoint
is `python -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_comparison --help`;
its implementation belongs to the experiment-owned `atlas_comparison_workflow`
package. Recovery tools are explicit opt-in surfaces, not parallel recommended
workflows. Six new operational profiles remain: comparison v8/v9/v10, recovery
lab v5/v6, and size-duration ablations. The thirteen earlier profiles (comparison
v1--v7, full-pilot v1/v2, recovery lab v1--v4) are retired from the active tree,
along with `atlas_full_refinement.py`, `atlas_full_refinement_numerics.py`, their
legacy test, and the separate full-pilot report. Their exact bytes are retained
in `result_analysis/stage1_atlas_history_v1/retired_sources.tar.gz` with a
Git-tracked `manifest.json`; the seventeen removed paths are listed there.

The current implementation still imports `atlas_full_pilot.py` for I/O helpers
and `atlas_full_model.py` for saturation and starting values, so these stay.
Active equation, comparison and ablation checks remain in `stage1_science`.
No numerical code, fit thresholds, selected coefficients or scores changed.

The retirement archive was verified before any removal: all seventeen files
restored byte-identically into a fresh directory. A separate local
`result_analysis/stage1_atlas_history_v1/evidence.tar.gz` preserves 88,823 files
across all eighteen ATLAS result roots plus the retired files, including failed
fits, packets, plans, source snapshots, logs and reports. Every archived member
was hash-verified and all originals rechecked unchanged. Only Python caches
were excluded. The full archive (650,373,886 bytes) and its detailed inventory
are ignored; the small source archive (20,373 bytes) and manifest are tracked.
This is a local recovery copy, not an off-filesystem backup or the full external
baseline/corpus dependency closure. No original result directory was deleted.

To inspect the retired implementation without repopulating the active tree:

```bash
atlas_history_restore=$(mktemp -d /tmp/atlas-history.XXXXXX)
tar -xzf result_analysis/stage1_atlas_history_v1/retired_sources.tar.gz -C "$atlas_history_restore"
```

The archive restores original repository-relative paths. Old sealed manifests
still contain their original absolute bindings: historical execution requires
those expected paths and external inputs, or a separately validated relocation
layer. Do not rewrite sealed manifests or rerun into occupied result roots.
Commands in the historical sections below require their archived profiles;
they are not the maintained entrypoints.

Git keeps the small immutable v10 `reports/report.json` and `model_status.csv`,
and the precision pilot's completion, stop decision, accounting and validation
records. The report includes the score statistics and plan/audit/output hashes;
the decision retains the negative recovery outcome and new best-known training
minima. Bulk predictions, per-fit receipts, archived runtimes and source inputs
remain ignored in their original result roots and the local evidence archive.
The Git records alone are **not a self-contained replay bundle**. Keep the full
hash-bound lineage, including all 39 new pilot attempts, before any future
storage cleanup. Original result evidence was neither deleted nor regenerated.

`result_analysis/stage1_reviewer_revision_v1/` is a separate generated reviewer
export, frozen against **v8 (21 certified settings)**, not the final v10 panel.
Only its existing `manifest.json` is retained in Git; its 37 bound outputs
(about 56 MB on disk), including coefficient packets, prediction tables and
tokenizer, stay ignored. The manifest's 65 source bindings, all 37 output hashes
and producer hash verified on 2026-09-06. Its producer is the separate
ATLAS-v8 exporter, now retired from active code; its source is recoverable as
documented in the [cleanup record](stage1_repository_cleanup.md#non-topic-analysis-cleanup--2026-09-24).
Updating that export to v10 requires a new versioned artifact, not editing
the frozen v1 results or relabeling them as current.

Initial preservation validation: the seven retained result/receipt files total 50,172
bytes. All eight v10 report-bound outputs verified; 54 focused active fitting
tests passed, and the maintained comparison CLI help check passed. No optimizer
or scoring semantics changed in this cleanup.

Post-retirement validation: **340 Stage 1 science tests passed** (65.040
seconds). The frozen v10 loader passed with `verify_inputs=True` both before
and after retirement; all 96 precision-pilot source/input bindings still
verify. The retired refinement modules are no longer importable from the
active package, and the maintained CLI help check passes. The staged fitting
snapshot now contains 39 files rather than 54, including the two compact
archive/provenance artifacts. Unrelated work remains outside this cleanup.

## Scientific contract

Use the sealed M6-ND v3 largest-size, E32, and K200-common-language folds.
Reuse the original trajectory weights and fold Huber thresholds, with a
constant normalization within target language. No GPU training, new study-law
search, heldout-based start selection, ridge selection, or language dropping.
Reconstruct the old predictions and reproduce scores to 1e-12 before reuse.

The 65 predeclared new variants are five controls and 60 ATLAS variants:

- Chinchilla with target or total exposure; published-transform JointMoE;
  ATLAS capacity/count; and a He-form family-share adaptation.
- Full adaptive ATLAS and its target-plus-remainder ablation each use active
  and total N, signed and nonnegative weights, tau caps 100/1000/10000, and
  lambda caps 10/100 (24 variants each).
- Our constructed ATLAS--JointMoE adaptation uses active N and the same sign
  and cap grid (12 variants). It is not called a published ATLAS model.

All **new** fits have independent coefficients per target. Historical
C0/J0/M0 retain their shared nonlinear coefficients. Thus both pooling choices
remain visible, never conflated. The JointMoE expert transform is the published
fixed mapping with E_start=2.0732 and E_max=290.4521, refitting the remaining
shape/amplitude coefficients. This is an equation refit, not author-optimizer
reproduction or a claim to re-estimate expert saturation from four E values.

The full ATLAS form is

\[
L_\ell=c_\ell+A_\ell(N/10^8)^{-\alpha_\ell}
+B_\ell(D_{eff,\ell}/10^9)^{-\beta_\ell},\quad
D_{eff,\ell}=S_{\lambda_\ell}(D_\ell,U_\ell)
+\sum_{i=1}^3\tau_{\ell i}S_{\lambda_\ell}(D_i,U_i)
+\tau_{\ell o}S_{\lambda_\ell}(D_o,U_o).
\]

S is the paper's piecewise repetition saturation, including its exact
lambda=0 limit. One lambda is shared across sources within a target.
The MoE adaptation replaces the capacity/data terms by

\[
A_\ell e^{\delta_\ell g(E)}(N/10^8)^{-\alpha_\ell(E)}
+B_\ell e^{\omega_\ell g(E)}(D_{eff,\ell}/10^9)^{-\beta_\ell(E)},
\]

where g is the existing JH normalized log transformed-expert coordinate and
alpha/beta interpolate their E1/E32 endpoints. Equal endpoints and zero
delta/omega recover ATLAS; lambda=0 and every tau=1 recover local JH on D_total.

For He, fit `(c+A N^-alpha+B D_total^-beta) p_family^-gamma` on raw NLL, then
subtract the bound language unigram NLL. Family shares come from the existing
FineWeb2 inventory; absent labels are explicitly singleton groups. This is a
per-language/family-metadata adaptation, not reproduction of He's family-level
population, grouping granularity, or original fitting metric.

## Inputs and constraints

- Reuse exact original-document train-pool U, before rehydration, including
  EOD. Never substitute censored upstream inventory or emitted-copy totals.
  Nonuniform document repetition remains an approximation of uniform epochs.
- Choose three donors using only training-fold co-exposure, with existing
  deterministic ranking. Remainder U includes only present non-donor sources.
- Validate configured total N by `2*h*vocab+(4+9E)*layers*h^2`, and active N by
  `2*h*vocab+13*layers*h^2`, against all 16 released configs. These are design
  counts, omitting small runtime terms consistently, not runtime-exact counts.
- Fit positive raw-NLL floors/amplitudes. Alpha/beta endpoints remain in
  [0.01,2], signed expert/capacity exponents in [-1,1], He gamma in [0,2].
  All these are disclosed study bounds. Report contacts, not mechanistic
  identification or global optima.
- The paper does not unambiguously specify nonnegative tau. Therefore retain
  both signed and nonnegative operational domains. Signed fits enforce
  `D_eff/D_target >= 1e-10` on all declared train/test **covariates**. No test
  outcomes occur in optimizer packets. This loss-blind domain information is
  explicitly available before fitting, not a hidden test-error selection.

## Numerical and execution protocol

Use 16 deterministic starts (including the old four), escalating to 64 when
the second batch improves the best training objective by relative >1e-6 or
the selected solution lacks independent certification. Solve three bounded
linear coefficients by conditioned Huber variable projection. Nonnegative
fits use L-BFGS-B; signed fits use constrained SLSQP. The independent joint
audit uses original-coordinate least squares. Infeasible trial extensions
are never used for accepted predictions; certification evaluates the original
equation and the full constrained KKT residual.

Require KKT <=1e-8, independent objective agreement <=1e-6 relative and
training prediction agreement <=1e-4. Failed starts stay recorded. An
unidentified coefficient is not automatically a failed prediction.
Profile lambda/transfer directions at zero, half the selected value and the
cap (also the negative cap for signed weights) when rank/boundary diagnostics
flag ambiguity. Refit freely if a profile improves the selected objective.
Retain actual coefficient sets within relative 1e-6 and 1e-5 for prediction
sensitivity; do not treat the resulting range as a confidence interval.

The numerical pilot covers each equation/count/sign class and paired cap
extremes on the three legacy diagnostic languages with rotating folds, plus
extra targets selected by training K-support. No losses select pilot targets.
Pilot: 3 cores for at most 20 minutes (1 allocated core-hour).
Main: 12 cores for at most four hours (48 allocated core-hours), only when
the pilot's worst per-class runtime times two forecasts within that budget.
Local tests/preparation are separate, small CPU checks within the 50-core-hour
overall limit. The runner admits each phase only once and stops before its
walltime limit, preserving completed receipts. No nested Slurm submissions.

```bash
python -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_comparison prepare --profile configs/stage1_fit/slurm_cpu_otus_atlas_comparison_v2.json
sbatch --parsable result_analysis/stage1_atlas_comparison_v2/pilot.sbatch
python -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_comparison pilot-gate --plan result_analysis/stage1_atlas_comparison_v2/plan.json
# Only after launch_allowed=true:
sbatch --parsable result_analysis/stage1_atlas_comparison_v2/main.sbatch
python -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_comparison audit --plan result_analysis/stage1_atlas_comparison_v2/plan.json
python -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_comparison evaluate --plan result_analysis/stage1_atlas_comparison_v2/plan.json
```

These document the lifecycle, not commands to rerun into occupied roots. The
v2 pilot/audit/report already exist; its `launch_allowed` is **false**. Execution
and reports are create-only. Any approved budget or panel change requires a
new sealed amendment, including accounting for **all three** completed pilots.

The profile pins bridge-train's explicit interpreter because `conda run`
currently fails with `NoWritableEnvsDirError`. Pin BLAS/OpenMP to one thread.
The exact source archive, inputs, packets, environment, scripts, and receipts
are hash-bound; old results and user edits elsewhere remain untouched.

## Reporting and claim gate

A variant must certify every target before entering the matched main scoring
population. Missing or failed targets make the variant **unresolved**, not
poor-performing; no silent subsets. Retain all model/sign/cap/count rows.
Report trajectory-balanced holdout RMSE and equal-fold mean, descriptive paired
whole-trajectory bootstrap intervals, per-language R2, expert/coverage/horizon
residuals, and especially the pre-existing late E32 K12/K50 regressions.

Prediction sensitivity chooses entire per-target coefficient sets, not an
independent prediction for every row. Its best-for-baseline score is an
explicit, non-deployable conservative oracle diagnostic, never the headline
selector. A robust all-baseline claim requires a complete certified panel,
lower RMSE on all three folds, supported aggregate paired differences and no
reversal across the tested cap/sign/count/coefficient sensitivities. Even a
pass remains development evidence on previously inspected data.

Manuscript-ready text is generated from those gates. An unresolved panel
explicitly prohibits claims of beating full ATLAS/all baselines. No conference
submission is performed by this workflow.

## Pilot and numerical-only amendment (2026-09-06)

The v1 pilot, Slurm 2872596, completed 85 cases in 323 allocated wall seconds
on three cores, with no GPU allocation: 0.26917 allocated core-hours. The
final certification tally is **80/85**. All five unresolved cases are the
constructed MoE-aware ATLAS at signed tau cap 10000 and lambda cap 100; none
is a native ATLAS form. Independent joint fits discovered lower training
objectives or exceeded the unchanged objective-agreement tolerance.

The complete v1 budget forecast is **232.229 core-hours**, so its full run
was not launched. Its plan, receipts, failed gate, audit and explicitly
unresolved report are preserved; no new heldout predictions were scored.

Before requesting a larger budget, v2 removes **exact duplicate D/U domain
constraints**, not training outcomes. For example, 100 domain rows collapse
to seven distinct constraints. The complete feasible set is unchanged; the
joint-audit trial penalty retains original multiplicities, and final KKT
checks use the original full domain. Tests verify domain and derivative
reconstruction and the equivalent penalty, while preparation verifies exact
D/U reconstruction for every real packet. Cached repeated constraints avoid
redundant evaluations without changing equations or bounds.

If an independent audit reveals a better certified training solution, v2
allows at most two additional variable-projection solves initialized there,
each followed by a fresh joint audit. An audit is never accepted as its own
independent confirmation. All audit history is retained. Coefficient bounds,
responses, weights, starts, numerical thresholds and heldout isolation remain
unchanged. The v1 actual allocation is charged to the same 50-core-hour budget.
Use the commands above with the `v2` profile/output root for this amendment;
historical v1 source is retained in its immutable source archive.

The v2 pilot, Slurm 2872648, completed all 85 cases in 213 allocated seconds
on three CPU cores (0.17750 core-hours). Certification improved to **83/85**;
only the widest signed constructed MoE variant remains unresolved for two
targets. All native ATLAS pilot cases certify. The full forecast remains
**153.510 core-hours**, so the main run was not launched. The v2 audit/report
remain explicitly unresolved, without scoring partial language populations.

A final bounded v3 pilot changes only SLSQP's internal `ftol` from 1e-12 to
1e-9 on the objective scaled by 1e4. This avoids seeking roughly 1e-16 raw
objective precision on flat directions. The physical KKT (1e-8), independent
objective (1e-6 relative), and training prediction (1e-4) acceptance thresholds
are **unchanged**, as are equations, data, bounds, starts and pilot cases.
An internal optimizer success cannot bypass certification. v1 and v2 actual
costs are charged to the same overall cap; use the `v3` profile/root. If this
still exceeds the forecast gate, a larger budget or separately approved
smaller panel is required; the full run must not be launched silently.

### Final pilot decision and remaining authorization

| Pilot | Slurm job | Certified / 85 | Full forecast, CPU-core-hours | Actual allocated CPU-core-hours |
|---|---:|---:|---:|---:|
| v1 | 2872596 | 80 | 232.229 | 0.26917 |
| v2, retained | 2872648 | 83 | 153.510 | 0.17750 |
| v3, rejected | 2872895 | 77 | 127.638 | 0.17500 |

All jobs completed with exit 0:0 and no GPUs. The three pilots consumed
**0.62167 allocated CPU-core-hours** in total; local preparation/tests are
additional small CPU work. No main job was submitted, and no new partial
language populations were scored. v3 did not improve certification or pass
the cost gate, so the maintained source was restored byte-for-byte to v2.
Its rejected source, settings, failures and reports remain archived in v3.
All 24 native full-ATLAS and all 24 ablation pilot cases certify in each
version; this is a numerical pilot result, **not** a full-population RMSE result.

The retained v2 conservative forecast decomposes as follows:

| Predeclared comparator block | Variants | Forecast, CPU-core-hours |
|---|---:|---:|
| Literature controls | 5 | 0.697 |
| Full adaptive ATLAS | 24 | 32.630 |
| Target-plus-remainder ablation | 24 | 8.318 |
| Constructed MoE--ATLAS | 12 | 111.864 |

Thus the **53-variant native-ATLAS/control panel forecasts 41.646 core-hours**,
while the constructed extension dominates the full budget and both remaining
v2 audit disagreements. This forecast uses the unchanged two-times-worst
pilot cost rule; it is not a guaranteed runtime or proof that every target
will certify. The recommended next decision is to authorize this reduced
first-stage panel within the original cap, explicitly deferring the 12
constructed variants. This requires an approved, newly sealed protocol; it
has **not** been launched or silently substituted for the full panel. An
alternative is to authorize a larger full-panel budget plus numerical
contingency; even that cannot guarantee every fit passes.

### Validation and artifact handoff

The maintained v2 source passed 61 focused tests and all 312 tests in the
curated `stage1_science` suite. The rejected v3 also passed its 313 deterministic
tests, illustrating why real numerical certification remains necessary.
Existing C0/J0/M0/M1/M2/M6 and M6-ND fold scores were reproduced to at most
1.39e-17 difference before reuse. The historical C0 target-token label was
corrected in the canonical M6-ND document without changing historical scores
or sealed receipts.

Retained v2 evidence:

- Plan: `b46584d57fb61300c6519f9bd5b4be468e1b74a10af4629d5208a85eabef9fef`.
- Pilot gate: `f05b319243cad716cb45f18c338760c55cd178ff5eff2c0b8d3c2f7e4695f494`.
- Audit: `2d1b7430970ab16b12ec615eeccf3253c1b63fccadf90d3f48fc3ef974c0f206`.
- Report: `fd1c9c9a1dd608860668232b42c66603fbb6f3de8554a5f7b919b541994ce53c`.

See each campaign's `plan.json`, `pilot_gate.json`, `audit.json`, `execution/`,
and `reports/summary.md`; `reports/model_status.csv` explicitly marks all 65
full-population comparators unresolved, mostly because they were not run.
The amended manuscript distinguishes old ATLAS-inspired ablations from full
ATLAS and makes no all-baseline claim. Its readiness file treats the earlier
reviewed PDF as historical, not certification of the new source.

The paper's separate `build/atlas_comparison_review/acl_latex.pdf` compiles to
20 A4 pages with the Conclusion ending on page 8, resolved references and
citations, no overfull boxes, and 52/52 embedded fonts. Changed-page/boundary
visual checks and anonymity-string checks passed. Its SHA-256 is
`7d1446cc232d5331f8f2df5287913ac5b55fc7c9ce013a13b52eb104804f948b`.
This is a scoped local build audit, not a new independent full-paper review;
the old PDF remains unchanged. Read `SUBMISSION_READINESS.md` before release.

## Authorized native/control execution: v4 (2026-09-06)

The user approved the approximately 42-core-hour panel, explicitly deferring
the 12 constructed MoE--ATLAS variants. The active output root is
`result_analysis/stage1_atlas_comparison_v4_native/` and its profile is
`configs/stage1_fit/slurm_cpu_otus_atlas_comparison_v4_native.json`.

The 53 variants cover all five controls, all 24 full-adaptive ATLAS settings,
and all 24 target-plus-remainder settings: 450 target/fold packets each,
**23,850 required fits** in total. This changes only comparison membership,
not equations, data, coefficient bounds, starts, or v2 numerical tolerances.
Main results can support a claim only about this disclosed reduced panel,
never completion of or superiority over the original 65-variant panel.

All 63 native/control pilot fits are inherited from v2, not re-executed.
Preparation verifies byte-identical packets, observations and historical
predictions; identical scientific protocol/environment; and every previously
bound fitting source except the explicitly amended orchestration, reporting,
and tests. It verifies the sealed original audit and each inherited receipt,
preserves the original task/source identity, and remaps only campaign task
indices. The main audit independently rechecks inherited fits again.

There is no new pilot allocation or runnable pilot phase. All three previous
pilots' actual accounting (0.62167 allocated core-hours) is bound to the new
plan. The main ceiling stays at 12 CPUs for four hours, leaving room within
the original 50-core-hour cap for preparation, tests, and audit. Main launch
still requires the unchanged conservative forecast gate to pass.

```bash
python -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_comparison prepare --profile configs/stage1_fit/slurm_cpu_otus_atlas_comparison_v4_native.json
python -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_comparison pilot-gate --plan result_analysis/stage1_atlas_comparison_v4_native/plan.json
# Only after launch_allowed=true:
sbatch --parsable result_analysis/stage1_atlas_comparison_v4_native/main.sbatch
# After execution completes:
python -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_comparison audit --plan result_analysis/stage1_atlas_comparison_v4_native/plan.json
python -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_comparison evaluate --plan result_analysis/stage1_atlas_comparison_v4_native/plan.json
```

These are create-only lifecycle commands, not instructions to resubmit an
already claimed allocation. Sources remain frozen while the main run executes.

### v5 isolated execution after a prelaunch source-drift stop

The v4 launch gate caught a concurrent edit to the unrelated
`size_duration_ablations.py` after preparation. Its archive still matches its
recorded source hashes, but its broad live-source guard correctly refused to
launch. No v4 job was submitted; the other workstream's edit was preserved.
Its prelaunch stop is recorded under `execution/prelaunch_stop.json`.

The active root is now `result_analysis/stage1_atlas_comparison_v5_native/`.
v5 changes **execution isolation only**: source bytes are read once into a
private runtime, and that identical snapshot is archived and hashed. Parent
package initializers are included, and execution/audit/evaluation must use
the generated `run.sh`, which imports the isolated fitting package. Validation
checks those frozen files; modifying a frozen file still fails closed, while
unrelated live-workspace edits cannot alter the executing equation code.
The 53 variants, 63 inherited pilot fits, 450 packets, starts, bounds,
numerical tolerances, 48-core-hour main ceiling, and total accounting are
unchanged. All 66 focused equation/lineage/snapshot tests pass.

```bash
python -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_comparison prepare --profile configs/stage1_fit/slurm_cpu_otus_atlas_comparison_v5_native.json
bash result_analysis/stage1_atlas_comparison_v5_native/run.sh pilot-gate
# Only after launch_allowed=true:
sbatch --parsable result_analysis/stage1_atlas_comparison_v5_native/main.sbatch
# After completion, using the same frozen code:
bash result_analysis/stage1_atlas_comparison_v5_native/run.sh audit
bash result_analysis/stage1_atlas_comparison_v5_native/run.sh evaluate
```

Launch receipt: Slurm **2876568**, 12 CPUs on `cn0941`, no GPU allocation;
main ceiling four hours. The gate passes at **41.645653 CPU-core-hours** with
63/63 certified inherited pilot cases. All **317** curated Stage 1 tests pass.
The sealed plan is
`0ca732c9f0c4db7b656a1090b8ffedbdcfda040bc0a8891ff814e432b6112dee`;
the gate is
`c062182d841a16a23b62ac4fab40cc820e45d4d6cb4fcd44de98ddcdf0296282`.
Runtime identity and resource allocation are retained in `execution/main.json`
and `logs/main-2876568.out`. No heldout scores are used during monitoring.

### v6 numerical-check correction; v5 stopped cleanly

Training-only inspection of v5 identified two numerical-check defects:

1. The KKT multiplier problem used bounded TRF least squares. Its absolute
   stopping rule can leave artificial multipliers/residuals near 9.54e-8 even
   when the true constrained residual is below 3e-10. Solving the **same**
   nonnegative multiplier problem with active-set BVLS removes that floor.
   For example, unchanged independent ATLAS vectors in v5 tasks 14845,
   16700, and 13363 change from spurious KKT residuals near 9.54e-8 to
   3.69e-11, 7.85e-11, and 2.63e-10 respectively. Neither coefficients nor
   predictions were changed for this diagnostic; 1e-8 remains the threshold.
2. In He fits with small family shares, passing the conditioned inner 1e-11
   test could still leave physical amplitude gradients above 1e-8. The inner
   solve now also requires the original physical 1e-8 tolerance. The final
   full-vector KKT, objective agreement, and prediction agreement checks are
   unchanged; this adds accuracy rather than loosening acceptance.

Because the inaccurate checker also triggers extra fitting starts, v5 was
gracefully stopped via USR1 instead of consuming its full allocation on false
failures. Slurm 2876568 completed with exit 0:0 after 1119 seconds on 12 CPUs:
**3.730 allocated core-hours**. Its 5,173 complete receipts (including 63
inherited pilots) and original audit remain intact. No new heldout scores had
been computed at the stop or when the v6 numerical changes were frozen.
The driver's `stopped_at_budget=true` also covers signal stops;
this was a numerical-defect stop, not exhaustion of the four-hour wall limit.

Total cluster accounting before v6 is **4.351667 core-hours**. The isolated v6
profile is `configs/stage1_fit/slurm_cpu_otus_atlas_comparison_v6_native.json`.
It retains all 53 variants and 450 packets, verifies byte-identical data and
equation code against v5, and reruns fitting with the corrected checks. Pilot
selection adds loss-blind K-support representatives on the widest full/other
settings and minimum-training-family-share He targets to the original 63
cases. The pilot ceiling is 3 CPUs for 20 minutes; the main ceiling is now
12 CPUs for 220 minutes (**44 core-hours**), leaving local-check headroom
inside the same 50-core-hour total cap. Main launch still requires its fresh
conservative forecast gate to pass. The old source archives remain unchanged.

```bash
python -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_comparison prepare --profile configs/stage1_fit/slurm_cpu_otus_atlas_comparison_v6_native.json
sbatch --parsable result_analysis/stage1_atlas_comparison_v6_native/pilot.sbatch
bash result_analysis/stage1_atlas_comparison_v6_native/run.sh pilot-gate
# Only after launch_allowed=true:
sbatch --parsable result_analysis/stage1_atlas_comparison_v6_native/main.sbatch
bash result_analysis/stage1_atlas_comparison_v6_native/run.sh audit
bash result_analysis/stage1_atlas_comparison_v6_native/run.sh evaluate
```

### v6 pilot outcome and budget stop (2026-09-06)

The expanded pilot completed on Slurm **2876955** with exit 0:0: 146/146
receipts, **139 numerically certified and seven unresolved**, no worker errors.
It used 245 seconds on three CPUs, or **0.204167 allocated core-hours**.
The unresolved task IDs are 16, 28, 10616, 10628, 15109, 21216, and 21228;
they remain explicit failures of numerical certification, not baseline losses.

The unchanged conservative cost formula, now applied to the broader
covariate-selected pilot, forecasts **212.999236 CPU-core-hours** for the
53-variant full panel. The earlier 41.645653 estimate was too optimistic:
the three legacy pilot languages did not adequately cover difficult
low-K-support targets. The new forecast exceeds the bound **44-core-hour
main allocation**, so `launch_allowed=false` and **no v6 main job was
submitted**. More budget alone does not guarantee all targets will certify.

Total actual allocated cluster cost across v1/v2/v3/v5/v6 is now
**4.555833 core-hours** (plus local preparation/tests/audit, not included in
Slurm accounting). Both submitted jobs are terminal; no GPUs were used.
A proposed increase to a **250-core-hour total cap** requires a new explicit
user decision and a separately sealed budget amendment. The original
50-core-hour cap and all existing frozen plans remain unchanged.

The v6 plan seal is
`53daed5daf27a465cb9f97ea4d342d890022f5f5dfd9186ade2856fd1c15b6ee`;
the failed launch gate is
`96bcecd5c55cedba91a25b4a66e1552240255e9671169981205b7c9d2bfacdb8`.
See `execution/slurm_accounting.json`, `pilot_gate.json`, `audit.json`, and
`reports/report.json` inside the v6 root. Its pilot-only evaluation explicitly
leaves all 53 full-population variants unresolved. The corrected numerical
checks passed 68 focused tests and the full 326-test curated Stage 1 suite.

### Audited partial comparison retained from v5

After freezing and completing the corrected v6 pilot, the original frozen v5
audit/evaluator scored **only** its four fully certified new controls. Each
passed all 450 target/fold fits, independent training-objective/prediction
agreement, and full physical-coordinate stationarity checks. The diagnosed
v5 checker defect was conservative (false failures), not a reason to discard
these passing controls. No incomplete language population was scored.

RMSE is in the same adjusted-loss units and frozen holdouts as M6-ND; lower
is better. The mean is the equal-weight mean of the three fold RMSEs.

| Law | Largest model | E32 | K200 common | Mean RMSE |
|---|---:|---:|---:|---:|
| Chinchilla-total-local | 0.106302 | 0.131267 | 0.227414 | 0.154994 |
| Chinchilla-target-local | 0.071467 | 0.113263 | 0.101714 | 0.095481 |
| JointMoE-JH-local | 0.089428 | 0.086681 | 0.209573 | 0.128561 |
| ATLAS-capacity-local (not full ATLAS) | 0.071303 | 0.113214 | 0.519117 | 0.234545 |
| Historical harmonized JointMoE J0 | 0.050989 | 0.039888 | 0.060004 | 0.050294 |
| M6 | 0.057949 | 0.037903 | 0.053042 | 0.049631 |
| M6-ND | 0.035157 | 0.030221 | 0.043550 | 0.036309 |

M6-ND is better on all three holdouts than these completed controls and the
stronger historical J0 comparator. New controls have independent per-language
coefficients; historical J0 shares nonlinear shapes, uses raw log(E) and target
tokens, whereas JH-local uses the published fixed expert transformation and
total tokens. These are disclosed study adaptations, not reproductions of
published scores on the original authors' datasets.

**Full adaptive ATLAS and the He comparator remain unresolved.** The v5
report has 49 unresolved required variants and cannot support an all-baseline
claim. The twelve constructed MoE--ATLAS variants remain deferred, not
defeated. Existing late largest-model E32/K12 and E32/K50 regressions of M6-ND
also remain. All comparisons are development evidence on previously inspected
holdouts, not new independent confirmation or proof of a universal best law.

The authoritative partial result is
`result_analysis/stage1_atlas_comparison_v5_native/reports/report.json`, seal
`1249caa266e0e341439b7aa1a204735342833ab02254d19bb3b53f0edeb0a71e`.
Its adjacent `summary.md`, `model_status.csv`, `prediction_sensitivity.csv`,
and `manuscript_comparison.tex` retain the complete table, coverage, and
coefficient-set sensitivities. The manuscript headline has not been upgraded
on the strength of this incomplete comparison.

## v7 authorized budget amendment and resumed main run (2026-09-06)

The user explicitly approved the proposed **250 CPU-core-hour total cap**.
The new isolated campaign is
`result_analysis/stage1_atlas_comparison_v7_native/`, configured by
`configs/stage1_fit/slurm_cpu_otus_atlas_comparison_v7_native.json`.
Only budget/orchestration changes: all 53 equations, numerical settings,
450 packets, observations, and historical predictions match corrected v6.
Non-orchestration source files are copied from the prior private runtime,
not a potentially changing live checkout, and verified byte-for-byte.

All **146** v6 pilot receipts are inherited with original hashes and status,
including the **seven unresolved** cases. No pilot is rerun; no failed target
is filtered out or recertified by inheritance. The gate passes at
**212.999236 projected core-hours**. The allocation budget is:

- Prior completed Slurm allocations: **4.555833 core-hours**.
- Main: at most **12 CPUs x 20 hours = 240 core-hours**.
- Dependent final audit/report: at most **1 CPU x 2 hours = 2 core-hours**.
- Remaining headroom inside 250: **3.444167 core-hours**, including at least
  one core-hour reserved for local checks.

Main Slurm **2877223** started on `cn0941` at cluster-local
`2026-09-06T10:14:06`, with 12 CPUs and **no GPUs**. Final audit/report job
**2877224** is queued with dependency `afterany:2877223`; it cannot overlap
the main allocation. It audits complete receipts and scores only variants
with all 450 targets certified, retaining missing/failed variants as unresolved
even if the main job reaches its time limit. These are Slurm equation-fitting
jobs, not conference submissions. No paper headline is upgraded before the
comparison audit.

The plan seal is
`33b30d8a16ac00473ab8848276765d415acc10e9f694c245e191d8c62ad726d2`;
the passing gate is
`39f32c8cf70345fddc09a8a2de6900be76ca5c115d0da31029982cd4407ade01`.
Submission commands, dependency, and authorization are retained in
`execution/submission.json`; runtime identity is in `execution/main.json`.
All **29** comparison contract tests and **330** curated Stage 1 tests pass,
including budget accounting, failed-receipt inheritance, scientific-protocol
parity, and private-source isolation.

After both jobs terminate, inspect `execution/finalize_completion.json` and
`reports/summary.md`, then record actual Slurm accounting. Do not resubmit
either already-claimed phase. More compute does not itself guarantee full
numerical certification or superiority over ATLAS.

## v8 user-requested high parallelism (2026-09-06)

The user explicitly requested much higher cluster parallelism. The old
pending finalizer **2877224** was cancelled before it ran (zero CPU cost),
then main **2877223** was stopped gracefully with USR1. It terminated with
exit 0:0 after 1522 seconds on 12 CPUs, using **5.073333 core-hours**. The
driver's `stopped_at_budget=true` denotes its shared signal/time stop path;
this stop was a user-requested rescheduling, not budget exhaustion.

The frozen v7 training-only audit retained **5,367 complete fits**, including
**162 unresolved numerical certifications**, and identified **18,483 missing
fits**. Every completed fit is inherited into v8 with its original receipt
hash and pass/fail status. The numerical code, equations, bounds, starts,
packets, holdouts, coefficient selection and report gates are unchanged.
No new heldout losses selected the rescheduling or task order.

Current root: `result_analysis/stage1_atlas_comparison_v8_parallel/`.
Profile: `configs/stage1_fit/slurm_cpu_otus_atlas_comparison_v8_parallel.json`.
The new array has **128 disjoint shards x 8 CPUs**, with **13 minutes per
shard**. Shards are deterministically balanced using prior per-form/count/sign
runtime means; they contain 139--150 unfinished fits each. Each task has one
writer, and no inherited fit is recomputed. Workers validate the frozen code
and their own packet bytes; preparation and final audit validate the full
inherited input graph without 128 redundant startup scans of old receipts.

Budget ceiling: **9.629167 prior + 221.866667 array + 2 final audit =
233.495833 allocated core-hours**, leaving 16.504167 inside the authorized
250 for local checks or separately justified follow-up. Increased concurrency
is explicitly authorized by the user's new request; the total cap is unchanged.
The conservative pilot forecast remains 212.999236 core-hours and passes.

Array **2877426** started all **128** jobs on **23 nodes** at cluster-local
`2026-09-06T10:45:02`, allocating **1,024 CPUs and no GPUs**. The maximum
array end time is 10:58:02 if all elements reach their limits. Finalizer
**2877554** has `afterany:2877426`, so it waits for the whole array, not a
single element. The final report still requires every target to certify
before scoring a variant; a missing/failed shard cannot create a baseline win.

The sealed plan is
`ea0faaaa5cedf4639d63d2ba63c1a55557df963bee8a663a38a7bf2b2447c83d`;
the passing gate is
`ffea14e20d3c0957fe2ca4e5f60d0b099edbd049a4c9bdbc24d6f724ccb7db71`.
All **332** curated Stage 1 tests pass, including complete/disjoint shard
coverage, preservation of failed fits, exact array dimensions, aggregate
resource accounting, and the existing scientific/numerical contracts.
Submission provenance is in `execution/submission.json`; each array element
has a distinct `execution/main_NNN.json` and completion receipt.

### v8 outcome: fitting in six minutes, audit complete

All 128 array elements completed with exit **0:0**, no worker crashes, no
budget stops, and **18,483 new receipts**. Combined with inherited evidence,
all **23,850 required fits** are present. The array ran from **10:45:02 to
10:51:00** cluster-local time (**5 minutes 58 seconds**). Final audit/report
job 2877554 completed with exit 0:0 at **10:55:48**, making end-to-end array
execution plus audit/report **10 minutes 46 seconds** after scheduling.

Actual costs: array **73.282222**, final audit **0.079722**, and all preceding
allocations **9.629167** core-hours: **82.991111 allocated core-hours** for
the full workstream, plus small local preparation/test costs. The entire
workstream remains below the 250-core-hour cap. Per-job accounting, with no
double counting of batch/extern rows, is retained in
`execution/slurm_accounting.json`. No jobs from this execution remain active.

The final numerical audit certifies **20,638/23,850 target/fold fits** and
leaves **3,212 unresolved**, with zero missing receipts. At whole-variant
level, **21/53** are fully certified: four controls, eleven full adaptive
ATLAS variants with nonnegative transfer weights, and six nonnegative
target-plus-remainder/total-N ablations. The **32 unresolved** variants are
all 24 signed variants, six nonnegative remainder/active-N variants, He, and
one full/nonnegative/active-N variant (tau cap 10000, lambda cap 10).

M6-ND has lower RMSE on each holdout than every fully certified comparator.
For example (lower is better; the full report retains every certified row):

| Law / disclosed setting | Largest model | E32 | K200 common | Mean RMSE |
|---|---:|---:|---:|---:|
| Full ATLAS, nonnegative, active N, tau<=100, lambda<=10 | 0.070877 | 0.112839 | 0.101601 | 0.095105 |
| Full ATLAS, nonnegative, total N, tau<=100, lambda<=10 | 0.072567 | 0.091417 | 0.080572 | 0.081519 |
| Historical harmonized JointMoE J0 | 0.050989 | 0.039888 | 0.060004 | 0.050294 |
| M6-ND | 0.035157 | 0.030221 | 0.043550 | 0.036309 |

The best mean among certified full-ATLAS settings is 0.081515 at total N,
nonnegative tau<=10000, lambda<=10. This is a descriptive panel ranking, not
heldout tuning of coefficients or an independent model-selection result.
The paired descriptive aggregate intervals favor M6-ND, with no reversal
among the tested retained near-optimal coefficient sets. Signed variants
remain numerically unresolved, **not defeated**; no all-baseline superiority
claim is allowed. Existing late E32/K12 and K50 limitations remain unchanged.

Do not mix the old v5 capacity-only K200 score (0.519117) with the current
corrected-fitter score (0.631129). Its K200 extrapolation is poorly identified:
retained near-optimal coefficient sets span oracle RMSE approximately
0.099995--2.159524. These are sensitivity bounds, not deployable selectors or
confidence intervals; this control is not the full adaptive ATLAS law.

Authoritative output: `result_analysis/stage1_atlas_comparison_v8_parallel/reports/summary.md`.
The sealed report is `reports/report.json`, hash
`c16de32eb0c5b0932469029a445351cc0338aebc6449469b2b7327c7757ba4bd`;
its audit is
`73a90c51cc187dbd8c1c7c65a395286b875a25bc2e0bfb5be7d6e02da50a4c86`.
All report output hashes verified after the job ended. Further numerical
recovery would require a separately recorded training-only amendment, not
overwriting these receipts or treating failed certifications as baseline losses.

## Training-only numerical recovery (2026-09-06, v9)

User authorization: investigate and resolve fitting problems within the existing
250 cumulative allocated CPU-core-hour / 1,024 concurrent CPU limits. No model
equation, data, split, final physical-coordinate KKT threshold (1e-8), objective
agreement threshold (1e-6 relative), or training-prediction agreement threshold
(1e-4) changes. Historical v8 results remain immutable.

Inspection of all 3,212 unresolved receipts found 2,584 unsuccessful or
nonstationary independent audits, 604 stationary fits with disagreeing training
objectives, and 24 cases without a certified selected fit. Near-bound reflective
steps can perturb otherwise converged fits, particularly He coefficients around
1e-6. Signed transfer introduces cancellation, correlated coefficients, and
different local minima; some rejected fits already contained a lower-loss
solution that needed further physical-coordinate refinement.

Four sealed 8-CPU diagnostic pilots (`stage1_atlas_recovery_lab_v1` through `v4`)
tested alternative joint-coordinate solvers, projected Newton correction, and
physical-gradient root correction. Their total allocated cost was 264 CPU
seconds (0.073333 core-hours). The ten-case fourth pilot recovered every
diagnostic case using compatible, same-target training-only warm starts. The
full recovery adds an explicit requirement that one agreeing method is a
joint-coordinate optimizer; two derivative corrections alone cannot certify.

The v9 amendment preserves all 20,638 previously certified fits and retries all
3,212 failures, without removing difficult targets from the scoring population.
Seeds from compatible cap/sign settings are accepted only within the target
equation's original bounds and positive-exposure domain. A certified point
cannot be accepted if its training objective is worse than the lowest feasible
point encountered beyond the existing 1e-6 relative tolerance. This prevents
choosing an easier but inferior local minimum just to pass an audit. Agreement
between numerical methods is not proof of a global optimum or an independent
scientific confirmation.

Configuration: `configs/stage1_fit/slurm_cpu_otus_atlas_comparison_v9_recovery.json`.
Runtime implementation: `atlas_comparison_workflow/recovery_campaign.py` and
`recovery_numerics.py`. Preparation freezes all source bytes, parent receipts,
training packets and compatible seed sets before fitting. The pilot spans
equation/fold/failure classes. The gated main run uses 128 disjoint 8-CPU shards,
each limited to eight minutes, followed by the unchanged full-population
evaluation and a strengthened recovery-pair audit. Results will be recorded
below once all jobs and the final audit are complete.

The v9 pilot certified **142/142** cases (job 2877863, 64 seconds, 512 allocated
CPU seconds), forecasting 15.4153 core-hours including its safety factor. The
main array (2877885, 128 x 8 CPUs) completed every remaining case with exit 0:0
between 11:35:04 and 11:35:54, a **50-second** execution span after scheduling.
Its allocated cost was 26,000 CPU seconds (7.222222 core-hours). The one-CPU
finalizer 2878013 completed at 11:44:00 after 486 seconds. Including the pilot
and finalizer, v9 cost **7.499444 allocated core-hours**.

The v9 audit certified **23,711/23,850** fits: **3,073 of the original 3,212
failures recovered**, 139 still unresolved, no missing receipts or worker
errors. All five controls, all twelve nonnegative full-ATLAS variants, and all
24 target-plus-remainder variants now certify: **41/53 comparators**. Only the
twelve full-ATLAS signed variants remain unresolved. M6-ND is lower-RMSE on all
three folds than every fully certified comparator. This still does not permit
an all-baseline claim.

The newly certified signed remainder fits expose a separate modeling issue:
some K200 predictions are very unstable even when numerical checks pass (for
example, the active-N/tau<=100/lambda<=10 signed remainder RMSE is 330.3316 on
K200). He-family K200 RMSE is 1.5430. These are conditional extrapolation
failures of the disclosed adaptations, not optimizer failures, and must not
be used to imply that the original literature models fail on their own data.
Retain the complete coefficient-set sensitivity tables, not just a large
headline gap. The v9 report hash is
`1fe8361eb47e27f990164311ddc9d81c4bebc104e3a89731bbd5274c5ab28cf5`;
all eight bound report outputs verified after completion.

A fifth diagnostic pilot (2878048, 8 CPUs, 28 seconds, 0.062222 core-hours)
then tested an analytic full-ATLAS Huber Hessian against all 139 remaining
cases. The Hessian was checked against finite differences of the unchanged
original analytic gradient at zero, small and positive repetition rates. It
recovered 71 cases in the pilot, without changing the objective, gradient,
equation or final numerical thresholds. This motivates the separately sealed
v10 consolidation: merge **all** pilot attempts, not only successful ones,
recompute feasibility and the minimum encountered training objective, and
repeat the full-population audit and reporting. No additional fitting occurs
during consolidation. The current science suite passes **339 tests**.

The frozen v10 plan is
`31be24566ee6c0c00e8c9e5f3d538d11b4ff566cdc34ef34e1c02664afaf7177`
under `result_analysis/stage1_atlas_comparison_v10_consolidated/`. Consolidation
accepted **70**, not 71, additional cases: task 19739 fails the stricter
minimum-encountered-training-loss guard after all new attempts are considered.
Thus 69 target/fold/variant fits remain unresolved before the final audit.
The one-CPU finalizer is job 2878172. Prior allocated cost including all five
diagnostic pilots and the completed v9 comparison is **90.626111 core-hours**;
the finalizer's two-hour maximum and one-hour local reserve keep the cumulative
bound at **93.626111**, below the authorized 250.

The remaining cases span only **20 language/fold contexts**, repeated across
eleven signed full-ATLAS settings: 28 largest-model, 34 E32, and seven K200
fits. Sixty-six retain a better but uncertified training point; three lack an
agreeing independent optimizer at the selected loss. At the lowest encountered
points, the coordinate-scaled prediction Jacobian has effective
rank 5--9 out of ten at the existing 1e-7 relative cutoff; 31 cases have lambda
below 1e-10. This is evidence of weakly constrained/correlated directions, not
proof of exact mathematical non-identifiability. The remaining work, if pursued,
should target stable coordinates/high-precision evaluation on these contexts,
not lower the numerical standard or tune using heldout scores.

The completed v10 numerical audit independently confirms **23,781 certified**
fits, **69 unresolved**, and **zero missing** results, recovering **3,143/3,212
(97.85%)** original failures. Its hash is
`0a9e436918333886aee0a508144a6b2e33c7065ee68f52a2861409f1704ce680`.

### Completed recovery outcome

Finalizer 2878172 completed with exit **0:0** at **12:00:43** (542 seconds,
one CPU). All recovery jobs are terminal. Cumulative allocated cost is
**90.776667 core-hours**, of which **7.785556** is new recovery work after v8;
small local preparation/test costs are separate. All eight final report output
hashes verified. The authoritative report is now
`result_analysis/stage1_atlas_comparison_v10_consolidated/reports/report.json`,
hash `8c19ddd295726636b6cadce1c0237d4f5a8d1b1aa7e9500c772c25ccefc65b2b`.
Human-readable output: `reports/summary.md`; validation and actual CPU accounting
are in `execution/post_completion_validation.json` and `execution/slurm_accounting.json`.

**42/53 comparator settings now fully certify**, up from 21 in v8: the five
controls, twelve nonnegative full-ATLAS variants, 24 remainder variants, and
full-ATLAS signed/active-N/tau<=10000/lambda<=100. Eleven signed full-ATLAS
variants remain unresolved, not defeated. M6-ND has lower RMSE on all three
folds than every fully certified comparator, with no reversal in the retained
whole-target near-optimal coefficient-set oracle sensitivities. The historical
M6-ND late largest-model E32/K12 and K50 regressions remain unchanged.

| Disclosed comparator | Largest model | E32 | K200 common |
|---|---:|---:|---:|
| Full ATLAS, nonnegative, active N, tau<=100, lambda<=10 | 0.070877 | 0.112839 | 0.101601 |
| Full ATLAS, nonnegative, total N, tau<=100, lambda<=10 | 0.072567 | 0.091417 | 0.080572 |
| Full ATLAS, signed, active N, tau<=10000, lambda<=100 | 0.070927 | 0.113314 | 26855.179789 |
| Historical harmonized JointMoE J0 | 0.050989 | 0.039888 | 0.060004 |
| M6-ND | 0.035157 | 0.030221 | 0.043550 |

The enormous signed-full K200 score is a **pathological extrapolation**, not
evidence of a general advantage over the original ATLAS study. Independent
reconstruction reproduced all three signed-full RMSEs. A direct scalar check
also reproduced the extreme `ckb_Arab` prediction: signed cancellation reduces
effective exposure to roughly 0.00127 tokens (minimum D_eff/D_target about
7.95e-10), leading to adjusted predicted loss about 305791 while the observed
adjusted loss is -2.5214. This satisfies the declared positive-domain constraint
but is not a useful extrapolation. Numerical certification does not establish
coefficient identifiability, realistic heldout behavior, or global optimality.
Keep the sensible nonnegative full-ATLAS comparisons and all sensitivities
visible; do not foreground this numerical-scale blow-up as the paper's main
contribution. No all-baseline or independent-confirmation claim is justified
while the eleven required signed settings remain unresolved.

## Bounded precision/coordinate follow-up (2026-09-06)

The user approved a representative higher-precision pilot, with a full rerun
only if the pilot helped. Six tasks were chosen using training-only failure
properties: 1247 (unfinished total-N minimum at lower bounds), 3152 (gradient
sensitivity), 16348 (independent-solver disagreement), 18826 (upper repetition
bound), 22548 (active effective-exposure constraint), and 23771 (large residual
KKT error near a domain boundary). These span both parameter mappings and all
three folds. No new holdout responses were used.

`precision_numerics.py` implements extended-precision evaluation, an independent
scalar mpmath equation/gradient check at 60 and 90 decimal digits, and
invertible SVD-based coordinate conditioning for Newton/SQP recovery. Binary64
input values are lifted exactly, not reconstructed from shorter decimal
strings. All original equations, bounds and acceptance thresholds remain
unchanged; the original float64 physical-coordinate audit remains required,
with the higher-precision gradient check added rather than substituted. This
is **mixed-precision recovery**, not an end-to-end arbitrary-precision optimizer.
The normal-equation/eigensystem and SciPy optimizer steps still use binary64,
and candidate coordinates are exported in the original binary64 format.

Profile: `configs/stage1_fit/slurm_cpu_otus_atlas_recovery_lab_v6.json`.
Frozen plan: `result_analysis/stage1_atlas_recovery_lab_v6/plan.json`, hash
`9632a15f16520053b715c415a448afde67122c3249800b7d9540911c328dfd7c`.
Job 2878618 completed **0:0**, running 12:56:28--12:56:39 on six CPUs,
costing **66 allocated CPU seconds (0.018333 core-hours)**. Cumulative allocated
workstream cost is **90.795 core-hours**, excluding small local preparation and
test costs. The sealed completion is
`f0504b39e50890e787ec5cdf9543ddc87147a6604a5433d1d876f0281a74ed89`.
Frozen sources, parent/packet/receipt bindings, and all six results verified.

**Outcome: 0/6 newly certified cases from 39 fitting attempts; zero worker
errors. No full 69-case rerun was launched.** The 60- and 90-digit reference
gradients agreed to the precision stored in the diagnostic receipts. They
showed both genuinely unfinished optimization and significant gradient
sensitivity to rounding:

| Pilot case | Original KKT | 90-digit-gradient KKT | Interpretation |
|---|---:|---:|---|
| gla, largest, task 3152 | 5.64e-7 | 2.50e-5 | Original arithmetic understated the residual gradient |
| lim, E32, task 16348 | 6.15e-9 | 2.71e-8 | A candidate that passed the original gradient-only check fails the more precise one; the complete original fit was already uncertified |
| san, E32, task 18826 | 1.05e-8 | 1.24e-6 | Rounding materially affects the convergence diagnostic |
| yor, K200, task 23771 | 2.70e-2 | 2.70e-2 | Genuine unfinished optimization, not merely rounding |

Training predictions at these fixed pilot coordinates differed by at most
3.63e-11 between original and arbitrary-precision evaluation. Small changes
in predictions can nevertheless cause much larger changes in gradients along
ill-conditioned directions. This pilot does not establish that all 42
previously certified comparator settings pass an arbitrary-precision audit;
only the six already-unresolved cases were examined here.

Tasks 1247 and 22548 reached new lower feasible training objectives
(0.0034390365227710967 and 0.0028081781796943307), but neither certified. Any
future recovery must inherit **all 39 attempts**, including these lower-loss
points, rather than reverting to an easier older minimum. See `decision.json`
and `slurm_accounting.json` in the pilot root for the stop decision and cost.

The authoritative scored comparison therefore remains **v10 unchanged**:
42 certified settings, eleven unresolved signed full-ATLAS settings, and 69
unresolved target/fold/variant fits. The pilot is a negative recovery result,
not proof that the remaining settings are impossible to fit or are defeated.
Further work would require a separately designed end-to-end precision and
constrained-optimization pass, not simply more starts of this mixed-precision
method. Do not loosen the checks, drop difficult languages, or change the law
silently. Paper writing can proceed with the completed comparisons and this
explicit coverage limitation.

Suggested paper wording: “We report only comparator settings with complete
numerical certification over all required language/fold fits. Eleven signed
full-ATLAS settings remain unresolved despite additional training-only
numerical recovery and are not counted as baseline losses. Claims of lower
heldout error are restricted to the fully certified settings on our previously
inspected development splits; they do not establish universal superiority or
independent confirmation.”

Post-completion validation: **345 Stage 1 science tests passed** (30.887 seconds),
and `git diff --check` passed. The tested precision module matches the frozen
worker source; the parent report and its eight bound outputs remain unchanged.
Environment versions, source hashes, and the distinction between updated local
tests and the inherited archived test file are recorded in
`result_analysis/stage1_atlas_recovery_lab_v6/post_completion_validation.json`.
