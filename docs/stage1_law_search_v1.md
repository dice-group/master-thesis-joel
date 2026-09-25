# Stage 1 finite-inventory law search

Implementation of the approved bounded search, dated 2026-09-13. This extends
the [prepared repetition controls](stage1_local_law_search.md), without changing
that package, upstream inputs, the paper, or training-engine code.

## Current status and evidence handoff — 2026-09-15

This section supersedes the historical launch snapshots below. It was checked
against the saved reports, predictions and accounting receipts on 2026-09-15;
it is not a fresh scheduler audit. This update changes documentation only:
no refits, significance campaign, GPU launches, paper edits or commits.

### Outcome and selection boundary

The initial five-form campaign has produced its final report. Its strict
status is **incomplete**, not an all-baseline success. The frozen inner selector
chose **RN-no-composition, tau=0 (14 shared coordinates)**. This selected law
wins the largest-size and E32 primary holdouts, but loses K200/common-50.

**Full RN (17 shared coordinates)** is the predeclared internal control with
the strongest seven-case win pattern against the available scoreable baseline
panel. It is not the inner-selected law and is not uniformly better than the
selected law on individual metrics. Its external advantage must not be used
to retrospectively rewrite selection. Outer holdouts and L26 were already
observed before this development work: these are exploratory comparisons,
not prospective confirmation or proof against overfitting.

| Evaluation | Full RN RMSE | Inner-selected RMSE | Best complete baseline RMSE |
|---|---:|---:|---:|
| Grid: largest N_act | 0.032071 | 0.032123 | 0.035118 (J0-ND) |
| Grid: E32 | 0.029063 | 0.029279 | 0.030221 (M6-ND) |
| Grid: K200/common-50 | 0.043144 | 0.044596 | 0.043550 (M6-ND) |
| L26: largest-N_act-fold fit, 200 languages | 0.206459 | 0.202370 | 0.239993 |
| L26: E32-fold fit, 200 languages | 0.237598 | 0.234867 | 0.240325 |
| L26: K200-fold fit, 50 languages | 0.082149 | 0.077960 | 0.095855 |
| L26: all-grid fit, 200 languages | 0.191401 | 0.190561 | 0.233478 |

Source: `report/metrics.csv` and `report/report.json` under the campaign root
listed below. Grid scores are configuration-balanced; endpoint scores are
equal-language. The 50-language endpoint score is not directly comparable to
the 200-language scores. All four endpoint forecasts evaluate the same L26
run, not four independent experiments. The v2 follow-up updates only the
all-grid ATLAS coverage; it does not resolve older fold-specific failures.

### Extended ATLAS recovery: finished execution, incomplete certification

The v2 report records all 11 tasks of array **2978090** as `COMPLETED`, using
**22.8072 allocated CPU core-hours** against a 132.25-core-hour reservation
(including the report allowance). Report job: **2978091**. The increased
12-hour model limit removed the earlier wall-time bottleneck; it did not
guarantee numerical certification.

- Of 2,200 language fits in the 11 continued models, **2,157 certified**;
  **43 remain uncertified across 10 models**.
- Across the merged **49 native ATLAS-derived variants**, **37 are certified
  and endpoint-scoreable**, **2 are training-certified but endpoint-domain
  invalid**, and **10 remain numerically uncertified**.
- Full RN beats all 37 scoreable variants. Best is
  `ATLAS-full-active-positive-T10000-L100`, RMSE **0.2334778274**, versus
  RN **0.1914006311**: **18.02% lower RMSE**.
- `all_atlas_win` remains **false**. Invalid or uncertified models are not
  defeated baselines. The 49-model follow-up is not the original 55-comparator
  panel, and excludes experimental ATLAS-MoE extensions.
- The two domain-invalid variants are
  `ATLAS-full-active-signed-T10000-L10` and
  `ATLAS-full-active-signed-T10000-L100`.

Some carried-forward group errors still mention the v1 wall-time cap. Those
strings are historical; consult the v2 attempts, certification flags and
completed accounting. Remaining numerical failures involve the unchanged
independent-audit/objective-agreement gates; optimizer termination alone is
not certification. More CPU time is not a demonstrated remedy.

### L26 error interpretation

For full RN's all-grid forecast, MAE is **0.128439**, signed mean error
(`prediction - observation`) is **-0.072907**, maximum absolute error is
**0.734702**, and centered RMSE is **0.176971** nats. Thus this is not merely
a common offset. Relative improvement over ATLAS does not make the remaining
absolute error small.

L26 has about 1.95 times the grid's maximum active size and 2.15 times its
maximum total tokens; E32 and K200 themselves occur in the full training grid.
Joining v2 RN predictions to `scoring/endpoint.parquet` by language gives:

| Endpoint repetition R = D_t / U_t | Languages | RN RMSE | Share of RN squared error |
|---|---:|---:|---:|
| R <= 4 | 63 | 0.113626 | 11.10% |
| R > 4 | 137 | 0.218045 | 88.90% |

Reproduction: filter v2 predictions to `model == RN`, join endpoint `D_t,U_t`
one-to-one on `language`, set `err = prediction - adjusted_loss`, and aggregate
`sqrt(mean(err**2))` and `sum(err**2)` within the two repetition groups.
Centered RMSE is `sqrt(rmse**2 - bias**2)`.

The upstream diagnosis also finds 79 languages worse at L26 than at the smaller
E32/K200 32B endpoint, all with R > 4. That document's older M6-ND/ATLAS forecast
statistics must not be relabeled as RN results. Together these observations
motivate a size-duration-data-reuse interaction hypothesis, not a causal
conclusion: size, duration, LR and training topology changed together.
The current two-language same-checkpoint PP1/PP4 parity report passes exactly;
it checks measurement consistency, not all languages or training equivalence.

### Evidence map and source authority

Workspace root:
`/scratch/hpc-prf-merlin/joel/megatron_bridge/simpler_law/master-thesis-joel`.
Campaign root (all relative artifact paths in this section are beneath it):
`outputs/law_search/law_search_v1/`.

| Artifact | Purpose / authority |
|---|---|
| [plan.json](../outputs/law_search/law_search_v1/plan.json), [selection.json](../outputs/law_search/law_search_v1/selection.json) | Frozen task/protocol bindings and actual inner selection |
| [baseline_replay.json](../outputs/law_search/law_search_v1/baseline_replay.json) | Independent historical prediction replay |
| [report/report.json](../outputs/law_search/law_search_v1/report/report.json) | Original selected-law gates, stability and uncertainty; retains original unresolved entries |
| [report/metrics.csv](../outputs/law_search/law_search_v1/report/metrics.csv), [report/predictions.parquet](../outputs/law_search/law_search_v1/report/predictions.parquet) | Full RN (`role=control`), selected law (`role=candidate`) and baseline results; keep roles separate |
| [results/control-RN-all_grid.json](../outputs/law_search/law_search_v1/results/control-RN-all_grid.json) | Full RN fitted parameters and numerical diagnostics |
| [atlas_followup_v2/report.json](../outputs/law_search/law_search_v1/atlas_followup_v2/report.json) | Latest merged all-grid ATLAS coverage, RN comparison, input hashes and worker accounting; supersedes v1 for this scope only |
| [atlas_followup_v2/metrics.csv](../outputs/law_search/law_search_v1/atlas_followup_v2/metrics.csv), [atlas_followup_v2/predictions.parquet](../outputs/law_search/law_search_v1/atlas_followup_v2/predictions.parquet) | Latest per-model scores and paired endpoint predictions |
| `atlas_followup_v2/{results,groups,logs,source}/` | Per-model/per-language attempts, certification failures, execution logs and frozen code |
| `atlas_followup_v2/{plan,worker_submission,report_submission}.json` | Continuation identity, resource contract and job receipts |
| `scoring/{grid,endpoint}.parquet` | Bound scoring rows, observed losses, covariates and exact inventory inputs |
| `resource_accounting.json`, `submissions/`, `driver_events/` | Original campaign execution/accounting history; v2 accounting is separate |

Runtime/path configuration: [law_search_v1.json](../configs/stage1_fit/law_search_v1.json).
Implementation: `src/multilingual_megatron/experiments/thesis/stage1_fit/law_search*.py`;
tests: `tests/test_stage1_law_search.py`, `tests/test_stage1_atlas_followup.py`.
The last recorded implementation check was **142 focused tests passed**;
this documentation update does not claim a new test-suite run.
Generated outputs are local evidence, not a guarantee of availability from a
clean clone; preserve them and their frozen source/input hashes for handoff.

Read-only upstream root:
`/scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study`.
Relevant paths beneath that root:

- `docs/stage1_l26_e32_prediction_diagnosis.md`: endpoint regression,
  repetition and training/evaluation comparability audit (older model scores).
- `outputs/pipeline_runs/stage1_l26_e32_k200_jointmoe_lr_production_v1/evaluation/parity_v2/parity_report.json`:
  completed two-language parity evidence, superseding the diagnosis's earlier
  parity-not-yet-measured snapshot.

The local September 13 upstream-results handoff was moved unchanged out of the
active paper on 2026-09-22. It is preserved at
`outputs/paper_artifacts/submodule_cleanup_20260922.jsUWcY/UPSTREAM_RESULTS_HANDOFF.md`
in this workspace (local, Git-ignored; SHA-256 in the archive's `SHA256SUMS`).
It describes the earlier M6-ND state; use `docs/stage1_best_law_handover.md` for
the later RN14 decision. Analysis reports do not automatically synchronize the
paper directory.

### Next step: uncertainty analysis proposed, not yet executed for full RN

The original report already contains paired configuration-bootstrap intervals
for the **inner-selected law**, plus endpoint cohort sensitivity. These are
not full RN's intervals and must not be reused under its name.

Before any new significance claim, freeze the comparison list and report full
RN and the selected law separately. Use paired whole-configuration resampling
for grid RMSE gaps, keeping nested languages/checkpoints together. Report
effect sizes and intervals, and specify multiplicity handling (e.g. Holm for
individual baseline/split tests) before calculating the new tests. Bootstrap
win fractions are not automatically calibrated p-values.

For L26, family/language/repetition sensitivity measures robustness within one
run, not training-seed uncertainty. Any language-resampling interval needs an
explicit population/dependence interpretation. No significance calculation
repairs post-observation model selection or proves an accurate universal law.
No new full-RN significance table or multiplicity-adjusted p-values have been
produced by this handoff. Fresh matched seeds and properly cooled short/long
L26 comparisons remain separate proposals; GPU work is not authorized.

This is the canonical progress note for this workstream; no duplicate vault
session note is needed. The documentation-only handoff above did not stage or
commit anything. Subsequent engineering/commit verification is recorded below.

### Engineering-contract alignment — 2026-09-15

The commit preparation follows `docs/engineering_contract.md`: keep this work
in the Stage 1 experiment package, retain the existing CLI/import surfaces,
document each module's owner in the package README, and keep runtime settings
in the named profile. Numerical implementation and frozen output bundles are
unchanged; no fitting/report regeneration is part of cleanup. Independent
equation replay remains separate by design, rather than sharing an evaluator
with the fitter it audits.

The maintained science suite includes the active law-search contracts. The
historical ATLAS follow-up test module remains available as an explicit opt-in
check, not a default science-suite dependency. Core pipeline, training engine,
paper/submodule state and generated outputs are excluded from this commit.

Verification for commit preparation:

- **142 focused tests passed**, including the explicitly requested historical
  ATLAS follow-up fixtures, with the bridge-train interpreter and one BLAS/OMP
  thread. The commands are in Execution and artifacts below.
- The maintained `stage1_science` manifest loads correctly and excludes the
  historical follow-up module. A full run (`python -m
  multilingual_megatron.devtools.run_test_suite stage1_science`, same environment)
  ran **401 tests**, with **7 errors, 2 failures and 2 skips**. The broad suite
  is not green in this checkout: data-dependent checks require historical
  release/production inputs or matching sealed manifests. Those unrelated
  fixtures and contracts were not changed to make the suite pass.
  Specifically: missing archived release data, B-seed launch manifest,
  JointMoE benchmark release and L26 production/tokenization artifacts, plus
  a GBS32 long-throughput report identity mismatch in the LR workflow.
- SHA-256 checks before and after alignment agree for seven key artifacts:
  `plan.json`, `selection.json`, the original report/metrics/predictions, and
  the v2 report/predictions. In particular, the original report remains
  `881438f2a893e0b9e60695008d6af214d832596ac75988b8ad53714df2dcd6dd`
  and the v2 report remains
  `27e1ef3ccc3d8fe65f75e8b056bb27fa0106dcbb875bcfaf079718eed6ed28a8`.
- Generated evidence stays at its existing local paths, not in Git. The
  versioned runbook preserves the numerical status and artifact map. This is
  not an archive of the large result bundles and does not change the upstream
  paper's gitlink.

## Success contract

Freeze one equation and one rho-penalty strength using inner validation alone.
Refit that procedure on each outer training partition and on the whole old
grid. Require configuration-balanced RMSE improvements greater than `1e-6`
nats on **each** primary holdout, plus equal-language RMSE improvements on
**each** of four L26 forecasts. An average cannot conceal a losing case.

| Required case | Training support | Test support |
|---|---|---|
| Largest active size | A/B/C configurations | D configurations |
| E32 | E1/4/16 configurations | E32 configurations |
| K200 | K1/12/50 configurations | Common 50 languages at K200 |
| L26, size-fold fit | A/B/C grid | 200 languages, L26/E32/K200 |
| L26, expert-fold fit | E1/4/16 grid | Same 200-language endpoint |
| L26, language-fold fit | K1/12/50 grid | Common 50 endpoint languages |
| L26, all-grid fit | All 64 old configurations | All 200 endpoint languages |

These are seven comparisons, not seven independent external experiments. L26
is one seed at checkpoint 269634 and 68,682,776,576 realized tokens. Its results
and the outer holdouts were already inspected before this development work.
Even seven wins would not establish prospective generalization or a universal
law. Two fresh seeds are a separately costed proposal below, not an authorized
GPU launch.

## Registered equations and selection

All five forms retain three local nuisance coefficients per language, the
existing M6 capacity expression, the size-duration factor and the original
physical floor constraints. Shared coordinates have their inherited bounds.

| Form | Nominal shared coordinates | Change from RN |
|---|---:|---|
| RN | 17 | Existing size-dependent repetition control |
| RN-no-composition | 14 | Fix both transfer weights and other-source dilution to zero |
| RN-no-gamma | 16 | Fix the K-by-size capacity interaction to zero |
| SOURCE-RN | 17 | Add separately saturated target/family/script exposures |
| SOURCE-RP | 17 | Same source-wise exposure; rate depends on configured stored size |

For each source, `S(D,U)=D` below its inventory and at zero rate. Otherwise,
`S(D,U)=U*[1+(1-exp(-lambda*(D/U-1)))/lambda]`. Inventories are exact
`(K, language)` original-document token counts before replicas. The source-wise
effective exposure is

```text
S_target + eta_family * sum(S_same_family)
         + eta_script * sum(S_same_script_outside_family)
```

The target is excluded from both donor sets. Family and script donors are
disjoint. Saturation precedes summation. The capacity-side other-source term
continues to use the original raw exposure ratios. RN instead keeps the old
multiplicative raw composition ratios. There is no endpoint correction or
fitted overtraining penalty.

`lambda=lambda_0*(size/1e8)^rho`, with `lambda_0 in [0,10]` and `rho in [-2,2]`.
SOURCE-RP uses the release's configured total-parameter count, not a claimed
runtime-exact count including every router/norm parameter. Other forms use
declared active size. The additional penalty is `0.5*Qref_M2*tau*rho^2`, with
`tau` in `{0,0.01,0.1}`. Structurally absent inputs fix their coordinates to
zero; in particular the K-size hinge is absent when training has only K<=12.

Selection uses the intersection of all primary training sets: **27
configurations, 3,402 rows, 50 languages**, including 705 repeated-target rows.
Four inner views withhold C, E16, K50, and terminal readouts respectively. The
K50 view scores the 12 languages supported by its training set. Terminal
readouts are dependent continuation evidence, not new runs.

For each inner view, recompute OLS M0, its residual-MAD Huber threshold, Huber
M2's reference objective and the M6-ND initialization on precisely that view's
training rows. No outer or all-grid coefficients initialize inner fits.

The selector requires all 60 form/tau/view fits to pass certification. It
minimizes the worst inner RMSE ratio relative to unregularized RN. Procedures
within 1% of that optimum are eligible for the simpler form only if no view
is more than 2% worse than the best-worst procedure on that view. Ties use
nominal shared count, mean normalized RMSE, then registered form/tau order.
The immutable `selection.json` is required before any selected-law outer fit.
There is no outer-score reselection and no mandatory improvement over RN itself.

## Comparison and numerical gates

The benchmark contains 42 certified published-law adaptations, the original
nine shared controls, and four new matched-pooling controls:

- Full ATLAS, active size, positive transfer, T100/L10.
- Full ATLAS, total size, positive transfer, T100/L10.
- Other-source ATLAS, active size, positive transfer, T100/L100.
- Published-input JointMoE, total exposure and its fixed expert transform.

The pooled controls share nonlinear coordinates globally and retain local
floor/A/B. All 55 comparators receive a matched all-grid forecast. Existing
primary predictions are reused with exact input/fold bindings. All 11
unresolved historical variants remain in a separate ledger. Domain-invalid
predictions retain their rows and missing scores; neither invalid nor
numerically unresolved comparators are counted as defeated.

Shared fits begin with 24 deterministic starts and escalate to 48 only for
training-basin disagreement or numerical audit failure. Native fits retain
their 16-to-64-start audit protocol. No heldout score triggers extra starts,
new bounds, a new form, or a changed penalty.

Certification requires optimizer success, physical KKT <=`1e-8`, independent
joint/projected relative objective agreement <=`1e-6` and maximum training
prediction disagreement <=`1e-4`. A lower nonstationary shared-fit attempt
blocks certification. Direct audits check physical coefficients, not only
log-space gradients. Independent NumPy equations and scoring use an absolute
`1e-10` replay gate. Failed audits remain failures.

Post-selection diagnostics include the random-13, lowest-terminal-loss-30,
terminal, and highest-compute-20% views; a no-explicit-E/K ablation; nine fixed
rho profile refits; nuisance-adjusted shared-Jacobian rank; all near-optimal
basin prediction ranges; and 20 E/K-stratified whole-trajectory bootstrap
refits. Bootstrap refits are conditional on the frozen procedure, Huber scale,
and ridge reference; they refit training minima and language coefficients.
Primary paired bootstrap uncertainty uses configurations. L26 leave-language-
out/family/script/repetition diagnostics measure cohort sensitivity, not seed
uncertainty. Reports retain per-language predictions for inspecting regressions.

Outcomes are `achieved`, `fragile`, `partial`, or `incomplete`. The strict
all-baseline gate cannot pass while a required comparator is unscoreable.
Boundary contacts and weak identification are disclosed even if scores win.

## Ownership, isolation, and budget

`law_search/protocol.py` owns the immutable choices; `law_search/data.py` owns
split-first packets and exposure assembly; `law_search/model.py` owns equations
and projected/direct numerics; `law_search/worker.py` owns bounded fits;
`law_search/reporting.py` owns selection and subsequent scoring;
`law_search/replay.py` supplies independent equations; `law_search/campaign.py` owns
preparation, submissions and accounting. The read-only historical-reproduction
sidecar has its own source-bound receipt and cannot change frozen fit code.

Workers read only their assigned training packet, calibration, selected
procedure where needed, and frozen source/runtime. They do not load or hash
outer/L26 response files. The selector opens only the inner scoring packets.
The report opens outer/L26 responses only after the selection is frozen.
This is an application-level read boundary, not an OS-level permission barrier
against arbitrary code under the same user account.

All paths and cluster settings live in `configs/stage1_fit/law_search_v1.json`
and its input profile. Preparation is create-only and rejects paths overlapping
upstream, outside this workspace, or redirected there by symlinks. Neither the
upstream checkout nor the existing thesis-submodule changes are modified.

| Phase | Registered task caps, core-hours | Authorized phase ceiling |
|---|---:|---:|
| Replay/pilot and non-inner calibration | 11 | 12 |
| Inner calibration and selection | 128 | 128 |
| Native/shared/pooled comparators | 180 | 200 |
| Final and secondary fits | 74 | 96 |
| Stability and recovery | 58 | 76 |
| Total | **451** | **512** |

The initial unused 61 hours are not automatically spent. Fitting tasks use one CPU
thread, zero GPUs and at most 32 concurrent tasks. Submission refuses nested
Slurm jobs, overlapping campaign arrays, repeated task IDs, ambiguous previous
submission intents, missing accounting, or unexpected allocated CPU counts.
Accounting charges at least each submitted wall-time cap even after early
completion, and checks observed allocated CPU-seconds before another wave.
Receipts and attempt files are immutable. Reusing unfinished budget does not
authorize an unregistered new equation or test-driven retry.

A narrowly scoped numerical-recovery amendment uses at most **10.5** of the
baseline phase's unused 20 hours: one 15-minute single-core audit per native
model, only for initially uncertified models. Its new upper bound is therefore
**461.5 core-hours**, still below 512. It changes no equation, bound, start
search, or tolerance. Some native convex solves return `9.999999999999999e-11`
at a declared `1e-10` floor bound: the original exact feasibility test rejects
that one-ULP violation despite a passing physical KKT. The recovery accepts only
violations of at most eight ULPs, places them exactly on the same bound,
recomputes the original physical objective/KKT, and requires a new independent
joint audit. Larger violations and unrelated failures remain unresolved.
Original receipts are preserved; `native_box_recovery/` owns its separately
frozen protocol, sources, inputs, CPU accounting and overlay receipts.

`law_search/driver.py` advances this same registered graph from the login host.
It holds a kernel lock, records immutable `driver_events/`, waits for complete
scheduler accounting between arrays, and stops if calibration or inner
certification is missing. It never invents tasks, retries failed fits, submits
GPU work, or reselects after outer scoring. Restarting it resumes from receipts;
stopping the driver does not implicitly cancel already submitted Slurm jobs.
Before reporting it seals `resource_accounting.json`, checking observed CPU
allocations for the last wave as well as all earlier and roundoff-audit jobs.
Restarting verifies sealed accounting without overwriting it; changed accounting
fails closed.

## Execution and artifacts

Run from the repository root. Use the explicit bridge-train prefix because
the short environment-name lookup fails in this agent environment.

```bash
conda run -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m unittest tests.test_stage1_law_search tests.test_stage1_repetition \
    tests.test_stage1_fit_fit tests.test_stage1_fit_execution_smoke \
    tests.test_stage1_m6_size_duration tests.test_stage1_atlas_full \
    tests.test_stage1_atlas_comparison tests.test_stage1_fit_m6_composition \
    tests.test_stage1_fit_selection
```

For the historical ATLAS follow-up, additionally run this opt-in CPU fixture
check (no Slurm submission or research-data fitting):

```bash
conda run -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m unittest tests.test_stage1_atlas_followup
```

The prepared package is `outputs/law_search/law_search_v1/`; its plan hash is
`4e5cbcba4c6a36050af4ff6101a8087ac31c1c995b0bbe9fbdd92276edc1b137`.
It contains 12 isolated training packets and 190 registered tasks. Always use
the frozen package for the campaign:

```bash
conda run -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=outputs/law_search/law_search_v1/source \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m stage1_fit.law_search verify --plan outputs/law_search/law_search_v1/plan.json
```

To advance the whole bounded graph automatically, after a successful
`baseline_replay.json`:

```bash
conda run -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train --no-capture-output \
  env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m multilingual_megatron.experiments.thesis.stage1_fit.law_search.driver \
    --plan outputs/law_search/law_search_v1/plan.json --detach
```

The detached launcher freezes controller/reporting code under a new
`analysis_source_NNN/law_search_analysis/` snapshot, with all hashes in
`driver_launches/NNN.json`. It loads the original frozen submitter and selector
separately. Its dedicated tmux session is `stage1-law-4e5cbcba4c6a`;
`tmux attach -t stage1-law-4e5cbcba4c6a` shows progress. Do not start a second
driver or simultaneously submit manual waves. A controller exception leaves
prior attempts intact. Without `--detach`, it runs in the foreground. On
resume, any already-running array finishes before another array is submitted.

With that same prefix, use `submit --plan ... --stage STAGE`, optionally
`--test-only` or `--limit N`, and `status --plan ...`. A submission emits one
homogeneous wall-time array of ready, unsubmitted tasks. Wait for it to finish
before another submission. Repeating the command picks the remaining
registered tasks, not a retry of completed tasks.

| Order | Command/action | Gate |
|---|---|---|
| 1 | `submit --stage calibration` | All nine training-only calibrations certified |
| 2 | `submit --stage inner` | All 60 inner fits certified |
| 3 | `select` | Immutable global form/tau choice; no outer scoring |
| 4 | `submit --stage baselines` | Native all-grid, then shared/pooled waves |
| 5 | `submit --stage final` | Three outer fits and all-grid fit, plus RN/R controls |
| 6 | `submit --stage secondary` | Four diagnostic views; no reselection |
| 7 | `submit --stage stability` | Frozen all-grid fit required |
| 8 | Current source-bound `report` (see below) | Complete seven-case scorecard or explicit incompleteness |

Important outputs: `baseline_replay.json`, `selection.json`, `results/`,
`attempts/`, `submissions/`, `logs/`, and `report/{metrics.csv,gates.csv,
predictions.parquet,report.json}`. Do not run `report` prematurely: it records
missing tasks as incomplete and is create-only. `status` is the read-only
progress command. Missing/uncertified inner fits stop selection; do not pick
the best successful subset.

Initial verified execution: 74 focused tests passed; standalone frozen-package
verification and Slurm test-only validation passed. Pilot job **2975529** ran
one CPU on cn1872 and certified its M0/M2/M6-ND calibration in 103.1 seconds.
Job **2975538** contains the next seven calibration tasks (14 core-hours capped).
Those receipts, not this dated note, are authoritative for current progress.

Independent historical replay subsequently reproduced **all 965,889 primary
predictions across all 51 frozen comparators**. Maximum absolute disagreement
was `9.587e-11`, below the unchanged `1e-10` gate. It took 21.6 seconds without
optimization; see `baseline_replay.json`. The added extreme-forecast and
independent shared-form tests bring the focused total to **76 tests**.

All nine calibrations and all 60 inner candidate cells subsequently certified.
The frozen selector chose **RN-no-composition, tau=0**, with 14 nominal shared
coordinates. Relative to RN, its four inner RMSE ratios are 0.99393, 0.98339,
0.87762 and 1.00385. Thus the terminal view is slightly worse; selection follows
the predeclared 1% simplicity band, not a claim of winning every inner view.
Selection hash: `7f8230fd3e2b320a81fa0cbf5a4d727d055bcbc86a4b181a184b6a114aadb073`.
Native baseline array **2975645** was then launched. Some native numerical
failures require the narrow roundoff audit above; no outer/L26 win has yet
been claimed. Current controller and job receipts supersede these snapshots.

Implementation verification after the controller and numerical-audit tests:
**134 focused tests passed**, including actual projected/direct synthetic
optimization, exact feasibility before/after a one-ULP correction, preservation
of the independent audit gate, final-wave accounting, and idempotent accounting
verification on controller restart. New shared and pooled baseline predictions
also require independent equation replay; tests inject a prediction error and
verify that every newly fitted comparator form fails closed. `git diff --check`
passed. The law-search
suite is included in `tests/suites/stage1_science.txt`; no GPU training was
launched and no paper or upstream files were changed by this work.

Reporting-only arithmetic amendment: the independent native replay now
evaluates powers in log-space, preserving the native evaluator's rounding at
extreme signed forecasts (one existing forecast exceeds 300,000 nats). No
fitting equation, fitted coordinate, threshold or selection rule changed.
Frozen worker and selector source is untouched. Use current `PYTHONPATH=src:.`
and `python -m multilingual_megatron.experiments.thesis.stage1_fit.law_search
report --plan ...` for the final report; it binds its actual reporting sources
separately. The historical reproduction receipt likewise binds its own source.
Reporting also independently replays the newly fitted shared and pooled
comparators, using the same `1e-10` threshold as for candidates and native fits.

## Fresh confirmation proposal — no GPU submission

### CPU-only ATLAS follow-up, authorized 2026-09-14

`law_search/atlas_followup.py` owns a separate, create-only
`atlas_followup_v1/` under the original campaign. This is an all-grid L26
comparison, not a refit of RN or a replacement of the frozen selection.
It covers 18 unresolved all-grid ATLAS variants plus 11 historically excluded
signed full-ATLAS variants. Certified language fits are reused unchanged.
Existing failures use the already implemented training-only recovery solvers;
new variants first use the original native 16/64-start protocol. Bounds,
equations, donors, inventories, physical KKT and independent-audit tolerances
are unchanged. Workers never read L26 responses. The older fold comparisons
and their unresolved/domain-invalid entries remain unchanged.

There are 29 single-core tasks capped at 24 minutes each, plus a dependent
single-core 15-minute report job: **11.85 additional core-hours maximum**.
The combined conservative charge is 470.10 of 512 core-hours, including
199.10 of the baseline phase's 200-hour ceiling. No unused prior wall-time
reservation is recycled. There is no automatic retry or GPU work. The report
uses all 200 endpoint languages, retains failed/invalid variants, and compares
all 49 native ATLAS-derived forms (including the capacity control) against
the original full RN coefficients. It writes separate metrics, predictions,
audit coverage and CPU accounting without replacing the original report.

Prepare with the usual explicit bridge-train environment and current source:
`python -m multilingual_megatron.experiments.thesis.stage1_fit.law_search.atlas_followup prepare --plan outputs/law_search/law_search_v1/plan.json`.
Submit with current `PYTHONPATH=src:.` and
`python -m multilingual_megatron.experiments.thesis.stage1_fit.law_search.atlas_followup submit --plan outputs/law_search/law_search_v1/atlas_followup_v1/plan.json`.
This submitter-only amendment queries the user's active queue because old
completed job IDs can expire from `squeue`. Scheduler errors still fail closed.
The launch receipt binds the submitter source separately; workers and reporting
still execute the original unchanged frozen package under
`atlas_followup_v1/source/atlas_followup/`.
Submission registers the reporting job with an `afterany` dependency so failed
fits remain visible. Larger unresolved cases need a new decision, not silently
extended jobs or test-driven changes.

Launched on 2026-09-14: worker array **2977810**, dependent report **2977811**.
The expanded focused suite passed **141 tests** and `git diff --check` passed.
The first 17 completed recovery models all certified; 12 harder signed-full
tasks were still running at that check. This is numerical-audit progress, not
yet a completed L26 scorecard. The eventual `atlas_followup_v1/report.json`
and `metrics.csv`, not this launch snapshot, own the final comparison.

### Extended CPU continuation, authorized 2026-09-14

After v1 finished, all 18 previously uncertified current-panel models passed
their training audits. Its L26 scorecard contains 37 certified, scoreable
ATLAS-derived variants, all beaten by the unchanged RN RMSE 0.1914006311
(best ATLAS 0.2334778274). One further certified variant is endpoint-domain
invalid. The 11 historically excluded variants hit the 24-minute model cap;
they need additional fitting, not a changed RN equation or relaxed audit.

The user explicitly authorized higher time limits and CPU hours to finish
these cases. `atlas_followup_v2/` is a separate immutable continuation: 11
single-core model tasks at **12 hours each**, plus a 15-minute CPU report.
Its **132.25-core-hour** reservation is additional to prior charged allocations
and supersedes the earlier resource ceilings for this continuation only.
Concurrency remains at most 11 fit cores, with zero GPUs. Certified language
fits are reused; only uncertified groups are fitted/recovered. Each completed
language group is saved independently. Model equations, training rows, donors,
inventories, numerical thresholds, and RN coefficients remain unchanged.
The dependent report merges all successful v1 models with the v2 continuations,
retaining domain-invalid and uncertified models rather than counting them as
defeated. A longer limit cannot guarantee numerical certification.

With the usual explicit bridge-train environment and `PYTHONPATH=src:.`, prepare:
`python -m multilingual_megatron.experiments.thesis.stage1_fit.law_search.atlas_followup resume --plan outputs/law_search/law_search_v1/atlas_followup_v1/plan.json`.
Then submit the new package with `submit --plan outputs/law_search/law_search_v1/atlas_followup_v2/plan.json`.
Both old output directories and reports remain unchanged. New worker and report
jobs run the v2 source snapshot, and the report follows an `afterany` dependency.

Launched worker array **2978090** and dependent report **2978091**. The 11
continuations reuse **324 already certified language fits**; successful v1
models also remain available to the final merged report. **142 focused tests
passed** before handoff. Results will be written to
`atlas_followup_v2/{report.json,metrics.csv,predictions.parquet}`.

### Separate fresh-training proposal (GPU work remains unauthorized)

Propose two new L26/E32/K200 seeds with otherwise matched, sealed training and
evaluation contracts. Each seed shares a warm trunk, branches at 25.6B into a
6.4B cooldown for the 32B endpoint, and separately continues the warm trunk
to approximately 54.946B before its long cooldown to 68.683B. Do not continue
the long trajectory from the short cooled checkpoint. Freeze predictions,
seed IDs, primary comparisons and analysis before observing these losses.

This consumes approximately `2*(68.682776576B+6.4B)=150.165553152B` training
tokens, not two wholly separate 32B-plus-68B runs per seed. Readouts within a
seed remain dependent. Fresh seeds test stochastic reproducibility at an
already inspected larger configuration, not extrapolation to an unseen
architecture or every possible compute scale.

Cost evidence is the corrected completed production run, bound by
`L26_run_root` in the profile. Its final cooldown processed 13,736,607,744 tokens
in 66,034.41 seconds on eight H100s: approximately **208,022 tokens/s including
recorded overhead**. After the first 100 logged measurements, 5,140 steady
measurements have median 1,251.8 ms per iteration (10th–90th: 1,227.5–1,282.5 ms;
GBS128, sequence length 2048). The final checkpoint write took 43.14 seconds.
The completed 200-language evaluation took 3,739.98 seconds on eight H100s.

| Projection | H100 GPU-hours |
|---|---:|
| Two seeds, shared trunks and both cooldowns | 1,604 |
| Four full 200-language evaluations | 33 |
| Additional resumable checkpoint/IO allowance | about 4 |
| Planning envelope with 25% contingency | **about 2,050** |

The throughput extrapolation is a cost estimate, not a measured fresh-run
runtime; small-batch warmup, interruptions, queueing and storage can change
it. The trunk's last-process `train_runtime` is not a from-scratch runtime and
is deliberately not used for this estimate. Supporting artifacts relative to
the configured run root are:

- `cooldown/runs/stage1_l26_e32_k200_jointmoe_lr_cooldown/segment_results.json`
- `cooldown/runs/stage1_l26_e32_k200_jointmoe_lr_cooldown/segments/00_gbs128.train.log`
- `evaluation/retry1/final/evaluation_manifest.json`
- `evaluation/retry1/submission.json`

Existing parity job **2974668** was still pending when checked on 2026-09-13.
Its earlier PP4 two-language replay passed, while the PP1 attempt ran out of
memory. Resolve and inspect the existing parity work before publication or
fresh confirmation; this search neither duplicates it nor claims it completed.
