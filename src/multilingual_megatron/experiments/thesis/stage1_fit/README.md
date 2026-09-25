# Stage 1 scaling-law fitter

## Retired scheduler profiles

The following historical execution profiles were retired during repository cleanup:

- `slurm_cpu_otus.json`
- `slurm_cpu_otus_generalization_v1.json`
- `slurm_cpu_otus_m2_heavy.json`
- `slurm_cpu_otus_m15_interaction_ablation_v1.json`
- `slurm_cpu_otus_m2_k_interaction_v1.json`
- `slurm_cpu_otus_audit_amendment.json`

Their original contents and the historical commands below are recoverable at Git
revision `46775d9a23bc6b6934ebce0cd5180b4de832ef5c`. Use a separate checkout of that revision for
historical execution, or retrieve an individual file with:

```bash
git show 46775d9a23bc6b6934ebce0cd5180b4de832ef5c:configs/stage1_fit/<filename>
```

For the current main-table fitting workflow, see
[paper refit](../../../../../docs/stage1_paper_refit.md).
Scientific fit definitions and result artifacts remain unchanged.


This experiment-layer package implements the frozen D1--D16 Stage 1 contract in
a stable core plus explicitly owned analysis sidecars. It reads either the
sealed historical
`stage1_abcd_v1` release or an explicitly hash-bound `--release-contract`, and
writes only to a separate output root. D17 literature-form comparisons are executable;
the remaining analysis-choice sensitivities stay explicitly pending.

## Ownership

`paper_refit.py` is the fixed main-paper refit CLI: portable inputs, numerical
planning, CPU submission/status, and certified scoring. Its backend, runner,
and report modules reuse the existing fitting kernels without changing the
protocol. See the [refit scope and commands](../../../../../docs/stage1_paper_refit.md).

Coverage-dependent size/data exponent ablations of RN14 stored-reuse also use
`coverage_laws/`: [question-1 protocol](../../../../../docs/stage1_coverage_exponents_protocol.md),
profile `configs/stage1_fit/coverage_exponents_v1.json`. This compares size-only,
data-only, shared and separate coverage slopes without changing the main law.

The matched raw-E versus JointMoE-hat-E ablation reuses `coverage_laws/`:
[protocol and submit command](../../../../../docs/stage1_expert_transform_ablation.md),
profile `configs/stage1_fit/expert_transform_v1.json`. It is a separate,
CPU-only developmental campaign; existing paper results are unchanged.

- `data.py`: immutable rows, exact realized `D_t`, source validation, hashes.
- `fit.py`: C0/J0/JH and M0/M1/M2, trajectory weights, adaptive Huber, variable
  projection, Cartesian starts, bounds, basin audit, and projected/direct
  equivalence.
- `selection.py`: whole-trajectory folds, shared-union paired one-SE bootstrap,
  and the frozen D16 100-by-51 membership definition.
- `execution.py`: one homogeneous immutable manifest, atomic chunks, resume,
  strict reduction, serial execution, and ordinary CPU Slurm arrays.
- `campaign.py`: the exact three-fold M0-OLS → M0-Huber → M1 → M2 planner and
  its mandatory boundary, warm-start, basin, and direct-joint audit actions.
- `amendment.py`: one versioned, fail-closed strict-convergence retry for a
  narrowly failed historical nested-warm audit; it never replaces audit v1.
- `report.py`: candidate-selection, literature-comparison, and execution reports.
- `cli.py`: thin command routing; it never submits Slurm jobs.
- `m5_m6_workflow/`: composition-screen contracts, campaign state, numerical
  audits, and reporting behind the thin `m5_m6.py` public facade.
- `m6_nested_workflow/`: nested-validation contracts, state, planning, audits,
  reporting, and the one-shot amendment behind the three thin M6 facades.
- `workflow_source.py`: fail-closed source-bundle verification shared only by
  those modular M5/M6 workflows.

### Finite-inventory law search ownership

The `law_search*` modules are one experiment-owned workflow, not additions to
the stable pipeline spine. Their canonical protocol, commands and current
evidence are in the [law-search runbook](../../../../../docs/stage1_law_search_v1.md).

| Owner | Contract |
|---|---|
| `law_search.py` | Public CLI, create-only preparation, plan validation and bounded submissions |
| `law_search_protocol.py` | Registered forms, selection rule and resource ceilings |
| `law_search_data.py` | Split isolation, bound training packets and loss-blind exposures |
| `law_search_model.py` | Equations, derivatives, projection and direct numerical audit |
| `law_search_worker.py` | One registered fit task and its certification receipt; no submissions |
| `law_search_reporting.py` | Inner selection and subsequent scoring, coverage and uncertainty |
| `law_search_replay.py`, `law_search_reproduction.py` | Independent equation checks and historical prediction reproduction |
| `law_search_driver.py` | Login-host task-graph lifecycle and final accounting |
| `law_search_recovery.py`, `law_search_atlas_followup.py` | Explicit opt-in, versioned numerical recovery; preserve parent receipts |

Independent replay intentionally does not reuse the fitted equation evaluator:
it is an audit oracle, not a second maintained fitting implementation.
Runtime paths, account, partition and interpreter belong to
`configs/stage1_fit/law_search_v1.json`; scientific settings belong to the
registered protocol. Do not migrate historical output bundles or regenerate
their manifests during cleanup. Existing campaign execution uses its bound
source snapshot, while separately bound reporting amendments retain their own
provenance. No module rename or abstraction is required merely to reduce the
number of files.

`tests.test_stage1_law_search` belongs to the maintained science suite: it
checks current numerical, split, certification and mocked lifecycle contracts.
The one-off `tests.test_stage1_atlas_followup` recovery checks are opt-in using
the command in the runbook. Neither test module launches cluster jobs.

`nd_coupling/model.py` and its contracts supply the reduced-coordinate math
used by the repetition-aware fits. Superseded simplification, Result 2 and
coupling launchers are archived; their saved results and source snapshots are
unchanged. See the [cleanup record](../../../../../docs/stage1_repository_cleanup.md).

Composition-free laws and paper ablations live in `coverage_laws/`, with one
CLI (`python -m multilingual_megatron.experiments.thesis.stage1_fit.coverage_laws`).
It reuses the established Huber profiler/direct audit, shards 48 starts across
CPU jobs, and separates training-only fits, certification, inner selection and
reporting. Exact RN restrictions and the new shared-load kernel are owned by
`model.py`; the independent oracle is `replay.py`. Runtime limits stay in the
named profile. Its CPU lifecycle and comparison summaries are self-contained;
they do not import a retired campaign. See the
[coverage-law runbook](../../../../../docs/stage1_coverage_laws_v1.md).

The round-2 and round-3 profiles use this same workflow for stored-reuse and
combined-interaction comparisons. Their conclusions, limits and exact fit
artifacts are in the [main-law record](../../../../../docs/stage1_best_law_handover.md).

## Minimal execution path

For the bounded five-form search with inner-only selection, matched pooling,
and seven primary/L26 comparisons, use the separate
[law-search v1 runbook](../../../../../docs/stage1_law_search_v1.md).

For the prepared repetition-law workspace with explicit read-only upstream
inputs, use [the local law-search runbook](../../../../../docs/stage1_local_law_search.md).
It avoids the historical default release paths and does not submit jobs during
preparation.

Each manifest owns one model/fold/objective/bound-version/replicate and divides
its exact start range into contiguous chunks. A worker writes exactly one
create-only chunk. Resume accepts only a fully validated existing chunk. The
reducer reads only declared chunks, proves exact coverage, rejects malformed or
non-finite results, writes a completeness receipt, and then writes the selected
result. Serial mode uses the same task and reducer functions as the array mode.

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.cli freeze-release --release-root RELEASE --archive-manifest RELEASE/release_manifest.json --output RELEASE_CONTRACT.json --dry-run
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.cli prepare-data --dry-run
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.cli plan-candidate --profile profile.json --input-receipt ROOT/input/input_receipt.json --holdouts ROOT/input/holdouts.json
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.cli run-task --manifest MANIFEST.json
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.cli reduce --manifest MANIFEST.json
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.cli audit --manifest MANIFEST.json
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.cli emit-slurm --manifest MANIFEST.json
```

Non-dry `prepare-data` writes `input_receipt.json`, `fit_rows.parquet`,
`holdouts.json`, and the frozen 100-by-51 `resampling.json` together.

Candidate selection is the current operational milestone. The selected all-data
fit and D16 refits use the same executor only after the candidate report is
accepted. Software tests or smoke runs are not evidence that a definitive fit
ran.

The selected all-data refit is planned with `plan-all-data`; post-selection
secondary diagnostics use `plan-secondary` and are written to the separate
`secondary_diagnostics.json` report. The lowest-loss diagnostic always fits the
complete M0/M1/M2 chain. The 100 frozen D16 subsets use `plan-d16` after the
completed index contains the audited all-data M0-OLS and selected-law results.
Each subset recomputes the M0 scale and refits only the selected law from the
all-data basin. The frozen start tiers are 32, 128, 512, then the model's full
grid (with oversized tiers omitted); `audit` emits the next immutable tier only
after a failed convergence, basin, or projected/direct check. The D16 report
records escalations and refuses review-only, un-audited, unanchored, or
membership-mismatched results.

After M1 is selected, `plan-literature` fits only the missing C0 (harmonized
Chinchilla), J0 (harmonized Joint-MoE), and JH (published-input Joint-MoE)
forms. It reuses the audited M0 and M1 fits on the three primary folds, the
lowest-loss holdout, and all data. C0/M0/J0/M1 share adjusted loss, exact
target-language exposure `D_t`, language nuisance coefficients, trajectory
weights, memberships, and the fold-specific Huber scale. JH is reported
separately with `D_total` and Joint MoE's fixed published transform endpoints
`E_start=2.0732`, `E_max=290.4521`. Its parameters are refitted; published
coefficients are never transplanted. The complete literature result index is:

```json
{"candidate_report_path":"...","input_receipt_path":"...","holdouts_path":"...","logical_compute_contract_path":"...","output_root":"...","results":{"largest_N_act":{"C0":"...","M0":"...","J0":"...","JH":"...","M1":"..."}}}
```

Include the analogous `E32`, `K200_common_languages`, `lowest`, and `all_data`
views, then run `report --literature-index INDEX.json`. The report is a
post-selection comparison and cannot reopen M0/M1/M2 selection. C0 uses 9
starts; J0 and JH use 729 each, for 7,335 new starts across all five views.
The sealed logical-compute contract declares the formula
`F=6*N_act*D_total`, FLOP budgets, admissible domain, and a finite candidate
point set. The report derives every law's discrete optimum from its bound
all-data fit, both overall and at every declared expert count; physical H100
optimization remains a separate D20 ledger. The
paired literature output is descriptive and emits no second selected model.
No finalization receipt can be issued until a sealed D16 campaign and the
remaining D17 raw-NLL, weighting, coefficient-sharing, non-embedding-size, and
physical-compute sensitivities are complete.

## Post-selection generalization battery

`prepare-generalization` seals a sidecar for the top 20% of unique readouts by
exact integer logical compute `F=6*N_act*D_total`; use `--dry-run` before
writing it. The canonical split is 320/80 at
`28,313,798,804,766,720,000` FLOPs. It is combined with the original frozen
random-13 trajectory holdout and terminal-readout continuation diagnostic.

`plan-generalization` emits one complete wave at a time: M0-OLS scales; then
C0/M0/J0; then full 6,561-start M1 grids bound to the exact M0 results. The
mandatory grid audit separately recomputes each exact M0-derived M1 warm start
and rejects numerical disagreement. All forms share adjusted loss, `D_t`,
nuisance coefficients, trajectory weights, membership, and Huber scale.
The separate profile is `configs/stage1_fit/slurm_cpu_otus_generalization_v1.json`.
The completed report index maps each view to C0/M0/J0/M1 results, then
`report --generalization-index INDEX.json` writes `generalization_battery.json`.
It has no selector or aggregate: random is independent, while terminal and
compute are dependent repeated-checkpoint diagnostics.

The generic `plan` command is intentionally review-only and requires
`--review-only`; a shortened grid can therefore never become a candidate, final,
or D16 report input.

## One-submit harmonized baseline refit

`baseline_refit.py` is the thin facade for the CPU-only C0/M0/J0/M1/M2
primary-holdout refit.  It submits one static Slurm dependency graph from the
login node: M0-OLS scale fits; parallel C0/M0/J0 robust fits; M1; M2; and the
mandatory reduction, numerical-audit, reproduction, and reporting gates.  The
scientific parent chain is unchanged, but no ordinary wave requires manual
inspection or a second submission.

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.baseline_refit inspect --profile configs/stage1_fit/slurm_cpu_otus_baseline_refit_v1.json
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.baseline_refit submit --profile configs/stage1_fit/slurm_cpu_otus_baseline_refit_v1.json
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.baseline_refit status --profile configs/stage1_fit/slurm_cpu_otus_baseline_refit_v1.json
```

Submission is refused from inside a Slurm allocation and unless every workflow
source file is committed.  The 18 arrays and five fail-closed gates are all
submitted by the single `submit` command.  Later arrays resolve immutable
manifests written by their audited parent gate.  An execution, lineage, or
numerical-audit failure blocks descendants; a scientifically valid null result
still finalizes normally and reports `strict_baseline_win=false`.
The final gate first requires numerical equivalence with the historical
M0/M1/M2 result and then writes `reports/primary_baseline_comparison.json` and
its Markdown table.  The strict win requires lower M2 RMSE than C0, M0, and J0
on every primary fold plus positive paired-bootstrap support for every
aggregate baseline-minus-M2 difference.

### Recovery of the JointMoE largest-size numerical audit

The separate recovery profile is
`configs/stage1_fit/slurm_cpu_otus_baseline_recovery_v1.json`; its output root is
`result_analysis/stage1_scaling_fit_baseline_recovery_v1/`. It does not overwrite
the original failed numerical audit or the blocked static workflow gates.

The first `recovery_audit` retry tightened the original outer stopping criteria
but failed. `refit_audit` then froze a conditioned, analytic-gradient numerical
refinement of the same three best original grid basins. The convex per-language
regressions retain the exact Huber objective and bounds; normalizing their
weights and design columns improves conditioning. All three refined solutions
must agree at the original relative-objective `1e-6` and absolute-prediction
`1e-4` tolerances, be stationary, not worsen the original training objective,
and pass the independent direct-joint and finite-difference gradient checks.
No held-out score chooses the starts or numerical settings. The new
coefficients live in `numerical_refit/result.json`, with their own result hash;
they must not be presented as certification of the old coefficients.

`recovery collect-original` completes missing ordinary reductions and audits
from existing full-grid chunks. `recovery prepare` requires the other fourteen
ordinary cells plus the conditioned J0 audit to be accepted before preparing
final comparison generation. The finalizer rechecks historical M0/M1/M2
reproduction and keeps the original strict baseline-win rule. It uses an
explicit, target-specific result validator; generic `scientific_result` does
not waive the old failure.

Read-only verification commands (through the `bridge-train` environment):

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.baseline_refit_workflow.refit_audit verify --plan result_analysis/stage1_scaling_fit_baseline_recovery_v1/numerical_refit/plan.json
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.baseline_refit_workflow.recovery verify --plan result_analysis/stage1_scaling_fit_baseline_recovery_v1/control/recovery_plan.json
```

Formal fitting and finalization require a single-threaded Slurm CPU job and
committed source; no pretraining run or full optimizer-grid rerun is implied.
The recovered report remains internal validation on already inspected
holdouts, not a new prospective test of a law developed from their residuals.

### Largest-model residual diagnosis

`extrapolation_diagnostics.py` is a diagnostic-only reader with pure descriptive
statistics in `extrapolation_analysis.py`. It validates the recovered baselines
and fixed M6 at lambda 0.01, reproduces training objectives and test scores,
then writes labelled residuals, exact-support size contrasts, learning-curve
secants, exposure panels and release-bound training telemetry. It never fits,
selects, submits jobs, changes a historical audit, or reclassifies inspected
holdouts as confirmation. Missing telemetry is disclosed, not imputed as healthy.

```bash
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python -m multilingual_megatron.experiments.thesis.stage1_fit.extrapolation_diagnostics --profile configs/stage1_fit/extrapolation_diagnostics_v1.json --dry-run
```

Omit `--dry-run` to write a new create-only output root. Analysis source bytes
are recorded even if uncommitted; this is not a formal fitting/finalization
receipt. The interpretation, M6 source-replay limitation and two proposed
candidate forms are documented in
`docs/stage1_extrapolation_diagnosis_2026-09-05.md`.

### M6 size-duration extension

`m6_size_duration.py` is the thin CLI for the isolated
`m6_size_duration_workflow/` package. It tests one shared ζ multiplying M6's
data term by `(N / 1e8)**zeta`, with ζ in `[0, .5]`; ζ = 0 exactly nests M6.
It does not add a model to the historical registry or alter accepted baselines.

The frozen campaign has 144 fitting starts (including a six-start pilot) and
12 numerical checks, with training-only selection and a separate E32
matched-exposure pressure report. The v1 pilot's numerical failure is preserved;
v2 adds an accuracy-preserving inner refinement, and v3 corrects scaled optimizer
stopping under the identical scientific protocol and acceptance thresholds.
See `docs/stage1_m6_size_duration_campaign.md` for the function,
thresholds, source-provenance rules, submission stages, and results.

```bash
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python -m multilingual_megatron.experiments.thesis.stage1_fit.m6_size_duration --plan result_analysis/stage1_m6_size_duration_v3/plan.json verify
```

All results remain development evidence on already inspected holdouts; the
registered retained law is not automatically changed by this campaign.
`m6_null_control.py` supplies a separately frozen original-M6 comparison using
the same optimizer with ζ fixed exactly to zero, so numerical polishing is
not mistaken for an equation improvement.

## Exploratory M2 K-interaction sidecar

`interaction.py` owns the bounded post-hoc M2-KN/M2-KD/M2-KND screen.  It uses
the frozen primary memberships and audited M2 results, but every successor
manifest is permanently `review_only` and cannot enter the registered
candidate report.  The Otus profile is
`configs/stage1_fit/slurm_cpu_otus_m2_k_interaction_v1.json`; smoke and screen
workloads are fixed at 45 and 360 starts respectively, with chunk size 12.

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.interaction plan-wave --wave smoke --profile PROFILE --input-receipt RECEIPT --holdouts HOLDOUTS --candidate-report REPORT
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.interaction emit-slurm --index SMOKE_INDEX
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.interaction status --index SMOKE_INDEX
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.interaction reduce-index --index SMOKE_INDEX
```

The CLI emits or records scheduler artifacts but never calls `sbatch`.  Submit
each wave without dependency chains, then reduce and gate it before planning
the next wave.  The resulting same-grid comparison is model-development
evidence only; M2 remains the authoritative selected form.

## Post-hoc M2 interaction decomposition

`interaction_ablation.py` fits the two exact nine-parameter laws between M1
and M2: `M1-PhiE` makes only the capacity-side language term expert-dependent,
and `M1-PsiE` makes only the data-side language term expert-dependent. The
screen uses 24 deterministic starts per model/fold drawn from the retained M1
and M2 basins, followed by three-start basin and projected/direct audits. It
reuses the three frozen primary memberships and paired whole-trajectory one-SE
scoring. All outputs are permanently review-only and cannot replace the
registered M2 result.

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.interaction_ablation plan --profile PROFILE --input-receipt RECEIPT --holdouts HOLDOUTS --candidate-report REPORT
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.interaction_ablation emit-slurm --index SCREEN_INDEX
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.interaction_ablation status --index SCREEN_INDEX
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.interaction_ablation reduce-index --index SCREEN_INDEX
```

## ATLAS-inspired M3/M4 exposure experiment

`atlas_exposure.py` owns the loss-blind construction of target, top-three
transfer, and remainder exposure. `atlas_transfer_continuous.py` is the single
maintained M3/M4 orchestration facade. It adds exploratory 11/12-coordinate
laws while leaving `PRIMARY_MODELS` equal to M0/M1/M2, freezes one component
table, starts from audited M2 basins, runs basin/direct audits, and implements
the winner-only nested procedure. The canonical profile is
`configs/stage1_fit/slurm_cpu_otus_m3_m4_continuous_v1.json`.

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_transfer_continuous inspect --profile PROFILE
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_transfer_continuous prepare --profile PROFILE
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_transfer_continuous plan-primary --profile PROFILE
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_transfer_continuous primary-report --index INDEX --audit AUDIT
```

The same facade handles both an identified-model report and the registered
second-cap non-identification stop. It can emit Slurm scripts but never submits
them. Generated logs are grouped under
`<output_root>/logs/attempts/<manifest_sha256>/`.

The completed fixed-transfer M4 profile was a one-off, permanently review-only
diagnostic rather than an alternative maintained fitter. Its sealed outcome,
workload, and claim boundary are recorded in
`docs/stage1_m3_m4_continuous_internal_validation.md`; its generated artifacts
remain ignored.

## Composition-aware M5/M6 screen

`m6_composition.py` owns the loss-blind family/script/remainder component
construction. `m5_m6.py` owns the exploratory campaign facade. M5 is the
11-parameter M2-KN form under a manifest-bound ridge penalty; M6 adds three
bounded composition coordinates for 14 outer parameters. The facade freezes
one component snapshot, uses the eight best successful exact-fold M2-KN
screen attempts as anchors, and plans every model/fold/lambda cell as a
separate review-only manifest.

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.m5_m6 inspect --profile PROFILE
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.m5_m6 prepare --profile PROFILE
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.m5_m6 plan-screen --profile PROFILE
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.m5_m6 emit-slurm --index SCREEN_INDEX
```

The locked screen contains 42 manifests, 4,704 starts, and 2,352 two-fit CPU
tasks. The lambda grid is `0, 0.01, 0.03, 0.1, 0.3, 1, 3`; BLAS is fixed to
one thread. The CLI emits scripts but never submits them. Basin/direct audits
and the final report enforce strict observed thresholds against M2's
equal-fold RMSE (`0.05066808`) and M1's K200 RMSE (`0.05441795`). A pass only
authorizes a separately frozen confirmation campaign; it is not confirmation.
The full contract and runbook are in
`docs/stage1_m5_m6_exploratory_screen.md`, and the canonical profile is
`configs/stage1_fit/slurm_cpu_otus_m5_m6_v1.json`.

## Winner-only M6 nested internal validation

`m6_nested.py` owns a separate review-only facade for the screen-selected M6
at lambda `0.01`. It reuses the exact historical nested memberships, M0 scale
decisions, and M2 comparators under a new source-bound reuse receipt; it does
not modify the shared fitter, execution layer, or M5/M6 screen facade. Twelve
inner M6 fits perform M2-versus-M6 paired one-standard-error selection without
outer scores. After the inner report is sealed, four robust 216-start outer M6
fits support the primary nested procedure and a secondary fixed-M6 diagnostic.

Four separable exact-membership M1 outer fits use the full 6,561-start grid and
are mandatory for the final K200 gate. All M6 and M1 candidate fits require
strict basin, direct, positivity, boundary, and full-rank audits. This remains
post-selection same-data internal sensitivity; registered M2 stays
authoritative until a fresh prospective panel. The frozen contract, 30,164-fit
workload, and submission barriers are documented in
`docs/stage1_m6_nested_internal_validation.md`; the canonical profile is
`configs/stage1_fit/slurm_cpu_otus_m6_nested_v1.json`.

The completed run selected M6 in all four inner loops and passed both K200
gates, reducing K200 RMSE by 2.62% versus M2 and 5.00% versus exact-membership
M1. Its 0.51% aggregate RMSE reduction versus M2 missed the frozen paired-p90
gate, so the final decision is `retain_registered_m2`. A disclosed
post-observation numerical amendment resolved one marginal inner basin without
changing the retained fit or any score; the original failed audit remains
preserved. That frozen gate decision does not invalidate post-hoc M6
development or prevent reporting its same-axis results prominently; it must be
labelled as post-registration rather than preregistered confirmation.

Repository ownership is deliberate. The stable public commands are thin
facades: `m5_m6.py` routes the screen, `m6_nested.py` routes the only general
nested campaign, `m6_nested_amendment.py` routes the one-shot numerical
remediation, and `m6_nested_amended.py` routes its lineage-checking consumer.
The cohesive implementations live under `m5_m6_workflow/` and
`m6_nested_workflow/`: contracts own scientific constants and lineage,
planning/campaign modules own manifests and execution state, and analysis,
audit, and reporting modules own numerical checks and reports. The facades
contain no second implementation. `workflow_source.py` verifies each complete
implementation bundle before a receipt or plan can bind its entrypoint.

The completed artifacts bind the original fitted source bytes, preserved by
Git commit `eed285937c21949b79e7e03e7e893d238f581374`. Interpret or reproduce
those sealed artifacts from that commit; the modular source is a maintenance
successor and is not claimed to have generated them. Its formulas, start
grids and IDs, regularization, gates, Slurm rendering, and CLI contract were
checked for exact deterministic parity with the fitted commit. A future run
from the modular source must create a new source-bound receipt and output
lineage rather than rewriting the completed evidence.

## Otus production profile

`configs/stage1_fit/slurm_cpu_otus.json` was the historical CPU execution
profile.  Its concurrency value equals Otus's array-size ceiling, so each
manifest is effectively uncapped and Slurm controls placement through normal
priority, backfill, core, and memory accounting.  Do not select the
`express_joeldag` QoS: its per-user submit limit is too small for the candidate
arrays.  The one-hour limit leaves margin above the measured approximately
30-minute worst-model chunks; tasks still finish as soon as their chunk is
complete.

Definitive manifest and amendment planning require the fitter source bytes to
match their recorded Git commit. Unrelated dirty files are recorded but never
block planning or queued workers. Once a manifest exists, an unrelated later
commit also cannot block its workers: they revalidate the recorded commit and
the exact current fitter bytes, not the ambient branch tip.
Every manifest freezes the Git commit, informational dirty flag, source hash, numerical
library versions, input hash, and execution profile.  Planning is intentionally
stagewise: M0--OLS determines the Huber scale, and later audits may emit bound or
basin follow-ups, so downstream manifests cannot be created truthfully before
their parents finish.

## Nested-warm audit amendment

The amendment is a post-observation numerical remediation, not a threshold
change or a new model fit. It binds the original grid, result, failed audit,
and default warm result; retries the identical warm start once with frozen
strict optimizer settings; and, only after equivalence at the original
thresholds, runs the three-start basin and projected/direct checks. Candidate
reporting accepts the historical result only through the complete sealed
amendment chain. Planning and execution are separate and neither command
submits a scheduler job:

The amendment profile owns `python_executable`; no user-local interpreter path
is embedded in the Python implementation.

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.cli plan-warm-amendment --grid-manifest GRID.json --warm-manifest WARM.json --profile configs/stage1_fit/slurm_cpu_otus_audit_amendment.json
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.cli run-warm-amendment --plan PLAN.json
```
