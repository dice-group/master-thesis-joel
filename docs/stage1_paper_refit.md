# Main-paper law refitting

For the authorized full main-paper **and appendix** L-BFGS-B/domain experiment,
use [Full-paper refit](stage1_full_paper_refit.md). The workflow below preserves
the historical eight-law numerical procedures and remains available unchanged.

First reproduce the current protocol. Do not change equations, split membership,
configuration weighting, Huber calibration, bounds, starts, or numerical
certification as part of code cleanup. Existing results stay unchanged until
fresh fits pass the same checks and are compared with the saved predictions.

## Fixed panel

The maintained target is the eight main-table laws: Chinchilla-target-local,
JointMoE-JH-local, the positive ATLAS-full active/stored-parameter adaptations
(T100/L10), J0, M2, M5-ND, and RN14-stored-reuse. Each has three primary fits
(`largest_N_act`, `E32`, `K200_common_languages`) and one `all_grid` fit for
the separate L26–E32 evaluation: 32 law/fold fits, not 32 independent runs.

This is fixed-law reproduction, not a new model-selection exercise. RN13,
composition extensions, and other ablations remain separate. Reproducing these
eight rows does not reproduce every appendix result.

## Standalone inputs

`stage1_fit.paper_refit` imports the corresponding input manifests once, then
copies only the required training tables, source covariates, native-law packets,
calibration, memberships, and evaluation data into a create-only bundle.
Paths inside the bundle are relative. Original paths and checksums are recorded
separately in `provenance.json`; reading the bundle does not require those paths.
No fitted coefficients are imported as new results.

Run from the repository root using `bridge-train`:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.paper_refit prepare --profile configs/stage1_fit/paper_refit_v1.json
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.paper_refit verify --manifest outputs/paper_refit/v1/manifest.json
```

Profile paths resolve relative to the profile file. `prepare --output NEW_DIR`
chooses a fresh destination. Neither command fits coefficients or submits jobs.
Preparation requires the source artifacts; subsequent verification and training
packet reads are standalone. A fitting worker can read its packet without
opening or hashing evaluation responses.

Scientific details preserved by the input contract:

- Exact row identities, target exposure, active/stored parameter counts, and
  configuration-balanced weights; whole-configuration primary holdouts.
- Primary native baselines retain their per-language Huber thresholds, donors,
  and loss-blind domain support. All-grid native fits retain the shared
  training-calibrated threshold and training-only domain support. These are
  intentionally not unified.
- Shared-law thresholds, ridge calibration and training-only start anchors
  are reused, not recalibrated. RN14's numerical adapter must apply zero ridge
  while recording the inherited calibration separately.
- Evaluation files are separate. L26 is excluded from coefficient fitting;
  refitting does not make its already-observed outcomes a new blind forecast.

## CPU fitting

The same CLI now prepares and runs the fitting workflow. The adapters call the
existing numerical implementations; optimizer equations are not duplicated.

| Fits | Numerical procedure |
|---|---|
| Primary J0 | Original 729-start Cartesian grid, basin/direct checks; the declared largest-size conditioned refinement remains available |
| Primary M2 | Original **59,049-start grid per fold**, nested warm start, basin/direct checks |
| Primary M5-ND | 48 recorded training-only starts, three basin checks and an independent direct check |
| All-grid J0/M2/M5-ND | Existing adaptive 24/48-start procedure and direct audit |
| RN14, all four fits | 48 starts, zero ridge, existing certification and independent replay |
| Published-law adaptations | Per-language 16/64 starts, domain/physical checks, direct audit and existing training-only numerical recovery if needed |

The primary warm starts and numerical contracts are imported during planning,
then copied into the execution plan. Source code and input data are copied into
the new run directory. Workers execute that source snapshot and cannot fall
back to live code or upstream campaign paths. Calibration and declared parent
anchors are reused; this is not a from-scratch recalibration campaign.

```bash
fit_module=multilingual_megatron.experiments.thesis.stage1_fit.paper_refit
conda run -n bridge-train env PYTHONPATH=src:. python -m "$fit_module" plan --profile configs/stage1_fit/paper_refit_cpu_otus.json
conda run -n bridge-train env PYTHONPATH=src:. python -m "$fit_module" submit --plan outputs/paper_refit/cpu_v1/plan.json --dry-run
conda run -n bridge-train env PYTHONPATH=src:. python -m "$fit_module" submit --plan outputs/paper_refit/cpu_v1/plan.json --test-only
# This command actually submits jobs; run it only after reviewing the plan.
conda run -n bridge-train env PYTHONPATH=src:. python -m "$fit_module" submit --plan outputs/paper_refit/cpu_v1/plan.json
conda run -n bridge-train env PYTHONPATH=src:. python -m "$fit_module" status --plan outputs/paper_refit/cpu_v1/plan.json --scheduler
```

The full profile prepares 17,609 fitting tasks, 32 certification tasks, and a
separate report job. Four fitting arrays share a **256-core maximum**; numerical
libraries use one thread per task. The reservation ceiling for this plan is
50,687 core-hours, the sum of maximum job durations—not a runtime forecast.
Most of that ceiling comes from preserving M2's exhaustive primary grids.
Preparation and scheduler `--test-only` checks do not launch any fits.

For a smaller first run, `plan --models RN14-stored-reuse --output NEW_DIR`
prepares the unchanged four RN14 fits only. It does not reduce restart counts or
claim reproduction of the full table. Runtime paths and limits stay in the CPU
profile; changing them requires a new plan.

Certification runs after all fitting arrays terminate; reporting follows
certification. Failed or missing cells stay unavailable, and the mean requires
all three primary holdouts. `report/` contains metrics, predictions, main-table
scores, and differences from the saved reference scores. A displayed-precision
match is reported separately from numerical certification; fresh coefficients
are not automatically substituted into the manuscript.

Attempts, submission intents, and reports are create-only. A timed-out or
ambiguous submission is not automatically retried: inspect its saved intent and
scheduler state first. Artifact completion in `status` is distinct from live
scheduler state. Do not manually run `report` before certification finishes;
the scheduled report owns that output directory.

## Code ownership and checks

- `paper_refit.py`: the single CLI and existing public preparation interface.
- `paper_refit_workflow/inputs.py`: standalone inputs, split validation and input bindings.
- `paper_refit_workflow/backend.py`: exact primary contracts and numerical adapters.
- `paper_refit_workflow/runner.py`: source snapshots, CPU task lifecycle, submission/status.
- `paper_refit_workflow/report.py`: certified scoring and reference comparisons.

The numerical adapters call `shared_numerics`, `duration_ablation`, and the
native/repetition kernels directly. New plans copy the required local Python
dependencies rather than the entire fitting package; every copied file is
still hash-bound and checked by workers. The main fitting snapshot imports no
historical campaign launcher. See the
[preservation and appendix inventory](stage1_fit_cleanup.md) for ownership,
retired workflows and historical-source recovery.

This fixed-panel workflow does not repeat model search or change the paper.
Full numerical reproduction remains unverified until fresh cluster fits finish.

Checked on 2026-09-23: 157 focused tests passed; the full plan was prepared at
`outputs/paper_refit/cpu_v1/plan.json`; all six scripts passed Slurm
`--test-only`. Source-snapshot loading and input-contract parity also passed.
No refit jobs were submitted and no saved paper results were replaced.

That prepared plan remains an immutable pre-cleanup artifact. After reviewing
the cleanup, prepare a new plan in a new directory for the next fitting run.

```bash
conda run -n bridge-train env PYTHONPATH=src:.:tests python -m unittest tests.test_stage1_paper_refit tests.test_stage1_paper_refit_execution
```
