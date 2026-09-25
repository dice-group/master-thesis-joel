# Stage 1 fitting cleanup and preservation contract

Baseline: `98fad2d3916124aaf3a077e89836945d5fc830f0` (25 September 2026).
This cleanup changes code ownership and removes closed development workflows.
It does not change equations, objectives, observations, fitted coefficients,
predictions, manuscript contents, or saved source bundles. No jobs are submitted.

## What must remain reproducible

The current paper proposes **RN14-stored-reuse**, not the earlier M6-ND law.
The latter still supplies some allocation results. Keep these identities
separate when reproducing the paper and its appendix.

| Result | Required inputs and retained implementation | Expected outputs |
|---|---|---|
| Main prediction table | `paper_refit_v1.json`, bound observations/exposures/memberships, native-law packets and original training-only calibration; `paper_refit_workflow.inputs`, `paper_refit_workflow.backend` | Certified coefficients and population-matched predictions for eight laws on three primary holdouts |
| Larger L26–E32 comparison | Same eight laws fitted to the full original grid; separately bound L26 observations | Eight all-grid fits and equal-language L26 scores; L26 excluded from coefficient fitting |
| Repetition and stored-size ablations | `coverage_laws` with `law_improvement_round2_v1.json` and `law_improvement_round3_v1.json`; source inventories, actual stored parameters and original calibrations | Per-cell certificates, RMSE tables, predictions and explicit unavailable cells |
| Expert transformation and coverage exponents | `coverage_laws`, `expert_transform*.json`, `coverage_exponents_v1.json`; their bound protocol documents | Matched raw/transformed-E and coverage-exponent comparisons with unchanged parameter counts and selection rules |
| Duration/composition controls | `fit`, `m5_m6_workflow`, `m6_size_duration_workflow`, `duration_ablation`, `m6_null_control`; component exposures and original manifests | Separable/coupled predictions, same-optimizer controls, horizon and language diagnostics |
| Extended published-law comparisons | `atlas_comparison_workflow` numerical kernels, `law_search` and their explicit recovery procedures | Identically scored native/pooled baselines, including failed or unavailable fits |
| Allocation and language preservation | Saved, named fits plus measured curves; `result_analysis.compute_allocation` and `language_preservation` | Supported boundaries, preservation budgets and regret; the existing M6-ND allocation is not silently reassigned to RN14 |
| Historical nested-model development | Original results and source bundles, or the baseline Git revision | The original internal-validation record, without rerunning model selection in the main refit |

The main CLI covers **32 law/fold fits** (eight laws × four fits), not every
appendix analysis. The current inputs expect 26,300 full-grid language rows
from 64 training configurations; primary membership and common-language
restrictions are recorded in `configs/stage1_fit/paper_refit_v1.json`.
Repeated checkpoints are not independent training runs.

Preserve the original parameter bounds, configuration-balanced weights, ridge
settings, training-only starts, Huber thresholds, certification criteria and
independent equation replay. In particular, primary and all-grid native
calibration differ intentionally; RN14 uses zero ridge. No simplified common
optimizer is substituted during cleanup.

## Ownership after cleanup

- `paper_refit.py` is the public CLI; `paper_refit_workflow/inputs.py` owns portable input
  preparation and validation. The backend, runner and report own numerical
  adapters, execution and certified scoring respectively.
- `problems.py` owns fit-problem construction, exposure inventories and design
  count validation. `artifacts.py` owns file bindings and runtime metadata.
- `shared_numerics.py` and `duration_ablation.py` own the existing numerical
  procedures previously embedded in campaign drivers. Historical entrypoints
  reexport these functions without maintaining duplicate bodies.
- `law_search/state.py` and `coverage_laws/state.py` own plan/result validation.
  Workers and reports no longer import launchers just to validate a result.
- Search now lives entirely in `law_search/`, including its equations, replay,
  campaign, driver and recovery tools. `simplification/` owns its model,
  campaign and reporting. Both packages provide `python -m` entry points.
  Imports, new source snapshots, Slurm command paths and the reviewer source
  inventory use the package layout; historical evidence and snapshots retain
  their original paths. Verification: 634 science tests (one optional skip),
  five isolated snapshot CLI checks and all 845 paper replay checks pass.
- `artifacts.py` copies the local import dependencies needed by each
  maintained entrypoint, including deferred imports and package initializers.
  Explicit entrypoints also cover dynamically invoked search commands.
  Existing snapshots are never rewritten. The older checksum-bound
  `workflow_source.py` validator remains byte-identical.
- `result_analysis/scaling_law_fit/residuals.py` owns descriptive residual,
  horizon, matched-size and bootstrap plots/statistics. Fitting certification
  and score validation remain in the fitter. New legacy-workflow archives
  include the relocated analysis source where needed.

Independent equation evaluators remain separate from fitted-model evaluators:
they are numerical checks, not accidental duplicate implementations.

## Retirement and recovery

Only these closed workflow sources and their launcher-specific tests are
retired in this batch:

| Retired implementation | Reason and preservation |
|---|---|
| `m6_nested.py`, `m6_nested_amendment.py`, `m6_nested_amended.py`, `m6_nested_workflow/` | Closed nested-M6 selection and one-off convergence amendment. Current fixed-law fitting does not call these. Original results, manifests and source bundles remain unchanged. |
| `atlas_transfer_continuous.py`, `atlas_transfer_continuous_result.py` | Closed M3/M4 transfer search. The exposure constructor and equation kernels remain because other comparisons use them. Seven exposure/kernel tests move unchanged into `test_stage1_fit_fit.py`. |

The historical `slurm_cpu_otus_m6_nested_v1.json` and
`slurm_cpu_otus_m3_m4_continuous_v1.json` profiles stay as parameter records.
Their launchers and old runbooks refer to the original source revision.
Recover exact historical execution in a separate checkout or from its saved
source bundle; do not update old hashes to match the cleaned checkout.
For example, inspect a retired source with:

```bash
git show 98fad2d3916124aaf3a077e89836945d5fc830f0:src/multilingual_megatron/experiments/thesis/stage1_fit/m6_nested.py
```

The original `campaign`, `interaction*`, M5/M6, repetition and ATLAS numerical
recovery modules are retained where existing consumers or source-identity
contracts require them. A historical name alone is not a deletion criterion.
No result artifact, snapshot, profile or submodule is removed in this batch.

## Verification and next phase

The local audit directory is
`outputs/repository_cleanup/stage1_fit_20260925/` (ignored, not a release).
It records the baseline source revision, hashes of 256 evidence/profile files,
the original bodies of extracted functions, retirement paths and test logs.
The pre-cleanup CPU paper replay passed all 845 checks on 195 released inputs.
Post-cleanup verification is recorded in `verification.json` and the test logs.

Final checks:

- 634 maintained Stage 1 tests complete successfully, with one optional
  released-input smoke skipped; full real-input replay is checked separately.
- All 845 paper replay checks pass. The 77 CSV tables and 12 PNG figures are
  byte-identical to the pre-cleanup replay; all 256 recorded evidence/profile
  hashes remain unchanged.
- All 33 extracted definitions preserve their bodies, apart from one import
  redirected to its new owner. The 12 input-bundle functions, 10 residual
  functions and seven relocated scientific tests also match their originals.
- Fitter Python source decreases from 29,226 to 24,114 lines (112 to 104
  files). The main snapshot contains 42 files rather than the whole package.
- Isolated main, coverage and law-search snapshots import successfully.
  Main shared-law predictions also pass independent equation replay with
  imports of the live repository blocked.
- A fresh 32-fit preview has identical tasks, arrays and numerical contracts
  to the preserved plan. It contains 17,609 fitting and 32 certification tasks;
  script syntax checks pass and nothing is submitted.

The profiles' default `outputs/law_search/` and `outputs/paper_refit/` inputs
are absent from this checkout. Their verified originals still exist in the
`simpler_law/master-thesis-joel` checkout. The audit's
`preserved_refit_input_verification.log` and `preview_profile.json` record the
read-only source locations. Restore/copy the standalone inputs and update the
runtime profile before preparing a production refit; this cleanup leaves the
tracked profiles and their scientific settings unchanged.

Use [paper reproduction](paper_reproduction.md) for cheap saved-evidence replay
and [paper refitting](stage1_paper_refit.md) for the unchanged fitting protocol.
Future refits need a **fresh execution plan and source snapshot** from the
reviewed revision. Do not reuse the pre-cleanup plan to run changed live code.
First review the main/appendix cell inventory and run the CPU preflight; only
then submit the required fixed-law fits. Compare newly certified predictions
with saved references before changing any reported result.

Passing replay and fixture tests validates this cleanup. It does not establish
that full numerical refitting has already reproduced the paper.
