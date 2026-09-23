# Coverage-law fitting and appendix ablations

Use [paper_refit](stage1_paper_refit.md) for the fixed main-table laws.
`stage1_fit.coverage_laws` owns the separate model-form comparisons below.
It reuses the same numerical kernels; no core-pipeline changes are involved.

| Profile under configs/stage1_fit/ | Scope |
|---|---|
| coverage_laws_v1.json | Coverage restrictions and shared-load alternatives |
| law_improvement_round2_v1.json | Stored-size repetition and matched interaction controls |
| law_improvement_round3_v1.json | Simpler stored reuse and combined capacity/repetition forms |
| expert_transform_parallel_v1.json | Raw versus fitted transformed expert count |
| coverage_exponents_v1.json | Size-only, data-only, shared and separate coverage slopes |

The [main-law record](stage1_best_law_handover.md) holds current scores and
fit links. Completed campaign plans/source snapshots remain the exact records
of equations, eligibility, bounds, calibration, seeds, starts and task graphs.
The expert-transform and coverage-exponent protocol documents remain unchanged
because completed plans verify their checksums; they describe preparation-time
roles, not the current paper-law decision.

## Run

Choose a profile and a **new output_root** before preparing another campaign.
Existing output directories are create-only and must not be resubmitted.

```bash
conda run -n bridge-train env PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -m multilingual_megatron.experiments.thesis.stage1_fit.coverage_laws prepare --profile PROFILE.json
bash OUTPUT_ROOT/verify.sh
bash OUTPUT_ROOT/submit.sh --test-only
bash OUTPUT_ROOT/submit.sh
bash OUTPUT_ROOT/status.sh
```

Only the fourth command submits. Use the generated frozen-source wrappers
from outside an allocation. Starts, certification, selection and reporting
run through dependencies; a failed stage is not silently replaced. Resolve
existing submission intents before retries. Runtime resources stay in profiles.

## Scientific checks

- Same fold-local observations, configuration weights and training-only starts;
  outer/L26 responses do not fit coefficients or select within a campaign.
- 48 starts per cell; objective/ridge choices and eligible models follow the
  selected protocol, not a generic override.
- Certification checks physical KKT, profiled/direct objective and prediction
  agreement, restart completeness and independent equation replay.
- Inner selection is sealed before outer scoring. Primary mean averages the
  three RMSEs; all-grid L26 is separate. Missing fits stay missing.
- These are developmental comparisons: earlier outer/L26 outcomes were known.
  Restarts, checkpoints and languages are not independent training replicates.

Each output root contains `plan.json`, `source/`, `results/`,
`selection.json`, `inner_metrics.csv` and `report/`. The report includes
comparison/paired scores, predictions, fit diagnostics and completion status.
Use [expert-transform results](stage1_expert_transform_results.md) and
[coverage-exponent results](stage1_coverage_exponents_results.md) for the
completed appendix findings, not preparation-time status or scheduler logs.
