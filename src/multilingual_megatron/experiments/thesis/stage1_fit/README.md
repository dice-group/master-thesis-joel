# Stage 1 scaling-law fitting

This experiment package owns scaling-law equations, fitting, certification and
CPU execution. Post-fit scientific analysis belongs to
[`result_analysis`](../../../../../result_analysis/README.md).
It does not modify the training pipeline or regenerate observations.

## Start here

Use **`stage1_fit.paper_refit`** for the current eight-law main-table panel and
its separate L26–E32 comparison. It prepares portable inputs, copies the
required fitting source, and delegates to the original numerical procedures.
See [scope, settings and commands](../../../../../docs/stage1_paper_refit.md).

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.paper_refit --help
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.paper_refit prepare --profile configs/stage1_fit/paper_refit_v1.json --output NEW_INPUT_DIR
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.paper_refit verify --manifest NEW_INPUT_DIR/manifest.json
```

Preparation never fits coefficients or submits jobs. Use new directories for
new inputs and execution plans; saved artifacts and source snapshots are
immutable. The main refit comprises 32 law/fold fits, not all appendix analyses.
The [preservation contract](../../../../../docs/stage1_fit_cleanup.md) maps the
remaining evidence to its implementation and profiles.

For inexpensive reproduction from saved observations and coefficients, use
[paper replay](../../../../../docs/paper_reproduction.md), not the optimizer.

## Code ownership

| Owner | Responsibility |
|---|---|
| `paper_refit.py` | Public CLI and compatibility exports |
| `paper_refit_workflow/inputs.py` | Portable data bundle, membership checks, independent training/evaluation reads |
| `paper_refit_workflow/backend.py` | Exact primary/all-grid numerical adapters and imported training-only starts |
| `paper_refit_workflow/runner.py` | Source snapshot, CPU task lifecycle, submission and status |
| `paper_refit_workflow/report.py` | Certified, population-matched scoring and saved-reference comparison |
| `law_search/__main__.py`, `law_search/driver.py` | Search CLI and declared task-graph entry points |
| `law_search/` | Search-plan validation, bounded workers, selection/reporting, and independent reproduction |
| `simplification/` | Compact-law equations, campaign execution and reporting |
| `data.py`, `selection.py` | Immutable observations, realized exposure, whole-configuration splits and weighting |
| `fit.py` | Original equations, bounded variable projection, Huber loss, derivatives and solver checks |
| `problems.py`, `artifacts.py` | Fit-problem/count validation and bound-file/runtime metadata |
| `shared_numerics.py` | Shared-law multistarts and independent certification |
| `duration_ablation.py`, `m6_size_duration_workflow/model.py` | Fixed duration restrictions and numerical profiles |
| `execution.py` | Existing immutable manifests, chunk coverage and numerical result serialization |
| `scoring.py` | Prediction membership, equation replay and balanced fit scores |
| `workflow_source.py` | Unchanged legacy source-bundle validator |

Independent equation replay is deliberately separate from the implementation
used during fitting. Preserve these checks, along with each protocol's bounds,
weights, Huber calibration, regularization, starts and numerical tolerances.
Calibration differences between primary and all-grid fits are intentional.

## Appendix and development workflows

These remain separate from the fixed main-table refit because their questions,
models or numerical contracts differ. Do not replace them with the nearest
main-table fit and label the result equivalent.

| Workflow | Entry point / reference |
|---|---|
| Composition-free, stored-reuse and repetition ablations | `coverage_laws`; [runbook](../../../../../docs/stage1_coverage_laws_v1.md) and [current law record](../../../../../docs/stage1_best_law_handover.md) |
| Expert-coordinate ablation | `coverage_laws`; [protocol](../../../../../docs/stage1_expert_transform_ablation.md) |
| Coverage-exponent ablations | `coverage_laws`; [protocol](../../../../../docs/stage1_coverage_exponents_protocol.md) |
| Finite-inventory search and broader matched baselines | `law_search`; [runbook](../../../../../docs/stage1_law_search_v1.md) |
| Full native ATLAS/JointMoE comparisons | `atlas_comparison_workflow` model, numerical and recovery modules |
| Duration/composition evidence and controls | `m5_m6_workflow`, `m6_size_duration_workflow`, `size_duration_ablations`, `m6_null_control` |
| Earlier repetition and simplification controls | `repetition_model`, `nd_coupling`, `simplification`; [local runbook](../../../../../docs/stage1_local_law_search.md) |

Within `coverage_laws`, `contracts` defines forms and comparisons, `model` and
`numerics` fit them, `replay` independently checks predictions, `state` validates
bound plans/results, and `campaign` handles execution. Reporting cannot treat
missing certification as a poor baseline score.

The search package owns `protocol`, `data`, `model`, `replay`, `state`,
`worker`, `reporting`, and `reproduction`.
`law_search/driver.py` handles the declared task graph;
recovery/follow-up modules are explicit opt-in procedures, not automatic retries.
Runtime paths, accounts, partitions and limits belong in named profiles.
Run search with `python -m multilingual_megatron.experiments.thesis.stage1_fit.law_search`
and simplification with `python -m multilingual_megatron.experiments.thesis.stage1_fit.simplification`.
Search driver, recovery and ATLAS follow-up commands now use
`law_search.driver`, `law_search.recovery` and `law_search.atlas_followup`.
Historical prepared runs keep their original source snapshots and commands.
The remaining top-level modules include public commands, shared numerical
contracts, and historically source-bound workflows. Moving those requires a
separate compatibility and evidence-binding review.

`extrapolation_diagnostics` collects source-validated prediction rows;
`result_analysis.scaling_law_fit.residuals` calculates descriptive statistics
and plots. New source archives include the relocated implementation.

## Historical execution

The nested-M6 selection/amendment workflows and continuous M3/M4 transfer
launchers are retired. Their results, source snapshots and parameter profiles
remain unchanged. Their old runbooks require the source revision recorded in
[the recovery index](../../../../../docs/stage1_fit_cleanup.md#retirement-and-recovery).
Do not update an old manifest's hashes to make it accept current code.

Earlier retired scheduler profiles (`slurm_cpu_otus.json`,
`slurm_cpu_otus_generalization_v1.json`, `slurm_cpu_otus_m2_heavy.json`,
`slurm_cpu_otus_m15_interaction_ablation_v1.json`,
`slurm_cpu_otus_m2_k_interaction_v1.json`, and
`slurm_cpu_otus_audit_amendment.json`) remain recoverable at
`46775d9a23bc6b6934ebce0cd5180b4de832ef5c`.
The pre-cleanup README and full historical commands remain in Git at
`98fad2d3916124aaf3a077e89836945d5fc830f0`.

Keep older numerical adapters used by saved comparisons and source-identity
contracts. Their historical names do not make them interchangeable or obsolete.

## Checks

The maintained science suite is `tests/suites/stage1_science.txt`. For a focused
CPU check of the main refit and its mathematical dependencies:

```bash
conda run -n bridge-train env PYTHONPATH=src:.:tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m unittest tests.test_stage1_paper_refit tests.test_stage1_paper_refit_execution \
  tests.test_stage1_fit_fit tests.test_stage1_coverage_laws tests.test_stage1_law_search \
  tests.test_stage1_size_duration_ablations
```

These tests cover numerical limits/gradients, data and split parity, source
isolation, strict certification, missing results and submission safety. They do
not launch cluster jobs or establish full real-data optimizer reproduction.
