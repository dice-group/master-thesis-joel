# Result analysis

To reproduce every figure, table and number of the thesis, use
[`multilingual_moe/`](multilingual_moe/README.md) (one command, CPU only, about one minute).

For a compact numerical handoff, use `result_analysis/stage1_data_v1/` and the
[parquet package guide](../docs/stage1_data_package.md). All six topic notebooks
load this directory with ordinary `pandas.read_parquet`. The commands below
also accept `--data PATH_TO_PARQUETS` to recompute analyses from these numbers.

Six topic-owned modules serve both the paper and thesis. Each has an editable
`<topic>_results.ipynb`, an in-memory analysis API, and a separate CPU command.
Each can run independently. `mms-reproduce-paper` provides the optional
reviewer smoke/full workflow by calling these same owners.

| Module | Analysis |
|---|---|
| [capacity_response](capacity_response/) | Matched target exposure, coverage gaps, capacity gains and controls |
| [scaling_law_fit](scaling_law_fit/) | Baseline/law RMSE, coefficient replay, composition and ablations |
| [compute_allocation](compute_allocation/) | Observed switches, fixed-M6-ND allocation and policy regret |
| [language_preservation](language_preservation/) | Supported preservation policies and per-language losses |
| [downstream_evaluations](downstream_evaluations/) | Language-balanced benchmark contrasts and answer transitions |
| [routing_analysis](routing_analysis/) | Fixed-cohort routing contrasts and within-checkpoint associations |

See [paper reproduction](../docs/paper_reproduction.md) for input restoration,
current model identities and the distinction between analysis replay and training.

## Run an analysis

Use the pinned CPU environment in `envs/paper-cpu.txt` (or `bridge-train`)
from the source-checkout root. Substitute any module above and
choose a fresh output directory; existing results are not overwritten.

```bash
conda run -n bridge-train env PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m result_analysis.compute_allocation \
  --inputs PATH_TO_VERIFIED_EVIDENCE \
  --output outputs/paper_results/allocation_review
```

The existing local evidence bundle supplies the recorded inputs. It is ignored
data, not part of a fresh clone: copying the code alone is insufficient.
The input inventory is versioned in `configs/result_analysis/stage1_paper_v2.json`;
its checksums describe data, not scientific computation. To prepare a fresh copy
or verify the existing bundle:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.evidence prepare --profile configs/result_analysis/stage1_paper_v2.json --output NEW_EVIDENCE_DIR
conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.evidence verify --inputs PATH_TO_VERIFIED_EVIDENCE
```

Preparation needs the profile's source artifacts; an existing bundle is portable.
Each command records checks, input/output provenance, numerical tables and figures.
No command edits the manuscript or trains a model.

For exploratory analysis, open the topic notebook, load schema-compatible
observations, and edit explicit cohorts/settings. The notebook computes from
inputs; it need not read previously generated result outputs. Record input
provenance and settings with any new results.

## Scientific boundaries

- Languages, layers and checkpoints are not independent training replicates.
- Interpolation support and extrapolations remain explicitly distinguished.
- Scaling-law replay does not rerun the optimizer. RN14 is the proposed law;
  the M6-ND allocation results must not be attributed to RN14.
- Downstream evaluation does not rerun GPU scoring or bootstrap draws.
- Routing recomputes contrasts/associations from saved summaries, not raw-count
  or bootstrap replay. Its count-based API reuses experiment-owned estimators.
- Shared code is limited to evidence I/O, checks, CLI parsing and learning-curve
  mathematics. The six primary commands do not depend on each other's workflows.

## Supplementary analysis ownership

These implementations preserve additional diagnostics from the mixed analysis
package. They are optional and are not prerequisites of the six primary commands.

| Previous source | Current owner |
|---|---|
| `result1_capacity_response/*` | `capacity_response/*` |
| `stage1_multilingual_pressure/derive.py`, `plot.py` | `capacity_response/tables.py`, `figures.py` |
| `allocation.py`, `compute_allocation_review.py` | `compute_allocation/matched_compute.py`, `frontier.py` |
| `smooth_analysis.py` | `compute_allocation/trajectory_analysis.py` plus topic-owned sensitivity functions |
| `smoothing.py` | `learning_curves.py` |
| `joint_story.py` | `compute_allocation/policy_validation.py` |
| `review_breadth_cost.py` | `language_preservation/coverage_cost.py` |
| `reviewer_revision.py` | `study_setup/reviewer_export.py` plus topic-owned diagnostics |
| `stage1_fit/extrapolation_analysis.py` | `scaling_law_fit/residuals.py` |

The supplementary cross-topic reports call those estimators explicitly.
Their saved source-artifact paths remain unchanged; an old directory name in
an input path is not an import of removed code. Raw-input availability must be
checked separately before rerunning a supplementary report.

Two optional CPU analyses also belong to `compute_allocation`:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.compute_allocation.inventory --inputs PATH_TO_VERIFIED_EVIDENCE --output NEW_INVENTORY_DIR
conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.compute_allocation.doubling --config configs/result_analysis/allocation_doubling_v1.json
```

The first checks study geometry and physical training costs. The second compares
size/data doublings from fixed fits, retaining interpolation and extrapolation
labels. Neither is a prerequisite for the six topic commands. See the
[claim-to-analysis map](coverage.md) and [cleanup record](../docs/stage1_repository_cleanup.md).

The mixed `stage_1_main_results.ipynb` is superseded by the topic notebooks and
remains recoverable from Git history. Scientific review notes moved to
`docs/stage1_results_review_2026-09-05.md`,
`docs/stage1_routing_batch_sensitivity_2026-09-08.md`, and
`docs/stage1_routing_repair_audit_2026-09-07.md`.


## Additional release diagnostics

The former `src/.../thesis/stage1_analysis/` implementation and
`stage1_deep_analysis.py` launcher now live entirely in this directory.
Their supplementary diagnostics have these owners:

| Owner | Preserved analyses |
|---|---|
| `capacity_response/release_contrasts.py` | Fixed-budget/exposure contrasts, dense-equivalent capacity, conditional stability, language effects and K1 zero-shot comparisons |
| `scaling_law_fit/release_repetition.py` | Token-repetition diagnostics |
| `routing_analysis/release_diagnostics.py` | Release-table routing distributions, temporal stability and loss associations |
| `study_setup/release_*.py` | Release loading, constants, source inventory, physical accounting and cross-topic reporting |
| `study_setup/deep_analysis.py` | Optional combined release report using those topic-owned implementations |

Run the combined report with:

```bash
PYTHONPATH=src:. conda run -n bridge-train python -m result_analysis.study_setup.deep_analysis --release RELEASE_DIR --output NEW_OUTPUT_DIR
```

This is a measured-observation report for the older release schema; it does
not refit scaling laws and is not required by the six primary paper commands. Its matching rules and output
schema differ from the current topic APIs, so those estimators have not been
silently substituted. Routing diagnostics require validated routing inputs;
moving this code does not certify historical routing data.

The move preserves scientific calculations and existing artifacts. New source
inventories use repository-relative paths and invalidate caches from the old
layout. Recover exact historical source-bound runs at their recorded Git
revision; do not rewrite their hashes to match the new paths.


## Benchmark campaign analysis

`downstream_evaluations/campaign/` owns the completed 508-readout benchmark
campaign's analysis, seed comparisons, reporting, plot data and renderers.
It complements the topic's primary portable replay, which consumes released
observations. The `stage1_benchmarking.jointmoe analyze` and `visualize`
commands delegate to this owner; their CLI arguments remain unchanged.
See [the campaign protocol](../docs/stage1_jointmoe_benchmark.md).

Benchmark execution and score collection remain in the experiment package.
No analysis copies remain there. Existing observations, manifests and figures
are unchanged; new receipts record the relocated implementation paths/hashes.


## Supplementary generators and historical evidence

The primary replay uses saved observations, predictions and summaries.
The generators below rebuild additional upstream summaries and manuscript
exports; they remain necessary even when the primary replay does not import them.

| Owner | Purpose |
|---|---|
| `capacity_response/grid/` | Capacity/coverage contrasts, interaction audits and native learning-curve exports |
| `capacity_response/composition_coverage.py` | Matched-exposure sensitivity across K12 compositions |
| `compute_allocation/review/` | IsoFLOP, matched-parameter, compute-savings and fixed-law frontier diagnostics |
| `downstream_evaluations/endpoints/` | Complete benchmark endpoint, example, score and transfer diagnostics |
| `downstream_evaluations/exposure/` | Benchmark exposure and cohort checks |
| `scaling_law_fit/dependency_replay.py` | Fixed-RN14 comparison using historical estimators |
| `scaling_law_fit/prediction_parity.py` | Held-out loss parity plots |
| `stage1_lr_confirmation_analysis.py`, `stage1_lr_confirmation_panel_statistics.py` | Hash-bound learning-rate evidence; retained at original paths |
| `stage1_l26_e32/` | Independent larger-model prediction checks |

Run these using `PYTHONPATH=src:. python -m result_analysis.<owner>.<module>`.
For example, `python -m result_analysis.downstream_evaluations.endpoints.endpoint_diagnostics --help`.
Always choose a fresh output directory when reproducing historical analyses.

Dated directories now retain reports, protocols, manifests and source snapshots.
Those are evidence, not alternative maintained implementations. Their recorded
input/output paths and hashes are preserved. Historical source-bound replay
requires the recorded revision; current commands produce new source receipts.
See [the relocation and retirement record](cleanup.md) for the full path map.
