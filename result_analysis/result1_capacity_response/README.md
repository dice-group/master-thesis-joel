# Result 1 — capacity and multilingual response

Reproduce the observed capacity gains and matched-exposure coverage response.
This command needs no setup-analysis run, fitted law or other result module.
From the repository root:

```bash
conda run -n bridge-train env PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m result_analysis.result1_capacity_response \
  --inputs outputs/paper_results/stage1_v2/evidence \
  --output outputs/paper_results/stage1_v2/my_rerun/result1
```

Choose a fresh output directory; saved evidence/results are never overwritten.
Open [results.ipynb](results.ipynb) and set `OUTPUT` to that directory to inspect
the rerun. Its default is the existing verified `stage1_v2/results/result1`.
The notebook checks input/output hashes before displaying tables and figures;
it does not recompute the analysis. Without IPython it supports headless
print/image-load inspection.

`matched_exposure.py` owns bounded log-D_t interpolation and equal-size
aggregation; `response.py` replays figure query nodes and crossings.
`supporting.py` owns distinct resource/composition populations, and `plots.py`
renders the review figure. No scaling-law fit enters this result.

Inputs: `study/primary_fits/fit_rows.parquet`, figure queries, paper parity
exports, composition observations, resource metadata and sealed routing tables.
The portable input bundle is already prepared here. Its exact source files and
hashes are pinned in [stage1_paper_v2.json](../../configs/result_analysis/stage1_paper_v2.json).
For a new machine, obtain the immutable bundle from the maintainer, or use
`result_analysis.evidence.prepare(profile_path, destination)` with `Path`
arguments and a fresh destination once all declared source artifacts are
available. Cluster locations belong in the profile's `roots`, not this code.
No generated data is included in Git or automatically downloaded.

Outputs: 816 primary contrasts, all six nested expansions, response curves,
native K200 capacity gains at 8B, 2,268 composition/interpolation comparisons,
4,200 resource-expansion contrasts, absolute resource gains, seed summaries,
claims, checks and receipt.

Absolute resource gains preserve 19 historical loss-blind fallback assignments.
The separate common50 expansion analysis instead retains UNKNOWN explicitly.
These grouping conventions are not interchangeable.

Use actual D_t, not D_total/K; omit unsupported points. Raw/adjusted contrasts
must agree. There are 64 trajectories, not 26,300 independent experiments.
Seed controls reaggregate saved matched points; LR and routing tables remain
retained evidence, not raw evaluation replays. The old
`stage1_multilingual_pressure.derive` import remains a thin alias to
`matched_exposure.py`; existing frozen campaign sources are not rewritten.

Focused tests (including the existing matched-exposure fixtures):

```bash
conda run -n bridge-train env PYTHONPATH=src:.:tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m unittest -q tests.test_stage1_capacity_response \
  tests.test_stage1_multilingual_pressure tests.test_stage1_paper_evidence
```

The fixture tests do not need HPC artifacts. Two older release-integration
checks skip explicitly when their sealed release is unavailable.
