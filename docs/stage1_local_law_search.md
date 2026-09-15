# Local law-fitting preparation

The approved expanded search is implemented in the separate
[finite-inventory search runbook](stage1_law_search_v1.md). This page documents
the unchanged initial control package, not the expanded campaign's status.

Run from the `feature/simpler_law` repository root. The profile
`configs/stage1_fit/repetition_local_v1.json` owns all cluster paths and runtime
settings. Upstream is input-only; outputs belong under
`outputs/law_search/repetition_local_v1/`. Preparation rejects output paths
outside this workspace or overlapping upstream, including symlink aliases.

This is a prepared starting control/candidate pair, not a newly discovered law
or a completed search. No research-data fit, scheduler submission, or training
is part of preparation. Existing paper/submodule changes are left untouched.

Verified on 2026-09-13: 61 focused tests passed, including actual synthetic
projected/direct optimization. Local and standalone frozen-package verification
both passed for 56 external input bindings. Slurm accepted both generated
scripts with `sbatch --test-only`; this did not submit jobs. The local 14 MiB
package and `readiness.json` are under the output directory above. Its plan
hash is `0a0232378b77bb3c0d166bed467d0e6a5c1afa020fe5852d07849fcc6bffaf20`.

## Frozen first campaign

- Forms: M6-ND-R (shared repetition rate) and M6-ND-RN (size-dependent rate).
  The latter uses `lambda(N) = lambda_0 * (N/1e8)^rho`, with
  `lambda_0 in [0,10]` and `rho in [-2,2]`. Both retain the existing expert,
  coverage, composition and size-duration terms. `rho=0` nests the control;
  `lambda_0=0` nests M6-ND. Useful target exposure uses the existing ATLAS
  saturation function; raw donor composition ratios remain unchanged.
- The corrected JointMoE-x1 release, not the historical default fixed-LR
  release, supplies 26,300 rows across 64 configurations and 400 readouts.
  Preparation validates its release contract and hashes, then checks exact
  equality of canonical fit columns against the paper's shared-law packet.
- Retain the three original whole-configuration folds: largest active size,
  E32, and K200/common-50. Fits use training rows only. Parent regularization,
  Huber scales, remaining bounds and fold memberships are frozen in the plan.
- Starts come from the existing training-only v1 M6-ND-R fits. RN uses rho
  starts `{-1,0,1}`; the control uses rate multipliers `{0.5,1,2}`. Select starts
  by training objective only. There is no test-based law selector.
- Budget: 18 single-CPU fit starts plus six single-CPU direct audits,
  30 minutes each, at most eight concurrent tasks: **12 core-hours maximum**.
  No automatic retry. Optimizer: SLSQP with `ftol=1e-12`, `maxiter=4000`;
  positive capacity exponents, existing KKT and direct-fit checks retained.
- Freeze all nine shared controls and 42 certified literature variants.
  Preserve the 11 unresolved literature variants in the status ledger.
  Endpoint domain-invalid variants retain incomplete scores; no clipping or
  removal of individual language rows is allowed.
- Primary metric: configuration-balanced RMSE for grid folds, equal-language
  RMSE for L26; also report MAE, signed bias and full prediction coverage.
  Improvements must exceed `1e-6` nats. The three fold-specific L26 forecasts
  have 200, 200 and 50 languages and remain separate comparisons of one run.
- The internal folds and L26 endpoint are already inspected development data.
  A six-case win does not complete secondary validation, matched-pooling and
  all-grid comparisons, training-only form selection or prospective confirmation.
  The earlier RN exponent contacts its upper bound; this preparation does not
  expand that bound or remove this limitation.

Any new candidate equation, bound or selection procedure requires a separately
versioned protocol/profile and a fresh output directory before fitting. The
frozen source snapshot is never edited to change an existing campaign.

## Commands

Use the explicit environment prefix: the short `-n bridge-train` lookup fails
in this agent environment. Pytest is unnecessary for these unittest checks.

```bash
conda run -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m unittest tests.test_stage1_repetition tests.test_stage1_fit_fit \
    tests.test_stage1_fit_execution_smoke tests.test_stage1_m6_size_duration tests.test_stage1_atlas_full

conda run -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m multilingual_megatron.experiments.thesis.stage1_fit.repetition_campaign \
    prepare --profile configs/stage1_fit/repetition_local_v1.json

conda run -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m multilingual_megatron.experiments.thesis.stage1_fit.repetition_campaign \
    verify --plan outputs/law_search/repetition_local_v1/plan.json
```

Preparation is create-only: once the plan exists, use `verify`, not `prepare`.
It freezes source bytes, input hashes, baseline identities, output paths, the
command, both checkout commits and dirty status, and numerical runtime versions.
Workers execute the frozen local source. The generated `fit.sbatch` and
`audit.sbatch` are syntax-checked but not submitted. Audit jobs must follow
complete fit receipts; reporting follows all audits. Real-data optimization
requires a CPU Slurm allocation. Synthetic tests exercise real projected and
direct optimization on constructed observations without cluster resources.

The broad historical data tests still assume a locally restored historical
release; the new campaign instead verifies the explicit corrected upstream
release. Do not bypass hashes or silently substitute one release for another.

## Imported source provenance

Imported on 2026-09-13 from upstream commit
`975ab3136622fb07574a478403379f4a008bf626` (dirty checkout). Paths are relative to
`src/multilingual_megatron/experiments/thesis/stage1_fit/`, except the test.
These SHA-256 values identify the consumed upstream bytes before local changes:

| File | SHA-256 |
|---|---|
| repetition_model.py | `8b4460cc2693ccccdc41d96c2f508df3564ca8b761abc971a0c1e0605a18d4c7` |
| repetition_campaign.py | `2bef27a2ed81f8573a882e79ef9b7723a861fa5bd6c43495e4312998100c574c` |
| repetition_reporting.py | `748cd5856ec0d7fea95834929090f57b83a43201d633bd35096cd0ff02695300` |
| tests/test_stage1_repetition.py | `2c4f9794bd245c6cc23509bde29fb73524005e55abef2d593c745dc344ac5be0` |

Local additions cover protected output paths, full consumed-input bindings,
corrected-release parity, explicit runtime binding, read-only verification, and
synthetic optimization tests. Numerical model and scoring equations are unchanged.
