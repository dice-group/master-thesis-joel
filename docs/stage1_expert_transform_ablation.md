# Expert-count transformation ablation

Status: preparation protocol, not a result. No GPU training, automatic paper-law
replacement, allocation rerun, or significance claim is authorized by this workflow.
Owner: `experiments/scaling/stage1_fit/coverage_laws`; the core pipeline is unchanged.

## Question and fixed comparison

Does JointMoE's transformed expert count improve the current laws under the same
training packets, objective, coefficient constraints, fitting budget and heldouts?

| Role | Raw expert count | Transformed expert count | Shared parameters |
|---|---|---|---|
| Primary paper-law ablation | RN13-psi-tied | RN15-psi-tied-ehat | 13 versus 15 |
| Secondary predictive-leader sensitivity | RN14-stored-reuse | RN16-stored-reuse-ehat | 14 versus 16 |

All have three fitted coefficients per language. The second pair does not enter
paper-law selection. All four laws are freshly fitted; historical scores are
context, not the matched controls. RN13 was the paper candidate when this historical protocol was specified.

## Equation and provenance

JointMoE (arXiv:2502.05172) uses

\[
1/\hat E = 1/[E-1+(1/E_{start}-1/E_{max})^{-1}]+1/E_{max}.
\]

Source: JointMoE, equation `eq:e_transformation` in its TeX source.
Public source: <https://arxiv.org/abs/2502.05172>.

We fit `ell=log(E_start)` and `r=E_start/E_max`, using
`ell in [-log(16),log(16)]`, `r in [0,0.95]`. These are **our declared search
bounds**, not claimed to be JointMoE's original optimizer settings. `r=0` is the
infinite-E_max limit, so `(ell,r)=(0,0)` exactly recovers raw E.

Replace every explicit expert prefactor `E^delta`, `E^omega` with its hat-E
version. Interpolate alpha, beta, phi and psi using

\[
h_{hat}(E)=\frac{\log\hat E(E)-\log\hat E(1)}
                   {\log\hat E(32)-\log\hat E(1)}.
\]

This endpoint parameterization is affine in log(hat E), as in JointMoE, but keeps
the inherited exponent bounds and positivity constraints at actual E=1 and E=32.
It is **not** literal `log(hat E)/log(32)` with unchanged endpoint meanings.
The RN13 psi tie remains. Observed active/stored counts, K, exposure, inventories,
size-data interaction, coverage hinge and repetition kernel remain unchanged.
In particular, stored size is never fabricated from hat E times active size.

The raw coordinate has no fitted saturation parameters. The transformed laws add
two. Small improvements must be weighed against this complexity and weakly
identified shapes; transformed expert count is a hypothesis, not a theorem.

## Frozen fitting and selection

- Inherit all eight folds: four inner views, three main configuration holdouts
  (highest active size, E32, K200), and all-grid for the L26 endpoint forecast.
- Same fold-local calibration, training-only anchors, Huber loss, configuration
  weighting, physical floors, and zero ridge in both arms.
- 48 starts per form/fold, sharded four per CPU job. Shared-coordinate starts are
  matched; transformed starts 0–11 use the exact raw limit, the remaining 36 use
  deterministic loss-blind Sobol shape coordinates. No prior winning fit seeds.
- Keep inherited profiled/direct optimization certification, analytic gradients,
  bound/KKT checks and independent equation replay. A failed fit is missing
  evidence, not a losing model or permission to relax certification.
- Select only the primary RN13 pair on the inherited three configuration-level
  inner folds: minimax ratio to raw RN13, 1% simplicity band and 2% view guards.
  Inner terminal is diagnostic only. Seal selection before outer scoring.
- Publish every paired outcome, including disagreements, all three primary RMSEs,
  arithmetic mean RMSE, and L26 separately. Do not switch the selection based on
  outer performance. Report transform boundary contacts and local geometry.

Known grid and L26 outcomes have informed earlier law development: this is a
developmental robustness ablation, not a new untouched confirmatory experiment.
The independent training unit is a run/configuration, not each checkpoint or
language. L26 has one training run and E=32: it tests larger model/compute scale,
**not E>32 saturation extrapolation**. No bootstrap/significance test is added.

## Prepare, verify, submit, wait

From repository root, with the configured bridge-train environment:

```bash
conda run -n bridge-train env PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -m multilingual_megatron.experiments.scaling.stage1_fit.coverage_laws prepare --profile configs/stage1_fit/expert_transform_v1.json
bash outputs/law_search/expert_transform_v1/verify.sh
bash outputs/law_search/expert_transform_v1/submit.sh --test-only
# Submit only when explicitly requested, from outside an existing allocation:
bash outputs/law_search/expert_transform_v1/submit.sh
bash outputs/law_search/expert_transform_v1/status.sh
```

Preparation is create-only. Use the generated frozen-source wrappers after it;
do not rerun prepare or edit a sealed bundle. Scheduler intents prevent blind
duplicate submission; interrupted/failed jobs need receipt-based reconciliation.
The four-stage dependency chain runs starts, certification, inner selection,
then reporting automatically. Dependencies are afterany so failure receipts remain
visible, but completeness/certification gates prevent silently scoring bad fits.

Planned: 32 fit cells, 384 start shards (1,536 starts), 32 certification tasks,
two analysis jobs, at most 128 single-core jobs concurrently, 4 GiB/job, no GPUs.
Start and certification jobs each have an eight-hour wall cap; analysis two hours.
Worst-case reservation is 3,332 core-hours, **not a runtime estimate**. Queueing,
optimization convergence and certification can still delay completion.

## Evidence and interpretation

All generated data live under ignored `outputs/law_search/expert_transform_v1/`:

- `plan.json`: hashed protocol, source snapshot, input bindings and task graph.
- `submissions/`, `logs/attempts/`, `attempts/`, `results/`: jobs and numerical receipts.
- `selection.json`, `inner_metrics.csv`: sealed inner-only decision.
- `report/paired_ablation.csv`: raw/transformed differences on every inner and
  outer view, primary mean and L26; negative delta favors transformation.
- `report/comparison.csv`, `metrics.csv`, `predictions.parquet`: full score evidence.
- `report/fit_diagnostics.json`: rank, boundary contacts and fitted E_start/E_max;
  E64/E128 coordinate values are unvalidated diagnostics, not predictions tested
  against observations. Per-cell certification receipts include equivalent starts.

If transformed E consistently helps and is stable, consider it for the paper only
after reviewing downstream allocation/composition consequences. If it does not,
the matched result supports raw E's parsimony **within tested support**, not a
claim that saturation never matters. Boundary-hitting or rank-deficient shapes
require qualification; no automatic bounds expansion is planned.

## Parallel execution profile

`configs/stage1_fit/expert_transform_parallel_v1.json` runs one restart per
task instead of four. The four forms, eight folds, 48 starts per form/fold,
equations, bounds, calibration, certification and selection rule are unchanged.
Each restart has an eight-hour cap; concurrency and memory limits are in
the profile. Use a new output directory and do not submit both profiles
for the same intended run.
