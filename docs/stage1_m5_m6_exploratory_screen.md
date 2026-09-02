# Stage 1 exploratory M5/M6 composition screen

Status: exploratory screen completed, 2026-08-31. This package is CPU-only,
retrospective, and permanently review-only. It cannot replace registered M2
or turn the already-inspected 64 trajectories into prospective confirmation
evidence.

## Frozen scientific contract

M5 is the 11-parameter M2-KN law with a ridge penalty toward the nested M1
restriction (equal expert-endpoint breadth slopes and zero K-by-N term). M6
keeps those 11 coordinates and adds three bounded,
non-negative composition coordinates:

\[
D_{\mathrm{eff}}=D_t\exp\left[
\eta_f\log(1+D_{\mathrm{family}}/D_t)+
\eta_s\log(1+D_{\mathrm{script}}/D_t)\right],
\]

plus a capacity-side multiplier
\(\exp[\gamma_o\log(1+D_{\mathrm{other}}/
(D_t+D_{\mathrm{family}}+D_{\mathrm{script}}))]\).
Thus M5 has 11 outer nonlinear coordinates and M6 has 14. Both profile the
same three nuisance coefficients per fitted language as the predecessor laws.

The FineWeb2 distribution CSV supplies family labels; production script is
parsed from each exact fit-row language ID and cross-checked against that CSV.
The component builder is loss-blind. `prepare` seals its source, metadata,
row-aligned Parquet snapshot, language sets, and hashes before any fit begins.
The three non-target components are disjoint and the receipt checks rowwise
`D_t + D_family + D_script + D_other = D_total`.

For every model, fold, and lambda, the objective adds

\[
\frac{\lambda J_{M2}}{2}\left[
\left(\frac{\phi_{32}-\phi_1}{0.05}\right)^2+
\left(\frac{\psi_{32}-\psi_1}{0.05}\right)^2+
\left(\frac{\gamma_N}{0.10}\right)^2\right],
\]

where `J_M2` is the official M2 selected training objective for that exact
membership. The locked lambda grid is
`0, 0.01, 0.03, 0.1, 0.3, 1, 3`; every lambda is a separate manifest and may
run concurrently.

Every cell starts from the eight best successful attempts in the historical
exact-fold M2-KN screen result. M5 uses one zero-dimensional extension per
anchor, for 8 starts. M6 crosses each anchor with
`eta_family, eta_script, gamma_other in {0, 0.03, 0.1}`, for 216 starts. Across
three primary folds and seven lambdas this is 42 manifests, 4,704 fits, and
2,352 two-fit CPU tasks. BLAS is fixed to one thread and the profile exposes
high array concurrency so all independent cells can be launched together.

## Screen gate

After reduction, every cell receives a three-start basin audit and one direct
joint audit. A candidate is healthy only when all three folds have three
equivalent basin solutions, resolved direct equivalence, positive decay
exponents, no unexplained boundary contact, and full rank of the shared
prediction Jacobian after scaling every column by its outer-bound width. Rank
uses a relative SVD threshold of `1e-8` and must equal 11 for M5 or 14 for M6.
Lower-bound contacts on M6's three nested-null composition coordinates are
allowed and reported; upper contacts are rejected as non-identification.
The lambda-zero M5 fit must additionally be objective- and prediction-
equivalent to its exact-fold historical M2-KN predecessor at the frozen
`1e-6` relative-objective and `1e-4` absolute-prediction tolerances.

A model/lambda candidate advances only if all three strict conditions hold:

1. observed equal-fold RMSE is below registered M2, `0.05066808`;
2. K200 common-language RMSE is below M1, `0.05441795`;
3. all three numerical audits are healthy.

The paired whole-trajectory one-standard-error table is also reported, but it
does not weaken or replace this dual performance gate. R-squared and fitted
coefficients are descriptive only. Checkpoints and language rows are never
treated as independent replications.

Passing the gate merely authorizes a new, separately frozen
leakage-controlled inner/outer or prospective campaign. This facade does not
emit nested manifests, because their memberships, training-only selection,
and outer-refit lineage must be fixed after exactly one model/lambda form is
known. Failing the gate stops the work and retains M2.

## Observed exploratory result

The 42-cell screen and 84-manifest numerical audit completed on 2026-08-31.
The screen used Slurm jobs `2744962` through `2745003`; the audit used jobs
`2747348` through `2747431`. All 2,352 screen tasks and all 126 audit tasks
were reduced. Twelve of 4,704 individual screen starts made rejected
non-positive-decay domain probes; 4,692 succeeded and every cell retained a
solution. The numerical audit classified 36 of 42 cells healthy. Each of the
six rejected cells failed only the locked three-equivalent-basin requirement;
their direct checks resolved, their prediction Jacobians were full-rank, and
they had no rejected boundary contacts.

Four candidates passed every locked gate: M6 at lambda `0.01`, `0.03`, `0.1`,
and `0.3`. The predefined best passing candidate is **M6 at lambda 0.01**:

| Quantity | Registered comparator | M6 lambda 0.01 | Relative change |
|---|---:|---:|---:|
| Equal-fold RMSE | M2: 0.05066808 | 0.04963129 | -2.05% |
| K200 common-language RMSE | M1: 0.05441795 | 0.05304187 | -2.53% |
| K200 common-language RMSE | M2: 0.05511160 | 0.05304187 | -3.76% |

Its fold RMSE/R-squared values were `0.05794895/0.98748204` on largest-N,
`0.03790306/0.99501095` on E32, and `0.05304187/0.98901431` on K200. All
three numerical audits were healthy. Across those fold-specific fits,
`eta_family` was `0.1113` to `0.1418`, `eta_script` was `0.0109` to `0.0502`,
and `gamma_other` was `0` to `0.00079`; descriptively, the gain is therefore
carried mainly by family/script exposure rather than the remainder-capacity
term.

Unregularized M6 had the lowest raw equal-fold RMSE (`0.04956536`) but failed
the K200 three-basin audit and was ineligible. M5 never passed the combined
gate: weak ridge improved aggregate RMSE without beating M1 on K200, while
stronger ridge beat M1 on K200 but lost the aggregate-M2 gate. Consequently
the result authorizes exactly one separately frozen confirmation design for
M6 lambda `0.01`; it is not itself confirmatory evidence and does not change
the registered M2 conclusion.

The sealed receipts are:

- screen index: `result_analysis/stage1_m5_m6_v1/m5_m6/screen-8b73f5b43c52.json`
  (`8b73f5b43c5209f48fe8fab489c73d1030fe3bf40f95cab4b7c01dd1c93b3049`);
- numerical audit: `result_analysis/stage1_m5_m6_v1/reports/screen_numerical_audit.json`
  (`92bff8922a6beebfc0407584ee7c766b892687f65ef4809776e4a93a4f0cf606`);
- final screen report: `result_analysis/stage1_m5_m6_v1/reports/screen_report.json`
  (`3f11acfaad970548cc57c2d01c7d78b24f44490b3d07fe8711761d6b9fd49de7`).

## CPU runbook

The canonical profile is
`configs/stage1_fit/slurm_cpu_otus_m5_m6_v1.json`; generated output belongs
under the ignored root `result_analysis/stage1_m5_m6_v1/`. The CLI can emit
scripts but has no submission command and never calls `sbatch`.

```bash
PYTHON=/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python
PROFILE=configs/stage1_fit/slurm_cpu_otus_m5_m6_v1.json

env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.m5_m6 inspect --profile "$PROFILE"
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.m5_m6 prepare --profile "$PROFILE"
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.m5_m6 plan-screen --profile "$PROFILE"
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.m5_m6 emit-slurm --index SCREEN_INDEX
```

Submit the 42 emitted scripts through the authorized scheduler workflow. They
have no dependency chain and are safe to launch concurrently. Then run:

```bash
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.m5_m6 status --index SCREEN_INDEX
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.m5_m6 reduce-index --index SCREEN_INDEX
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.m5_m6 plan-audits --screen-index SCREEN_INDEX
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.m5_m6 emit-slurm --index AUDIT_INDEX
```

After the 84 audit scripts complete:

```bash
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.m5_m6 reduce-index --index AUDIT_INDEX
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.m5_m6 audit --screen-index SCREEN_INDEX --audit-index AUDIT_INDEX
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.m5_m6 report --screen-index SCREEN_INDEX --audit SCREEN_AUDIT
```

`emit-slurm` returns `submitted: false`; scheduler job IDs and execution
authorization remain outside this experiment facade.
