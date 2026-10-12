# Stage 1 compute accounting — 10 October 2026

## Result and reporting boundary

The verified training allocations for the **101 primary-study trajectories**
(64-grid + 18 seeds + 18 composition + one larger model) consumed
**5,020.103 H100 GPU-hours**, including identified training retries.
This excludes separate validation/evaluation, calibration, historical grids,
and preparatory development. It is a training subtotal, not total study compute.

Across all explicitly attributed campaigns recovered in this audit, the
verified lower bound is **11,654.865 H100 GPU-hours**
and **294.743 A40 GPU-hours**.
These totals cover 6,183 unique physical GPU allocations. Different hardware
hours are reported separately and are not converted to H100 equivalents.
The full research cost remains incomplete: Noctua2 A100 records and some early
experiments/shared allocations are not yet incorporated.

## Campaign breakdown

| Campaign | GPU | Training hours | Evaluation / diagnostics / other hours | Total hours | Allocations |
|---|---|---:|---:|---:|---:|
| Additional training seeds | H100 | 356.26 | 82.81 | 439.07 | 234 |
| Historical A40 benchmarks and calibration | A40 | 0.00 | 294.74 | 294.74 | 1204 |
| Final H100 benchmarks | H100 | 0.00 | 105.77 | 105.77 | 1204 |
| Earlier H100 benchmarks | H100 | 0.00 | 164.31 | 164.31 | 492 |
| H100 benchmark calibration | H100 | 0.00 | 0.23 | 0.23 | 16 |
| Alternative language mixtures | H100 | 386.28 | 176.66 | 562.94 | 288 |
| Composition development checks | H100 | 0.00 | 0.68 | 0.68 | 4 |
| Historical fixed-LR grid | H100 | 3,399.35 | 500.71 | 3,900.05 | 982 |
| Earlier grid development and controls | H100 | 527.79 | 63.13 | 590.92 | 301 |
| Larger model | H100 | 764.41 | 21.25 | 785.66 | 15 |
| Historical larger-model training | H100 | 808.29 | 0.00 | 808.29 | 3 |
| 190M H100 LR screen | H100 | 117.28 | 42.49 | 159.77 | 231 |
| Additional 93M H100 LR screen | H100 | 73.20 | 25.68 | 98.88 | 177 |
| Primary expert-aware-LR grid | H100 | 3,513.15 | 484.75 | 3,997.91 | 964 |
| Routing evaluation and repair | H100 | 0.00 | 40.38 | 40.38 | 68 |

The “other” column includes all measured GPU work assigned to that campaign
that is not marked production training, including validation, calibration,
and recovered auxiliary jobs. It is not a pure evaluation-time measure.
Campaign labels describe provenance; older experiments are not additional
independent replications of the primary results. The appendix reports both the main-study subtotal and the broader audited
lower bounds, as specified below; detailed accounting is retained here.

## Method and checks

- Queried the current Otus Slurm database on 10 October 2026 for the user's
  jobs overlapping 1 May–11 October 2026. The snapshot is the actual retrieval
  time, not a forecast through 11 October.
- GPU-hours = allocated GPU count from `AllocTRES` × `ElapsedRaw` / 3600.
  Counts use total GPUs across all nodes. Queue waiting is excluded; allocation
  startup, checkpointing and other in-allocation overhead are included.
- Used top-level allocation accounting (`sacct -X`), not `.batch`, `.extern`
  or nested `srun` steps. Array task allocations are counted separately;
  verified that no counted parent overlaps counted array children.
- Bound scheduler identities to launch manifests, controller state and retry
  histories, resolved Slurm log filenames, release accounting receipts, and
  benchmark/routing submission receipts. Deduplicated by cluster + job ID.
- Counted shared trunks and cooldown branches once per physical execution;
  never summed per-endpoint attributed costs, which reuse shared prefixes.
- Included identified failed/cancelled/OOM jobs with actual GPU allocation.
  Unresolved scheduler identities are exported, not assumed to have zero cost.
- Reconciled primary-grid training against the retained ledger:
  **3,513.155 H100-hours**, exact agreement.
- Reconciled historical fixed-LR-grid training against its retained ledger:
  **3,399.347778 H100-hours**, exact agreement. Controller state alone initially
  missed superseded attempts; retained release receipts recovered them.
- Every counted allocation was terminal in this snapshot. The procedure is
  read-only with respect to the scheduler and experimental artifacts.

## Missing scope and next steps

1. **Noctua2 A100 learning-rate screen.** The 54 completed experiments are
   documented on `origin/stage1/lr-calibration-v1`, in
   `docs/experiments/stage1_lr_seed_v1_a100_results.md`. The canonical records
   live under `outputs/pipeline_runs/stage1_lr_seed_v1_noctua2_a100_tp4ep2dp1_r3/`
   on Noctua2. The current Otus database lists only Otus and `/scratch-n2` is
   not populated here. Retrieve Noctua2 accounting plus screen/preflight
   submission identities, including failed attempts, before adding A100 hours.
   The historical 1,833.0624 A100-hour figure is a **planning estimate**, not
   measured expenditure; it is deliberately excluded.
2. **Earlier pilots and shared development allocations.** Jobs with related
   names remain outside this total until bound to the Stage 1 paper. Some
   belong to Stage 2 (including later 500-hour L26 cooldown experiments) or
   broader architecture/throughput work. Do not add them indiscriminately.
   `1709` related-name candidates are exported for attribution; name
   matching alone is not evidence of inclusion in this study.
3. **Accounting gaps.** There are 1500 distinct campaign/job references
   absent from the live query. These include stale/replaced or cancelled
   references, potentially never allocated; the count is not a count of
   missing training runs. Resolve recorded nonzero costs before claiming a
   complete project-wide total. All counted totals have positive observed
   allocation evidence independently of these gaps.
4. **CPU work.** Data preparation, fitting, bootstrap analyses and plotting
   CPU-hours are outside this GPU-only audit. Shared interactive GPU jobs may
   also need task-level attribution or explicit exclusion.

## Adopted appendix reporting scope

At the author's request, the appendix reports the **5,918.526
H100 GPU-hour training-and-evaluation subtotal** (rounded to 5,900 in the paper):

- Core training: 5,020.103 hours across 101 trajectories (64 primary-grid,
  18 seed, 18 composition, and one larger-model trajectory).
- Validation-loss evaluation: 752.270 hours from those same campaigns,
  including retained auxiliary validation allocations.
- Final H100 benchmark campaign and its recovery attempts: 105.770 hours.
- Routing diagnostics and their repair attempts: 40.382 hours.

The total is calculated from unrounded values and covers 2,754
unique GPU allocations. Reported component values are rounded independently.
Identified retries are included and shared prefixes counted once. Learning-rate
calibration and earlier exploratory work, including the fixed-LR grid, A100
calibration, and superseded benchmark campaigns, remain excluded. This is not
a claim of complete research expenditure. Historical campaigns remain in the
full audit table above; A100 recovery is not required for this selected subtotal.

The appendix additionally reports the broader audited lower bounds, rounded
to 11,700 H100 GPU-hours and 295 A40 GPU-hours, explicitly inclusive of the
main study. It notes unaccounted exploratory work without naming the excluded
A100 campaign, at the author's request. Exact totals and missing-scope details
remain in this audit.

The statement is in `my_appendix.tex`, Section "Physical Training Costs", under
`external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/`.

## Reproduction artifacts

All paths below are under `outputs/stage1_compute_audit_20261010/`:

- `audit.py`: reconstructs allocation claims and totals from the saved query.
- `report.py`: reconciles retained totals, exports missing-scope candidates,
  and writes this report plus verification metadata.
- `sacct_otus.psv`: immutable query snapshot (includes other projects; filter
  through the evidence-bound job table for paper accounting).
- `jobs.csv`: deduplicated allocation-level evidence for the reported totals.
- `job_claims.csv`: all provenance claims before deduplication.
- `summary.csv`: campaign/role/hardware subtotals.
- `reported_study_jobs.csv`, `reported_study_summary.csv`: exact selected
  allocation set and component totals for the appendix statement.
- `missing_jobs_unique.csv`, `unassigned_related_name_candidates.csv`:
  explicit remaining gaps; neither contributes to the verified total.
- `verification.json`: totals, ledger reconciliation and source checksums.

No experiments were launched or existing results altered. The appendix received
only the scoped compute-accounting statement described above.
