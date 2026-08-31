# Stage 1 continuous M3/M4 internal-validation runbook

Status: primary screen executed, stopped before nested validation, 2026-08-31.
This is a CPU-only, post-registration development package. It cannot replace
registered M2 or
support a prospective-confirmation claim from the existing 64 trajectories.

## Frozen scientific contract

The registered M2 law, adjusted-loss outcome, trajectory weights, language
nuisance coefficients, adaptive Huber rule, and memberships are unchanged.
Only its target-language exposure coordinate is extended:

\[
D_{\mathrm{eff}}^{M3}=D_t+\tau_o(D_{\mathrm{transfer}}+D_{\mathrm{other}}),
\]

\[
D_{\mathrm{eff}}^{M4}=D_t+\tau_TD_{\mathrm{transfer}}+\tau_oD_{\mathrm{other}}.
\]

`D_transfer` is the cumulative exposure from the fixed three most highly
co-sampled non-target languages. The ranking is computed once from normalized
sampling exposure, without loss values, family labels, or held-out outcomes.
The component receipt proves rowwise
`D_t + D_transfer + D_other = D_total` and seals the donor sets and Parquet
file before fitting.

M2 has ten nonlinear shared coordinates, M3 eleven, and M4 twelve. Each law
also profiles the same three nuisance coefficients per fitted language; those
do not enlarge the outer nonlinear search. The optimizer uses
`u = tau / 0.03` on `[0,1]`. A zero weight is an admissible nested null. One
predeclared upper expansion to physical `tau=0.1` is allowed after an upper
boundary contact; a second contact is non-identification.

Every fit begins from eight retained, audited M2 basin coordinates. All ten
M2 coordinates are then reoptimized:

- M3: `8 x {0, 0.003, 0.03}` = 24 starts;
- M4: `8 x {0, 0.003, 0.03}^2` = 72 starts;
- unresolved fits: deterministic 128-start, then 512-start escalation.

## Evidence sequence

1. Fit both M3 and M4 on the frozen largest-Nact, E32, and K200 common-language
   development folds.
2. Run three-start basin and projected/direct audits. Require three equivalent
   solutions, relative objective difference at most `1e-6`, maximum prediction
   difference at most `1e-4`, positive decay exponents, and no unexplained
   boundary contact.
3. Apply the existing paired 10,000-bootstrap whole-trajectory one-standard-
   error selector in simplicity order M2, M3, M4.
4. Advance exactly one winner only if it beats M1 on every fold, beats M1 and
   M2 on K200, improves aggregate RMSE over registered M2 and exploratory
   M2-KN, and passes all numerical audits.
5. Compare only that frozen form against M2 inside the existing four outer
   ladder loops. Each loop selects M2 or the winner on its three inner axes
   without reading the outer ladder, then refits the selected law on all outer
   training trajectories.
6. Nominate the winner for a later prospective panel only if it is selected in
   at least three of four loops, lowers outer aggregate RMSE, and the paired
   90th percentile of `RMSE(procedure) - RMSE(M2)` is below zero.

RMSE is the selector. R-squared, fitted transfer weights, and parameter counts
are reported descriptively in the ATLAS-style tables. Checkpoints and language
rows are never treated as independent replications; resampling is over whole
training trajectories.

The nested M0 scale results and M2 comparators are reused from the completed
M2-K campaign only after exact input and membership hashes match. This avoids
recomputing an unchanged comparator while retaining its original provenance.

## CPU runner

The profile is
`configs/stage1_fit/slurm_cpu_otus_m3_m4_continuous_v1.json`; outputs go to the
ignored, versioned root `result_analysis/stage1_m3_m4_continuous_v1/`.
The CLI never calls `sbatch`.

```bash
PYTHON=/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python
PROFILE=configs/stage1_fit/slurm_cpu_otus_m3_m4_continuous_v1.json

env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_transfer_continuous inspect --profile "$PROFILE"
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_transfer_continuous prepare --profile "$PROFILE"
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_transfer_continuous plan-primary --profile "$PROFILE"
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_transfer_continuous emit-slurm --index PRIMARY_INDEX
```

After authorized CPU execution, use `status` and `reduce-index`, then:

```bash
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_transfer_continuous plan-audits --index PRIMARY_INDEX
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_transfer_continuous audit --index PRIMARY_INDEX --audit-index PRIMARY_AUDIT_INDEX
```

`atlas_transfer_continuous` is the only maintained CLI. Its `primary-report`
command dispatches both the fully identified path and the registered terminal
case where M4 reaches its expanded transfer cap. No result-specific CLI or
dirty-worktree loader is part of the maintained workflow.

If the audit returns `needs_escalation`, run `plan-adaptive`, execute and audit
the returned replacement index, and repeat at most through 512 starts. Once
the audit is complete, create `primary-report`. A failing primary gate stops
the workflow and retains M2. A pass unlocks:

```text
plan-inner -> execute/reduce -> plan-audits -> execute/reduce -> audit
-> inner-report -> plan-outer -> execute/reduce -> plan-audits
-> execute/reduce -> audit -> final-report
```

The base primary workload is 288 starts in 24 Slurm array tasks at chunk size
12. Nested inner work is 288 starts for M3 or 864 for M4. Outer work is at most
96 starts for M3 or 288 for M4, and is smaller when an inner loop retains M2.
No GPU job, fresh training trajectory, or scheduler submission belongs to this
package.

## Executed primary outcome

All six initial fits and twelve initial audits completed. M3 passed its
24-start, three-basin, and direct-equivalence checks on all folds. M4 contacted
the initial transfer-weight cap on all folds, so the registered adaptive step
expanded that cap once and ran 128 starts per fold. All 128 starts succeeded,
but every M4 fit again selected the expanded physical cap
`tau_transfer=0.1`. This is the frozen non-identification condition; the
512-start tier cannot identify a parameter whose optimum remains outside the
registered bound and was therefore not run.

Among identified models, paired one-SE selection retained M2. Equal-fold RMSE
was `0.05066808` for M2 and `0.05684604` for M3. M3 was slightly better on the
largest-Nact and E32 folds, but its K200 RMSE was `0.07379987` versus
`0.05511160` for M2. It therefore failed every performance gate that depended
on aggregate or K200 generalization. No nested job was planned or submitted.

The sealed historical report is
`result_analysis/stage1_m3_m4_continuous_v1/reports/continuous_primary_identified-d037083da0bd.json`.
M4's boundary-constrained metrics are retained there only as invalid
descriptive diagnostics and are excluded from selection.

For a clean rerun, the same terminal decision contract is evaluated through
the canonical facade after reducing and auditing its newly frozen manifests:

```bash
env PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_fit.atlas_transfer_continuous \
  primary-report --index PRIMARY_INDEX --audit PRIMARY_AUDIT
```

The existing manifests, results, receipts, and reports were not regenerated
during the later engineering cleanup. Their embedded seals remain the evidence
for the numbers below; a new run must use a distinct output root.

## Expanded fixed-transfer M4 diagnostic

The post-primary fixed-`tau_transfer` profile was completed on 2026-08-31.
It is permanently review-only because all three held-out folds had already
been inspected. Fourteen fixed values from `0.1` through `3.0` were evaluated
on each fold. The initial eight-start screen completed 336/336 fits but was
numerically unresolved. The registered diagnostic tier then expanded the
remaining `tau_other` upper bound once, from `0.03` to `0.1`, and evaluated 32
starts per cell: 42 cells, 1,344 successful fits in 672 two-fit Slurm tasks,
with zero optimizer or scheduler failures. The expanded tier consumed
`80854.85` optimizer-seconds (`22.46` core-hours); together with the initial
screen the profile used `28.66` optimizer core-hours.

For each held-out fold, `tau_transfer` was selected only by the corresponding
training objective. This selected `0.5` for largest-Nact, `0.4` for E32, and
`0.32` for K200. The equal-fold RMSE was `0.04794254`, which is 5.38% below
registered M2 (`0.05066808`) and 4.36% below exploratory M2-KN (`0.05012777`).
However, the largest-Nact selected cell put `tau_other` exactly at the expanded
cap and is non-identified. More importantly, the K200 training-selected RMSE
was `0.05735739`, 4.07% worse than M2 (`0.05511160`) and also worse than M1
(`0.05441795`). M4 therefore fails the confirmatory K200 and numerical gates;
no candidate is frozen and M2 remains the retained law.

The best inspected K200 value was `0.05254563` at `tau_transfer=0.5`, but this
is a post-hoc held-out minimum and its `tau_other=0.1` is again at the expanded
cap. It is evidence of a potentially useful interaction direction, not valid
confirmation or a basis for reporting M4 as the winner.

The sealed report and human-readable table are:

- `result_analysis/stage1_m4_tau_profile_expanded_v1/reports/expanded-profile-7810103036c4.json`
- `result_analysis/stage1_m4_tau_profile_expanded_v1/reports/expanded-profile-7810103036c4.md`

The report SHA-256 is
`e7f5483cf6410aa07e7bd24c8ee85baefd137a06023c1543a540f4c735d288fb`.

## Engineering ownership

The maintained implementation follows `docs/engineering_contract.md`:

- `atlas_exposure.py` owns only deterministic exposure-component construction;
- `fit.py`, `execution.py`, and `campaign.py` own shared M3/M4 model,
  execution, and prediction contracts used by every Stage 1 fit path;
- `atlas_transfer_continuous.py` is the sole M3/M4 campaign CLI;
- `atlas_transfer_continuous_result.py` is a report-owned helper invoked by
  that facade only when the registered second-cap stop occurs.

The earlier fixed-variant sidecar and the one-off fixed-transfer diagnostic
runners are superseded and are not maintained. Their local generated roots
remain ignored only to prevent historical artifacts from entering Git; the
sealed reports and the tables above retain their durable scientific outcome.
All maintained configs contain cluster/runtime values, while Python modules
contain no account, partition, executable, or local output defaults.
