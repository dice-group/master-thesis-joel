# Stage 1 scaling-law fitter

This experiment-layer package implements the frozen D1--D16 Stage 1 contract in
eight reviewable modules. It reads the sealed `stage1_abcd_v1` release and writes
only to a separate output root. D17 is not executable: the literal Joint-MoE fit
still lacks frozen endpoint parameterization, bounds, grid order, and
admissibility constraints.

## Ownership

- `data.py`: immutable rows, exact realized `D_t`, source validation, hashes.
- `fit.py`: M0/M1/M2, trajectory weights, adaptive Huber, variable projection,
  Cartesian starts, bounds, basin audit, and projected/direct equivalence.
- `selection.py`: whole-trajectory folds, shared-union paired one-SE bootstrap,
  and the frozen D16 100-by-51 membership definition.
- `execution.py`: one homogeneous immutable manifest, atomic chunks, resume,
  strict reduction, serial execution, and ordinary CPU Slurm arrays.
- `campaign.py`: the exact three-fold M0-OLS → M0-Huber → M1 → M2 planner and
  its mandatory boundary, warm-start, basin, and direct-joint audit actions.
- `report.py`: concise candidate-selection and execution reports.
- `cli.py`: thin command routing; it never submits Slurm jobs.

## Minimal execution path

Each manifest owns one model/fold/objective/bound-version/replicate and divides
its exact start range into contiguous chunks. A worker writes exactly one
create-only chunk. Resume accepts only a fully validated existing chunk. The
reducer reads only declared chunks, proves exact coverage, rejects malformed or
non-finite results, writes a completeness receipt, and then writes the selected
result. Serial mode uses the same task and reducer functions as the array mode.

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.cli prepare-data --dry-run
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.cli plan-candidate --profile profile.json --input-receipt ROOT/input/input_receipt.json --holdouts ROOT/input/holdouts.json
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.cli run-task --manifest MANIFEST.json
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.cli reduce --manifest MANIFEST.json
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.cli audit --manifest MANIFEST.json
PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_fit.cli emit-slurm --manifest MANIFEST.json
```

Non-dry `prepare-data` writes `input_receipt.json`, `fit_rows.parquet`,
`holdouts.json`, and the frozen 100-by-51 `resampling.json` together.

Candidate selection is the current operational milestone. The selected all-data
fit and D16 refits use the same executor only after the candidate report is
accepted. D17 remains explicitly blocked. Software tests or smoke runs are not
evidence that a definitive fit ran.

The selected all-data refit is planned with `plan-all-data`; post-selection
secondary diagnostics use `plan-secondary` and are written to the separate
`secondary_diagnostics.json` report. The lowest-loss diagnostic always fits the
complete M0/M1/M2 chain. The 100 frozen D16 subsets use `plan-d16` after the
completed index contains the audited all-data M0-OLS and selected-law results.
Each subset recomputes the M0 scale and refits only the selected law from the
all-data basin. The frozen start tiers are 32, 128, 512, then the model's full
grid (with oversized tiers omitted); `audit` emits the next immutable tier only
after a failed convergence, basin, or projected/direct check. The D16 report
records escalations and refuses review-only, un-audited, unanchored, or
membership-mismatched results.
No finalization receipt can be issued while D17 remains blocked by its missing
literal Joint-MoE fitting contract; a sealed, complete D16 campaign is also a
precondition for any future finalization.

The generic `plan` command is intentionally review-only and requires
`--review-only`; a shortened grid can therefore never become a candidate, final,
or D16 report input.
