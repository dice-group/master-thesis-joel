# Bounded Stage 1 analysis workflow

This experiment-owned workflow tests the approved existing-data saturation
questions without modifying the paper, sealed releases, cached coefficients or
old receipts. The fixed scientific protocol is
[stage1_saturation_protocol.md](stage1_saturation_protocol.md).

## Execute

From the repository root, with the restored JointMoE-x1 analysis bundle:

```bash
conda run --no-capture-output -n bridge-train env PYTHONPATH=src:. \
  python -m multilingual_megatron.experiments.thesis.stage1_saturation \
  --output outputs/analysis/stage1_saturation_20260910_v1 run
```

The command forces one BLAS thread and runs six fits sequentially. It verifies
43 release tables, 221 supplement files and 909 installed transfer files;
executes the frozen-seed/baseline, tied-exponent, cost, benchmark and secondary
analyses; runs focused scientific-contract tests; generates three PDF/SVG figures
and a diagnostic atlas; and records source/input/output hashes. Each of the 294
starts is checkpointed. Failed starts remain failures; no holdout-based retry or
model selection is performed. Budget runtime is local CPU analysis, not training.

Choose a fresh versioned output directory for changed scientific assumptions or
numerical kernels. The same packet can resume incomplete starts. Output must be
under `outputs/analysis/`; no cluster submission or remote mutation is included.
Finalized output hashes are checked before any regeneration; edited outputs
must be preserved in their existing version. Initial input-manifest bindings
cannot be replaced by freshly resealed inputs. Selection is cross-checked against
all recorded attempts, with exactly three projected and one independent-joint
audit, and portable coefficients must equal the selected attempt.

The first-run project numerical implementation was preserved and frozen during
the first sequential worker run, before any numerical implementation change.
Package versions were recorded only at finalization. There is no per-attempt environment
receipt; do not infer historical environment uniformity across future resumes.

Other actions on an existing output:

- `finish`: score completed cells, test, plot, report and seal outputs; no refits.
- `figures`: rebuild figures/report from completed tables, then verify and seal.
- `verify`: read-only input/output hash checks, frozen prediction/score replay,
  exact original-free-model parity, cell/attempt/audit integrity and PDF checks.

## Results and scientific boundaries

The executed 2026-09-10 run lives at
[the versioned report](../outputs/analysis/stage1_saturation_20260910_v1/README.md).
Open the report first, then its three figures and indexed atlas. Exact source
bytes (including uncommitted additions), all attempt outcomes, coefficients,
row-level comparisons, uncertainty exclusions and source locators are retained.

The primary experimental unit is a trajectory, not a language or checkpoint.
Added seeds are separate from the 64-trajectory grid. Models use realized target
exposure and its components, not `D_total/K`. The .001-nat predictive and .01-nat
decision margins are descriptive, not statistical-equivalence tests.
Aggregate parity must not be generalized to every horizon or endpoint. Both
paired local-change tables and the unresolved largest-size terminal failures are
included in the atlas. Benchmark headline consumers explicitly select the
D/32B/seed1234 endpoint even if a larger campaign is later restored.

The equality restriction removes only two expert-dependent coverage slopes;
other expert effects, K main effects, size-data coupling and gamma_n remain.
Original nuisance bounds, objective weights, Huber delta and ridge Q_ref remain
fixed. A selected-fit health failure blocks its heldout scores. A restricted
objective below the archived free optimum triggers a comparability flag rather
than an alleged nested-model superiority result.

GPU-cost frontiers use each endpoint's nonadditive prefix-plus-branch attribution;
only unique physical jobs enter campaign totals. Practical at-most-budget
frontiers may underspend at measured endpoints, unlike the original exact-budget
policy domain. Missing continuations and practical near-ties remain explicit.

The completed longitudinal benchmark campaign must be restored at a documented
locator for that branch to be analyzed. Its absence selects the explicit D/32B
endpoint fallback. No K50 NLL is invented for newly trained K200 languages, no
request-population mismatch is accepted, and no absent gold outcomes are used to
make confidence intervals. The workflow is not a training/corpus reproduction.

Tests are registered in the maintained `stage1_science` suite. Neither this
workflow nor the documentation changes the manuscript or submission status.
