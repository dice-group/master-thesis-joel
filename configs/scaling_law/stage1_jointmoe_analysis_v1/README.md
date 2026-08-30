# Stage 1 JointMoE-x1 analysis rerun

This directory binds the clean JointMoE-x1 A-D training rerun to a new,
immutable analytical release. It does not modify or replace the historical
fixed-learning-rate release.

## Confirmatory boundary

- Independent unit: one complete `(ladder, E, K)` training trajectory (64 in
  total). Checkpoints and languages are repeated measurements.
- Primary response: trained-language equal-language ATLAS-Tao
  unigram-adjusted loss.
- Data variable: exact realized target-language exposure `D_t`; actual consumed
  tokens are authoritative for `D_total`.
- Candidate laws: frozen `M0`, `M1`, and `M2` definitions and full start grids.
- Primary selection views: `largest_N_act`, `E32`, and
  `K200_common_languages`. Each fit uses the complement of the held-out whole
  trajectories and scores only its held-out trajectories.
- Selection: paired shared-union bootstrap with the frozen one-standard-error
  rule. All-data fit quality cannot select a law.
- Final refit: only the selected law is refit on all 64 trajectories after the
  primary holdout report is sealed.
- Secondary evidence: lowest-loss, random, terminal-continuation, logical-
  compute generalization, literature-form, D16 resampling, LR, and seed views
  cannot reopen primary model selection.

The B-ladder seed confirmation remains a separate robustness sidecar. The LR
evidence supports JointMoE x1 as the aggregate prescription but does not claim
per-cell, seed-general, compute-optimal, or universally optimal learning rates.

## Bound artifacts

- Release build contract: `release_spec.json`
- Canonical release: `result_analysis/stage1_abcd_jointmoe_x1_v1`
- Fit output: `result_analysis/stage1_scaling_fit_jointmoe_x1_v1`
- Ordinary CPU profile: `configs/stage1_fit/slurm_cpu_otus_jointmoe_x1_v1.json`
- Parallel M1 profile: `configs/stage1_fit/slurm_cpu_otus_jointmoe_x1_m1_parallel_v1.json`
- Heavy M2 profile: `configs/stage1_fit/slurm_cpu_otus_jointmoe_x1_m2_heavy_v1.json`
- Generalization profile:
  `configs/stage1_fit/slurm_cpu_otus_jointmoe_x1_generalization_v1.json`

## Execution order

1. Build and audit the new release; freeze its manifest into a fitter release
   contract and prepare one immutable fit-row snapshot plus holdout/resampling
   manifests.
2. From a clean checkout of the committed fitter source, run the three M0-OLS
   primary folds. Reduce and audit every result.
3. Run M0-Huber, M1-Huber, and M2-Huber stagewise, always binding the exact
   completed parents. Use the heavy profile for M2.
4. Seal the candidate report and apply the paired one-standard-error rule.
5. Run and audit the selected-law all-data chain, D16 refits, and the declared
   secondary/literature/generalization batteries.
6. Regenerate paper artifacts only from the sealed new outputs; preserve the
   release, contracts, manifests, results, reports, code revision, and hashes
   in PC2DATA.

Dirty Git state is recorded, not used as a scheduler gate. Definitive manifests
still require the fitter bytes to exist at their recorded commit. Workers bind
the exact fitter and numerical-environment hashes while ignoring unrelated
later commits or worktree changes; submitting from an immutable clean checkout
also prevents in-place source edits from affecting queued arrays.
