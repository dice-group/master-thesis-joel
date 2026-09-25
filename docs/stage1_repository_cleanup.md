# Submission cleanup — 25 September 2026

Baseline: integrated main commit `376e0e8`. The first post-integration pass
removes 22 generated data/downloaded PDF files (21,033,140 bytes) from Git
tracking. Their original local files are unchanged. Each was copied into a
verified archive before untracking; hashes, original paths, source commit and
archive location are recorded in `submission_external_assets.json`.
Two compact immutable analysis reference tables remain tracked.
This reduces the current tracked tree, not existing Git history.

`paper_reproduction.md` is the current restoration/replay guide; onboarding now
separates it from historical release instructions. One notebook-source-string
test was removed; numerical, provenance, population and runtime checks remain.
No training, fitting, scoring or manuscript behavior changed. Benchmark profiles
remain because older campaign and calibration paths still reference them.

The archive is local, not a remote publication. A durable artifact download and
clean-machine restoration check remain submission tasks. Do not remove local
inputs or archived evidence during subsequent source cleanup.

## Earlier branch cleanup record

### Stage 1 cleanup — 2026-09-23

Keep the fixed main-table refit workflow, appendix ablations, six analysis
owners, scientific checks and compact result/evidence notes. Numerical kernels,
datasets, fitted results and manuscript contents are unchanged.

Seven development-history notes were archived; five result/workflow notes
were shortened. Duplicate ownership and notebook-source-string tests were
removed; five unique tests were moved unchanged into their existing owners.
The three checksum-bound expert-transform/coverage-exponent protocol documents
stay unchanged so saved campaign verification continues to work.

## Recovery

- [Initial cleanup archive](../outputs/repo_cleanup_20260923.Wuqlen/pending-files.tar.gz):
  83 pending originals; [38 removed paths](../outputs/repo_cleanup_20260923.Wuqlen/retired-paths.txt).
- [Before-trim archive](../outputs/repo_review_trim_20260923.E2LxTh/before-trim.tar.gz):
  50 staged originals; [removed notes/test file](../outputs/repo_review_trim_20260923.E2LxTh/removed-paths.txt)
  and [checksum](../outputs/repo_review_trim_20260923.E2LxTh/SHA256SUMS).

Both archives were compared with originals before edits. They are local,
Git-ignored backups, not remote storage. Restore into a fresh directory with
`tar -xzf ARCHIVE -C RECOVERY_DIR PATH`; tracked originals also remain in Git.
Saved campaign source snapshots, coefficients and evidence bundles were not changed.

## Verification

191 focused fitting/analysis/publication tests passed after trimming;
five relocated tests are syntax-tree-identical. All 195 current-paper input
files verified; portable/full configuration validation passed.
The preceding cleanup also verified the 32-cell refit input bundle and
[real-data reports](../outputs/paper_results/cleanup_check_20260923.SH1GIp/)
with 9 inventory and 17 scaling-law checks.

The earlier full Stage 1 suite was not green: 538 tests, 2 skips, 7 errors
and 2 failures tied to legacy release/launch/data manifests or a throughput
binding. Affected modules: `test_stage1_fit_data`,
`test_stage1_b_seed_confirmation`, `test_stage1_lr_confirmation_workflow`,
`test_stage1_jointmoe_benchmark`, `test_stage1_jointmoe_benchmark_all_readouts`,
and `test_stage1_l26_e32_production_contract`. Those checks were not removed
or weakened; the full suite was not rerun for this docs/test consolidation.

Staged for review only: no commit, job submission or refit. Prepare a fresh
execution snapshot from the reviewed clean revision before the RN14 pilot.
