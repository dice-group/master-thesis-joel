# Stage 1 cleanup — 2026-09-23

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

## Non-topic analysis cleanup — 2026-09-24

Removed the obsolete ATLAS-v8 `result_analysis/study_setup/` exporter. Its saved
reviewer manifest and topic-owned diagnostics are unchanged. Moved the A–D
[status](stage1_abcd_analysis_status.md), [report](stage1_abcd_deep_analysis_report.md)
and [interaction findings](stage1_jointmoe_x1_interaction_findings.md) into `docs/`,
with dated scope labels and updated links/registry ownership.

The [local backup](../outputs/analysis_cleanup_20260924.eeEF8B/retired-and-moved.tar.gz)
contains all five originals, verified against Git revision
`090dbd917781e725981c35cf7c70cbc82da8ec2b`. Archive SHA-256:
`21b8e6d77f25650ff78835a8046eaf66f77585cc5cf5425833ac9942352ab67c`.
The archive is ignored, not remote storage; the originals also remain in Git.

Verification: 46 focused tests passed; all 195 paper inputs and five production
LR bindings verified; full repository configuration validation passed. All 59
topic-module files and 44 other retained analysis files are byte-identical to
the preceding revision. Scientific evidence paths and the paper submodule were
not changed by this cleanup.
