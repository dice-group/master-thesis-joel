# Submission cleanup — 25 September 2026

## Current preservation contract

This pass starts at `42d9b3fc537987145d69961c99b0203a1f87895a`.
It changes maintained source, interfaces and documentation only. All existing
result artifacts, including tracked receipts and generated results, stay in
place with unchanged bytes. All four submodule gitlinks stay unchanged.
The older untracking operation described below is complete and is not repeated.

The full 1,250-entry inventory, source hashes, dependency-reference audit and
pre-change test logs are in `outputs/repository_cleanup/submission_20260925/`.
The inventory initially assigns 1,238 entries KEEP, nine CONSOLIDATE and three
ARCHIVE. KEEP is conservative: a dated file is not obsolete when a release,
configuration, scientific test or maintained workflow still depends on it.
Additional changes required by the reviewer interface are recorded in Git.

The existing 195-file input bundle verified before edits. All six primary
replays and the study inventory passed: **845 numerical/population checks**.
Their outputs are in `baseline_replay/` under that directory. The baseline
manifest records every tracked source hash; original inputs are never updated
to make a replay pass. The broader test-suite outcome is reported separately
from successful paper replay.

The pre-change maintained suites ran 895 tests with one error:
`test_tensor_ipc_uses_the_short_temporary_directory` timed out waiting for a
PyTorch data-loader worker after 15 seconds. No scientific assertion failed.
The isolated retry and final suite results are kept beside the original log;
the timeout threshold is not changed as part of cleanup.

### Reviewable batches

1. Record the scientific contract, asset map and complete tracked inventory.
2. Retire proven-unused source; retain referenced historical recovery paths.
3. Add the CPU reviewer command, pinned environment and relevant safeguards.
4. Refresh the experiment registry and document paper versus full-experiment
   reproduction. Correct current entry points rather than historical receipts.
5. Build and test a portable anonymous export in an isolated environment;
   compare numerical outputs and audit preservation before committing.

### Source recovery index

The following source-only retirement candidates were checked against all
tracked text, including configs, tests and manifests. Original versions remain
available at the baseline commit above; no result artifact belongs to this list.

| Source | Decision and replacement |
|---|---|
| `scripts/setup_bridge_train_env.sh` | Retire: no caller; superseded by `scripts/env/create_bridge_train.sh`. |
| `src/multilingual_megatron/experiments/throughput/check_h100_moe_phase01.py` | Retire: June-only diagnostic, referenced only by its dedicated historical test and three historical documents. Current runtime checks use `check_h100_runtime`. |
| `tests/test_h100_moe_phase01_check.py` | Retire with the diagnostic; no maintained scientific assertions are removed. |
| `configs/publication/stage1_reviewer_bundle_v1.json` | Retire: 27 of 49 included paths were absent and targeted an older manuscript. Current export uses the explicit v2 allowlist; verification of old delivered bundles remains supported. |

Recover one file into a **new destination**, for example:

```bash
git show 42d9b3fc:scripts/setup_bridge_train_env.sh > /tmp/historical_setup.sh
```

The notebook generator, K12 migration implementation, benchmark campaign
helpers and source-bound configurations remain: release building, composition
data preparation, and current benchmark execution still use them. Historical
reports retain their original commands; those commands refer to their recorded
revision, not necessarily the current checkout.

The isolated IPC retry exposed a sandbox Unix-socket permission error. It
passed unchanged with local socket permissions (one test, 1.84 seconds).
The minimal Python 3.12 environment also exposed a missing Jinja2 table-rendering
dependency; its version and MarkupSafe are now pinned. With these dependencies,
full CPU replay passes all 845 checks without the training stack.

## Earlier cleanup passes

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
