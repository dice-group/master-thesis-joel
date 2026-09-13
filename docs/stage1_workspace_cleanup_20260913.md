# Stage 1 workspace cleanup — 13 September 2026

## Final historical archive

The following folders have now been archived and removed from the active tree:

- `result_analysis/stage1_acl_figure_review_20260912/`
- `result_analysis/stage1_naacl_reviews_20260912/`
- `result_analysis/stage1_main8_revision_20260912/`, including its complete
  ignored paper copy, coupling analysis, outputs, patches and receipts.

Archive: `outputs/paper_artifacts/stage1_remaining_archive_20260913T133612Z/`.
Its `historical_files.tar.gz` also preserves the three already-deleted slide
figures (`allocation_summary.pdf`, `prediction_and_limit.pdf`,
`validation_summary.pdf`), recovered from thesis commit
`24e5cfa9c44d9d31047c6c208bf15059fc4dd413`. All 207 file/symlink members were
verified before removing the folders. `manifest.json` records member hashes
and the archive checksum. This is a local archive, not an off-cluster backup.

To restore the eight-page draft and its analysis without overwriting files,
run from the study root:

```bash
tar --extract --gzip --keep-old-files --file=outputs/paper_artifacts/stage1_remaining_archive_20260913T133612Z/historical_files.tar.gz result_analysis/stage1_main8_revision_20260912
```

The earlier counts and locations below describe the initial cleanup snapshot;
this archive supersedes references to those three folders remaining active.

The cleanup separates maintained source/evidence from obsolete previews and regenerable local products. It does not discard the remaining manuscript, analysis implementation, configuration, or test changes merely to obtain an empty Git status.

## Result

| Git status entries (`--porcelain=v1 -uall`) | Before | After |
|---|---:|---:|
| Study repository, including its thesis gitlink | 568 | 119 |
| Thesis subrepository | 47 | 47 |
| Combined entries | 615 | 166 |

- Archived and removed **132 obsolete files**, totaling approximately **204.6 MiB** before compression.
- Excluded **318 retained generated/duplicated files** from Git status using scoped `.gitignore` rules. These files remain locally available; this is not deletion or disk-space recovery.
- Added this cleanup record. No commits, staging changes, Git resets, training launches, or Overleaf synchronization were performed.

## Archived material

- Rejected allocation landscape, preservation, regret, ATLAS-frontier, and optimal-size previews: 52 files, including their dedicated generators.
- Superseded L26 comparison/diagnosis v1: 20 files. Current v2 evidence and the active law-generalization work remain.
- Earlier manuscript rollback/six-page copies: nine files. The latest complete eight-page review copy remains at `result_analysis/stage1_main8_revision_20260912/paper/`, with its existing `revised.pdf`.
- Eight regenerable manuscript layout screenshots.
- Thirty rejected/superseded first-figure, scaling-grid, and compute-layout files. Current Inferno figure generators and source measurements remain.
- Thirteen rejected multiple-baseline parity alternatives. The selected law-only plot and generator remain.

No tracked file was selected for deletion. Before removal, each candidate was checked against its archived state again to prevent deleting a file changed during the audit.

## Maintained work

- All current thesis/presentation changes, their PDF figures, compact tables, and generation scripts.
- The main-result notebook and current compute, benchmark, matched-allocation, D_t, and joint-capacity workflows.
- The [joint interpretation and literature decisions](../result_analysis/stage1_joint_capacity_response_20260912/README.md), including the detailed literature audit and local numerical evidence.
- Composition analysis, compact-law/repetition studies, L26 evaluation/parity/generalization code, their configurations, tests, and status documentation.
- v2 frozen L26 evidence and the complete latest eight-page manuscript review copy.
- Compact JSON receipts and Markdown findings remain visible to Git. Derived CSV/Parquet/PDF/PNG products stay local under the repository's existing generated-artifact policy.

The remaining 166 entries represent retained work for later review/commit; they were not automatically declared obsolete or committed as part of cleanup.

## Backup and recovery

Verified backup directory, relative to the study root:

```text
outputs/paper_artifacts/workspace_cleanup_20260913T101322Z/
```

It contains:

- `pre_cleanup.tar.gz`: 611 file/symlink members, approximately 127.5 MiB compressed. It includes current modified/untracked files from both repositories and all removal candidates.
- `manifest.json`: original Git status, repository HEADs, file hashes/modes/symlink targets, archive hash, and per-file cleanup reasons.
- `study.diff`, `study.index.diff`, `thesis.diff`, `thesis.index.diff`: binary-capable worktree/index snapshots.
- `removal_receipt.json` and `verification.json`: completed cleanup and preservation checks.
- `restore.py`: restores missing archived cleanup files to their original locations, without overwriting existing files or changing Git history/index.

Restore removed files from the repository root with:

```bash
conda run -n bridge-train python outputs/paper_artifacts/workspace_cleanup_20260913T101322Z/restore.py
```

The same environment's explicit Python can be used if the local conda wrapper fails. The restore helper verifies the archive hash and preserves existing files. It does not undo the `.gitignore` or README edits; their original contents are in the archive for selective restoration if desired. The archive is local and ignored by Git, not an off-cluster backup.

## Verification

All 611 archive members were read back and checked against their original SHA-256 or symlink target before deletion. All retained snapshot files matched their original contents immediately after cleanup, excluding the two intentional edits: `.gitignore` and the eight-page review README.

The dependency audit searched 1,252 versionable text/source files across the study and thesis repositories. It found no retained references to the retired allocation directories or L26 v1 paths. The eight-page review README now points to this recovery record for its earlier versions.

Both manuscript versions compiled successfully with cached Tectonic: 40 pages for the maintained manuscript and 39 for the review copy. The latter still starts Limitations on page 9. Neither build has undefined references, missing input files, or overfull boxes; existing underfull-box warnings remain. The default TeX cache is read-only in this sandbox, so verification used a temporary writable copy under `/tmp/stage1-cleanup-tex-cache`, with `XDG_CACHE_HOME` and `XDG_CONFIG_HOME` redirected there. Build results are recorded in the backup verification receipt; generated build files are excluded from source-preservation checks. All 475 other retained snapshot members passed the final integrity check, and thesis Git status is unchanged.
