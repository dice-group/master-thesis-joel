# Stage 1 A-D Backup and Preservation Plan

Status: Priority 1 archive complete and verified; checkpoint and corpus payloads outstanding
Capacity audit timestamp: 2026-07-30 03:34 CEST
Priority 1 completion date: 2026-07-30
Source checkout:
`/scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study`
Verified Priority 1 archive:
`/pc2/groups/hpc-prf-merlin/joeldag/multilingual-megatron-stage1-ad-2026-07-30/priority1`

## Preservation objective

The Stage 1 A-D study must remain:

1. analyzable from its sealed tabular release;
2. reproducible from exact code, configuration, corpus, and provenance;
3. evaluable from model-only checkpoints;
4. resumable from full model, optimizer, scheduler, and RNG checkpoints; and
5. restorable after loss of the Merlin scratch copy.

No single filesystem can guarantee that data will never be lost. The required
policy is therefore:

- keep the current scratch copy until two verified archives exist;
- use PC2DATA as the first persistent archive;
- obtain a second independent institutional or project-external archive;
- never use a synchronized deletion mirror as the only backup;
- verify content hashes and perform restore tests before deleting a source;
- retain the archive beyond the end of the compute project.

## Active deletion guard

As of 2026-07-31, all eight study-relevant run roots in the checkpoint
registry carry an active `control/checkpoint_preservation.json` lock. Together
those roots contained 926 catalogued checkpoint iterations at the registry
snapshot, including current A/B-v2, all C and D production/recovery state, the
historical A/B pilot, and D/K200 long-horizon attempts.

The Stage-1 workflow executor checks this lock before it verifies prune
evidence, scans checkpoint directories, or calls filesystem deletion. A
present but malformed lock also fails closed. Newly generated C/D manifests
use receipt-only `checkpoint_preserve` barriers and contain no
`checkpoint_prune` action. D storage preflight therefore accounts for
preserving both waves rather than assuming that the first wave is deleted.

Existing sealed launch manifests and checkpoint payloads were not modified.
This guard prevents workflow-driven pruning; it does not replace an independent
backup and cannot prevent manual filesystem removal or scratch-system loss.

## Observed capacity

The live NFS quota view for PC2DATA reported:

| Measurement | Bytes | Binary size |
|---|---:|---:|
| Allocation | 1,099,511,627,776 | 1.000 TiB |
| Used | 146,591,383,552 | 136.524 GiB |
| Available | 952,920,244,224 | 887.476 GiB |

The existing directory under `joeldag` contains 146,580,252,002 apparent bytes
(136.513 GiB). NFS `st_blocks` overstates its accounted size; apparent bytes
match the quota view and are the relevant capacity measure on this export.

The study checkout contains 37,076,789,921,280 bytes (33.721 TiB) under
`outputs`. Copying the complete output tree is not possible with this
allocation and is not the correct preservation boundary.

## Completed Priority 1 archive

Priority 1 preserved the sealed release and analysis, repository/code state,
and raw training, validation, telemetry, Slurm, configuration, and provenance
artifacts. The final manifest contains 67,050 files and symlinks with
51,782,600,639 verified bytes. Destination verification, exclusion checks, and
Git-restore verification all passed.

The archive completion receipt is:

```text
priority1/00_inventory/ARCHIVE_COMPLETE.json
receipt_integrity_sha256=524872da43cb2c0105d091cb29f5d70c7daeec8a79e1a431bd2304d83e1a606a
```

The primary source manifest is:

```text
priority1/00_inventory/source_manifest.jsonl
sha256=0a7c77ef6e6b9642428d19e45d56f91242e4cc38f2a5cced96e249268d8edac9
```

The archive intentionally contains no checkpoint payload files and no bulk
corpus payload files. Those exclusions passed explicit verification. Priority
1 therefore protects the analytical evidence and code state, but it is not yet
a complete recovery archive for training resumption or corpus reconstruction.

## Full-resume checkpoint inventory

The inventory is derived from the sealed
`stage1_abcd_v1/tables/training_jobs.parquet` table and live filesystem
existence checks. A full-resume root includes the final distributed checkpoint,
optimizer state, scheduler/RNG state, tokenizer, run configuration, training
state, metadata, and `latest_checkpointed_iteration.txt`.

| Ladder | Present roots | Role coverage | Apparent bytes | Binary size |
|---|---:|---|---:|---:|
| A | 16 | branch | 72,660,114,984 | 67.670 GiB |
| B | 16 | branch | 217,548,531,456 | 202.608 GiB |
| C | 128 | 112 branch + 16 trunk | 3,941,633,619,888 | 3.585 TiB |
| D | 128 | 112 branch + 16 trunk | 7,532,500,739,216 | 6.851 TiB |
| **Total** | **288** | **256 branch + 32 trunk** | **11,764,343,005,544** | **10.700 TiB** |

This table is the canonical **training-job endpoint** inventory, not an
inventory of every physical checkpoint iteration still on storage. The live
[Stage 1 checkpoint registry](../result_analysis/stage1_checkpoint_registry_20260730/README.md)
also records intermediate trunk recovery checkpoints, one quarantined D
recovery artifact, the historical A/B pilot, and the incomplete D/K200
long-horizon extension. At the 2026-07-30 snapshot, those explicitly relevant
scopes contain 926 physical checkpoint iteration directories with
27,784,556,671,580 apparent bytes (25.270 TiB): 21.135 TiB in current A-D
roots, 3.030 TiB in the historical A/B pilot, and 1.104 TiB in long-horizon
extension attempts. Therefore the 14 TiB target below applies only to the
selected 288 production endpoints and supporting artifacts; it must not be
described as sufficient to preserve every physical checkpoint history.

The release records another 176 checkpoint roots that are absent now:
64 A branches, 80 B branches, 16 A trunks, and 16 B trunks. Their retained
evaluation results remain analyzable, but the missing checkpoint payloads
cannot be backed up and require restoration from another copy or retraining.

Representative distributed-checkpoint samples compressed to approximately
78% of their original size with `zstd -3`. Even if that ratio held globally,
the full checkpoint archive would still be about 8.35 TiB and would not fit.

## Other preservation-critical data

| Artifact class | Observed size | Required treatment |
|---|---:|---|
| Sealed A-D release and analysis tree | 210,458,112 bytes | Copy byte-for-byte and verify the release seal |
| Raw training logs, telemetry, and manifests | 2,285,471,226 bytes | Copy all 1,856 sealed paths |
| Raw validation artifacts | 821,666,768 bytes | Copy all 47,872 unique sealed paths |
| Execution manifests and resolved configurations | 16,956,736 bytes | Copy all 928 verified paths |
| Finalized 32B-token corpus release | 458,545,398,272 bytes | Archive every file losslessly, with original and decompressed hashes |
| Git history | 1,149,597,696 bytes | Preserve repository history and exact revisions |
| Megatron Bridge checkout | 39,789,759,488 bytes | Preserve or recreate from sealed commit plus local-diff proof |
| Research vault | 1,133,568 bytes | Copy in full |

The finalized corpus release contains 400 JSONL files and 203 JSON metadata
files. Four 256 MiB `zstd -3` samples compressed to:

- English: 33.8%;
- Russian: 8.5%;
- Japanese: 6.2%;
- Chinese: 9.1%.

These are estimates, not an archive-size guarantee. Compress each corpus file
independently so one damaged archive does not make the complete corpus
unrestorable.

## Required archive layout

Use a versioned, append-only directory:

```text
/pc2/groups/hpc-prf-merlin/joeldag/
  multilingual-megatron-stage1-ad-2026-07-30/
    priority1/
      00_inventory/
      01_release_and_analysis/
      02_code_configs_and_revisions/
      03_raw_training_validation_and_compute/
    supplements/
      <dated-code-and-result-archive>/
    04_corpus_release_32b_zstd/
    05_checkpoints_model_only/
    06_checkpoints_full_resume/
    07_restore_tests/
```

Each directory must have a machine-readable manifest containing:

- stable artifact identifier;
- source and archive-relative path;
- artifact role and ladder;
- checkpoint job role and training job ID where applicable;
- apparent bytes;
- source SHA-256;
- destination SHA-256;
- copy timestamp;
- verification timestamp and status;
- compression method and decompressed SHA-256 where applicable;
- source release-manifest seal and repository revisions.

Never put host-specific absolute paths in the restoration key. Preserve them as
provenance fields, but restore through archive-relative mappings.

## Next preservation tiers

Priority 1 completed the release, code, metadata, and raw-evidence portion of
the original immediate tier. The following payload work remains:

1. add a verified supplement containing post-Priority-1 commits and the ignored
   post-study code/result archives;
2. preserve the 32 surviving A/B full-resume checkpoints;
3. create and load-test model-only terminal exports where scientifically useful;
4. preserve the finalized corpus release with per-file compressed-stream and
   decompressed-hash verification;
5. obtain sufficient quota before copying selected C/D full-resume checkpoints;
6. create a second administratively independent copy.

Checkpoint metadata indicates that terminal model tensors for the 64
trajectories contain approximately 246,299,410,432 bytes (229.384 GiB) before
export-container overhead. This remains an estimate until model-only exports
are created and verified. Model-only exports support evaluation and downstream
conversion but do not preserve optimizer/scheduler state for exact resumption.

Every new tier must retain at least 15% free-space headroom after transfer and
must be promoted only after manifest and restore verification.

## Full preservation target

To retain:

- all 288 present full-resume checkpoint roots;
- the exact finalized corpus release;
- current code/history;
- raw results, logs, telemetry, evaluation artifacts, and provenance;
- the existing PC2DATA material; and
- at least 20% operational headroom,

request **at least 14 TiB of PC2DATA quota**. A 16-20 TiB allocation is
preferable if Stage 1 extensions will add checkpoints.

Until that capacity is granted, all C/D full-resume roots are under an explicit
deletion hold on scratch. No cleanup manifest may include them.

## Copy and verification protocol

### 1. Freeze and inventory

- Record the A-D release seal, current Git commit, submodule commits, dirty
  diff, and untracked-file inventory.
- Resolve checkpoint roots only from the sealed training-job table.
- Resolve raw artifacts from the sealed artifact tables.
- Reject missing, duplicate, non-absolute, or out-of-prefix paths.
- Record apparent byte count, file count, mode, modification time, and SHA-256.

### 2. Stage without deletion semantics

- Copy into a new `.partial-<timestamp>` destination.
- Use `rsync -aH --partial --partial-dir=.rsync-partial --relative`.
- Do not use `--delete`, `--remove-source-files`, or in-place replacement.
- Copy small evidence first, corpus second, model-only exports third, and full
  checkpoints last.
- Limit concurrency to avoid overloading GPFS and PC2DATA metadata servers.

### 3. Verify

- Compare manifest file count and apparent bytes.
- Recompute destination SHA-256 values.
- For each `.zst` corpus file, run a compressed-stream test and compare the
  decompressed SHA-256 with the original JSONL hash.
- Verify the sealed A-D release manifest independently.
- Load at least one checkpoint for every ladder/expert-count combination.
- Reproduce at least one stored validation-language loss per tested checkpoint.

### 4. Promote atomically

- Write a signed or hash-sealed verification receipt.
- Rename `.partial-<timestamp>` to the final versioned directory only after all
  mandatory checks pass.
- Mark the archive read-only after successful verification.
- Keep the prior archive version; never overwrite it in place.

### 5. Restore drills and monitoring

- Monthly: check quota, manifest presence, and new unarchived checkpoint roots.
- Quarterly: recompute a rotating subset of hashes.
- Before paper submission and project end: perform a complete manifest check.
- Twice yearly: restore one full-resume and one model-only checkpoint into a
  temporary directory and run a load/evaluation smoke test.
- Keep restore receipts under `07_restore_tests/`.

## Second-copy requirement

PC2DATA is persistent and institutionally backed up, while scratch is not.
However, the PC2 terms disclaim liability for user-data integrity and state
that project data is deleted after project termination. Therefore PC2DATA
alone is not a permanent “never lose” guarantee.

Before source cleanup, arrange one additional copy through PC2 archival
storage, institutional research-data storage, or another administratively
independent system. Deposit the small release, code, manifests, and paper-facing
tables in a long-lived research repository where licensing permits; checkpoint
and corpus payloads can remain under controlled institutional storage.

## Decision gate

Priority 1 is complete, but it does not authorize deletion of checkpoints or
the finalized corpus. The next actions, in order, are:

1. seal and verify a supplement for post-Priority-1 repository changes and
   ignored archives;
2. back up the surviving A/B checkpoints within the available allocation;
3. request 14-20 TiB or identify another destination before full C/D
   preservation;
4. preserve and verify the finalized corpus; and
5. establish the independent second copy.

Source checkpoints and the finalized corpus remain under deletion hold until
their own destination manifests and restore receipts pass.
