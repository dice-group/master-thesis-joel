# Stage-1 LR/seed A100 launch plan

Status: submitted as Slurm array 34062931 with a 15-task concurrency cap; the initial six elements are running and the remainder are pending on cluster resources. The final record appended below supersedes earlier historical working notes.

## Operating decision

The campaign will use a dedicated SM80 environment, the immutable Stage-1 corpus only, and receipts produced on Noctua2 A100 hardware. No H100 throughput, memory, overhead, or walltime value is permitted to flow into the A100 runtime.

The initial architecture-B training microbatches are E1=64, E16=64, and E32=32. They are implementation settings, not scientific parameters. They may be reduced only after an A100 OOM receipt, with every affected GBS cell rerun and the amendment recorded.

The dedicated environment builds its CUDA extensions against CUDA 12.6 and Torch 2.6.0+cu126. CPU-safe package checks run during bootstrap; driver-dependent Transformer Engine, Megatron, and ModelOpt imports are proved only inside the A100 health allocation. Optional Mamba/causal extensions are disabled for this architecture-B campaign because B does not use them and their current upstream build is incompatible with Noctua2 glibc 2.28. This changes no model or training semantics.

## Work plan

1. Establish the runtime boundary.
   - Build `/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-stage1-lr-a100` from the repository bootstrap with `TORCH_CUDA_ARCH_LIST=8.0`.
   - Prove CUDA, A100 identity/memory, Torch, Megatron Core/Bridge, Transformer Engine, ModelOpt, and NVRx imports inside a one-GPU Slurm allocation.
2. Recover the immutable corpus before any data-bearing GPU work.
   - Require the original Stage-1 workflow manifest and data seal, then rehash the tokenizer, K1/K12/K200 manifests, validation manifest, and corpus manifest.
   - If the source mount is unavailable to compute nodes, materialize only the 1,012 sealed files at the exact logical paths embedded in the frozen manifests, then hash every copied file once on an A100 and record target identities before the real Megatron reader smoke.
3. Run the bounded training preflight.
   - Run B/E{1,16,32} at GBS{32,64,128}; each cell has 16 warmup plus 32 steady-state iterations on K200, seed 1729, and the historical 2e-4 control.
   - Record finite-loss/gradient health, MoE routing health where applicable, exact checkpoint state, memory peak, and median steady-state tokens/s.
   - Run one English per-language validation smoke at GBS128 for each E value.
4. Finalize the runtime only after every health, data, nine-cell, and three-validation gate passes.
   - Copy all nine measured rates into the runtime, derive conservative training/evaluation allowances from the receipts, calculate a 25% walltime safety margin, and mark `preflight_status=complete`.
   - Generate and validate the deterministic 54-task screen manifest and Slurm array. The array will use at most four one-GPU tasks concurrently.
5. Hold the scientific launch gate.
   - Inspect all exact LRs, seed 1729, K tiers, data hashes, A100 memory, resources, and A100-hour estimate.
   - Leave the generated `sbatch` command as a handoff. Do not submit it, choose an LR winner, commit, or push without explicit approval.

## Immutable-data status

The original sealed Stage-1 workflow was located on the login-visible source mount at `/scratch-otus/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study/outputs/pipeline_runs/h100_ab_v2_k12_fixed_lr_attempt3`. The first allocated reader gate proved that this mount is not visible from A100 compute nodes, so its temporary logical-root alias was moved to the recoverable sibling `h100_ab_v2_k12_fixed_lr_attempt3.source_alias_20260814T1934CEST`.

The exact 1,015 required paths (1,012 sealed data files plus three control files, 181,860,415,195 bytes) were copied with `rsync --checksum --partial --relative` into the original logical root on `/scratch`: `/scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study/outputs/pipeline_runs/h100_ab_v2_k12_fixed_lr_attempt3`. The target launch manifest and original data-seal file match the source SHA-256 values exactly. No corpus content, tokenizer, prefix, validation data, or source manifest was regenerated or modified.

The A100 full-content attestation completed on `n2gpu1213`: it rehashed all 1,012 sealed files against the source seal and recorded target size, inode, mtime, and mode identities in `stage1_a100_content_copy_seal.json`. Lustre `ctime` is deliberately excluded from later identity comparisons because a read-only memory-mapped dataset access changes it; the completed full SHA-256 comparison remains the content-integrity proof. The final immutable-data reader smoke is then rebound to that receipt before training probes are permitted.

## Current bounded-preflight state

- The first real B/E1/GBS32 A100 cell (34061868 on n2gpu1211) stopped before model construction because the then-installed Apex top-level import used list[int] and tuple[...] custom-op annotations unsupported by the pinned Torch 2.6 schema registrar. It was not an OOM, data, throughput, or scientific-design failure; microbatches remain unchanged.
- The direct fused_weight_gradient_mlp_cuda import had passed, but it was insufficient evidence because Megatron Core imports the top-level Apex package. The health gate now requires both imports.
- The recorded compatibility patch changes only those type-annotation spellings to the already imported typing.List and typing.Tuple forms. It preserves the current Apex custom-op path, native kernels, and model semantics.

The A100 repair job is gated on an archive of the pinned source (d15cae24ef94d01db677ca3b45c62d28312e61f5ff2ac4e133ffa6e17ef437d7) because the cached source repository is an incomplete partial clone on compute nodes. A complete new health receipt and targeted tests must pass before any of the nine cells are released.

All nine throughput values and all three validation smokes remain pending.

## Operator commands

The controller added in `stage1_lr_seed.preflight` generates the environment-health job, immutable-data job, nine-cell preflight array, and a fail-closed finalization receipt. Its output paths live under `outputs/pipeline_runs/stage1_lr_seed_v1_noctua2_a100_preflight/`.

```bash
RUNTIME=configs/scaling_law/stage1_lr_seed_v1/workflow_runtime_noctua2_a100.json
DATA_ROOT=/scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study/outputs/pipeline_runs/h100_ab_v2_k12_fixed_lr_attempt3
PYTHON=/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-stage1-lr-a100/bin/python
PREFLIGHT_ROOT=outputs/pipeline_runs/stage1_lr_seed_v1_noctua2_a100_preflight

# Authorized short A100 health job.
PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_lr_seed.preflight health-plan --runtime "$RUNTIME"
sbatch "$PREFLIGHT_ROOT/a100_environment_health.sbatch"
# After Slurm reports COMPLETED:

# Required only when the source mount is not A100-compute-visible: verify the materialized copy once.
PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_lr_seed.preflight content-copy-plan --runtime "$RUNTIME" --data-root "$DATA_ROOT"
sbatch "$PREFLIGHT_ROOT/a100_content_copy_verify.sbatch"
# This signed full-hash attestation updates the runtime to verified_content_copy_distinct_inode.

PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_lr_seed.preflight record-health --runtime "$RUNTIME" --receipt "$PREFLIGHT_ROOT/control/a100_environment_health.json"

# The data job is permitted only after the complete health receipt is recorded.
PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_lr_seed.preflight data-plan --runtime "$RUNTIME" --data-root "$DATA_ROOT"
sbatch "$PREFLIGHT_ROOT/a100_immutable_data_verify.sbatch"
# After the signed Megatron reader receipt is present, generate and validate the bounded preflight.
PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_lr_seed.preflight plan --runtime "$RUNTIME" --data-root "$DATA_ROOT"
PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_lr_seed.preflight validate --manifest "$PREFLIGHT_ROOT/control/a100_preflight_manifest.json"
# Authorized short, serial 9-cell A100 preflight; this is not the 54-task screen.
sbatch "$PREFLIGHT_ROOT/a100_preflight_cells.sbatch"
PYTHONPATH=src:. "$PYTHON" -m multilingual_megatron.experiments.thesis.stage1_lr_seed.preflight finalize --runtime "$RUNTIME" --manifest "$PREFLIGHT_ROOT/control/a100_preflight_manifest.json"
```

The last command only succeeds with all nine cell receipts, three validation-smoke receipts, a complete A100 health receipt, and a complete immutable-data reader receipt. Only then run the existing campaign `plan` and `validate` commands to generate the 54-task screen; leave its generated `sbatch` command unsubmitted pending explicit approval.

## Finalized readiness record (2026-08-15)

This is the current launch record and supersedes the earlier working notes in
this file. The screen is generated but remains unsubmitted pending explicit
user approval.

### Frozen scientific contract

- Architecture B with N_act_nonembed=92,012,544.
- E={1,16,32}; K={1,12,200}; 2B screen; model and data seed 1729.
- Joint-MoE factors {0.25,0.5,1,2,4}, plus the historical 2e-4 control.
- One LR is fixed across K within each (E, policy) family.
- No LR winner was selected and no Megatron-LM/model-semantic patch was made.

### Final A100 runtime

The finalized profile is
configs/scaling_law/stage1_lr_seed_v1/workflow_runtime_noctua2_a100.json.
It uses CUDA 12.6 and
/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-stage1-lr-a100.

Each screen task uses two Noctua2 nodes, four 40-GB A100s per node (eight
A100s), TP=4, 128 CPUs and 450G per node, partition gpu, account
hpc-prf-merlin, 08:00:00 walltime, and serial array concurrency %1. E1 is
EP=1/allgather; E16/E32 are EP=2/alltoall with sequence parallelism. The
global batch divisor is two; E16/E32 expert-data-parallel degree is one after
expert groups form. These are execution settings, not scientific changes.

The walltime is derived only from the target-A100 preflight with a 1.25 safety
factor. No H100 throughput or walltime assumption was used.

### Immutable data

The immutable source is
/scratch-otus/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study/outputs/pipeline_runs/h100_ab_v2_k12_fixed_lr_attempt3.
Because it is not compute-visible on A100 nodes, its sealed content was
copied byte-for-byte, without regeneration or modification, to
/scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study/outputs/pipeline_runs/h100_ab_v2_k12_fixed_lr_attempt3.

The compute-visible copy has 1,012 sealed files and 181,860,415,195 bytes.
The A100 Megatron reader verification passed for tokenizer, K1/K12/K200,
validation, and 400 language prefixes. Critical SHA-256 values are:

| artifact | SHA-256 |
|---|---|
| tokenizer | 54a25a061df0cfba143ca8af3380e4d6c4caccf2ea1c80d25ff011c407c187e8 |
| K1 manifest | 6870c2127c0de4d3167de4b07cbf5e7d21dc2af64a97af8e751a4731ba433b42 |
| K12 manifest | 856766e2ffa776eb251adb8b34bd640900a444d58d2ced645050e5a201e3ffe8 |
| K200 manifest | feb0a43aa5d8b9842d5fb2d3d41924cef5ed6a425c5a8a712522f76ca0a342f6 |
| validation manifest | 36fc7297f091d97992fa2d537b19872e87bfa2db8df6334e1a93165040452e2b |
| corpus manifest | 4ffb120fb52ef81798899f060ed8e825d5df7e0e01ea7dec0e546de1e0f2bd28 |

Signed reader receipt:
outputs/pipeline_runs/stage1_lr_seed_v1_noctua2_a100_preflight_tp4ep2dp1_r3/control/immutable_data_verification.json.

### Completed bounded probes

All cells used B/K200, the 2e-4 control, seed 1729, 16 warmup plus 32
steady-state iterations, and a full-state checkpoint at step 48. Values are
median global tokens/s and peak per-rank allocated/reserved GB.

| E | GBS | MBS | median tokens/s | allocated / reserved GB | validation |
|---:|---:|---:|---:|---:|---|
| 1 | 32 | 16 | 531,085.90 | 7.400 / 8.114 | - |
| 1 | 64 | 32 | 637,975.18 | 13.892 / 15.651 | - |
| 1 | 128 | 64 | 702,704.73 | 26.878 / 30.627 | complete |
| 16 | 32 | 16 | 191,934.40 | 13.807 / 14.024 | - |
| 16 | 64 | 32 | 322,559.37 | 17.798 / 18.130 | - |
| 16 | 128 | 64 | 461,358.68 | 26.255 / 26.971 | complete |
| 32 | 32 | 16 | 123,164.82 | 23.087 / 23.241 | - |
| 32 | 64 | 32 | 224,592.19 | 27.010 / 27.330 | - |
| 32 | 128 | 32 | 333,029.28 | 27.099 / 27.498 | complete |

All nine had finite loss/gradients, no skipped or NaN iterations, and zero
dropped MoE assignments. E32 used the authorized eight-A100 TP=4/EP=2 route.
The only runtime feasibility adaptation is the recorded microbatch schedule;
global batches, optimizer, data, and LR design are frozen.

The first E16/GBS64 attempt hit EADDRINUSE before model initialization. Its
fresh isolated retry (Slurm 34062591) passed and is the receipt used above.
Three wrapper-only retries exited before Python due to export-NIL shell setup;
they created no model/data artifacts.

Preflight manifest:
outputs/pipeline_runs/stage1_lr_seed_v1_noctua2_a100_preflight_tp4ep2dp1_r3/control/a100_preflight_manifest.json

Finalization receipt:
outputs/pipeline_runs/stage1_lr_seed_v1_noctua2_a100_preflight_tp4ep2dp1_r3/control/a100_preflight_finalization.json

preflight_status is complete. The target environment also passed 60 tests in
4.086 seconds: tests.test_stage1_lr_seed_preflight,
tests.test_stage1_lr_seed_campaign, tests.test_per_language_checkpoint_eval,
and tests.test_megatron_bridge_runtime_patches.

### Generated, unsubmitted screen

The planner generated and validated 54 planned-not-submitted 2B tasks:

- manifest: outputs/pipeline_runs/stage1_lr_seed_v1_noctua2_a100_tp4ep2dp1_r3/screen_manifest.json
- array: outputs/pipeline_runs/stage1_lr_seed_v1_noctua2_a100_tp4ep2dp1_r3/screen.sbatch
- manifest SHA-256: 0529795904e2a572f7303d55d09543831a70d3b15b1449d6a1b716add2c092b8
- array SHA-256: b963355ec2096821239145549e707a71a0b565c0078b300f68351af15291e1cb
- estimated A100-hours: 1,833.0624 total (778.0938 training, 1,054.9687 validation).

The manifest fixes both model and data seed to 1729 and contains exactly these
policy peak LRs, each repeated unchanged across K=1,12,200:

| policy | E1 | E16 | E32 |
|---|---:|---:|---:|
| Joint-MoE x0.25 | 0.00038990123492617336 | 0.00019495061746308668 | 0.00016393327537620784 |
| Joint-MoE x0.5 | 0.0007798024698523467 | 0.00038990123492617336 | 0.0003278665507524157 |
| exact Joint-MoE | 0.0015596049397046934 | 0.0007798024698523467 | 0.0006557331015048314 |
| Joint-MoE x2 | 0.003119209879409387 | 0.0015596049397046934 | 0.0013114662030096627 |
| Joint-MoE x4 | 0.006238419758818774 | 0.003119209879409387 | 0.0026229324060193255 |
| historical control | 0.0002 | 0.0002 | 0.0002 |

The exact launch command is intentionally not executed:

~~~bash
sbatch /scratch/hpc-prf-merlin/joel/megatron_bridge/stage1_lr_seed/master-thesis-joel/outputs/pipeline_runs/stage1_lr_seed_v1_noctua2_a100_tp4ep2dp1_r3/screen.sbatch
~~~

Remaining operational risks are queue delay, filesystem variance, and the
data-driven 8-hour/1,833.0624-A100-hour estimates. The serial array is
deliberately conservative. No screen task, commit, or push has been made.
