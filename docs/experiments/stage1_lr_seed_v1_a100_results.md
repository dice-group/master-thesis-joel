# Stage-1 LR/seed A100 results record

Date: 2026-08-17
Branch: `stage1/lr-calibration-v1`
Scientific phase: 2B screen, development seed 1729

## Completion

The repaired campaign has 54/54 complete task receipts. Every trunk and branch
result is complete, every training-health segment is `ok`, and the final
checkpoint step is 13,734 for all 54 tasks. Completion, validation, and
evaluation-artifact hashes are present for every receipt. The collector reports
`status=complete`, `completed_tasks=54`, `missing_task_ids=[]`, and
`automatic_promotion=false`.

Canonical artifacts (kept in the local, ignored `outputs/` tree) are:

- Manifest: `outputs/pipeline_runs/stage1_lr_seed_v1_noctua2_a100_tp4ep2dp1_r3/screen_manifest.json`
- Collection: `outputs/pipeline_runs/stage1_lr_seed_v1_noctua2_a100_tp4ep2dp1_r3/control/screen_collection.json`
- A100 preflight finalization:
  `outputs/pipeline_runs/stage1_lr_seed_v1_noctua2_a100_preflight_tp4ep2dp1_r3/control/a100_preflight_finalization.json`
- Immutable-data verification:
  `outputs/pipeline_runs/stage1_lr_seed_v1_noctua2_a100_preflight_tp4ep2dp1_r3/control/immutable_data_verification.json`

The canonical one-shot 54-task array remains marked planned/not-submitted;
only failed-index retry/rescue arrays were used to complete the existing
campaign outputs.

## Best tested LR in each E/K cell

Validation loss is the primary metric; lower is better. These are descriptive
screen results only and do not promote a policy to the 16B phase.

| E | K | Policy | Peak LR | Primary validation loss |
|---:|---:|---|---:|---:|
| 1 | 1 | JointMoE x0.5 | 0.0007798024698523467 | -4.264674521212566 |
| 1 | 12 | JointMoE x2 | 0.003119209879409387 | -4.091873183951483 |
| 1 | 200 | JointMoE x1 | 0.0015596049397046934 | -3.3673672112397672 |
| 16 | 1 | JointMoE x1 | 0.0007798024698523467 | -4.414521892976419 |
| 16 | 12 | JointMoE x1 | 0.0007798024698523467 | -4.228610249321658 |
| 16 | 200 | JointMoE x0.5 | 0.00038990123492617336 | -3.55105406033383 |
| 32 | 1 | JointMoE x1 | 0.0006557331015048314 | -4.430939032383139 |
| 32 | 12 | JointMoE x1 | 0.0006557331015048314 | -4.25605118628079 |
| 32 | 200 | JointMoE x1 | 0.0006557331015048314 | -3.5885947830969034 |

JointMoE x1 wins 6/9 cells, x0.5 wins 2/9, and x2 wins 1/9. The preferred
multiplier is therefore not globally constant across this screen.

## Immutable data hashes

Data root:
`/scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study/outputs/pipeline_runs/h100_ab_v2_k12_fixed_lr_attempt3`

| Artifact | SHA-256 |
|---|---|
| tokenizer | `54a25a061df0cfba143ca8af3380e4d6c4caccf2ea1c80d25ff011c407c187e8` |
| K1 manifest | `6870c2127c0de4d3167de4b07cbf5e7d21dc2af64a97af8e751a4731ba433b42` |
| K12 manifest | `856766e2ffa776eb251adb8b34bd640900a444d58d2ced645050e5a201e3ffe8` |
| K200 manifest | `feb0a43aa5d8b9842d5fb2d3d41924cef5ed6a425c5a8a712522f76ca0a342f6` |
| validation manifest | `36fc7297f091d97992fa2d537b19872e87bfa2db8df6334e1a93165040452e2b` |
| corpus manifest | `4ffb120fb52ef81798899f060ed8e825d5df7e0e01ea7dec0e546de1e0f2bd28` |

## A100 preflight evidence

The finalized runtime uses two nodes with four 40-GB A100s per node (8 GPUs),
TP=4, EP=2 for E=16/32, 128 CPUs and 450G per node, CUDA 12.6, and an 8-hour
screen walltime. The nine median throughput values (global tokens/s) were:

| E | GBS 32 | GBS 64 | GBS 128 |
|---:|---:|---:|---:|
| 1 | 531085.90 | 637975.18 | 702704.73 |
| 16 | 191934.40 | 322559.37 | 461358.68 |
| 32 | 123164.82 | 224592.19 | 333029.28 |

The A100 preflight and all three E={1,16,32} validation smokes passed. The
estimated screen usage is 1,833.0624 A100-hours (778.0938 training and
1,054.9687 validation).

## Scope boundary

No Megatron-LM files or model semantics were changed. No LR winner was selected,
and no commit or push is part of this record. Full per-task receipts, logs,
checkpoints, and generated Slurm outputs remain in the ignored output tree;
this tracked record preserves their paths, hashes, and the aggregate result.
