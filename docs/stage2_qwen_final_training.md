# Qwen final training

## Current campaign

The canonical configuration is `configs/stage2/qwen3_l33/final_training_20260911.json`.
The active execution package is
`outputs/stage2_preparation_20260911/qwen_final_training_v3/`.
Production was authorized and submitted on September 11. Both allocations
request one four-H100 node for at most seven days:

| Job | Work | Forecast node execution |
| --- | --- | ---: |
| 2954464 | Shared prefix through update 120,448, then compute cooldown through 150,560 | 118.75 h |
| 2954465 | Resume the shared 120,448 checkpoint and finish the 69B path at 263,220 | 112.35 h |

The second job uses `afterok:2954464`. Recovery segments run sequentially
inside each allocation, without another queue wait. The latest verified
health snapshot is recorded in [Stage 2 status](stage2_status.md); the first
job has started and its checkpoint/recovery checks have passed.

Use the active package's preserved wrapper for actual allocation accounting:

```bash
bash outputs/stage2_preparation_20260911/qwen_final_training_v3/manage.sh account
```

The September 9/10 preparations are superseded. Their exact configurations
remain in their ignored execution bundles; they are not maintained launch
configs. Do not resubmit any of these existing campaigns.

## Recipe and learning rate

Use **L33, 1.14058B active / 8.43966B stored parameters, 128 experts, Top-8**.
The final runtime has four H100s, EP4, TP/PP/CP/ETP1, MBS2, GBS64, GA8 and
context length 4096. The tokenizer has 151,665 entries and the model has
151,936 vocabulary rows. Preserve the calibrated K200 sampling weights and
seed 1234. Computation is BF16, with FP32 Adam moments, master parameters and
gradient reductions. AdamW uses betas (0.9, 0.95), epsilon 1e-8, weight decay
0.1 and gradient clipping 1.0. The router retains Qwen's 0.001 global
balancing loss. See the [scientific specification](stage2_final_experimental_design.md)
for geometry, initialization, tokenization and comparison boundaries.

The seven-rate calibration selects **4.5e-4** by the predefined 0.1% relative
tie rule. The raw minimum is 1.498680935 development bits/UTF-8 byte at
6.75e-4; 4.5e-4 scores 1.500175512, only 0.099726% higher. This is a policy
tie, not a claim that the lower rate has the lowest raw score. The chosen
probe supplies the production timing forecast.

Training starts from scratch. Neither calibration checkpoints nor the
historical 12.614B-token run provide production initialization. Warm up for
496 updates. Each endpoint has a final-20% minus-sqrt cooldown from 4.5e-4
to **3.375e-6**. The three earlier token milestones are ordinary snapshots.

## Checkpoints and data continuity

Every update processes 262,144 native token positions. Both endpoint paths
share one constant-LR prefix. The token path resumes the shared checkpoint
and never loads the already cooled compute endpoint.

| Checkpoint | Update | Native token positions | State |
| --- | ---: | ---: | --- |
| 25% | 65,805 | 17,250,385,920 | Ordinary snapshot |
| Compute cooldown parent | 120,448 | 31,574,720,512 | Shared constant-LR checkpoint |
| 50% | 131,610 | 34,500,771,840 | Ordinary snapshot on token path |
| Approximately 500 GPU-hour endpoint | 150,560 | 39,468,400,640 | Separately cooled model |
| 75% | 197,415 | 51,751,157,760 | Ordinary snapshot |
| 69B cooldown parent | 210,576 | 55,201,234,944 | End of token path's constant-LR phase |
| 100% | 263,220 | 69,001,543,680 | Cooled token endpoint |

All segments use the same 263,220-update dataset construction horizon and
index cache. Only the scheduler endpoint and exit step differ by branch.
Each continuation loads an explicit parent iteration through a separate
checkpoint view. This preserves the token stream across restarts.

Preserve all seven scientific checkpoints and two recent verified recovery
states per branch. The 47 internal recovery segments include startup checks
at updates 128 and 512. Older recovery checkpoint directories are removed
only after a later full-state save passes validation; logs and receipts remain.
A failed segment stops its allocation and prevents its dependent job from
starting. Recovery requires inspection and a separate plan.

## Forecast and storage

The selected native-data probe measured 2.7590–2.8103 seconds per update.
Measured initial/save overhead is 216 seconds and resume/save overhead is
117 seconds. The forecast additionally allows 600 seconds for initial index
construction and 30 seconds of controller overhead per recovery segment.
The compute endpoint uses the slowest window and a 5% reserve.

| Quantity | Conservative forecast, excluding queue time |
| --- | ---: |
| Compute endpoint, including shared prefix and overhead | 474.98 GPU-hours |
| 69B path, including its share of prefix and overhead | 829.54 GPU-hours |
| Entire two-endpoint campaign, shared work counted once | 924.38 GPU-hours |
| Serial execution across both allocations | 9.63 node-days |

These are fixed planning estimates, not measured production costs. Count
each allocation once; attribute shared-allocation time to paths using the
controller's segment timings. Keep unfinished or missing timings explicitly
unattributed. The approximately 500-hour point is not a cap on the entire
campaign. Native calibration/debug cost was approximately 66.7141 GPU-hours;
historical eight-GPU calibration is separate.

A measured full checkpoint is about 110.13 GiB. Preparation requires 2 TiB
free; retain space for scientific milestones, rolling recovery saves and
existing calibration artifacts.

## Maintained launcher and validation

The entry point is `multilingual_megatron.experiments.thesis.stage2_training.production`.
For a future campaign, use a new run ID and output directory, then execute
`prepare --config <config>`, followed by the generated wrapper's `finalize`
and `submit` commands. Preparation requires completed calibration evidence;
finalization rejects incomplete or unresolved LR selection.

The site module-initialization path and family-specific communication ports
come from `configs/stage2/calibration/launcher_otus_h100_v1.json`. Preparation
embeds these settings in the execution bundle. Profile edits therefore apply
to new preparations only. The active campaign continues using its original
source copy, scripts, settings and hashes.

The maintained `stage2_active` test suite includes the calibration and final
training checks. These cover LR membership/ties, native data continuity,
actual scheduler restoration, checkpoint retention, expert-bias recovery,
shared-cost accounting and stopping after a failed segment.

## Evaluation remaining

Score the four token milestones and the cooled compute endpoint with the
preserved main-head byte-loss evaluator on common 200-language documents.
Its microbatch-1/2 parity checks passed before LR selection. Keep evaluation
and calibration costs separate from endpoint training costs.

`configs/benchmarks/stage2_final_v1.json` defines the six-task benchmark
request sets and harness revision. Its historical checkpoint mappings and
eight-GPU setup still need adaptation to the new endpoints. Native benchmark
forward validation remains separate from the passed byte-loss checks.
