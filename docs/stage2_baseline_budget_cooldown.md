# Baseline cooldown near 500 H100 GPU-hours

## Completed: 27 September 2026

JointMoE-LR job **3441192** completed successfully at **02:49:13 CEST**, exit
code 0. Its final checkpoint is `train/checkpoints/iter_0176348` under
`outputs/stage2_preparation_20260926/baseline_l26_jointmoe_lr_target500_v2/`.
The full-state audit passed, all eight checkpoint shards are present, LR
reached zero and 21,595,904 samples correspond to **44,228,411,392 tokens**.
No skipped or NaN iterations were logged. The branch allocation lasted
52,607 seconds on eight H100s (**116.904444 GPU-hours**); together with the
387.815556-hour parent prefix the measured endpoint cost is **504.72 hours**.

Historical fixed-LR control job **3416810** also completed successfully,
on 26 September at 12:12:26 CEST, with step 182655 and total cost **503.084444
H100-hours**. It is not the intended JointMoE baseline. Benchmark preparation
for the corrected endpoint is documented in the
[cooled compute-budget handoff](stage2_compute_budget_benchmarks.md).

The sections below preserve the planning and submission record; their initial
pending/running states are superseded by this completion evidence.

## Submitted plan: retarget JointMoE LR to 500 measured GPU-hours

On 26 September the user requested aiming closer to 500 total H100-hours,
rather than retaining the original ~486.7-hour endpoint. The current config is
`configs/stage2/production/baseline_l26_jointmoe_lr_target500_v2.json`, with package
`outputs/stage2_preparation_20260926/baseline_l26_jointmoe_lr_target500_v2/`.
It supersedes the unsubmitted v1 proposal below; both packages are preserved.
**Submitted as job 3441192 on 26 September at 09:25:53 CEST.** The initial
scheduler check reports pending for priority, requesting two nodes/eight H100s
with a 24-hour wall limit; no nodes were allocated at that check. The exact
bundle passed a fresh 31-test run, parent identity/shard audit, CPU-receipt hash
match, schedule/accounting checks and duplicate-job check before submission.
Receipts are in the package. Do not resubmit it. Job 3416810 continues unchanged
as the historical-LR control.

The new proposal still resumes the correct step-138632 checkpoint at
387.815556 H100-hours and peak LR 0.00010017337354820424. It continues for
3972 updates (**1,041,235,968 tokens**) at peak LR, starts cooldown at step
**142604**, and cools for 33744 updates (**8,845,787,136 tokens**) to step
**176348**, ending at **44,228,411,392 native tokens**. Cooldown uses the
nearest full-update final-20% boundary. The original dataset-index horizon,
batch/parallelism, optimizer state, tokenizer and LR lineage remain fixed.

Planning leaves 112.184444 GPU-hours, or 14:01:23 on eight H100s, after the
parent checkpoint. The recent 1000 logged timing windows (10000 updates) of
the current same-shape/topology control average 1.3225647 seconds/update.
This is a timing proxy, not a measurement of the new JointMoE branch. Reserving
600 seconds for restart/save/shutdown leaves 37716 updates and predicts
**499.997445 cumulative H100-hours**. The ten-minute allowance exceeds the
original startup-plus-save calibration estimate of 394.0457 seconds.

The endpoint is frozen from timing before submission or benchmark scores;
it is not adjusted based on quality. Using the original JointMoE mean step
time would yield ~494.66 hours; the control's recent 100-window mean would
yield ~504.83 hours. These are sensitivity scenarios, not confidence bounds.
Aim for 500, report actual allocation cost, and do not stop at an arbitrary
wall-clock boundary before LR reaches zero. The 24-hour Slurm limit remains
a safety limit, not expected consumption.

The immutable planning receipt, captured timing windows and input hash are in
`outputs/stage2_preparation_20260926/jointmoe_baseline_budget_audit/target500_plan_v2.json`.
The live control log is represented by that frozen timing receipt, so later
control progress cannot invalidate the new package. Parent/reference identity,
full-state resume and saved-scheduler CPU validation are unchanged requirements.

For this proposal, use the v2 source and bundle in the `plan` command:

```bash
PYTHONPATH=outputs/stage2_preparation_20260926/baseline_l26_jointmoe_lr_target500_v2/source/src \
conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
python -m multilingual_megatron.experiments.thesis.stage2_training.baseline_cooldown \
plan --bundle outputs/stage2_preparation_20260926/baseline_l26_jointmoe_lr_target500_v2/bundle.json
```

## Intended Stage 2 baseline: JointMoE learning rate

Correction recorded 26 September 2026: the intended baseline is the fresh
JointMoE-LR trajectory with peak **0.00010017337354820424**, also used for the
completed 69B benchmark baseline. The original compute-budget package selected
the older fixed-2e-4 trajectory while referring to the JointMoE final campaign.
That selection must not be treated as the intended baseline. Job 3416810 uses
the older trajectory; the user explicitly chose to let it finish as a separate
historical-LR control. Its immutable execution package remains unchanged.

The first corrected proposal, retained as an unsubmitted alternative, uses
`configs/stage2/production/baseline_l26_jointmoe_lr_500h_cooled_v1.json`.
Its separate package is
`outputs/stage2_preparation_20260926/baseline_l26_jointmoe_lr_500h_cooled_v1/`.
Preparation is authorized; **submission has not been requested or performed**.
The newer 500-hour retarget above is now the intended submission candidate.

| Point | Update | Consumed samples | Native token positions |
|---|---:|---:|---:|
| JointMoE-LR parent | 138632 | 16768256 | 34341388288 |
| Start linear cooldown | 140625 | 17023360 | 34863841280 |
| Cooled budget endpoint | 173874 | 21279232 | 43579867136 |

Continue 1993 updates (522,452,992 tokens) at the original JointMoE LR, then
cool for 33249 updates (8,716,025,856 tokens) to zero. This is the nearest
complete-update realization of the final-20% rule, 52,428.8 tokens above exact
20%. Preserve the previously selected endpoint, batch ramp accounting and
original `train.train_iters=269634` dataset-index horizon. Scheduler decay
length is 166244 effective GBS128 iterations, not the absolute update 173874.
The parent lives under `stage1_l26_e32_k200_jointmoe_lr_production_v1`, never
under the similarly named historical `stage1_l26_e32_k200_law_production_v1`.

Fresh Slurm accounting for original job 2758779 gives allocation start
2026-08-31 17:20:48 CEST. The successful parent-save timestamp is September 2
17:49:25: **387.815556 H100-hours**. The originally selected step-173874 save
completed September 3 at 06:11:08: **486.711111 H100-hours**. Its ~499.997-hour
selection receipt was a calibration forecast, not measured allocation cost.
The original suffix cost 98.895556 GPU-hours (~12.36 hours on eight H100s).
Use that as a timing anchor; actual new restart overhead and throughput must be
measured. The new endpoint cost is shared-prefix 387.815556 hours plus the
entire new branch allocation. Count the discarded suffix and historical-LR
control separately in the study ledger. No exact 500-hour claim is warranted.
Evidence and hashes are in
`outputs/stage2_preparation_20260926/jointmoe_baseline_budget_audit/`.

The v2 preparation checks trajectory membership, the actual final-reference
checkpoint, saved parent configuration, saved scheduler peak LR, and effective
last-wins LR in the recorded command. Mismatched historical-LR inputs fail.
Full-state, source/data hashes, exact resume guards, one-shot submission, and
fresh output directories remain required. The focused suite passes 31 tests,
including rejection of mixed trajectories/LRs and legal cooldown rounding.
`cpu_validation.json` is the authority for the sealed wrapper/scheduler replay;
it is not GPU execution evidence.

Use the same module with the **new** package path:

```bash
PYTHONPATH=outputs/stage2_preparation_20260926/baseline_l26_jointmoe_lr_500h_cooled_v1/source/src \
conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
python -m multilingual_megatron.experiments.thesis.stage2_training.baseline_cooldown \
plan --bundle outputs/stage2_preparation_20260926/baseline_l26_jointmoe_lr_500h_cooled_v1/bundle.json
```

`prepare --config configs/stage2/production/baseline_l26_jointmoe_lr_500h_cooled_v1.json`
creates a fresh package and refuses existing outputs. `validate --bundle ...`
performs the CPU replay once using the sealed source; `plan` rechecks the seal
without submission. `submit` remains a separate authorized action. The planned
request is two nodes/four H100s per node, with a 24-hour wall limit. No new
allocation, reservation or dependency on the historical control is required
for preparation. After training, bind the correct cooled checkpoint into a new
benchmark package and run its checkpoint-specific smoke checks. The old
compute-budget benchmark package remains historical and must not be launched
as the corrected four-model comparison.

## Historical-LR control: job 3416810

Prepared and submitted 25 September 2026 as **Slurm job 3416810** at 14:43 CEST.
The submission-time scheduler check reported **PENDING (Priority)**. On September
26 at 09:02 CEST it was running on gpu1004/gpu1006 with eight H100s; all ranks
had verified the original parent resume. This is a timestamped snapshot.
The first sandboxed attempt was interrupted without
a job receipt; scheduler and process reconciliation confirmed no duplicate job
before the successful retry. Both attempt records are retained in the package.
The config is `configs/stage2/production/baseline_l26_500h_cooled_v1.json`.
The immutable execution package is
`outputs/stage2_preparation_20260925/baseline_l26_500h_cooled_v1/`.

## Scientific identity

This branches the historical **fixed-2e-4** L26/E32 trajectory selected in the
existing compute-budget benchmark package. It is not the newer JointMoE-LR
(~1.0017e-4) trajectory used for the final 69B baseline benchmarks. Report the
learning-rate distinction alongside token-budget versus compute-budget results;
this branch fixes endpoint cooling, not every recipe difference. Do not relabel
it as a JointMoE-LR result or silently replace the prepared uncooled benchmark
package. A cooled checkpoint needs a new benchmark binding and smoke validation.

## Exact continuation

| Point | Update | Consumed samples | Native token positions |
|---|---:|---:|---:|
| Retained parent | 138632 | 16768256 | 34341388288 |
| Start linear cooldown | 147650 | 17922560 | 36705402880 |
| End, LR zero | 182655 | 22403200 | 45881753600 |

Continue 9018 updates (2,364,014,592 tokens) at LR 2e-4, then cool linearly
for 35005 updates (9,176,350,720 tokens). The cooldown is exactly 20% of endpoint
tokens. Global batch 128, microbatch 8, context 2048, seed 1234, TP1/PP4/CP1/EP2,
and the original K200 manifest/tokenizer are preserved. Full model, optimizer,
scheduler and RNG state are restored; this is not a weights-only restart.

The original dataset construction horizon remains `train.train_iters=269634`.
The branch exits at update 182655. Because the original run ramped batch size,
WSD uses **175025 effective GBS128 iterations**, not 182655, for its 22403200
sample endpoint. The exact parent iteration is pinned to an absolute path;
every rank verifies restored update, sample and scheduler counters before its
first optimizer update. No checkpoint from the original trajectory is modified.

Parent checkpoint:
`outputs/pipeline_runs/stage1_l26_e32_k200_law_production_v1/trunk/runs/stage1_l26_e32_k200_law_trunk/segments/03_gbs128/checkpoints/iter_0138632`.
New checkpoints go under the package's `train/checkpoints/` directory.

## Accounting

Original job 2417724 started at 2026-08-12 01:54:25 CEST. The first logged
timestamp after the successful parent save is 2026-08-14 00:54:40 CEST:
169215 seconds on eight H100s = **376.033333 H100-hours**. This replaces the
rough 373-hour proportional estimate. Evidence: the original
`segments/03_gbs128.train.log` and
`outputs/stage2_benchmarks_20260924/compute_budget_audit/scheduler.txt`.

The historical suffix to the selected uncooled endpoint cost 122.2 H100-hours.
At comparable throughput the new endpoint should therefore cost around 498.23
hours **plus new restart/operational overhead**. This is a forecast, not a hard
500-hour guarantee. The 24-hour Slurm wall limit is a safety allowance, not a
192-GPU-hour prediction. Preserve the selected endpoint independently of scores.
After completion, add the entire new allocation's measured GPU-hours to
376.033333. Charge discarded historical continuation and any failed attempts
separately in the total study ledger; do not charge the old suffix to the new
endpoint. Queue, calibration and benchmark costs remain separate.

## Validation and commands

Preparation passed 28 focused unittest checks covering the new branch,
checkpoint inspection and existing runtime/resume guards. A fresh audit confirms
full state at step 138632 and samples 16768256. Parent shard presence/size,
checkpoint control files, data/tokenizer and source hashes are checked again
before submission and execution.

`cpu_validation.json` records a materialized wrapper invocation with GPU launch
intercepted, identical original data blends, fixed dataset horizon, absolute
checkpoint pin and resume guards. It also loads the actual saved scheduler into
the pinned MCore scheduler on CPU and verifies LR at parent/start/midpoint/end.
This is CPU preparation evidence, not a new GPU resume or throughput measurement.
The diagnostic is preserved in `validate_cpu.py`. The batch script passes
`bash -n`; the `plan` command verifies the sealed package without submitting.

Run from the repository root, using the immutable orchestration copy:

```bash
PYTHONPATH=outputs/stage2_preparation_20260925/baseline_l26_500h_cooled_v1/source/src \
conda run -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
python -m multilingual_megatron.experiments.thesis.stage2_training.baseline_cooldown \
plan --bundle outputs/stage2_preparation_20260925/baseline_l26_500h_cooled_v1/bundle.json
```

The authorized submission used `submit` in place of `plan` on the login host.
The job requests **two nodes, four H100s each**, no fixed nodes or
reservation. It records the actual allocation and chosen nodes before training.
Job 3416810 is already submitted: do not rerun submission. The wrapper launches
within that allocation through `srun`; it never submits a nested job.

The submission intent is created exclusively and retained even on ambiguous
scheduler errors. Reconcile it before any retry. The job refuses to overwrite an
existing `train/` directory; an interrupted run needs a separately audited
recovery package. Use `start_receipt.json`, `slurm-<job>.log`,
`train/restored_resume_state.rank*.json`, `train/checkpoint_state_audit.json`,
and `completion.json` to establish execution and endpoint health.

Source, Bridge and MCore are copied into the package and hash-bound; later
checkout edits do not alter the job. The parent, data and Python environment
must remain available. No credentials are embedded in the package. The runtime
retains online W&B from the baseline production environment.
