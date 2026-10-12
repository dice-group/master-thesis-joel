# Stage-1 L26/E32 JointMoE-LR resubmission

## Decision

This campaign is a fresh K200 trajectory with one controlled change from the
historical production run:

- historical peak LR: `2e-4`
- new peak LR: `0.00010017337354820424`
- rule: `exp(8.39 - 0.81 ln(N_act_nonembed) - 0.25 ln(E))`, with
  `N_act_nonembed=935886848` and `E=32`

Model geometry, seed, data and tokenizer identities, GBS ramp, WSD schedule,
precision, routing, topology, kernels, checkpoint format, and final token
horizon remain frozen. The run starts from initialization; no checkpoint from
the historical `2e-4` trajectory is a valid parent.

All calibration, trunk, and cooldown runs log online to the W&B project
`stage1_scaling_laws`. Each profile retains a distinct run name and local W&B save
directory. Production launch fails closed if online W&B initialization cannot
be confirmed; no offline fallback is authorized by this contract.

The formal contract is
`configs/stage1/production/stage1_l26_e32_k200_jointmoe_lr_production_v1.json`.
Fresh calibration and explicit trunk approval are now sealed. Production
authorization becomes effective after the resulting profile/contract amendment
is committed, both production profiles pass a fresh dry-run, and that exact
commit is recorded in the launch source seal. Dependency-gated cooldown
pre-submission is explicitly authorized: it may be queued before trunk
completion only with `afterok:<sealed-trunk-job-id>`. Execution remains blocked
until the trunk exits successfully after its stable endpoint full-state audit,
and cooldown re-audits that exact parent before its first optimizer update.

## Training timeline

| Phase | Executable token boundary | GBS | LR behavior | Required save |
| --- | ---: | ---: | --- | --- |
| Warmup | 130,023,424 | 32 | Linear `0 -> 0.00010017337354820424` | No |
| First batch-ramp phase | 500,039,680 | 32 | JointMoE peak | Ramp checkpoint |
| Second batch-ramp phase | 1,000,079,360 | 64 | JointMoE peak | Ramp checkpoint |
| Stable GBS128 trunk | 54,946,168,832 | 128 | JointMoE peak | Full stable-parent checkpoint |
| Final WSD cooldown | 68,682,776,576 | 128 | Linear peak `-> 0` over the final 20% | Final checkpoint |

Scientific readouts are saved at executable 25%, 50%, and 75% endpoints:
`17,170,694,144`, `34,341,388,288`, and `51,512,082,432` tokens. A separate
full-state checkpoint is selected at the last complete optimizer update plus
save that remains within 500 allocated H100 GPU-hours: step `173,874`, at
`43,579,867,136` executable tokens (profile target `43,579,525,633`). Its save
completes at `499.9972125` allocated H100 GPU-hours; the next complete update
plus save would reach `500.0001699`. It does not replace the 25/50/75/final
readouts.

## Accepted calibration

The accepted real-K200 jobs all completed `0:0`. Final-128 aggregate throughput
was `102,637.549798`, `152,900.450575`, and `196,974.990842` tokens/s for GBS
32, 64, and 128. The two independent GBS128 confirmations differed by
`0.933125%`, below the registered 3% gate. Calibrated startup cost is
`1,976.5856` H100 GPU-seconds and the conservative full-checkpoint cost is
`1,175.776` H100 GPU-seconds. All accepted iterations had finite loss and
gradients, zero skipped/NaN iterations, and zero token drops; full-state save
and resume audits passed. Stalled job `2758118` reached no optimizer update and
is retained only as explicitly excluded failure evidence.

## Required sequence

1. Dry-run all eight materialized profiles.
2. Run the 8-step real-data memory/health smoke.
3. Run two independent unprofiled 512-step GBS128 confirmations. Score the
   aggregate rate over the final 128 updates; require healthy training and
   repeat agreement within 3%.
4. Run the 512-step GBS32 and GBS64 calibration profiles and the two-segment
   checkpoint/resume profile. Use final-128-update aggregate rates. Meter
   startup and the maximum rank-synchronized synchronous checkpoint duration
   in allocated H100 GPU-seconds.
5. Write an evidence-hashed calibration receipt, select the last complete
   optimizer update plus checkpoint below 500 H100 hours, and amend the trunk
   readout list and cooldown parent segment to the emitted plan.
6. Re-hash the K200 manifest and tokenizer, verify a fresh output namespace,
   dry-run the amended trunk and cooldown, and obtain explicit launch approval.
7. Submit the trunk. The cooldown may then be pre-submitted with an
   `afterok:<sealed-trunk-job-id>` dependency and the dedicated source-locked
   launcher. Slurm releases it only after the trunk exits successfully; the
   cooldown runner independently re-audits the exact stable parent before any
   update.

Historical throughput is useful context, not a hard acceptance threshold. A
short profile, startup receipt, or successful dry-run never authorizes the long
run by itself.

## Commands

Use the repository environment and run only the training stage:

```bash
PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile PROFILE \
  --start-at train \
  --stop-after train \
  --dry-run
```

Replace `PROFILE` in order with:

```text
stage1_l26_e32_k200_jointmoe_lr_smoke_v1
stage1_l26_e32_k200_jointmoe_lr_confirm_r1_v1
stage1_l26_e32_k200_jointmoe_lr_confirm_r2_v1
stage1_l26_e32_k200_jointmoe_lr_ramp_gbs32_v1
stage1_l26_e32_k200_jointmoe_lr_ramp_gbs64_v1
stage1_l26_e32_k200_jointmoe_lr_checkpoint_resume_v1
stage1_l26_e32_k200_jointmoe_lr_trunk_production_v1
stage1_l26_e32_k200_jointmoe_lr_cooldown_production_v1
```

Submission is split into two explicit groups:

1. **Calibration submission now:** smoke, confirmation R1, confirmation R2,
   GBS32, GBS64, and checkpoint/resume. Each profile is a separate Slurm job;
   a failure blocks the remaining gate evaluation.
2. **Production submission:** commit the accepted amendment, dry-run and
   source-seal that exact commit, then submit the trunk. The cooldown may be
   queued in advance only through the dedicated launcher and its exact
   `afterok` dependency; it cannot execute before the audited trunk succeeds.
   If the scheduler no longer accepts a new dependency after the trunk has
   completed, the launcher must instead prove that exact job is
   `COMPLETED|0:0` immediately before direct submission.

Remove only `--dry-run` after the relevant profile's production gates are
closed. Trunk job `2758779` is complete; the source-locked launcher below now
requires its exact successful terminal accounting record before submission.

After the calibration receipt exists, select the physical checkpoint with:

```bash
PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.thesis.stage1_l26_e32.production \
  --profiles configs/pipeline \
  --profile stage1_l26_e32_k200_jointmoe_lr_trunk_production_v1 \
  --calibration-receipt outputs/pipeline_runs/stage1_l26_e32_k200_jointmoe_lr_production_v1/preflight/calibration_receipt.json \
  --output outputs/pipeline_runs/stage1_l26_e32_k200_jointmoe_lr_production_v1/preflight/physical_500h_checkpoint_selection.json
```

The receipt must use schema `stage1_l26_e32_production_calibration/v1`, include
positive aggregate rates for GBS 32, 64, and 128, startup and full-checkpoint
H100 GPU-seconds, and SHA-256 entries for every source log, metric record, and
checkpoint audit. The selected target is inserted into
`training.train.batch_policy.readout_horizons_tokens`; the cooldown parent must
then point to the final regenerated trunk segment.

The trunk uses the same pipeline invocation without `--dry-run`. Prepare and,
after review, submit the cooldown with:

```bash
scripts/slurm/submit_stage1_l26_e32_jointmoe_lr_cooldown.sh plan
scripts/slurm/submit_stage1_l26_e32_jointmoe_lr_cooldown.sh submit
```

The launcher verifies trunk job `2758779` as `COMPLETED|0:0`, materializes the
exact submission commit plus pinned Bridge and Megatron-LM commits before
`sbatch`, and executes only that verified snapshot. Later commits in the shared
checkout therefore cannot alter or block the queued job. The submission and
start receipts record the parent proof, executed commit, and snapshot hash
without credentials.

Cooldown job `2793367` failed closed before pipeline execution on 2026-09-04
because the original launcher compared its seal with the mutable checkout after
the checkout had advanced. It performed no optimizer update and did not touch
the stable parent checkpoint. Its replacement attempt was
`20260904-jointmoe-lr-cooldown-retry1-commit-snapshot-v1`; the failed log remains
the immutable negative receipt.

The first snapshot-backed submission call at 2026-09-04 14:50:40 was rejected
by Slurm before a job ID existed because the completed parent was no longer a
valid new dependency target. No workload ran. The launcher therefore uses the
equivalent post-completion gate above and submits without a stale dependency.

Snapshot-backed job `2857840` was cancelled on 2026-09-07 at 12:59:36 CEST:
the parent audit passed, but the relative engine load path was unresolved from
Bridge's working directory and training incorrectly started at step zero.
Its 8.72 allocated H100 GPU-hours are failed-attempt overhead, not valid model
training. Its artifacts are preserved under `cooldown/excluded/job2857840/`,
excluded from scientific results and from resume selection; the trunk is intact.

The corrected attempt is `20260907-jointmoe-lr-cooldown-retry2-verified-resume-v1`.
Execution pins the audited absolute `iter_0217233` directory, with optimizer and
RNG restoration enabled. Before any update, every rank must report step
`217233`, consumed samples `26829184`, and scheduler samples `26829184` in
`restored_resume_state.rank<N>.json`; a mismatch aborts training. Confirm all
eight receipts and advancing global steps before claiming a healthy resume.
This repair changes no architecture, data, seed, batch size, or LR schedule.

Before each two-node
launch, record the holder or submitted job, allocated nodes (when assigned),
chosen node subset, and the eight-H100 GPU count. Intermediate readout metrics
are nested observations, not manual continuation gates or optional-stopping
decisions.

## Claim boundary

This is one seed (`1234`). Its intermediate checkpoints are nested readouts,
not independent replicates. Comparison with the historical `2e-4` trajectory
is descriptive because the two runs were not a contemporaneous randomized
replication panel. JointMoE x1 is supported as the global transfer policy; this
campaign does not establish that it is the cell-wise optimum for L26/E32/K200.
