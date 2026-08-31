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
`thesis_stage_2`. Each profile retains a distinct run name and local W&B save
directory. Production launch fails closed if online W&B initialization cannot
be confirmed; no offline fallback is authorized by this contract.

The formal contract is
`configs/stage2/production/stage1_l26_e32_k200_jointmoe_lr_production_v1.json`.
Its current status is prelaunch: the short corrected-LR gates may be submitted,
but the trunk and cooldown are not authorized until the fresh calibration is
sealed and explicit approval is recorded.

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
save that remains within 500 allocated H100 GPU-hours. Its position is pending
the fresh GBS32/64/128, startup, and checkpoint-cost calibration; it does not
replace the 25/50/75/final readouts.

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
7. Submit the trunk. Submit cooldown only after the trunk's stable endpoint
   passes the full-state audit.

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
2. **Production submission later:** trunk, followed by cooldown. These remain
   dry-run-only until the calibration receipt, 500-hour selection, amended
   segment plan, immutable-input audit, capacity record, and explicit approval
   are complete.

Remove only `--dry-run` to submit an approved short preflight. Do not remove it
for the trunk or cooldown before all production gates are closed.

After the calibration receipt exists, select the physical checkpoint with:

```bash
PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.thesis.stage1_l26_e32_production \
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

The final submission commands use the same pipeline invocation without
`--dry-run`, first with the trunk profile and later with the cooldown profile.
Before each two-node launch, record the allocation holder or submitted job,
allocated nodes, chosen node subset, and the eight-H100 GPU count.

## Claim boundary

This is one seed (`1234`). Its intermediate checkpoints are nested readouts,
not independent replicates. Comparison with the historical `2e-4` trajectory
is descriptive because the two runs were not a contemporaneous randomized
replication panel. JointMoE x1 is supported as the global transfer policy; this
campaign does not establish that it is the cell-wise optimum for L26/E32/K200.
