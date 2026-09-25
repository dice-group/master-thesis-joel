# Baseline cooldown near 500 H100 GPU-hours

Prepared and submitted 25 September 2026 as **Slurm job 3416810** at 14:43 CEST.
The initial scheduler check reports **PENDING (Priority)**, two nodes/eight
H100s, with a 24-hour limit; no nodes are allocated yet. Training health is not
established by submission. The first sandboxed attempt was interrupted without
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
