# Stage 2 compute-budget checkpoint benchmarks

Prepared on 24 September 2026; status preserved 25 September: **not submitted**.
**26 September correction:** this original package's baseline checkpoint is
from the historical fixed-2e-4 trajectory, despite its JointMoE final-campaign
reference. It is not the intended Stage 2 baseline. Preserve this package as
historical; do not submit it as the corrected four-model comparison. The
[correct JointMoE-LR cooldown](stage2_baseline_budget_cooldown.md) is separately
prepared with peak LR 0.00010017337354820424 and original
budget endpoint step 173874 (43.579867B tokens, measured 486.711111 GPU-hours).
The user subsequently requested a timing-based retarget toward 500 hours:
the current branch ends at step 176348 (44.228411B tokens), with forecast
~500 hours. It was submitted as job **3441192** on 26 September; actual cost
remains to be measured. The old benchmark package remains unsubmitted.
Job 3416810 continues as an explicitly retained historical-LR control.

The separate [baseline cooldown branch](stage2_baseline_budget_cooldown.md) is
submitted as training job **3416810** (initially pending for priority);
the existing benchmark package
selects the uncooled baseline checkpoint and must not be mistaken for a cooled
comparison. This campaign evaluates the
previously selected nominal 500-H100-hour checkpoints on the same fourteen
benchmark families used for the completed final-token endpoints.

Preparation and the submission dry run passed. All 60 input/specification
bindings are complete, the ordered model overrides/evaluation/tokenizer
identities match the final campaigns, and 16 focused preparation tests pass.
The new endpoint test rejects mismatched checkpoint steps, audit paths and
missing completion receipts. GPU smoke results are still pending execution.

## Verified endpoints

| Recipe | Checkpoint step | Native tokens | Allocated H100-hours | Difference from 500 | Schedule state |
|---|---:|---:|---:|---:|---|
| Baseline L26 | 182,655 | 45,881,753,600 | 498.23 | −0.35% | Constant-LR snapshot |
| Nemotron L35 | 124,832 | 32,723,959,808 | 496.53 | −0.69% | Cooled endpoint |
| Qwen L33 | 150,560 | 39,468,400,640 | 460.50 | −7.90% | Cooled endpoint |
| DeepSeek L27 | 142,800 | 37,434,163,200 | 469.18 | −6.16% | Cooled endpoint |

All four pass fresh full-state inspection (model, optimizer, scheduler, RNG,
step and consumed samples); all distributed shards referenced by their
checkpoint metadata are present and nonempty. Actual GPU loading remains a
checkpoint-specific smoke check, scheduled before full evaluation.

Paths, audit hashes, storage checks and accounting are recorded in
`outputs/stage2_benchmarks_20260924/compute_budget_audit/endpoints.json`.
The maintained checkpoint selection is
`configs/benchmarks/stage2_compute_budget_h100.json`.

Checkpoint paths relative to this repository:

- Baseline: `outputs/pipeline_runs/stage1_l26_e32_k200_law_production_v1/trunk/runs/stage1_l26_e32_k200_law_trunk/segments/04_gbs128/checkpoints/iter_0182655`
- Nemotron: `outputs/pipeline_runs/otus_nemotron3_super_l35_merlin_phase2_2node_production_v1/train/checkpoints/iter_0124832`
- Qwen: `outputs/stage2_preparation_20260911/qwen_final_training_v3/compute_0150560/checkpoints/iter_0150560`
- DeepSeek: `outputs/stage2_preparation_20260911/deepseek_final_training_v2/compute_0142800/checkpoints/iter_0142800`

## Accounting and comparison scope

Nemotron uses the complete eight-H100 allocation 2417789. Qwen and DeepSeek
use their complete four-H100 allocations 2954464 and 2954380, respectively;
each contains the shared prefix and its compute-endpoint cooldown, including
startup, checkpoint and shutdown overhead. Their later 69B branches are not
charged to these endpoints. Queue time, benchmark evaluation and calibration
are excluded. DeepSeek additionally has a failed earlier attempt costing
0.756 H100-hours, reported separately (469.94 hours including that attempt).

Baseline uses eight H100s from allocation 2417724's start at
2026-08-12 01:54:25 CEST through the first logged timestamp immediately after
the successful step-182655 save, 2026-08-14 16:11:10 CEST. The elapsed 224,205
seconds gives 498.233 H100-hours, including the batch ramp, previous saves
and segment overhead. The measurement has one-second timestamp resolution;
it is not the older calibration forecast of 499.9988 hours. The remainder of
the trunk and final cooldown are excluded.

These are comparisons **near a shared budget**, not exactly equal-compute
or isolated architecture comparisons. Keep actual hours and native tokens
beside every result. Qwen and DeepSeek deliberately used conservative planned
horizons and finished 6–8% below the target. Do not replace the preselected
endpoints after viewing benchmark scores, or interpolate their scores to 500
hours without additional evidence.

Baseline has not cooled at its budget snapshot, whereas the other three
models have. This is a material schedule mismatch: report the baseline as an
uncooled reference, not as a schedule-matched final model. A cooled baseline
at a comparable total budget would require a separately designed training
branch and additional compute; this preparation does not launch one.

## Saved-scheduler verification and throughput

A second check reads the scheduler from the actual checkpoint common state,
including the common-state records inside distributed shards where needed.
Evidence: `outputs/stage2_benchmarks_20260924/compute_budget_audit/scheduler_verification.json`.

| Recipe | Saved scheduler progress / decay endpoint (samples) | Peak LR | Minimum LR | Result |
|---|---:|---:|---:|---|
| Nemotron | 3,994,624 / 3,994,624 | 6e-4 | 4.5e-6 | Decay endpoint reached |
| Qwen | 9,635,840 / 9,635,840 | 4.5e-4 | 3.375e-6 | Decay endpoint reached |
| DeepSeek | 9,139,200 / 9,139,200 | 4.5e-4 | 3.375e-6 | Decay endpoint reached |
| Baseline | 22,403,200 / 33,536,512 | 2e-4 | 0 | Still in constant-LR phase |

The three cooled endpoints have final-20% minus-sqrt decay schedules. Cooled
means reaching the configured minimum, not zero. Qwen and DeepSeek logs at
their exact selected endpoint updates additionally report LR 3.375e-6;
baseline's last logged update before its save still reports LR 2e-4.

Baseline and Nemotron both trained on eight H100s. Their measured
end-to-end native-token rates, including allocation overhead, are 204,642
and 146,457 tokens/s respectively, or 25,580 and 18,307 tokens/s/GPU.
Nemotron therefore processed about 28.4% fewer native tokens per GPU-hour in
these runs. This is consistent with the checkpoint token counts; it is not
an accounting discrepancy. Baseline uses context 2048, GBS128, MBS8 and
PP4/EP2; Nemotron uses context 8192, GBS32, MBS2 and PP1/EP4, with different
architecture, kernels and tokenizer. Both process 262,144 token positions
per steady-state update. These differences prevent attributing the speed
gap to architecture alone. Faster downstream evaluation at a 2048-token
context limit does not establish faster training at 8192-token context.

## Evaluation and submission

The immutable execution package is
`outputs/stage2_benchmarks_20260924/compute_budget_h100_v1/`.
It reuses the final campaign's exact native-token caches, document populations,
metrics, context limits, model-specific environments and evaluation precision.
The baseline retains its validated FP64 expert/router arithmetic; other
models retain their native arithmetic. Checkpoint weights are unchanged.
No final-checkpoint scores are reused as budget-checkpoint results.

The package contains four new smoke checks, 56 independent full benchmark
jobs, and four CPU result collectors. Every GPU job requests **one H100**.
Each model's fourteen full jobs depend on successful completion of its own
smoke check, which includes native/direct parity and automatic batch-size
score checks. Invalid dependencies cancel dependent jobs. Each collector
depends on all fourteen corresponding full jobs. Full wall limits use
measured final-checkpoint runtimes with a 50% allowance plus 15 minutes,
rounded up to 15 minutes with a 30-minute minimum.

The completed final-token campaign used approximately 31.4 H100 GPU-hours
for the full tasks (excluding smoke/calibration and the short Qwen XCOPA
run inside the debug allocation). Expect a similar order of evaluation cost,
plus four new smoke checks; routing and automatic batching at these earlier
checkpoints can change throughput. Allocated wall limits are safety margins,
not predictions of consumed GPU-hours.

Run from the repository root using the bridge-train Python interpreter:

```bash
PYTHONPATH=outputs/stage2_benchmarks_20260924/compute_budget_h100_v1/source/src:outputs/stage2_benchmarks_20260924/compute_budget_h100_v1/source \
  /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  outputs/stage2_benchmarks_20260924/compute_budget_h100_v1/submit.py
```

This validates preparation without submitting. Add `--execute` only when
submission is authorized. Submit from the login host, not inside a Slurm
allocation. A recorded or interrupted submission must be reconciled before
retrying; the launcher refuses duplicate attempts. Do not edit the bound
profile, source snapshot, checkpoint inputs or scripts once jobs are queued.

## Separate baseline cooldown (training job 3416810 submitted)

See [the prepared launch package and validation](stage2_baseline_budget_cooldown.md).
It resumes step 138632, starts cooldown at 147650 and ends at 182655. Measured
parent cost is 376.033333 H100-hours. This preserves the historical fixed-2e-4
baseline, not the JointMoE-LR baseline used for final-token reporting. The
existing uncooled benchmark package remains unchanged.

For the existing 45.881754B-token budget endpoint, the final-20% rule starts
cooldown near 36.705403B tokens. That exact parent is not retained. The
retained 34.341388B checkpoint at step 138632 supplies the submitted branch:
continue at the original constant LR to the 80% boundary, then apply baseline's
linear decay to zero through the selected endpoint. The branch retains the
original token stream and full optimizer/scheduler state.
Only shared-prefix cost plus new-branch cost belongs to the new endpoint;
discarded old continuation and rerun costs belong in the full study ledger.
Actual new endpoint cost must be measured. Training job 3416810 was explicitly
authorized; cooled-checkpoint benchmark submission remains separate.
