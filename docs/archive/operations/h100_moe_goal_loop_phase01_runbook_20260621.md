# H100 MoE Goal Loop Phase -1 / Phase 0 Runbook

> Historical document. Referenced retired profiles, tools, and files are available
> at Git revision `cc245086924aa88bc78bb4f8407ef35cc72bd5b1`. Recover an individual file with
> `git show cc245086924aa88bc78bb4f8407ef35cc72bd5b1:<path>`, or use a separate checkout of that revision
> to run these historical commands. They are not current launch instructions.

This runbook prepares the first controlled optimization steps and defines the only H100 jobs Codex may submit automatically for this phase when requested.

Run boundary:

- Every prepared stage in this runbook uses `time: "00:20:00"` in the matrix.
- Codex may submit these named short stages and monitor/collect them.
- Codex must not submit production-length jobs, broad factorial sweeps, or jobs outside these stages without a new explicit instruction.
- Parallel submission is allowed within one stage, but the next stage must wait until the current stage has been collected and checked.
- If a row times out, OOMs, or fails setup, stop and diagnose before submitting more jobs.

## Stages

Matrix config:

```text
configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml
```

New stages:

```text
h100_k200_ad_phase_minus1_transport_topology
h100_k200_ad_phase0_clean_baselines
h100_k200_ad_phase1_b_e32_local_bf16
h100_k200_ad_phase2_ep_overlap
h100_k200_ad_phase2_c_e32_overlap
h100_k200_ad_phase2_c_e32_nsys_winner
h100_k200_ad_phase2_d_e16_overlap
h100_k200_ad_phase2_d_e32_nsys_baseline
h100_k200_ad_phase3_d_e16_memory_relief
h100_k200_ad_phase3_d_e32_comm_layout
h100_k200_ad_phase3_d_e32_ep2_memory_relief
h100_k200_ad_phase3_d_e32_fp8_memory_probe
h100_k200_ad_phase3e_d_e32_ep4_mbs8_precision_probe
h100_k200_ad_phase4_missing_lock_rows
h100_k200_ad_phase4b_missing_lock_refine
h100_k200_ad_phase4c_dense_e4_cleanup
```

Base profile:

```text
h100_thesis_fw2_k200_32b_sp64k_train_base
```

Recommended output root:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621
```

Measurement window:

- Short clean probes use `train_iters=240`, `warmup_iters=48`, and
  `log_interval=8`.
- Summary/gate metrics are computed from the final `12` log points, roughly the
  final 96 training iterations. This avoids using the early post-warmup drift as
  promotion evidence.

## Phase -1: Transport / Topology

Purpose: prove D/E32, D/E16, and C/E32 EP rows are not using a bad Socket/fallback path before any model tuning.

Rows:

```text
D/E32 EP4 alltoall MBS4
D/E16 EP2 alltoall MBS8
C/E32 EP2 alltoall MBS8
```

Dry-run:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase_minus1_transport_topology \
  --max-gpus 4 \
  --dry-run
```

Submit after dry-run is correct:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase_minus1_transport_topology \
  --max-gpus 4 \
  --submit-only \
  --force
```

Collect:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase_minus1_transport_topology \
  --max-gpus 4 \
  --collect-only
```

Check:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.check_h100_moe_phase01 \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --phase phase-minus1
```

Reports:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase_minus1_transport_check.csv
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase_minus1_transport_check.md
```

Pass gate:

- NCCL logs show clean topology discovery.
- No forced Socket fallback for intra-node EP communicators.
- No NCCL setup warnings, hangs, or rank skew.

## Phase 0: Clean Baselines

Purpose: reproduce clean non-profiled throughput before tuning. Run this only after Phase -1 passes.

Rows:

```text
D/E1 dense control
B/E32 EP1 allgather
C/E32 EP2 alltoall
D/E16 EP2 alltoall
D/E32 EP4 alltoall
```

Dry-run only:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase0_clean_baselines \
  --max-gpus 4 \
  --dry-run
```

Manual submit, only after Phase -1 passes:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase0_clean_baselines \
  --max-gpus 4 \
  --submit-only \
  --force
```

Collect:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase0_clean_baselines \
  --max-gpus 4 \
  --collect-only
```

Check:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.check_h100_moe_phase01 \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --phase phase0
```

Reports:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase0_clean_baseline_check.csv
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase0_clean_baseline_check.md
```

Pass gate:

- Step-time CV below `5%`.
- No OOM or NCCL setup errors.
- Memory below `84GB`, preferably with `10-15%` production headroom.
- Routing/drop metrics healthy.
- Dense D remains around `40%+` proposal MFU.

The checker enforces the hard evidence gates it can observe from collected logs:

```text
max_reserved_gb <= 84
step_time_cv_pct < 5
MoE rows have BRIDGE_MOE_TOKEN_DROP_METRICS evidence
max_dropped_assignment_rate <= 0.001
max_tokens_with_zero_kept_experts == 0
```

The Phase 0 report includes a `next_action` column. Use it to decide the next controlled step:

```text
run_phase1_local_b_e32
run_phase2_d_e32_overlap
run_phase2_d_e16_overlap
run_phase2_c_e32_overlap
candidate_for_lock_or_transfer_validation
fix_baseline_before_tuning
collect_missing_gate_evidence
```

## Phase 1: B/E32 Local BF16

Purpose: isolate local E32 MoE overhead without expert-parallel all-to-all communication.

Only run this if Phase 0 recommends:

```text
next_action=run_phase1_local_b_e32
recommended_stage=h100_k200_ad_phase1_b_e32_local_bf16
```

Rows:

```text
B/E32 EP1 allgather MBS16 GBS128
B/E32 EP1 allgather MBS32 GBS128
B/E32 EP1 allgather MBS32 GBS256
```

Dry-run first:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase1_b_e32_local_bf16 \
  --max-gpus 4 \
  --dry-run
```

Manual submit:

This stage is only three single-GPU B/E32 rows. Submit all rows only when the
queue is isolated enough that user-level cancellations from other workflows are
not expected.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase1_b_e32_local_bf16 \
  --max-gpus 4 \
  --submit-only \
  --force
```

Collect:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase1_b_e32_local_bf16 \
  --max-gpus 4 \
  --collect-only
```

Check:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.check_h100_moe_phase01 \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --phase phase1
```

Gate:

```text
B/E32 >= 20% proposal MFU near-term
B/E32 22-24% proposal MFU stretch
step_time_cv_pct < 5
memory safe
drop metrics healthy
```

Current result:

- All three Phase 1 rows were cancelled by the current user id before normal
  completion. The collector now marks them `cancelled` rather than `ok`.
- MBS16 GBS128 counted only 3 final-window points and is not usable.
- MBS32 GBS128 counted 12 points and reached `219551.09 tok/s/GPU`
  (`25.34%` proposal MFU), but reserved `92.608GB` and was cancelled.
- MBS32 GBS256 counted only 5 final-window points and reached
  `230679.34 tok/s/GPU` (`26.62%` proposal MFU), but reserved `92.608GB` and
  was cancelled.
- Do not promote MBS32. B/E32 remains near-term ready via the clean Phase 0
  MBS16 baseline (`21.00%` proposal MFU), while stretch requires a clean rerun
  or a memory-relief path.

## Phase 2: EP Overlap

Purpose: test all-to-all overlap only after Phase -1 transport is clean and Phase 0 baselines are reproducible.

Run this if Phase 0 recommends any of:

```text
next_action=run_phase2_d_e32_overlap
next_action=run_phase2_d_e16_overlap
next_action=run_phase2_c_e32_overlap
recommended_stage=h100_k200_ad_phase2_ep_overlap
```

For C/E32, use the controlled subset stage instead of the broad mixed stage:

```text
next_action=run_phase2_c_e32_overlap
recommended_stage=h100_k200_ad_phase2_c_e32_overlap
```

Rows:

```text
D/E32 EP4 alltoall MBS4 GBS128 overlap
D/E32 EP4 alltoall MBS4 GBS256 overlap
D/E16 EP2 alltoall MBS8 GBS128 overlap
D/E16 EP2 alltoall MBS8 GBS256 overlap
C/E32 EP2 alltoall MBS8 GBS128 overlap
C/E32 EP2 alltoall MBS8 GBS256 overlap
```

Dry-run first:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase2_ep_overlap \
  --max-gpus 4 \
  --dry-run
```

Manual submit:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase2_ep_overlap \
  --max-gpus 4 \
  --limit 2 \
  --submit-only \
  --force
```

Collect:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase2_ep_overlap \
  --max-gpus 4 \
  --limit 2 \
  --collect-only
```

Check:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.check_h100_moe_phase01 \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --phase phase2
```

Gate:

```text
D/E32 >= 16% proposal MFU near-term, 18.5% stretch
D/E16 >= 22% proposal MFU near-term, 26.5% stretch
C/E32 >= 18.5-20% proposal MFU
overlap row improves tok/s/GPU by >=10% or shows clear overlap evidence
step_time_cv_pct < 5
memory safe
drop metrics healthy
```

Current D/E32 result:

- Phase 0 baseline: `40143.33 tok/s/GPU`, `14.36%` proposal MFU.
- GBS128 overlap: rejected due lower throughput, `92.365GB` reserved, and CV
  above gate.
- GBS256 overlap: rejected because it improved only `+4.49%`, reached only
  `15.00%` proposal MFU, and reserved `84.024GB`.
- Stop condition reached for this overlap-only path. Do not submit the remaining
  Phase 2 rows from this stage until the next controlled path is chosen.

## Phase 2: C/E32-Only EP Overlap Subset

Purpose: test C/E32 EP2 all-to-all overlap without passing through the D/E16
memory-gated rows in the broad Phase 2 stage.

Rows:

```text
C/E32 EP2 alltoall MBS8 GBS128 overlap
C/E32 EP2 alltoall MBS8 GBS256 overlap
```

Dry-run:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase2_c_e32_overlap \
  --max-gpus 4 \
  --dry-run \
  --force
```

Submit:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase2_c_e32_overlap \
  --max-gpus 4 \
  --submit-only \
  --force
```

Collect:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase2_c_e32_overlap \
  --max-gpus 4 \
  --collect-only
```

Check:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.check_h100_moe_phase01 \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --phase phase2
```

Gate:

```text
C/E32 >= 18.5-20% proposal MFU
overlap row improves tok/s/GPU by >=10% or hits the near-term MFU gate
step_time_cv_pct < 5
max_reserved_gb <= 84
drop metrics healthy / dropless config proven
```

Current C/E32 result:

- Phase 0 C/E32 EP2 baseline: `80117.36 tok/s/GPU`, `16.96%` proposal MFU,
  `75.676GB` reserved.
- C/E32 EP2 MBS8 GBS128 overlap: health pass but optimization fail,
  `46728.82 tok/s/GPU`, `9.89%` proposal MFU, `76.137GB` reserved.
- C/E32 EP2 MBS8 GBS256 overlap: health pass and optimization pass,
  `92614.02 tok/s/GPU`, `19.61%` proposal MFU, `+15.598%` throughput over
  baseline, `76.261GB` reserved.
- Decision: C/E32 GBS256 overlap is the current candidate for lock/profile.
  Profile only this winner if bottleneck attribution is needed.

## Phase 2D: C/E32 Winner Nsys Profile

Purpose: profile only the clean C/E32 GBS256 overlap winner. This is diagnostic
only; do not use profiled throughput for promotion.

Stage:

```text
h100_k200_ad_phase2_c_e32_nsys_winner
```

Row:

```text
C/E32 EP2 alltoall MBS8 GBS256 overlap, Nsys capture steps 32-48
```

Current result:

- Slurm job `1896488` completed with exit `0:0` in `00:10:04`.
- Nsys status: `ok`.
- Profile artifact:
  `outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase2_c_e32_nsys_winner/thesis_switch_moe/thesis_c/g2/phase2_c_e32_ep2_a2a_mbs8_gbs256_overlap_nsys/nsys/profile.nsys-rep`
- Phase summary:
  - communication: `37.85%`
  - torch elementwise: `18.81%`
  - TE GEMM: `17.80%`
  - dispatch/permute: `14.62%`
  - attention: `4.54%`
  - optimizer: `1.30%`
  - router: `0.27%`
- Top kernels:
  - `ncclDevKernel_SendRecv`: `37.6%`
  - `ncclDevKernel_AllGather_RING_LL`: `12.8%`
- Interpretation: the C/E32 winner is still dominated by NCCL communication
  and dispatch/permutation work, not by dense Transformer/TE GEMM. The GBS256
  gain likely comes from amortization/overlap, but remaining headroom requires
  reducing exposed collectives and dispatch overhead rather than tuning dense
  GEMMs.

## Phase 2: D/E16-Only EP Overlap Subset

Purpose: test the already planned D/E16 EP2 overlap rows without rerunning the
failed D/E32 rows in the broad Phase 2 stage.

Stage:

```text
h100_k200_ad_phase2_d_e16_overlap
```

Rows:

```text
D/E16 EP2 alltoall MBS8 GBS128 overlap
D/E16 EP2 alltoall MBS8 GBS256 overlap
```

Dry-run:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase2_d_e16_overlap \
  --max-gpus 4 \
  --dry-run
```

Submit:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase2_d_e16_overlap \
  --max-gpus 4 \
  --submit-only
```

Collect:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase2_d_e16_overlap \
  --max-gpus 4
```

Gate:

```text
D/E16 >= 22% proposal MFU near-term
CV < 5%
reserved memory <= 84GB, or explicitly mark as memory-gated
```

Current result:

- Slurm jobs `1896516` and `1896517` completed with exit `0:0`.
- GBS128 overlap: `67669.27 tok/s/GPU`, `24.20%` proposal MFU,
  `+13.72%` throughput over Phase 0 baseline, CV `1.432%`,
  `96.087GB` reserved.
- GBS256 overlap: `69730.27 tok/s/GPU`, `24.94%` proposal MFU,
  `+17.18%` throughput over Phase 0 baseline, CV `1.548%`,
  `95.074GB` reserved.
- Decision: D/E16 overlap reaches the near-term MFU target and is stable, but
  both rows fail the memory gate. Do not promote these rows directly; use them
  as the target shape for a memory-relief follow-up.

## Phase 2D: D/E32 Baseline Nsys Profile

Purpose: profile the current best clean D/E32 EP4 baseline before any Phase 3
memory-relief or dispatcher ablation. This is diagnostic only; do not use
profiled throughput for promotion.

Stage:

```text
h100_k200_ad_phase2_d_e32_nsys_baseline
```

Row:

```text
D/E32 EP4 alltoall MBS4 GBS128 no-overlap baseline, Nsys capture steps 32-48
```

Dry-run:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase2_d_e32_nsys_baseline \
  --max-gpus 4 \
  --dry-run
```

Submit:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase2_d_e32_nsys_baseline \
  --max-gpus 4 \
  --submit-only
```

Collect:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase2_d_e32_nsys_baseline \
  --max-gpus 4
```

Current result:

- Slurm job `1896518` completed with exit `0:0`.
- Nsys status: `ok`.
- Profile artifact:
  `outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase2_d_e32_nsys_baseline/thesis_switch_moe/thesis_d/g4/phase2_d_e32_ep4_a2a_mbs4_gbs128_baseline_nsys/nsys/profile.nsys-rep`
- Phase summary:
  - communication: `55.25%`
  - torch elementwise: `15.17%`
  - TE GEMM: `13.85%`
  - dispatch/permute: `5.59%`
  - attention: `3.44%`
  - optimizer: `2.57%`
  - router: `0.21%`
- Top kernel: `ncclDevKernel_SendRecv`, `54.9%`.
- Interpretation: D/E32 is primarily communication-bound in the current EP4
  alltoall shape. Dense Transformer GEMM is not the dominant wall.

## Phase 3A: D/E16 Memory Relief

Purpose: keep the successful D/E16 EP2 overlap shape (`MBS8`, `GBS256`) and
test whether optimizer-state memory relief makes it promotable. This does not
change the model architecture, tokenizer, sequence length, router, capacity, or
drop policy.

Stage:

```text
h100_k200_ad_phase3_d_e16_memory_relief
```

Rows:

```text
D/E16 EP2 alltoall MBS8 GBS256 overlap + distributed optimizer
D/E16 EP2 alltoall MBS8 GBS256 overlap + distributed optimizer + precision-aware optimizer
```

Submit:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase3_d_e16_memory_relief \
  --max-gpus 4 \
  --submit-only \
  --rerun-status dry_run
```

Collect:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase3_d_e16_memory_relief \
  --max-gpus 4 \
  --collect-only
```

Gate:

```text
D/E16 >= 22% proposal MFU
CV < 5%
reserved memory <= 84GB
no dropped-token or zero-kept-expert regression
```

Current result:

- Jobs `1896520` and `1896521` completed with exit `0:0`.
- Both jobs were exclusive node allocations; Slurm accounting reports
  `gres/gpu:h100=4` even though the logical training shape used `2` ranks.
- Distributed optimizer only: `67944.63 tok/s/GPU`, `24.30%` proposal MFU,
  CV `0.803%`, but failed memory gate at `90.717GB` reserved.
- Distributed optimizer + precision-aware optimizer: `70255.40 tok/s/GPU`,
  `25.13%` proposal MFU, CV `1.305%`, and passed memory gate at `79.369GB`
  reserved.
- Decision: promote the precision-aware optimizer row as the current D/E16
  near-term candidate. It is below the original `26.5%` planning assumption but
  above the `22%` near-term gate and memory-safe.

## Phase 3B: D/E32 Communication Layout

Purpose: D/E32 is dominated by exposed NCCL `SendRecv` in the current EP4
alltoall profile. Test a smaller EP degree and one flex/DeepEP path with the
same scientific recipe.

Stage:

```text
h100_k200_ad_phase3_d_e32_comm_layout
```

Rows:

```text
D/E32 EP2 alltoall MBS4 GBS128 no overlap
D/E32 EP2 alltoall MBS4 GBS256 overlap
D/E32 EP4 flex/DeepEP MBS4 GBS128 no overlap
```

Gate:

```text
D/E32 >= 16% proposal MFU near-term, 18.5% stretch
CV < 5%
reserved memory <= 84GB
no dropped-token or zero-kept-expert regression
```

Current result:

- Jobs `1896524`, `1896525`, and `1896526` ran as short H100 jobs.
- D/E32 EP2 alltoall MBS4 GBS128 failed with CUDA OOM before a usable
  throughput window.
- D/E32 EP2 alltoall MBS4 GBS256 overlap also failed with CUDA OOM before a
  usable throughput window.
- D/E32 EP4 flex/DeepEP failed before training with
  `NVSHMEM is disable during compilation`.
- Decision: no Phase 3 D/E32 candidate is promotable. Keep the Phase 0 EP4
  alltoall baseline for budget accounting for now, and the next D/E32 path
  must be memory relief for EP2 or a correctly built DeepEP/NVSHMEM stack
  before more short performance probes.

## Phase 3C: D/E32 EP2 Memory Relief

Purpose: retry the D/E32 EP2 layout only with optimizer-state memory relief,
because the plain EP2 rows OOMed before usable throughput evidence.

Stage:

```text
h100_k200_ad_phase3_d_e32_ep2_memory_relief
```

Rows:

```text
D/E32 EP2 alltoall MBS4 GBS128 + distributed optimizer + precision-aware optimizer
D/E32 EP2 alltoall MBS4 GBS256 overlap + distributed optimizer + precision-aware optimizer
```

Current result:

- Jobs `1896527` and `1896528` ran as short H100 jobs.
- GBS128/no-overlap completed with exit `0:0` in `13:12`, but failed the
  memory gate: `41475.20 tok/s/GPU`, `14.83%` proposal MFU, CV `1.231%`,
  and `91.337GB` reserved.
- GBS256/overlap reached a faster partial window but timed out at the
  20-minute cap and failed the memory gate: `47256.14 tok/s/GPU`, `16.90%`
  proposal MFU, CV `1.480%`, and `96.056GB` reserved.
- Decision: no D/E32 EP2 memory-relief row is promotable. The GBS256 signal
  reaches the near-term MFU target, but it is not usable because it timed out
  and runs too close to H100 memory capacity. Keep the Phase 0 D/E32 EP4
  alltoall baseline for budget accounting until a lower-memory D/E32 path is
  prepared, such as recipe-wide FP8 validation or a corrected DeepEP/NVSHMEM
  stack.

## Phase 3D: D/E32 FP8 Memory Probe

Purpose: test whether FP8 current scaling provides enough D/E32 memory relief
and communication/compute improvement to create a promotable short-run
candidate. This is a systems ablation only. Do not promote FP8 into Stage 1
production unless BF16-vs-FP8 loss and routing behavior are validated and FP8
is applied recipe-wide.

Stage:

```text
h100_k200_ad_phase3_d_e32_fp8_memory_probe
```

Rows:

```text
D/E32 EP4 alltoall MBS4 GBS128 + FP8 current scaling
D/E32 EP2 alltoall MBS4 GBS128 + FP8 current scaling + distributed optimizer + precision-aware optimizer
D/E32 EP2 alltoall MBS4 GBS256 overlap + FP8 current scaling + distributed optimizer + precision-aware optimizer
```

Dry-run:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase3_d_e32_fp8_memory_probe \
  --max-gpus 4 \
  --dry-run
```

Current dry-run verification:

- Dry-run produced exactly `3` rows.
- All rows use `time_limit=00:20:00`, `train_iters=240`, `warmup_iters=48`,
  `log_interval=8`, no Nsys, no validation, and no checkpoint saving.
- Router and dropless recipe constraints remain fixed:
  `model.moe_router_dtype=fp32`,
  `model.moe_router_padding_for_fp8=false`,
  `model.moe_expert_capacity_factor=null`, and
  `model.moe_pad_expert_input_to_capacity=false`.
- The EP4 row uses `4` GPUs, EP4, MBS4, GBS128, alltoall, and no EP overlap.
- The EP2 GBS128 row uses `2` GPUs, EP2, MBS4, GBS128, alltoall,
  distributed optimizer, precision-aware optimizer, and no EP overlap.
- The EP2 GBS256 row uses `2` GPUs, EP2, MBS4, GBS256, alltoall,
  distributed optimizer, precision-aware optimizer, and inherited EP overlap.

Submission result:

- Jobs `1896575`, `1896576`, and `1896577` ran as bounded H100 jobs.
- EP4 FP8 completed with exit `0:0` in `08:51`.
- Both EP2 FP8 rows timed out at the `20:00` walltime cap.

Collected Phase 3D check:

```text
phase3_d_e32_ep4_a2a_mbs4_gbs128_fp8_current:
  status=ok, health=pass, optimization=fail
  38157.79 tok/s/GPU, 13.65% proposal MFU
  -4.946% throughput vs BF16 D/E32 EP4 baseline
  73.937GB reserved, CV 4.202%

phase3_d_e32_ep2_a2a_mbs4_gbs128_fp8_precision_aware:
  status=timeout, health=fail, optimization=fail
  21620.66 tok/s/GPU, 7.73% proposal MFU
  95.420GB reserved, CV 2.910%

phase3_d_e32_ep2_a2a_mbs4_gbs256_overlap_fp8_precision_aware:
  status=timeout, health=fail, optimization=fail
  42070.26 tok/s/GPU, 15.05% proposal MFU
  95.867GB reserved, CV 6.404%
```

Decision:

- No Phase 3D FP8 row is promotable.
- FP8 current scaling does not improve the production D/E32 shape in this
  short-run evidence. The only health-passing row is slower than the BF16
  baseline, and EP2 remains memory/time gated.
- Keep the Phase 0 D/E32 EP4 alltoall baseline for budget accounting.
- The next D/E32 path should not be another FP8 current-scaling retry. Higher
  leverage options are a corrected DeepEP/NVSHMEM stack, a different
  production-safe memory strategy, or accepting the measured D/E32 multiplier
  in the compute budget.

Submit command used:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase3_d_e32_fp8_memory_probe \
  --max-gpus 4 \
  --submit-only \
  --force
```

Collect:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile h100_thesis_fw2_k200_32b_sp64k_train_base \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --stage h100_k200_ad_phase3_d_e32_fp8_memory_probe \
  --max-gpus 4 \
  --collect-only
```

Gate:

```text
D/E32 >= 16% proposal MFU near-term, 18.5% stretch
CV < 5%
reserved memory <= 84GB
no timeout, OOM, NCCL/setup error, dropped-token regression, or zero-kept-expert regression
```

Check Phase 3:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.check_h100_moe_phase01 \
  --output-root outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621 \
  --phase phase3
```

## Phase 3E: D/E32 EP4 MBS8 Precision Probe

Purpose: test whether D/E32 can use a larger EP4 MBS8 shape with precision-aware optimizer and, if needed, selective `moe_act` recompute.

Rows:

```text
D/E32 EP4 alltoall MBS8 GBS128 precision-aware optimizer
D/E32 EP4 alltoall MBS8 GBS128 precision-aware optimizer + selective moe_act recompute
```

Observed results:

```text
phase3e_d_e32_ep4_a2a_mbs8_gbs128_precision_aware:
  53524.99 tok/s/GPU, 19.14% proposal MFU, 74.608GB reserved, CV 5.496%
  rejected because CV exceeded the 5% health gate

phase3e_d_e32_ep4_a2a_mbs8_gbs128_precision_recompute_moe_act:
  49362.41 tok/s/GPU, 17.65% proposal MFU, 61.849GB reserved, CV 4.336%
  accepted as the near-term D/E32 candidate
```

Artifacts:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase3e_d_e32_ep4_mbs8_precision_probe_check.csv
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase3e_d_e32_ep4_mbs8_precision_probe_check.md
```

Decision:

- Do not promote the faster precision-only row from this run because it failed the CV gate.
- Use the recompute row for near-term D/E32 budget/lock accounting.
- D/E32 now meets the near-term `>=16%` MFU target, but not the `18.5%` stretch target under a health-gated row.

## Recompute Stage 1 Budget

After collecting the latest successful Phase 0/1/2/3 rows, recompute the Stage
1 budget from the measured `tok/s/GPU` values:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.throughput.recompute_h100_scaling_budget \
  --results-csv outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/all_probe_results.csv \
  --output-dir outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/budget
```

Budget artifacts:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/budget/h100_scaling_law_gpu_hour_budget.csv
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/budget/h100_scaling_law_gpu_hour_budget_summary.json
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/budget/h100_scaling_law_gpu_hour_budget.md
```

The budget uses measured `median_tokens_per_second_per_gpu` from clean
non-profiled, memory-passing rows when available. Diagnostic Nsys rows and
memory-gated rows are excluded by default. Rows with `step_time_cv_pct >= 5`
are also excluded from measured winner selection. For multi-GPU EP rows,
GPU-hours are computed as:

```text
GPU-hours = tokens / tok/s/GPU / 3600
wall-hours = GPU-hours / selected GPU count
```

This avoids double-counting EP2/EP4 rows where aggregate throughput is already distributed across multiple GPUs.

Current refreshed estimate after Phase 3E with the stability-gated D/E32 row:

```text
3396.364 logical H100 GPU-hours
```

## Lock Candidate Production Configs

After Phase 0/1/2 collection and budget recomputation, generate the candidate lock table from the same measured rows.

For an intermediate near-term goal-loop decision:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.thesis.select_thesis_h100_local_configs \
  --results-csv outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/all_probe_results.csv \
  --output-dir outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/locked_configs_near_term \
  --mfu-gate-profile near-term \
  --allow-incomplete
```

For the final planning target table, rerun without `--allow-incomplete` and with the default planning gates:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.thesis.select_thesis_h100_local_configs \
  --results-csv outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/all_probe_results.csv \
  --output-dir outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/locked_configs_planning
```

Lock-table artifacts:

```text
locked_h100_local_core_configs.csv
locked_h100_local_core_configs.json
locked_h100_local_core_configs.md
rejected_h100_local_core_candidates.csv
```

The selector requires `status=ok`, proposal MFU, `tok/s/GPU`, `step_time_cv_pct < 5`, reserved memory within the configured gate, and MoE drop metrics. For multi-GPU EP rows, it computes logical GPU-hours from `tok/s/GPU` and wall-hours by dividing by the selected GPU count.

## Phase 4 / 4B: Missing Lock Rows

Purpose: complete lower-risk A/B/C/D local rows after the high-leverage D/E32,
D/E16, and C/E32 rows have near-term candidates.

Dry-run and collection status:

```text
h100_k200_ad_phase4_missing_lock_rows: 11 rows
h100_k200_ad_phase4b_missing_lock_refine: 10 rows
```

Latest Phase 4B Slurm jobs:

```text
1896976-1896985
```

All Phase 4B jobs reached a terminal state. Six completed, three OOMed, and one
D/E4 MBS24 row failed at the memory edge with a CUDA/NCCL allocation error
(`Failed to CUDA calloc async 608 bytes`). No Phase 4B jobs remain in `squeue`.

Useful Phase 4B results:

| Row | Result |
| --- | --- |
| A/E1 MBS64 | `673545.73 tok/s/GPU`, `37.90%` proposal MFU, `59.844GB`, CV `0.062%` |
| A/E1 MBS80 | `666965.19 tok/s/GPU`, `37.53%` proposal MFU, `74.508GB`, CV `1.472%` |
| A/E32 MBS64 | `431051.55 tok/s/GPU`, `24.26%` proposal MFU, `71.762GB`, CV `1.661%` |
| B/E1 MBS64 | `340889.47 tok/s/GPU`, `39.34%` proposal MFU, but `92.161GB` reserved |
| C/E4 MBS32 | `144539.46 tok/s/GPU`, `30.60%` proposal MFU, `84.207GB` reserved |
| D/E4 MBS16 confirm | `87119.97 tok/s/GPU`, `31.16%` proposal MFU, `78.127GB`, CV `0.470%` |

Rejected Phase 4B rows:

```text
A/E4 MBS96: OOM
A/E16 MBS96: OOM
B/E4 MBS64: OOM
D/E4 MBS24: CUDA/NCCL allocation failure at memory edge
```

Latest near-term selector output:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/locked_configs_near_term/locked_h100_local_core_configs.md
```

It locks `9 / 16` rows:

```text
A/E32
B/E16
B/E32
C/E1
C/E16
C/E32
D/E1
D/E16
D/E32
```

Remaining strict near-term selector gaps:

```text
A/E1: 37.90% vs 40.0% dense gate
A/E4: 28.67% vs 31.5% E4 gate
A/E16: 26.33% vs 26.5% E16 gate
B/E1: 39.44% vs 40.0% dense gate
B/E4: 28.73% vs 31.5% E4 gate
C/E4: 30.60% vs 31.5% E4 gate and slightly above memory gate at MBS32
D/E4: 31.22% vs 31.5% E4 gate
```

Latest budget artifact:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/budget/h100_scaling_law_gpu_hour_budget.md
```

It reports `3416.024` logical H100 GPU-hours using measured health-passing
winners for all 16 A-D/E rows. The budget script uses the best measured
health-passing rows even when the stricter production-lock selector marks a row
as slightly below the planning MFU gate.

## Phase 4C: Dense / E4 Cleanup

Purpose: make one last bounded pass over the remaining dense/E4 near-gate rows
and the missing A/E16 row without changing the scientific recipe.

Stage:

```text
h100_k200_ad_phase4c_dense_e4_cleanup: 11 rows
```

Execution:

- Submitted jobs `1896986-1896996`, all single-GPU H100 jobs with
  `00:20:00` walltime.
- All eleven jobs completed with exit `0:0`; no Phase4C jobs remain in
  `squeue`.
- The slowest row was D/E4 MBS18 and completed in `00:14:35`.

Useful Phase4C results:

| Row | Tok/s/GPU | Proposal MFU | Max reserved | Step CV | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| A/E1 MBS64 GBS256 | 676369.73 | 38.06% | 59.844GB | 0.113% | health pass, below dense gate |
| A/E4 MBS80 GBS160 | 515422.73 | 29.00% | 81.290GB | 0.661% | health pass, below E4 gate |
| A/E16 MBS64 GBS256 | 486442.75 | 27.37% | 68.046GB | 0.985% | locked |
| B/E1 MBS32 GBS256 | 343480.08 | 39.64% | 47.089GB | 0.216% | health pass, below dense gate |
| B/E4 MBS48 GBS192 | 255816.80 | 29.52% | 79.650GB | 0.511% | health pass, below E4 gate |
| C/E4 MBS28 GBS168 | 143896.61 | 30.47% | 74.763GB | 0.546% | health pass, below E4 gate |
| D/E4 MBS18 GBS144 | 85292.61 | 30.50% | 84.907GB | 0.537% | memory reject |

Rejected Phase4C health-gate rows:

```text
A/E16 MBS80 GBS160: 27.07% MFU, but 84.155GB reserved
D/E4 MBS18 GBS144: 30.50% MFU, but 84.907GB reserved
```

Artifacts:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase4c_dense_e4_cleanup_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/locked_configs_near_term/locked_h100_local_core_configs.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/budget/h100_scaling_law_gpu_hour_budget.md
```

Latest near-term selector output:

```text
locked=10/16
missing=thesis_a_e1,thesis_a_e4,thesis_b_e1,thesis_b_e4,thesis_c_e4,thesis_d_e4
```

Locked rows:

```text
A/E16, A/E32, B/E16, B/E32, C/E1, C/E16, C/E32, D/E1, D/E16, D/E32
```

Latest measured budget:

```text
3402.992 logical H100 GPU-hours
```

Decision:

- The measured budget is effectively at the `3.4k` raw H100-hour target.
- A/E16 is now locked; the remaining strict gaps are dense A/B and E4 A/B/C/D.
- The remaining E4 rows are stable and memory-safe except D/E4 MBS18, but they
  still miss the strict `31.5%` planning MFU gate.
- Stop submitting additional short jobs in this loop unless a new bounded stage
  is explicitly prepared and approved. The next decision is whether to accept
  the measured budget with remaining E4 near-gate misses, or run a very narrow
  E4-only systems ablation.
