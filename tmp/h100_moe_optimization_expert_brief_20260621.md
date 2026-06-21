# H100 MoE Compute Optimization Expert Brief

Date: 2026-06-21
Repo: `/scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study`

## Objective

We need to compute-optimize the Stage 1 multilingual MoE scaling-law runs on Otus H100 SXM nodes before launching production. The scientific grid should stay fixed:

- Model ladders: A/B/C/D with active parameters `92.8M`, `190.3M`, `349.2M`, `589.8M`
- Expert counts: `E={1,4,16,32}` where `E=1` is dense
- Language counts: `K={1,16,50,200}`
- Sequence length: `2048`
- Tokenizer: thesis `K=200`, 64k SentencePiece tokenizer
- Main routing recipe: Switch-style top-1 MoE, near-dropless

The goal is not to change the scaling-law recipe. The goal is to make the fixed recipe run efficiently enough that Stage 1 fits into the requested H100 reservation.

## Compute Target

Current measured Stage 1 estimate from selected rows:

| Group | Current raw Stage 1 H100h | Share |
| --- | ---: | ---: |
| Dense / E=1 | 552.2 | 13% |
| E=4 | 762.0 | 18% |
| E=16 | 1098.2 | 26% |
| E=32 | 1827.5 | 43% |
| Total | 4239.9 | 100% |

Planning target after optimization:

- Raw Stage 1: about `3.4k` H100h
- With 25% overhead: about `4.2k` H100h
- Planning MFU assumptions:
  - Dense/E1: `40.0%`
  - E4: `31.5%`
  - E16: `26.5%`
  - E32: `18.5%`

This means the highest leverage is E32 first, then E16. Dense is already good and should be treated as a control.

## Hardware and MFU Accounting

Use H100 SXM BF16 dense/non-sparse peak:

```text
P_peak = 989.5e12 FLOP/s/GPU
```

NVIDIA lists `1,979 TFLOP/s` BF16 Tensor Core for H100 SXM with sparsity. We do not use NVIDIA 2:4 structured sparsity, so the dense BF16 denominator is half of that value.

MFU formula used for promotion and compute budgeting:

```text
MFU = 6 * N_act * tokens_per_second_per_gpu / P_peak
GPU-hours = 6 * N_act * D / (MFU * P_peak * 3600)
```

## Source Artifacts

Main calibration output:

```text
outputs/pipeline_runs/h100_k200_ad_mixed_gpu_moe_efficiency_20260619_slurm/analysis/
```

Important files:

```text
selected_rows_for_compute_budget.csv
batch_autotune_selection.csv
batch_autotune_selection.md
failure_boundaries.csv
promotion_report.md
mfu_ranked_results.csv
```

Matrix config:

```text
configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml
```

Relevant existing stages:

```text
h100_k200_ad_mixed_gpu_nsys_autoselect
h100_k200_b_e32_single_gpu_opt_sweep
h100_single_gpu_ep1_e4_selected_opt_sweep
h100_single_gpu_ep1_e4_next_bottleneck_sweep
```

Note: do not submit jobs from this brief. It is for planning and expert review.

## Current Selected Rows

| Ladder | E | GPUs | MBS | Tok/s/GPU | MFU | Top profiler phase | 100B H100h | Stage 1 raw contribution |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| A | 1 | 1 | 64 | 662230.64 | 37.26% | te_gemm | 41.946 | 13.4 |
| B | 1 | 1 | 32 | 342112.89 | 39.48% | te_gemm | 81.195 | 52.0 |
| C | 1 | 1 | 32 | 190837.55 | 40.41% | te_gemm | 145.557 | 186.3 |
| D | 1 | 1 | 16 | 118320.06 | 42.32% | te_gemm | 234.768 | 300.5 |
| A | 4 | 1 | 64 | 496625.94 | 27.95% | torch_elementwise | 55.933 | 17.9 |
| B | 4 | 1 | 32 | 245257.99 | 28.30% | torch_elementwise | 113.259 | 72.5 |
| C | 4 | 1 | 16 | 136352.24 | 28.87% | torch_elementwise | 203.721 | 260.8 |
| D | 4 | 1 | 16 | 86546.16 | 30.95% | torch_elementwise | 320.959 | 410.8 |
| A | 16 | 1 | 64 | 345631.22 | 19.45% | torch_elementwise | 80.368 | 25.7 |
| B | 16 | 1 | 32 | 224939.08 | 25.96% | torch_elementwise | 123.490 | 79.0 |
| C | 16 | 1 | 16 | 128420.12 | 27.19% | torch_elementwise | 216.304 | 276.9 |
| D | 16 | 2 | 8 | 49617.47 | 17.75% | communication | 559.839 | 716.6 |
| A | 32 | 1 | 64 | 274309.63 | 15.44% | torch_elementwise | 101.264 | 32.4 |
| B | 32 | 1 | 16 | 154379.44 | 17.82% | te_gemm | 179.932 | 115.2 |
| C | 32 | 2 | 8 | 76417.91 | 16.18% | communication | 363.498 | 465.3 |
| D | 32 | 4 | 4 | 29272.83 | 10.47% | communication | 948.927 | 1214.6 |

The most important rows to optimize are:

1. `D/E32 EP4 alltoall MBS4`: current `10.47%` MFU, contributes about `1215` raw H100h.
2. `D/E16 EP2 alltoall MBS8`: current `17.75%` MFU, contributes about `717` raw H100h.
3. `C/E32 EP2 alltoall MBS8`: current `16.18%` MFU, contributes about `465` raw H100h.
4. `B/E32 EP1 allgather MBS16/32`: transferable local E32 optimization target.
5. `C/D E4/E16 EP1`: secondary, because E4 is close to target and C/E16 already reaches `27.19%`.

## Known Bottleneck Pattern

Dense:

- Already good: A-D dense are `37-42%` MFU.
- Dominant phase is `te_gemm`.
- Do not optimize first.

Single-GPU MoE / EP1:

- E4 and E16/E32 EP1 are mostly local MoE overhead: `torch_elementwise`, router/permutation, dynamic expert batching, smaller grouped GEMMs.
- No inter-GPU communication, but still significant MoE execution overhead.
- Larger MBS helps until memory edge.

Multi-GPU MoE / EP2/EP4:

- D/E16, C/E32, D/E32 are communication-heavy.
- D/E32 EP4 currently has `communication` at about `54.5%` of profiler phase.
- D/E32 MBS8 OOMed with near-full VRAM (`~99%` observed), so memory relief or FP8 may be needed to test larger MBS.

Important runtime caveat:

- The mixed A-D calibration stage used conservative env settings including `NCCL_IB_DISABLE=1`, `NCCL_NET=Socket`, and `FI_PROVIDER=tcp`.
- For intra-node EP on 2-4 H100s, verify whether NCCL is using NVLink/P2P correctly. Do not assume the old EP numbers are final until transport/topology are confirmed in clean runs.

## Optimization Roadmap

### Phase 0: Measurement Hygiene

Goal: establish reliable clean baselines.

Rules:

- Use non-profiled runs for MFU promotion.
- Use Nsys only after a clean winner is identified.
- Run isolated/exclusive node when possible.
- Disable validation and checkpointing.
- Use at least `160-240` iterations, `32-48` warmup, median post-warmup throughput.
- Report proposal MFU and Megatron MFU separately.
- Track max reserved memory, GPU power/utilization, step-time CV, routing/drop metrics.

Pass criteria:

- Step-time CV below `5%` over measurement window.
- No OOM and no NCCL/setup errors.
- Max reserved memory below `84GB`, preferably with at least `10-15%` headroom for production.
- Aggregate dropped-token rate below `0.1%`; no systematic language-level dropping.

### Phase 1: Local E32 Transfer Probe

Primary target:

```text
B/E32 EP1 allgather
```

Why:

- Transfers to A/B E32 and tells us whether local MoE fragmentation can be improved without EP communication.
- Existing stage: `h100_k200_b_e32_single_gpu_opt_sweep`.

Candidate levers:

- MBS 16 vs 32, possibly 48/64 if memory relief enables it.
- GBS 128 vs 256 to amortize optimizer/host overhead.
- FP8 for expert GEMMs with router kept FP32.
- CUDA graphs for attention/router/preprocess only if stable.
- Precision-aware optimizer only if it reduces memory enough to unlock better MBS.
- Selective recompute only if it unlocks larger MBS; do not accept large recompute overhead unless throughput improves.

Success target:

- B/E32 should reach at least `20%` MFU in clean run.
- Stretch target: `22-24%` if FP8 or graph capture works.
- If B/E32 cannot exceed `18.5-20%`, revise E32 compute budget upward.

### Phase 2: EP Communication Fix for C/D

Primary targets:

```text
C/E32 EP2 alltoall
D/E16 EP2 alltoall
D/E32 EP4 alltoall
```

Candidate levers:

- Verify NCCL transport/topology and remove any socket fallback for H100 intra-node runs.
- Compare alltoall baseline vs alltoall with:
  - `model.overlap_moe_expert_parallel_comm=true`
  - `model.delay_wgrad_compute=true`
  - `CUDA_DEVICE_MAX_CONNECTIONS=8`
- Test GBS 128 vs 256 to ensure enough gradient accumulation microbatches for overlap.
- Test MBS at memory edge:
  - D/E16 EP2: MBS8 baseline, MBS16 only if memory relief works.
  - D/E32 EP4: MBS4 baseline, MBS8 only with memory relief/FP8.
  - C/E32 EP2: MBS8 baseline, MBS16 only if clean and not memory-risky.
- If installed, test `flex` dispatcher with DeepEP on only the best EP rows.
- Run Nsys only on clean winners to confirm exposed NCCL/alltoall is reduced or overlapped.

Success targets:

- C/E32: from `16.18%` to at least `18.5-20%` MFU.
- D/E16: from `17.75%` to at least `22%` near-term, stretch `26.5%`.
- D/E32: from `10.47%` to at least `16%` near-term, stretch `18.5%`.
- If D/E32 remains below `16%`, keep E32 in the scaling law but compute-budget it separately.

### Phase 3: Memory Relief for Larger MBS

Use only if Phase 1/2 shows larger MBS would help but OOMs.

Candidate levers:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Precision-aware optimizer if supported by the Bridge/MCore stack.
- FP8 activations/expert GEMMs, router FP32.
- Selective recompute modules, only if net throughput improves.
- Avoid full-layer recompute unless no other path exists.

Pass criteria:

- Larger MBS must improve tokens/s/GPU, not just fit.
- Memory headroom must remain sufficient for production training, eval, and checkpointing.

### Phase 4: Secondary E4/E16 EP1 Cleanup

Targets:

```text
D/E4 EP1
C/E4 EP1
A/E16 EP1
B/E16 EP1
C/E16 EP1
```

## Current Evidence Update

Latest authoritative artifacts are under:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/
```

Current near-term locked measured rows:

| Core row | Candidate | Tok/s/GPU | Proposal MFU | Max reserved | Step CV |
| --- | --- | ---: | ---: | ---: | ---: |
| B/E32 | `phase0_b_e32_ep1_ag_mbs16_clean` | 181937.05 | 21.00% | 62.915GB | 3.782% |
| C/E32 | `phase2_c_e32_ep2_a2a_mbs8_gbs256_overlap` | 92614.02 | 19.61% | 76.261GB | 3.932% |
| D/E1 | `phase0_d_dense_g1_mbs16_clean` | 116726.33 | 41.75% | 57.888GB | 0.347% |
| D/E16 | `phase3_d_e16_ep2_a2a_mbs8_gbs256_precision_aware` | 70255.40 | 25.13% | 79.369GB | 1.305% |
| D/E32 | `phase3e_d_e32_ep4_a2a_mbs8_gbs128_precision_recompute_moe_act` | 49362.41 | 17.65% | 61.849GB | 4.336% |

D/E32 Phase 3E note:

- The faster precision-aware-only row reached `53524.99 tok/s/GPU` and `19.14%` proposal MFU, but it is not promotable from this run because step-time CV was `5.496%`.
- The selective `moe_act` recompute row is slower but passes health gates and gives a stable near-term D/E32 candidate above the `16%` MFU target.

Current health-gated Stage 1 estimate:

```text
3396.364 logical H100 GPU-hours
```

The budget script now excludes measured winners with `step_time_cv_pct >= 5`, in addition to excluding diagnostic Nsys rows and memory-gated rows. This keeps compute-budget accounting aligned with the lock-table health gates.

Why later:

- E4 is already close to planning target (`31.5%`).
- C/E16 already hits `27.19%`.
- Compute leverage is smaller than D/E32 and D/E16.

Candidate levers:

- Confirm clean non-Nsys MFU.
- Test GBS amortization.
- Test CUDA graphs on local overhead rows only if B/E32 local probe indicates benefit.
- Test FP8 only after BF16 clean confirmation.

## Goal Loop for Expert Review

Please review this plan against current NVIDIA/Megatron-Core/Megatron-Bridge H100 MoE best practices and propose an exact step-by-step goal loop.

Requested expert output:

1. Confirm or revise the prioritized bottleneck list.
2. For each phase, specify exact config flags/env vars to test.
3. Define the smallest experiment matrix that can distinguish:
   - local MoE overhead
   - expert GEMM size/fragmentation
   - router/permutation overhead
   - exposed EP all-to-all communication
   - host/optimizer/launch overhead
   - memory ceiling
4. Define clear pass/fail gates for each experiment.
5. Explain how each optimized result should transfer to the other A-D/E configurations.
6. State when to stop optimizing and accept a measured compute budget.
7. Identify any changes that would confound the Stage 1 scaling law and should be kept as systems-only ablations.

Expected goal-loop shape:

```text
Goal 1: Cleanly reproduce current selected rows without profiler distortion.
  Success: clean median throughput within expected range, CV <5%, memory safe.
  Failure action: fix launcher/env/data path before tuning.

Goal 2: Optimize local E32 using B/E32 EP1.
  Success: >=20% MFU clean, or clear proof that local MoE overhead is the wall.
  Transfer: A/B E32 and local part of C/D E32.

Goal 3: Optimize EP communication using C/E32 and D/E16/D/E32.
  Success: visible reduction/overlap of NCCL/alltoall in Nsys and clean MFU improvement.
  Transfer: all EP2/EP4 C/D production rows.

Goal 4: Unlock memory-edge MBS only if throughput improves.
  Success: larger MBS gives higher tokens/s/GPU with production-safe memory headroom.
  Transfer: C/D E4/E16/E32 rows near memory ceiling.

Goal 5: Confirm final selected rows.
  Success: clean non-profiled rows meet planning MFU targets or produce a revised budget.
  Output: locked production config table for all A-D/E rows.
```

## Recommended Do-Not-Cross Lines

- Do not change Stage 1 architecture family, router top-k, tokenizer, sequence length, or dropless policy to gain throughput.
- Do not use NVIDIA 2:4 structured sparsity for Stage 1; that would change the recipe.
- Do not use Nsys throughput as promotion throughput.
- Do not tune capacity factor/drop behavior per row unless it is explicitly labeled as systems-only ablation.
- Do not accept a faster row if it has unstable routing, token dropping, or too little memory headroom for production.

## Open Questions for Expert

1. Is FP8 acceptable as a Stage 1 recipe-wide optimization if router remains FP32 and loss behavior is validated, or should it remain a systems-only ablation?
2. Is DeepEP/flex available and stable in this Bridge/MCore environment on Otus H100 nodes?
3. Are the current EP alltoall rows using optimal intra-node NVLink/NCCL transport, or do env settings force a slow fallback?
4. Should D/E32 use EP4, EP2 with memory relief, or a different parallelism layout?
5. Which CUDA graph scopes are safe for dropless MoE in this Bridge/MCore version?
6. Which metrics should be added to logs before production to prove routing health across K=1/16/50/200?

## Latest Evidence After Phase 4 / 4B

Authoritative output root:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621
```

The Phase4/Phase4B cleanup stages were run as real bounded H100 jobs after the
high-leverage D/E32, D/E16, and C/E32 rows had near-term candidates.

Stage integrity:

- `h100_k200_ad_phase4_missing_lock_rows`: `11` rows.
- `h100_k200_ad_phase4b_missing_lock_refine`: `10` rows.
- `h100_k200_ad_phase3_d_e32_fp8_memory_probe`: restored to `3` rows after the
  YAML tail was repaired.

Phase4B outcomes:

| Row | Status | Tok/s/GPU | Proposal MFU | Max reserved | Step CV |
| --- | --- | ---: | ---: | ---: | ---: |
| A/E1 MBS64 | ok | 673545.73 | 37.90% | 59.844GB | 0.062% |
| A/E1 MBS80 | ok | 666965.19 | 37.53% | 74.508GB | 1.472% |
| A/E4 MBS96 | OOM | - | - | - | - |
| A/E16 MBS96 | OOM | - | - | - | - |
| A/E32 MBS64 | ok | 431051.55 | 24.26% | 71.762GB | 1.661% |
| B/E1 MBS64 | ok but memory-gated | 340889.47 | 39.34% | 92.161GB | 0.131% |
| B/E4 MBS64 | OOM | - | - | - | - |
| C/E4 MBS32 | ok but gate miss | 144539.46 | 30.60% | 84.207GB | 0.561% |
| D/E4 MBS16 confirm | ok | 87119.97 | 31.16% | 78.127GB | 0.470% |
| D/E4 MBS24 | failed | - | - | - | - |

D/E4 MBS24 failure signature:

```text
torch.distributed.DistBackendError: NCCL error ... Failed to CUDA calloc async 608 bytes
```

Interpretation: this is a memory-edge CUDA/NCCL allocation failure during MoE
metric synchronization, not useful evidence that MBS24 is a viable production
shape.

Latest selector and budget:

```text
near-term locked rows: 9 / 16
latest measured budget: 3416.024 logical H100 GPU-hours
```

Locked rows:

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

Remaining strict selector gaps:

```text
A/E1: 37.90% vs 40.0% dense gate
A/E4: 28.67% vs 31.5% E4 gate
A/E16: 26.33% vs 26.5% E16 gate
B/E1: 39.44% vs 40.0% dense gate
B/E4: 28.73% vs 31.5% E4 gate
C/E4: 30.60% vs 31.5% E4 gate and slightly above 84GB memory gate at MBS32
D/E4: 31.22% vs 31.5% E4 gate
```

Current conclusion:

- The total measured Stage 1 budget is close to the planning target.
- The remaining optimization is no longer dominated by D/E32; it is mostly
  strict-lock cleanup for dense/E4 near misses and memory-edge E4 MBS attempts.
- Do not rerun broad D/E32 stages now. Further work should be narrow and
  budget-controlled: dense/E4 near-gate confirmations, C/E4 memory-safe shape,
  and possibly a very small lower-MBS retry for A/B E4 if higher MBS OOMs.

## Latest Evidence After Phase 4C

Phase4C added a bounded dense/E4 cleanup stage and was run as real short H100
jobs under:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621
```

Stage:

```text
h100_k200_ad_phase4c_dense_e4_cleanup
```

Execution:

- Jobs `1896986-1896996` all completed with exit `0:0`.
- All rows were single-GPU H100 jobs capped at `00:20:00`.
- No Phase4C jobs remain in `squeue`.

Key Phase4C results:

| Row | Tok/s/GPU | Proposal MFU | Max reserved | Step CV | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| A/E1 MBS64 GBS256 | 676369.73 | 38.06% | 59.844GB | 0.113% | health pass, below dense gate |
| A/E4 MBS80 GBS160 | 515422.73 | 29.00% | 81.290GB | 0.661% | health pass, below E4 gate |
| A/E16 MBS64 GBS256 | 486442.75 | 27.37% | 68.046GB | 0.985% | locked |
| B/E1 MBS32 GBS256 | 343480.08 | 39.64% | 47.089GB | 0.216% | health pass, below dense gate |
| B/E4 MBS48 GBS192 | 255816.80 | 29.52% | 79.650GB | 0.511% | health pass, below E4 gate |
| C/E4 MBS28 GBS168 | 143896.61 | 30.47% | 74.763GB | 0.546% | health pass, below E4 gate |
| D/E4 MBS18 GBS144 | 85292.61 | 30.50% | 84.907GB | 0.537% | memory reject |

Updated selector and budget:

```text
near-term locked rows: 10 / 16
missing rows: A/E1, A/E4, B/E1, B/E4, C/E4, D/E4
latest measured budget: 3402.992 logical H100 GPU-hours
```

Interpretation:

- The measured Stage 1 budget is now effectively at the `3.4k` raw H100-hour
  planning target.
- The largest earlier risk rows are no longer the immediate blocker:
  D/E32, D/E16, C/E32, B/E32, A/E32, and A/E16 have near-term locked rows.
- Remaining gaps are strict dense/E4 planning-MFU misses. They are stable and
  mostly memory-safe, but do not reach the planning gates.
- Do not run another broad optimization stage without a new bounded stage and
  explicit approval. The next decision is whether to accept the measured budget
  for Stage 1 planning or spend a small amount on an E4-only systems ablation.
