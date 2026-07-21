# H100 Stage 1 MoE Optimization Summary

Date: 2026-06-21

This note records the durable changes behind the Stage 1 H100 optimization loop
for the fixed multilingual MoE scaling-law grid. The scientific recipe was kept
fixed: A-D ladders, `E={1,4,16,32}`, K200 64k tokenizer/data path, sequence
length 2048, Switch-style top-1 near-dropless MoE.

## Result

The measured Stage 1 estimate improved from `4239.9` to `2879.9` logical H100
GPU-hours, saving about `1360.0` H100-hours (`32.1%`).

| Group | Before H100h | Current H100h | Saved |
| --- | ---: | ---: | ---: |
| E1 | 552.2 | 555.3 | -3.1 |
| E4 | 762.0 | 741.2 | 20.8 |
| E16 | 1098.2 | 736.5 | 361.7 |
| E32 | 1827.5 | 846.8 | 980.7 |
| Total | 4239.9 | 2879.9 | 1360.0 |

## Main MFU Improvements

The largest gains came from the E16/E32 MoE rows, especially D/E32, D/E16, and
C/E32. Dense was already healthy and stayed mostly unchanged.

| Row | Before MFU | Current MFU | Change | Main change |
| --- | ---: | ---: | ---: | --- |
| A/E16 | 19.45% | 30.08% | +10.63 pp | Phase40 TE op-fuser MBS64/GBS256 |
| D/E16 | 17.75% | 29.57% | +11.82 pp | Phase57 GBS384 on the Phase56 CPU socket + `NCCL_GRAPH_REGISTER=0` overlap stack |
| B/E16 | 26.66% | 32.45% | +5.79 pp | Phase40 TE op-fuser MBS40/GBS160 |
| C/E16 | 26.64% | 33.23% | +6.59 pp | Phase41 precision-aware + attention CUDA graph + TE op-fuser |
| A/E32 | 15.44% | 29.00% | +13.56 pp | Phase58 GBS640 amortization on the attention CUDA graph + TE op-fuser stack |
| B/E32 | 17.82% | 29.99% | +12.17 pp | Phase58 GBS328 amortization on the precision-aware attention-graph + TE op-fuser stack |
| C/E32 | 16.18% | 27.15% | +10.97 pp | Phase60 TE op-fuser transfer, Phase62 MBS11/GBS440, and Phase64 precision-aware MBS12/GBS480 refinement |
| D/E32 | 10.47% | 26.28% | +15.81 pp | Phase50 precision-aware plateau-confirm, Phase59 split-list/socket transfer, Phase65 MBS9/GBS144, and Phase67 MBS10/GBS160 memory-edge refinement |

Earlier Phase6 local E32 follow-up improved the A/B E32 locks before later
Phase42/48/53/58 refinements superseded these rows:

| Row | Previous MFU | Current MFU | Change | Accepted variant |
| --- | ---: | ---: | ---: | --- |
| A/E32 | 24.26% | 24.90% | +0.64 pp | `phase6_a_e32_ep1_ag_mbs72_gbs144_clean` |
| B/E32 | 21.00% | 24.20% | +3.20 pp | `phase6_b_e32_ep1_ag_mbs32_gbs128_dist_precision` |

E4 improved only modestly:

| Row | Before MFU | Current MFU | Change |
| --- | ---: | ---: | ---: |
| A/E4 | 27.95% | 29.00% | +1.05 pp |
| B/E4 | 28.30% | 29.52% | +1.22 pp |
| C/E4 | 28.87% | 30.47% | +1.60 pp |
| D/E4 | 30.95% | 31.22% | +0.27 pp |

## Crucial Repo Changes

The performance improvement is mostly encoded in
`configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml`:

- Added bounded H100 optimization stages from transport validation through
  Phase4C cleanup.
- Added memory-safe selected rows for D/E16, D/E32, C/E32, A/E16, A/E32, and
  lower-risk dense/E4 cleanup.
- Kept short-job caps (`00:20:00`) and near-dropless MoE overrides:
  `model.moe_expert_capacity_factor=null` and
  `model.moe_pad_expert_input_to_capacity=false`.
- Added controlled systems knobs where they helped, especially EP overlap,
  precision-aware optimizer, and selective recompute for D/E32.

The config changes only became reliable because the measurement and selection
tooling was tightened:

- `run_bridge_scaling_matrix.py`
  - materializes `{row_root}` env templates correctly;
  - records `BRIDGE_THROUGHPUT_WINDOW_SIZE`;
  - classifies cancelled Slurm logs before accepting metrics as `ok`;
  - adds timeouts for Nsight stats/phase classification.
- `metrics.py` and `summarize_bridge_throughput.py`
  - compute final-window throughput;
  - report p90/p99, step-time CV, and MoE token-drop metrics.
- `check_h100_moe_phase01.py`
  - validates Phase -1 transport, memory gates, CV gates, drop/dropless
    evidence, and phase-specific optimization decisions.
- `select_thesis_h100_local_configs.py`
  - selects production candidates by proposal MFU, memory, CV, MoE drop health,
    and per-GPU throughput.
- `recompute_h100_scaling_budget.py`
  - excludes Nsys diagnostic rows, unstable rows, and memory-gated rows;
  - computes EP2/EP4 logical GPU-hours from `tok/s/GPU` without double-counting
    GPU count.

## Phase5 E16 30% Push

The follow-up E16 30% push kept the recipe fixed and tested only systems
settings: MBS/GBS, distributed optimizer, and precision-aware optimizer. It did
not use token dropping, capacity padding, tokenizer changes, data changes, or
top-k changes.

Accepted:

| Row | Accepted variant | tok/s/GPU | MFU | Memory | CV | Effect |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| B/E16 | `phase5c_b_e16_ep1_ag_mbs40_gbs160_clean` | 238486.17 | 27.52% | 75.611 GB | 1.900% | +3.24% throughput |
| C/E16 | `phase5b_c_e16_ep1_ag_mbs20_gbs160_dist_precision` | 129384.82 | 27.39% | 80.629 GB | 0.990% | +2.84% throughput |

Rejected:

- A/E16 MBS64/GBS512: unstable and slower (`CV=6.529%`).
- A/E16 MBS80/GBS160: memory/CV edge and slower (`84.155 GB`, `CV=5.327%`).
- B/E16 MBS48 rows: faster but memory-rejected (`88.1 GB` reserved).
- C/E16 MBS17/18 clean rows: memory edge or slower than the accepted
  precision-aware row.
- D/E16 MBS10/MBS12 follow-up: MBS10 was memory-rejected (`90.513 GB`) and
  MBS12 with `moe_act` recompute was slower.

After the later E16/E32 phases, the current output-root lock table selects all
`8 / 8` E16/E32 rows plus two control rows under the near-term systems
selection policy. The remaining gap to 30% is now mainly A/E32, C/E32, and
D/E32, with D/E32 as the largest remaining bottleneck. These should not be
handled by another blind MBS-only sweep; use winner profiling and then targeted
E32 communication or dispatcher work.

## Phase6 E32 Local Memory Relief

Accepted:

| Row | Accepted variant | tok/s/GPU | MFU | Memory | CV | Effect |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| A/E32 | `phase6_a_e32_ep1_ag_mbs72_gbs144_clean` | 442478.62 | 24.90% | 79.803 GB | 1.387% | +2.65% throughput |
| B/E32 | `phase6_b_e32_ep1_ag_mbs32_gbs128_dist_precision` | 209723.59 | 24.20% | 75.099 GB | 1.598% | +15.27% throughput |

Rejected:

- A/E32 MBS80/GBS160: faster but memory-rejected (`87.839 GB` reserved).
- B/E32 MBS24/GBS192: memory-safe but much slower than the lock row.
- B/E32 MBS28/GBS168: improved, but slower than the accepted MBS32
  precision-aware row.
- B/E32 MBS32 with `moe_act` recompute: memory-safe but slower than
  precision-aware optimizer.

## Phase7/Phase8 E32 Communication Follow-up

Accepted:

| Row | Accepted variant | tok/s/GPU | MFU | Memory | CV | Effect |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| C/E32 | `phase7_c_e32_ep2_a2a_mbs8_gbs384_overlap` | 95802.36 | 20.28% | 79.130 GB | 2.165% | +3.44% throughput |

Rejected:

- C/E32 MBS10/MBS12 without recompute were faster but memory-rejected
  (`84.517 GB` and `88.680 GB` reserved).
- C/E32 MBS10/MBS12 with selective `moe_act` recompute became memory-safe but
  slightly slower than the Phase7 lock.
- D/E32 overlap variants at MBS8/MBS10 OOMed or had high CV.
- D/E32 no-overlap larger-MBS recompute rows were memory-safe except MBS16, but
  all were slower than the current D/E32 lock and had high step-time CV.

Conclusion: C/E32 benefits from more GBS amortization, but recompute is not a
net win there. D/E32 remains communication/synchronization limited; overlap is
currently too memory hungry, and larger-MBS recompute does not recover enough
throughput. The next D/E32 work should use winner profiling and dispatcher or
runtime-path diagnosis rather than another MBS/recompute sweep.

## Phase9 Current-Winner Profiling

Phase9 profiled only the current communication-bound winners and was diagnostic
only. It did not replace any clean non-profiled throughput row.

| Row | Profiled variant | Profiled MFU | Top Nsys phase | Top-phase share | Notes |
| --- | --- | ---: | --- | ---: | --- |
| D/E16 | `phase9_d_e16_ep2_a2a_mbs8_gbs256_precision_nsys` | 22.58% | communication | 35.77% | NCCL `SendRecv` dominates; TE GEMM about 22.46% |
| C/E32 | `phase9_c_e32_ep2_a2a_mbs8_gbs384_overlap_nsys` | 20.44% | communication | 35.30% | NCCL `SendRecv` dominates; TE GEMM about 23.14% |
| D/E32 | `phase9_d_e32_ep4_a2a_mbs8_gbs128_precision_recompute_moe_act_nsys` | 11.95% | communication | 59.01% | NCCL `SendRecv` dominates; TE GEMM about 12.20% |

Conclusion: the remaining hard rows are not primarily dense Transformer
compute-bound. They are communication/synchronization-bound, especially D/E32.

## Phase10 Communication Env Ablation

Phase10 tested a small clean, non-profiled NCCL/env ablation on the current
communication-bound winners. The stage used seven rows, all capped at
`00:20:00`, and kept the scientific recipe fixed.

Rejected:

| Row | Best Phase10 variant | Phase10 tok/s/GPU | Phase10 MFU | Current lock MFU | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| D/E16 | `phase10_d_e16_ep2_a2a_mbs8_gbs256_precision_nccl_simple` | 64956.26 | 23.23% | 25.13% | Stable but slower |
| C/E32 | `phase10_c_e32_ep2_a2a_mbs8_gbs384_nccl_simple` | 86843.87 | 18.39% | 20.28% | Slower and unstable (`CV=7.061%`) |
| D/E32 | `phase10_d_e32_ep4_a2a_mbs8_gbs128_precision_recompute_nccl_simple` | 41511.32 | 14.85% | 17.65% | Slower and unstable (`CV=14.514%`) |

`NCCL_PROTO=LL128` was worse than `Simple` on the tested C/D E32 rows, and
`CUDA_DEVICE_MAX_CONNECTIONS=1` worsened D/E32. The lock table and GPU-hour
budget therefore remain unchanged after Phase10:
`3366.508` logical H100 GPU-hours.

Next: do not repeat NCCL protocol-only sweeps on these shapes. The remaining
path for D/E32 is a dispatcher/runtime-path investigation, such as confirming
whether flex/DeepEP is actually usable in the current container/cluster stack
or whether a different EP layout is required.

## Dispatcher Availability Check

The current H100 base profile uses the `bridge-train` conda environment from
`configs/pipeline/profiles/bridge_fair_tiers_h100_throughput.json`, not a
separate runtime container with additional dispatcher packages. A local import
check in that environment found:

```text
deepep: false
nvshmem: false
pynvshmem: false
transformer_engine: true
megatron: true
```

Therefore, the base `bridge-train` environment is not sufficient for a
flex/DeepEP production probe. A separate H100-specific environment was later
built for this purpose:

```text
/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-h100-deepep-cu126
deep-ep: 1.2.1+9af0e0d
torch: 2.11.0+cu126
deep_ep.Buffer.is_sm90_compiled(): true
```

That made a real flex/DeepEP probe possible, but the resulting Phase17 rows did
not improve throughput and were rejected.

## Phase11/Phase12 FP8 Viability

Phase11 tested the current E16/E32 lock shapes with
`mixed_precision=bf16_with_fp8_current_scaling_mixed` and
`model.moe_router_padding_for_fp8=true`.

Rejected:

- EP1 allgather rows failed config validation:
  `allgather and alltoall_seq dispatcher does not support moe_router_padding_for_quantization`.
- EP alltoall rows started but failed in Transformer Engine router backward
  with an in-place modification error on the routing map.

Phase12 then tested the plausible narrow fix: the same FP8 preset on B/C/D
E16/E32 anchor rows, but with `model.moe_router_padding_for_fp8=false`.

Rejected:

| Row | Phase12 tok/s/GPU | Phase12 MFU | Current lock MFU | Decision |
| --- | ---: | ---: | ---: | --- |
| B/E16 | 223207.66 | 25.76% | 27.52% | Slower |
| C/E16 | 113280.21 | 23.98% | 27.39% | Slower |
| D/E16 | 60317.07 | 21.57% | 25.13% | Slower |
| B/E32 | 163380.49 | 18.85% | 24.20% | Slower |
| C/E32 | 86993.73 | 18.42% | 20.28% | Slower |
| D/E32 | 24892.13 | 8.90% | 17.65% | Failed health; only 3 counted steps |

Conclusion: FP8 is not a production candidate for the current H100 Stage 1
Switch-MoE recipe in this runtime stack. The lock table and budget were
recomputed after Phase12 and remained unchanged at `3366.508` logical H100
GPU-hours. The next optimization work should return to BF16 communication and
dispatcher/runtime-path work, not FP8.

## Phase13 BF16 CUDA Graph Attention Probe

Phase13 tested the current E16/E32 lock shapes with BF16-only Transformer
Engine CUDA graphs on the attention scope:

```text
model.cuda_graph_impl=transformer_engine
model.cuda_graph_scope=attn
model.use_te_rng_tracker=true
rng.te_rng_tracker=true
NCCL_GRAPH_REGISTER=0
```

This kept the scientific recipe fixed: no data, tokenizer, sequence length,
top-k, capacity, padding, or token-drop policy changed.

Result:

| Row | Phase13 MFU | Previous lock MFU | Decision |
| --- | ---: | ---: | --- |
| A/E16 | 26.75% | 27.37% | Rejected; slower and unstable (`CV=10.505%`) |
| B/E16 | 27.15% | 27.52% | Rejected; slower |
| C/E16 | 27.49% | 27.39% | Minor stable improvement; accepted by best-stable lock selector |
| D/E16 | 21.52% | 25.13% | Rejected; slower and unstable (`CV=6.023%`) |
| A/E32 | 14.97% | 24.90% | Rejected; much slower and unstable (`CV=6.639%`) |
| B/E32 | 24.62% | 24.20% | Minor stable improvement; accepted by best-stable lock selector |
| C/E32 | 20.76% | 20.28% | Minor stable improvement; accepted by best-stable lock selector |
| D/E32 | 15.15% | 17.65% | Rejected; slower and unstable (`CV=10.957%`) |

The phase did not meet the 3% follow-up gate on any row, so CUDA graphs are not
a high-leverage route toward 30% MFU in this stack. The small stable wins are
kept in the lock table because they reduce the measured Stage 1 budget without
changing the recipe.

After recomputing locks and budget:

```text
locked rows changed: C/E16, B/E32, C/E32
total logical H100 GPU-hours: 3355.548
previous Phase12 budget: 3366.508
delta: -10.960 logical H100 GPU-hours
```

Next: treat attention-only CUDA graphs as a diminishing-return branch. The
remaining hard rows are still D/E16 and D/E32; the useful path is runtime /
dispatcher / communication work, not FP8 or broad CUDA-graph sweeps.

## Phase14 D/E16 EP4 Layout Crossover

Phase14 tested whether the D/E16 row should move from the current EP2 layout to
EP4 to reduce per-rank expert state and allow larger MBS. This remained a
systems-only change: same D ladder, E16, Switch top-1 routing, dropless policy,
tokenizer/data, and optimizer recipe.

Rejected:

| Row | Phase14 MFU | Current D/E16 lock MFU | Decision |
| --- | ---: | ---: | --- |
| EP4 MBS4 GBS128 precision-aware | 13.53% | 25.13% | Slower and unstable (`CV=11.882%`) |
| EP4 MBS8 GBS128 precision-aware | 16.83% | 25.13% | Slower and unstable (`CV=14.111%`) |
| EP4 MBS8 GBS256 precision-aware + overlap | 20.98% | 25.13% | Slower and unstable (`CV=11.734%`) |
| EP4 MBS12 GBS192 precision-aware + overlap | n/a | 25.13% | OOM |

Conclusion: D/E16 should stay on EP2 for the current H100 Stage 1 recipe. EP4
adds communication/synchronization variance faster than it helps local memory
or expert GEMM shape. The lock table and budget remained unchanged after
Phase14:

```text
D/E16 lock: phase3_d_e16_ep2_a2a_mbs8_gbs256_precision_aware
total logical H100 GPU-hours: 3355.548
```

## Phase15 CPU Affinity Probe

Phase15 tested whether explicit local-rank CPU affinity reduces the
communication/synchronization variance seen in D/E16 and D/E32. The stage added
an optional Bridge-side affinity hook controlled by `PROOF_BIND_LOCAL_RANK_CPUS`
and ran four clean, non-profiled rows with the same fixed MoE recipe.

The hook activated as intended and logged rank-local bindings such as:

```text
[BRIDGE_CPU_AFFINITY] {"local_rank": 0, "local_world_size": 4, "mode": "socket", "selected": "0-95"}
[BRIDGE_CPU_AFFINITY] {"local_rank": 3, "local_world_size": 4, "mode": "socket", "selected": "96-191"}
```

Result:

| Row | Phase15 MFU | Previous lock MFU | Decision |
| --- | ---: | ---: | --- |
| D/E16 EP2 socket affinity | 21.60% | 25.13% | Rejected; slower (`-14.03%` throughput) |
| C/E32 EP2 socket affinity | 21.11% | 20.76% | Small stable improvement; accepted by best-stable lock selector |
| D/E32 EP4 socket affinity | 15.02% | 17.65% | Rejected; slower and unstable (`CV=12.894%`) |
| D/E32 EP4 rank-chunk affinity | 12.68% | 17.65% | Rejected; slower and unstable (`CV=10.394%`) |

Conclusion: CPU affinity is not the path for D/E16 or D/E32 in the current H100
runtime stack. Keep the optional hook for future diagnostics, but do not apply
it globally. The only accepted change was the small stable C/E32 socket-affinity
win.

After recomputing locks and budget:

```text
locked row changed: C/E32
C/E32 lock: phase15_c_e32_ep2_a2a_mbs8_gbs384_overlap_cuda_graph_attn_cpu_socket
total logical H100 GPU-hours: 3349.644
previous Phase14 budget: 3355.548
delta: -5.904 logical H100 GPU-hours
```

## Phase16 D/E32 Stability Replay

Phase16 replayed the one previously promising D/E32 EP4 row that had reached
`19.14%` MFU but missed the stability gate with `CV=5.50%`. The goal was to
test whether the no-recompute precision-aware path could become stable enough
to replace the current D/E32 lock. The phase stayed narrow: three clean,
non-profiled rows, all BF16, EP4 alltoall, Switch top-1, dropless policy, and
`00:20:00` caps.

Rejected:

| Row | Phase16 MFU | Current D/E32 lock MFU | Decision |
| --- | ---: | ---: | --- |
| MBS8 GBS128 precision replay | 16.96% | 17.65% | Slower and unstable (`CV=13.487%`) |
| MBS8 GBS256 precision replay | 16.85% | 17.65% | Slower and unstable (`CV=14.333%`) |
| MBS8 GBS128 precision + `NCCL_MAX_NCHANNELS=8` | 15.23% | 17.65% | Slower and unstable (`CV=12.829%`) |

Conclusion: the earlier high-MFU no-recompute D/E32 row was not reproducible
under the clean replay. GBS256 did not amortize the D/E32 instability, and the
single NCCL channel cap made throughput worse. Keep the D/E32 lock on the
stable recompute row:

```text
D/E32 lock: phase3e_d_e32_ep4_a2a_mbs8_gbs128_precision_recompute_moe_act
total logical H100 GPU-hours: 3349.644
```

## DeepEP Runtime Preflight and Phase17

The next plausible D/E32 path was a real flex/DeepEP dispatcher runtime, not
another alltoall MBS/GBS/recompute sweep. The first installed DeepEP build was
not Hopper-compatible, so a new isolated H100 runtime was built with SM90
support and RDMA/NVSHMEM runtime libraries available.

The successful 2-H100 preflight used
`scripts/h100_deepep_preflight.py` and verified a tiny DeepEP dispatch/combine
path:

```text
job: 1898099
cuda_device: NVIDIA H100
cuda_capability: 9.0
deep_ep_sm90_compiled: true
combined_shape: [128, 768]
recv_tokens: 128
status: ok
```

Phase17 then ran two clean, non-profiled, bounded flex/DeepEP training probes
with the fixed recipe and `00:20:00` caps. The training environment needed two
runtime-hygiene changes before it could exercise DeepEP: remove the Spack
module load from the training job to avoid `python3` being hijacked by Spack
Python during Megatron dataset-helper compilation, and enable the existing
`PROOF_ENABLE_PYBIND11_SHIM=1` helper-compile shim.

Rejected:

| Row | Phase17 MFU | Current lock MFU | Decision |
| --- | ---: | ---: | --- |
| C/E32 EP2 flex/DeepEP MBS8 GBS384 overlap + attention CUDA graph | 17.03% | 21.11% | Slower (`-19.30%` throughput); keep Phase15 alltoall lock |
| D/E32 EP4 flex/DeepEP MBS8 GBS128 precision + `moe_act` recompute | 9.15% | 17.65% | Slower and unstable (`CV=9.641%`); keep Phase3e alltoall lock |

The lock table and budget were recomputed after Phase17 and remained unchanged:

```text
C/E32 lock: phase15_c_e32_ep2_a2a_mbs8_gbs384_overlap_cuda_graph_attn_cpu_socket
D/E32 lock: phase3e_d_e32_ep4_a2a_mbs8_gbs128_precision_recompute_moe_act
total logical H100 GPU-hours: 3349.644
```

Conclusion: DeepEP is now usable at the runtime/preflight level, but it is not
a production candidate for these current Stage 1 C/D E32 shapes. The remaining
D/E32 path should focus on profiling the alltoall winner and reducing exposed
communication/synchronization in that path, not adding more flex/DeepEP
variants.

## Phase18 Allgather Dispatcher Fallback

Phase18 tested whether the current C/D E32 EP rows could avoid the exposed
alltoall `SendRecv` path by switching the dispatcher to `allgather`. This was a
two-row clean, non-profiled probe with the current C/E32 and D/E32 shapes, the
same Switch top-1 dropless recipe, and `00:20:00` caps.

Rejected:

| Row | Result | Decision |
| --- | --- | --- |
| C/E32 EP2 allgather MBS8 GBS384 + attention CUDA graph | failed in `token_dispatcher.combine_postprocess` with invalid hidden-state reshape | reject; allgather is not a valid drop-in EP2 dispatcher for this shape |
| D/E32 EP4 allgather MBS8 GBS128 precision + `moe_act` recompute | failed in `token_dispatcher.combine_postprocess` with invalid hidden-state reshape | reject; allgather is not a valid drop-in EP4 dispatcher for this shape |

The lock table and budget were recomputed after Phase18 and remained unchanged:

```text
C/E32 lock: phase15_c_e32_ep2_a2a_mbs8_gbs384_overlap_cuda_graph_attn_cpu_socket
D/E32 lock: phase3e_d_e32_ep4_a2a_mbs8_gbs128_precision_recompute_moe_act
total logical H100 GPU-hours: 3349.644
```

Conclusion: for EP>1 C/D E32 in this MCore path, `allgather` is not a usable
fallback dispatcher. Keep the production rows on alltoall.

## Phase19 EP1 Top-k=1 Fastpath Probe

Phase19 tested the existing opt-in EP1/top-k=1 allgather dispatcher fastpath on
the current locked single-GPU EP1 E16/E32 shapes. This was a five-row clean,
non-profiled probe with `00:20:00` caps. The scientific recipe stayed fixed:
Switch top-1, dropless/no capacity padding, K200 64k data path, and the same
MBS/GBS/precision/CUDA-graph settings as the current locks.
The Slurm logs confirm the patch installed, for example
`[study_moe_fastpath] installed EP1 top-k=1 dispatch_postprocess patch`.

Rejected:

| Row | Phase19 MFU | Current lock MFU | Decision |
| --- | ---: | ---: | --- |
| A/E16 EP1 MBS64 GBS256 fastpath | 26.27% | 27.37% | Slower (`-4.04%` throughput) |
| B/E16 EP1 MBS40 GBS160 fastpath | 27.60% | 27.52% | Only `+0.27%`, below the `3%` follow-up gate |
| C/E16 EP1 MBS20 GBS160 precision + attention CUDA graph fastpath | 27.47% | 27.49% | Neutral/slower (`-0.07%`) |
| A/E32 EP1 MBS72 GBS144 fastpath | 24.23% | 24.90% | Slower (`-2.69%`) |
| B/E32 EP1 MBS32 GBS128 precision + attention CUDA graph fastpath | 17.08% | 24.62% | Slower (`-30.61%`) and over memory gate (`85.753 GB`) |

The raw best-row selector would otherwise pick the tiny B/E16 numerical win, so
the selector and budget tools now support `--exclude-stage` for formally
rejected ablation stages. Phase19 evidence remains in `all_probe_results.csv`,
but it is excluded from production locks and GPU-hour budgeting.

The lock table and budget were recomputed with Phase19 excluded from promotion:

```text
B/E16 lock: phase5c_b_e16_ep1_ag_mbs40_gbs160_clean
total logical H100 GPU-hours: 3349.644
```

Conclusion: the EP1 top-k=1 fastpath is not a useful path toward 30% MFU for
the current E16/E32 locks. Stop this branch and continue with deeper alltoall
winner profiling/communication diagnosis for D/E16, C/E32, and D/E32.

## Phase20 Near-Miss Memory/Stability Probe

Phase20 tested a narrow four-row clean, non-profiled follow-up on the prior
near-miss alltoall rows. The hypothesis was that intermediate MBS values could
recover some of the faster memory-edge rows without crossing the `84 GB` gate,
and that the current C/E32 runtime additives could transfer to the faster MBS10
region. All jobs completed with Slurm exit `0:0` under the `00:20:00` cap.

| Row | Phase20 MFU | Current lock MFU | Decision |
| --- | ---: | ---: | --- |
| D/E16 EP2 MBS9 GBS252 precision-aware | 23.10% | 25.13% | Reject; slower and over memory gate (`86.482 GB`) |
| D/E16 EP2 MBS9 GBS288 precision-aware | 24.39% | 25.13% | Reject; slower and over memory gate (`89.238 GB`) |
| C/E32 EP2 MBS9 GBS360 + overlap + attention CUDA graph + socket affinity | 21.76% | 21.11% | Accept; `+3.09%` throughput, `80.717 GB`, `1.886%` CV |
| C/E32 EP2 MBS10 GBS240 + overlap + attention CUDA graph + socket affinity | 21.91% | 21.11% | Reject despite speed; over memory gate (`84.775 GB`) |

The lock table and budget were recomputed with Phase20 included and Phase19
still excluded from promotion:

```text
C/E32 lock: phase20_c_e32_ep2_a2a_mbs9_gbs360_overlap_cuda_graph_attn_cpu_socket
D/E16 lock: phase3_d_e16_ep2_a2a_mbs8_gbs256_precision_aware
total logical H100 GPU-hours: 3338.956
```

Conclusion: Phase20 gives a small but real C/E32 improvement and confirms that
D/E16 MBS9 is not the path to 30% under the current memory gate. The remaining
hard rows are still D/E16 and D/E32, and D/E32 likely needs deeper
alltoall/NCCL synchronization diagnosis or a real dispatcher/runtime change
rather than more MBS/GBS micro-sweeps.

## Phase21/22 C/E32 Winner Profiling

Phase21 attempted to profile the accepted C/E32 Phase20 lock with the older
16-step Nsys capture window. It timed out at the `00:20:00` Slurm cap while
Nsys report generation was still around `70%`. The log then showed a 600s NCCL
watchdog timeout on rank 1 in `gather_from_sequence_parallel_region` during MoE
token dispatch. Phase21 is therefore rejected as a diagnostic attempt and is
excluded from production promotion.

Phase22 reran the same C/E32 production shape with a lighter profile:
4-step capture, `cuda,nvtx` traces only, and the same `00:20:00` cap. It
completed in `00:04:49` and produced a usable Nsys report. The profiled
throughput is not promotion evidence, but the bottleneck attribution is useful:

| Metric | Phase22 result |
| --- | ---: |
| Nsys top phase | communication |
| Communication phase share | 44.04% |
| TE GEMM phase share | 18.44% |
| Dispatch/permute phase share | 9.17% |
| Top CUDA kernel | `ncclDevKernel_SendRecv` |
| `ncclDevKernel_SendRecv` GPU kernel time | 43.9% |
| `ncclDevKernel_AllGather_RING_LL` GPU kernel time | 6.5% |

Compared with the older Phase9 C/E32 profile, communication became more
dominant (`35.30% -> 44.04%`) while TE GEMM fell (`23.14% -> 18.44%`). This
means the new C/E32 lock is not blocked by dense Transformer compute; it is
still primarily EP communication and synchronization bound. Future C/E32 work
should focus on reducing exposed NCCL send/recv/all-gather cost or changing the
dispatcher/runtime path, not on more local GEMM tuning.

The lock table and budget were recomputed with Phase19, Phase21, and Phase22
excluded from promotion. The accepted Phase20 clean row remains the production
C/E32 lock and the total logical estimate remains:

```text
total logical H100 GPU-hours: 3338.956
```

## Phase23 Max-Connections Communication Probe

Phase23 tested whether increasing `CUDA_DEVICE_MAX_CONNECTIONS` from `8` to
`32` improves the current communication-bound alltoall rows. This was a
two-row clean, non-profiled probe using the current D/E16 and C/E32 accepted
shapes. The scientific recipe stayed fixed.

Rejected:

| Row | Phase23 MFU | Current lock MFU | Decision |
| --- | ---: | ---: | --- |
| D/E16 EP2 MBS8 GBS256 precision-aware, max connections 32 | 16.45% | 25.13% | Reject; `-34.51%` throughput and unstable (`14.35%` CV) |
| C/E32 EP2 MBS9 GBS360 + overlap + attention CUDA graph + socket affinity, max connections 32 | 21.66% | 21.76% | Reject; healthy but slightly slower (`-0.43%`) |

The lock table and budget were recomputed with Phase19, Phase21, Phase22, and
Phase23 excluded from promotion. The total logical estimate remains:

```text
total logical H100 GPU-hours: 3338.956
```

Conclusion: `CUDA_DEVICE_MAX_CONNECTIONS=32` is not useful for the current
Stage 1 E16/E32 H100 rows. Keep EP overlap jobs on `CUDA_DEVICE_MAX_CONNECTIONS=8`.
The remaining optimization path should focus on reducing exposed alltoall
communication itself or changing the dispatcher/runtime path, not max-connection
micro-tuning.

## Phase24 ETP Layout Crossover

Phase24 tested whether D-ladder communication could be improved by moving from
pure EP layouts to an EP2+ETP2 layout on four H100s. This was a three-row clean,
non-profiled probe with the same fixed recipe: Switch top-1, no capacity factor,
no pad-to-capacity, K200 64k data/tokenizer, BF16, and `00:20:00` caps.

Rejected:

| Row | Phase24 MFU | Current lock MFU | Decision |
| --- | ---: | ---: | --- |
| D/E32 EP2+ETP2 MBS8 GBS128 precision-aware | 10.17% | 17.65% | Reject; much slower and unstable (`6.50%` CV) |
| D/E32 EP2+ETP2 MBS8 GBS256 precision-aware + overlap | 16.95% | 17.65% | Reject; slower and unstable (`5.79%` CV) |
| D/E16 EP2+ETP2 MBS12 GBS192 precision-aware + overlap | 18.37% | 25.13% | Reject; slower, over memory gate (`92.7 GB`), and unstable (`5.33%` CV) |

The lock table and budget were recomputed with Phase19, Phase21, Phase22,
Phase23, and Phase24 excluded from promotion. The selected configs remain
unchanged and the total logical estimate remains:

```text
total logical H100 GPU-hours: 3338.956
```

Conclusion: EP2+ETP2 is not the route to 30% MFU for the current D/E16 or D/E32
H100 shapes. It reduces neither the exposed communication cost nor the
step-time variance enough to beat the existing EP2/EP4 locks. The remaining
E32 gap should be treated as an alltoall/runtime synchronization problem, not
as a simple EP/ETP layout issue.

## Phase25 EP1 Dispatcher Crossover

Phase25 tested whether the single-GPU EP1 rows could reduce local MoE dispatcher
overhead by using `alltoall` instead of the current `allgather` dispatcher. This
was a three-row clean, non-profiled probe on representative B/C EP1 E16/E32
locks. The fixed recipe stayed unchanged: Switch top-1, dropless/no capacity
padding, K200 64k data/tokenizer, BF16, and `00:20:00` caps.

Rejected:

| Row | Phase25 MFU | Current lock MFU | Decision |
| --- | ---: | ---: | --- |
| B/E16 EP1 alltoall MBS40 GBS160 | 22.42% | 27.52% | Reject; much slower (`-18.53%`) |
| C/E16 EP1 alltoall MBS20 GBS160 + precision + attention CUDA graph | 27.48% | 27.49% | Reject; neutral/slightly slower (`-0.06%`) |
| B/E32 EP1 alltoall MBS32 GBS128 + precision + attention CUDA graph | 24.78% | 24.62% | Reject for production; only `+0.65%`, below the 3% follow-up gate |

The lock table and budget were recomputed with Phase19, Phase21, Phase22,
Phase23, Phase24, and Phase25 excluded from promotion. The selected configs
remain unchanged and the total logical estimate remains:

```text
total logical H100 GPU-hours: 3338.956
```

Conclusion: EP1 `alltoall` is not a useful route toward 30% MFU. Keep EP1 rows
on the current `allgather` dispatcher; the remaining E16/E32 gap needs runtime
or kernel-level improvement rather than this dispatcher swap.

## Phase26 D-Ladder Light Profiling

Phase26 profiled the current D/E16 and D/E32 locks with a lighter Nsys setup:
40 train iterations, 12 warmup iterations, 4 profiled steps, `cuda,nvtx` traces
only, and `00:20:00` caps. This phase is diagnostic only; profiled throughput
is not promotion evidence.

| Row | Profile status | Profiled MFU | Top Nsys phase | Communication | TE GEMM | Dispatch/permute | Main kernel evidence |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| D/E16 EP2 MBS8 GBS256 precision-aware | ok | 18.81% | communication | 36.18% | 20.75% | 11.66% | `ncclDevKernel_SendRecv` = 36.2% kernel time |
| D/E32 EP4 MBS8 GBS128 precision-aware + `moe_act` recompute | ok | 10.02% | communication | 59.18% | 12.29% | 2.68% | `ncclDevKernel_SendRecv` = 59.2% kernel time |

For D/E32, CUDA API time was dominated by synchronization:
`cudaEventSynchronize` was 63.9% and `cudaStreamSynchronize` was 19.1% of CUDA
API time in the profile. This matches the repeated clean-run evidence that
D/E32 is not a local expert-GEMM problem. It is dominated by exposed alltoall /
send-receive synchronization.

The lock table and budget were recomputed with Phase19, Phase21, Phase22,
Phase23, Phase24, Phase25, and Phase26 excluded from promotion. The selected
configs remain unchanged and the total logical estimate remains:

```text
total logical H100 GPU-hours: 3338.956
```

Conclusion: the next D/E32 optimization should not be another MBS/GBS,
EP/ETP-layout, EP1-dispatcher, max-connection, FP8, or DeepEP retest. The
remaining plausible path is a focused alltoall/runtime synchronization
investigation: inspect whether the MCore dispatcher path can reduce exposed
`SendRecv`, overlap the D/E32 EP4 path without OOM, or avoid host/device
synchronization around MoE dispatch.

## Phase27 D/E32 Recompute + EP-Overlap Probe

Phase27 tested the most direct follow-up to the Phase26 profile: keep the
current memory-safe D/E32 lock shape (`EP4`, `MBS8`, BF16, precision-aware
optimizer, selective `moe_act` recompute), but enable MoE expert-parallel
communication overlap with `delay_wgrad_compute`. This was a two-row clean,
non-profiled probe with `00:20:00` caps.

Both jobs completed cleanly:

| Row | Phase27 MFU | Current lock MFU | CV | Decision |
| --- | ---: | ---: | ---: | --- |
| D/E32 EP4 MBS8 GBS128 precision-aware + recompute + overlap | 15.57% | 17.65% | 12.92% | Reject; slower and unstable |
| D/E32 EP4 MBS8 GBS256 precision-aware + recompute + overlap | 17.26% | 17.65% | 11.70% | Reject; still slower and unstable |

The rows preserved the fixed recipe: Switch top-1, no capacity factor, no
pad-to-capacity, K200 64k data/tokenizer, BF16, and no tokenizer/data/top-k/drop
changes. Drop health stayed clean, but both rows failed the stability gate and
did not clear the current D/E32 lock.

The lock table and budget were recomputed with Phase19, Phase21, Phase22,
Phase23, Phase24, Phase25, Phase26, and Phase27 excluded from promotion. The
selected configs remain unchanged and the total logical estimate remains:

```text
total logical H100 GPU-hours: 3338.956
```

Conclusion: enabling EP overlap on the current D/E32 recompute lock is not a
safe route toward 30% MFU on this stack. The D/E32 bottleneck remains an exposed
alltoall/send-receive synchronization problem that likely needs focused
Megatron-Core dispatcher/runtime inspection rather than another small config
sweep.

## Phase28 Dispatch-Backward/WGrad Overlap Probe

Phase28 tested Megatron-Core's
`overlap_dispatch_backward_with_experts_wgrad` mode on the current
communication-bound locks. This is distinct from Phase27: full
`overlap_moe_expert_parallel_comm` and `delay_wgrad_compute` were explicitly
disabled, while the new flag was enabled. The phase stayed clean/non-profiled,
used `00:20:00` caps, and preserved the fixed recipe: Switch top-1, no capacity
factor, no pad-to-capacity, K200 64k data/tokenizer, and no tokenizer/data/top-k
changes.

Rejected:

| Row | Phase28 MFU | Current lock MFU | Decision |
| --- | ---: | ---: | --- |
| D/E16 EP2 MBS8 GBS256 precision-aware + dispatch/wgrad overlap | 21.68% | 25.13% | Reject; slower (`-13.73%`) and unstable (`6.33%` CV) |
| C/E32 EP2 MBS9 GBS360 attention CUDA graph + socket affinity + dispatch/wgrad overlap | 19.46% | 21.76% | Reject; timed out and much more variable |
| D/E32 EP4 MBS8 GBS128 precision-aware + `moe_act` recompute + dispatch/wgrad overlap | 14.84% | 17.65% | Reject; slower (`-15.92%`) and unstable (`13.40%` CV) |

The lock table and budget were recomputed with Phase19, Phase21, Phase22,
Phase23, Phase24, Phase25, Phase26, Phase27, and Phase28 excluded from
promotion. The selected configs remain unchanged and the total logical estimate
remains:

```text
total logical H100 GPU-hours: 3338.956
```

Conclusion: the dispatch-backward/wgrad overlap path is also not useful for the
current D/E16, C/E32, or D/E32 H100 shapes. The remaining route to materially
higher E32 MFU is no longer another exposed config flag; it likely requires
deeper Megatron-Core alltoall dispatcher/runtime changes or accepting the
measured wall-clock multiplier for Stage 1.

## Phase29 Memory-Relief Near-Miss Probe

Phase29 tested three previously observed near-miss shapes where memory relief
could plausibly turn a faster row into a promotable row. The phase stayed clean
and non-profiled, used `00:20:00` caps, and preserved the fixed Stage 1 recipe:
K200 64k tokenizer/data, sequence length 2048, Switch top-1 routing, no capacity
factor, and no pad-to-capacity/token-dropping change.

All jobs completed with Slurm exit `0:0`:

| Job | Row | Slurm time |
| --- | --- | ---: |
| `1898458` | A/E32 EP1 MBS80 GBS160 precision-aware | `00:02:44` |
| `1898459` | C/E32 EP2 MBS10 GBS240 precision-aware + overlap + attention CUDA graph + socket affinity | `00:07:20` |
| `1898460` | D/E16 EP2 MBS10 GBS240 precision-aware + selective `moe_act` recompute | `00:11:35` |

Rejected:

| Row | Phase29 MFU | Current lock MFU | Memory | Decision |
| --- | ---: | ---: | ---: | --- |
| A/E32 MBS80 precision-aware | 24.27% | 24.90% | 87.793 GB | Reject; still over 84 GB and slower |
| C/E32 MBS10 precision-aware | 21.73% | 21.76% | 70.989 GB | Reject; memory-safe but slightly slower |
| D/E16 MBS10 precision-aware + `moe_act` recompute | 22.70% | 25.13% | 69.898 GB | Reject; memory-safe but `-9.64%` throughput |

The lock table and budget were recomputed with Phase19, Phase21, Phase22,
Phase23, Phase24, Phase25, Phase26, Phase27, Phase28, and Phase29 excluded from
promotion. The accepted configs remain unchanged and the total logical estimate
remains:

```text
total logical H100 GPU-hours: 3338.956
```

Conclusion: the best remaining near-miss rows are not recoverable by
precision-aware optimizer or selective `moe_act` recompute alone. For C/E32 and
D/E16, memory can be fixed, but the fix removes the throughput gain. For A/E32,
the MBS80 row remains over the memory gate and slower. This reinforces the
stop decision for config-only memory-relief probes under the fixed recipe.

## Phase30 Alltoall Sync Attribution

Phase30 added an opt-in orchestration-layer runtime profiler,
`PROOF_PROFILE_MOE_A2A_SYNC=1`, around
`MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize`. This did not patch the
Megatron-LM submodule and did not change the Stage 1 recipe. It measured the
host-visible synchronization cost at the current alltoall lock shapes.

All jobs completed with Slurm exit `0:0` under the `00:20:00` cap:

| Job | Row | Slurm time |
| --- | --- | ---: |
| `1898560` | D/E16 EP2 MBS8 GBS256 precision-aware sync profile | `00:11:35` |
| `1898561` | C/E32 EP2 MBS9 GBS360 overlap + attention CUDA graph + socket affinity sync profile | `00:12:45` |
| `1898562` | D/E32 EP4 MBS8 GBS128 precision-aware + `moe_act` recompute sync profile | `00:06:21` |

Attribution result:

| Row | Phase30 MFU | Current lock MFU | CV | Max-rank `before_ep_alltoall` sync total | Mean sync/call | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| D/E16 | 24.20% | 25.13% | 3.391% | 206.8 s | 4.04 ms | Diagnostic only; healthy but slower |
| C/E32 | 21.94% | 21.76% | 91.006% | 278.9 s | 5.45 ms | Reject; instrumentation exposed an extreme sync outlier |
| D/E32 | 13.92% | 17.65% | 12.560% | 136.4 s | 10.65 ms | Reject; unstable and much slower |

The lock table and budget were recomputed with Phase19, Phase21, Phase22,
Phase23, Phase24, Phase25, Phase26, Phase27, Phase28, Phase29, and Phase30
excluded from promotion. The accepted configs remain unchanged and the total
logical estimate remains:

```text
total logical H100 GPU-hours: 3338.956
```

Conclusion: the profiler confirms that the remaining EP alltoall bottleneck is
not an ordinary config issue. The standard dropless alltoall path repeatedly
pays host-visible split-size synchronization before `before_ep_alltoall`.
Pushing C/D E32 materially closer to 30% likely requires a real dispatcher or
runtime design change, such as a different dropless metadata path or a fused
Hopper-valid dispatcher. More MBS/GBS, FP8, DeepEP, overlap, or NCCL-protocol
micro-sweeps are not justified by the current evidence.

## Phase31 Filtered Alltoall Sync Replay

Phase31 replayed the same hard EP lock shapes with a lower-noise
orchestration-layer profiler filter:

```text
PROOF_PROFILE_MOE_A2A_SYNC=1
PROOF_PROFILE_MOE_A2A_SYNC_POINTS=before_ep_alltoall
```

This kept the scientific recipe unchanged and measured only the
`before_ep_alltoall` synchronization point. All jobs completed with Slurm exit
`0:0` under the `00:20:00` cap:

| Job | Row | Slurm time |
| --- | --- | ---: |
| `1898756` | D/E16 EP2 MBS8 GBS256 precision-aware sync-point replay | `00:11:41` |
| `1898757` | C/E32 EP2 MBS9 GBS360 overlap + attention CUDA graph + socket affinity sync-point replay | `00:10:29` |
| `1898758` | D/E32 EP4 MBS8 GBS128 precision-aware + `moe_act` recompute sync-point replay | `00:05:54` |

Gated result:

| Row | Phase31 MFU | Current lock MFU | CV | Max-rank `before_ep_alltoall` sync total | Mean sync/call | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| D/E16 | 23.67% | 25.13% | 4.090% | 178.9 s | 3.49 ms | Reject; healthy but `-5.80%` throughput |
| C/E32 | 22.08% | 21.76% | 1.998% | 155.7 s | 3.04 ms | Reject for production; only `+1.48%`, below 3% gate |
| D/E32 | 15.00% | 17.65% | 16.061% | 133.7 s | 10.45 ms | Reject; unstable and slower |

The lock table and budget were recomputed with Phase31 excluded from promotion.
The accepted configs remain unchanged and the total logical estimate remains:

```text
total logical H100 GPU-hours: 3338.956
```

Conclusion: the filtered replay removes Phase30's C/E32 extreme sync outlier,
but it does not produce a promotable config. C/E32 can move slightly with sync
instrumentation noise, but not enough to satisfy the follow-up gate. D/E32
again shows high variance and about `10 ms` mean synchronization per
`before_ep_alltoall` call on the max rank. The next useful optimization is not
another configuration sweep; it is a deliberate dispatcher/runtime design that
reduces or hides variable-split alltoall metadata synchronization while keeping
the dropless Switch recipe unchanged.

## Phase32 Alltoall NCCL-Stream Probe

Phase32 tested the only remaining low-risk runtime scheduling knob in the
standard alltoall dispatcher: forcing the existing `use_nccl_stream=True` path
through an opt-in orchestration-layer patch:

```text
PROOF_ENABLE_MOE_A2A_NCCL_STREAM=1
```

This only toggles the dispatcher's existing async NCCL alltoall/wait path. It
does not change routing, expert capacity, token dropping, padding, tokenizer,
data, or sequence length. All jobs completed with Slurm exit `0:0` under the
`00:20:00` cap:

| Job | Row | Slurm time |
| --- | --- | ---: |
| `1898767` | D/E16 EP2 MBS8 GBS256 precision-aware NCCL-stream probe | `00:11:34` |
| `1898768` | C/E32 EP2 MBS9 GBS360 overlap + attention CUDA graph + socket affinity NCCL-stream probe | `00:10:31` |
| `1898769` | D/E32 EP4 MBS8 GBS128 precision-aware + `moe_act` recompute NCCL-stream probe | `00:06:00` |

Gated result:

| Row | Phase32 MFU | Current lock MFU | CV | Decision |
| --- | ---: | ---: | ---: | --- |
| D/E16 | 24.02% | 25.13% | 2.633% | Reject; healthy but `-4.42%` throughput |
| C/E32 | 21.79% | 21.76% | 1.257% | Reject; only `+0.17%`, below 3% gate |
| D/E32 | 14.46% | 17.65% | 14.062% | Reject; unstable and `-18.09%` throughput |

The lock table and budget were recomputed with Phase32 excluded from promotion.
The accepted configs remain unchanged and the total logical estimate remains:

```text
total logical H100 GPU-hours: 3338.956
```

Conclusion: the existing NCCL-stream path is not a route toward 30% MFU for the
current hard EP rows. This closes the remaining low-risk runtime scheduling
probe in the standard alltoall dispatcher. Further improvement requires a real
dispatcher/backend change, not another wrapper around the current alltoall-v
path.

## Current E16/E32 30% Gap

The latest accepted lock table was recomputed after excluding rejected or
diagnostic phases 19, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, and 32 from
promotion. The 30% proposal-MFU target corresponds to the following target
throughput values:
A `533141.66`, B `259961.64`, C `141690.80`, and D `83880.95` tokens/s/GPU.

| Row | Current tok/s/GPU | 30% target tok/s/GPU | Current MFU | Gap to 30% | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| A/E16 | 486442.75 | 533141.66 | 27.37% | 9.6% | 68.046 GB | 0.985% | pass | Near target; keep lock |
| B/E16 | 238486.17 | 259961.64 | 27.52% | 9.0% | 75.611 GB | 1.900% | pass | Near target; keep lock |
| C/E16 | 129851.40 | 141690.80 | 27.49% | 9.1% | 82.315 GB | 0.763% | pass | Near target but memory-edge; keep lock |
| D/E16 | 70255.40 | 83880.95 | 25.13% | 19.4% | 79.369 GB | 1.305% | pass | Keep lock; config-only EP variants regressed |
| A/E32 | 442478.62 | 533141.66 | 24.90% | 20.5% | 79.803 GB | 1.387% | pass | Keep lock; local E32 remains below stretch target |
| B/E32 | 213350.70 | 259961.64 | 24.62% | 21.8% | 77.666 GB | 2.212% | pass | Keep lock; local E32 remains below stretch target |
| C/E32 | 102758.23 | 141690.80 | 21.76% | 37.9% | 80.717 GB | 1.886% | pass | Keep lock; alltoall communication-bound |
| D/E32 | 49362.41 | 83880.95 | 17.65% | 69.9% | 61.849 GB | 4.336% | pass | Keep lock; alltoall/send-receive synchronization-bound |

Decision: the E16 rows are close to the hard 30% target but did not improve
under the tested memory, EP-layout, overlap, and runtime-overlap variants. The
E32 rows remain below the stretch target; C/E32 and D/E32 are limited by exposed
alltoall/send-receive synchronization, not by dense Transformer efficiency or
missing basic MoE fusions. Further meaningful improvement likely requires a
Megatron-Core dispatcher/runtime change or a different scientific architecture,
not another small config sweep under the fixed Stage 1 recipe.

## Runtime Inspection Note

After Phase28, the remaining standard alltoall path was inspected without
patching `external/Megatron-Bridge/3rdparty/Megatron-LM/`. The MoE layer only
selects `allgather`, `alltoall`, or `flex` dispatchers, so there is no hidden
`alltoall_seq` training dispatcher to test as a config-only production option
(`moe_layer.py`, lines 298-322).

For the standard `MoEAlltoAllTokenDispatcher`, dropless mode avoids the first
output-size synchronization because `num_out_tokens = num_tokens * topk`.
However, EP still needs variable `input_splits` and `output_splits` derived from
the runtime routing distribution. The dispatcher gathers token counts across
TP/EP ranks, computes split tensors, then explicitly schedules a synchronization
`before_ep_alltoall` so those split sizes are CPU-visible before the alltoall
(`token_dispatcher.py`, lines 520-570). The actual dispatch then calls
`_maybe_dtoh_and_synchronize("before_ep_alltoall", ...)` immediately before the
two expert-parallel alltoalls for tokens and probabilities (`token_dispatcher.py`,
lines 674-697).

The dispatcher initialization already sets `cuda_dtoh_point` to
`before_permutation_1` for these non-MoE-preprocess-CUDA-graph rows, which is
the earliest supported DtoH scheduling point before `before_ep_alltoall`
synchronization. So the remaining exposed sync is not caused by a missed
configuration knob that simply moves the DtoH copy earlier.

This matches the Phase26 Nsys evidence: D/E32 was dominated by
`ncclDevKernel_SendRecv` plus CUDA API synchronization, not by local expert GEMM
or missing router/permutation fusions. Avoiding this synchronization without
changing the scientific recipe would require a real dispatcher/runtime change,
for example a different dropless alltoall metadata path or a Hopper-valid fused
dispatcher that beats the current alltoall lock. Capacity padding/token dropping
could also reduce dynamic-shape pressure, but that is a recipe confounder and is
therefore excluded from the Stage 1 production grid.

## Phase33 HybridEP Feasibility Gate

The last plausible flex backend not already measured was HybridEP. Before
submitting another H100 training probe, the installed H100 DeepEP environment
was checked against the Megatron-Core runtime requirement. Megatron-Core imports
`HybridEPBuffer` from `deep_ep` for `moe_flex_dispatcher_backend=hybridep`; the
current H100 DeepEP environment does not expose that symbol:

```text
deep_ep_file /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-h100-deepep-cu126/lib/python3.12/site-packages/deep_ep/__init__.py
deep_ep_has_hybridep false
hybridep_import_error ImportError: cannot import name 'HybridEPBuffer' from 'deep_ep'
```

`scripts/h100_deepep_preflight.py` now records this explicitly through
`deep_ep_has_hybridep` and `hybridep_import_error`, with an optional
`DEEPEP_PREFLIGHT_REQUIRE_HYBRIDEP=1` gate for future HybridEP-specific
preflights.

Decision: do not submit a HybridEP training matrix in the current environment.
It would fail before providing useful throughput evidence. DeepEP itself remains
runtime-available but was already slower in Phase17. The remaining 30% MFU gap
for C/E32 and D/E32 therefore requires either a new HybridEP-capable package
stack or a real Megatron-Core dispatcher/runtime change; it is not reachable by
another bounded config-only H100 sweep under the fixed Stage 1 recipe.

The cached DeepEP source does contain `origin/hybrid-ep`, which exposes
`HybridEPBuffer`. The build and preflight scripts now support a gated follow-up
without submitting training jobs first:

```bash
H100_DEEPEP_REF=origin/hybrid-ep \
H100_DEEPEP_EXPECT_HYBRIDEP=1 \
H100_DEEPEP_ENV_PREFIX=/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-h100-hybridep-cu126 \
bash scripts/build_h100_deepep_env.sh

H100_DEEPEP_ENV_PREFIX=/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-h100-hybridep-cu126 \
H100_DEEPEP_PREFLIGHT_REQUIRE_HYBRIDEP=1 \
H100_DEEPEP_PREFLIGHT_JOB_NAME=h100_hybridep_preflight \
bash scripts/submit_h100_deepep_preflight.sh
```

That import-level preflight is necessary but not sufficient. Phase34 showed
that HybridEP must also pass a runtime-JIT preflight before any further training
probe is submitted.

## Phase34 HybridEP Dispatcher Probe

After building a HybridEP-capable environment from the cached DeepEP
`origin/hybrid-ep` branch, a bounded two-row training probe was submitted for
the two hard E32 communication rows:

| Job | Row | Slurm state | Elapsed |
| --- | --- | --- | ---: |
| `1898787` | C/E32 EP2 flex/HybridEP MBS9 GBS360 | `FAILED` | `00:00:46` |
| `1898788` | D/E32 EP4 flex/HybridEP MBS8 GBS128 | `FAILED` | `00:00:44` |

Both rows failed before the first useful throughput window, so Phase34 produced
no promotable MFU evidence. The root cause was not routing, memory, token
dropping, or model instability. It was HybridEP runtime JIT compilation under
the current CUDA 12.6 stack:

```text
deep_ep/backend/hybrid_ep_backend.cuh(3719): error: namespace "cuda::ptx" has no member "cp_async_mbarrier_arrive_noinc"
```

Decision: exclude Phase34 from promotion and keep the existing C/E32 and D/E32
locks. The lock table and budget were recomputed with Phase34 excluded, and the
total estimate remains:

```text
total logical H100 GPU-hours: 3338.956
```

Future HybridEP work should first add a no-training JIT-level preflight that
forces the same `dispatch_with_permute` metadata preprocessing path used during
training. Only if that preflight passes under the target CUDA/compiler stack
should another bounded training probe be submitted. Under the current Otus CUDA
12.6 environment, HybridEP is not a usable route toward 30% MFU for Stage 1.

## Phase35 HybridEP Unfused Probe

Phase35 tested the smallest bounded follow-up to Phase34: a single C/E32 EP2
HybridEP row with both generic MoE permute fusion and the HybridEP-specific
permute-fusion flag explicitly disabled.

| Job | Row | Slurm state | Elapsed |
| --- | --- | --- | ---: |
| `1898789` | C/E32 EP2 flex/HybridEP MBS9 GBS360, unfused | `FAILED` | `00:00:32` |

The rendered command line contained the intended final overrides:

```text
model.moe_permute_fusion=false
model.moe_permute_fusion_into_hybridep=false
model.cuda_graph_impl=none
```

Despite that, the DeepEP runtime JIT still invoked the HybridEP compile command
with:

```text
-DHYBRID_EP_BUILD_PERMUTE_FUSION_ENABLE
```

and failed with the same CUDA 12.6 compiler error:

```text
deep_ep/backend/hybrid_ep_backend.cuh(3719): error: namespace "cuda::ptx" has no member "cp_async_mbarrier_arrive_noinc"
```

Decision: reject Phase35 and stop config-only HybridEP probing for the current
Otus stack. The next HybridEP step would need to be a runtime/code-stack fix,
such as patching the DeepEP HybridEP JIT path or using a CUDA/DeepEP revision
where the generated HybridEP kernel compiles. It should not be part of the
near-term 30% MFU loop unless a no-training JIT preflight passes first.

The lock table and budget were recomputed with Phase35 excluded. The selected
rows stayed unchanged and the total estimate remains:

```text
total logical H100 GPU-hours: 3338.956
```

## Phase36 E16 Core-Attention Recompute Probe

Phase36 tested the remaining low-risk E16 memory-relief idea: selective
`core_attn` recompute on memory-edge E16 rows. This kept the scientific recipe
fixed and did not change routing, capacity, dropping, tokenizer, data, sequence
length, or dispatcher semantics.

| Job | Row | Slurm state | Elapsed |
| --- | --- | --- | ---: |
| `1898793` | B/E16 EP1 allgather MBS48 GBS192 + `core_attn` recompute | `COMPLETED` | `00:04:58` |
| `1898794` | D/E16 EP2 alltoall MBS10 GBS240 precision-aware + `core_attn` recompute | `COMPLETED` | `00:10:47` |

Gated result:

| Row | Phase36 MFU | Current lock MFU | tok/s/GPU | Memory | CV | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| B/E16 MBS48 + `core_attn` recompute | 27.17% | 27.52% | 235479.83 | 91.606 GB | 0.762% | Reject; slower and still over memory gate |
| D/E16 MBS10 + precision-aware + `core_attn` recompute | 24.06% | 25.13% | 67270.68 | 93.453 GB | 1.996% | Reject; slower and still over memory gate |

Decision: reject Phase36 and keep the existing E16 locks. `core_attn` recompute
does not recover the faster memory-edge E16 rows under the 84 GB production
gate. Together with Phase29 (`moe_act` recompute), this closes the current
config-only memory-relief path for E16. Further E16 movement toward 30% would
need either a real runtime memory reduction that does not add comparable
recompute cost, or a deliberate relaxation of the production memory gate.

The lock table and budget were recomputed with Phase36 excluded. The selected
rows stayed unchanged and the total estimate remains:

```text
total logical H100 GPU-hours: 3338.956
```

## Phase37 E32 Local Audit / No-Run Decision

After Phase36, the remaining question was whether another bounded local E32
configuration-only probe was justified before moving to runtime or dispatcher
work. The current evidence does not support another training submission:

| Row | Best safe lock | Best near-miss | Decision |
| --- | ---: | ---: | --- |
| A/E32 EP1 | 24.90% MFU, MBS72, 79.803 GB | MBS80 reached 25.12% but reserved 87.839 GB; precision MBS80 was slower at 24.27% and still over memory | Keep MBS72 lock |
| B/E32 EP1 | 24.62% MFU, MBS32, 77.666 GB | EP1 alltoall reached 24.78%, only +0.65% over lock and below the 3% promotion gate | Keep current lock |
| C/E32 EP2 | 21.76% MFU, MBS9, 80.717 GB | MBS10 precision/overlap/cuda-graph was 21.73%, slightly slower | Keep current lock |
| D/E32 EP4 | 17.65% MFU, MBS8, 61.849 GB | later recompute, overlap, dispatcher, and sync probes did not produce a healthier winner | Keep current lock |

Decision: no new E32 local config-only run is justified under the fixed Stage 1
recipe and the 20-minute controlled-job rule. A/E32 and B/E32 are likely bounded
by local E32 MoE overhead plus the memory gate; C/E32 and D/E32 are bounded by
EP communication/dispatcher behavior. Further movement toward 30% MFU needs a
runtime or backend improvement, such as a working HybridEP/DeepEP path, a real
all-to-all synchronization reduction, or a lower-overhead memory path that does
not add recompute cost.

## Phase38 HybridEP Runtime-JIT Preflight Gate

Phase38 added the missing no-training gate for HybridEP. The earlier
`h100_deepep_preflight.py` checked DeepEP dispatch/combine and import-level
`HybridEPBuffer` availability, but it did not call the Megatron-Core
`hybrid_ep_dispatch` path that training uses. The preflight now has an opt-in
mode:

```bash
H100_DEEPEP_PREFLIGHT_REQUIRE_HYBRIDEP=1 \
H100_DEEPEP_PREFLIGHT_HYBRIDEP_JIT=1 \
H100_DEEPEP_PREFLIGHT_GPUS=2 \
H100_DEEPEP_PREFLIGHT_LOCAL_EXPERTS=16 \
bash scripts/submit_h100_deepep_preflight.sh
```

Two wrapper issues were fixed before the gate reached HybridEP itself:

- `scripts/submit_h100_deepep_preflight.sh` now puts local
  `external/Megatron-Bridge/src` and
  `external/Megatron-Bridge/3rdparty/Megatron-LM` on `PYTHONPATH`.
- `scripts/h100_deepep_preflight.py` adds a diagnostic-only
  `nvidia_resiliency_ext.__version__` shim when the package is present but
  lacks the metadata Megatron-Core expects during import.

The real H100 preflight then reached the target runtime path and failed in
`00:00:15`:

| Job | Purpose | Slurm state | Elapsed | Result |
| --- | --- | --- | ---: | --- |
| `1898799` | 2-H100 HybridEP `hybrid_ep_dispatch` JIT preflight | `FAILED` | `00:00:15` | Reproduced CUDA 12.6 HybridEP JIT compile failure |

The JSON output confirmed the backend was otherwise present:

```text
cuda_device=NVIDIA H100
cuda_capability=9.0
deep_ep_has_hybridep=true
deep_ep_sm90_compiled=true
hybridep_jit_requested=true
```

The failure is the same backend compile error seen in Phase34/35 training:

```text
deep_ep/backend/hybrid_ep_backend.cuh(3719): error:
namespace "cuda::ptx" has no member "cp_async_mbarrier_arrive_noinc"
```

Phase38b then added a local CUDA 12.6 compatibility patcher for the installed
DeepEP HybridEP backend:

```bash
python scripts/patch_h100_hybridep_cuda126.py
```

The patcher is idempotent and keeps a `.cuda126_compat.bak` backup beside the
installed `hybrid_ep_backend.cuh`. It replaces the missing CUDA 12.6 C++ wrapper
for `cp.async.mbarrier.arrive.noinc` with inline PTX and rewrites the affected
`cp_async_bulk(..., space_shared, space_global, ..., mbarrier)` calls to the
CUDA 12.6-compatible cluster/global overload.

After that patch, the same no-training gate passed:

| Job | Purpose | Slurm state | Elapsed | Result |
| --- | --- | --- | ---: | --- |
| `1898801` | 2-H100 HybridEP `hybrid_ep_dispatch` JIT preflight | `COMPLETED` | `00:00:16` | `hybridep_jit_status=ok`, `hybridep_jit_max_abs_diff=0.0` |

Decision: HybridEP is no longer blocked at import or runtime-JIT level in the
patched CUDA 12.6 environment. It still requires a bounded training probe before
it can be considered for Stage 1 promotion.

## Phase39 HybridEP CUDA 12.6 Training Probe

Phase39 submitted the two E32 communication-risk rows that could plausibly
benefit from the now-working HybridEP path. Both jobs completed cleanly inside
the 20-minute cap:

| Job | Row | Slurm state | Elapsed |
| --- | --- | --- | ---: |
| `1898802` | C/E32 EP2 flex/HybridEP MBS9 GBS360 overlap + attention graph + CPU socket affinity | `COMPLETED` | `00:06:00` |
| `1898803` | D/E32 EP4 flex/HybridEP MBS8 GBS128 precision-aware optimizer + `moe_act` recompute | `COMPLETED` | `00:04:33` |

Checker result:

| Row | Phase39 MFU | Current lock MFU | tok/s/GPU | Current lock tok/s/GPU | CV | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| C/E32 EP2 flex/HybridEP | 21.28% | 21.76% | 100,498.9 | 102,758.2 | 3.153% | Healthy but 2.199% slower; reject |
| D/E32 EP4 flex/HybridEP | 10.28% | 17.65% | 28,734.4 | 49,362.4 | 11.379% | Slower and unstable; reject |

Decision: keep the existing alltoall locks for C/E32 and D/E32. The CUDA 12.6
HybridEP patch is useful infrastructure, but the patched HybridEP dispatcher did
not improve Stage 1 E32 throughput on the tested shapes. The lock table and
GPU-hour budget remain unchanged.

## Phase40 E16 TE Op-Fuser Probe

Phase40 tested a local E16 systems change that does not alter the scientific
recipe: keep Switch top-1 near-dropless MoE fixed, but enable the Transformer
Engine op fuser and TE activation path on the current A-D E16 locks. All jobs
completed inside the 20-minute cap:

| Job | Row | Slurm state | Elapsed |
| --- | --- | --- | ---: |
| `1898807` | A/E16 EP1 allgather MBS64 GBS256 + TE op fuser | `COMPLETED` | `00:03:40` |
| `1898808` | B/E16 EP1 allgather MBS40 GBS160 + TE op fuser | `COMPLETED` | `00:03:55` |
| `1898809` | C/E16 EP1 allgather MBS20 GBS160 + TE op fuser | `COMPLETED` | `00:08:20` |
| `1898810` | D/E16 EP2 alltoall MBS8 GBS256 + precision-aware optimizer + TE op fuser | `COMPLETED` | `00:11:23` |

Checker result:

| Row | Phase40 MFU | Previous lock MFU | tok/s/GPU | Improvement | CV | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A/E16 | 30.08% | 27.37% | 534,524.1 | +9.884% | 1.827% | Promote; reaches 30% target |
| B/E16 | 32.45% | 27.52% | 281,149.7 | +17.889% | 0.832% | Promote; exceeds 30% target |
| C/E16 | 24.04% | 27.49% | 113,557.0 | -12.549% | 7.520% | Reject; slower and unstable |
| D/E16 | 25.42% | 25.13% | 71,066.8 | +1.155% | 3.153% | Reject; below 3% improvement gate |

Decision: promote only A/E16 and B/E16. Keep the existing C/E16 and D/E16 locks.
The accepted rows lower the measured logical Stage 1 budget from `3339.0` to
`3326.0` H100 GPU-hours. The selector and budget tools now support
`--exclude-variant`, so the rejected D/E16 Phase40 row can be excluded without
discarding the accepted A/B rows from the same stage.

Operational note: `sacct` showed Phase40 jobs requested `gres/gpu:h100=4` even
for logical g1/g2 rows. The matrix runner now rewrites a base profile GRES such
as `gpu:h100:4` to the row-local count (`gpu:h100:1`, `gpu:h100:2`, etc.) before
future submissions.

## Phase41 E16 Residual 30% Probe

Phase41 targeted only the remaining E16 gaps after Phase40. It tested whether
the TE op-fuser win transfers to C/E16 when combined with the current
precision-aware optimizer and attention CUDA graph stack, and whether D/E16 can
gain from larger GBS amortization. The scientific recipe remained fixed.

| Job | Row | Slurm state | Elapsed | Requested H100s |
| --- | --- | --- | ---: | ---: |
| `1898816` | C/E16 MBS20 GBS160 precision + attention graph + TE op-fuser | `COMPLETED` | `00:06:05` | 1 |
| `1898817` | C/E16 MBS22 GBS176 precision + attention graph + TE op-fuser | `COMPLETED` | `00:06:29` | 1 |
| `1898818` | D/E16 MBS8 GBS384 precision-aware optimizer | `TIMEOUT` | `00:20:02` | 2 |
| `1898819` | D/E16 MBS8 GBS384 precision-aware optimizer + TE op-fuser | `COMPLETED` | `00:15:56` | 2 |

Checker result:

| Row | Phase41 MFU | Previous lock MFU | tok/s/GPU | Improvement | CV | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| C/E16 MBS20 + precision/graph/op-fuser | 32.61% | 27.49% | 154,021.2 | +18.613% | 1.487% | Promote candidate |
| C/E16 MBS22 + precision/graph/op-fuser | 33.23% | 27.49% | 156,931.5 | +20.855% | 1.700% | Promote; best C/E16 lock |
| D/E16 GBS384 precision | 17.30% | 25.13% | 48,365.5 | -31.158% | 3.066% | Reject; timed out |
| D/E16 GBS384 precision + TE op-fuser | 25.66% | 25.13% | 71,743.0 | +2.117% | 1.070% | Reject; below 3% improvement gate |

Decision: promote C/E16 to
`phase41_c_e16_ep1_ag_mbs22_gbs176_precision_cuda_graph_attn_te_op_fuser`.
Keep the previous D/E16 lock. The accepted row lowers the measured logical
Stage 1 budget from `3326.0` to `3278.752` H100 GPU-hours. Current E16 state:
A/E16 `30.08%`, B/E16 `32.45%`, C/E16 `33.23%`, D/E16 `25.13%`.

Resource note: after the matrix-runner GRES fix, `ReqTRES` showed the intended
row-local GPU counts (`gpu:h100=1` for C rows and `gpu:h100=2` for D rows).
`AllocTRES` still showed four H100s because the base H100 profile uses
exclusive-node scheduling; budget reporting continues to count logical training
GPU-hours from tok/s/GPU.

## Phase42 E32 Local TE Op-Fuser Probe

Phase42 transferred the Phase40/41 TE op-fuser path to the local EP1 E32 rows.
It targeted A/E32 and B/E32 only, using clean non-profiled jobs capped at
`00:20:00`. The scientific recipe remained fixed.

| Job | Row | Slurm state | Elapsed | Requested H100s |
| --- | --- | --- | ---: | ---: |
| `1898828` | A/E32 MBS72 GBS144 + TE op-fuser | `COMPLETED` | `00:02:29` | 1 |
| `1898829` | A/E32 MBS80 GBS160 + TE op-fuser | `COMPLETED` | `00:02:35` | 1 |
| `1898830` | B/E32 MBS32 GBS128 precision + attention graph + TE op-fuser | `COMPLETED` | `00:05:32` | 1 |
| `1898831` | B/E32 MBS36 GBS144 precision + attention graph + TE op-fuser | `COMPLETED` | `00:03:43` | 1 |

Checker result:

| Row | Phase42 MFU | Previous lock MFU | tok/s/GPU | Improvement | Memory | CV | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A/E32 MBS72 + TE op-fuser | 25.18% | 24.90% | 447,446.5 | +1.123% | 68.478 GB | 5.528% | Reject; CV gate |
| A/E32 MBS80 + TE op-fuser | 27.33% | 24.90% | 485,739.7 | +9.777% | 75.256 GB | 4.220% | Promote |
| B/E32 MBS32 + precision/graph/op-fuser | 17.40% | 24.62% | 150,770.1 | -29.332% | 74.646 GB | 4.344% | Reject |
| B/E32 MBS36 + precision/graph/op-fuser | 28.41% | 24.62% | 246,190.8 | +15.393% | 70.802 GB | 2.625% | Promote |

Decision: promote A/E32 to `phase42_a_e32_ep1_ag_mbs80_gbs160_te_op_fuser`
and B/E32 to
`phase42_b_e32_ep1_ag_mbs36_gbs144_precision_cuda_graph_attn_te_op_fuser`.
The accepted rows lower the measured logical Stage 1 budget from `3278.752` to
`3265.848` H100 GPU-hours. Local E32 is now close to the 30% stretch target:
A/E32 `27.33%`, B/E32 `28.41%`.

## Phase43 E32 Local Memory-Edge Probe

Phase43 made one bounded follow-up on the local EP1 E32 rows after Phase42. It
tested whether A/E32 or B/E32 could reach the 30% stretch target by pushing the
same TE op-fuser / precision-aware path closer to the memory edge. All rows were
clean non-profiled jobs capped at `00:20:00`; no scientific recipe knobs changed.

| Job | Row | Slurm state | Elapsed | Requested H100s |
| --- | --- | --- | ---: | ---: |
| `1898834` | A/E32 MBS88 GBS176 + TE op-fuser | `COMPLETED` | `00:02:42` | 1 |
| `1898835` | A/E32 MBS80 GBS320 + TE op-fuser | `COMPLETED` | `00:04:17` | 1 |
| `1898836` | B/E32 MBS40 GBS160 precision + attention graph + TE op-fuser | `COMPLETED` | `00:06:06` | 1 |
| `1898837` | B/E32 MBS44 GBS176 precision + attention graph + TE op-fuser | `COMPLETED` | `00:04:14` | 1 |

Checker result:

| Row | Phase43 MFU | Current lock MFU | tok/s/GPU | Improvement | Memory | CV | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A/E32 MBS88 + TE op-fuser | 27.73% | 27.33% | 492,785.6 | +1.451% | 82.043 GB | 3.221% | Reject; below 3% improvement gate |
| A/E32 MBS80 GBS320 + TE op-fuser | 27.90% | 27.33% | 495,902.5 | +2.092% | 75.256 GB | 0.997% | Reject; below 3% improvement gate |
| B/E32 MBS40 precision/graph/op-fuser | 19.20% | 28.41% | 166,368.8 | -32.423% | 74.856 GB | 4.281% | Reject; regression |
| B/E32 MBS44 precision/graph/op-fuser | 29.81% | 28.41% | 258,357.9 | +4.942% | 90.563 GB | 2.496% | Reject; over 84 GB memory gate |

Decision: keep the Phase42 A/E32 and B/E32 locks. Phase43 shows that B/E32 can
nearly hit 30% MFU when pushed to MBS44, but the memory reservation is not safe
for production. A/E32 is healthy near the memory edge but did not improve enough
to justify another lock change. The measured logical Stage 1 budget remains
`3265.848` H100 GPU-hours. The next E32 work should not be another blind local
MBS sweep; it should profile the accepted A/B local E32 locks and focus on
memory-safe runtime changes or the C/D communication path.

## Phase44 D/E16 CUDA Graph + TE Op-Fuser Probe

Phase44 targeted the only remaining E16 row below the 30% hard target: D/E16.
The probe tested whether the C/E16 winning stack, attention CUDA graph plus TE
op-fuser, transfers to the D/E16 EP2 alltoall row. It stayed narrow: three
clean, non-profiled D/E16 jobs, all capped at `00:20:00`, with the fixed
near-dropless Switch top-1 recipe unchanged.

| Job | Row | Slurm state | Elapsed | Requested H100s |
| --- | --- | --- | ---: | ---: |
| `1898844` | D/E16 MBS8 GBS256 precision + attention graph + TE op-fuser | `COMPLETED` | `00:11:05` | 2 |
| `1898845` | D/E16 MBS8 GBS320 precision + attention graph + TE op-fuser | `COMPLETED` | `00:13:29` | 2 |
| `1898846` | D/E16 MBS8 GBS384 precision + attention graph + TE op-fuser | `COMPLETED` | `00:19:32` | 2 |

Checker result:

| Row | Phase44 MFU | Current lock MFU | Target tok/s/GPU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E16 GBS256 precision/graph/op-fuser | 25.16% | 25.13% | 83,881.0 | 70,351.6 | +0.137% | 61.543 GB | 4.020% | pass | Reject; below 3% improvement gate |
| D/E16 GBS320 precision/graph/op-fuser | 25.81% | 25.13% | 83,881.0 | 72,169.9 | +2.725% | 60.201 GB | 2.912% | pass | Reject; below 3% improvement gate |
| D/E16 GBS384 precision/graph/op-fuser | 19.84% | 25.13% | 83,881.0 | 55,482.2 | -21.028% | 60.438 GB | 6.726% | pass | Reject; CV gate and regression |

Decision: Phase44 does not provide a strong enough improvement to count as a
new optimization win under the strict `>=3%` per-phase gate. It does, however,
produce a healthy faster D/E16 row at GBS320. The aggregate lock selector uses
the fastest healthy measured row for budget planning, so the refreshed selected
table now uses
`phase44_d_e16_ep2_a2a_mbs8_gbs320_precision_cuda_graph_attn_te_op_fuser`
at `25.81%` MFU. This is still below the 30% E16 target and confirms that the
attention CUDA graph plus TE op-fuser stack is not enough under the current
alltoall path. GBS384 remains rejected because it is unstable and nearly
consumes the whole 20-minute cap.

## Phase45/47 D/E16 Nsys Attribution

Phase45/47 profiled the D/E16 current lock and the Phase44 GBS320 near-miss.
These were diagnostic Nsys jobs, not promotion runs. The first current-lock
profile attempt failed because the fused TEGroupedMLP proof was applied to a
row that intentionally did not enable the TE op-fuser; Phase47 replayed the
current lock without that diagnostic-only proof.

| Job | Row | Slurm state | Elapsed | Result |
| --- | --- | --- | ---: | --- |
| `1898852` | D/E16 current lock, Phase45 first attempt | `FAILED` | `00:00:21` | Diagnostic setup error; no profile |
| `1898853` | D/E16 GBS320 precision + attention graph + TE op-fuser | `COMPLETED` | `00:04:07` | Nsys profile collected |
| `1898858` | D/E16 current lock replay | `COMPLETED` | `00:04:00` | Nsys profile collected |

Nsys attribution:

| Row | Communication | TE GEMM | Elementwise | Dispatch/permute | Attention | Router | Main readout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Current D/E16 lock | 34.78% | 23.70% | 22.34% | 6.34% | 5.22% | 0.26% | Communication is already the largest bucket |
| GBS320 graph/op-fuser near-miss | 42.46% | 26.24% | 10.31% | 8.80% | 0.47% | 0.39% | Graph/op-fuser reduces attention share but exposes more alltoall/communication |

Decision: use the Phase44 GBS320 row for budget/selected-config planning, but
do not treat it as sufficient optimization progress toward 30%. The profile
shows that the remaining gap is not attention or router work; it is primarily
communication/alltoall plus expert GEMM and dispatch cost. The next D/E16 path
should therefore be communication/runtime work, not another GBS/MBS sweep under
the same alltoall stack.

## Phase46 A/B E32 Local Winner Nsys

Phase46 profiled the accepted A/E32 and B/E32 local EP1 locks. These rows are
close to the 30% stretch target under clean non-profiled measurement, so the
purpose was bottleneck attribution, not promotion. Both jobs were single-H100
Nsys captures capped at `00:20:00`.

| Job | Row | Slurm state | Elapsed | Requested H100s |
| --- | --- | --- | ---: | ---: |
| `1898854` | A/E32 MBS80 GBS160 + TE op-fuser light Nsys | `COMPLETED` | `00:01:33` | 1 |
| `1898855` | B/E32 MBS36 GBS144 precision + attention graph + TE op-fuser light Nsys | `COMPLETED` | `00:02:49` | 1 |

Checker result:

| Row | Diagnostic MFU | Clean lock MFU | tok/s/GPU | Memory | CV | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A/E32 light Nsys | 17.77% | 27.33% | 315,714.4 | 75.256 GB | 19.995% | Diagnostic only; profiler overhead |
| B/E32 light Nsys | 16.53% | 28.41% | 143,223.7 | 68.919 GB | 21.773% | Diagnostic only; profiler overhead |

Nsys attribution:

| Row | TE GEMM | torch elementwise | norm/activation | attention | dispatch/permute | router | Main readout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A/E32 | 37.62% | 15.56% | 9.36% | 12.38% | 2.14% | 0.91% | No router/permute wall; attention still visible |
| B/E32 | 45.83% | 19.08% | 12.44% | 2.42% | 2.94% | 0.91% | No router/permute wall; non-GEMM elementwise/activation overhead remains |

CUDA API time was dominated by synchronization under Nsys:
A/E32 had `cudaStreamSynchronize=66.9%`; B/E32 had
`cudaStreamSynchronize=45.8%`. Because these are single-GPU EP1 rows, the
synchronization should be interpreted as local runtime/profiler-visible host
waiting, not alltoall communication. Phase46 supports a narrow next local-E32
candidate: test attention CUDA graph on A/E32's current MBS80/op-fuser shape.
For B/E32, the remaining gap is less likely to be fixed by router/permute flags
and more likely needs broader fused-kernel/runtime work or accepting the current
near-30% lock.

## Phase48 A/E32 Attention Graph Clean Probe

Phase48 tested the one narrow A/E32 follow-up suggested by Phase46: add
attention CUDA graph capture to the current A/E32 MBS80 + TE op-fuser shape.
Both jobs were clean non-profiled single-H100 runs capped at `00:20:00`, with
the fixed near-dropless Switch top-1 recipe unchanged.

| Job | Row | Slurm state | Elapsed | Requested H100s |
| --- | --- | --- | ---: | ---: |
| `1898860` | A/E32 MBS80 GBS160 + attention graph + TE op-fuser | `COMPLETED` | `00:02:37` | 1 |
| `1898861` | A/E32 MBS80 GBS320 + attention graph + TE op-fuser | `COMPLETED` | `00:04:16` | 1 |

Checker result:

| Row | Phase48 MFU | Previous A/E32 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| A/E32 MBS80 GBS160 graph/op-fuser | 27.29% | 27.33% | 484,913.1 | -0.170% | 75.256 GB | 3.988% | pass | Reject; flat versus current lock |
| A/E32 MBS80 GBS320 graph/op-fuser | 27.94% | 27.33% | 496,503.7 | +2.216% | 75.256 GB | 0.498% | pass | Healthy near-miss; below strict 3% gate |

Decision: Phase48 does not reach 30% and does not satisfy the strict 3%
optimization gate. The aggregate selected-config table still adopts the
GBS320 row because it is the fastest healthy measured A/E32 row and reduces the
measured Stage 1 budget. The updated selected table is:

| Core row | Selected variant | MFU | tok/s/GPU | Memory | CV |
| --- | --- | ---: | ---: | ---: | ---: |
| A/E32 | `phase48_a_e32_ep1_ag_mbs80_gbs320_cuda_graph_attn_te_op_fuser` | 27.94% | 496,503.7 | 75.256 GB | 0.498% |
| D/E16 | `phase44_d_e16_ep2_a2a_mbs8_gbs320_precision_cuda_graph_attn_te_op_fuser` | 25.81% | 72,169.9 | 60.201 GB | 2.912% |

The refreshed measured logical Stage 1 budget is now `3246.992` H100
GPU-hours. Remaining hard rows are D/E16, C/E32, and D/E32; A/B local E32 are
near the 30% stretch target but still short.

## Phase49 D/E32 Precision Stability Replay

Phase49 replayed the fastest D/E32 near-miss from Phase3E:
`phase3e_d_e32_ep4_a2a_mbs8_gbs128_precision_aware`. That row had reached
`19.14%` MFU but missed the stability gate with `CV=5.496%`. The replay was a
single clean non-profiled 4-H100 job capped at `00:20:00`.

| Job | Row | Slurm state | Elapsed | Requested H100s |
| --- | --- | --- | ---: | ---: |
| `1898863` | D/E32 EP4 MBS8 GBS128 precision-aware stability replay | `COMPLETED` | `00:07:04` | 4 |

Checker result:

| Row | Phase49 MFU | Current D/E32 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E32 precision-aware, no recompute | 18.73% | 17.65% | 52,357.6 | +6.068% | 74.566 GB | 6.326% | pass | Reject; CV instability reproduced |

Decision: Phase49 alone is not promotable because it reproduces the CV failure
seen earlier. However, the throughput trace showed the row stabilizing late in
the run, so Phase50 ran one longer plateau confirmation before closing this
branch.

## Phase50 D/E32 Precision Plateau Confirm

Phase50 retested the faster D/E32 no-recompute precision-aware row, but changed
only the measurement hygiene: `360` total iterations and `184` warmup
iterations, still capped at `00:20:00`. The scientific recipe remained fixed
and near-dropless: `moe_expert_capacity_factor=null` and
`moe_pad_expert_input_to_capacity=false`.

| Job | Row | Slurm state | Elapsed | Requested H100s |
| --- | --- | --- | ---: | ---: |
| `1898865` | D/E32 EP4 MBS8 GBS128 precision-aware plateau confirm | `COMPLETED` | `00:09:16` | 4 |

Checker result:

| Row | Phase50 MFU | Previous D/E32 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E32 precision-aware plateau confirm | 20.61% | 17.65% | 57,634.3 | +16.758% | 74.566 GB | 3.876% | pass | Promote as new D/E32 lock |

Decision: promote
`phase50_d_e32_ep4_a2a_mbs8_gbs128_precision_aware_plateau_confirm` for the
near-term H100 local lock table. The longer plateau window shows that the
faster precision-aware row can pass the stability gate without selective
`moe_act` recompute. This does not reach the 30% E32 stretch target, but it is a
real clean-run improvement and reduces the measured logical Stage 1 budget to
`3143.612` H100 GPU-hours.

## Phase51 D/E32 Plateau Winner Light Nsys

Phase51 profiled the newly promoted Phase50 D/E32 lock. This was diagnostic
only and was not eligible to replace the clean non-profiled Phase50 throughput
measurement. The job was a single 4-H100 Nsys run capped at `00:20:00`, with a
short profile window over steps `28-32`.

| Job | Row | Slurm state | Elapsed | Requested H100s |
| --- | --- | --- | ---: | ---: |
| `1898866` | D/E32 EP4 MBS8 GBS128 precision-aware plateau winner light Nsys | `COMPLETED` | `00:02:21` | 4 |

Checker result:

| Row | Profiled MFU | Clean lock MFU | Memory | CV | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| D/E32 plateau winner light Nsys | 11.31% | 20.61% | 69.888 GB | 23.555% | Reject for promotion; diagnostic only |

Nsys phase attribution:

| Phase | Share |
| --- | ---: |
| communication | 58.44% |
| torch elementwise | 15.31% |
| TE GEMM | 13.48% |
| attention | 3.35% |
| dispatch/permute | 3.17% |
| optimizer | 2.30% |
| router | 0.16% |

The dominant kernel was NCCL `SendRecv`, accounting for about `58.4%` of the
captured GPU kernel time. This confirms the remaining D/E32 gap is still
communication/synchronization dominated, not router, permutation, or dense
Transformer compute dominated. The next D/E32 optimization should target the EP
all-to-all runtime/dispatcher path or an alternative communication layout; do
not spend more budget on broad local-MBS or MoE-fusion sweeps for this row
without new evidence.

## Phase52 A2A CPU Split-Lists Probe

Phase52 tested a narrow all-to-all runtime change: after Megatron-Core's normal
dropless split synchronization, the dispatcher normalizes CPU split metadata to
plain Python integer lists before `all_to_all_single`. The scientific recipe
remained fixed: K200 64k data/tokenizer, sequence length 2048, Switch top-1
routing, `moe_expert_capacity_factor=null`, and
`moe_pad_expert_input_to_capacity=false`. The runtime patch was opt-in via
`PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS=1`, and both logs confirmed the patch
installed.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898867` | D/E16 EP2 MBS8 GBS320 precision + attention graph + TE op-fuser + CPU split lists | `COMPLETED` | `00:13:23` | 2 | 4 |
| `1898868` | C/E32 EP2 MBS9 GBS360 overlap + attention graph + CPU socket + CPU split lists | `COMPLETED` | `00:10:32` | 2 | 4 |

The jobs used exclusive H100 node allocations for measurement hygiene, so Slurm
accounting charged the full 4-GPU node even though each training row used 2
logical GPUs. The budget table below continues to report logical training
GPU-hours from `tok/s/GPU`.

Checker result:

| Row | Phase52 MFU | Previous lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E16 CPU split lists | 26.07% | 25.81% | 72,893.9 | +1.003% | 60.190 GB | 2.596% | pass | Healthy but below strict 3% improvement gate; selected as fastest healthy D/E16 row |
| C/E32 CPU split lists | 21.82% | 22.08% | 103,044.0 | -1.180% | 80.875 GB | 1.507% | pass | Reject; slower than Phase31 lock |

Decision: CPU split-list normalization is not a major fix for the remaining
all-to-all wall. Keep the Phase31 C/E32 lock. Promote the Phase52 D/E16 row
only in the aggregate fastest-healthy selected-config table; it is a real clean
health-passing improvement, but too small to justify further split-list variants
by itself. The refreshed measured logical Stage 1 budget is now `3138.720`
H100 GPU-hours.

## Phase53 B/E32 Memory-Edge Refine

Phase53 targeted the B/E32 local EP1 row, which was close to the 30% E32 stretch
target. It tested only memory-edge MBS/GBS changes around the current
precision-aware + attention CUDA graph + TE op-fuser lock. All jobs were clean
non-profiled single-H100 rows capped at `00:20:00`; the fixed K200 64k
near-dropless recipe remained unchanged.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898870` | B/E32 MBS41 GBS164 | `COMPLETED` | `00:04:05` | 1 | 4 |
| `1898871` | B/E32 MBS42 GBS168 | `COMPLETED` | `00:04:11` | 1 | 4 |
| `1898872` | B/E32 MBS43 GBS172 | `COMPLETED` | `00:06:18` | 1 | 4 |

As with the other clean H100 stages, Slurm charged full exclusive 4-GPU node
allocations for measurement hygiene, while the budget table reports logical
training GPU-hours from `tok/s/GPU`.

Checker result:

| Row | Phase53 MFU | Previous lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| B/E32 MBS41 GBS164 | 29.14% | 28.41% | 252,544.8 | +2.581% | 76.227 GB | 2.538% | pass | Healthy near-miss; selected as fastest healthy B/E32 row |
| B/E32 MBS42 GBS168 | 29.09% | 28.41% | 252,043.1 | +2.377% | 87.965 GB | 2.610% | pass | Reject; over 84 GB memory gate |
| B/E32 MBS43 GBS172 | 19.74% | 28.41% | 171,064.5 | -30.515% | 78.282 GB | 3.895% | pass | Reject; throughput regression |

Decision: promote `phase53_b_e32_ep1_ag_mbs41_gbs164_precision_cuda_graph_attn_te_op_fuser`
in the fastest-healthy selected-config table. It does not satisfy the strict 3%
improvement gate and still misses 30% MFU by about `2.94%` throughput, but it is
a clean improvement over the previous B/E32 lock. The refreshed measured
logical Stage 1 budget is now `3136.904` H100 GPU-hours.

## Phase54 D/E16 Current-Stack Overlap Probe

Phase54 targeted the only E16 row still materially below the 30% hard target.
It cloned the Phase52 D/E16 selected stack and changed only the EP communication
overlap path: `model.overlap_moe_expert_parallel_comm=true` and
`model.delay_wgrad_compute=true`. The run kept the fixed Stage 1 recipe:
K200 64k data/tokenizer, sequence length 2048, Switch top-1 routing, BF16,
`moe_expert_capacity_factor=null`, `moe_pad_expert_input_to_capacity=false`,
precision-aware optimizer, attention-only CUDA graph, TE op-fuser, and the
CPU split-list A2A runtime patch.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898874` | D/E16 EP2 MBS8 GBS320 current stack + EP overlap | `COMPLETED` | `00:11:55` | 2 | 4 |

Checker result:

| Row | Phase54 MFU | Previous D/E16 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E16 current stack + EP overlap | 28.81% | 26.07% | 80,561.5 | +10.519% | 69.621 GB | 1.765% | pass | Promote; strongest D/E16 row so far |

Decision: promote
`phase54_d_e16_ep2_a2a_mbs8_gbs320_precision_cuda_graph_attn_te_op_fuser_cpu_split_lists_overlap`
as the D/E16 selected config. It still misses the 30% target by about `4.12%`
throughput, but it is a large, clean systems improvement and validates that EP
overlap transfers when applied to the current D/E16 stack. The refreshed
measured logical Stage 1 budget is now `3090.480` H100 GPU-hours. A short Nsys
profile of this new winner is the next useful diagnostic before spending more
D/E16 tuning compute.

## Phase55 D/E16 Overlap Winner Light Nsys

Phase55 profiled the new Phase54 D/E16 winner for bottleneck attribution only.
It used the same fixed recipe and current selected D/E16 stack, but ran only 40
iterations with an Nsight Systems capture window over steps 28-32. This row is
not used for promotion throughput because profiler overhead perturbs the step
time.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898875` | D/E16 Phase54 winner + light Nsys | `COMPLETED` | `00:04:06` | 2 | 4 |

Checker result:

| Row | Diagnostic MFU | tok/s/GPU | Memory | CV | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| D/E16 Phase54 winner + light Nsys | 26.36% | 73,692.3 | 62.449 GB | 29.913% | Diagnostic only; reject for promotion because Nsys capture reduced the measured window to 7/8 counted steps |

Nsys phase attribution:

| Phase | Time |
| --- | ---: |
| Communication | 41.62% |
| TE GEMM | 27.16% |
| Torch elementwise | 10.46% |
| Dispatch/permute | 8.48% |
| Normalization/activation | 8.13% |
| Optimizer | 1.12% |
| Loss/vocab | 0.91% |
| Attention | 0.48% |
| Router | 0.40% |

The top kernel remains `ncclDevKernel_SendRecv`, accounting for about 41.6% of
captured GPU kernel time, with `ncclDevKernel_AllGather_RING_LL` adding another
4.8%. CUDA API time is also synchronization-heavy:
`cudaEventSynchronize=57.8%` and `cudaStreamSynchronize=19.3%`. This means the
remaining D/E16 gap to 30% is still an all-to-all communication/overlap problem,
not missing router/permutation fusions. The useful next D/E16 work is therefore
narrow communication-path tuning or a dispatcher/backend probe, not more MBS/GBS
or dense Transformer tuning.

## Phase56 D/E16 Socket/Graph-Register Probe

Phase56 tested the final narrow D/E16 communication-path tweak on the Phase54
winner: CPU socket binding plus `NCCL_GRAPH_REGISTER=0`. It stayed a clean,
non-profiled run and kept the fixed Stage 1 recipe unchanged.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898876` | D/E16 Phase54 stack + CPU socket + `NCCL_GRAPH_REGISTER=0` | `COMPLETED` | `00:11:46` | 2 | 4 |

Checker result:

| Row | Phase56 MFU | Previous D/E16 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E16 socket/graph-register | 29.34% | 28.81% | 82,049.2 | +1.847% | 69.550 GB | 2.156% | pass | Healthy near-miss; superseded by Phase57 |

Decision: keep
`phase56_d_e16_ep2_a2a_mbs8_gbs320_precision_cuda_graph_attn_te_op_fuser_cpu_split_lists_overlap_cpu_socket_graph_register`
as evidence that CPU socket binding plus `NCCL_GRAPH_REGISTER=0` is healthy and
slightly faster than Phase54. It still missed 30% MFU by about `2.23%`
throughput and did not satisfy the strict 3% phase-improvement gate, so a final
GBS amortization probe was run as Phase57.

## Phase57 D/E16 GBS384 Probe

Phase57 kept the full Phase56 stack fixed and changed only `global_batch_size`
from `320` to `384`, with `micro_batch_size=8`. This tested whether
optimizer/update amortization could close the last small D/E16 gap without
changing MoE routing, top-k, capacity, data, tokenizer, sequence length, or
drop policy.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898877` | D/E16 Phase56 stack + GBS384 | `COMPLETED` | `00:13:50` | 2 | 4 |

Checker result:

| Row | Phase57 MFU | Phase56 MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E16 GBS384 | 29.57% | 29.34% | 82,670.1 | +0.757% | 66.647 GB | 1.557% | pass | Selected as fastest healthy D/E16 row; below 3% branch gate |

Decision: select
`phase57_d_e16_ep2_a2a_mbs8_gbs384_precision_cuda_graph_attn_te_op_fuser_cpu_split_lists_overlap_cpu_socket_graph_register`
as the current D/E16 production candidate. It is within about `1.45%` relative
throughput of the 30% target, but Phase56 and Phase57 were both clean
sub-3% improvements. Stop D/E16 micro-tuning here unless the remaining gain can
come from a clearly bounded communication/backend fix that does not alter the
scientific recipe.

The refreshed measured logical Stage 1 budget was `3079.220` H100 GPU-hours
after Phase57. Phase58 then closed most of the remaining local A/B E32 gap.

## Phase58 E32 Local GBS-Amortization Probe

Phase58 targeted the local EP1/allgather E32 rows, A/E32 and B/E32. It kept the
accepted MBS values fixed and changed only GBS to test whether optimizer/update
amortization could move the local E32 rows closer to 30% proposal MFU. The
scientific recipe stayed fixed: K200 64k tokenizer/data path, sequence length
2048, top-1 routing, no capacity padding, no token dropping, and no data or
tokenizer changes.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898914` | A/E32 MBS80/GBS640 attention graph + TE op-fuser | `COMPLETED` | `00:07:41` | 1 | 4 |
| `1898915` | B/E32 MBS41/GBS328 precision-aware attention graph + TE op-fuser | `COMPLETED` | `00:07:18` | 1 | 4 |

Checker result:

| Row | Phase58 MFU | Previous MFU | tok/s/GPU | Improvement | Target gap | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| A/E32 GBS640 | 29.00% | 27.94% | 515,321.4 | +3.790% | 3.458% | 75.256 GB | 2.628% | pass | Promote as new A/E32 lock |
| B/E32 GBS328 | 29.99% | 29.14% | 259,892.4 | +2.909% | 0.027% | 76.240 GB | 3.600% | pass | Selected as fastest healthy B/E32 row; stop further local micro-tuning |

Decision: promote the Phase58 A/E32 and B/E32 rows in the selected config
table. B/E32 is effectively at the 30% target, but the improvement is just below
the strict 3% branch gate, so it should not trigger another blind local E32
sweep. A/E32 still has a small `3.46%` relative target gap; profile only if a
specific low-risk mechanism is needed. The remaining high-leverage optimization
work is now the E32 communication rows, C/E32 and D/E32.

The refreshed measured logical Stage 1 budget was `3076.572` H100 GPU-hours
after Phase58.

## Phase59 D/E32 Split-Lists Transfer Probe

Phase59 tested the only remaining low-risk transfer from the D/E16 communication
stack to D/E32: keep the Phase50 D/E32 production shape fixed, but enable the
study-local CPU split-list alltoall patch, socket CPU binding, and
`NCCL_GRAPH_REGISTER=0`. The phase stayed clean and non-profiled, used the
Phase50 plateau measurement window, and preserved the fixed recipe: no capacity
factor, no pad-to-capacity, no token dropping, no tokenizer/data/top-k change,
and no EP-overlap change.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898917` | D/E32 Phase50 stack + CPU split lists + socket binding + `NCCL_GRAPH_REGISTER=0` | `COMPLETED` | `00:09:25` | 4 | 4 |

Checker result:

| Row | Phase59 MFU | Previous MFU | tok/s/GPU | Improvement | Target gap | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E32 split-list transfer | 20.72% | 20.61% | 57,942.6 | +0.535% | 44.766% | 74.566 GB | 3.630% | pass | Selected as fastest healthy D/E32 row; stop this branch |

Decision: keep
`phase59_d_e32_ep4_a2a_mbs8_gbs128_precision_aware_cpu_split_lists_socket_graph_register`
as the current D/E32 selected config because it is healthy and marginally faster
than Phase50. Do not expand this branch: the improvement is far below the 3%
follow-up gate and does not materially change the D/E32 bottleneck. The useful
next work is either a real dispatcher/backend implementation change or accepting
the measured D/E32 wall-clock multiplier for Stage 1.

The refreshed measured logical Stage 1 budget was `3073.288` H100 GPU-hours
after Phase59.

## Phase60 E32 A2A TE Op-Fuser Transfer

Phase60 tested one narrow transfer to the remaining E32 alltoall rows: apply the
TE op-fuser and attention CUDA graph path to C/E32 and D/E32 without changing
the MoE recipe. C/E32 kept the Phase31 EP2 alltoall overlap shape
(`MBS9/GBS360`) plus socket binding and sync-point instrumentation. D/E32 kept
the Phase59/Phase50 EP4 alltoall precision-aware shape (`MBS8/GBS128`) but
added attention CUDA graph and the TE op-fuser. The phase was clean,
non-profiled, and used 160 iterations with a 32-iteration warmup.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898918` | C/E32 EP2 alltoall MBS9 GBS360 + overlap + attention graph + TE op-fuser | `COMPLETED` | `00:09:10` | 2 | 4 |
| `1898919` | D/E32 EP4 alltoall MBS8 GBS128 + precision-aware optimizer + attention graph + TE op-fuser | `COMPLETED` | `00:05:19` | 4 | 4 |

Checker result:

| Row | Phase60 MFU | Previous MFU | tok/s/GPU | Improvement | Target gap | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| C/E32 TE op-fuser transfer | 24.38% | 22.08% | 115,128.0 | +10.409% | 23.072% | 72.484 GB | 3.755% | pass | Promote |
| D/E32 attention graph + TE op-fuser | 16.41% | 20.72% | 45,882.3 | -20.814% | 82.818% | 62.894 GB | 4.037% | pass | Reject; keep Phase59 |

Decision: promote
`phase60_c_e32_ep2_a2a_mbs9_gbs360_overlap_cuda_graph_attn_te_op_fuser_cpu_socket_sync_point`
as the current C/E32 selected config. Keep
`phase59_d_e32_ep4_a2a_mbs8_gbs128_precision_aware_cpu_split_lists_socket_graph_register`
for D/E32 because the Phase60 D row was much slower. This confirms that the
local TE op-fuser transfer still helps C/E32, but does not solve the D/E32 EP4
communication/synchronization wall.

The refreshed measured logical Stage 1 budget is now `3041.144` H100 GPU-hours.

## Phase61 D/E32 Split-Lists Winner Light Nsys

Phase61 profiled the current D/E32 Phase59 winner for bottleneck attribution
only. It kept the selected D/E32 recipe and runtime stack fixed:
EP4 alltoall, MBS8/GBS128, precision-aware optimizer, CPU split-list alltoall
patch, socket CPU binding, and `NCCL_GRAPH_REGISTER=0`. The profile used a
short Nsight Systems capture over steps 28-32 and is not promotion throughput
evidence.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898921` | D/E32 Phase59 winner + light Nsys | `COMPLETED` | `00:02:20` | 4 | 4 |

Checker result:

| Row | Diagnostic MFU | tok/s/GPU | Memory | CV | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| D/E32 Phase59 winner + light Nsys | 11.39% | 31,850.7 | 69.888 GB | 24.487% | Diagnostic only; reject for promotion because Nsys reduced the measurement window and perturbed step time |

Nsys phase attribution:

| Phase | Time |
| --- | ---: |
| Communication | 54.32% |
| Torch elementwise | 15.87% |
| TE GEMM | 14.04% |
| Dispatch/permute | 5.79% |
| Attention | 3.48% |
| Optimizer | 2.38% |
| Normalization/activation | 1.39% |
| Loss/vocab | 0.40% |
| Router | 0.17% |

The top kernel is `ncclDevKernel_SendRecv`, accounting for about `54.3%` of
captured GPU kernel time. Router work is negligible and TE GEMM is only about
`14.0%`, so the current D/E32 gap is not primarily missing dense Transformer
or router/permutation fusion. The D/E32 row remains communication-bound after
the split-list/socket/graph-register transfer.

Decision: do not expand D/E32 config-only micro-sweeps unless a genuinely new
dispatcher/backend or communication-path mechanism is available. Phase61 is
excluded from production selection and the measured Stage 1 budget remains
`3041.144` H100 GPU-hours. The next bounded clean phase should target C/E32,
where Phase60 showed a real improvement and a small MBS-edge probe is still
plausible under the memory gate.

## Phase62 C/E32 MBS-Edge TE Op-Fuser Probe

Phase62 followed the Phase61 decision by targeting only C/E32, the remaining
E32 row with plausible memory headroom under the alltoall overlap plus attention
CUDA graph plus TE op-fuser stack. It tested MBS10/GBS400 and MBS11/GBS440 as
clean, non-profiled rows with the fixed recipe unchanged.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898922` | C/E32 MBS10/GBS400 + overlap + attention graph + TE op-fuser | `COMPLETED` | `00:09:38` | 2 | 4 |
| `1898923` | C/E32 MBS11/GBS440 + overlap + attention graph + TE op-fuser | `COMPLETED` | `00:10:20` | 2 | 4 |

Checker result:

| Row | Phase62 MFU | Previous MFU | tok/s/GPU | Improvement | Target gap | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| C/E32 MBS10/GBS400 | 26.41% | 24.38% | 124,756.3 | +8.363% | 13.574% | 73.893 GB | 4.450% | pass | Healthy improvement, but superseded by MBS11 |
| C/E32 MBS11/GBS440 | 26.91% | 24.38% | 127,117.0 | +10.414% | 11.465% | 79.167 GB | 1.897% | pass | Promote as new C/E32 lock |

Decision: promote
`phase62_c_e32_ep2_a2a_mbs11_gbs440_overlap_cuda_graph_attn_te_op_fuser_cpu_socket_sync_point`
as the selected C/E32 production candidate. It remains below the 30% stretch
target but is a clean `+10.4%` throughput improvement over Phase60 with
acceptable memory and stable step time. The next useful C/E32 step is a light
Nsight profile of the Phase62 winner before deciding whether a risky MBS12
memory-edge row is justified.

The refreshed measured logical Stage 1 budget is now `3012.016` H100 GPU-hours.

## Phase63 C/E32 Phase62-Winner Light Nsys

Phase63 profiled the new C/E32 Phase62 winner for bottleneck attribution only.
It used the selected C/E32 shape (`MBS11/GBS440`, EP2 alltoall overlap,
attention CUDA graph, TE op-fuser, socket CPU binding, and
`NCCL_GRAPH_REGISTER=0`) with a short Nsight Systems capture over steps 28-32.
The run is diagnostic and is excluded from production selection.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898924` | C/E32 Phase62 winner + light Nsys | `COMPLETED` | `00:03:36` | 2 | 4 |

Checker result:

| Row | Diagnostic MFU | tok/s/GPU | Memory | CV | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| C/E32 Phase62 winner + light Nsys | 25.73% | 121,513.5 | 74.753 GB | 30.413% | Diagnostic only; reject for promotion because Nsys perturbed throughput |

Nsys phase attribution:

| Phase | Time |
| --- | ---: |
| Communication | 42.06% |
| TE GEMM | 26.38% |
| Torch elementwise | 10.13% |
| Dispatch/permute | 9.17% |
| Normalization/activation | 6.54% |
| Other | 1.92% |
| Loss/vocab | 1.34% |
| Optimizer | 1.34% |
| Attention | 0.71% |
| Router | 0.43% |

The top kernel is `ncclDevKernel_SendRecv`, accounting for about `41.9%` of
captured GPU kernel time. The remaining C/E32 gap is therefore still mainly EP
alltoall communication, not missing router fusion or dense Transformer compute.
The next C/E32 optimization should not be a risky MBS12 first; it should test a
communication-path change that preserves the recipe, such as an overlap/sync
variant or a confirmed usable dispatcher backend. Phase63 is excluded from
production selection; the selected C/E32 row remains Phase62 MBS11/GBS440 and
the measured Stage 1 budget remains `3012.016` H100 GPU-hours.

## Phase64 C/E32 Precision-Aware MBS-Edge Probe

Phase64 tested whether precision-aware optimizer state could reduce C/E32
memory enough to safely move beyond the Phase62 MBS11/GBS440 lock. It used two
clean, non-profiled rows and kept the scientific recipe fixed: same C ladder,
E32, EP2 alltoall overlap, K200 64k data/tokenizer, sequence length 2048,
top-1 routing, no capacity factor, no pad-to-capacity, and no token dropping.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898925` | C/E32 MBS11/GBS440 + precision-aware optimizer | `COMPLETED` | `00:10:21` | 2 | 4 |
| `1898926` | C/E32 MBS12/GBS480 + precision-aware optimizer | `COMPLETED` | `00:11:10` | 2 | 4 |

Checker result:

| Row | Proposal MFU | Previous C/E32 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| C/E32 MBS11/GBS440 precision-aware | 26.82% | 26.91% | 126,670.3 | -0.351% | 65.419 GB | 1.294% | pass | Reject; memory lower but slightly slower |
| C/E32 MBS12/GBS480 precision-aware | 27.15% | 26.91% | 128,250.5 | +0.892% | 67.644 GB | 2.131% | pass | Selected as fastest healthy C/E32 row; stop branch because gain is below 3% |

Decision: promote
`phase64_c_e32_ep2_a2a_mbs12_gbs480_precision_overlap_cuda_graph_attn_te_op_fuser_cpu_socket_sync_point`
as the selected C/E32 production candidate because it is a healthy stable
improvement and substantially reduces memory pressure. However, the throughput
gain over Phase62 is only `0.892%`, below the 3% follow-up gate, so do not
expand C/E32 precision-aware MBS micro-sweeps.

The refreshed measured logical Stage 1 budget after Phase64 is `3009.544` H100
GPU-hours.

## Phase65 D/E32 Split-Lists Op-Fuser MBS Edge

Phase65 targeted the remaining hardest Stage 1 row, D/E32. It kept the
scientific recipe fixed: Switch top-1 routing, dropless capacity policy
(`moe_expert_capacity_factor=null`, `moe_pad_expert_input_to_capacity=false`),
the K200 64k tokenizer/data path, BF16 mixed precision, EP4 alltoall, and
precision-aware optimizer. The systems change was narrow: transfer the proven
CPU split-list/socket binding stack, keep `NCCL_GRAPH_REGISTER=0`, enable the
TE op-fuser path, and test whether D/E32 can safely use a larger per-rank
microbatch.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898927` | D/E32 EP4 MBS8/GBS128 + split-lists + TE op-fuser | `COMPLETED` | `00:10:07` | 4 | 4 |
| `1898928` | D/E32 EP4 MBS9/GBS144 + split-lists + TE op-fuser | `COMPLETED` | `00:08:38` | 4 | 4 |

Checker result:

| Row | Proposal MFU | Current D/E32 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E32 MBS8/GBS128 + TE op-fuser | 16.21% | 20.72% | 45,320.7 | -21.783% | 59.270 GB | 3.392% | pass | Reject; lower-MBS transfer regressed |
| D/E32 MBS9/GBS144 + TE op-fuser | 25.05% | 20.72% | 70,040.4 | +20.879% | 67.990 GB | 4.733% | pass | Promote as new D/E32 lock |

Decision: promote `phase65_d_e32_ep4_a2a_mbs9_gbs144_precision_aware_cpu_split_lists_socket_graph_register_te_op_fuser`
as the selected D/E32 production candidate. This is the first D/E32 row above
25% proposal MFU and it stays below the 84 GB memory gate. The result shows
that the real gain came from the larger memory-safe MBS9/GBS144 shape on the
split-list/socket stack, not from simply adding TE op-fuser at the old MBS8
shape.

The refreshed measured logical Stage 1 budget is now `2903.556` H100
GPU-hours. D/E32 remains below the 30% stretch target, but the gap is now much
smaller. The next bounded D/E32 step should profile the Phase65 winner, then
test only one new systems lever at a time, such as an EP communication-path
change or a carefully bounded MBS10 memory-edge probe.

## Phase66 D/E32 Phase65-Winner Light Nsys

Phase66 profiled the new D/E32 Phase65 winner for bottleneck attribution only.
It kept the selected production shape fixed: EP4 alltoall, MBS9/GBS144,
precision-aware optimizer, CPU split-list alltoall patch, socket CPU binding,
`NCCL_GRAPH_REGISTER=0`, and TE op-fuser. The profile used the short steps
28-32 Nsight Systems window and is not promotion throughput evidence.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898930` | D/E32 Phase65 winner + light Nsys | `COMPLETED` | `00:02:09` | 4 | 4 |

Checker result:

| Row | Diagnostic MFU | tok/s/GPU | Memory | CV | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| D/E32 Phase65 winner + light Nsys | 14.97% | 41,869.5 | 60.350 GB | 26.434% | Diagnostic only; reject for promotion because Nsys perturbed throughput |

Nsys phase attribution:

| Phase | Time |
| --- | ---: |
| Communication | 54.00% |
| TE GEMM | 18.67% |
| Torch elementwise | 8.58% |
| Normalization/activation | 5.15% |
| Attention | 4.60% |
| Other | 2.86% |
| Optimizer | 2.82% |
| Dispatch/permute | 2.58% |
| Loss/vocab | 0.53% |
| Router | 0.21% |

The top kernel remains `ncclDevKernel_SendRecv`, accounting for about `54.0%`
of captured GPU kernel time. This confirms that Phase65 improved D/E32 by
increasing the useful MBS/GBS shape on the existing stack, not by removing the
underlying EP4 alltoall communication wall. Further D/E32 work should be
limited to bounded communication-path or carefully staged MBS10 memory-edge
tests. Phase66 is excluded from production selection, so the selected D/E32 row
remains Phase65 and the measured Stage 1 budget remains `2903.556` H100
GPU-hours.

## Phase67 D/E32 MBS10 Memory-Edge Probe

Phase67 ran the carefully bounded D/E32 MBS10 follow-up suggested by the
Phase66 profile. It kept the scientific recipe fixed: K200 64k data/tokenizer,
sequence length 2048, Switch top-1 routing, dropless capacity policy
(`moe_expert_capacity_factor=null`, `moe_pad_expert_input_to_capacity=false`),
BF16 mixed precision, EP4 alltoall, precision-aware optimizer, CPU split-list
alltoall patch, socket CPU binding, `NCCL_GRAPH_REGISTER=0`, and TE op-fuser.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1898932` | D/E32 EP4 MBS10/GBS160 + split-lists + TE op-fuser | `COMPLETED` | `00:09:05` | 4 | 4 |

Checker result:

| Row | Proposal MFU | Previous D/E32 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E32 MBS10/GBS160 + TE op-fuser | 26.28% | 25.05% | 73,470.9 | +4.898% | 65.471 GB | 3.971% | pass | Promote as new D/E32 lock |

Decision: promote
`phase67_d_e32_ep4_a2a_mbs10_gbs160_precision_aware_cpu_split_lists_socket_graph_register_te_op_fuser`
as the selected D/E32 production candidate. This improves the D/E32 row by
`1.23` MFU points over Phase65 while staying comfortably below the 84 GB memory
gate and below the 5% step-time CV gate. The refreshed measured logical Stage 1
budget is now `2879.852` H100 GPU-hours.

Phase67 did not use token dropping, pad-to-capacity, FP8, tokenizer/data
changes, top-k changes, or capacity-factor changes. The remaining D/E32 gap to
30% is still likely EP4 alltoall communication, so further work should use
diagnostic profiling or a narrow communication/dispatcher change rather than a
wide MBS-only sweep.

## Phase69 D/E32 MBS11 Memory-Edge Probe

Phase69 tested the next single memory-edge D/E32 candidate after Phase67. It
kept the Phase67 runtime stack fixed and changed only the per-step shape from
MBS10/GBS160 to MBS11/GBS176.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1908476` | D/E32 EP4 MBS11/GBS176 + split-lists + TE op-fuser | `COMPLETED` | `00:09:57` | 4 | 4 |

Checker result:

| Row | Proposal MFU | Current D/E32 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E32 MBS11/GBS176 + TE op-fuser | 26.46% | 26.28% | 73,989.7 | +0.706% | 73.417 GB | 4.342% | pass | Reject; below 3% improvement gate |

Decision: keep Phase67 as the selected D/E32 production candidate. Phase69 is
healthy but does not materially improve throughput, so the MBS-only memory-edge
branch should stop here.

## Phase70 D/E32 Phase67 Winner Windowed Nsys

Phase70 profiled the exact Phase67 production shape with a longer windowed
Nsys diagnostic than Phase68. It kept D/E32 EP4 alltoall, MBS10/GBS160,
precision-aware optimizer, CPU split lists, socket binding,
`NCCL_GRAPH_REGISTER=0`, TE op-fuser, BF16, top-1 routing, and dropless
capacity policy fixed.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1909862` | D/E32 Phase67 winner + windowed Nsys | `COMPLETED` | `00:04:52` | 4 | 4 |

Checker result:

| Row | Diagnostic MFU | Clean lock MFU | tok/s/GPU | Memory | CV | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| D/E32 Phase67 winner + windowed Nsys | 14.95% | 26.28% | 41,801.3 | 65.469 GB | 31.697% | Diagnostic only; reject for promotion |

Profiler attribution:

| Phase | Captured GPU kernel time |
| --- | ---: |
| communication | 43.32% |
| TE GEMM | 22.38% |
| dispatch/permute | 7.01% |
| attention | 5.16% |
| router | 0.23% |

The top kernel was `ncclDevKernel_SendRecv` at 43.2% of captured GPU kernel
time. CUDA API time was dominated by synchronization:
`cudaEventSynchronize` at 51.8% and `cudaStreamSynchronize` at 25.7%.

Decision: Phase70 confirms that the remaining D/E32 gap is still exposed
EP4 alltoall/send-receive communication and synchronization. Dense Transformer
compute, router, and permute kernels are not the primary limit. Do not continue
MBS-only, FP8, allgather, EP2+ETP2, or generic overlap sweeps for this row
without a genuinely new dispatcher/runtime change.

## Phase71 D/E32 Current-Stack EP-Overlap Probe

Phase71 tested one remaining narrow communication-path transfer before closing
the current config-only D/E32 branch: apply Megatron-Core EP all-to-all overlap
to the exact Phase67 production stack. The row kept D/E32 EP4 alltoall,
MBS10/GBS160, precision-aware optimizer, CPU split lists, socket binding,
`NCCL_GRAPH_REGISTER=0`, TE op-fuser, BF16, top-1 routing, and dropless capacity
policy fixed. The only training-path change was:
`model.overlap_moe_expert_parallel_comm=true` and
`model.delay_wgrad_compute=true`.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1910334` | D/E32 Phase67 stack + EP overlap | `COMPLETED` | `00:14:13` | 4 | 4 |

Checker result:

| Row | Proposal MFU | Current D/E32 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E32 Phase67 stack + EP overlap | 26.61% | 26.28% | 74,401.7 | +1.267% | 87.340 GB | 3.206% | pass | Reject; over 84 GB memory gate and below 3% improvement gate |

Decision: keep Phase67 as the selected D/E32 production candidate. EP overlap
on the current stack is healthy from a routing/stability perspective, but it
does not provide enough throughput and it consumes too much reserved memory for
the production gate. This closes the obvious current-stack overlap transfer:
future D/E32 work should require a real dispatcher/runtime change or a memory
reduction that makes overlap fit without reducing throughput.

## Phase72 D/E32 Current-Stack NCCL-Stream Probe

Phase72 tested one more runtime-path ablation on the current D/E32 stack:
force the standard MoE all-to-all dispatcher to use its NCCL stream via the
study-local `PROOF_ENABLE_MOE_A2A_NCCL_STREAM=1` patch. The row cloned Phase67:
D/E32 EP4 alltoall, MBS10/GBS160, precision-aware optimizer, CPU split lists,
socket binding, `NCCL_GRAPH_REGISTER=0`, TE op-fuser, BF16, top-1 routing, and
dropless capacity policy. EP overlap remained disabled.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1910596` | D/E32 Phase67 stack + NCCL-stream dispatcher patch | `COMPLETED` | `00:09:16` | 4 | 4 |

Checker result:

| Row | Proposal MFU | Current D/E32 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E32 Phase67 stack + NCCL stream | 26.45% | 26.28% | 73,958.4 | +0.664% | 65.465 GB | 4.761% | pass | Reject; below 3% improvement gate |

Decision: keep Phase67 as the selected D/E32 production candidate. The NCCL
stream patch is memory-safe on the current stack, but it is essentially flat
and close to the CV gate. Together with Phase71, this rules out the two obvious
current-stack communication toggles. Further D/E32 improvement toward 30% likely
requires a deeper dispatcher/runtime change, not another environment or
config-only alltoall micro-sweep.

## Phase73 D/E32 Batched Dispatch Probe

Phase73 tested a deeper study-local dispatcher runtime ablation on the exact
Phase67 production shape. The row kept D/E32 EP4 alltoall, MBS10/GBS160,
precision-aware optimizer, CPU split lists, socket binding,
`NCCL_GRAPH_REGISTER=0`, TE op-fuser, BF16, top-1 routing, and dropless capacity
policy fixed. The only runtime-path change was the opt-in
`PROOF_ENABLE_MOE_A2A_BATCHED_DISPATCH=1` patch, which launches the hidden-state
and router-probability dispatch alltoalls before waiting on either handle.

This tested whether the remaining exposed communication wall was partly caused
by the standard path waiting after the hidden-state dispatch collective before
launching the probability dispatch collective. It does not change routing,
expert capacity, token dropping, padding, tokenizer, data, sequence length, or
probability precision.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1910810` | D/E32 Phase67 stack + batched dispatch alltoalls | `TIMEOUT` | `00:20:16` | 4 | 4 |

Checker result:

| Row | Proposal MFU | Current D/E32 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E32 Phase67 stack + batched dispatch | 19.19% | 26.28% | 53,658.2 | -26.967% | 67.998 GB | 3.209% | pass | Reject; timed out and much slower |

Decision: keep Phase67 as the selected D/E32 production candidate. Batched
forward dispatch collectives are not a useful route toward 30% MFU in the
current alltoall-v stack. The run emitted PyTorch accumulate-grad stream
mismatch warnings, consistent with the custom autograd path introducing less
favorable stream behavior. Because the row is far below the current lock, no
follow-up Nsys promotion profile is warranted. The remaining D/E32 path should
move to a genuinely different dispatcher/backend or a carefully proven metadata
sync reduction, not additional wrapper-level async scheduling around the same
variable-split alltoall collectives.

## Phase74 D/E32 Current-Shape HybridEP Probe

Phase74 tested a genuinely different dispatcher backend on the current D/E32
production shape: flex + HybridEP in the patched CUDA 12.6 environment. Earlier
HybridEP evidence used an older MBS8/recompute shape, so this row replayed the
actual Phase67 geometry instead: D/E32 EP4, MBS10/GBS160, precision-aware
optimizer, CPU split lists, TE op-fuser, BF16, top-1 routing, and dropless
capacity policy. EP overlap remained disabled.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1910888` | D/E32 Phase67 shape + flex/HybridEP | `COMPLETED` | `00:06:35` | 4 | 4 |

Checker result:

| Row | Proposal MFU | Current D/E32 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E32 Phase67 shape + flex/HybridEP | 18.08% | 26.28% | 50,561.7 | -31.181% | 68.434 GB | 7.128% | pass | Reject; much slower and over 5% CV gate |

Decision: keep Phase67 as the selected D/E32 production candidate. HybridEP is
not a useful D/E32 path in the current H100 stack, even when tested on the
current best MBS10/GBS160 shape. This closes the current dispatcher-backend
probe branch unless the cluster/runtime stack changes substantially. The next
D/E32 optimization should target a narrower alltoall metadata/synchronization
issue or shift to a different production-parallelism shape with bounded
evidence.

## Phase75 D/E32 Padded Equal Alltoall Probe

Phase75 tested whether the variable-size EP alltoall-v path itself was the
remaining D/E32 wall. The row cloned Phase67 exactly: D/E32 EP4 alltoall,
MBS10/GBS160, precision-aware optimizer, CPU split lists, socket binding,
`NCCL_GRAPH_REGISTER=0`, TE op-fuser, BF16, top-1 routing, and dropless
capacity policy. The only runtime-path change was the opt-in
`PROOF_ENABLE_MOE_A2A_PADDED_EQUAL_SPLITS=1` patch, which pads EP alltoall
communication chunks to equal sizes and immediately removes the padding after
the collective. It does not change routing, expert capacity, token dropping,
tokenizer/data, sequence length, or expert computation.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1910905` | D/E32 Phase67 stack + padded equal alltoall | `COMPLETED` | `00:12:36` | 4 | 4 |

Checker result:

| Row | Proposal MFU | Current D/E32 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E32 Phase67 stack + padded equal alltoall | 17.51% | 26.28% | 48,958.6 | -33.363% | 70.546 GB | 3.774% | pass | Reject; much slower than Phase67 |

The patch emitted padding diagnostics on all ranks. The equal-size path padded
to `max_chunk=20480`, producing roughly `176-181%` extra communicated rows
depending on rank and direction. This explains the slowdown despite stable
health metrics.

Decision: keep Phase67 as the selected D/E32 production candidate. Naive
equal-size padding is not a viable way to avoid alltoall-v overhead for this
dropless D/E32 shape. Future D/E32 work should not repeat equal-padding unless
it first computes a much tighter per-destination chunk bound or uses a backend
that supports packed variable-size dispatch without this padding explosion.

## Phase76 D/E32 Current-Shape DeepEP Replay

Phase76 retested flex/DeepEP on the current D/E32 production geometry rather
than the older Phase17 shape. The row kept the Phase67 scientific recipe and
memory-edge shape fixed: D/E32 EP4, MBS10/GBS160, BF16, top-1 routing,
dropless capacity policy, precision-aware optimizer, TE op-fuser, no EP
overlap, and no checkpoint/eval. The only intended systems change was
`model.moe_token_dispatcher_type=flex` with
`model.moe_flex_dispatcher_backend=deepep` in the CUDA 12.6 DeepEP environment.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1910915` | D/E32 Phase67 shape + flex/DeepEP | `TIMEOUT` | `00:20:22` | 4 | 4 |

Collector and checker result:

| Row | Proposal MFU | Current D/E32 lock MFU | tok/s/GPU | Improvement | Memory | CV | Probe status | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E32 Phase67 shape + flex/DeepEP | 14.16% | 26.28% | 39,599.8 | -46.101% | 69.546 GB | 28.271% | timeout | Reject; much slower and unstable |

The run reached the training loop and logged steps, but it did not complete the
bounded 160-iteration probe before the 20-minute limit. The matrix collector
counted 12 steps with median step time `2068.7 ms`, mean GPU utilization only
`24.63%`, and collector MFU `13.31%`. Step logs showed large early variance
after the training loop started, with 8-step windows ranging from `66.8` to
`116.9` TFLOP/s/GPU. This is far below the Phase67 lock and does not satisfy
the health gate (`CV <5%`) or the optimization gate (`>=3%` throughput gain).

Decision: keep Phase67 as the selected D/E32 production candidate. Current
shape DeepEP is not a useful path on this H100 stack. Future D/E32 work should
not repeat flex/DeepEP without a materially different DeepEP/NVSHMEM runtime or
a targeted preflight that proves the dispatcher can enter steady-state training
quickly and beat the alltoall lock.

## Phase77 D/E32 MBS12 Memory-Edge Replay

Phase77 tested whether the current D/E32 alltoall stack could still improve by
raising per-rank expert work one more step. The row kept the Phase67 scientific
recipe fixed: D/E32 EP4, BF16, top-1 routing, dropless capacity policy,
precision-aware optimizer, CPU split lists, socket CPU binding,
`NCCL_GRAPH_REGISTER=0`, TE op-fuser, no EP overlap, no checkpointing, and no
evaluation. The only shape change was MBS10/GBS160 to MBS12/GBS192.

| Job | Row | Slurm state | Elapsed | Logical GPUs | Allocated GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `1911795` | D/E32 Phase67 stack + MBS12/GBS192 | `COMPLETED` | about `00:11` | 4 | 4 |

Checker result:

| Row | Proposal MFU | Current D/E32 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E32 Phase67 stack + MBS12/GBS192 | 25.39% | 26.28% | 70,995.6 | -3.369% | 76.924 GB | 6.497% | pass | Reject; slower and less stable than Phase67 |

Decision: keep Phase67 as the selected D/E32 production candidate. MBS12 did
not OOM, but it regressed throughput and failed the step-time CV gate. This
falsifies the remaining simple MBS-only memory-edge path for D/E32 on the
current alltoall stack.

## Phase78 D/E32 Phase77 Windowed Nsight Profile

Phase78 profiled the rejected Phase77 shape to verify whether the bottleneck
changed at MBS12. The row used the same D/E32 EP4 alltoall MBS12/GBS192 shape
and captured Nsight Systems around steps `200-208`. Profiled throughput is
diagnostic only and is not used for promotion.

| Job | Row | Slurm state | Capture window | Nsight report |
| --- | --- | --- | --- | --- |
| `1911844` | D/E32 MBS12/GBS192 windowed Nsight | `COMPLETED` | steps `200-208` | `outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase78_d_e32_phase77_windowed_nsys/thesis_switch_moe/thesis_d/g4/phase78_d_e32_ep4_a2a_mbs12_gbs192_precision_aware_cpu_split_lists_socket_graph_register_te_op_fuser_windowed_nsys/nsys/profile.nsys-rep` |

Nsight phase summary:

| Phase | GPU kernel time |
| --- | ---: |
| TE GEMM | 39.90% |
| Communication | 17.56% |
| Torch elementwise | 13.30% |
| Normalization/activation | 8.25% |
| Attention | 7.47% |
| Dispatch/permute | 4.19% |
| Optimizer | 3.48% |
| Router | 0.32% |

Top kernel and API evidence:

- `ncclDevKernel_SendRecv` consumed `17.5%` of GPU kernel time across `15,360`
  calls.
- The top compute phase remains TE GEMM, but the main exposed non-compute wall
  is still EP4 alltoall/NCCL SendRecv.
- CUDA API time was dominated by synchronization:
  `cudaEventSynchronize=52.2%` and `cudaStreamSynchronize=33.4%`.
- Router and dispatch/permutation are not the primary wall in this profile.

Decision: do not continue MBS-only D/E32 tuning. The profile confirms the
remaining issue is still communication/synchronization, not router, token
permutation, or lack of expert GEMM work. Further D/E32 attempts need a
materially different communication/runtime idea; otherwise Phase67 should stay
locked for D/E32 while the next optimization loop moves to the highest-value
remaining row.

## D/E32 Attention-CUDA-Graph Candidate Review

After Phase78, the only remaining current-stack D/E32 idea not already tested
on the exact Phase67 lock was attention-only CUDA graph capture:
`model.cuda_graph_impl=transformer_engine`, `model.cuda_graph_scope=attn`, and
`model.cuda_graph_warmup_steps=5`, while keeping D/E32 EP4, MBS10/GBS160,
BF16, top-1 dropless routing, precision-aware optimizer, CPU split lists,
socket CPU binding, `NCCL_GRAPH_REGISTER=0`, and TE op-fuser fixed.

This candidate was reviewed before submission and rejected without spending a
new H100 job.

Reasoning:

- Phase70 already profiled the exact Phase67 lock and showed
  `communication=43.32%`, `ncclDevKernel_SendRecv=43.2%`, and only
  `attention=5.16%`.
- Phase60 tested D/E32 attention graph plus TE op-fuser on an older MBS8 stack
  and regressed badly: `16.41%` versus the then-lock `20.72%`.
- Earlier CUDA-graph sweeps also missed the 3% gate and were treated as
  diminishing returns.

Decision: keep D/E32 locked at Phase67 and stop current-stack D/E32
micro-ablations. Do not run D/E32 attention graph, additional MBS/GBS,
EP-overlap, NCCL-stream, dispatcher, padding, recompute, capacity, tokenizer,
top-k, sequence-length, or precision-only rows unless there is a materially
different runtime/backend or a concrete new communication/synchronization
mechanism.

## D/E32 Runtime-Mechanism Sweep

After rejecting the D/E32 attention-CUDA-graph candidate, I rechecked the local
Bridge runtime and current NVIDIA/Megatron guidance for a non-repeated
systems-only D/E32 path.

Local checkout:

- `flex` dispatch maps to DeepEP or HybridEP only.
- EP overlap is available only for EP MoE with `alltoall` or `flex`, compatible
  precision, and compatible recompute/shared-expert settings.
- The study-local patches already cover the tested alltoall variants: A2A sync
  profiling, NCCL stream forcing, batched dispatch, CPU split lists, and padded
  equal communication.

Documentation check:

- The documented MoE walls are memory, communication, and compute efficiency.
- The documented EP communication levers are EP alltoall overlap and `flex`
  dispatcher backends.
- For dropless MoE, partial CUDA graphs are the safer graph path; full CUDA
  graphs rely on static/drop-and-pad-style constraints or newer mechanisms that
  are not part of this fixed Stage 1 recipe.
- FP8 on Hopper is valid as a systems optimization, but should not be applied
  only to one hard row unless the study accepts a recipe-wide precision change.

Decision: no new D/E32 row is selected from this sweep. Keep Phase67 locked
until a materially different runtime/backend, recipe-wide FP8 decision, or new
communication/synchronization mechanism exists. The next optimization branch
should be chosen from the remaining value table rather than rerunning a D/E32
variant already falsified by Phase70/78 profiling.

## Next Target: D/E16 Phase57 Exact Nsight

The independent checkpoint after the D/E32/C/E32 stop decision selected D/E16
as the next single target, but only for profiler evidence first. D/E16 Phase57
is the current clean lock at `29.57%` MFU and `82,670.06 tok/s/GPU`, but the
freshest D/E16 Nsight profile is for the older Phase54/55 GBS320 shape. Under
the updated goal-loop protocol, the next D/E16 decision needs an exact Phase57
profile before another clean ablation is justified.

Prepared diagnostic stage:

`h100_k200_ad_phase81_d_e16_phase57_lock_windowed_nsys`

Variant:

`phase81_d_e16_ep2_a2a_mbs8_gbs384_precision_cuda_graph_attn_te_op_fuser_cpu_split_lists_overlap_cpu_socket_graph_register_windowed_nsys`

This row keeps the Phase57 stack fixed: D/E16, EP2 alltoall, MBS8/GBS384,
BF16, precision-aware optimizer, EP overlap plus delayed wgrad, attention CUDA
graph, TE op-fuser, CPU split lists, socket binding, `NCCL_GRAPH_REGISTER=0`,
top-1 dropless routing, and no data/tokenizer/capacity changes. It adds only
Nsight profiler instrumentation and should not be used for promotion
throughput.

Phase81 completed, but the profiler evidence was incomplete. Slurm job
`1912256` completed in `00:09:44` with exit `0:0`, and the row stayed memory
and drop safe (`65.236 GB`, no drops). Diagnostic throughput was
`80,912.8 tok/s/GPU` (`28.94%` MFU), below the clean Phase57 lock as expected
for profiler-perturbed throughput. CUDA API attribution was sync-heavy:
`cudaEventSynchronize=49.1%` and `cudaStreamSynchronize=21.8%`. However,
`cuda_gpu_kern_sum` exported empty because the generated Nsight SQLite file did
not contain CUDA kernel data.

The follow-up research checkpoint recommended one corrected profiler-only row:

`h100_k200_ad_phase82_d_e16_phase57_lock_node_graph_nsys`

It keeps the Phase57 runtime stack fixed and adds only:

```yaml
launch:
  nsys_extra_args:
    - "--cuda-graph-trace=node"
```

The capture window is shortened to steps `64-68` to account for the extra
node-level CUDA graph tracing overhead. This row is accepted only if the kernel
summary is non-empty and can attribute NCCL, TE GEMM, elementwise, and dispatch
time; it remains diagnostic-only and cannot promote throughput.

## Phase82 D/E16 Phase57 Node-Graph Nsight Profile

Phase82 reran the exact D/E16 Phase57 lock with `--cuda-graph-trace=node` so
Nsight could emit CUDA kernel attribution despite attention CUDA graph capture.
The production runtime stack stayed fixed: D/E16, EP2 alltoall, MBS8/GBS384,
BF16, precision-aware optimizer, EP overlap plus delayed wgrad, attention CUDA
graph, TE op-fuser, CPU split lists, socket binding, `NCCL_GRAPH_REGISTER=0`,
top-1 dropless routing, and no data/tokenizer/capacity changes.

| Job | Row | Slurm state | Capture window | Nsight report |
| --- | --- | --- | --- | --- |
| `1912762` | D/E16 Phase57 node-graph Nsight | `COMPLETED` | steps `64-68` | `outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase82_d_e16_phase57_lock_node_graph_nsys/thesis_switch_moe/thesis_d/g2/phase82_d_e16_ep2_a2a_mbs8_gbs384_precision_cuda_graph_attn_te_op_fuser_cpu_split_lists_overlap_cpu_socket_graph_register_node_graph_nsys/nsys/profile.nsys-rep` |

Checker result:

| Row | Diagnostic proposal MFU | Phase57 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D/E16 Phase57 node-graph Nsight | 28.55% | 29.57% | 79,823.8 | -3.443% | 64.880 GB | 33.148% | pass | Diagnostic only; do not promote profiler throughput |

Nsight phase summary:

| Phase | GPU kernel time |
| --- | ---: |
| TE GEMM | 31.70% |
| Communication | 31.51% |
| Torch elementwise | 10.21% |
| Normalization/activation | 7.68% |
| Dispatch/permute | 7.24% |
| Attention | 6.20% |
| Optimizer | 0.72% |
| Loss/vocab | 0.70% |
| Router | 0.31% |

Top kernel and API evidence:

- `ncclDevKernel_SendRecv` consumed `31.5%` of GPU kernel time across `23,040`
  calls.
- `ncclDevKernel_AllGather_RING_LL` consumed `4.3%` of GPU kernel time in the
  dispatch/permute bucket.
- The TE GEMM bucket was similarly large at `31.70%`, but spread across many
  `nvjet_*` kernels rather than one dominant large kernel.
- CUDA API time remained synchronization-heavy:
  `cudaEventSynchronize=50.1%` and `cudaStreamSynchronize=20.6%`.
- Router work stayed negligible at `0.31%`; no token dropping was observed.

Decision pending independent review: Phase82 satisfies the profiler evidence
requirement for the exact D/E16 lock, but rejects itself as a promotion run due
to profiler perturbation. The exact D/E16 lock is balanced between TE GEMM and
EP communication, with elementwise/normalization/dispatch secondary. The
remaining clean gap to 30% is small, so another D/E16 H100 job should require a
materially new systems hypothesis rather than another small current-stack
micro-ablation.

Decision after independent review: stop the D/E16 branch on the current stack.
Do not submit another D/E16 job unless a materially new communication/runtime
backend becomes available. Phase57 already includes the safe current levers:
alltoall, EP overlap plus delayed wgrad, grouped GEMM/fusions, attention CUDA
graph, precision-aware optimizer, CPU split lists, socket binding, and
`NCCL_GRAPH_REGISTER=0`. The remaining clean gap to 30% is below the strict
`>=3%` promotion gate, and repeated MBS/GBS, NCCL stream, max connections, ETP,
EP4, recompute, and row-specific precision changes are either already rejected
or outside the fixed Stage 1 scientific recipe.

## Phase83 B/E4 Phase4c Lock Windowed Nsight Profile

After stopping D/E32, C/E32, and D/E16 on current-stack evidence, the highest
remaining below-30% single row by Stage 1 savings was B/E4. Phase83 profiled the
exact B/E4 Phase4c clean lock, keeping B/E4, EP1 allgather, MBS48/GBS192,
BF16, top-1 dropless routing, and the same tokenizer/data/model recipe. It
added only Nsight instrumentation.

| Job | Row | Slurm state | Capture window | Nsight report |
| --- | --- | --- | --- | --- |
| `1912864` | B/E4 Phase4c lock windowed Nsight | `COMPLETED` | steps `28-32` | `outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase83_b_e4_phase4c_lock_windowed_nsys/thesis_switch_moe/thesis_b/g1/phase83_b_e4_ep1_ag_mbs48_gbs192_phase4c_lock_windowed_nsys/nsys/profile.nsys-rep` |

Checker result:

| Row | Diagnostic proposal MFU | B/E4 clean lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| B/E4 Phase4c lock windowed Nsight | 29.30% | 29.52% | 253,925.3 | -0.739% | 79.650 GB | 12.276% | pass | Diagnostic only; do not promote profiler throughput |

Nsight phase summary:

| Phase | GPU kernel time |
| --- | ---: |
| Torch elementwise | 39.53% |
| TE GEMM | 34.09% |
| Attention | 10.51% |
| Other | 7.52% |
| Loss/vocab | 3.10% |
| Normalization/activation | 2.35% |
| Dispatch/permute | 1.85% |
| Router | 0.54% |
| Optimizer | 0.51% |

Top kernel and API evidence:

- No communication wall appeared, as expected for single-GPU EP1 allgather.
- Top kernels were FlashAttention backward, several TE GEMMs, and PyTorch
  elementwise/copy/mul kernels.
- CUDA API time was dominated by `cudaMemcpyAsync=59.8%` and
  `cudaStreamSynchronize=30.3%`.
- Router and dispatch remained small (`0.54%` and `1.85%`).

Decision pending independent review: Phase83 provides the missing B/E4
bottleneck attribution. The row is local compute/elementwise dominated, not
communication-bound. Because the total Stage 1 savings to 30% is only about
`1.11` GPU-hours, do not spend exploratory B/E4 H100 time unless the next
research checkpoint identifies one safe, non-repeated systems knob with a clear
chance of crossing `>=263,491 tok/s/GPU`.

Decision after independent review: stop B/E4 current-stack optimization. Do not
submit another B/E4 job. The exact profile does not show a communication,
router, or dispatch wall; it is dominated by elementwise work plus TE GEMM.
Attention is only `10.51%`, and FP8 should not be row-local under the fixed
Stage 1 recipe. Since B/E4 can save only about `1.11` Stage 1 GPU-hours by
reaching 30%, further B/E4 micro-tuning is not worth the H100 spend.

Current loop conclusion: D/E32, C/E32, D/E16, and B/E4 current-stack branches
are stopped. B/E32 is effectively at target, while A/E4 and A/E32 each save
only about `0.57` GPU-hours if forced to 30%. Lock the current Stage 1 table and
move to budget/readiness documentation unless a materially new runtime/backend
or recipe-wide precision decision becomes available.

Continuation audit on 2026-06-25 repeated the D/E32 decision through an
independent research checkpoint. The returned decision was `stop_this_branch`:
no justified `<=20 min` D/E32 EP4 Slurm ablation remains under the current
stack. D/E32 therefore stays locked at Phase67 (`26.28%` MFU,
`73,470.85 tok/s/GPU`). The original `>=30%` target is not achieved, so this is
an impasse checkpoint rather than goal completion. Reopen D/E32 only with a
materially different backend/runtime stack, an approved recipe-wide precision
change, or a fresh profiler-backed communication mechanism that directly
targets the Phase70 `SendRecv` wall.

On the next continuation audit, the same condition repeated again: D/E32 stayed
below target and no justified current-stack ablation existed. The goal was
therefore marked blocked, not complete.

Resumed audit on 2026-06-26 checked the local runtime/backend reopen criteria
without spending GPU time. The base `bridge-train` env now imports `deep_ep`,
but `deep_ep.Buffer.is_sm90_compiled()` is `False`, so it is not a valid new
H100 DeepEP path. The SM90-capable `bridge-train-h100-deepep-cu126` env remains
the same runtime family already rejected by Phase76 on the current D/E32 shape.
No D/E32 Slurm run was selected from this resumed audit.

A second resumed audit reviewed the only plausible current-shape code-level
knob found during inspection: replay Phase67 with
`model.overlap_dispatch_backward_with_experts_wgrad=true`. An independent
checkpoint returned `stop_this_branch`. The flag family was already falsified by
Phase28 on D/E32 (`14.84%` MFU, `13.40%` CV), and Phase70 shows the remaining
Phase67 wall is exposed EP4 alltoall/`SendRecv`, not expert-wgrad scheduling.
No Phase84 row was added and no Slurm job was submitted.

A third resumed audit checked the current worktree and current NVIDIA/Megatron
guidance again before spending more H100 time. No new D/E32-safe current-stack
mechanism was found: the usable dispatcher/overlap families remain the already
tested alltoall, EP overlap/delayed-wgrad, flex DeepEP/HybridEP, scoped CUDA
graphs, and recipe-wide FP8. Shared-expert overlap would change the Switch-MoE
recipe, and `alltoall_seq` is still not exposed as a usable production training
dispatcher in this path. The D/E32 target remains unmet at `26.28%` MFU, but the
same blocker has repeated across three consecutive resumed audits. Independent
checkpoint `019f0107-499c-7d43-bd4c-49a73a9ce25c` returned
`stop_this_branch` and confirmed that no justified `<=20 min` current-stack
D/E32 EP4 ablation remains. No new Slurm job was submitted.

## Phase79 C/E32 Phase64 MBS11 Windowed Nsight Profile

Phase79 profiled the C/E32 Phase64 MBS11/GBS440 neighbor. The goal was not
promotion throughput, but bottleneck attribution before selecting a single next
C/E32 ablation. After review, this was identified as not being the final
Phase64 lock; the selected C/E32 row is MBS12/GBS480. Phase79 is therefore
kept as family-level evidence, and Phase80 profiles the exact lock.

| Job | Row | Slurm state | Capture window | Nsight report |
| --- | --- | --- | --- | --- |
| `1911929` | C/E32 Phase64 MBS11 windowed Nsight | `COMPLETED` | steps `64-72` | `outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase79_c_e32_phase64_lock_windowed_nsys/thesis_switch_moe/thesis_c/g2/phase79_c_e32_ep2_a2a_mbs11_gbs440_precision_overlap_cuda_graph_attn_te_op_fuser_cpu_socket_sync_point_windowed_nsys/nsys/profile.nsys-rep` |

Checker result:

| Row | Diagnostic proposal MFU | Phase64 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| C/E32 Phase64 MBS11 windowed Nsight | 26.37% | 27.15% | 124,562.2 | -2.876% | 65.601 GB | 32.768% | pass | Diagnostic only; profile exact MBS12 lock next |

Nsight phase summary:

| Phase | GPU kernel time |
| --- | ---: |
| Communication | 38.61% |
| TE GEMM | 30.29% |
| Torch elementwise | 10.25% |
| Dispatch/permute | 8.66% |
| Normalization/activation | 6.57% |
| Optimizer | 1.22% |
| Attention | 0.71% |
| Router | 0.43% |

Top kernel and API evidence:

- `ncclDevKernel_SendRecv` consumed `38.6%` of GPU kernel time across `30,720`
  calls.
- `ncclDevKernel_AllGather_RING_LL` consumed another `5.1%` across `5,151`
  calls.
- CUDA API time was dominated by synchronization:
  `cudaEventSynchronize=45.4%` and `cudaStreamSynchronize=26.5%`.
- The A2A sync probe showed rank skew: rank 0 total `100,674.905 ms`, rank 1
  total `141,976.009 ms`.
- Router work stayed negligible at `0.43%`.

Decision: C/E32 MBS11 is communication/synchronization bound under the current
standard alltoall dispatcher, but the next step is Phase80 exact-lock profiling
for MBS12/GBS480 before any dispatcher replacement. Promotion still requires a
clean non-profiled run, not profiler throughput.

## Phase80 C/E32 Phase64 MBS12 Lock Windowed Nsight Profile

Phase80 profiled the exact C/E32 production lock from Phase64: MBS12/GBS480,
EP2 alltoall overlap, BF16, top-1 dropless routing, precision-aware optimizer,
attention CUDA graph, and TE op-fuser. This run reconciles the Phase79 shape
mismatch. Profiled throughput remains diagnostic only.

| Job | Row | Slurm state | Capture window | Nsight report |
| --- | --- | --- | --- | --- |
| `1912042` | C/E32 Phase64 MBS12 lock windowed Nsight | `COMPLETED` | steps `64-72` | `outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase80_c_e32_phase64_mbs12_lock_windowed_nsys/thesis_switch_moe/thesis_c/g2/phase80_c_e32_ep2_a2a_mbs12_gbs480_precision_overlap_cuda_graph_attn_te_op_fuser_cpu_socket_sync_point_windowed_nsys/nsys/profile.nsys-rep` |

Checker result:

| Row | Diagnostic proposal MFU | Phase64 lock MFU | tok/s/GPU | Improvement | Memory | CV | Drop health | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| C/E32 Phase64 MBS12 lock windowed Nsight | 26.29% | 27.15% | 124,180.8 | -3.173% | 67.516 GB | 27.460% | pass | Diagnostic only; do not promote profiler throughput |

Profiler caveat:

- Nsight generated `profile.nsys-rep` and the derived summary files, but logged a
  non-fatal `TargetProfilingFailed` / CUDA graph timestamp import error.
- The summary is still useful for direction, but the next decision should be
  reviewed before spending another H100 job.

Nsight phase summary:

| Phase | GPU kernel time |
| --- | ---: |
| Torch elementwise | 39.68% |
| TE GEMM | 28.84% |
| Communication | 14.48% |
| Dispatch/permute | 6.60% |
| Normalization/activation | 5.71% |
| Router | 3.21% |
| Optimizer | 0.32% |
| Attention | 0.21% |

Top kernel and API evidence:

- `ncclDevKernel_SendRecv` consumed `14.5%` of GPU kernel time across `30,720`
  calls.
- The largest exported classifier bucket was `torch_elementwise`, mostly
  copy/add/reduce/mul-style kernels.
- CUDA API time was dominated by synchronization:
  `cudaEventSynchronize=50.0%` and `cudaStreamSynchronize=25.5%`.
- The A2A sync probe showed rank skew: rank 0 total `115,984.742 ms`, rank 1
  total `163,744.548 ms`.

Decision after independent review: stop the C/E32 branch and keep Phase64
MBS12/GBS480 locked. Do not submit C/E32 `flex/deepep`, and do not run a
no-attention-CUDA-graph replay unless the goal is specifically debugging
Nsight. Phase80 supersedes Phase79 because it profiles the exact production
shape, and that exact shape is not primarily `SendRecv`/alltoall dominated.
Reopen C/E32 only with a new, non-repeated hypothesis that directly targets the
Phase80 top buckets without changing the scientific recipe.

## Evidence Artifacts

Generated run outputs are intentionally ignored under `outputs/`, but these
paths contain the latest local evidence in the current workspace:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/locked_configs_near_term/locked_h100_local_core_configs.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/budget/h100_scaling_law_gpu_hour_budget.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase5b_e16_local_30pct_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase5c_e16_local_memory_edge_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase6_e32_local_memory_relief_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase7_e32_comm_30pct_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase39_e32_hybridep_cuda126_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase40_e16_te_op_fuser_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase41_e16_residual_30pct_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase42_e32_local_te_op_fuser_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase43_e32_local_memory_edge_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase44_d_e16_cuda_graph_te_op_fuser_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase45_d_e16_graph_opfuser_nsys_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase46_ab_e32_local_winner_light_nsys_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase47_d_e16_lock_nsys_replay_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase48_a_e32_cuda_graph_attn_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase49_d_e32_precision_stability_replay_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase50_d_e32_precision_plateau_confirm_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase51_d_e32_plateau_winner_light_nsys_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase52_a2a_cpu_split_lists_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase53_b_e32_memory_edge_refine_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase54_d_e16_current_stack_overlap_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase55_d_e16_overlap_winner_light_nsys_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase56_d_e16_socket_graph_register_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase57_d_e16_gbs384_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase58_e32_local_gbs_amortization_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase59_d_e32_split_lists_transfer_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase60_e32_a2a_te_op_fuser_transfer_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase61_d_e32_split_lists_winner_light_nsys_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase62_c_e32_mbs_edge_te_op_fuser_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase63_c_e32_phase62_winner_light_nsys_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase64_c_e32_precision_mbs_edge_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase65_d_e32_split_lists_op_fuser_mbs_edge_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase66_d_e32_phase65_winner_light_nsys_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase67_d_e32_mbs10_memory_edge_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase69_d_e32_mbs11_memory_edge_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase70_d_e32_phase67_winner_windowed_nsys_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase70_d_e32_phase67_winner_windowed_nsys/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase71_d_e32_current_stack_overlap_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase71_d_e32_current_stack_overlap_probe/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase72_d_e32_current_stack_nccl_stream_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase72_d_e32_current_stack_nccl_stream_probe/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase73_d_e32_batched_dispatch_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase73_d_e32_batched_dispatch_probe/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase74_d_e32_current_shape_hybridep_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase74_d_e32_current_shape_hybridep_probe/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase75_d_e32_padded_equal_a2a_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase75_d_e32_padded_equal_a2a_probe/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase76_d_e32_current_shape_deepep_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase76_d_e32_current_shape_deepep_probe/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase77_d_e32_mbs12_memory_edge_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase77_d_e32_mbs12_memory_edge/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase78_d_e32_phase77_windowed_nsys_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase78_d_e32_phase77_windowed_nsys/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase79_c_e32_phase64_lock_windowed_nsys_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase79_c_e32_phase64_lock_windowed_nsys/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase80_c_e32_phase64_mbs12_lock_windowed_nsys_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase80_c_e32_phase64_mbs12_lock_windowed_nsys/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase81_d_e16_phase57_lock_windowed_nsys_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase81_d_e16_phase57_lock_windowed_nsys/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase82_d_e16_phase57_lock_node_graph_nsys_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase82_d_e16_phase57_lock_node_graph_nsys/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase83_b_e4_phase4c_lock_windowed_nsys_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase83_b_e4_phase4c_lock_windowed_nsys/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase8_e32_memory_edge_recompute_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase35_e32_hybridep_unfused_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase36_e16_core_attn_recompute_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase10_comm_env_ablation_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase11_fp8_current_lock_viability_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase12_fp8_no_router_padding_anchor_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase13_bf16_cuda_graph_attn_current_lock_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase14_d_e16_ep4_layout_crossover_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase15_comm_cpu_affinity_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase16_d_e32_stability_replay_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase17_e32_deepep_dispatcher_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase18_e32_allgather_dispatcher_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase19_ep1_topk1_fastpath_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase20_nearmiss_memory_stability_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase21_c_e32_phase20_winner_nsys/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase22_c_e32_light_nsys/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase23_max_connections32_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase24_etp_layout_crossover_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase25_ep1_dispatcher_crossover_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase26_d_hard_locks_light_nsys/
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase27_d_e32_recompute_overlap_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase28_dispatch_wgrad_overlap_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase29_memory_relief_nearmiss_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase30_a2a_sync_attribution_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase31_a2a_sync_point_replay_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase32_a2a_nccl_stream_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase34_e32_hybridep_dispatcher_probe_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/deepep_preflight/h100_deepep_preflight.1898099.out
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/deepep_preflight/h100_hybridep_preflight.1898783.out
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/deepep_preflight/h100_hybridep_jit_preflight.1898799.err
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase4c_dense_e4_cleanup_check.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase9_current_winner_nsys/
```
