# H100 Stage 1 Current Lock Readiness

Date: 2026-06-25

This note summarizes the current H100 Stage 1 state after the bounded
optimization loop. The scientific recipe stayed fixed: A-D ladders,
`E={1,4,16,32}`, K200 64k tokenizer/data path, sequence length 2048,
Switch-style top-1 near-dropless MoE, and no token dropping/capacity padding for
throughput wins.

## Current Decision

Lock the current Stage 1 table for compute planning and readiness review. Do
not spend more H100 time on the current alltoall/current-stack optimization
branches unless a materially new runtime/backend or recipe-wide precision
decision becomes available.

Continuation audit on 2026-06-25 rechecked D/E32 against the active `>=30%`
goal with an independent research checkpoint. The checkpoint returned
`stop_this_branch`: no justified bounded D/E32 EP4 Slurm ablation remains under
the current stack. The goal is therefore not complete, but the current D/E32
branch should not consume more H100 time without new backend/runtime evidence.
After the same blocker repeated across the required goal continuations, the
active D/E32 optimization goal was marked blocked rather than complete.

Resumed audit on 2026-06-26 checked whether the local runtime now satisfies a
reopen criterion. It does not: the base `bridge-train` env imports `deep_ep`
but is not SM90-compiled, while the SM90-capable H100 DeepEP env is the same
runtime family already rejected by Phase76 on the current D/E32 shape.
The next resumed audit reviewed a possible current-shape
`overlap_dispatch_backward_with_experts_wgrad=true` replay. An independent
checkpoint returned `stop_this_branch`: Phase28 already falsified that flag
family on D/E32, and Phase70 shows the dominant wall is exposed EP4
alltoall/SendRecv rather than expert wgrad scheduling.
The third resumed audit again found no new D/E32-safe current-stack mechanism:
the local checkout still exposes only the already-tested dispatcher/overlap
families, current NVIDIA/Megatron guidance still maps the row to those same
families, and FP8 remains a recipe-wide decision rather than a row-local fix.
Independent checkpoint `019f0107-499c-7d43-bd4c-49a73a9ce25c` returned
`stop_this_branch` and confirmed the resumed blocked-audit threshold is
satisfied.

Rationale:

- Clean non-profiled rows now estimate Stage 1 at `2879.852` logical H100
  GPU-hours, down from the earlier `4239.9` H100-hour estimate.
- The remaining below-30% rows have profiler evidence showing either
  communication/synchronization walls or local elementwise/compute overhead that
  the current config-only knobs did not improve.
- Nsight/profiler rows remain diagnostic only; promotion throughput comes from
  clean non-profiled rows.

## Locked Throughput Table

These are the current measured winners used by the budget artifact
`outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/budget/h100_scaling_law_gpu_hour_budget.md`.

| Ladder | E | GPUs | tok/s/GPU | Proposal MFU | Max reserved | CV | Locked variant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A | 1 | 1 | 676,369.73 | 38.06% | 59.844 GB | 0.113% | `phase4c_a_dense_g1_mbs64_gbs256_clean` |
| A | 4 | 1 | 515,422.73 | 29.00% | 81.290 GB | 0.661% | `phase4c_a_e4_ep1_ag_mbs80_gbs160_clean` |
| A | 16 | 1 | 534,524.14 | 30.08% | 58.049 GB | 1.827% | `phase40_a_e16_ep1_ag_mbs64_gbs256_te_op_fuser` |
| A | 32 | 1 | 515,321.41 | 29.00% | 75.256 GB | 2.628% | `phase58_a_e32_ep1_ag_mbs80_gbs640_cuda_graph_attn_te_op_fuser` |
| B | 1 | 1 | 343,480.08 | 39.64% | 47.089 GB | 0.216% | `phase4c_b_dense_g1_mbs32_gbs256_clean` |
| B | 4 | 1 | 255,816.80 | 29.52% | 79.650 GB | 0.511% | `phase4c_b_e4_ep1_ag_mbs48_gbs192_clean` |
| B | 16 | 1 | 281,149.72 | 32.45% | 61.744 GB | 0.832% | `phase40_b_e16_ep1_ag_mbs40_gbs160_te_op_fuser` |
| B | 32 | 1 | 259,892.44 | 29.99% | 76.240 GB | 3.600% | `phase58_b_e32_ep1_ag_mbs41_gbs328_precision_cuda_graph_attn_te_op_fuser` |
| C | 1 | 1 | 191,325.04 | 40.51% | 37.111 GB | 0.282% | `phase4_c_dense_g1_mbs16_clean` |
| C | 4 | 1 | 143,896.61 | 30.47% | 74.763 GB | 0.546% | `phase4c_c_e4_ep1_ag_mbs28_gbs168_clean` |
| C | 16 | 1 | 156,931.45 | 33.23% | 73.157 GB | 1.700% | `phase41_c_e16_ep1_ag_mbs22_gbs176_precision_cuda_graph_attn_te_op_fuser` |
| C | 32 | 2 | 128,250.49 | 27.15% | 67.644 GB | 2.131% | `phase64_c_e32_ep2_a2a_mbs12_gbs480_precision_overlap_cuda_graph_attn_te_op_fuser_cpu_socket_sync_point` |
| D | 1 | 1 | 116,726.33 | 41.75% | 57.888 GB | 0.347% | `phase0_d_dense_g1_mbs16_clean` |
| D | 4 | 1 | 87,289.68 | 31.22% | 78.127 GB | 0.465% | `phase4_d_e4_ep1_ag_mbs16_clean` |
| D | 16 | 2 | 82,670.06 | 29.57% | 66.647 GB | 1.557% | `phase57_d_e16_ep2_a2a_mbs8_gbs384_precision_cuda_graph_attn_te_op_fuser_cpu_split_lists_overlap_cpu_socket_graph_register` |
| D | 32 | 4 | 73,470.85 | 26.28% | 65.471 GB | 3.971% | `phase67_d_e32_ep4_a2a_mbs10_gbs160_precision_aware_cpu_split_lists_socket_graph_register_te_op_fuser` |

## Profiler Bottleneck Evidence

| Row | Exact/fresh profiler | Main Nsight bottleneck | Decision |
| --- | --- | --- | --- |
| D/E32 Phase67 lock | Phase70 exact lock profile | Communication `43.32%`; top kernel `ncclDevKernel_SendRecv`; CUDA API sync-heavy | Current stack remains below 30%; stop unless backend/runtime changes |
| D/E32 Phase77 MBS12 replay | Phase78 profile | TE GEMM `39.90%`, communication `17.56%`, elementwise `13.30%`; slower and unstable | Reject MBS12 and stop MBS-only D/E32 branch |
| C/E32 Phase64 lock | Phase80 exact lock profile | Elementwise `39.68%`, TE GEMM `28.84%`, communication `14.48%`; sync-heavy API | Keep Phase64; no further current-stack C/E32 jobs |
| D/E16 Phase57 lock | Phase82 corrected node-graph profile | TE GEMM `31.70%`, communication `31.51%`, elementwise `10.21%`; top kernel `ncclDevKernel_SendRecv` | Keep Phase57; no further current-stack D/E16 jobs |
| B/E4 Phase4c lock | Phase83 exact lock profile | Elementwise `39.53%`, TE GEMM `34.09%`, attention `10.51%`; no communication wall | Keep Phase4c; savings to 30% too small |

## Budget Snapshot

| Group | Estimated logical H100-hours |
| --- | ---: |
| Ladder A | 64.264 |
| Ladder B | 252.888 |
| Ladder C | 936.736 |
| Ladder D | 1625.964 |
| E=1 | 555.348 |
| E=4 | 741.160 |
| E=16 | 736.516 |
| E=32 | 846.828 |
| Total Stage 1 | 2879.852 |

The compute plan should still reserve overhead above this raw logical estimate
for checkpointing, validation/readouts, queue/runtime failures, restarts, and
final K-specific smoke checks.

## Reopen Criteria

Reopen H100 optimization only when at least one of these is true:

- A new dispatcher/runtime backend is available and preflight proves it can beat
  the current alltoall/flex attempts on the same geometry.
- A recipe-wide FP8 or precision policy is approved and can be validated across
  the grid, not only on hard rows.
- A profiler-backed hypothesis targets the exact dominant bucket for the row
  being reopened and has not already been falsified.
- The production recipe changes intentionally, such as a new global batch policy
  or a different parallelism strategy, and the change is approved as
  scientifically non-confounding.

Do not reopen for repeated MBS-only sweeps, NCCL protocol-only sweeps, row-local
FP8, token dropping, capacity padding, tokenizer/data changes, sequence-length
changes, or top-k changes.

## Mandatory Next-Run Rule

For any future training optimization run:

1. Write the candidate and current evidence into
   `tmp/h100_moe_current_run_handoff.md`.
2. Have an independent research subagent review the handoff and relevant
   NVIDIA/Megatron documentation.
3. Run a clean non-profiled job only if the candidate is justified.
4. Run or cite an exact Nsight/profile pass before deciding the next ablation.
5. Document the bottleneck and decision in the summary docs before submitting
   another run.
