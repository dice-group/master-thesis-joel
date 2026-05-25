# A100 Core Model Remaining Bottlenecks Next Pass - 2026-05-25

Scope: focused follow-up after the first promoted thesis Switch/SwiGLU core
grid. This does not replace the promoted study-clean rows. It targets the
remaining MoE bottlenecks: memory headroom for larger EP1 microbatches, exposed
EP all-to-all, and profiler evidence for the systems-limited rows.

## Current Diagnosis

- Dense E1 rows are healthy at roughly 45-48% MFU for B/C/D.
- E4 MoE rows should stay EP1 whenever they fit; EP2/EP4 on one A100 node
  exposed NCCL heavily and reduced GEMM share.
- B/E16 and D/E4 are memory-ceiling EP1 rows. Their next useful work is to
  recover a larger dropless microbatch, not to shard experts first.
- B/E32, C/E16, C/E32, D/E16, and D/E32 are systems-limited on A100 40GB under
  clean dropless routing. Profile them enough to justify the caveat, but avoid
  broad EP tuning until dispatcher/topology work is available.

## Already Standardized

The matrix default already enables the core MoE performance path:

- BF16 with Transformer Engine
- TE fused cross entropy
- grouped GEMM
- router fusion
- permute fusion
- all-to-all token dispatcher
- top-k 1
- no expert input padding
- fused attention path via `NVTE_FUSED_ATTN=1`
- `CUDA_DEVICE_MAX_CONNECTIONS=8`

The main default still intentionally left off before this pass was distributed
optimizer/DDP overlap. The next pass tests it only on memory-ceiling rows so we
can see whether the memory saving is worth any overhead.

## New Stages

### `focused_memory_recovery_d_e4_b_e16`

Six 4xA100 rows:

- `D/E4 EP1 MBS3 GBS72`: distributed optimizer + DDP overlap
- `D/E4 EP1 MBS4 GBS64`: distributed optimizer + DDP overlap
- `D/E4 EP1 MBS4 GBS64`: distributed optimizer + DDP overlap + selective recompute
- `B/E16 EP1 MBS12 GBS384`: distributed optimizer + DDP overlap
- `B/E16 EP1 MBS16 GBS512`: distributed optimizer + DDP overlap
- `B/E16 EP1 MBS16 GBS512`: distributed optimizer + DDP overlap + selective recompute

Goal: recover larger clean dropless MBS while preserving EP1. Use
`BRIDGE_MOE_TOKEN_DROP_METRICS=1` to confirm that these remain clean.

### `focused_a_e32_batch_recovery`

Four 4xA100 rows:

- `A/E32 EP1 MBS28 GBS448`: distributed optimizer + DDP overlap
- `A/E32 EP1 MBS30 GBS480`: distributed optimizer + DDP overlap
- `A/E32 EP1 MBS32 GBS512`: distributed optimizer + DDP overlap
- `A/E32 EP1 MBS32 GBS512`: distributed optimizer + DDP overlap + selective recompute

Goal: push A/E32 above the 30% MFU gate with a clean dropless EP1 row.

### `focused_ep_comm_profiles`

Three 4xA100 PyTorch-profiler rows:

- `B/E32 EP2 MBS4 GBS256`
- `C/E16 EP2 MBS2 GBS128`
- `D/E4 EP2 MBS2 GBS64`

Goal: measure the EP communication wall on representative rows. These are
diagnostic rows; they should not displace EP1 unless they clearly improve both
MFU and profiler split.

## Promotion Rules

- Promote dropless rows first.
- Capacity-factor rows remain systems ablations until drop metrics and quality
  are acceptable on real multilingual data.
- Distributed optimizer rows are promoted only if they improve MFU or make a
  larger MBS stable without materially hurting step time.
- EP rows are promoted only if NCCL exposure drops enough to raise end-to-end
  MFU; otherwise they are recorded as systems-limited scaling-law points.

## Results

All focused rows completed on 2026-05-25.

### Memory Recovery

| scale | variant | result |
| --- | --- | --- |
| D/E4 | `d_e4_ep1_mbs3_distopt_gbs72` | 32.04% MFU, 99.95 TFLOP/s/GPU, 22.973/23.629 GB |
| D/E4 | `d_e4_ep1_mbs4_distopt_gbs64` | 35.43% MFU, 110.53 TFLOP/s/GPU, 25.996/26.328 GB |
| D/E4 | `d_e4_ep1_mbs4_selective_distopt_gbs64` | 34.78% MFU, 108.50 TFLOP/s/GPU, 26.823/27.154 GB |
| B/E16 | `b_e16_ep1_mbs12_distopt_gbs384` | 33.50% MFU, 104.51 TFLOP/s/GPU, 26.119/28.322 GB |
| B/E16 | `b_e16_ep1_mbs16_distopt_gbs512` | 34.51% MFU, 107.69 TFLOP/s/GPU, 31.330/34.584 GB |
| B/E16 | `b_e16_ep1_mbs16_selective_distopt_gbs512` | 33.64% MFU, 104.97 TFLOP/s/GPU, 32.511/35.851 GB |

Conclusion: distributed optimizer plus DDP overlap is the useful memory fix.
Selective recompute was not useful for these rows; it added overhead and used
slightly more reserved memory in the measured runs.

### A/E32 Recovery

| variant | result |
| --- | --- |
| `a_e32_ep1_mbs28_distopt_gbs448` | 30.36% MFU, 94.71 TFLOP/s/GPU, 26.770/33.240 GB |
| `a_e32_ep1_mbs30_distopt_gbs480` | 30.66% MFU, 95.66 TFLOP/s/GPU, 28.236/35.205 GB |
| `a_e32_ep1_mbs32_distopt_gbs512` | 30.59% MFU, 95.43 TFLOP/s/GPU, 29.708/37.168 GB |
| `a_e32_ep1_mbs32_selective_distopt_gbs512` | 29.73% MFU, 92.77 TFLOP/s/GPU, 30.764/38.284 GB |

Conclusion: A/E32 now has a clean dropless >30% MFU row. Promote MBS30 because
it is the fastest measured row with lower memory pressure than MBS32.

### EP Communication Profiles

| scale | variant | MFU | profiler split |
| --- | --- | ---: | --- |
| B/E32 | `b_e32_ep2_mbs4_overlap_profile` | 13.35% | GEMM 20.11%, attention 5.83%, elementwise 11.57%, NCCL 51.98%, router/permute 2.12%, copy/memory 4.62% |
| C/E16 | `c_e16_ep2_mbs2_overlap_profile` | 12.74% | GEMM 20.89%, attention 6.11%, elementwise 11.31%, NCCL 51.61%, router/permute 1.76%, copy/memory 4.64% |
| D/E4 | `d_e4_ep2_mbs2_overlap_profile` | 17.42% | GEMM 27.40%, attention 7.38%, elementwise 13.11%, NCCL 39.49%, router/permute 1.89%, copy/memory 5.62% |

Conclusion: EP2 remains communication-bound on these small expert-batch rows.
The main EP kernels are NCCL send/recv and all-gather. Keep EP1 whenever it
fits; treat B/E32, C/E16, C/E32, D/E16, and D/E32 as systems-limited on A100
40GB unless a better dispatcher/topology path is available.

### EP2 Last-Chance Dispatcher Pass

| scale | variant | result |
| --- | --- | --- |
| B/E32 | `b_e32_ep2_mbs4_alltoall_overlap_gbs256` | 17.78% MFU, 55.47 TFLOP/s/GPU, 26.953/30.604 GB |
| B/E32 | `b_e32_ep2_mbs4_flex_deepep_gbs256` | failed: DeepEP reports `NVSHMEM is disable during compilation` |
| C/E16 | `c_e16_ep2_mbs2_alltoall_overlap_gbs128` | 14.74% MFU, 45.99 TFLOP/s/GPU, 30.834/32.565 GB |
| C/E16 | `c_e16_ep2_mbs2_flex_deepep_gbs128` | failed: DeepEP reports `NVSHMEM is disable during compilation` |

Conclusion: the narrow EP2 last-chance pass did not change the promotion
decision. `alltoall + overlap + delay_wgrad` was slower than the best existing
EP2 baselines for B/E32 and C/E16, and Flex/DeepEP cannot be evaluated with the
current Noctua2 DeepEP build because NVSHMEM support is disabled.

### Inefficient EP2 Recovery Pass

The next focused pass kept `TP=1`, `PP=1`, `ETP=1`, added distributed optimizer
plus DP overlap, kept router dtype at FP32, and swept larger microbatches plus
`CUDA_DEVICE_MAX_CONNECTIONS=1/2/8` for the most actionable EP2 rows.

| scale | variant | result |
| --- | --- | --- |
| C/E16 | `c_e16_ep2_mbs4_cm1_distopt_gbs256` | failed: stalled before training |
| C/E16 | `c_e16_ep2_mbs4_cm2_distopt_gbs256` | 26.05% MFU, 81.26 TFLOP/s/GPU, 176771.97 tok/s, 26.836/30.621 GB |
| C/E16 | `c_e16_ep2_mbs4_cm8_distopt_gbs256` | 24.42% MFU, 76.20 TFLOP/s/GPU, 164896.37 tok/s, 26.828/30.753 GB |
| C/E16 | `c_e16_ep2_mbs6_cm2_distopt_gbs384` | failed: stalled before training |
| C/E16 | `c_e16_ep2_mbs8_cm2_distopt_gbs512` | failed: NCCL error |
| B/E32 | `b_e32_ep2_mbs6_cm1_distopt_gbs384` | 20.27% MFU, 63.24 TFLOP/s/GPU, 293247.82 tok/s, 22.448/27.575 GB |
| B/E32 | `b_e32_ep2_mbs6_cm2_distopt_gbs384` | failed: stalled before training |
| B/E32 | `b_e32_ep2_mbs6_cm8_distopt_gbs384` | 22.73% MFU, 70.90 TFLOP/s/GPU, 294709.39 tok/s, 22.449/27.313 GB |
| B/E32 | `b_e32_ep2_mbs8_cm2_distopt_gbs512` | 24.01% MFU, 74.91 TFLOP/s/GPU, 348265.77 tok/s, 25.235/31.912 GB |
| B/E32 | `b_e32_ep2_mbs10_cm8_distopt_gbs640` | 25.29% MFU, 78.91 TFLOP/s/GPU, 364544.57 tok/s, 28.262/35.257 GB |
| B/E32 | `b_e32_ep2_mbs10_cm2_distopt_gbs640` | failed: 0% GPU utilization and 5 MB VRAM on all GPUs before cancellation |
| B/E32 | `b_e32_ep2_mbs12_cm8_distopt_gbs768` | failed: 0% GPU utilization and 5 MB VRAM on all GPUs before cancellation |

Conclusion: B/E32 and C/E16 improve materially with larger local batches and
the right connection setting, but still do not reach the 30% MFU floor. Promote
`C/E16 MBS4 CM2` and `B/E32 MBS10 CM8` as the best current A100 rows, with a
systems-limited caveat.

PyTorch profiler rows for the recovered EP2 winners stalled before training
with 0% GPU utilization. Use Nsight Systems for any further attribution, or
profile a simpler non-distopt EP2 variant if PyTorch profiler is required.

### Winner Nsight Validation

Nsight Systems traces were captured for the three newly frozen EP1 winners.
Noctua2's Nsight Systems build does not accept `nccl` as a trace category, so
the rerun uses `cuda,nvtx,osrt,cudnn`; NCCL kernels still appear in the CUDA
kernel summary. Trace artifacts are stored under each row's `nsys/profile.nsys-rep`,
with exported CSV summaries in:

```text
outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/analysis/nsys_winner_stats/
```

| scale | profile row | profiled MFU | steady-state note | CUDA kernel split |
| --- | --- | ---: | --- | --- |
| D/E4 | `d_e4_ep1_mbs4_distopt_nsys_gbs64` | 31.82% | live non-export steps around 111-116 TFLOP/s/GPU | GEMM 41.9%, copy/misc 15.7%, NCCL 10.9%, elementwise 10.6%, attention 10.4%, norm 3.0% |
| B/E16 | `b_e16_ep1_mbs16_distopt_nsys_gbs512` | 32.17% | live non-export steps around 108-110 TFLOP/s/GPU | GEMM 40.6%, copy/misc 17.9%, elementwise 12.6%, attention 11.9%, NCCL 4.3%, norm 1.9% |
| A/E32 | `a_e32_ep1_mbs30_distopt_nsys_gbs480` | 28.02% | live non-export steps around 92-96 TFLOP/s/GPU | GEMM 35.3%, copy/misc 15.4%, elementwise 14.5%, attention 10.3%, NCCL 8.6%, norm 1.7% |

The profiled MFU rows include trace/export overhead and are attribution
evidence only. The clean non-profiler rows remain the source of truth for
promotion.

### EP1 Microbatch Expansion Follow-Up

After the Nsight pass, the remaining useful lever was to push EP1 microbatch
size until memory failed. This was run as a clean non-profiler pass with the
same distributed optimizer and DP-overlap policy.

| scale | variant | result |
| --- | --- | --- |
| D/E4 | `d_e4_ep1_mbs5_distopt_gbs80` | 37.63% MFU, 117.40 TFLOP/s/GPU, 29.259/31.269 GB |
| D/E4 | `d_e4_ep1_mbs6_distopt_gbs96` | 38.84% MFU, 121.18 TFLOP/s/GPU, 32.239/33.989 GB |
| D/E4 | `d_e4_ep1_mbs7_distopt_gbs112` | 39.33% MFU, 122.71 TFLOP/s/GPU, 35.469/37.533 GB |
| D/E4 | `d_e4_ep1_mbs8_distopt_gbs128` | failed OOM in logits/output path after trying to allocate 1.95 GiB |
| B/E16 | `b_e16_ep1_mbs18_distopt_gbs576` | 35.18% MFU, 109.77 TFLOP/s/GPU, 33.906/37.793 GB |
| B/E16 | `b_e16_ep1_mbs19_distopt_gbs608` | failed at memory ceiling, surfaced as NCCL CUDA calloc async failure |
| B/E16 | `b_e16_ep1_mbs20_distopt_gbs640` | failed at memory ceiling, surfaced as NCCL unhandled CUDA error |
| A/E32 | `a_e32_ep1_mbs33_distopt_gbs528` | 30.61% MFU, 95.51 TFLOP/s/GPU, 30.430/38.290 GB |
| A/E32 | `a_e32_ep1_mbs34_distopt_gbs544` | failed OOM in logits/output path |

Conclusion: the best A100 clean rows are now D/E4 MBS7 at 39.33% MFU, B/E16
MBS18 at 35.18% MFU, and A/E32 MBS30 at 30.66% MFU. D/E4 MBS8 and B/E16
MBS19+ are beyond the practical 40GB memory edge under the current logits/CE
path.

### Attention CUDA Graph Follow-Up

Attention-only CUDA graph capture was tested after the MBS expansion pass.

| scale | variant | result |
| --- | --- | --- |
| D/E4 | `d_e4_ep1_mbs4_distopt_attn_cuda_graph_gbs64` | 37.12% MFU, 115.80 TFLOP/s/GPU, 25.996/26.328 GB |
| B/E16 | `b_e16_ep1_mbs16_distopt_attn_cuda_graph_gbs512` | 34.55% MFU, 107.79 TFLOP/s/GPU, 31.330/34.584 GB |
| A/E32 | `a_e32_ep1_mbs30_distopt_attn_cuda_graph_gbs480` | 30.26% MFU, 94.41 TFLOP/s/GPU, 28.236/35.205 GB |

Conclusion: attention-only CUDA graph is not promoted. It improved D/E4 MBS4
against the older MBS4 clean row, but did not beat D/E4 MBS7. It was neutral or
slower for B/E16 and A/E32. Keep MBS expansion as the current optimization
path, not CUDA graph capture.
