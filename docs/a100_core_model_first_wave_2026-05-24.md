# A100 Core Model First Wave - 2026-05-24

Scope: short dataset-independent throughput/profiler probe for the thesis
`thesis_switch_swiglu` core grid. The run used the 64k tokenized fixture only
to isolate model throughput.

Output root:

```text
outputs/pipeline_runs/noctua2_a100_thesis_first_wave_20260524
```

## Submitted Rows

Stage:

```text
first_wave_a_e1_e4_clean_profile
```

All rows used one 4xA100 node, `seq_length=2048`, `vocab_size=64000`, BF16,
Transformer Engine, TE fused cross entropy, grouped GEMM, router/permute
fusion, dropless MoE routing, and `CUDA_DEVICE_MAX_CONNECTIONS=8`.

Two live config fixes were required before throughput rows could run:

- `E=1` now leaves `moe_ffn_hidden_size=None`, making it a true dense model.
- EP1 rows now override `model.overlap_moe_expert_parallel_comm=false` and
  `model.delay_wgrad_compute=false`, because Megatron only allows those
  together when `expert_model_parallel_size > 1`.

## Clean Throughput

Use these rows for MFU decisions. Profiler rows are attribution only.

| row | TP/PP/CP/EP/ETP | DP/EDP | MBS | GBS | median tok/s | TFLOP/s/GPU | A100 MFU | median step | max alloc/reserved |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A/E1 dense clean | 1/1/1/1/1 | 4/4 | 16 | 128 | 1,153,548.95 | 118.33 | 37.93% | 227.25 ms | 12.250/15.739 GB |
| A/E4 EP1 clean | 1/1/1/1/1 | 4/4 | 8 | 128 | 724,054.69 | 74.54 | 23.89% | 362.05 ms | 8.624/9.607 GB |
| A/E4 EP1 clean nextpass | 1/1/1/1/1 | 4/4 | 12 | 192 | 849,278.62 | 87.35 | 28.00% | 463.00 ms | 11.497/13.543 GB |
| A/E4 EP1 clean nextpass | 1/1/1/1/1 | 4/4 | 16 | 256 | 916,747.68 | 94.20 | 30.19% | 571.90 ms | 14.396/17.494 GB |
| A/E4 EP2 clean | 1/1/1/2/1 | 4/2 | 8 | 128 | 593,220.19 | 61.06 | 19.57% | 441.90 ms | 7.831/9.446 GB |
| A/E4 EP4 clean | 1/1/1/4/1 | 4/1 | 8 | 128 | 552,988.08 | 56.41 | 18.08% | 474.05 ms | 6.082/7.730 GB |

## Profiler Rows

| row | profiler window | median tok/s | TFLOP/s/GPU | A100 MFU | trace dir |
| --- | --- | ---: | ---: | ---: | --- |
| A/E1 dense profile | steps 8-12, ranks 0-3 | 1,137,777.78 | 108.33 | 34.72% | `outputs/pipeline_runs/noctua2_a100_thesis_first_wave_20260524/first_wave_a_e1_e4_clean_profile/thesis_switch_swiglu/thesis_a_e1/g4/dense_profile_mbs16/torch_profile/` |
| A/E4 EP1 MBS16 profile | steps 8-12, ranks 0-3 | 904,568.67 | 85.95 | 27.55% | `outputs/pipeline_runs/noctua2_a100_thesis_first_wave_20260524/a_e4_ep1_batch_nextpass/thesis_switch_swiglu/thesis_a_e4/g4/ep1_profile_mbs16_gbs256/torch_profile/` |
| A/E4 EP2 profile | steps 8-12, ranks 0-3 | 562,178.85 | 52.44 | 16.81% | `outputs/pipeline_runs/noctua2_a100_thesis_first_wave_20260524/first_wave_a_e1_e4_clean_profile/thesis_switch_swiglu/thesis_a_e4/g4/moe_ep2_profile_mbs8/torch_profile/` |
| A/E4 EP4 profile | steps 8-12, ranks 0-3 | 536,410.89 | 50.40 | 16.15% | `outputs/pipeline_runs/noctua2_a100_thesis_first_wave_20260524/first_wave_a_e1_e4_clean_profile/thesis_switch_swiglu/thesis_a_e4/g4/moe_ep4_profile_mbs8/torch_profile/` |

Profiler bucket CSVs:

```text
outputs/pipeline_runs/noctua2_a100_thesis_first_wave_20260524/analysis/first_wave_torch_profile_kernel_buckets.csv
outputs/pipeline_runs/noctua2_a100_thesis_first_wave_20260524/analysis/first_wave_torch_profile_top_kernels.csv
```

## Bottleneck Attribution

All-rank GPU kernel-time buckets:

| profile | GEMM | attention | elementwise/misc | NCCL | router/permute | CE loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense MBS16 | 43.52% | 17.55% | 22.87% | 2.47% | 0.15% | 5.56% |
| MoE EP1 MBS16 | 37.66% | 13.69% | 29.70% | 2.49% | 4.82% | 4.37% |
| MoE EP2 MBS8 | 23.81% | 9.13% | 19.43% | 35.83% | 3.35% | 2.75% |
| MoE EP4 MBS8 | 19.81% | 7.84% | 16.48% | 46.60% | 2.18% | 2.32% |

Top kernels:

- Dense is GEMM-led: the top kernels are BF16 GEMMs, cuDNN SDPA backward,
  cross entropy, and elementwise kernels. NCCL is negligible at 2.47%.
- EP1 MBS16 moves A/E4 back toward a healthy compute profile: GEMM is 37.66%
  of profiled GPU time and NCCL is only 2.49%. The remaining bottleneck is
  small-kernel elementwise/router overhead, not communication.
- EP2 and EP4 are NCCL-led. `ncclDevKernel_SendRecv` is the largest kernel
  bucket in both MoE profiles, followed by BF16 GEMM and NCCL all-gather.
- EP4 increases NCCL exposure from 35.83% to 46.60% of profiled GPU time while
  lowering clean MFU from 19.57% to 18.08%.

Rank-level NCCL imbalance:

| profile | rank 0 | rank 1 | rank 2 | rank 3 |
| --- | ---: | ---: | ---: | ---: |
| MoE EP2 NCCL % | 21.34% | 50.09% | 40.64% | 22.51% |
| MoE EP4 NCCL % | 49.18% | 59.46% | 24.59% | 52.14% |

## Decisions

1. A/E1 dense is already above the 35% strong target at this small probe:
   promote `MBS=16, GBS=128, TP=PP=CP=EP=1, DP=4` as the provisional A/E1
   A100 layout, pending a longer clean confirmation.
2. A/E4 should use EP1 with `MBS=16, GBS=256` as the provisional A100 layout.
   It reaches the 30% MFU target and avoids the NCCL wall.
3. The A/E4 bottleneck is not memory capacity. The best MoE row uses under
   10 GB reserved; the problem is small expert GEMMs plus dispatcher/NCCL
   overhead.
4. For any further A/E4 tuning, try `MBS=20` or `MBS=24` only if we want to
   explore remaining 40GB headroom. The current `MBS=16` row reserves
   17.494 GB, so memory still has room, but the next likely bottleneck is
   elementwise/router overhead rather than capacity.
5. For B-D, keep the planned E4/E16/E32 sweeps because larger hidden sizes may
   improve GEMM share and may need EP for stored-parameter memory. The A-ladder
   result should not be generalized upward without checking.
