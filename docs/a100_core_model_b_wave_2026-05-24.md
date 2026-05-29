# A100 Core Model B Wave - 2026-05-24

Scope: short dataset-independent B-ladder throughput/profiler probe for the
thesis `thesis_switch_swiglu` core grid. The run used the 64k tokenized
fixture only to isolate model throughput.

Output root:

```text
outputs/pipeline_runs/noctua2_a100_thesis_b_wave_20260524
```

## Submitted Rows

Stage:

```text
first_wave_b_e1_e4_clean_profile
```

All rows used one 4xA100 node, `seq_length=2048`, `vocab_size=64000`, BF16,
Transformer Engine, TE fused cross entropy, grouped GEMM, router/permute
fusion, dropless MoE routing, and `CUDA_DEVICE_MAX_CONNECTIONS=8`.

## Clean Throughput

Use these rows for MFU decisions. Profiler rows are attribution only.

| row | TP/PP/CP/EP/ETP | DP/EDP | MBS | GBS | median tok/s | TFLOP/s/GPU | A100 MFU | median step | max alloc/reserved |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B/E1 dense clean | 1/1/1/1/1 | 4/4 | 16 | 256 | 584,555.69 | 140.44 | 45.01% | 896.90 ms | 21.853/24.568 GB |
| B/E4 EP1 clean | 1/1/1/1/1 | 4/4 | 16 | 256 | 460,083.37 | 110.46 | 35.40% | 1139.55 ms | 27.822/29.247 GB |
| B/E4 EP2 clean | 1/1/1/2/1 | 4/2 | 16 | 256 | n/a | n/a | n/a | n/a | OOM |

## Profiler Rows

| row | profiler window | median tok/s | TFLOP/s/GPU | A100 MFU | trace dir |
| --- | --- | ---: | ---: | ---: | --- |
| B/E1 dense profile | steps 8-12, ranks 0-3 | 583,904.67 | 132.46 | 42.46% | `outputs/pipeline_runs/noctua2_a100_thesis_b_wave_20260524/first_wave_b_e1_e4_clean_profile/thesis_switch_swiglu/thesis_b_e1/g4/dense_profile_mbs16/torch_profile/` |
| B/E4 EP1 profile | steps 8-12, ranks 0-3 | 457,493.89 | 103.45 | 33.16% | `outputs/pipeline_runs/noctua2_a100_thesis_b_wave_20260524/first_wave_b_e1_e4_clean_profile/thesis_switch_swiglu/thesis_b_e4/g4/moe_ep1_profile_mbs16/torch_profile/` |

Profiler bucket CSVs:

```text
outputs/pipeline_runs/noctua2_a100_thesis_b_wave_20260524/analysis/b_wave_torch_profile_kernel_buckets.csv
outputs/pipeline_runs/noctua2_a100_thesis_b_wave_20260524/analysis/b_wave_torch_profile_top_kernels.csv
```

## Bottleneck Attribution

All-rank GPU kernel-time buckets:

| profile | GEMM | attention | elementwise/misc | NCCL | router/permute | CE loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense MBS16 | 49.01% | 16.18% | 19.94% | 0.98% | 0.10% | 2.79% |
| MoE EP1 MBS16 | 39.80% | 12.57% | 24.43% | 1.51% | 4.40% | 2.20% |

Rank-level NCCL stays low in both profiles:

| profile | rank 0 | rank 1 | rank 2 | rank 3 |
| --- | ---: | ---: | ---: | ---: |
| Dense NCCL % | 0.65% | 1.26% | 1.06% | 0.95% |
| MoE EP1 NCCL % | 1.65% | 2.03% | 0.99% | 1.35% |

## Decisions

1. B/E1 dense is above the strong target: promote
   `MBS=16, GBS=256, TP=PP=CP=EP=1, DP=4` as the provisional B/E1 A100
   layout, pending longer confirmation.
2. B/E4 EP1 is above target and should be the provisional B/E4 layout:
   `MBS=16, GBS=256, TP=PP=CP=EP=1, DP=4`.
3. B/E4 EP2 at MBS16 OOMed. Since A/E4 EP2/EP4 were NCCL-led and B/E4 EP1 is
   already >30% MFU, do not spend optimization time on E4 EP2 unless EP1 fails
   for C/D memory.
4. For C/D E4, test EP1 first with smaller MBS. Expert-parallel variants are
   more relevant for E16/E32 where stored expert memory may require sharding.
