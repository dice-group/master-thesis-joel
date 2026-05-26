# A40 TE-MLA Scale/MTP/GLM Run Status - 2026-05-24

## Purpose

This batch starts the post-MLA-fix experiments:

- scale Kimi/DeepSeek TE-MLA from 300M to 600M-active;
- rerun DeepSeek MTP with the fixed TE-MLA path;
- probe TE-MLA top-k and capacity factor at 600M-active;
- profile the promising GLM dense 1.3B row exactly with Nsight.

All MoE rows keep `EP=1` so the result is local architecture efficiency, not
expert-parallel communication.

## Code/Config Changes

- Added `deepseek_v3_mla_moe_mtp_te`.
- Added `glm_dense` recipe registration for the existing GLM dense matrix rows.
- Added `--submit-chain` to `pipeline_tools/run_bridge_scaling_matrix.py` for
  large parallel Slurm batches that should submit and return instead of waiting
  inside the local driver.
- Added `--collect-existing` to refresh `probe_result.json`, throughput CSVs,
  and aggregate reports from existing Slurm logs without resubmitting rows.
- Extended the throughput collector to parse `logs/chain/slurm/*.slurm.log`, so
  rows submitted through `--submit-chain` are summarized correctly after Slurm
  completion.

## Output Roots

| stage | output root |
| --- | --- |
| `moe_ep1_te_mla_600m_mbs_profile` | `outputs/pipeline_runs/a40_te_mla_600m_mbs_profile_20260524` |
| `moe_ep1_deepseek_te_mtp_profile` | `outputs/pipeline_runs/a40_deepseek_te_mtp_profile_20260524` |
| `moe_ep1_te_mla_capacity_topk_probe` | `outputs/pipeline_runs/a40_te_mla_capacity_topk_20260524` |
| `glm_dense_1b3_nsys_profile` | `outputs/pipeline_runs/a40_glm_dense_1b3_nsys_20260524` |

## Common TE-MLA MoE Setup

| field | value |
| --- | --- |
| GPUs | 3x A40 |
| parallelism | `TP=1 PP=1 CP=1 EP=1 ETP=1` |
| sequence length | 2048 |
| iterations | 64 train, 16 warmup |
| attention | `model.transformer_impl=transformer_engine`, `model.attention_backend=auto` |
| TE env | `NVTE_FLASH_ATTN=0`, `NVTE_FUSED_ATTN=1`, `NVTE_UNFUSED_ATTN=0` |
| RoPE fusion | disabled |
| MoE defaults | grouped GEMM on, permute/router fusion on, allgather dispatcher |
| profiling | Nsight Systems, `cuda,nvtx,osrt`, full capture, profile steps 24-32 |

## Submitted Rows

| stage | variant | family | scale | GPUs | seq | MBS | GBS | top-k / capacity | job |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| MBS sweep | `kimi_te_mla_600m_mbs1_gbs72_cf075` | `kimi_k25_mla_moe_te` | 600M-active | 3 | 2048 | 1 | 72 | default top-k, cf=0.75 | 1717830 |
| MBS sweep | `kimi_te_mla_600m_mbs2_gbs144_cf075` | `kimi_k25_mla_moe_te` | 600M-active | 3 | 2048 | 2 | 144 | default top-k, cf=0.75 | 1717831 |
| MBS sweep | `kimi_te_mla_600m_mbs3_gbs216_cf075` | `kimi_k25_mla_moe_te` | 600M-active | 3 | 2048 | 3 | 216 | default top-k, cf=0.75 | 1717836 |
| MBS sweep | `deepseek_te_mla_600m_mbs1_gbs72_cf075` | `deepseek_v3_mla_moe_te` | 600M-active | 3 | 2048 | 1 | 72 | default top-k, cf=0.75 | 1717833 |
| MBS sweep | `deepseek_te_mla_600m_mbs2_gbs144_cf075` | `deepseek_v3_mla_moe_te` | 600M-active | 3 | 2048 | 2 | 144 | default top-k, cf=0.75 | 1717835 |
| MBS sweep | `deepseek_te_mla_600m_mbs3_gbs216_cf075` | `deepseek_v3_mla_moe_te` | 600M-active | 3 | 2048 | 3 | 216 | default top-k, cf=0.75 | 1717834 |
| MTP | `deepseek_te_mtp_300m_mbs8_gbs288_cf075` | `deepseek_v3_mla_moe_mtp_te` | 300M | 3 | 2048 | 8 | 288 | top-k=2, cf=0.75 | 1717828 |
| MTP | `deepseek_te_mtp_600m_mbs1_gbs72_cf075` | `deepseek_v3_mla_moe_mtp_te` | 600M-active | 3 | 2048 | 1 | 72 | top-k=2, cf=0.75 | 1717832 |
| MTP | `deepseek_te_mtp_600m_mbs2_gbs144_cf075` | `deepseek_v3_mla_moe_mtp_te` | 600M-active | 3 | 2048 | 2 | 144 | top-k=2, cf=0.75 | 1717837 |
| top-k/cf | `kimi_te_mla_600m_top2_cf100_mbs2` | `kimi_k25_mla_moe_te` | 600M-active | 3 | 2048 | 2 | 144 | top-k=2, cf=1.0 | 1717829 |
| top-k/cf | `kimi_te_mla_600m_top3_cf100_mbs2` | `kimi_k25_mla_moe_te` | 600M-active | 3 | 2048 | 2 | 144 | top-k=3, cf=1.0 | 1717827 |
| top-k/cf | `kimi_te_mla_600m_top4_cf100_mbs2` | `kimi_k25_mla_moe_te` | 600M-active | 3 | 2048 | 2 | 144 | top-k=4, cf=1.0 | 1717838 |
| top-k/cf | `kimi_te_mla_600m_top4_cf065_mbs2` | `kimi_k25_mla_moe_te` | 600M-active | 3 | 2048 | 2 | 144 | top-k=4, cf=0.65 | 1717839 |
| top-k/cf | `kimi_te_mla_600m_top4_cf055_mbs2` | `kimi_k25_mla_moe_te` | 600M-active | 3 | 2048 | 2 | 144 | top-k=4, cf=0.55 | 1717840 |
| top-k/cf | `deepseek_te_mla_600m_top2_cf100_mbs2` | `deepseek_v3_mla_moe_te` | 600M-active | 3 | 2048 | 2 | 144 | top-k=2, cf=1.0 | 1717841 |
| top-k/cf | `deepseek_te_mla_600m_top3_cf100_mbs2` | `deepseek_v3_mla_moe_te` | 600M-active | 3 | 2048 | 2 | 144 | top-k=3, cf=1.0 | 1717842 |
| top-k/cf | `deepseek_te_mla_600m_top4_cf100_mbs2` | `deepseek_v3_mla_moe_te` | 600M-active | 3 | 2048 | 2 | 144 | top-k=4, cf=1.0 | 1717843 |
| top-k/cf | `deepseek_te_mla_600m_top2_cf065_mbs2` | `deepseek_v3_mla_moe_te` | 600M-active | 3 | 2048 | 2 | 144 | top-k=2, cf=0.65 | 1717844 |
| top-k/cf | `deepseek_te_mla_600m_top2_cf055_mbs2` | `deepseek_v3_mla_moe_te` | 600M-active | 3 | 2048 | 2 | 144 | top-k=2, cf=0.55 | 1717845 |
| GLM dense profile | `glm_1b3_g9_gbs180_gaf_profile` | `glm_dense` | 1.3B | 9 | 4096 | 1 | 180 | dense | 1717826 |

## Live Status Snapshot

At the first post-submit check:

- running: GLM dense 1.3B profile, Kimi top2/top3 capacity rows, DeepSeek
  TE-MTP 300M, Kimi 600M MBS1/MBS2;
- pending for resources: DeepSeek TE-MTP 600M MBS1;
- pending by priority: remaining submit-chain rows.

Rows submitted through `--submit-chain` intentionally show `status=no_metrics`
until Slurm jobs complete and the throughput/profile collectors are rerun.

At the 02:15 CEST check:

- running: GLM dense 1.3B, Kimi top2/top3 capacity rows, Kimi 600M
  MBS1/MBS2, DeepSeek TE-MTP 600M MBS1;
- completed or left live queue after producing metrics: DeepSeek TE-MTP 300M;
- pending: remaining Kimi/DeepSeek TE-MLA 600M rows and DeepSeek TE-MTP 600M
  MBS2, mostly priority-limited;
- no immediate OOM, traceback, NCCL, or attention-backend error signatures were
  found in the four output roots.

## Early Collected Metrics

These are partial log-derived metrics from the first collector pass. Final
numbers should be refreshed after each Slurm job exits.

| row | status | counted steps | tok/s | MFU % of A40 BF16 peak | model TFLOP/s/GPU | max alloc GB | mean GPU util % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `glm_1b3_g9_gbs180_gaf_profile` | ok | 5 | 103116.08 | 40.15 | 60.10 | 14.877 | 94.86 |
| `kimi_te_mla_600m_mbs4_gbs288_cf075` | ok | 6 | 45452.37 | 32.45 | 48.58 | 26.689 | 49.05 |
| `kimi_te_mla_600m_mbs3_gbs216_cf075` | ok | 6 | 42035.61 | 29.94 | 44.82 | 22.709 | 42.83 |
| `kimi_te_mla_600m_mbs2_gbs144_cf075` | ok | 6 | 39164.68 | 27.45 | 41.10 | 18.493 | 79.13 |
| `kimi_te_mla_600m_top4_cf065_mbs2` | ok | 6 | 39844.63 | 28.00 | 41.92 | 18.132 | 33.49 |
| `kimi_te_mla_600m_top4_cf055_mbs2` | ok | 3 | 40369.04 | 27.49 | 41.15 | 17.766 | 80.62 |
| `kimi_te_mla_600m_top3_cf075_mbs2` | ok | 6 | 39412.25 | 24.33 | 36.42 | 17.583 | 34.89 |
| `deepseek_te_mla_600m_mbs3_gbs216_cf075` | ok | 2 | 50090.93 | 26.39 | 39.50 | 20.192 | 84.61 |
| `deepseek_te_mtp_600m_mbs2_gbs144_cf075` | ok | 6 | 37146.55 | 23.78 | 35.60 | 18.585 | 36.56 |
| `deepseek_te_mla_600m_mbs2_gbs144_cf075` | ok | 5 | 43629.91 | 23.16 | 34.67 | 16.931 | 84.17 |
| `kimi_te_mla_600m_top3_cf100_mbs2` | ok | 5 | 39598.26 | 24.32 | 36.40 | 18.047 | 84.14 |
| `kimi_te_mla_600m_top2_cf100_mbs2` | ok | 5 | 40695.48 | 21.59 | 32.33 | 17.062 | 77.81 |
| `deepseek_te_mtp_300m_mbs8_gbs288_cf075` | ok | 6 | 133686.31 | 18.13 | 27.14 | 15.300 | 62.51 |
| `kimi_te_mla_600m_mbs1_gbs72_cf075` | ok | 6 | 26601.72 | 18.05 | 27.02 | 14.461 | 62.86 |
| `deepseek_te_mtp_600m_mbs1_gbs72_cf075` | ok | 6 | 25930.20 | 16.15 | 24.18 | 14.697 | 26.32 |
| `deepseek_te_mla_600m_mbs1_gbs72_cf075` | ok | 6 | 27320.58 | 14.12 | 21.14 | 13.655 | 23.94 |

Initial interpretation:

- GLM dense 1.3B already meets the 40% MFU target and should be profiled as
  the GLM-local-efficiency reference before touching GLM MoE.
- Kimi TE-MLA benefits materially from larger MBS: MBS2 is already 27.08% MFU
  versus 18.05% at MBS1; MBS3 improves further to 29.94% MFU with 22.7 GB
  allocated, and MBS4 reaches 32.45% MFU with 26.7 GB allocated.
- Kimi top4/cf0.65 and top4/cf0.55 are close but do not beat MBS3/cf0.75.
- DeepSeek TE-MTP MBS2 improves strongly over MBS1, from 16.15% to 23.78% MFU,
  but still trails Kimi TE-MLA at the same scale.
- DeepSeek TE-MLA also benefits from MBS, reaching 26.39% MFU at MBS3.

## Exact Kernel Splits

Kimi MBS3 exact kernel summary was exported directly from the Nsight SQLite DB
because `nsys stats` CSV generation was too slow on the full report. Artifact:
`outputs/pipeline_runs/a40_te_mla_mtp_glm_combined_20260524/analysis/nsys_kernel_only/kimi_mbs3_profile0_direct_kernel_summary.csv`.

| row | GEMM | elementwise | copy/mem | attention | communication | reduction/norm | MoE/router |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kimi_te_mla_600m_mbs3_gbs216_cf075` | 48.19% | 20.38% | 9.86% | 7.39% | 4.85% | 4.18% | 2.42% |
| `deepseek_te_mtp_600m_mbs1_gbs72_cf075` | 46.92% | 21.06% | 8.86% | 7.38% | 8.44% | 3.93% | 1.48% |
| `deepseek_te_mtp_300m_mbs8_gbs288_cf075` | 27.60% | 40.02% | 15.86% | 3.97% | 1.34% | 8.75% | 1.06% |
| `glm_1b3_g9_gbs180_gaf_profile` | ~47.5% | ~15.2% | ~11.5% | ~16.2% | ~3.6% | ~4.5% | n/a |

Kimi MBS3 top kernels:

- `ampere_s1688gemm_bf16_128x128_ldg8_stages_32x1_nt`: 10.365%.
- `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_nn`: 7.744%.
- `cudnn_generated_fort_native_sdpa_sm80_flash_bprop...`: 5.567%.
- `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn`: 5.517%.
- `cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8`: 5.330%.

## Follow-up Rows Submitted

The next two missing rows were added to the matrix and submitted:

| variant | purpose | job |
| --- | --- | --- |
| `kimi_te_mla_600m_mbs4_gbs288_cf075` | test whether MBS scaling can pass 30% MFU | 1717860 |
| `kimi_te_mla_600m_top3_cf075_mbs2` | test top3 at the stronger cf=0.75 capacity setting | 1717861 |

Both rows completed successfully:

- `kimi_te_mla_600m_mbs4_gbs288_cf075`: 32.45% MFU.
- `kimi_te_mla_600m_top3_cf075_mbs2`: 24.33% MFU.

## High-MBS Follow-up Batch - 2026-05-25

Purpose: push Kimi beyond 32% MFU using larger MBS, then retest capacity/top-k
at the known stable high-MBS point; for DeepSeek, test MBS4 and top-k at
cf=0.75.

Output root:
`outputs/pipeline_runs/a40_te_mla_high_mbs_followup_20260525`

| variant | family | MBS | GBS | top-k / capacity | job |
| --- | --- | ---: | ---: | --- | --- |
| `kimi_te_mla_600m_mbs5_gbs360_top4_cf075` | `kimi_k25_mla_moe_te` | 5 | 360 | top4, cf=0.75 | 1720039 |
| `kimi_te_mla_600m_mbs6_gbs432_top4_cf075` | `kimi_k25_mla_moe_te` | 6 | 432 | top4, cf=0.75 | 1720040 |
| `kimi_te_mla_600m_mbs4_top4_cf100` | `kimi_k25_mla_moe_te` | 4 | 288 | top4, cf=1.0 | 1720042 |
| `kimi_te_mla_600m_mbs4_top4_cf065` | `kimi_k25_mla_moe_te` | 4 | 288 | top4, cf=0.65 | 1720041 |
| `kimi_te_mla_600m_mbs4_top4_cf055` | `kimi_k25_mla_moe_te` | 4 | 288 | top4, cf=0.55 | 1720043 |
| `kimi_te_mla_600m_mbs4_top3_cf075` | `kimi_k25_mla_moe_te` | 4 | 288 | top3, cf=0.75 | 1720045 |
| `kimi_te_mla_600m_mbs4_top3_cf065` | `kimi_k25_mla_moe_te` | 4 | 288 | top3, cf=0.65 | 1720046 |
| `deepseek_te_mla_600m_mbs4_top2_cf075` | `deepseek_v3_mla_moe_te` | 4 | 288 | top2, cf=0.75 | 1720044 |
| `deepseek_te_mla_600m_mbs4_top3_cf075` | `deepseek_v3_mla_moe_te` | 4 | 288 | top3, cf=0.75 | 1720047 |
| `deepseek_te_mla_600m_mbs4_top4_cf075` | `deepseek_v3_mla_moe_te` | 4 | 288 | top4, cf=0.75 | 1720048 |

At submission, jobs 1720039-1720046 were running and 1720047-1720048 were
pending for resources/priority.

Collected high-MBS results:

| variant | status | tok/s | MFU % | max alloc GB | read |
| --- | --- | ---: | ---: | ---: | --- |
| `kimi_te_mla_600m_mbs5_gbs360_top4_cf075` | ok | 46941.52 | 33.60 | 30.875 | high MBS helps, but below cf0.55 |
| `kimi_te_mla_600m_mbs6_gbs432_top4_cf075` | ok | 46965.62 | 33.55 | 34.995 | near MBS5 plateau |
| `kimi_te_mla_600m_mbs4_top4_cf100` | ok | 42216.98 | 30.10 | n/a | cf1.0 is slower |
| `kimi_te_mla_600m_mbs4_top4_cf065` | ok | 46351.41 | 33.12 | n/a | close to cf0.75/MBS5 |
| `kimi_te_mla_600m_mbs4_top4_cf055` | ok | 48366.25 | 34.55 | n/a | current frozen Kimi MoE best |
| `kimi_te_mla_600m_mbs4_top3_cf075` | ok | 49057.77 | 30.82 | n/a | lower top-k raises tok/s but lowers MFU |
| `kimi_te_mla_600m_mbs4_top3_cf065` | ok | 50678.70 | 31.86 | n/a | still below top4/cf0.55 |
| `deepseek_te_mla_600m_mbs4_top2_cf075` | ok | 53990.20 | 29.37 | 23.480 | MBS4 improves top2 |
| `deepseek_te_mla_600m_mbs4_top3_cf075` | ok | 49586.29 | 31.18 | 25.457 | top3 improves MFU |
| `deepseek_te_mla_600m_mbs4_top4_cf075` | ok | 46002.01 | 32.88 | 27.238 | current DeepSeek TE-MLA best |

Decision after this batch:

- freeze `kimi_k25_mla_moe_te` at `kimi_te_mla_600m_mbs4_top4_cf055`: 34.55%
  MFU;
- keep GLM dense 1.3B as the 40.16% MFU dense reference;
- shift active tuning to DeepSeek TE-MLA, DeepSeek TE-MLA+MTP, and GLM MoE.

## DeepSeek/GLM Focus Batch - 2026-05-25

Purpose: push DeepSeek TE-MLA with higher MBS and lower capacity factors, keep
one exact DeepSeek-MTP Nsight rerun plus MBS3, and run GLM MoE through a new
TE/fused-attention recipe alias for dense-parity debugging.

Output root:
`outputs/pipeline_runs/a40_deepseek_glm_focus_followup_20260525`

Code/config delta:

- added `glm45_air_moe_te`, using the existing GLM MoE scale specs but routing
  the recipe through `transformer_impl=transformer_engine`;
- the stage-level overrides force `attention_backend=auto`, TE fused-attention
  env, allgather dispatcher, grouped GEMM, router/permute fusion, no capacity
  padding, `EP=1`, and full Nsight profiling.

Submitted rows:

| variant | family | MBS | GBS | top-k / capacity | job | initial Slurm state |
| --- | --- | ---: | ---: | --- | ---: | --- |
| `deepseek_te_mla_600m_mbs5_top4_cf075` | `deepseek_v3_mla_moe_te` | 5 | 360 | top4, cf=0.75 | 1720180 | running on fpga1701 |
| `deepseek_te_mla_600m_mbs6_top4_cf075` | `deepseek_v3_mla_moe_te` | 6 | 432 | top4, cf=0.75 | 1720181 | running on fpga1702 |
| `deepseek_te_mla_600m_mbs5_top4_cf065` | `deepseek_v3_mla_moe_te` | 5 | 360 | top4, cf=0.65 | 1720182 | running on fpga1703 |
| `deepseek_te_mla_600m_mbs4_top4_cf065` | `deepseek_v3_mla_moe_te` | 4 | 288 | top4, cf=0.65 | 1720183 | running on fpga1704 |
| `deepseek_te_mla_600m_mbs4_top4_cf055` | `deepseek_v3_mla_moe_te` | 4 | 288 | top4, cf=0.55 | 1720184 | running on fpga1705 |
| `deepseek_te_mla_600m_mbs5_top4_cf055` | `deepseek_v3_mla_moe_te` | 5 | 360 | top4, cf=0.55 | 1720185 | running on fpga1706 |
| `deepseek_te_mtp_600m_mbs3_cf075` | `deepseek_v3_mla_moe_mtp_te` | 3 | 216 | top2, cf=0.75 | 1720186 | running on fpga1707 |
| `deepseek_te_mtp_600m_mbs2_exact_nsys` | `deepseek_v3_mla_moe_mtp_te` | 2 | 144 | top2, cf=0.75 | 1720187 | running on fpga1708 |
| `glm45_te_moe_300m_mbs4_cf075` | `glm45_air_moe_te` | 4 | 144 | top2, cf=0.75 | 1720188 | running on fpga1709 |
| `glm45_te_moe_300m_mbs6_cf075` | `glm45_air_moe_te` | 6 | 216 | top2, cf=0.75 | 1720189 | pending for resources |

First collect pass:

| variant | status | counted steps | tok/s | MFU % | max alloc GB | mean GPU util % | read |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `glm45_te_moe_300m_mbs4_cf075` | ok | 4 | 108379.70 | 22.71 | 8.872 | 84.96 | TE/fused path materially improves GLM MoE over old ~9-10% rows |
| DeepSeek TE-MLA rows | no_metrics | 0 | n/a | n/a | n/a | n/a | still running before parsed throughput |
| DeepSeek TE-MTP rows | no_metrics | 0 | n/a | n/a | n/a | n/a | still running before parsed throughput |
| `glm45_te_moe_300m_mbs6_cf075` | no_metrics | 0 | n/a | n/a | n/a | n/a | pending at first queue check |

Second collect pass after the DeepSeek rows entered the post-warmup window:

| variant | status | counted steps | tok/s | MFU % | max alloc GB | mean GPU util % | read |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `deepseek_te_mla_600m_mbs4_top4_cf055` | ok | 2 | 49320.72 | 35.14 | 25.598 | 87.79 | first DeepSeek row above 35% MFU |
| `deepseek_te_mla_600m_mbs4_top4_cf065` | ok | 2 | 47704.18 | 33.87 | 26.448 | 91.48 | strong but below cf0.55 |
| `deepseek_te_mla_600m_mbs5_top4_cf055` | ok | 1 | 52060.81 | n/a | 29.434 | 90.24 | throughput promising; needs more post-warmup points for MFU parse |
| `deepseek_te_mla_600m_mbs5_top4_cf065` | ok | 1 | 49920.78 | n/a | 30.432 | 90.98 | throughput promising; needs more post-warmup points for MFU parse |
| `deepseek_te_mla_600m_mbs5_top4_cf075` | ok | 1 | 48156.13 | n/a | 31.449 | 91.36 | capacity 0.75 appears slower so far |
| `deepseek_te_mtp_600m_mbs3_cf075` | ok | 2 | 40614.77 | 25.45 | 22.493 | 87.20 | MTP improves with MBS3 but still trails plain TE-MLA |
| `deepseek_te_mtp_600m_mbs2_exact_nsys` | ok | 4 | 36984.89 | 23.38 | 18.585 | 82.43 | exact MTP Nsight rerun baseline |
| `glm45_te_moe_300m_mbs4_cf075` | ok | 6 | 108861.78 | 22.82 | 8.872 | 54.20 | stable early GLM MoE TE result |

Current read:

- DeepSeek TE-MLA reached the 35% target on A40 with `MBS=4`, `top4`,
  `cf=0.55`.
- DeepSeek MTP remains a quality/objective feature for now, not an MFU win.
- GLM MoE is no longer at the old broken ~9-10% level under the TE path, but
  still remains far below GLM dense and needs exact kernel comparison.

Third collect pass:

| variant | status | counted steps | tok/s | MFU % | max alloc GB | mean GPU util % | read |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `deepseek_te_mla_600m_mbs5_top4_cf055` | ok | 3 | 51806.20 | 36.94 | 29.434 | 90.99 | new best DeepSeek TE-MLA row |
| `deepseek_te_mla_600m_mbs5_top4_cf065` | ok | 2 | 49758.39 | 35.47 | 30.432 | 91.31 | above target, below cf0.55 |
| `deepseek_te_mla_600m_mbs4_top4_cf055` | ok | 4 | 49358.28 | 35.25 | 25.598 | 90.20 | stable above target |
| `deepseek_te_mla_600m_mbs5_top4_cf075` | ok | 2 | 47848.45 | 34.00 | 31.449 | 93.25 | higher capacity is slower |
| `deepseek_te_mla_600m_mbs4_top4_cf065` | ok | 3 | 47677.96 | 33.97 | 26.448 | 92.71 | below cf0.55 |
| `deepseek_te_mla_600m_mbs6_top4_cf075` | ok | 1 | 48099.69 | n/a | 35.655 | 93.46 | high memory, needs more points |
| `deepseek_te_mtp_600m_mbs3_cf075` | ok | 4 | 41559.73 | 26.52 | 22.493 | 88.71 | MBS3 helps but trails plain |
| `deepseek_te_mtp_600m_mbs2_exact_nsys` | ok | 6 | 36857.78 | 23.61 | 18.585 | 75.80 | exact MTP baseline |
| `glm45_te_moe_300m_mbs6_cf075` | ok | 5 | 113728.05 | 23.81 | 12.671 | 90.69 | best GLM MoE TE so far |
| `glm45_te_moe_300m_mbs4_cf075` | ok | 6 | 108861.78 | 22.82 | 8.872 | 54.20 | lower MBS baseline |

Updated read:

- DeepSeek TE-MLA is now the second MoE architecture above the 35% A40 target;
  the best current row is `MBS=5`, `top4`, `cf=0.55`.
- MBS6/cf0.75 is memory-heavy and not clearly better than MBS5/lower-capacity.
- GLM MoE TE improved strongly versus old GLM MoE, but at ~24% MFU it still
  needs kernel-level comparison against GLM dense.

Fourth collect pass:

| variant | counted steps | tok/s | MFU % | max alloc GB | mean GPU util % | read |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `deepseek_te_mla_600m_mbs5_top4_cf055` | 5 | 51824.05 | 37.01 | 29.434 | 92.87 | current best DeepSeek TE-MLA |
| `deepseek_te_mla_600m_mbs5_top4_cf065` | 4 | 49710.25 | 35.52 | 30.432 | 93.14 | above target, less efficient |
| `deepseek_te_mla_600m_mbs4_top4_cf055` | 6 | 49264.69 | 35.22 | 25.598 | 85.96 | stable lower-memory fallback |
| `deepseek_te_mla_600m_mbs5_top4_cf075` | 4 | 47589.48 | 34.02 | 31.449 | 94.33 | capacity 0.75 remains below target |
| `deepseek_te_mla_600m_mbs6_top4_cf075` | 3 | 47588.45 | 34.00 | 35.655 | 94.94 | larger MBS does not help at cf0.75 |
| `deepseek_te_mla_600m_mbs4_top4_cf065` | 6 | 47572.78 | 33.97 | 26.448 | 90.24 | below target |
| `deepseek_te_mtp_600m_mbs3_cf075` | 6 | 41559.73 | 26.72 | 22.493 | 76.10 | MTP still not an MFU win |
| `deepseek_te_mtp_600m_mbs2_exact_nsys` | 6 | 36857.78 | 23.61 | 18.585 | 53.88 | exact MTP baseline |
| `glm45_te_moe_300m_mbs6_cf075` | 6 | 113491.71 | 23.81 | 12.671 | 59.72 | best GLM MoE TE |
| `glm45_te_moe_300m_mbs4_cf075` | 6 | 108861.78 | 22.82 | 8.872 | 54.20 | GLM MoE TE lower-memory row |

Current best rows after the focused batch:

- DeepSeek TE-MLA MoE: `deepseek_te_mla_600m_mbs5_top4_cf055`, 37.02% MFU.
- DeepSeek TE-MLA lower-memory fallback: `deepseek_te_mla_600m_mbs4_top4_cf055`,
  35.22% MFU.
- DeepSeek TE-MLA+MTP: `deepseek_te_mtp_600m_mbs3_cf075`, 26.72% MFU.
- GLM MoE TE: `glm45_te_moe_300m_mbs6_cf075`, 23.81% MFU.

Final throughput collect after all training iterations:

| variant | counted steps | tok/s | MFU % | max alloc GB | max VRAM % | final read |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `deepseek_te_mla_600m_mbs5_top4_cf055` | 6 | 51841.54 | 37.02 | 29.434 | 71.69 | best DeepSeek row |
| `deepseek_te_mla_600m_mbs5_top4_cf065` | 6 | 49661.86 | 35.50 | 30.432 | 79.50 | above target |
| `deepseek_te_mla_600m_mbs4_top4_cf055` | 6 | 49264.69 | 35.22 | 25.598 | 65.78 | lower-memory fallback |
| `deepseek_te_mla_600m_mbs5_top4_cf075` | 6 | 47551.11 | 34.00 | 31.449 | 80.98 | too much capacity |
| `deepseek_te_mla_600m_mbs4_top4_cf065` | 6 | 47572.78 | 33.97 | 26.448 | 67.62 | below target |
| `deepseek_te_mla_600m_mbs6_top4_cf075` | 6 | 47469.73 | 33.89 | 35.655 | 87.38 | high-memory, not better |
| `deepseek_te_mtp_600m_mbs3_cf075` | 6 | 41559.73 | 26.72 | 22.493 | 56.18 | MTP best but low |
| `deepseek_te_mtp_600m_mbs2_exact_nsys` | 6 | 36857.78 | 23.61 | 18.585 | 45.26 | exact MTP baseline |
| `glm45_te_moe_300m_mbs6_cf075` | 6 | 113491.71 | 23.81 | 12.671 | 36.82 | best GLM MoE TE |
| `glm45_te_moe_300m_mbs4_cf075` | 6 | 108861.78 | 22.82 | 8.872 | 26.71 | lower-memory GLM MoE TE |

Nsight artifact status:

- Raw `.nsys-rep` files exist for all selected DeepSeek/DeepSeek-MTP/GLM rows,
  including `deepseek_te_mla_600m_mbs5_top4_cf055`.
- Full `nsys stats` extraction on the 4.3 GB DeepSeek best-row report exceeded
  a 240 second bounded conversion window; keep the raw report for a longer
  offline export.
- The smaller GLM MoE MBS6 report exported successfully to
  `outputs/pipeline_runs/a40_deepseek_glm_focus_followup_20260525/analysis/nsys_summary/glm45_mbs6_stats_cuda_gpu_kern_sum.csv`.

GLM MoE TE MBS6 exact kernel buckets from Nsight:

| category | kernel time % |
| --- | ---: |
| elementwise | 36.24 |
| GEMM | 31.72 |
| copy/memory | 14.69 |
| reduction/norm | 8.42 |
| attention | 5.12 |
| MoE/router | 1.26 |
| communication | 1.21 |

GLM MoE TE read: TE/fused attention fixed the worst GLM MoE behavior, but the
kernel mix is still elementwise/copy heavy versus the GLM dense reference. The
next GLM work should target elementwise fusion, BF16/direct copy reduction, and
layout movement inside the GLM MoE/MTP path.

## Collection Commands

After jobs complete, collect throughput from existing logs without resubmitting:

```bash
python3 pipeline_tools/run_bridge_scaling_matrix.py \
  --stage moe_ep1_te_mla_600m_mbs_profile \
  --collect-existing \
  --parallelism 4 \
  --max-gpus 9 \
  --output-root outputs/pipeline_runs/a40_te_mla_600m_mbs_profile_20260524 \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml
```

Repeat with each stage/output-root pair, then export Nsight:

```bash
python3 pipeline_tools/summarize_nsys_profiles.py <output-root> \
  --output-dir <output-root>/analysis/nsys_summary \
  --top-k 50

python3 pipeline_tools/summarize_profile_hotspots.py \
  --nsys-manifest <output-root>/analysis/nsys_summary/nsys_profile_manifest.csv \
  --torch-root <output-root> \
  --output-dir <output-root>/analysis/hotspots \
  --output-md docs/<run-specific-hotspots>.md \
  --top-k 50
```

## Decision Rules

- Promote only 600M TE-MLA rows that raise GEMM share and improve MFU over the
  300M TE-MLA baselines.
- Treat any 600M MBS OOM as a memory-fit boundary and keep the largest fitting
  MBS for capacity/top-k follow-up.
- Compare DeepSeek TE-MTP only against TE-MLA rows, not the old local-MLA MTP
  result.
- Use the GLM dense profile to identify the kernel mix before changing GLM MoE.
