# A40 MLA/GLM Seq2048 Run Status - 2026-05-23

This note records the real A40 submissions used to measure MFU and profiler
hotspots for the current MoE architecture-transfer study.

## Submitted Stages

All rows used `EP=1`, `TP=1`, `PP=1`, `CP=1`, `3x A40`, BF16, CE off, grouped
GEMM enabled, MoE permute/router fusion enabled, and seq length 2048 unless
noted.

| stage | output root | status |
| --- | --- | --- |
| `moe_ep1_mla_gqa_controls` | `outputs/pipeline_runs/a40_mla_gqa_controls_20260523` | completed, 6/6 ok |
| `moe_ep1_mla_glm_seq2048_profile` | `outputs/pipeline_runs/a40_mla_glm_seq2048_profile_20260523` | completed, 5/5 ok |
| `moe_ep1_mla_glm_seq2048_mbs_sweep` | `outputs/pipeline_runs/a40_mla_glm_seq2048_mbs_sweep_20260523` | stopped after Kimi MLA showed no MFU gain |

The broad MBS sweep was intentionally interrupted after the Kimi MLA 600M-active
MBS1 row. The Kimi MLA MBS6/8/10 rows and 600M-active row all remained near
8% MFU, so continuing the full sweep would have spent A40 time without changing
the optimization decision.

## MFU Results

| architecture | row | median tok/s | MFU | max alloc GB | profiler |
| --- | --- | ---: | ---: | ---: | --- |
| DeepSeek GQA MoE control | 300M, seq4096, MBS3 | 205327.58 | 20.49% | 7.737 | no |
| Kimi GQA MoE control | 300M, seq4096, MBS3 | 184608.45 | 20.40% | 8.659 | no |
| Kimi GQA MoE control | 300M, seq2048, MBS8 | 198573.88 | 19.71% | 11.240 | no |
| DeepSeek GQA MoE control | 300M, seq2048, MBS8 | 217242.41 | 19.20% | 10.080 | no |
| DeepSeek GQA MoE control | 300M, seq2048, MBS8 | 216179.45 | 19.06% | 10.077 | yes |
| GLM Air MoE | 100M, seq2048, MBS8 | 92478.62 | 10.13% | 21.484 | yes |
| GLM Air MoE | 300M, seq2048, MBS3 | 45965.56 | 9.62% | 15.457 | yes |
| Kimi MLA MoE | 600M-active, seq2048, MBS1 | 11462.29 | 8.19% | 25.937 | no |
| Kimi MLA MoE | 300M, seq2048, MBS10 | 81619.82 | 7.94% | 31.167 | no |
| Kimi MLA MoE | 300M, seq2048, MBS8 | 80699.97 | 7.86% | 25.139 | yes |
| Kimi MLA MoE | 300M, seq2048, MBS6 | 80304.98 | 7.80% | 19.096 | no |
| DeepSeek MLA MoE | 300M, seq2048, MBS8 | 84121.77 | 7.24% | 23.948 | yes |

## Profiler Artifacts

Nsight reports:

- `outputs/pipeline_runs/a40_mla_glm_seq2048_profile_20260523/**/runs/nsys/profile_0.nsys-rep`
- `outputs/pipeline_runs/a40_mla_glm_seq2048_profile_20260523/analysis/nsys_summary/nsys_profile_manifest.csv`
- `outputs/pipeline_runs/a40_mla_glm_seq2048_profile_20260523/analysis/nsys_summary/nsys_top_kernels.csv`
- `outputs/pipeline_runs/a40_mla_glm_seq2048_profile_20260523/analysis/nsys_summary/nsys_kernel_bucket_summary.csv`

Hotspot report:

- `docs/a40_mla_glm_seq2048_profile_hotspots_2026-05-23.md`
- `outputs/pipeline_runs/a40_mla_glm_seq2048_profile_20260523/analysis/hotspots/nsys_hotspot_categories.csv`
- `outputs/pipeline_runs/a40_mla_glm_seq2048_profile_20260523/analysis/hotspots/nsys_hotspot_top_kernels.csv`

## Current Interpretation

The GQA controls are around 19-20.5% MFU with much lower memory use, while MLA
and GLM remain around 7-10% MFU. The Nsight hotspot categories show the same
local-kernel bottleneck across MLA/GLM rows: elementwise, copy/memory, and
unfused softmax dominate more than communication. EP/DeepEP tuning is therefore
not the next lever for these rows.

Next optimization should target the attention/layout implementation: remove
avoidable BF16/direct copies, avoid repeated materialization/contiguous paths,
replace unfused softmax attention with fused attention where valid, and only
return to communication/EP sweeps after GEMM share rises substantially.
