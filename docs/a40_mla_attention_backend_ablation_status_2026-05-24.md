# A40 MLA Attention Backend Ablation - 2026-05-24

## Purpose

This run tested whether the low MFU in DeepSeek/Kimi MLA MoE comes from MoE
routing/communication or from the local MLA attention implementation. All rows
used EP=1, TP=1, PP=1, CP=1 on one 3x A40 node, so expert communication was
intentionally removed from the critical path.

## Submitted Stage

```bash
python3 pipeline_tools/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --stage moe_ep1_mla_attention_backend_ablation \
  --output-root outputs/pipeline_runs/a40_mla_attention_backend_ablation_20260524 \
  --max-gpus 3 \
  --force
```

Common shape:

| field | value |
| --- | --- |
| GPUs | 3x A40 |
| scale | 300m |
| sequence length | 2048 |
| micro batch size | 8 |
| global batch size | 288 |
| iterations | 64 |
| warmup iterations | 16 |
| profiling | Nsight Systems, CUDA/NVTX/OSRT, ranks 0/1/2 |
| MoE parallelism | EP=1, TP=1, PP=1, CP=1 |

## Results

| variant | status | tok/s | ms/step | TFLOP/s/GPU | MFU | max alloc | max reserved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek MLA local baseline | ok | 83736.62 | 7043.80 | 10.80 | 7.21% | 23.948 GB | 29.733 GB |
| DeepSeek MLA TE auto | ok | 217378.52 | 2713.35 | 27.90 | 18.64% | 10.497 GB | 14.649 GB |
| DeepSeek MLA TE fused | ok | 215224.96 | 2740.50 | 27.70 | 18.50% | 10.497 GB | 14.649 GB |
| Kimi MLA TE fused | ok | 197437.24 | 2987.40 | 28.74 | 19.20% | 11.736 GB | 15.649 GB |
| DeepSeek GQA control | ok | 215965.73 | 2731.10 | 28.54 | 19.06% | 10.078 GB | 13.959 GB |
| DeepSeek MLA TE flash-only | failed |  |  |  |  |  |  |
| DeepSeek MLA TE fused + RoPE fusion | failed |  |  |  |  |  |  |

## Profiler Read

| variant | elementwise | GEMM | copy/memory | attention | communication |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek MLA local baseline | 37.04% | 20.87% | 23.10% | 13.96% | 0.91% |
| DeepSeek MLA TE auto | 36.92% | 29.45% | 15.03% | 5.63% | 1.77% |
| DeepSeek MLA TE fused | 36.83% | 29.53% | 14.99% | 5.66% | 1.80% |
| Kimi MLA TE fused | 36.64% | 29.80% | 15.07% | 5.16% | 1.72% |
| DeepSeek GQA control | 38.96% | 28.15% | 14.60% | 5.65% | 1.25% |

Key kernel change:

- Local MLA uses unfused attention kernels: `masked_fill`, `cunn_SoftMaxBackwardSmem`, and `softmax_warp_forward`.
- TE MLA auto/fused uses cuDNN SDPA kernels such as `cudnn_generated_fort_native_sdpa_sm80_flash_bprop_wmma...`.
- The TE MLA rows remove the main attention fallback and reduce memory pressure by about 2.3x for DeepSeek MLA.

## Failure Notes

- Flash-only failed with `ValueError: No dot product attention backend is available for the provided inputs`. The log also warns that `flash-attn` should be installed in the supported version range for this path.
- RoPE fusion failed inside the Triton MLA fused RoPE kernel:
  `triton.compiler.errors.CompilationError: arange's range must be a power of 2`.
  The failing path was `fused_apply_mla_rope_for_kv` in Megatron-Core's MLA/Yarn RoPE fusion. This should stay disabled until the MLA dimensions are adjusted or the kernel compatibility issue is fixed.

## Decision

The low MLA MFU was caused by the study-local MLA attention path, not by MoE
communication. The new comparison default for MLA rows should use the TE-backed
MLA families:

- `deepseek_v3_mla_moe_te`
- `kimi_k25_mla_moe_te`

Recommended A40 defaults for the next MLA runs:

- `model.transformer_impl=transformer_engine`
- `model.attention_backend=auto` or `model.attention_backend=fused`
- `NVTE_FLASH_ATTN=0`
- `NVTE_FUSED_ATTN=1`
- `NVTE_UNFUSED_ATTN=0`
- keep EP=1 for local efficiency sweeps
- keep RoPE fusion disabled

The immediate target was to make MLA match the GQA control. That target is met:
DeepSeek MLA TE auto reached 18.64% MFU versus the GQA control at 19.06% MFU.

## Artifacts

- Run root: `outputs/pipeline_runs/a40_mla_attention_backend_ablation_20260524/`
- Hotspot report: `docs/a40_mla_attention_backend_ablation_hotspots_2026-05-24.md`
- Nsight manifest: `outputs/pipeline_runs/a40_mla_attention_backend_ablation_20260524/analysis/nsys_summary/nsys_profile_manifest.csv`
- Nsight category summary: `outputs/pipeline_runs/a40_mla_attention_backend_ablation_20260524/analysis/nsys_summary/nsys_kernel_bucket_summary.csv`
- Top kernels: `outputs/pipeline_runs/a40_mla_attention_backend_ablation_20260524/analysis/hotspots/nsys_hotspot_top_kernels.csv`
