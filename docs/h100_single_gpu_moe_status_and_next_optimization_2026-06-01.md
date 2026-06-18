# H100 Single-GPU MoE Status And Next Optimization

Date: 2026-06-01

Scope: single H100, single GPU only, EP=1, TP=PP=CP=1, sequence length 4096,
BF16 dense peak denominator 756 TFLOP/s/GPU. These are short architecture
efficiency stamps, not final convergence runs.

## Frozen Current-Best Recipes

These two recipes are now fixed as current reference points in
`h100_provider_opt_single_gpu_frozen_current_best_stamp`.

| Family | Frozen variant | Recipe | MBS | GBS | Key overrides | Current result |
| --- | --- | --- | ---: | ---: | --- | --- |
| Nemotron Hybrid MoE | `nano_bf16_ep1_mbs6_router_on_gbs126_frozen_1gpu_stamp` | `nemotron3_nano_moe_te_scale_600m_active_pretrain_config` | 6 | 126 | `model.moe_router_fusion=true`, BF16, TE, allgather, grouped/permutation fusions from base profile, no CUDA graph | 63,509 tok/s, 462.55 TFLOP/s/GPU, 61.18% MFU |
| Qwen3 MoE | `qwen_bf16_ep1_mbs5_gbs125_frozen_1gpu_stamp` | `qwen3_235b_a22b_moe_scale_600m_active_pretrain_config` | 5 | 125 | `model.moe_router_topk=4`, BF16, TE, allgather, grouped/permutation fusions from base profile, no CUDA graph | 81,577 tok/s, 285.2 TFLOP/s/GPU, 37.72% MFU |

The previous Qwen MBS4 stamp reached 36.55% MFU. MBS5 improved that to
37.72%; MBS6 regressed to 36.10% and nearly filled memory. CUDA graph retries
are not part of the frozen recipe because Qwen requires TE RNG tracker plumbing,
and Nemotron fails full-scope graph capture in the MoE dispatcher CPU-copy path.

## Switch MoE Bottleneck

Current best Switch point:

| Variant | Status | MBS | GBS | tok/s | TFLOP/s/GPU | MFU | Max allocated | Max reserved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `switch_bf16_ep1_allgather_mbs4_gbs128_1gpu_stamp` | ok | 4 | 128 | 54,425 | 236.15 | 31.24% | 89.784 GB | 94.150 GB |
| `switch_fp8_ep1_allgather_mbs4_gbs128_1gpu_stamp` | ok | 4 | 128 | 40,039 | 174.3 | 23.06% | 82.077 GB | 87.130 GB |
| `switch_bf16_ep1_allgather_recompute_mbs4_gbs128_1gpu_stamp` | ok | 4 | 128 | 43,036 | 187.6 | 24.81% | 71.118 GB | 76.605 GB |

Diagnosis:

- Single-GPU EP1 removes EP communication as the dominant issue; the remaining
  Switch problem is memory pressure plus inefficient small expert work.
- The BF16 MBS4 run is already near the 94 GB H100 memory ceiling, so simply
  increasing MBS is not a viable first move.
- FP8 lowered memory but also lowered throughput, so this specific FP8 recipe
  introduced enough quantization/overhead cost to lose the benefit.
- Full recompute saved memory but also lowered MFU; NVIDIA guidance recommends
  selective recompute first and full recompute only when the model does not fit.

Next Switch actions:

1. Keep BF16 MBS4 as the baseline.
2. Test selective recompute only, not full recompute, if the local recipe
   exposes `model.recompute_modules` for `mlp` or `moe_act`.
3. Profile a single-GPU Switch MBS4 fixed window before changing architecture
   shape, because no clean Switch Nsight report was produced in the current
   H100 result set.
4. If profile confirms launch/dispatch overhead, test partial TE-scoped CUDA
   graphs (`moe_router`, `moe_preprocess`, attention) rather than full graph
   capture.
5. If compute remains low after reducing overhead, test Switch expert shape:
   fewer layers or smaller dense FFN with larger MBS, while preserving active
   parameter comparability.

## DeepSeek Bottleneck

Current best DeepSeek point:

| Variant | Status | MBS | GBS | tok/s | TFLOP/s/GPU | MFU | Max allocated | Max reserved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `deepseek_gqa_bf16_ep1_mbs4_gbs128_1gpu_stamp` | ok | 4 | 128 | 47,389 | 208.15 | 27.53% | 75.445 GB | 80.482 GB |
| `deepseek_gqa_bf16_ep1_mbs5_gbs125_1gpu_stamp` | OOM | 5 | 125 | | | | | |
| `deepseek_mla_bf16_ep1_mbs3_gbs126_1gpu_stamp` | ok | 3 | 126 | 40,321 | 169.9 | 22.47% | 67.359 GB | 74.935 GB |
| `deepseek_mla_bf16_ep1_mbs4_gbs128_1gpu_stamp` | ok | 4 | 128 | 28,545 | 119.4 | 15.79% | 80.642 GB | 86.287 GB |

Diagnosis:

- DeepSeek GQA MBS4 is the best current DeepSeek control. MBS5 OOMs in fused
  vocab-parallel cross entropy while allocating a `(4096, 5, 128000)` FP32
  buffer, about 9.77 GiB.
- DeepSeek MLA is not yet competitive. MBS3 is best MLA at 22.47% MFU, while
  MBS4 collapses despite fitting.
- The fused MLA YaRN RoPE attempt fails before metrics because the Triton kernel
  requires a power-of-two `tl.arange` range for the current `k_dim`. NVIDIA's
  DeepSeek Bridge page lists RoPE fusion as optional; with this proxy shape it
  must remain disabled until dimensions are fixed.
- Our proxy DeepSeek MLA is probably shape-mismatched. The upstream DeepSeek
  implementation uses MLA dimensions such as `qk_nope_head_dim=128`,
  `qk_rope_head_dim=64`, and `v_head_dim=128`, whereas our scaled proxy must be
  checked against the fused-kernel assumptions before expecting MLA speedups.

Next DeepSeek actions:

1. Optimize the GQA control first: reduce the vocab/loss memory wall before
   retrying MBS5.
2. Add a systems-only reduced-vocab DeepSeek stamp, or enable a more memory-safe
   loss path, to prove whether DeepSeek can gain from larger MBS once the
   128k-vocab CE allocation is removed.
3. Keep MLA at MBS3 for measurement; do not use MLA MBS4 as a tuning baseline.
4. Create a DeepSeek MLA shape audit for `qk_nope_head_dim`, `qk_rope_head_dim`,
   `v_head_dim`, `kv_lora_rank`, and fused RoPE kernel constraints.
5. Only re-enable `model.apply_rope_fusion=true` after the MLA shape audit
   confirms power-of-two-compatible fused-kernel dimensions.
6. Use a clean single-GPU Nsight profile for DeepSeek GQA MBS4 and MLA MBS3
   before spending time on EP/dispatcher changes.

## NVIDIA Guidance Applied

NVIDIA's Megatron Bridge MoE optimization guide frames MoE tuning as a three
way tradeoff between memory, communication, and compute efficiency. For our
current single-GPU EP1 runs, communication is intentionally removed from the
primary path, so Switch and DeepSeek should be tuned as memory/compute problems
first.

Relevant NVIDIA guidance:

- Megatron Bridge MoE optimization:
  https://docs.nvidia.com/nemo/megatron-bridge/nightly/training/moe-optimization.html
- Megatron Core MoE features:
  https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html
- MoE optimization workflow:
  https://docs.nvidia.com/nemo/megatron-bridge/nightly/skills/perf-moe-optimization-workflow/SKILL.html
- MoE expert-parallel overlap:
  https://docs.nvidia.com/nemo/megatron-bridge/nightly/skills/perf-expert-parallel-overlap/SKILL.html
- Transformer Engine FP8 primer:
  https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.4/user-guide/examples/fp8_primer.html
- NVIDIA Bridge DeepSeek V3 page:
  https://docs.nvidia.com/nemo/megatron-bridge/nightly/models/llm/deepseek-v3.html

Operational interpretation:

- Do not tune EP dispatcher for the current single-GPU runs; EP dispatcher work
  becomes relevant again when we return to multi-GPU EP>1.
- Do not apply full recompute as a speed optimization. It is a fit mechanism.
- Treat FP8 as targeted expert-GEMM optimization after the BF16 baseline is
  stable, and keep router/loss numerics conservative.
- Prefer profiling the dominant bottleneck before broad matrix sweeps.

## Next-Mini Update: Switch And DeepSeek

Result roots:

- Stamp: `outputs/pipeline_runs/h100_single_gpu_ep1_next_mini_20260601`
- Switch Nsight: `outputs/pipeline_runs/h100_single_gpu_ep1_next_mini_nsys_20260601`
- GQA isolated Nsight retry:
  `outputs/pipeline_runs/h100_single_gpu_ep1_next_mini_gqa_nsys_retry_20260601`
- MLA isolated Nsight retry:
  `outputs/pipeline_runs/h100_single_gpu_ep1_next_mini_mla_nsys_retry_20260601`

| Family | Variant | MBS | GBS | tok/s | TFLOP/s/GPU | MFU | Max allocated | Max reserved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Switch MoE | `switch_64k_mbs6_gc_ceoff_stamp` | 6 | 126 | 67,498 | 270.03 | 35.72% | 82.202 GB | 89.095 GB |
| Switch MoE | `switch_64k_mbs5_graph_attn_router_preprocess_stamp` | 5 | 125 | 63,717 | 254.77 | 33.70% | 76.278 GB | 84.245 GB |
| DeepSeek GQA control | `deepseek_gqa_64k_mbs7_ceoff_stamp` | 7 | 126 | 61,080 | 243.30 | 32.18% | 68.703 GB | 71.274 GB |
| DeepSeek MLA | `deepseek_mla_64k_fused_downproj_mbs5_stamp` | 5 | 125 | 51,671 | 229.03 | 30.30% | 65.802 GB | 67.870 GB |
| DeepSeek MLA | `deepseek_mla_64k_fused_downproj_mbs6_recompute_stamp` | 6 | 126 | 52,635 | 232.47 | 30.75% | 63.780 GB | 65.393 GB |

Profiler buckets for the best short-window runs:

| Family | Profiled variant | MFU | Dominant Nsight buckets |
| --- | --- | ---: | --- |
| Switch MoE | `switch_64k_mbs6_gc_ceoff_nsys` | 35.70% | elementwise 35.55%, other 19.62%, attention 17.70%, copy/memory 14.63%, reduction/norm 5.35%, GEMM 4.48%, router/dispatch 2.68% |
| DeepSeek GQA control | `deepseek_gqa_64k_mbs7_ceoff_nsys` | 32.94% | elementwise 30.16%, other 27.64%, attention 19.07%, copy/memory 12.68%, reduction/norm 5.94%, router/dispatch 2.64%, GEMM 1.88% |
| DeepSeek MLA | `deepseek_mla_64k_fused_downproj_mbs6_recompute_nsys` | 29.95% | other 41.88%, attention 23.13%, elementwise 18.56%, copy/memory 7.62%, reduction/norm 4.33%, router/dispatch 2.81%, GEMM 1.67% |

Latest interpretation:

- Switch crossed the 35% MFU target at MBS6, but memory is tight enough that
  MBS7 is not a sensible next first step.
- CUDA graph scope tests at Switch MBS5 did not beat MBS6; the widest tested
  graph scope reached 33.70% MFU.
- DeepSeek GQA remains the efficient DeepSeek-style control. The bottleneck is
  small-kernel, layout, attention, and copy overhead; expert GEMM is not the
  main limiter.
- DeepSeek MLA fused down projection is active. The logs show
  `linear_qkv_down_proj.weight` and `linear_qkv_down_proj.layer_norm_weight`,
  and the recipe uses `FusedMLASelfAttention` when
  `model.mla_down_proj_fusion=true`.
- MLA MBS6 plus `mla_up_proj` recompute is now better than MLA MBS5 because
  recompute unlocks higher MBS, but it is still below GQA.

Next optimization priority:

1. Switch: reduce elementwise/copy/launch overhead before raising MBS further.
2. GQA: test CUDA graph scopes and layout-copy reductions; do not optimize
   expert GEMM first.
3. MLA: focus on RoPE/MLA layout and attention-path fusion. Recompute should
   remain a fit mechanism, not the primary speed knob.

## Follow-Up Update: Stability, Attention Backend, And Nemotron

Result roots:

- Follow-up stamp:
  `outputs/pipeline_runs/h100_single_gpu_ep1_followup_20260601`
- Corrected Nemotron retry:
  `outputs/pipeline_runs/h100_single_gpu_ep1_followup_nemotron_retry2_20260601`
- Switch stability:
  `outputs/pipeline_runs/h100_single_gpu_ep1_switch_mbs6_stability_20260601`

| Family | Variant | Status | MBS | GBS | tok/s | TFLOP/s/GPU | MFU | Max allocated | Max reserved |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nemotron Hybrid MoE | `nemotron_64k_mbs6_router_on_stamp` | ok | 6 | 126 | 74,395 | 517.30 | 68.43% | 65.560 GB | 71.999 GB |
| Switch MoE | `switch_64k_mbs6_gc_ceoff_stability_200` | OOM | 6 | 126 | 57,169 | 226.90 | 30.01% | 82.105 GB | 88.699 GB |
| DeepSeek GQA control | `deepseek_gqa_64k_mbs8_ceoff_stamp` | ok | 8 | 128 | 61,269 | 244.53 | 32.35% | 74.704 GB | 79.157 GB |
| DeepSeek GQA control | `deepseek_gqa_64k_mbs7_attn_cudnn_stamp` | ok | 7 | 126 | 60,367 | 240.13 | 31.76% | 68.705 GB | 71.265 GB |
| DeepSeek GQA control | `deepseek_gqa_64k_mbs7_attn_flash_stamp` | attention backend failed | 7 | 126 | | | | | |
| DeepSeek MLA | `deepseek_mla_64k_mbs6_recompute_attn_cudnn_stamp` | ok | 6 | 126 | 52,852 | 234.10 | 30.97% | 63.775 GB | 65.395 GB |
| DeepSeek MLA | `deepseek_mla_64k_mbs6_recompute_attn_flash_stamp` | attention backend failed | 6 | 126 | | | | | |
| DeepSeek MLA | `deepseek_mla_64k_mbs6_small_latent_no_recompute_stamp` | ok | 6 | 126 | 55,225 | 234.67 | 31.04% | 73.212 GB | 78.721 GB |

Key conclusions:

- Nemotron is now the strongest single-GPU EP1 result by a wide margin. The
  corrected row disables incompatible bias-activation fusion and reaches
  68.43% MFU on the H100 PCIe BF16 denominator with memory headroom.
- Switch MBS6 should not be used as a stable training configuration yet. The
  earlier 35.72% short stamp was a useful upper-bound signal, but the longer
  run OOMed in vocab-parallel cross entropy after memory reached
  82.105 GB allocated and 88.699 GB reserved.
- DeepSeek GQA MBS8 fits, but the gain over MBS7 is small. It remains a
  32%-MFU class configuration until elementwise/layout/copy overhead is
  reduced.
- Forced cuDNN/fused attention is valid for GQA and MLA. Transformer Engine
  logs confirm `DotProductAttention:Running with FusedAttention backend
  (sub-backend 1)`. It does not materially improve throughput over the current
  default.
- Forced flash-only attention is not valid for the current GQA/MLA shapes and
  fails with "No dot product attention backend is available for the provided
  inputs."
- The best MLA throughput so far is the small-latent no-recompute variant at
  31.04% MFU. The recompute variant is still useful as the lower-memory MLA
  option at 30.97% MFU.

Updated ranking for the single-GPU EP1 64k fixture:

1. Nemotron Hybrid MoE MBS6: 68.43% MFU.
2. Switch MoE MBS6 short stamp: 35.72% MFU, but not stable over the longer
   window.
3. DeepSeek GQA MBS8: 32.35% MFU.
4. DeepSeek MLA small-latent no-recompute MBS6: 31.04% MFU.
5. DeepSeek MLA fused-down-proj recompute MBS6: 30.97% MFU.

Recommended next actions:

1. Promote Nemotron as the current reference architecture and run a longer
   stability plus Nsight pass on the corrected MBS6 row.
2. Downgrade Switch MBS6 to a short-run upper bound; use MBS5 or reduce the
   loss/memory footprint before longer Switch runs.
3. Profile the new MLA small-latent no-recompute variant before more MLA
   parameter sweeps.
4. Keep GQA as the DeepSeek training-efficiency control; MBS8 is acceptable,
   but not a breakthrough.
