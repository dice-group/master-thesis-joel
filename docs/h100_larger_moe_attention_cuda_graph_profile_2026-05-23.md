# H100 Larger MoE Attention and CUDA Graph Profiling - 2026-05-23

## Very Short Summary

Ran single H100 GPU1, `generic_moe_fair_t15`, `hidden=1536`, `layers=24`, dense FFN `4096`, expert FFN `8192`, `4` experts, `topk=1`, `seq=2048`, FP8 delayed scaling, grouped GEMM, permute fusion, TE CE, residual/norm/rope/softmax fusions.

Best confirmed result after fixing attention, reducing experts, and increasing expert FFN: forced FlashAttention-3 with `hidden=2048`, `layers=20`, dense FFN `8192`, expert FFN `16384`, `2` experts, `MBS=4`, `GBS=64` reached `284.53 TFLOP/s/GPU`, `37.64% MFU`, `25.81k tok/s` on a 40-step clean run.

Main profiler insight: attention is fixed. TE selects `FlashAttention (3.0.0b1)`, and attention is now `7.53%` in the latest best Nsight trace. The remaining wall is not router/dispatch; it is still elementwise/runtime plus FP8 cast/transpose. The current best profile is `torch_elementwise=43.00%`, `te_gemm=34.81%`, `attention=7.53%`, `fp8_cast_transpose=7.03%`, `dispatch_permute+router=2.17%`.

## Latest 37%+ Result

The best single-H100 result is now:

```text
candidate: moe_h2048_l20_e2_mbs4_gbs64_ffn8192_expert16384_fp8_attn_flash
shape:     hidden=2048, layers=20, dense_ffn=8192, expert_ffn=16384
moe:       experts=2, topk=1, EP=1, TP=1, PP=1, CP=1
batch:     seq=2048, MBS=4, GBS=64
precision: bf16 + FP8 delayed scaling, FA3, grouped GEMM, permute fusion, TE CE
result:    284.53 TFLOP/s/GPU, 37.64% MFU, 25806.65 tok/s
memory:    76.05 GB max allocated, 77.65 GB max reserved
```

Clean 40-step log:

```text
outputs/pipeline_runs/h100_larger_moe_single_gpu/moe_h2048_l20_e2_mbs4_gbs64_ffn8192_expert16384_fp8_attn_flash/generic_moe_fair_t15/logs/train_runs/generic_moe_fair_t15/model-4langs-h100-600m-moe-single-gpu-20260524-010657-generic-moe-fair-t15.train.log
```

Nsight artifact:

```text
outputs/pipeline_runs/h100_larger_moe_single_gpu/nsys/h2048_l20_e2_mbs4_ffn8192_expert16384_fp8_attn_flash_12step/
```

Nsight run result under profiler overhead:

```text
287.55 TFLOP/s/GPU, 38.04% MFU, 26494.18 tok/s
```

Previous 33% Nsight phase split:

| Phase | Time % |
|---|---:|
| `torch_elementwise` | 43.00 |
| `te_gemm` | 34.81 |
| `attention` | 7.53 |
| `fp8_cast_transpose` | 7.03 |
| `other` | 3.51 |
| `dispatch_permute` | 1.96 |
| `optimizer` | 1.55 |
| `loss_vocab` | 0.39 |
| `router` | 0.21 |

Top kernel signal:

| Bucket | Top-kernel time % | Main signal |
|---|---:|---|
| copy/fill/cat | 16.0 | BF16 copies, direct copies, fill, cat |
| pointwise mul/add | 16.9 | PyTorch mul/add elementwise kernels |
| activation | 5.5 | GELU forward/backward |
| reductions | 2.0 | PyTorch reductions |
| fp8 cast/transpose | 5.8 | TE cast/transpose kernels in top-k rows |

Quality diagnostic:

- Diagnostic candidate: `moe_h2048_l20_e2_mbs4_gbs64_ffn8192_expert16384_fp8_attn_flash_quality_diag`
- Overrides: `dataset.split='98,2,0'`, `validation.eval_interval=10`, `validation.eval_iters=2`, `model.moe_per_layer_logging=true`
- Train loss: `8.343996 -> 4.296003 -> 3.217666 -> 2.844147` over iterations `5/10/15/20`
- Load-balancing loss: `1.511077 -> 1.818227 -> 1.801777 -> 1.753860`
- Validation PPL: `30.319` at iteration 10; `14.626` final validation-set PPL at iteration 20
- Token drop: no capacity drop path is enabled (`moe_expert_capacity_factor=null`, `moe_pad_expert_input_to_capacity=false`)
- Router entropy and exact per-expert token utilization are not exposed by the current Bridge/MCore logging path; they need explicit router instrumentation.

FP8 cache check:

- Runtime config confirms `fp8_param=True` and `fp8_param_gather=True`.
- MCore TE linear wrappers use `is_first_microbatch` unless `disable_parameter_transpose_cache=True`; this run does not set that disable flag.
- Bridge's full-TE layer wrapper also passes `is_first_microbatch` through to Transformer Engine.
- DDP reports `keep_fp8_transpose_cache=False`; in this non-FSDP single-rank run, the relevant non-graph TE weight-cache path is still the `is_first_microbatch` path. The remaining `fp8_cast_transpose=7.03%` means caching is not eliminating cast/transpose overhead enough for this shape.

Diagnostic log:

```text
outputs/pipeline_runs/h100_larger_moe_single_gpu/moe_h2048_l20_e2_mbs4_gbs64_ffn8192_expert16384_fp8_attn_flash_quality_diag/generic_moe_fair_t15/logs/train_runs/generic_moe_fair_t15/model-4langs-h100-600m-moe-single-gpu-20260524-011334-generic-moe-fair-t15.train.log
```

Interpretation: `l20/e2/expert16384/MBS4` is the best H100 throughput/MFU row so far, but it is close to the single-H100 memory ceiling. The next useful work is elementwise/copy/cast cleanup and explicit router-quality instrumentation, not attention or dispatch.

## Previous 33% Result

The first stable 30%+ single-H100 result was:

```text
candidate: moe_h2048_l24_e2_mbs3_gbs48_ffn8192_expert12288_fp8_attn_flash
shape:     hidden=2048, layers=24, dense_ffn=8192, expert_ffn=12288
moe:       experts=2, topk=1, EP=1, TP=1, PP=1, CP=1
batch:     seq=2048, MBS=3, GBS=48
precision: bf16 + FP8 delayed scaling, FA3, grouped GEMM, permute fusion, TE CE
result:    253.16 TFLOP/s/GPU, 33.49% MFU, 24081.13 tok/s
memory:    66.49 GB max allocated, 67.88 GB max reserved
```

Clean 40-step log:

```text
outputs/pipeline_runs/h100_larger_moe_single_gpu/moe_h2048_l24_e2_mbs3_gbs48_ffn8192_expert12288_fp8_attn_flash/generic_moe_fair_t15/logs/train_runs/generic_moe_fair_t15/model-4langs-h100-600m-moe-single-gpu-20260523-230246-generic-moe-fair-t15.train.log
```

Nsight profile command:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase nsys \
  --candidates moe_h2048_l24_e2_mbs3_gbs48_ffn8192_expert12288_fp8_attn_flash \
  --gpu 1 \
  --train-iters 12 \
  --log-interval 4 \
  --nsys-label h2048_l24_e2_mbs3_ffn8192_expert12288_fp8_attn_flash_12step \
  --force
```

Nsight artifact:

```text
outputs/pipeline_runs/h100_larger_moe_single_gpu/nsys/h2048_l24_e2_mbs3_ffn8192_expert12288_fp8_attn_flash_12step/
```

Nsight run result under profiler overhead:

```text
239.35 TFLOP/s/GPU, 31.66% MFU, 22903.21 tok/s
```

Latest best Nsight phase split:

| Phase | Time % |
|---|---:|
| `torch_elementwise` | 41.49 |
| `te_gemm` | 33.95 |
| `attention` | 8.75 |
| `fp8_cast_transpose` | 6.99 |
| `other` | 4.11 |
| `dispatch_permute` | 2.17 |
| `optimizer` | 1.91 |
| `loss_vocab` | 0.39 |
| `router` | 0.25 |

Approximate top-kernel classification from the best trace:

| Bucket | Approx. top-kernel time % | Main signal |
|---|---:|---|
| pointwise add/mul | 28.1 | PyTorch binary add/mul and fused pointwise kernels |
| copy/fill/cat | 16.9 | BF16 copies, direct copies, fill, cat |
| activation | 4.8 | activation forward/backward |
| reductions | 1.9 | PyTorch reductions |
| norm | 1.0 | norm backward and related kernels |
| fp8 cast/transpose | 6.2 | TE FP8 cast/transpose kernels |

Interpretation: the >30% result came from architecture and memory pressure reduction. Reducing experts from `4` to `2` freed enough optimizer/parameter memory to use a much larger expert FFN (`12288`) while staying well below the H100 memory ceiling. It did not make the profile cleaner: elementwise/runtime is still the largest bucket, and GEMM is still only about one third of traced kernel time.

## Scope

Single-GPU H100 profiling for the larger MoE rows:

- Run id: `generic_moe_fair_t15`
- Initial shape: `hidden=1536`, `layers=24`, dense FFN `4096`, expert FFN `8192`
- Width follow-up: `hidden=2048`, `layers=24`, dense FFN `8192`, expert FFN `12288` attempted first, then expert FFN `8192` memory backoff
- Current winner: `hidden=2048`, `layers=20`, dense FFN `8192`, expert FFN `16384`, `experts=2`, `MBS=4`
- MoE: `num_moe_experts=4`, `topk=1`, `EP=1`, `TP=1`, `PP=1`, `CP=1`
- Batch rows profiled: `seq_length=2048`, `micro_batch_size=3`, `global_batch_size=48`; then `micro_batch_size=4`, `global_batch_size=64`
- Precision: `bf16_with_fp8_delayed_scaling_mixed`
- Fusions: grouped GEMM, MoE permute fusion, bias-dropout fusion, persistent layer norm, RoPE fusion, masked softmax fusion, TE cross entropy, gradient accumulation fusion

## Commands

Attention isolation:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase attention \
  --gpu 1 \
  --train-iters 8 \
  --log-interval 4 \
  --force
```

Successful backend check for the safe-fusion row:

```bash
NVTE_DEBUG=1 NVTE_DEBUG_LEVEL=1 \
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase kernel-fusions \
  --candidates moe_h1536_l24_e4_mbs3_gbs48_fp8_kernel_fusions \
  --output-root outputs/pipeline_runs/h100_larger_moe_attention_debug \
  --gpu 1 \
  --train-iters 4 \
  --log-interval 2 \
  --force
```

CUDA Graph confirmation:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase cuda-graphs \
  --gpu 1 \
  --train-iters 40 \
  --log-interval 5 \
  --force
```

CUDA Graph Nsight:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase nsys \
  --candidates moe_h1536_l24_e4_mbs3_gbs48_fp8_kernel_fusions_cuda_graph_te \
  --gpu 1 \
  --train-iters 30 \
  --log-interval 5 \
  --nsys-label h1536_l24_e4_mbs3_fp8_cuda_graph_te \
  --force
```

MBS4 FA3 clean run:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase attention \
  --candidates moe_h1536_l24_e4_mbs4_gbs64_fp8_attn_flash \
  --gpu 1 \
  --train-iters 40 \
  --log-interval 5 \
  --force
```

MBS4 FA3 Nsight:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase nsys \
  --candidates moe_h1536_l24_e4_mbs4_gbs64_fp8_attn_flash \
  --gpu 1 \
  --train-iters 12 \
  --log-interval 4 \
  --nsys-label h1536_l24_e4_mbs4_fp8_attn_flash_12step \
  --force
```

h2048 width-first sweep:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase attention \
  --candidates \
    moe_h2048_l24_e4_mbs2_gbs32_ffn8192_expert12288_fp8_attn_flash \
    moe_h2048_l24_e4_mbs3_gbs48_ffn8192_expert12288_fp8_attn_flash \
    moe_h2048_l24_e4_mbs4_gbs64_ffn8192_expert12288_fp8_attn_flash \
  --gpu 1 \
  --train-iters 12 \
  --log-interval 4 \
  --force
```

h2048 memory backoff:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase attention \
  --candidates moe_h2048_l24_e4_mbs3_gbs48_ffn8192_expert8192_fp8_attn_flash \
  --gpu 1 \
  --train-iters 40 \
  --log-interval 5 \
  --force
```

h2048 memory-backoff Nsight:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase nsys \
  --candidates moe_h2048_l24_e4_mbs3_gbs48_ffn8192_expert8192_fp8_attn_flash \
  --gpu 1 \
  --train-iters 12 \
  --log-interval 4 \
  --nsys-label h2048_l24_e4_mbs3_ffn8192_expert8192_fp8_attn_flash_12step \
  --force
```

## Attention Backend Findings

The successful `attention_backend=auto` safe-fusion row selects unfused attention:

```text
INFO:DotProductAttention:Running with UnfusedDotProductAttention backend
```

Artifact:

```text
outputs/pipeline_runs/h100_larger_moe_attention_debug/moe_h1536_l24_e4_mbs3_gbs48_fp8_kernel_fusions/generic_moe_fair_t15/logs/train_runs/generic_moe_fair_t15/model-4langs-h100-600m-moe-single-gpu-20260523-191823-generic-moe-fair-t15.train.log
```

Forced TE fused attention is selected, but fails inside TE fused attention:

```text
INFO:DotProductAttention:Running with FusedAttention backend (sub-backend 1)
RuntimeError: Multiple libcudart libraries found: libcudart.so.12 and libcudart.so.13
```

This happened for both:

- `moe_h1536_l24_e4_mbs3_gbs48_fp8_attn_auto_no_unfused`
- `moe_h1536_l24_e4_mbs3_gbs48_fp8_attn_fused`

Forced FlashAttention is unavailable:

```text
flash_attn_version: not installed
flash_attn_3_version: not installed
Available backends = {FlashAttention=False, FusedAttention=False, UnfusedDotProductAttention=False}
Selected backend = NoBackend
ValueError: No dot product attention backend is available for the provided inputs.
```

Conclusion: the current attention wall is unfused attention. Dispatch/router is not the bottleneck.

Update after local FA3 install:

- Installed a local non-sudo FlashAttention-3 Hopper build in `bridge-train`.
- Full FA3 build failed on `hdimdiff` kernels with `nvcc` exit code `255`.
- Narrow FA3 build succeeded with SM90, BF16, head_dim 64, equal-head-dim forward, backward, plus the BF16 hdim64x512 symbol required by `flash_api.cpp`.
- Added the expected `flash_attn_3.flash_attn_interface` namespace shim in the conda site-packages directory.

Confirmed backend:

```text
flash_attn_3_version: '3.0.0b1'
Available backends = {FlashAttention=True (3.0.0b1), FusedAttention=False, UnfusedDotProductAttention=False}
Selected backend = FlashAttention (3.0.0b1)
INFO:DotProductAttention:Running with FlashAttention backend (version 3.0.0b1)
```

Artifact:

```text
outputs/pipeline_runs/h100_larger_moe_single_gpu/moe_h1536_l24_e4_mbs3_gbs48_fp8_attn_flash/generic_moe_fair_t15/logs/train_runs/generic_moe_fair_t15/model-4langs-h100-600m-moe-single-gpu-20260523-195813-generic-moe-fair-t15.train.log
```

## Throughput Results

| Candidate | Steps counted | Median step ms | Median tok/s | TFLOP/s/GPU | MFU vs 756 TFLOP/s |
|---|---:|---:|---:|---:|---:|
| `moe_h1536_l24_e4_mbs3_gbs48_fp8_kernel_fusions` | 7 | 4439.8 | 22141.54 | 126.56 | 16.74% |
| `moe_h1536_l24_e4_mbs3_gbs48_fp8_kernel_fusions_cuda_graph_te` | 7 | 4408.5 | 22298.74 | 128.06 | 16.94% |
| `moe_h1536_l24_e4_mbs3_gbs48_fp8_attn_flash` | 7 | 3430.8 | 28653.38 | 165.17 | 21.85% |
| `moe_h1536_l24_e4_mbs4_gbs64_fp8_attn_flash` | 7 | 3817.5 | 34334.51 | 195.86 | 25.91% |
| `moe_h2048_l24_e4_mbs2_gbs32_ffn8192_expert8192_fp8_attn_flash` | 2 | 3182.55 | 20592.29 | 165.50 | 21.89% |
| `moe_h2048_l24_e4_mbs3_gbs48_ffn8192_expert8192_fp8_attn_flash` | 7 | 3859.4 | 25471.32 | 206.77 | 27.35% |
| `moe_h2048_l24_e4_mbs4_gbs64_ffn8192_expert8192_fp8_attn_flash_recompute_moe` | 7 | 5454.4 | 24030.51 | 194.51 | 25.73% |
| `moe_h2048_l22_e4_mbs4_gbs64_ffn8192_expert8192_fp8_attn_flash` | 7 | 4067.1 | 32227.39 | 242.89 | 32.13% |
| `moe_h2048_l20_e4_mbs4_gbs64_ffn8192_expert8192_fp8_attn_flash` | 7 | 3607.1 | 36337.22 | 247.73 | 32.77% |
| `moe_h2048_l24_e2_mbs3_gbs48_ffn8192_expert12288_fp8_attn_flash` | 7 | 4082.2 | 24081.13 | 253.16 | 33.49% |
| `moe_h2048_l20_e2_mbs4_gbs64_ffn8192_expert14336_fp8_attn_flash` | 7 | 4711.1 | 27821.95 | 279.07 | 36.91% |
| `moe_h2048_l20_e2_mbs4_gbs64_ffn8192_expert16384_fp8_attn_flash` | 7 | 5079.0 | 25806.65 | 284.53 | 37.64% |

Short backend smoke for FA3 reached `188.8 TFLOP/s/GPU`, `24.97% MFU`, but that was based on only one counted interval and should not be treated as the stable result.

Short architecture sweep signals before the longer confirmations:

| Candidate | Steps counted | TFLOP/s/GPU | MFU | Fit result |
|---|---:|---:|---:|---|
| `moe_h2048_l22_e4_mbs4_gbs64_ffn8192_expert8192_fp8_attn_flash` | 2 | 253.80 | 33.57% | fit |
| `moe_h2048_l20_e4_mbs4_gbs64_ffn8192_expert8192_fp8_attn_flash` | 2 | 255.20 | 33.76% | fit |
| `moe_h2048_l24_e3_mbs3_gbs48_ffn8192_expert10240_fp8_attn_flash` | 2 | 240.55 | 31.82% | fit |
| `moe_h2048_l24_e2_mbs3_gbs48_ffn8192_expert12288_fp8_attn_flash` | 2 | 262.20 | 34.68% | fit |
| `moe_h2048_l24_e2_mbs3_gbs48_ffn8192_expert13312_fp8_attn_flash` | 2 | 270.00 | 35.71% | fit |
| `moe_h2048_l20_e2_mbs4_gbs64_ffn8192_expert12288_fp8_attn_flash` | 2 | 284.45 | 37.63% | fit |
| `moe_h2048_l24_e2_mbs3_gbs48_ffn9216_expert12288_fp8_attn_flash` | 2 | 258.95 | 34.25% | fit |
| `moe_h2048_l24_e2_mbs3_gbs48_ffn8192_expert14336_fp8_attn_flash` | 2 | 273.10 | 36.12% | fit |
| `moe_h2048_l20_e2_mbs4_gbs64_ffn8192_expert13312_fp8_attn_flash` | 2 | 286.70 | 37.92% | fit |
| `moe_h2048_l20_e2_mbs4_gbs64_ffn8192_expert14336_fp8_attn_flash` | 2 | 288.50 | 38.16% | fit |
| `moe_h2048_l20_e2_mbs4_gbs64_ffn8192_expert16384_fp8_attn_flash` | 2 | 294.35 | 38.94% | fit |

CUDA Graphs captured 24 graphable layers and ran correctly without Nsight:

```text
INFO:megatron.core.transformer.cuda_graphs:Rank 0: 24 graphable layers.
INFO:megatron.core.transformer.cuda_graphs:Start CUDA Graphs capture...
INFO:megatron.core.transformer.cuda_graphs:Time spent in CUDA Graphs capture on rank 0: 1.177783727645874s
```

The confirmed gain is small: about `+1.50 TFLOP/s/GPU` and `+0.20 MFU points`.

## Nsight Phase Split

Safe-fusion baseline:

| Phase | Time % |
|---|---:|
| `te_gemm` | 41.48 |
| `torch_elementwise` | 28.56 |
| `attention` | 18.38 |
| `fp8_cast_transpose` | 4.62 |
| `other` | 3.08 |
| `dispatch_permute` | 1.67 |
| `optimizer` | 1.63 |
| `loss_vocab` | 0.35 |
| `router` | 0.24 |

CUDA Graph trace:

| Phase | Time % |
|---|---:|
| `te_gemm` | 38.18 |
| `torch_elementwise` | 36.98 |
| `attention` | 11.60 |
| `fp8_cast_transpose` | 5.44 |
| `other` | 2.80 |
| `dispatch_permute` | 2.77 |
| `optimizer` | 1.67 |
| `loss_vocab` | 0.40 |
| `router` | 0.16 |

Nsight CUDA Graph artifact:

```text
outputs/pipeline_runs/h100_larger_moe_single_gpu/nsys/h1536_l24_e4_mbs3_fp8_cuda_graph_te/
```

The traced graph run segfaulted around iteration 15 under Nsight, but the `.nsys-rep`, kernel summary, phase summary, and recommendations were generated. The non-Nsight 40-step graph run completed successfully.

FlashAttention-3 clean trace:

| Phase | Time % |
|---|---:|
| `torch_elementwise` | 42.12 |
| `te_gemm` | 30.47 |
| `attention` | 9.37 |
| `fp8_cast_transpose` | 7.19 |
| `other` | 4.88 |
| `optimizer` | 2.59 |
| `dispatch_permute` | 2.44 |
| `loss_vocab` | 0.56 |
| `router` | 0.39 |

Clean Nsight artifact:

```text
outputs/pipeline_runs/h100_larger_moe_single_gpu/nsys/h1536_l24_e4_mbs3_fp8_attn_flash_12step/
```

The longer 30-step Nsight run generated a profile but segfaulted at iteration 15 under Nsight. The clean 12-step Nsight run completed successfully and is the preferred attention-fixed profile artifact.

FlashAttention-3 `MBS=4` trace:

| Phase | Time % |
|---|---:|
| `torch_elementwise` | 42.70 |
| `te_gemm` | 29.99 |
| `attention` | 9.68 |
| `fp8_cast_transpose` | 7.23 |
| `other` | 4.95 |
| `dispatch_permute` | 2.47 |
| `optimizer` | 2.03 |
| `loss_vocab` | 0.58 |
| `router` | 0.38 |

MBS4 clean Nsight artifact:

```text
outputs/pipeline_runs/h100_larger_moe_single_gpu/nsys/h1536_l24_e4_mbs4_fp8_attn_flash_12step/
```

The top-kernel elementwise classification from `kernel_summary.csv` is approximate because the saved kernel summary is top-k only, but the signal is clear:

| Bucket | Approx. top-kernel time % | Main kernel names |
|---|---:|---|
| pointwise add/mul | 26.7 | PyTorch `BinaryFunctor<MulFunctor>`, BF16/FP32 add, `triton_poi_fused_add_0` |
| copy/fill/cat | 17.6 | `bfloat16_copy_kernel`, `direct_copy_kernel_cuda`, `FillFunctor<int/float>`, `CatArrayBatchedCopy` |
| activation | 4.7 | GELU forward/backward |
| reductions | 2.0 | PyTorch sum reduction |
| norm/rope | 2.8 | TE layernorm backward, fused RoPE forward/backward |

Separate non-`torch_elementwise` buckets remain:

- `fp8_cast_transpose`: `7.23%`
- `optimizer`: `2.03%`
- `loss_vocab`: `0.58%`
- `dispatch_permute + router`: `2.85%`

FlashAttention-3 h2048 memory-backoff trace:

| Phase | Time % |
|---|---:|
| `torch_elementwise` | 38.53 |
| `te_gemm` | 33.30 |
| `attention` | 10.30 |
| `fp8_cast_transpose` | 6.54 |
| `other` | 4.98 |
| `optimizer` | 2.95 |
| `dispatch_permute` | 2.62 |
| `loss_vocab` | 0.47 |
| `router` | 0.32 |

h2048 clean Nsight artifact:

```text
outputs/pipeline_runs/h100_larger_moe_single_gpu/nsys/h2048_l24_e4_mbs3_ffn8192_expert8192_fp8_attn_flash_12step/
```

Top-kernel classification for the h2048 trace remains dominated by the same buckets:

| Bucket | Approx. top-kernel time % | Main kernel names |
|---|---:|---|
| pointwise add/mul | 26.2 | PyTorch `BinaryFunctor<MulFunctor>`, BF16/FP32 add, `triton_poi_fused_add_0` |
| copy/fill/cat | 16.8 | `bfloat16_copy_kernel`, `direct_copy_kernel_cuda`, `FillFunctor<int/float>`, `CatArrayBatchedCopy` |
| activation | 3.7 | GELU forward/backward |
| reductions | 1.7 | PyTorch sum reduction |
| norm/rope | 3.0 | TE layernorm backward, fused RoPE forward/backward |

Width-first fit outcome:

- `hidden=2048`, dense FFN `8192`, expert FFN `12288`, `MBS=2/3/4`: all OOM during optimizer-state allocation after FA3 selected. The MBS2 failure had about `77.56 GiB` already in use and failed on another `96 MiB` allocation.
- `hidden=2048`, dense FFN `8192`, expert FFN `8192`, `MBS=2`: fits but only `21.89% MFU`.
- `hidden=2048`, dense FFN `8192`, expert FFN `8192`, `MBS=3`: fits at `27.35% MFU`, but uses `77.848 GB` max allocated and `78.746 GB` max reserved.
- `hidden=2048`, dense FFN `8192`, expert FFN `8192`, `MBS=4`: OOM after FA3 selected, failing on a `1000 MiB` matmul allocation.
- `hidden=2048`, dense FFN `8192`, expert FFN `8192`, `MBS=4`, selective `moe` recompute: fits but slows to `25.73% MFU`; recompute saved memory but the compute cost was too high for this target.
- `hidden=2048`, `layers=22`, `experts=4`, expert FFN `8192`, `MBS=4`: fits and reaches `32.13% MFU`.
- `hidden=2048`, `layers=20`, `experts=4`, expert FFN `8192`, `MBS=4`: fits and reaches `32.77% MFU`.
- `hidden=2048`, `layers=24`, `experts=4`, expert FFN `9216/10240/11264`, `MBS=3`: OOM near the single-H100 memory ceiling.
- `hidden=2048`, `layers=24`, `experts=3`, expert FFN `12288`, `MBS=3`: OOM.
- `hidden=2048`, `layers=24`, `experts=2`, expert FFN `12288`, `MBS=3`: fits and reaches `33.49% MFU`.
- `hidden=2048`, `layers=24`, `experts=2`, expert FFN `14336`, `MBS=3`: fits at `75.42 GB` allocated and reaches `36.12% MFU` on the quick probe.
- `hidden=2048`, `layers=20`, `experts=2`, expert FFN `12288/13312/14336/16384`, `MBS=4`: all fit; `expert16384` is the current best confirmed row at `37.64% MFU`.

## Current Interpretation

- Best confirmed row is now forced FlashAttention-3 with h2048/l20/e2/expert16384/MBS4: `37.64% MFU`.
- Attention is no longer the main wall: `18.38% -> 7.53%`.
- Fused cuDNN/TE attention is blocked by mixed CUDA runtime loading, not by model configuration.
- CUDA Graphs are not the main lever for this shape; the measured gain was only `+0.20` MFU points before the attention fix.
- The current main wall is elementwise/runtime overhead: pointwise mul/add, BF16 copies, direct copies, fill/cat kernels, GELU/GELU backward, reductions, FP8 cast/transpose, and similar fine-grained kernels.
- FP8 setup is partially correct: `mixed_precision=bf16_with_fp8_delayed_scaling_mixed` sets `fp8_param_gather=True`, and the final command overrides set `model.gradient_accumulation_fusion=true`.
- FP8 cast/transpose is still non-trivial at `7.03%` in the best trace; the Megatron CUDA Graph path has explicit `fp8_weight_caching=True`, but the best run intentionally kept `model.cuda_graph_impl=none` to isolate architecture.
- Reducing expert count is now proven useful on one GPU: it reduces parameter/optimizer memory enough to allow larger expert GEMMs and MBS4, giving higher MFU than trying to keep `4` experts at the memory ceiling.
- Quality is only smoke-validated so far: the diagnostic run gives a falling train loss and final validation PPL `14.63` on the tiny fixture split, but exact expert utilization and router entropy still require explicit router instrumentation.

## Next Experiments

1. Reduce the top `torch_elementwise` kernels: pointwise mul/add, BF16/direct copies, fill/cat kernels, GELU/GELU backward, reductions, and residual/cast paths.
2. Keep FA3 enabled for this shape; do not go back to unfused attention.
3. Treat TE fused attention as optional until the CUDA 12/13 runtime-mixing issue is solved.
4. Add router-quality instrumentation for per-expert token counts, entropy, and actual drop counters before treating the `e2` architecture as quality-safe.
5. Use h2048/l20/e2/expert16384/MBS4 as the single-H100 MFU winner; use h2048/l20/e4/MBS4 as the higher-expert-count sanity comparator.
