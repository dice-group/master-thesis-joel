# H100 Larger MoE Elementwise Profile - 2026-05-23

## Nsight Baseline

Profile:
`outputs/pipeline_runs/h100_larger_moe_single_gpu/nsys/h1536_l24_e4_mbs3_fp8_top_elementwise`

The 30-step Nsight target collected about 10 training iterations and then
segfaulted under Nsight tracing, but the report was generated and contains
usable CUDA kernel statistics.

| Phase | Share |
|---|---:|
| torch_elementwise | 41.13% |
| te_gemm | 34.09% |
| attention | 15.87% |
| fp8_cast_transpose | 3.98% |
| dispatch_permute | 1.96% |
| other | 1.47% |
| optimizer | 1.28% |
| router | 0.22% |

## Top 30 Torch Elementwise Kernels

| # | Share | Class | Calls | Avg ns | Kernel |
|---:|---:|---|---:|---:|---|
| 1 | 6.10% | casts/copies | 40318 | 45216 | `CUDAFunctor_add<float>` unrolled elementwise |
| 2 | 3.50% | fills/masks | 10530 | 99963 | `FillFunctor<int>` vectorized elementwise |
| 3 | 3.10% | casts/copies | 21468 | 42775 | `bfloat16_copy_kernel_cuda` |
| 4 | 2.60% | casts/copies | 5118 | 150542 | float `MulFunctor` unrolled elementwise |
| 5 | 2.40% | residual/arithmetic | 5117 | 139204 | float `MulFunctor` elementwise |
| 6 | 2.10% | casts/copies | 7757 | 81673 | direct copy unrolled elementwise |
| 7 | 2.10% | casts/copies | 5107 | 122236 | float `MulFunctor` nocast elementwise |
| 8 | 1.80% | casts/copies | 20468 | 26573 | BF16 `MulFunctor` nocast elementwise |
| 9 | 1.80% | residual/arithmetic | 25572 | 20357 | BF16 `CUDAFunctor_add` |
| 10 | 1.40% | activation | 2501 | 164131 | GELU backward |
| 11 | 1.30% | concat/copy | 10234 | 39115 | `CatArrayBatchedCopy` |
| 12 | 1.30% | CE/softmax | 109 | 3561971 | `triton_red_fused_exp_sub_sum_2` |
| 13 | 1.30% | casts/copies | 13299 | 29019 | direct copy nocast elementwise |
| 14 | 1.10% | concat/copy | 7734 | 43677 | `CatArrayBatchedCopy_contig` |
| 15 | 1.10% | reductions | 7953 | 39310 | float reduce kernel |
| 16 | 1.00% | activation | 2617 | 115204 | GELU forward |
| 17 | 0.80% | casts/copies | 105 | 2188404 | `triton_poi_fused__to_copy_mul_2` |
| 18 | 0.70% | reductions | 2500 | 83237 | BF16 reduce kernel |
| 19 | 0.60% | residual/arithmetic | 109 | 1747323 | `triton_poi_fused_div_1` |
| 20 | 0.60% | casts/copies | 105 | 1699409 | `triton_poi_fused__to_copy_index_index_put_rsub_sub_0` |
| 21 | 0.50% | fills/masks | 15384 | 10411 | BF16 fill kernel |
| 22 | 0.50% | casts/copies | 109 | 1371199 | `triton_red_fused__to_copy_max_0` |
| 23 | 0.40% | casts/copies | 10234 | 11309 | neg/copy nocast elementwise |
| 24 | 0.40% | casts/copies | 2500 | 44381 | BF16 add nocast elementwise |
| 25 | 0.30% | reductions | 2500 | 34902 | BF16 reduce kernel |
| 26 | 0.20% | fills/masks | 19412 | 3762 | float fill kernel |
| 27 | 0.20% | residual/arithmetic | 5000 | 13956 | BF16 unary/mul vectorized elementwise |
| 28 | 0.20% | residual/arithmetic | 5234 | 11524 | int add-in-place vectorized elementwise |
| 29 | 0.20% | misc | 5234 | 11456 | scalar compare vectorized elementwise |
| 30 | 0.10% | reductions | 5234 | 8456 | long reduce kernel |

## Top-5 Interpretation

The top five are not MoE dispatch. They are residual/add/mul/copy/fill style
PyTorch elementwise kernels. The immediate target should be fused transformer
kernel paths, not router or dispatcher tuning.

`bias_activation_fusion=true` was tested and rejected by Megatron validation:
the Generic MoE recipe uses GELU without linear bias, and MCore requires
`add_bias_linear=true` for that fusion. Enabling linear bias would change the
architecture, so it should not be part of the comparable architecture sweep.

## Safe Fusion Probe

Candidate:
`moe_h1536_l24_e4_mbs3_gbs48_fp8_kernel_fusions`

Enabled:

- `model.bias_dropout_fusion=true`
- `model.persist_layer_norm=true`
- `model.apply_rope_fusion=true`
- `model.masked_softmax_fusion=true`
- `model.cross_entropy_fusion_impl=te`
- `model.gradient_accumulation_fusion=true`
- `model.attention_backend=auto`

Kept disabled:

- `model.bias_activation_fusion=false`
- `model.moe_router_fusion=false`

Clean 40-step result:

- 126.56 TFLOP/s/GPU
- 16.74% MFU
- 22,141.54 tok/s
- 73.648 GB max allocated
- 74.805 GB max reserved

This is a clear improvement over the previous confirmed baseline:
113.47 TFLOP/s/GPU, 15.01% MFU, 76.590 GB max allocated.

## Fused Nsight Result

Profile:
`outputs/pipeline_runs/h100_larger_moe_single_gpu/nsys/h1536_l24_e4_mbs3_fp8_kernel_fusions`

| Phase | Baseline | Safe fusions | Change |
|---|---:|---:|---:|
| torch_elementwise | 41.13% | 28.56% | -12.57 pp |
| te_gemm | 34.09% | 41.48% | +7.39 pp |
| attention | 15.87% | 18.38% | +2.51 pp |
| fp8_cast_transpose | 3.98% | 4.62% | +0.64 pp |
| dispatch_permute | 1.96% | 1.67% | -0.29 pp |
| optimizer | 1.28% | 1.63% | +0.35 pp |
| router | 0.22% | 0.24% | +0.02 pp |

The safe fusions successfully attacked the main bottleneck: elementwise/runtime
fell from 41.13% to 28.56%, and GEMM rose from 34.09% to 41.48%. The next
target is attention, now 18.38% under Nsight.

## Next Actions

1. Keep `moe_h1536_l24_e4_mbs3_gbs48_fp8_kernel_fusions` as the current best
   single-H100 row.
2. Split attention backend tests next:
   `attention_backend=auto`, `fused`, and `flash` as isolated candidates.
3. Do not chase MoE dispatch/router yet; they remain below 2%.
4. Do not enable `bias_activation_fusion` unless changing the architecture to
   `add_bias_linear=true` is acceptable.
