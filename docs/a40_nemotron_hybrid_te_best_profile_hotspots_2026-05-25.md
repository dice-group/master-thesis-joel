# A40 Nemotron Hybrid TE Best Profile Hotspots - 2026-05-25

This report exports exact kernel and operator names from the targeted A40 profile of the best Nemotron hybrid TE row.
The companion CSVs contain the top `50` Nsight kernels per row and focused PyTorch operator tables.

Use this as the local-efficiency baseline for the Nemotron hybrid architecture before trying larger shapes or distributed variants.

## Immediate Read

- The targeted row is compute-heavy: GEMM is about `49.6%` of GPU kernel time.
- Attention is using a fused cuDNN/SDPA kernel, not the earlier unfused softmax path.
- Copy/memory is low at `5.9%`; elementwise is moderate at `15.8%`.
- Communication is visible at `8.0%`, mostly NCCL reduce-scatter from distributed optimizer/DDP rather than MoE all-to-all.
- The MFU target is met; the next optimization target is reducing elementwise/reduction overhead or testing larger GEMM-rich shapes, not fixing attention.

## nemotron_hybrid_te/600m_active/g3/nemotron_te_600m_g3_mbs2_gbs144_targeted_profile

| category | time_pct | instances |
| --- | --- | --- |
| gemm | 49.614 | 77352 |
| elementwise | 15.837 | 116467 |
| other | 8.82 | 64151 |
| communication | 7.978 | 54 |
| reduction_norm | 6.355 | 79237 |
| copy_memory | 5.868 | 49588 |
| attention | 5.528 | 8176 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | gemm | 12.5 | 21885 | ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nn |
| 2 | gemm | 8.1 | 10941 | ampere_s1688gemm_bf16_128x128_ldg8_stages_32x1_nt |
| 3 | communication | 7.3 | 12 | ncclDevKernel_ReduceScatter_Sum_f32_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>) |
| 4 | gemm | 5.6 | 10880 | ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn |
| 5 | gemm | 5.5 | 5472 | ampere_s1688gemm_bf16_256x128_ldg8_nt |
| 6 | gemm | 5.5 | 8160 | ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn |
| 7 | attention | 4.1 | 2736 | cudnn_generated_fort_native_sdpa_sm80_flash_bprop_wmma_f16_knob_28_64x128x64_1x4x1_kernel0_0 |
| 8 | gemm | 2.9 | 272 | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn |
| 9 | gemm | 2.8 | 274 | ampere_s16816gemm_bf16_256x128_ldg8_stages_32x3_nt |
| 10 | gemm | 2.7 | 274 | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_nn |
| 11 | elementwise | 2.3 | 2992 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::exp_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 12 | elementwise | 2.3 | 3006 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 13 | elementwise | 2.3 | 548 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 14 | elementwise | 2.3 | 272 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::DivFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 15 | elementwise | 2.2 | 5472 | triton_poi_fused_mul_pow_relu_threshold_backward_0 |
