# A40 MLA Attention Backend Ablation Hotspots - 2026-05-24

This report exports exact kernel and operator names from the A40 MLA attention
backend ablation profiles.
The companion CSVs contain the top `50` Nsight kernels per row and focused PyTorch operator tables.

Use this as the local-efficiency baseline for TE-backed MLA before tuning
expert-parallel communication.

## Immediate Read

- The study-local DeepSeek MLA baseline is led by `masked_fill`, BF16/direct copy kernels, and unfused CUDA softmax forward/backward.
- TE-backed DeepSeek/Kimi MLA replaces the unfused softmax path with cuDNN SDPA kernels and lifts MLA to GQA-control throughput.
- DeepSeek MLA TE auto/fused reduces copy/memory share from about 23% to about 15%, raises GEMM share from about 21% to about 29.5%, and drops attention share from about 14% to about 5.6%.
- Flash-only and RoPE-fused rows failed early and should not be used for kernel-mix comparison.

## moe_ep1_mla_attention_backend_ablation/deepseek_v3_gqa_moe_control/300m/g3/deepseek_gqa_control_repeat_mbs8

| category | time_pct | instances |
| --- | --- | --- |
| elementwise | 38.896 | 1441237 |
| gemm | 28.213 | 1183822 |
| copy_memory | 14.597 | 572719 |
| reduction_norm | 7.927 | 323648 |
| attention | 5.651 | 55296 |
| other | 1.972 | 237312 |
| moe_router_dispatch | 1.499 | 194092 |
| communication | 1.246 | 1266 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | elementwise | 6.9 | 25347 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 2 | elementwise | 6.6 | 4608 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::exp_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 3 | elementwise | 6.5 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 4 | elementwise | 6.5 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::DivFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 5 | copy_memory | 5.8 | 164144 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 6 | copy_memory | 5.4 | 64700 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7) |
| 7 | gemm | 5.2 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(T1::Params) |
| 8 | attention | 4.3 | 18432 | cudnn_generated_fort_native_sdpa_sm80_flash_bprop_wmma_f16_knob_28_64x128x64_1x4x1_kernel0_0 |
| 9 | elementwise | 3.8 | 241920 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 10 | gemm | 3.8 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_nn_align8>(T1::Params) |
| 11 | gemm | 3.6 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_128x256_32x3_nt_align8>(T1::Params) |
| 12 | reduction_norm | 3.3 | 48896 | void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::func_wrapper_t<float, at::native::sum_functor<float, float, float>::operator ()(at::TensorIterator &)::[lambda(float, float) (instance 1)]>, unsigned int, float, (int)4, (int)4>>(T3) |
| 13 | reduction_norm | 3.0 | 4608 | void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MaxOps<float>, unsigned int, float, (int)4, (int)4>>(T3) |
| 14 | elementwise | 2.3 | 110592 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10::BFloat16, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 15 | gemm | 2.0 | 162241 | ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn |

## moe_ep1_mla_attention_backend_ablation/deepseek_v3_mla_moe/300m/g3/deepseek_mla_local_baseline_repeat_mbs8

| category | time_pct | instances |
| --- | --- | --- |
| elementwise | 37.017 | 2921393 |
| copy_memory | 23.096 | 1439648 |
| gemm | 21.118 | 1744466 |
| attention | 13.957 | 36864 |
| reduction_norm | 2.8 | 323379 |
| communication | 0.905 | 1266 |
| moe_router_dispatch | 0.638 | 194025 |
| other | 0.47 | 218880 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | elementwise | 12.6 | 36864 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::<unnamed>::masked_fill_kernel(at::TensorIterator &, const c10::Scalar &)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float, bool) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 2 | copy_memory | 10.6 | 460150 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 3 | copy_memory | 10.5 | 230343 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7) |
| 4 | elementwise | 8.4 | 48480 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 5 | attention | 8.2 | 18432 | void at::native::<unnamed>::cunn_SoftMaxBackwardSmem<(int)4, float, float, float, at::native::<unnamed>::SoftMaxBackwardEpilogue>(T2 *, const T4 *, const T4 *, long) |
| 6 | attention | 5.8 | 18432 | void <unnamed>::softmax_warp_forward<float, float, float, (int)11, (bool)0, (bool)0>(T2 *, const T1 *, int, int, int, const bool *, int, bool) |
| 7 | gemm | 3.9 | 36864 | void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_tn_align8>(T1::Params) |
| 8 | gemm | 3.0 | 37053 | ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_nn |
| 9 | elementwise | 2.9 | 154147 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 10 | elementwise | 2.7 | 4608 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::exp_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 11 | elementwise | 2.7 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 12 | elementwise | 2.7 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::DivFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 13 | gemm | 2.2 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(T1::Params) |
| 14 | gemm | 1.6 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_nn_align8>(T1::Params) |
| 15 | gemm | 1.5 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_128x256_32x3_nt_align8>(T1::Params) |

## moe_ep1_mla_attention_backend_ablation/deepseek_v3_mla_moe_te/300m/g3/deepseek_mla_te_auto_mbs8

| category | time_pct | instances |
| --- | --- | --- |
| elementwise | 36.866 | 1578322 |
| gemm | 29.508 | 1419400 |
| copy_memory | 15.027 | 758692 |
| reduction_norm | 7.688 | 305216 |
| attention | 5.625 | 55296 |
| other | 1.973 | 237312 |
| communication | 1.771 | 1266 |
| moe_router_dispatch | 1.541 | 194014 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | elementwise | 7.0 | 25392 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 2 | elementwise | 6.6 | 4608 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::exp_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 3 | elementwise | 6.5 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 4 | elementwise | 6.5 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::DivFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 5 | copy_memory | 5.9 | 165728 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 6 | copy_memory | 5.5 | 64724 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7) |
| 7 | gemm | 5.2 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(T1::Params) |
| 8 | attention | 4.3 | 18432 | cudnn_generated_fort_native_sdpa_sm80_flash_bprop_wmma_f16_knob_28_64x128x64_1x4x1_kernel0_0 |
| 9 | gemm | 3.8 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_nn_align8>(T1::Params) |
| 10 | gemm | 3.5 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_128x256_32x3_nt_align8>(T1::Params) |
| 11 | reduction_norm | 3.3 | 48896 | void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::func_wrapper_t<float, at::native::sum_functor<float, float, float>::operator ()(at::TensorIterator &)::[lambda(float, float) (instance 1)]>, unsigned int, float, (int)4, (int)4>>(T3) |
| 12 | reduction_norm | 3.0 | 4608 | void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MaxOps<float>, unsigned int, float, (int)4, (int)4>>(T3) |
| 13 | elementwise | 3.0 | 297216 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 14 | elementwise | 2.4 | 110592 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10::BFloat16, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 15 | gemm | 1.9 | 195568 | ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn |

## moe_ep1_mla_attention_backend_ablation/deepseek_v3_mla_moe_te/300m/g3/deepseek_mla_te_flash_mbs8

| category | time_pct | instances |
| --- | --- | --- |
| communication | 98.926 | 60 |
| elementwise | 0.796 | 1683 |
| copy_memory | 0.205 | 380 |
| gemm | 0.058 | 12 |
| reduction_norm | 0.015 | 3 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | communication | 98.1 | 39 | ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>) |
| 2 | communication | 0.8 | 15 | ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>) |
| 3 | elementwise | 0.3 | 99 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::FillFunctor<float>, std::array<char *, (unsigned long)1>>(int, T2, T3) |
| 4 | elementwise | 0.3 | 579 | void at::native::<unnamed>::distribution_elementwise_grid_stride_kernel<float, (int)4, void at::native::templates::cuda::normal_and_transform<c10::BFloat16, float, at::CUDAGeneratorImpl *, void at::native::templates::cuda::normal_kernel<at::CUDAGeneratorImpl *>(const at::TensorBase &, double, double, T1)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 4)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, T3, T4)::[lambda(curandStatePhilox4_32_10 *) (instance 2)], void at::native::<unnamed>::distribution_nullary_kernel<c10::BFloat16, float, float4, at::CUDAGeneratorImpl *, void at::native::templates::cuda::normal_and_transform<c10::BFloat16, float, at::CUDAGeneratorImpl *, void at::native::templates::cuda::normal_kernel<at::CUDAGeneratorImpl *>(const at::TensorBase &, double, double, T1)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 4)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, T3, T4)::[lambda(curandStatePhilox4_32_10 *) (instance 2)], void at::native::templates::cuda::normal_kernel<at::CUDAGeneratorImpl *>(const at::TensorBase &, double, double, T1)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 4)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, T4, const T5 &, T6)::[lambda(int, float) (instance 1)]>(long, at::PhiloxCudaState, T3, T4) |
| 5 | copy_memory | 0.1 | 212 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7) |
| 6 | elementwise | 0.1 | 54 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::FillFunctor<c10::BFloat16>, std::array<char *, (unsigned long)1>>(int, T2, T3) |
| 7 | copy_memory | 0.1 | 18 | void at::native::<unnamed>::CatArrayBatchedCopy<at::native::<unnamed>::OpaqueType<(unsigned int)2>, unsigned int, (int)4, (int)64, (int)64>(T1 *, at::native::<unnamed>::CatArrInputTensorMetadata<T1, T2, T4, T5>, at::native::<unnamed>::TensorSizeStride<T2, (unsigned int)4>, int, T2) |
| 8 | copy_memory | 0.0 | 9 | void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 12)]::operator ()() const::[lambda(c10::BFloat16) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 9 | communication | 0.0 | 3 | ncclDevKernel_Broadcast_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>) |
| 10 | gemm | 0.0 | 6 | ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn |
| 11 | communication | 0.0 | 3 | ncclDevKernel_AllReduce_Sum_f64_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>) |
| 12 | elementwise | 0.0 | 156 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::AUnaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 13 | elementwise | 0.0 | 72 | void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl<at::native::<unnamed>::pow_tensor_tensor_kernel(at::TensorIteratorBase &)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float, float) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 14 | reduction_norm | 0.0 | 3 | void transformer_engine::normalization::rmsnorm_fwd_tuned_kernel<transformer_engine::normalization::Kernel_traits<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, unsigned int, (unsigned int)512, (unsigned int)1, (unsigned int)4, (unsigned int)1, (unsigned int)16, transformer_engine::normalization::Kernel_traits_base<(unsigned int)512, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, unsigned int, (unsigned int)128>>>(transformer_engine::normalization::ForwardKernelParams) |
| 15 | copy_memory | 0.0 | 108 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |

## moe_ep1_mla_attention_backend_ablation/deepseek_v3_mla_moe_te/300m/g3/deepseek_mla_te_fused_mbs8

| category | time_pct | instances |
| --- | --- | --- |
| elementwise | 36.778 | 1578320 |
| gemm | 29.588 | 1419075 |
| copy_memory | 14.994 | 758692 |
| reduction_norm | 7.67 | 305216 |
| attention | 5.656 | 55296 |
| other | 1.972 | 237312 |
| communication | 1.804 | 1266 |
| moe_router_dispatch | 1.539 | 194013 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | elementwise | 6.9 | 25392 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 2 | elementwise | 6.6 | 4608 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::exp_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 3 | elementwise | 6.5 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 4 | elementwise | 6.5 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::DivFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 5 | copy_memory | 5.9 | 165728 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 6 | copy_memory | 5.5 | 64724 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7) |
| 7 | gemm | 5.2 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(T1::Params) |
| 8 | attention | 4.3 | 18432 | cudnn_generated_fort_native_sdpa_sm80_flash_bprop_wmma_f16_knob_28_64x128x64_1x4x1_kernel0_0 |
| 9 | gemm | 3.8 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_nn_align8>(T1::Params) |
| 10 | gemm | 3.5 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_128x256_32x3_nt_align8>(T1::Params) |
| 11 | reduction_norm | 3.3 | 48896 | void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::func_wrapper_t<float, at::native::sum_functor<float, float, float>::operator ()(at::TensorIterator &)::[lambda(float, float) (instance 1)]>, unsigned int, float, (int)4, (int)4>>(T3) |
| 12 | reduction_norm | 3.0 | 4608 | void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MaxOps<float>, unsigned int, float, (int)4, (int)4>>(T3) |
| 13 | elementwise | 2.9 | 297216 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 14 | elementwise | 2.4 | 110592 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10::BFloat16, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 15 | gemm | 1.9 | 145775 | ampere_s16816gemm_bf16_64x64_sliced1x2_ldg8_stages_64x6_nt |

## moe_ep1_mla_attention_backend_ablation/deepseek_v3_mla_moe_te/300m/g3/deepseek_mla_te_rope_fused_mbs8

| category | time_pct | instances |
| --- | --- | --- |
| elementwise | 48.724 | 3681 |
| communication | 45.358 | 40 |
| other | 5.856 | 3223 |
| copy_memory | 0.039 | 189 |
| gemm | 0.019 | 8 |
| reduction_norm | 0.005 | 2 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | elementwise | 48.5 | 2587 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::FillFunctor<int>, std::array<char *, (unsigned long)1>>(int, T2, T3) |
| 2 | communication | 45.0 | 26 | ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>) |
| 3 | other | 5.9 | 3223 | rotary_fwd_q_kernel |
| 4 | communication | 0.3 | 10 | ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>) |
| 5 | elementwise | 0.1 | 66 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::FillFunctor<float>, std::array<char *, (unsigned long)1>>(int, T2, T3) |
| 6 | elementwise | 0.1 | 386 | void at::native::<unnamed>::distribution_elementwise_grid_stride_kernel<float, (int)4, void at::native::templates::cuda::normal_and_transform<c10::BFloat16, float, at::CUDAGeneratorImpl *, void at::native::templates::cuda::normal_kernel<at::CUDAGeneratorImpl *>(const at::TensorBase &, double, double, T1)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 4)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, T3, T4)::[lambda(curandStatePhilox4_32_10 *) (instance 2)], void at::native::<unnamed>::distribution_nullary_kernel<c10::BFloat16, float, float4, at::CUDAGeneratorImpl *, void at::native::templates::cuda::normal_and_transform<c10::BFloat16, float, at::CUDAGeneratorImpl *, void at::native::templates::cuda::normal_kernel<at::CUDAGeneratorImpl *>(const at::TensorBase &, double, double, T1)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 4)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, T3, T4)::[lambda(curandStatePhilox4_32_10 *) (instance 2)], void at::native::templates::cuda::normal_kernel<at::CUDAGeneratorImpl *>(const at::TensorBase &, double, double, T1)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 4)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, T4, const T5 &, T6)::[lambda(int, float) (instance 1)]>(long, at::PhiloxCudaState, T3, T4) |
| 7 | copy_memory | 0.0 | 99 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7) |
| 8 | elementwise | 0.0 | 36 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::FillFunctor<c10::BFloat16>, std::array<char *, (unsigned long)1>>(int, T2, T3) |
| 9 | communication | 0.0 | 2 | ncclDevKernel_AllReduce_Sum_f64_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>) |
| 10 | gemm | 0.0 | 4 | ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn |
| 11 | copy_memory | 0.0 | 4 | void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 12)]::operator ()() const::[lambda(c10::BFloat16) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 12 | elementwise | 0.0 | 100 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::AUnaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 13 | elementwise | 0.0 | 48 | void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl<at::native::<unnamed>::pow_tensor_tensor_kernel(at::TensorIteratorBase &)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float, float) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 14 | reduction_norm | 0.0 | 2 | void transformer_engine::normalization::rmsnorm_fwd_tuned_kernel<transformer_engine::normalization::Kernel_traits<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, unsigned int, (unsigned int)512, (unsigned int)1, (unsigned int)4, (unsigned int)1, (unsigned int)16, transformer_engine::normalization::Kernel_traits_base<(unsigned int)512, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, unsigned int, (unsigned int)128>>>(transformer_engine::normalization::ForwardKernelParams) |
| 15 | copy_memory | 0.0 | 68 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |

## moe_ep1_mla_attention_backend_ablation/kimi_k25_mla_moe_te/300m/g3/kimi_mla_te_fused_mbs8

| category | time_pct | instances |
| --- | --- | --- |
| elementwise | 36.588 | 1614773 |
| gemm | 29.848 | 1407048 |
| copy_memory | 15.069 | 759732 |
| reduction_norm | 7.698 | 415808 |
| attention | 5.164 | 55296 |
| moe_router_dispatch | 2.098 | 193402 |
| other | 1.814 | 237312 |
| communication | 1.721 | 1266 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | elementwise | 6.8 | 25392 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 2 | copy_memory | 6.0 | 166752 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 3 | elementwise | 6.0 | 4608 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::exp_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 4 | elementwise | 5.9 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 5 | elementwise | 5.9 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::DivFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 6 | copy_memory | 5.3 | 64740 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7) |
| 7 | gemm | 4.8 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(T1::Params) |
| 8 | attention | 3.9 | 18432 | cudnn_generated_fort_native_sdpa_sm80_flash_bprop_wmma_f16_knob_28_64x128x64_1x4x1_kernel0_0 |
| 9 | gemm | 3.4 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_nn_align8>(T1::Params) |
| 10 | gemm | 3.2 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_128x256_32x3_nt_align8>(T1::Params) |
| 11 | reduction_norm | 3.2 | 48896 | void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::func_wrapper_t<float, at::native::sum_functor<float, float, float>::operator ()(at::TensorIterator &)::[lambda(float, float) (instance 1)]>, unsigned int, float, (int)4, (int)4>>(T3) |
| 12 | elementwise | 3.1 | 110592 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10::BFloat16, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 13 | reduction_norm | 2.8 | 4608 | void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MaxOps<float>, unsigned int, float, (int)4, (int)4>>(T3) |
| 14 | elementwise | 2.7 | 297216 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 15 | gemm | 2.6 | 162972 | ampere_s16816gemm_bf16_128x128_ldg8_stages_32x5_nt |
