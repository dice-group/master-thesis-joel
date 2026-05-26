# A40 MLA/GLM Profile Hotspots - 2026-05-23

This report exports exact kernel and operator names from the current EP=1 A40 MoE profiles.
The companion CSVs contain the top `50` Nsight kernels per row and focused PyTorch operator tables.

Use this as the local-efficiency baseline before tuning expert-parallel communication.

## Immediate Read

- The MLA/GLM Nsight rows are led by `masked_fill`, BF16/direct copy kernels, multiply/divide/add elementwise kernels, and unfused CUDA softmax forward/backward.
- The rank-0 PyTorch traces repeatedly put `aten::copy_`, `aten::to`, and `aten::_to_copy` at the top of the copy/layout table.
- GEMM kernels exist, but they sit below the elementwise/copy/softmax kernels; this matches the low GEMM share and low MFU diagnosis.
- Attention kernels are `cunn_SoftMax*` rather than FlashAttention/cuDNN fused-attention names, so the first implementation target is the MLA attention/layout path.

## moe_ep1_mla_glm_seq2048_profile/deepseek_v3_gqa_moe_control/300m/g3/deepseek_gqa_300m_seq2048_profile_mbs8_gbs288_ceoff

| category | time_pct | instances |
| --- | --- | --- |
| elementwise | 38.954 | 1441233 |
| gemm | 28.082 | 1183433 |
| copy_memory | 14.618 | 572719 |
| reduction_norm | 7.939 | 323648 |
| attention | 5.627 | 55296 |
| other | 1.973 | 237312 |
| moe_router_dispatch | 1.499 | 194089 |
| communication | 1.308 | 1266 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | elementwise | 6.9 | 25347 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 2 | elementwise | 6.6 | 4608 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::exp_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 3 | elementwise | 6.5 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 4 | elementwise | 6.5 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::DivFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 5 | copy_memory | 5.8 | 164144 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 6 | copy_memory | 5.5 | 64700 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7) |
| 7 | gemm | 5.2 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(T1::Params) |
| 8 | attention | 4.3 | 18432 | cudnn_generated_fort_native_sdpa_sm80_flash_bprop_wmma_f16_knob_28_64x128x64_1x4x1_kernel0_0 |
| 9 | elementwise | 3.8 | 241920 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 10 | gemm | 3.8 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_nn_align8>(T1::Params) |
| 11 | gemm | 3.5 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_128x256_32x3_nt_align8>(T1::Params) |
| 12 | reduction_norm | 3.3 | 48896 | void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::func_wrapper_t<float, at::native::sum_functor<float, float, float>::operator ()(at::TensorIterator &)::[lambda(float, float) (instance 1)]>, unsigned int, float, (int)4, (int)4>>(T3) |
| 13 | reduction_norm | 3.0 | 4608 | void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MaxOps<float>, unsigned int, float, (int)4, (int)4>>(T3) |
| 14 | elementwise | 2.3 | 110592 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10::BFloat16, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 15 | gemm | 1.9 | 161796 | ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn |

## moe_ep1_mla_glm_seq2048_profile/deepseek_v3_mla_moe/300m/g3/deepseek_mla_300m_seq2048_profile_mbs8_gbs288_ceoff

| category | time_pct | instances |
| --- | --- | --- |
| elementwise | 37.102 | 2921393 |
| copy_memory | 23.148 | 1439648 |
| gemm | 21.156 | 1744466 |
| attention | 13.989 | 36864 |
| reduction_norm | 2.807 | 323379 |
| communication | 0.689 | 1266 |
| moe_router_dispatch | 0.639 | 194023 |
| other | 0.471 | 218880 |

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

## moe_ep1_mla_glm_seq2048_profile/glm45_air_moe/100m/g3/glm45_100m_seq2048_profile_mbs8_gbs288_ceoff

| category | time_pct | instances |
| --- | --- | --- |
| elementwise | 41.172 | 1664620 |
| copy_memory | 21.519 | 767083 |
| gemm | 21.192 | 820204 |
| attention | 9.393 | 23040 |
| reduction_norm | 5.599 | 194376 |
| moe_router_dispatch | 0.443 | 124930 |
| communication | 0.43 | 1458 |
| other | 0.252 | 193536 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | copy_memory | 10.1 | 200081 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 2 | copy_memory | 10.0 | 108148 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7) |
| 3 | elementwise | 8.5 | 23040 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::<unnamed>::masked_fill_kernel(at::TensorIterator &, const c10::Scalar &)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float, bool) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 4 | elementwise | 5.9 | 59686 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 5 | elementwise | 5.9 | 9216 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::exp_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 6 | elementwise | 5.8 | 9216 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 7 | elementwise | 5.8 | 9216 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::DivFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 8 | elementwise | 5.7 | 34620 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 9 | attention | 5.5 | 11520 | void at::native::<unnamed>::cunn_SoftMaxBackwardSmem<(int)4, float, float, float, at::native::<unnamed>::SoftMaxBackwardEpilogue>(T2 *, const T4 *, const T4 *, long) |
| 10 | gemm | 4.7 | 4608 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(T1::Params) |
| 11 | attention | 3.9 | 11520 | void <unnamed>::softmax_warp_forward<float, float, float, (int)11, (bool)0, (bool)0>(T2 *, const T1 *, int, int, int, const bool *, int, bool) |
| 12 | gemm | 3.4 | 4608 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_nn_align8>(T1::Params) |
| 13 | gemm | 3.2 | 4608 | void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_128x256_32x3_nt_align8>(T1::Params) |
| 14 | reduction_norm | 2.8 | 76296 | void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::func_wrapper_t<float, at::native::sum_functor<float, float, float>::operator ()(at::TensorIterator &)::[lambda(float, float) (instance 1)]>, unsigned int, float, (int)4, (int)4>>(T3) |
| 15 | reduction_norm | 2.7 | 9216 | void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MaxOps<float>, unsigned int, float, (int)4, (int)4>>(T3) |

## moe_ep1_mla_glm_seq2048_profile/glm45_air_moe/300m/g3/glm45_300m_seq2048_profile_mbs3_gbs108_ceoff

| category | time_pct | instances |
| --- | --- | --- |
| elementwise | 36.919 | 2761970 |
| gemm | 23.107 | 1291060 |
| copy_memory | 22.155 | 1324551 |
| attention | 12.993 | 41472 |
| reduction_norm | 3.049 | 295549 |
| communication | 0.864 | 1458 |
| moe_router_dispatch | 0.576 | 217642 |
| other | 0.337 | 285696 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | elementwise | 11.8 | 41472 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::<unnamed>::masked_fill_kernel(at::TensorIterator &, const c10::Scalar &)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float, bool) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 2 | copy_memory | 10.2 | 347739 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 3 | copy_memory | 10.1 | 177145 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7) |
| 4 | elementwise | 7.9 | 53100 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 5 | attention | 7.6 | 20736 | void at::native::<unnamed>::cunn_SoftMaxBackwardSmem<(int)4, float, float, float, at::native::<unnamed>::SoftMaxBackwardEpilogue>(T2 *, const T4 *, const T4 *, long) |
| 6 | attention | 5.3 | 20736 | void <unnamed>::softmax_warp_forward<float, float, float, (int)11, (bool)0, (bool)0>(T2 *, const T1 *, int, int, int, const bool *, int, bool) |
| 7 | gemm | 3.6 | 41472 | void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_tn_align8>(T1::Params) |
| 8 | gemm | 3.3 | 82557 | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn |
| 9 | elementwise | 3.1 | 91763 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 10 | elementwise | 3.0 | 4608 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::exp_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 11 | gemm | 3.0 | 77981 | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_nn |
| 12 | elementwise | 3.0 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 13 | elementwise | 3.0 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::DivFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 14 | gemm | 2.8 | 41815 | ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_nn |
| 15 | gemm | 2.5 | 4608 | ampere_s16816gemm_bf16_256x128_ldg8_stages_32x3_nt |

## moe_ep1_mla_glm_seq2048_profile/kimi_k25_mla_moe/300m/g3/kimi_300m_seq2048_profile_mbs8_gbs288_ceoff

| category | time_pct | instances |
| --- | --- | --- |
| elementwise | 37.185 | 3030071 |
| copy_memory | 23.179 | 1458528 |
| gemm | 21.429 | 1809373 |
| attention | 13.381 | 36864 |
| reduction_norm | 2.799 | 323219 |
| moe_router_dispatch | 0.916 | 193394 |
| communication | 0.655 | 1266 |
| other | 0.456 | 218880 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | elementwise | 12.1 | 36864 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::<unnamed>::masked_fill_kernel(at::TensorIterator &, const c10::Scalar &)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float, bool) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 2 | copy_memory | 10.6 | 460902 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 3 | copy_memory | 10.2 | 230199 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7) |
| 4 | elementwise | 8.1 | 48480 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 5 | attention | 7.9 | 18432 | void at::native::<unnamed>::cunn_SoftMaxBackwardSmem<(int)4, float, float, float, at::native::<unnamed>::SoftMaxBackwardEpilogue>(T2 *, const T4 *, const T4 *, long) |
| 6 | attention | 5.5 | 18432 | void <unnamed>::softmax_warp_forward<float, float, float, (int)11, (bool)0, (bool)0>(T2 *, const T1 *, int, int, int, const bool *, int, bool) |
| 7 | gemm | 3.8 | 36864 | void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_tn_align8>(T1::Params) |
| 8 | elementwise | 3.0 | 153987 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 9 | gemm | 2.8 | 37008 | ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_nn |
| 10 | elementwise | 2.6 | 4608 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::exp_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 11 | elementwise | 2.6 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 12 | elementwise | 2.6 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::DivFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 13 | gemm | 2.1 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(T1::Params) |
| 14 | gemm | 1.5 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_nn_align8>(T1::Params) |
| 15 | reduction_norm | 1.5 | 177491 | void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::func_wrapper_t<float, at::native::sum_functor<float, float, float>::operator ()(at::TensorIterator &)::[lambda(float, float) (instance 1)]>, unsigned int, float, (int)4, (int)4>>(T3) |
