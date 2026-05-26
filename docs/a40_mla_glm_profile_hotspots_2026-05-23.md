# A40 MLA/GLM Profile Hotspots - 2026-05-23

This report exports exact kernel and operator names from the current EP=1 A40 MoE profiles.
The companion CSVs contain the top `50` Nsight kernels per row and focused PyTorch operator tables.

Use this as the local-efficiency baseline before tuning expert-parallel communication.

## Immediate Read

- The MLA/GLM Nsight rows are led by `masked_fill`, BF16/direct copy kernels, multiply/divide/add elementwise kernels, and unfused CUDA softmax forward/backward.
- The rank-0 PyTorch traces repeatedly put `aten::copy_`, `aten::to`, and `aten::_to_copy` at the top of the copy/layout table.
- GEMM kernels exist, but they sit below the elementwise/copy/softmax kernels; this matches the low GEMM share and low MFU diagnosis.
- Attention kernels are `cunn_SoftMax*` rather than FlashAttention/cuDNN fused-attention names, so the first implementation target is the MLA attention/layout path.

## moe_ep1_sota_transfer_profile_300m_ceoff/deepseek_v3_mla_moe/300m/g3/deepseek_mla_300m_ep1_profile_mbs3_gbs108_ceoff_cf075_no_pad

| category | time_pct | instances |
| --- | --- | --- |
| elementwise | 36.239 | 2920834 |
| copy_memory | 24.643 | 1439276 |
| gemm | 18.904 | 1628335 |
| attention | 16.888 | 36864 |
| reduction_norm | 1.774 | 323286 |
| communication | 0.666 | 1266 |
| other | 0.48 | 218880 |
| moe_router_dispatch | 0.408 | 194368 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | elementwise | 15.6 | 36864 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::<unnamed>::masked_fill_kernel(at::TensorIterator &, const c10::Scalar &)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float, bool) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 2 | copy_memory | 11.7 | 459964 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 3 | copy_memory | 11.6 | 230250 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7) |
| 4 | elementwise | 10.5 | 48480 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 5 | attention | 10.2 | 18432 | void at::native::<unnamed>::cunn_SoftMaxBackwardSmem<(int)4, float, float, float, at::native::<unnamed>::SoftMaxBackwardEpilogue>(T2 *, const T4 *, const T4 *, long) |
| 6 | attention | 6.7 | 18432 | void at::native::<unnamed>::cunn_SoftMaxForwardReg<float, float, float, at::native::<unnamed>::SoftMaxForwardEpilogue, long, (int)4>(T3 *, const T1 *, T5) |
| 7 | gemm | 4.9 | 36864 | void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_tn_align8>(T1::Params) |
| 8 | gemm | 3.6 | 37607 | ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_nn |
| 9 | elementwise | 1.8 | 154054 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 10 | gemm | 1.8 | 18432 | ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_nt |
| 11 | elementwise | 1.7 | 4608 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::exp_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 12 | gemm | 1.7 | 18432 | ampere_bf16_s1688gemm_bf16_64x128_sliced1x2_ldg8_f2f_nt |
| 13 | elementwise | 1.7 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 14 | elementwise | 1.7 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::DivFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 15 | gemm | 1.3 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(T1::Params) |

## moe_ep1_sota_transfer_profile_300m_ceoff/deepseek_v3_mla_moe_mtp/300m/g3/deepseek_mtp_300m_ep1_profile_mbs3_gbs108_ceoff_cf075_no_pad

| category | time_pct | instances |
| --- | --- | --- |
| elementwise | 37.412 | 3403527 |
| copy_memory | 23.98 | 1648667 |
| gemm | 19.341 | 1852084 |
| attention | 15.183 | 41472 |
| reduction_norm | 2.692 | 387810 |
| communication | 0.588 | 1458 |
| other | 0.44 | 285696 |
| moe_router_dispatch | 0.363 | 217406 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | elementwise | 14.0 | 41472 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::<unnamed>::masked_fill_kernel(at::TensorIterator &, const c10::Scalar &)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float, bool) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 2 | copy_memory | 11.4 | 521839 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 3 | copy_memory | 11.3 | 264852 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7) |
| 4 | elementwise | 9.4 | 53100 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 5 | attention | 9.1 | 20736 | void at::native::<unnamed>::cunn_SoftMaxBackwardSmem<(int)4, float, float, float, at::native::<unnamed>::SoftMaxBackwardEpilogue>(T2 *, const T4 *, const T4 *, long) |
| 6 | attention | 6.0 | 20736 | void at::native::<unnamed>::cunn_SoftMaxForwardReg<float, float, float, at::native::<unnamed>::SoftMaxForwardEpilogue, long, (int)4>(T3 *, const T1 *, T5) |
| 7 | gemm | 4.4 | 41472 | void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_tn_align8>(T1::Params) |
| 8 | gemm | 3.2 | 42299 | ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_nn |
| 9 | elementwise | 2.8 | 179416 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 10 | elementwise | 2.7 | 9216 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::exp_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 11 | elementwise | 2.7 | 9216 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 12 | elementwise | 2.7 | 9216 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::DivFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 13 | gemm | 2.2 | 4608 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(T1::Params) |
| 14 | gemm | 1.6 | 20736 | ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_nt |
| 15 | gemm | 1.5 | 20736 | ampere_bf16_s1688gemm_bf16_64x128_sliced1x2_ldg8_f2f_nt |

## moe_ep1_sota_transfer_profile_300m_ceoff/glm45_air_moe/100m/g3/glm45_100m_ep1_profile_mbs4_gbs144_ceoff_cf075_no_pad

| category | time_pct | instances |
| --- | --- | --- |
| elementwise | 39.289 | 1664164 |
| copy_memory | 23.218 | 766883 |
| gemm | 19.618 | 819610 |
| attention | 12.994 | 23040 |
| reduction_norm | 3.973 | 194326 |
| moe_router_dispatch | 0.319 | 124924 |
| communication | 0.317 | 1458 |
| other | 0.272 | 193536 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | elementwise | 12.0 | 23040 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::<unnamed>::masked_fill_kernel(at::TensorIterator &, const c10::Scalar &)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float, bool) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 2 | copy_memory | 11.2 | 199981 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 3 | copy_memory | 11.0 | 108098 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7) |
| 4 | elementwise | 8.0 | 34620 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 5 | attention | 7.8 | 11520 | void at::native::<unnamed>::cunn_SoftMaxBackwardSmem<(int)4, float, float, float, at::native::<unnamed>::SoftMaxBackwardEpilogue>(T2 *, const T4 *, const T4 *, long) |
| 6 | attention | 5.2 | 11520 | void at::native::<unnamed>::cunn_SoftMaxForwardReg<float, float, float, at::native::<unnamed>::SoftMaxForwardEpilogue, long, (int)4>(T3 *, const T1 *, T5) |
| 7 | elementwise | 4.2 | 59636 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 8 | elementwise | 4.2 | 9216 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::exp_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 9 | elementwise | 4.1 | 9216 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 10 | elementwise | 4.1 | 9216 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::DivFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 11 | gemm | 3.8 | 23040 | void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_tn_align8>(T1::Params) |
| 12 | gemm | 3.3 | 4608 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(T1::Params) |
| 13 | gemm | 2.7 | 23186 | ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_nn |
| 14 | gemm | 2.4 | 4608 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_nn_align8>(T1::Params) |
| 15 | gemm | 2.3 | 4608 | void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_128x256_32x3_nt_align8>(T1::Params) |

## moe_ep1_sota_transfer_profile_300m_ceoff/kimi_k25_mla_moe/300m/g3/kimi_300m_ep1_profile_mbs3_gbs108_ceoff_cf075_no_pad

| category | time_pct | instances |
| --- | --- | --- |
| elementwise | 36.214 | 3030206 |
| copy_memory | 24.556 | 1458420 |
| gemm | 19.491 | 1807148 |
| attention | 16.384 | 36864 |
| reduction_norm | 1.805 | 323192 |
| moe_router_dispatch | 0.584 | 193865 |
| communication | 0.498 | 1266 |
| other | 0.468 | 218880 |

Top Nsight kernels by GPU time:
| rank | category | time_pct | instances | kernel |
| --- | --- | --- | --- | --- |
| 1 | elementwise | 15.2 | 36864 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::<unnamed>::masked_fill_kernel(at::TensorIterator &, const c10::Scalar &)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float, bool) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 2 | copy_memory | 11.6 | 460848 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 3 | copy_memory | 11.4 | 230172 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7) |
| 4 | elementwise | 10.2 | 48480 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)3>>(int, T2, T3) |
| 5 | attention | 9.9 | 18432 | void at::native::<unnamed>::cunn_SoftMaxBackwardSmem<(int)4, float, float, float, at::native::<unnamed>::SoftMaxBackwardEpilogue>(T2 *, const T4 *, const T4 *, long) |
| 6 | attention | 6.5 | 18432 | void at::native::<unnamed>::cunn_SoftMaxForwardReg<float, float, float, at::native::<unnamed>::SoftMaxForwardEpilogue, long, (int)4>(T3 *, const T1 *, T5) |
| 7 | gemm | 4.7 | 36864 | void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_tn_align8>(T1::Params) |
| 8 | gemm | 3.4 | 37014 | ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_nn |
| 9 | elementwise | 1.9 | 153960 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 10 | gemm | 1.7 | 18432 | ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_nt |
| 11 | elementwise | 1.6 | 4608 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::exp_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3) |
| 12 | gemm | 1.6 | 18432 | ampere_bf16_s1688gemm_bf16_64x128_sliced1x2_ldg8_f2f_nt |
| 13 | elementwise | 1.6 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 14 | elementwise | 1.6 | 4608 | void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::DivFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) |
| 15 | gemm | 1.3 | 2304 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(T1::Params) |

## moe_ep1_sota_transfer_torch_profile_300m_ceoff/deepseek_v3_mla_moe/300m/g3/deepseek_mla_300m_ep1_torchprof_mbs3_gbs108_ceoff_cf075_no_pad

Top PyTorch `copy_layout` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 41410.6 | 23.56 | 45627 | aten::copy_ |
| 2 | 41383.882 | 23.545 | 34363 | aten::to |
| 3 | 41359.089 | 23.53 | 32291 | aten::_to_copy |
| 4 | 252.757 | 0.144 | 6144 | aten::clone |
| 5 | 84.952 | 0.048 | 4992 | aten::contiguous |
| 6 | 67.596 | 0.038 | 75712 | aten::view |
| 7 | 47.097 | 0.027 | 125632 | aten::as_strided |
| 8 | 46.544 | 0.026 | 25536 | aten::reshape |
| 9 | 45.516 | 0.026 | 28224 | aten::transpose |
| 10 | 27.366 | 0.016 | 19488 | aten::view_as |

Top PyTorch `elementwise` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 1881.107 | 1.07 | 12240 | aten::sum |
| 2 | 1647.845 | 0.938 | 55232 | aten::mul |
| 3 | 590.853 | 0.336 | 35520 | aten::matmul |
| 4 | 536.975 | 0.306 | 2720 | aten::div |
| 5 | 439.129 | 0.25 | 768 | aten::masked_fill |
| 6 | 279.195 | 0.159 | 1728 | aten::masked_fill_ |
| 7 | 112.103 | 0.064 | 12504 | aten::add |
| 8 | 71.41 | 0.041 | 6912 | aten::silu |
| 9 | 69.773 | 0.04 | 6912 | aten::silu_backward |
| 10 | 61.197 | 0.035 | 10960 | aten::add_ |

Top PyTorch `attention` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 30.118 | 0.017 | 768 | aten::_softmax_backward_data |
| 2 | 10.133 | 0.006 | 768 | aten::softmax |
| 3 | 8.998 | 0.005 | 768 | aten::_softmax |

Top PyTorch `gemm` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 590.853 | 0.336 | 35520 | aten::matmul |
| 2 | 523.787 | 0.298 | 35520 | aten::mm |
| 3 | 264.204 | 0.15 | 3840 | aten::bmm |
| 4 | 17.567 | 0.01 | 768 | aten::baddbmm |

Top PyTorch `moe_router_dispatch` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 12.902 | 0.007 | 3840 | aten::permute |

## moe_ep1_sota_transfer_torch_profile_300m_ceoff/deepseek_v3_mla_moe_mtp/300m/g3/deepseek_mtp_300m_ep1_torchprof_mbs3_gbs108_ceoff_cf075_no_pad

Top PyTorch `copy_layout` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 44212.743 | 21.087 | 38860 | aten::to |
| 2 | 44183.655 | 21.073 | 36516 | aten::_to_copy |
| 3 | 44150.588 | 21.058 | 52340 | aten::copy_ |
| 4 | 198.307 | 0.095 | 7680 | aten::clone |
| 5 | 177.659 | 0.085 | 6144 | aten::contiguous |
| 6 | 81.666 | 0.039 | 87680 | aten::view |
| 7 | 58.024 | 0.028 | 144720 | aten::as_strided |
| 8 | 55.487 | 0.026 | 32352 | aten::transpose |
| 9 | 53.849 | 0.026 | 29664 | aten::reshape |
| 10 | 33.36 | 0.016 | 22464 | aten::view_as |

Top PyTorch `elementwise` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 2531.675 | 1.207 | 62536 | aten::mul |
| 2 | 2378.874 | 1.135 | 14928 | aten::sum |
| 3 | 2052.358 | 0.979 | 40320 | aten::matmul |
| 4 | 728.518 | 0.347 | 3296 | aten::div |
| 5 | 341.1 | 0.163 | 7776 | aten::silu_backward |
| 6 | 227.639 | 0.109 | 14136 | aten::add |
| 7 | 84.706 | 0.04 | 7776 | aten::silu |
| 8 | 82.637 | 0.039 | 12888 | aten::add_ |
| 9 | 53.016 | 0.025 | 2016 | aten::rms_norm |
| 10 | 44.093 | 0.021 | 2016 | aten::_fused_rms_norm |

Top PyTorch `attention` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 15.169 | 0.007 | 864 | aten::_softmax_backward_data |
| 2 | 12.351 | 0.006 | 864 | aten::softmax |
| 3 | 10.881 | 0.005 | 864 | aten::_softmax |

Top PyTorch `gemm` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 2052.358 | 0.979 | 40320 | aten::matmul |
| 2 | 1975.681 | 0.942 | 40320 | aten::mm |
| 3 | 78.371 | 0.037 | 4320 | aten::bmm |
| 4 | 21.523 | 0.01 | 864 | aten::baddbmm |

Top PyTorch `moe_router_dispatch` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 15.427 | 0.007 | 4320 | aten::permute |

## moe_ep1_sota_transfer_torch_profile_300m_ceoff/glm45_air_moe/100m/g3/glm45_100m_ep1_torchprof_mbs4_gbs144_ceoff_cf075_no_pad

Top PyTorch `copy_layout` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 46663.919 | 22.974 | 25404 | aten::copy_ |
| 2 | 46323.248 | 22.806 | 16852 | aten::to |
| 3 | 46308.27 | 22.799 | 15012 | aten::_to_copy |
| 4 | 559.866 | 0.276 | 480 | aten::topk |
| 5 | 77.616 | 0.038 | 5472 | aten::clone |
| 6 | 63.522 | 0.031 | 4320 | aten::contiguous |
| 7 | 44.581 | 0.022 | 49712 | aten::view |
| 8 | 29.446 | 0.014 | 17376 | aten::reshape |
| 9 | 27.195 | 0.013 | 66496 | aten::as_strided |
| 10 | 26.284 | 0.013 | 14688 | aten::transpose |

Top PyTorch `elementwise` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 575.783 | 0.283 | 1344 | aten::masked_fill_ |
| 2 | 419.12 | 0.206 | 14976 | aten::matmul |
| 3 | 206.869 | 0.102 | 23752 | aten::mul |
| 4 | 115.389 | 0.057 | 7248 | aten::sum |
| 5 | 57.022 | 0.028 | 6072 | aten::add |
| 6 | 55.696 | 0.027 | 2208 | aten::rms_norm |
| 7 | 49.448 | 0.024 | 2208 | aten::_fused_rms_norm_backward |
| 8 | 49.172 | 0.024 | 2208 | aten::_fused_rms_norm |
| 9 | 46.083 | 0.023 | 8472 | aten::add_ |
| 10 | 27.618 | 0.014 | 2400 | aten::silu |

Top PyTorch `attention` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 303.529 | 0.149 | 480 | aten::softmax |
| 2 | 302.267 | 0.149 | 480 | aten::_softmax |
| 3 | 8.499 | 0.004 | 480 | aten::_softmax_backward_data |

Top PyTorch `gemm` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 419.12 | 0.206 | 14976 | aten::matmul |
| 2 | 379.829 | 0.187 | 14976 | aten::mm |
| 3 | 36.704 | 0.018 | 2400 | aten::bmm |
| 4 | 11.31 | 0.006 | 480 | aten::baddbmm |

Top PyTorch `moe_router_dispatch` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 8.857 | 0.004 | 2400 | aten::permute |

## moe_ep1_sota_transfer_torch_profile_300m_ceoff/kimi_k25_mla_moe/300m/g3/kimi_300m_ep1_torchprof_mbs3_gbs108_ceoff_cf075_no_pad

Top PyTorch `copy_layout` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 38527.374 | 23.549 | 34427 | aten::to |
| 2 | 38499.257 | 23.532 | 32291 | aten::_to_copy |
| 3 | 38411.143 | 23.478 | 46459 | aten::copy_ |
| 4 | 99.645 | 0.061 | 6912 | aten::clone |
| 5 | 85.091 | 0.052 | 5760 | aten::contiguous |
| 6 | 69.625 | 0.043 | 78144 | aten::view |
| 7 | 47.703 | 0.029 | 125760 | aten::as_strided |
| 8 | 45.732 | 0.028 | 28224 | aten::transpose |
| 9 | 44.538 | 0.027 | 25536 | aten::reshape |
| 10 | 27.905 | 0.017 | 19488 | aten::view_as |

Top PyTorch `elementwise` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 4867.284 | 2.975 | 55232 | aten::mul |
| 2 | 2466.562 | 1.508 | 35520 | aten::matmul |
| 3 | 2054.222 | 1.256 | 6912 | aten::silu_backward |
| 4 | 1073.237 | 0.656 | 12240 | aten::sum |
| 5 | 295.53 | 0.181 | 12504 | aten::add |
| 6 | 179.258 | 0.11 | 12496 | aten::add_ |
| 7 | 82.243 | 0.05 | 3072 | aten::rms_norm |
| 8 | 74.077 | 0.045 | 3072 | aten::_fused_rms_norm_backward |
| 9 | 72.773 | 0.044 | 3072 | aten::_fused_rms_norm |
| 10 | 72.427 | 0.044 | 6912 | aten::silu |

Top PyTorch `attention` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 13.698 | 0.008 | 768 | aten::_softmax_backward_data |
| 2 | 10.688 | 0.007 | 768 | aten::softmax |
| 3 | 9.568 | 0.006 | 768 | aten::_softmax |

Top PyTorch `gemm` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 2466.562 | 1.508 | 35520 | aten::matmul |
| 2 | 2402.861 | 1.469 | 35520 | aten::mm |
| 3 | 57.191 | 0.035 | 3840 | aten::bmm |
| 4 | 17.832 | 0.011 | 768 | aten::baddbmm |

Top PyTorch `moe_router_dispatch` operators on rank 0:
| rank | duration_ms | share_pct | events | op |
| --- | --- | --- | --- | --- |
| 1 | 12.776 | 0.008 | 3840 | aten::permute |
