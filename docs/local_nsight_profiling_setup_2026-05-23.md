# Local Nsight Profiling Setup - 2026-05-23

## Status

Nsight CLI tooling is installed without sudo under the user-local prefix:

```text
/local/joeldag/.local/opt/nvidia/
```

Commands are exposed through:

```text
/local/joeldag/.local/bin/nsys
/local/joeldag/.local/bin/ncu
```

Verified versions:

```text
nsys: NVIDIA Nsight Systems version 2026.2.1.210
ncu:  NVIDIA Nsight Compute version 2026.1.1.0
```

## Verification

`nsys` was verified on idle GPU1 with a small PyTorch CUDA matmul. The smoke
report was generated at:

```text
/local/joeldag/tmp/nsight-smoke/nsys_torch_smoke.nsys-rep
```

`nsys stats --report cuda_gpu_kern_sum` successfully extracted CUDA kernel
timing from that report, including the GEMM kernel and random-fill kernels.

## Current Capability

Usable now:

- CUDA timeline profiling with `nsys`.
- CUDA API, NVTX, cuBLAS/cuDNN/NCCL trace collection.
- Kernel-summary export through `nsys stats`.
- Repo helper phases that call `--phase nsys`, as long as
  `/local/joeldag/.local/bin` remains on `PATH`.

Restricted now:

- Deep `ncu` kernel-counter profiling is blocked by GPU performance-counter
  permissions on the target vGPU.
- The observed `ncu` error was:

```text
The user does not have permission to access NVIDIA GPU Performance Counters on the target vGPU device 0.
```

- `/proc/sys/kernel/perf_event_paranoid` is `3`, so CPU sampling/backtraces are
  also restricted without admin changes.

## Practical Use

For the 600M MoE row:

```bash
python3 pipeline_tools/run_h100_600m_moe_profile.py \
  --phase nsys \
  --gpu 1 \
  --candidates moe600_mbs4_gbs64_fp8_delayed \
  --nsys-label moe600_mbs4_gbs64_fp8_delayed
```

For the larger MoE row:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase nsys \
  --gpu 1 \
  --candidates moe_h2048_l20_e2_mbs4_gbs64_ffn8192_expert16384_fp8_attn_flash \
  --train-iters 12 \
  --log-interval 4 \
  --nsys-label h2048_l20_e2_mbs4_ffn8192_expert16384_fp8_attn_flash_12step \
  --force
```

For deep kernel counters, ask an admin to enable NVIDIA GPU performance
counters for non-admin users or run in an environment where those counters are
exposed.
