# H100 600M Generic Switch-MoE Single-GPU Profiling

This workflow isolates the `600m_active` `generic_moe` architecture on one local
H100-class GPU. It intentionally ignores language-count and data-volume
questions so MFU and bottlenecks reflect model/runtime behavior.

## Target

- Run: `generic_moe_fair_t15`
- Profile: `bridge_600m_moe_h100_profile_local`
- Device: `CUDA_VISIBLE_DEVICES=1`
- Target: push the best stable 600M Switch-MoE row toward `30%` MFU.
- MFU denominator: `756` BF16 TFLOP/s/GPU, with raw model TFLOP/s also recorded.

The 600M Generic MoE registry shape is:

- 36 layers
- hidden size 1024
- FFN hidden size 4096
- 16 attention heads
- 8 routed experts
- top-1 routing

## Commands

Smoke one safe row:

```bash
python3 pipeline_tools/run_h100_600m_moe_profile.py \
  --phase smoke \
  --gpu 1
```

Run the focused MFU sweep:

```bash
python3 pipeline_tools/run_h100_600m_moe_profile.py \
  --phase sweep \
  --gpu 1 \
  --force
```

Run a fresh confirmation of the current default best candidate:

```bash
python3 pipeline_tools/run_h100_600m_moe_profile.py \
  --phase confirm \
  --gpu 1 \
  --force
```

Capture an Nsight Systems trace for one candidate:

```bash
python3 pipeline_tools/run_h100_600m_moe_profile.py \
  --phase nsys \
  --gpu 1 \
  --candidates moe600_mbs4_gbs64_fp8_delayed \
  --nsys-label moe600_mbs4_gbs64_fp8_delayed
```

Note: `nsys` is available locally at `/local/joeldag/.local/bin/nsys` on this
workstation. If another host lacks `nsys`, run the PyTorch profiler candidate
instead:

```bash
python3 pipeline_tools/run_h100_600m_moe_profile.py \
  --phase sweep \
  --gpu 1 \
  --train-iters 10 \
  --log-interval 5 \
  --force \
  --candidates moe600_mbs3_gbs48_moe_fusions_torch_profile
```

## Candidate Order

The default sweep tests:

1. baseline microbatch fit: `mbs1/gbs16`, `mbs2/gbs32`, `mbs4/gbs32`
2. isolated MoE fusions: grouped GEMM, permute fusion, both
3. useful-work pressure: `mbs3/gbs48`, `mbs4/gbs64`, and `mbs2/gbs64`
4. MBS4 memory/FP8 probes: native CE with selective recompute and FP8 delayed
   scaling
5. CUDA Graph probes using TE-scoped graphing
6. attention transfer checks: TE auto/fused and FlashAttention
7. no-recompute and distributed-optimizer probes

Promote only rows that finish with finite loss, valid throughput, and no OOM.

## Outputs

Main sweep outputs live under:

```text
outputs/pipeline_runs/h100_600m_moe_single_gpu/
```

Important files:

- `sweep_results.csv`: candidate-level MFU, tokens/sec, step time, memory.
- `gpu_monitor.csv`: local `nvidia-smi` utilization, memory, and power samples.
- `*/generic_moe_fair_t15/throughput.csv`: per-candidate parsed throughput.
- `nsys/<label>/phase_summary.csv`: kernel-time grouped by model phase.
- `nsys/<label>/kernel_summary.csv`: top CUDA kernels by time.
- `nsys/<label>/recommendations.md`: bottleneck interpretation.
- `moe600_mbs3_gbs48_moe_fusions_torch_profile/torch_profile_summary.md`:
  PyTorch model-region breakdown when Nsight is not available.
- `memory_fp8_graph_sweep_results_20260523_1710.csv`: focused follow-up for
  MBS4, FP8 delayed scaling, and CUDA Graph fit/performance.

The local Nsight install and remaining `ncu` permission limit are documented in
`docs/local_nsight_profiling_setup_2026-05-23.md`.

## Interpretation

- If `expert_gemm` dominates and MFU is still low, increase microbatch or test
  gradient accumulation fusion.
- If `dispatch_permute` dominates, prioritize `moe_permute_fusion`,
  `moe_grouped_gemm`, and dispatcher comparisons before changing architecture.
- If `attention` dominates, compare `attention_backend=auto`, `fused`, and
  `flash`.
- If `loss_vocab` dominates, check fused cross entropy and vocabulary projection
  pressure.
- If `communication` appears on a single-GPU run, inspect launcher and
  parallelism settings before any multi-GPU experiment.
