# H100 GPU1 600M MoE Profile Results - 2026-05-23

## Scope

Single-GPU H100 profiling for `generic_moe_fair_t15` using the local
four-language fixture and the 600M-active Generic Switch-MoE profile. The
training log reports 2.63B total parameters including sparse experts.

Run root:

```text
outputs/pipeline_runs/h100_600m_moe_single_gpu/
```

Aggregate CSV for the latest A40-style sweep:

```text
outputs/pipeline_runs/h100_600m_moe_single_gpu/a40_style_sweep_results_20260523_1640.csv
```

Aggregate CSV for the memory/FP8/CUDA-graph follow-up:

```text
outputs/pipeline_runs/h100_600m_moe_single_gpu/memory_fp8_graph_sweep_results_20260523_1710.csv
```

## A40 Branch Profiling Parity

I checked `origin/feature/a40-throughput-optimization` and ported the useful
parts of that profiling style into the H100 600M MoE path:

- checkpoint writes are disabled for profiling rows with `checkpoint.save=null`,
  `checkpoint.save_interval=0`, and `checkpoint.async_save=false`;
- the sweep now uses a longer throughput window by default;
- the H100 workflow keeps the hardware-specific MFU denominator at
  756 TFLOP/s bf16 peak;
- `launch.nsys_profile` is wired through the pipeline and Bridge runner, using
  a command-level Nsight wrapper when `nsys` is available;
- candidates now include A40-style useful-work pushes: larger microbatch,
  larger global batch, and a best-row PyTorch profiler pass.

## Environment Findings

- GPU1 was used via `CUDA_VISIBLE_DEVICES=1`.
- `nsys` is now installed locally at `/local/joeldag/.local/bin/nsys` and
  verified with a PyTorch CUDA smoke trace. See
  `docs/local_nsight_profiling_setup_2026-05-23.md`.
- `ncu` is installed locally but deep GPU counter collection is blocked by vGPU
  performance-counter permissions; use `nsys` for timeline/kernel-family
  profiling on this host unless admin permissions change.
- Transformer Engine fused attention still fails before the first optimizer
  step with:

```text
RuntimeError: Multiple libcudart libraries found: libcudart.so.12 and libcudart.so.13
```

The working profile therefore uses TE transformer layers with
`model.attention_backend=unfused`, `NVTE_FUSED_ATTN=0`, and
`NVTE_UNFUSED_ATTN=1`.
- `model.moe_router_fusion=true` is not usable in the current environment:
  fused top-k requires Transformer Engine >= 2.6.0. The clean rows explicitly
  keep `model.moe_router_fusion=false`.

## Throughput Results

The first A40-style sweep used 20 training iterations at sequence length 2048. MFU is
computed against 756 TFLOP/s bf16 peak for one H100.

| Candidate | GBS | MBS | Counted steps | Median step ms | Median tok/s | TFLOP/s/GPU | MFU | Max reserved GB | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `moe600_mbs1_gbs16_baseline` | 16 | 1 | 1 | 5579.6 | 5872.82 | 20.90 | 2.76% | 57.206 | prior baseline |
| `moe600_mbs2_gbs32_baseline` | 32 | 2 | 1 | 5415.5 | 12101.56 | 43.10 | 5.70% | 68.260 | prior baseline |
| `moe600_mbs2_gbs32_moe_fusions` | 32 | 2 | 3 | 4948.4 | 13243.88 | 46.50 | 6.15% | 67.226 | ok |
| `moe600_mbs2_gbs64_moe_fusions` | 64 | 2 | 3 | 9313.5 | 14073.33 | 51.07 | 6.75% | 67.226 | ok |
| `moe600_mbs3_gbs48_moe_fusions` | 48 | 3 | 3 | 5699.4 | 17248.13 | 60.13 | 7.95% | 77.259 | best |
| `moe600_mbs4_gbs64_moe_fusions` | 64 | 4 | 0 | n/a | n/a | n/a | n/a | n/a | OOM |
| `moe600_mbs2_gbs32_moe_fusions_distopt` | 32 | 2 | 3 | 5198.3 | 12607.20 | 45.47 | 6.01% | 67.394 | slower |

Best config from the first sweep:

```text
moe600_mbs3_gbs48_moe_fusions
```

It improves over the MBS2 fused row from 46.5 to 60.13 TFLOP/s/GPU and from
6.15% to 7.95% MFU. This confirms the main single-GPU bottleneck is not
communication; it is insufficient useful work per kernel/step plus MoE runtime
overhead. MBS4 is beyond the current memory envelope: it OOMs in fused
vocab-parallel cross entropy while allocating an extra 1.95 GiB with only about
17 MiB free.

## Memory, FP8, And CUDA Graph Follow-Up

The follow-up applied the requested order: cleaner runtime rows, MBS4 memory
fit, FP8 delayed scaling, and partial TE CUDA Graphs. These rows used reduced
logging and no PyTorch profiler.

| Candidate | GBS | MBS | Counted steps | Median step ms | Median tok/s | TFLOP/s/GPU | MFU | Max reserved GB | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `moe600_mbs3_gbs48_clean_bf16` | 48 | 3 | 2 | 5429.8 | 18104.53 | 64.55 | 8.54% | 77.259 | ok |
| `moe600_mbs4_gbs64_clean_te_ce` | 64 | 4 | 0 | n/a | n/a | n/a | n/a | n/a | OOM in output matmul |
| `moe600_mbs4_gbs64_clean_native_ce_recompute` | 64 | 4 | 2 | 6624.45 | 19786.10 | 70.50 | 9.33% | 81.833 | ok |
| `moe600_mbs4_gbs64_fp8_delayed` | 64 | 4 | 2 | 6308.10 | 20778.36 | 74.10 | 9.80% | 79.335 | best short screen |
| `moe600_mbs5_gbs80_fp8_delayed` | 80 | 5 | 0 | n/a | n/a | n/a | n/a | n/a | OOM in attention |
| `moe600_mbs3_gbs48_fp8_delayed` | 48 | 3 | 2 | 5740.10 | 17125.83 | 61.05 | 8.08% | 74.870 | slower |
| `moe600_mbs3_gbs48_cuda_graph_te` | 48 | 3 | 2 | 5109.65 | 19238.89 | 68.60 | 9.07% | 79.337 | ok |
| `moe600_mbs4_gbs64_fp8_delayed_confirm` | 64 | 4 | 5 | 6565.50 | 19963.75 | 71.20 | 9.42% | 79.801 | best confirmed |

Current best confirmed config:

```text
moe600_mbs4_gbs64_fp8_delayed
```

Interpretation:

- MBS4 is now achieved. The previous MBS4 failure was a memory path issue, not
  a fundamental model-shape impossibility.
- Native fused CE plus selective `moe_act` recompute makes MBS4 fit, but sits at
  the edge of H100 memory.
- FP8 delayed scaling is useful mainly because it provides enough memory for
  MBS4 and lowers reserved memory versus BF16 MBS4. It does not yet produce a
  large Tensor Core speedup on this small/fine-grained MoE shape.
- MBS5 still does not fit, even with FP8; the latest failure was in attention
  with only about 393 MiB free.
- Partial TE CUDA Graphs run after adding `model.use_te_rng_tracker=true`, but
  the MBS3 graph row is still slower than confirmed MBS4 FP8.

## Previous MBS3 PyTorch Profile

This profile was captured before the MBS4 FP8 row became the best confirmed
throughput configuration. It is still useful for model-region bottlenecks, but
the current best row should be profiled with Nsight or a fresh PyTorch trace
before making kernel-level claims.

Profiler candidate:

```text
moe600_mbs3_gbs48_moe_fusions_torch_profile
```

Trace:

```text
external/Megatron-Bridge/nemo_experiments/default/torch_profile/rank-0.json.gz
```

Summary:

```text
outputs/pipeline_runs/h100_600m_moe_single_gpu/moe600_mbs3_gbs48_moe_fusions_torch_profile/torch_profile_summary.md
```

Bucket summary:

| Bucket | Profiled time | Share | Interpretation |
|---|---:|---:|---|
| other uncategorized PyTorch/runtime ops | 14538.761 ms | 45.53% | biggest unresolved bucket; needs Nsight/kernel naming and possibly CUDA graphs |
| expert grouped linear/GEMM | 5849.384 ms | 18.32% | useful MoE compute; still dominant sparse-expert cost |
| dense GEMM/linear | 2490.839 ms | 7.80% | reasonably compute-dense transformer work |
| optimizer/grad work | 2431.850 ms | 7.62% | visible but distributed optimizer was slower on one GPU |
| attention/softmax | 1902.803 ms | 5.96% | unfused path; likely gain once TE/FlashAttention runtime is fixed |
| MoE dispatch/permute/indexing | 1768.047 ms | 5.54% | still material even with permute fusion enabled |
| CUDA launch/sync runtime overhead | 1756.973 ms | 5.50% | points to many small kernels and graphing opportunity |
| router/top-k/load balancing | 874.995 ms | 2.74% | measurable, but not the top limiter |
| norm/activation | 312.029 ms | 0.98% | not currently important |
| communication | 8.850 ms | 0.03% | negligible on single GPU |

## Bottleneck Readout

Works relatively well:

- MBS4/GBS64 now fits with FP8 delayed scaling.
- Grouped GEMM plus permutation fusion is the right default for this 600M MoE.
- Communication is not the single-GPU problem.
- The run is now checkpoint-free, so measured step time is not polluted by save
  overhead.

Needs improvement:

- MFU is still only 9.42% confirmed, far from the 30% target.
- MBS5 does not fit yet.
- Attention is using the unfused backend because of the CUDA runtime conflict.
- The largest profiler bucket is non-GEMM/runtime-heavy work, which is exactly
  where Nsight and CUDA graphs should be used next.
- Expert compute is only part of the time; dispatch, router, optimizer, and
  launch overhead together are large enough that just adding more experts will
  not solve utilization.

## Next Optimization Runs

1. Fix the CUDA runtime conflict and rerun:
   `moe600_mbs3_gbs48_moe_fusions_attn_auto` or the equivalent best-row
   attention probe.
2. Rerun phase `nsys` on `moe600_mbs4_gbs64_fp8_delayed` for true CUDA
   kernel-family timing now that local `nsys` is available.
3. If the target is still 15-20%+ MFU on one H100, move to a larger model shape
   rather than spending too long on small-runtime fixes. This 600M-active row is
   still runtime-heavy.
4. For MBS5, try attention memory reducers first; the current MBS5 FP8 failure
   is in Transformer Engine attention, not in CE.
