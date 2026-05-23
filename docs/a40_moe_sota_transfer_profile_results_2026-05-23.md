# A40 MoE SOTA Transfer Profiling Results - 2026-05-23

This note records the short fixture-only A40 runs used to transfer the
compute-optimized Qwen MoE baseline to the Kimi, DeepSeek MLA, DeepSeek MLA+MTP,
and GLM-style MoE recipes. These runs are for MFU and bottleneck setup only, not
for data-quality or model-quality comparison.

## Policy

- GPU target: 3x A40, one node.
- Parallelism: `TP=1 PP=1 CP=1 EP=1 DP=3`.
- Rationale: keep all experts local initially and avoid expert-parallel
  all-to-all while measuring local architecture efficiency.
- Dispatcher: `model.moe_token_dispatcher_type=allgather`.
- MoE optimizations: grouped GEMM, permute fusion, router fusion, capacity
  factor `0.75`, no expert padding.
- Profiling:
  - Nsight Systems profiles for CUDA kernels, NCCL/API time, NVTX, OS runtime.
  - PyTorch profiler with rank `[0,1,2]`, tensor shapes, and CUDA memory
    snapshots.

## Main Fit Results

| Family | runnable shape | status | MFU | tok/s | TFLOP/s/GPU | max alloc |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 235B-A22B MoE | 600m_active, MBS3, GBS108 | ok | 37.93% | 54181.55 | 56.79 | 33.736 GB |
| Kimi K2/Kimi-style MLA MoE | 600m_active, MBS3 | OOM | - | - | - | - |
| DeepSeek V3 MLA+MTP MoE | 600m_active, MBS3 | OOM | - | - | - | - |
| DeepSeek V3 MLA MoE | 600m_active, MBS3 | OOM | - | - | - | - |
| GLM-4.5 Air MoE | 600m_active, MBS3 | OOM | - | - | - | - |
| Kimi K2/Kimi-style MLA MoE | 300m, MBS4, GBS144, CE-off | ok | 5.48% | 50666.07 | 8.20 | 38.670 GB |
| DeepSeek V3 MLA+MTP MoE | 300m, MBS3, GBS108, CE-off | ok | 6.19% | 41546.46 | 9.27 | 34.395 GB |
| DeepSeek V3 MLA MoE | 300m, MBS4, GBS144, CE-off | ok | 5.06% | 51818.72 | 7.57 | 37.470 GB |
| GLM-4.5 Air MoE | 300m, MBS3/MBS4, CE-off | OOM | - | - | - | - |
| GLM-4.5 Air MoE | 100m, MBS4, GBS144, CE-off | ok | 7.55% | 64882.13 | 11.30 | 30.145 GB |

Important: 600m MLA/GLM failures persisted after disabling cross-entropy loss
fusion. The observed OOM moved into MLA attention/softmax memory, so the limit is
not only the CE kernel.

## Nsight Profile Results

Profile output root:

```text
outputs/pipeline_runs/a40_moe_ep1_sota_transfer_nsys_profile_20260523/
```

Extracted CSV summaries:

```text
outputs/pipeline_runs/a40_moe_ep1_sota_transfer_nsys_profile_20260523/analysis/nsys_summary/
```

| Family | profiled shape | MFU | kernel bottleneck summary |
| --- | --- | ---: | --- |
| Qwen3 235B-A22B MoE | 600m_active, MBS3 | 38.25% | GEMM-heavy: `43.2%` GEMM, `18.1%` elementwise, `17.8%` copy/memory, `8.8%` attention, `6.0%` communication |
| Kimi MLA MoE | 300m, MBS3, CE-off | 5.44% | Fragmented: `36.2%` elementwise, `24.6%` copy/memory, `19.2%` GEMM, `16.4%` attention, `<1%` communication |
| DeepSeek MLA+MTP MoE | 300m, MBS3, CE-off | 6.13% | Fragmented: `37.4%` elementwise, `24.0%` copy/memory, `19.2%` GEMM, `15.2%` attention, `<1%` communication |
| DeepSeek MLA MoE | 300m, MBS3, CE-off | 5.00% | Fragmented: `36.3%` elementwise, `24.6%` copy/memory, `18.7%` GEMM, `16.9%` attention, `<1%` communication |
| GLM-4.5 Air MoE | 100m, MBS4, CE-off | 7.55% | Fragmented: `39.3%` elementwise, `23.2%` copy/memory, `19.4%` GEMM, `13.0%` attention, `<1%` communication |

Conclusion: under `EP=1`, communication is not the current blocker for the
MLA/GLM rows. The efficiency loss is dominated by small-kernel elementwise work,
copy/memory movement, and attention overhead. Qwen is much more GEMM-dominant,
which explains why it reaches the A40 target while the transferred MLA-family
recipes do not.

## PyTorch Profile Results

Profile output root:

```text
outputs/pipeline_runs/a40_moe_ep1_sota_transfer_torch_profile_20260523/
```

Coarse trace summary:

```text
outputs/pipeline_runs/a40_moe_ep1_sota_transfer_torch_profile_20260523/analysis/torch_profile_summary.csv
```

Each profiled row also has:

```text
runs/torch_profile/rank-0.json.gz
runs/torch_profile/rank-1.json.gz
runs/torch_profile/rank-2.json.gz
runs/memory_snapshot_0.pickle
runs/memory_snapshot_1.pickle
runs/memory_snapshot_2.pickle
```

The PyTorch profiler MFU is lower than clean/Nsight MFU because profiling and
memory-history snapshots add overhead. Use these rows for operator and memory
attribution, not the headline speed.

| Family | profiled shape | profiler MFU |
| --- | --- | ---: |
| Qwen3 235B-A22B MoE | 600m_active, MBS3 | 31.82% |
| Kimi MLA MoE | 300m, MBS3, CE-off | 4.68% |
| DeepSeek MLA+MTP MoE | 300m, MBS3, CE-off | 5.32% |
| DeepSeek MLA MoE | 300m, MBS3, CE-off | 4.30% |
| GLM-4.5 Air MoE | 100m, MBS4, CE-off | 6.79% |

## Interpretation

1. The Qwen-style MoE EP=1 baseline is the only current A40 row above 30% MFU.
   The profiled run reaches `38.25%` MFU with a GEMM-dominant kernel mix.
2. The transferred MLA-family recipes are not limited by EP communication in the
   EP=1 local-expert setting. Their communication share is below `1%` in the
   Nsight buckets.
3. Kimi/DeepSeek/GLM spend roughly `60%` of GPU kernel time in elementwise plus
   copy/memory buckets, before accounting for attention. That is the immediate
   local-efficiency bottleneck.
4. GLM is the most memory-constrained in this setup: 300m OOMs, and even 100m
   only fits at MBS4.
5. TP2 was tested earlier as a memory workaround, but this recipe path is not
   currently valid without deeper recipe changes: MoE+TP requires sequence
   parallel, while the current torch LayerNorm path rejects sequence parallel.

## Next Actions

1. Keep Qwen 600m EP=1 MBS3 as the A40 high-MFU reference.
2. For MLA/GLM, focus first on reducing local fragmentation and memory traffic:
   fused MLA attention path, fewer shape/copy transitions, fused RMSNorm/MLP
   paths, and lower-overhead router/permutation where possible.
3. Add a recipe-level sequence-parallel-compatible norm path before retrying TP2
   memory relief.
4. Only after local MLA/GLM rows become compute-dominant should EP>1 and
   all-to-all overlap be revisited.
