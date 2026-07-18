# A/B-v2 H100 Performance Readiness

Date: 2026-07-18  
Scope: the frozen A/B-v2 K={1,12,50,200}, E={1,4,16,32} protocol on one H100
per training trajectory. This is a systems-performance note; it does not
change the scientific recipe.

## Decision

The training implementation is healthy and has been rechecked on the actual
A/B-v2 paths. The full frozen protocol cannot be certified to fit within a
`500` H100 GPU-hour ceiling, because its fixed full per-language validation
workload alone costs roughly `350--365` H100 GPU-hours. Do not submit the full
production graph until the validation-budget policy is explicitly changed or
the `500`-hour ceiling is raised.

The production performance recipe remains:

- BF16, dropless top-1 MoE, no token dropping or capacity padding;
- `CUDA_DEVICE_MAX_CONNECTIONS=8`;
- no CUDA graphs; and
- the frozen A/B-v2 microbatch/global-batch ramp policy.

These choices preserve comparability with the existing A/B-v2 manifest.

## Recheck results

Each row was a clean long H100 probe on the production model/data path. Values
are final-window token throughput per GPU; no row had an OOM, non-finite loss,
or token-drop failure.

| Ladder / experts | Global batch | Microbatch | tok/s/GPU | MFU | Reserved memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| A / E1 | 128 | 64 | 664,244 | 27.54% | 59.84 GB |
| A / E4 | 128 | 64 | 575,824 | 23.84% | 39.89 GB |
| A / E16 | 128 | 64 | 559,539 | 23.23% | 44.23 GB |
| A / E32 | 128 | 64 | 495,265 | 20.40% | 50.20 GB |
| B / E1 | 128 | 64 | 341,489 | 33.15% | 91.96 GB |
| B / E4 | 128 | 64 | 311,909 | 30.29% | 68.77 GB |
| B / E16 | 128 | 64 | 293,472 | 28.45% | 82.96 GB |
| B / E32 | 128 | 32 | 246,492 | 23.82% | 70.70 GB |

The slowest production row, B/E32, is not regressing: its previous best
no-graph result was `247,003` tok/s/GPU, only `0.21%` above the new
`246,492` tok/s/GPU recheck. The raw training projection from these
measurements is `363.0` H100 GPU-hours, before small ramp, checkpoint, and
restart overheads.

Source: `outputs/pipeline_runs/h100_ab_v2_performance_20260718_recheck2/analysis/long_performance_recheck.json`.

## Profile-guided bottleneck decision

An integrated Nsight Systems capture profiled B/E32 steps 180--210 with the
same production launch path. GPU kernel time is dominated by Transformer
Engine GEMMs (`46.75%`). Routing (`0.58%`) and dispatch/permute (`1.93%`) are
small, so a router rewrite, expert-parallel change, or dispatcher work would
not be a justified next optimization.

| Kernel group | GPU time |
| --- | ---: |
| Transformer Engine GEMM | 46.75% |
| Torch elementwise | 16.10% |
| Attention | 10.32% |
| Normalization / activation | 9.12% |
| Dispatch / permute | 1.93% |
| Router | 0.58% |

Source: `outputs/pipeline_runs/h100_ab_v2_nsys_b_e32_20260718/analysis/nsys/phase_summary.json` and its `.nsys-rep` capture. This follows the
NVIDIA guidance to diagnose CUDA-graph and kernel-level bottlenecks with
Nsight Systems before changing the recipe.

## Controlled candidate result

The profile motivated one low-risk communication-launch test only:
`CUDA_DEVICE_MAX_CONNECTIONS=1` versus the frozen value `8`, on B/E32 at the
same `GBS=128`, `MBS=32`.

| Setting | tok/s/GPU | Change from value 8 | Decision |
| --- | ---: | ---: | --- |
| `CUDA_DEVICE_MAX_CONNECTIONS=8` | 246,492 | baseline | retain |
| `CUDA_DEVICE_MAX_CONNECTIONS=1` | 244,743 | -0.71% | reject |

The candidate does not improve throughput and is not promoted. Earlier local
optimization records also rejected FP8 and tensor-parallel changes on this
path. Larger batch changes would modify the frozen optimization/batch-ramp
design and are not silently substituted as a performance change.

Source: `outputs/pipeline_runs/h100_ab_v2_cuda_connections_1_b_e32_20260718/analysis/long_performance_recheck.json`.

## Cost gate

The frozen validation prefix manifest specifies the following full evaluation
load. K1 deliberately evaluates the K200 language panel zero-shot.

| Evaluation group | Total forward tokens |
| --- | ---: |
| K1 | 134,210,144,156 |
| K12 | 10,560,552,552 |
| K50 | 41,206,098,956 |
| K200 | 134,210,144,156 |
| **All A/B production validation** | **320,186,939,820** |

This is `176` production validation jobs and `20,328` language-level
evaluations. Measured evaluator throughput is `265k--301k` tokens/s/GPU;
including observed per-language evaluation overhead, the full validation is
approximately `350--365` H100 GPU-hours. Therefore:

| Component | H100 GPU-hours |
| --- | ---: |
| Training, raw measured projection | about 363 |
| Frozen full validation | about 350--365 |
| **Protocol total, before small training overheads** | **about 713--728** |

The `500` H100 GPU-hour target is feasible for training alone, but not for the
currently frozen training-plus-full-validation protocol. The required next
decision is scientific rather than systems-oriented: either reduce the
validation cadence/panel under an explicitly documented analysis rule, or
approve the higher budget. No production submission is appropriate before
that decision.

## NVIDIA references

- NVIDIA Megatron Bridge, [CUDA Graphs](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/cuda-graphs.html).
- NVIDIA Megatron Bridge, [Performance Guide](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-guide.html).
- NVIDIA Nsight Systems, [User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/).
- NVIDIA Megatron Core, [Mixture-of-Experts guide](https://docs.nvidia.com/megatron-core/developer-guide/0.17.0/user-guide/features/moe.html).
