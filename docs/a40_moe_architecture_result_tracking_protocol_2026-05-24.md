# A40 MoE Architecture Result Tracking Protocol - 2026-05-24

## Purpose

Every architecture-efficiency run should report the exact configuration and the
profiler interpretation together. A raw MFU number is not enough for this study:
we need to know whether the run is GEMM-bound, attention/layout-bound,
communication-bound, memory-bound, or simply too small.

## Required Result Fields

For every completed, failed, or OOM row, record:

| field | requirement |
| --- | --- |
| architecture family | exact `family` key from the scaling matrix |
| variant label | exact `label` from the stage |
| config pointer | stage name and file path, usually `configs/scaling/a40_multinode_scaling_matrix.yaml` |
| output root | full `outputs/pipeline_runs/...` root |
| model scale | e.g. `300m`, `600m_active`, `1b3` |
| GPU shape | GPU count, node count if relevant, and GPU type |
| parallelism | `TP`, `PP`, `CP`, `EP`, `ETP`, `DP` |
| sequence and batch | `seq_length`, `micro_batch_size`, `global_batch_size`, train iterations |
| MoE knobs | top-k, expert count, capacity factor, padding, dispatcher, grouped GEMM, permute/router fusion |
| attention backend | transformer impl, attention backend, TE env vars, RoPE fusion state |
| measured performance | tok/s, median step time, TFLOP/s/GPU, MFU, GPU util, memory allocated/reserved |
| profiler artifacts | Nsight report path, bucket CSV, top kernels CSV, PyTorch profiler path if present |
| profiler buckets | GEMM, elementwise, copy/memory, attention, communication, router/dispatch, reduction/norm |
| hotspot summary | top kernels/operators and interpretation |
| decision | promote, keep diagnostic, rerun with changed config, or block with root cause |

## Current Locked Baselines

### DeepSeek TE-MLA MoE

Use this as the default DeepSeek MLA baseline until a larger TE-MLA row beats it:

```text
family=deepseek_v3_mla_moe_te
variant=deepseek_mla_te_auto_mbs8
stage=moe_ep1_mla_attention_backend_ablation
scale=300m
GPUs=3x A40
TP=1 PP=1 CP=1 EP=1
seq_length=2048
micro_batch_size=8
global_batch_size=288
model.transformer_impl=transformer_engine
model.attention_backend=auto
NVTE_FLASH_ATTN=0
NVTE_FUSED_ATTN=1
NVTE_UNFUSED_ATTN=0
model.apply_rope_fusion=false
```

Measured result: `217378.52` tok/s, `27.90` TFLOP/s/GPU, `18.64%` MFU.

Profiler buckets: GEMM `29.45%`, elementwise `36.92%`, copy/memory `15.03%`,
attention `5.63%`, communication `1.77%`.

Decision: MLA attention is fixed to GQA-control level. Scale model size and MoE
work next; do not keep debugging the attention backend for this row.

### Kimi TE-MLA MoE

Use this as the default Kimi MLA baseline until a larger TE-MLA row beats it:

```text
family=kimi_k25_mla_moe_te
variant=kimi_mla_te_fused_mbs8
stage=moe_ep1_mla_attention_backend_ablation
scale=300m
GPUs=3x A40
TP=1 PP=1 CP=1 EP=1
seq_length=2048
micro_batch_size=8
global_batch_size=288
model.transformer_impl=transformer_engine
model.attention_backend=fused
NVTE_FLASH_ATTN=0
NVTE_FUSED_ATTN=1
NVTE_UNFUSED_ATTN=0
model.apply_rope_fusion=false
```

Measured result: `197437.24` tok/s, `28.74` TFLOP/s/GPU, `19.20%` MFU.

Profiler buckets: GEMM `29.80%`, elementwise `36.64%`, copy/memory `15.07%`,
attention `5.16%`, communication `1.72%`.

Decision: MLA attention is fixed to GQA-control level. Scale model size and MoE
work next.

### DeepSeek GQA Control

Use this only as a control target, not as a target architecture:

```text
family=deepseek_v3_gqa_moe_control
variant=deepseek_gqa_control_repeat_mbs8
stage=moe_ep1_mla_attention_backend_ablation
scale=300m
GPUs=3x A40
TP=1 PP=1 CP=1 EP=1
seq_length=2048
micro_batch_size=8
global_batch_size=288
```

Measured result: `215965.73` tok/s, `28.54` TFLOP/s/GPU, `19.06%` MFU.

Profiler buckets: GEMM `28.15%`, elementwise `38.96%`, copy/memory `14.60%`,
attention `5.65%`, communication `1.25%`.

Decision: TE-MLA now matches this control, so attention backend repair is no
longer the main DeepSeek/Kimi bottleneck.

## Next Experiment Matrix

Run these next, in this order:

| priority | target | exact purpose |
| ---: | --- | --- |
| A | Kimi TE-MLA `600m_active`, `seq=2048`, MBS sweep | test whether larger active shape raises GEMM share and MFU |
| B | DeepSeek TE-MLA `600m_active`, `seq=2048`, MBS sweep | same for DeepSeek without MTP |
| C | DeepSeek TE-MLA+MTP `300m`, `seq=2048`, `MBS=8` | rerun MTP using the fixed TE-MLA path; old local-MLA MTP result is obsolete |
| D | DeepSeek TE-MLA+MTP `600m_active` if memory allows | test whether MTP plus bigger shape is useful or just memory pressure |
| E | TE-MLA capacity sweep | `capacity_factor=1.0/0.75/0.65/0.55`, no padding, top-k sweep `2/3/4`, max MBS that fits |
| F | GLM dense `1b3` exact Nsight | explain why GLM dense reaches about `39.37%` MFU before touching GLM MoE |

## Current Stop Rules

- Do not tune EP, DeepEP, or all-to-all overlap for Kimi/DeepSeek TE-MLA until
  `600m_active` local-efficiency rows are profiled.
- Do not tune GLM MoE capacity or EP yet. GLM MoE remains elementwise/copy
  bound and needs attention/layout repair.
- Do not spend A40 time on Gemma/Nemotron except as diagnostic coverage until
  exact profiler evidence suggests a clear optimization path.

## Report Template

Each future run-status document should include:

```text
Architecture:
Config pointer:
Output root:
Exact run command:
GPU shape:
Parallelism:
Sequence/batch:
MoE knobs:
Attention/backend knobs:
Performance:
Memory:
Profiler artifacts:
Profiler buckets:
Top hotspot kernels/operators:
Failure/OOM root cause:
Decision:
Next action:
```
