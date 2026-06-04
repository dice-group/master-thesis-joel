# A40 B-Ladder MoE Optimization Handoff

Date: 2026-06-03

Repo:
`/scratch/hpc-prf-merlin/joel/megatron_bridge/multilingual-moe-scaling-a40/multilingual-megatron-study`

Branch:
`scaling/multilingual-moe-scaling-a40`

## Purpose

This note summarizes the current A40 B-ladder Switch-MoE optimization state for
expert review. It supersedes both the older EP2 profiler-era handoff and the
first EP1 clean handoff.

Goal:

- Optimize B-scale MoE configs on A40 GPUs.
- Focus on B-ladder MoE rows, especially E16/E32.
- Reach or exceed `35%` MFU if possible on A40.

Current result:

- Best measured row: `b_e16_ep1_g2_mbs22_gbs176_distopt_clean`
- Current best MFU: `33.31%`
- Current best throughput: `49.86 TFLOP/s/GPU`
- Current best median throughput: `103,899.46 tokens/s`
- Current best median step time: `3.469 s`
- Current best estimated 12B GPU-hours: `64.165`
- 35% MFU gate: not reached yet.

## Executive Summary

The expert's narrow EP1 memory-bound MBS sweep was implemented and run on A40.
It improved the A40 B-ladder best result from `32.16%` MFU at MBS16 to
`33.31%` MFU at MBS22.

Current best A40 production candidate:

```text
E16, 2 GPUs, 1 node, EP1, TP1, PP1, CP1, MBS22, GBS176,
dispatcher allgather/default, distributed optimizer on,
clean measurement, no PyTorch profiler
```

The boundary is now clear:

- MBS16, MBS18, MBS20, and MBS22 fit and improve monotonically.
- MBS24 and MBS26 OOM.
- MBS22 is close to the memory ceiling: `42.607 GB` max allocated,
  `44.590 GB` max reserved, and `96.47%` max VRAM used.

The remaining gap to the 35% gate is smaller but still real:

- 35% target at A40 BF16 peak: `52.395 TFLOP/s/GPU`
- Current best: `49.86 TFLOP/s/GPU`
- Remaining gap: `2.535 TFLOP/s/GPU`
- Remaining MFU gap: `1.69` percentage points
- Needed speedup from current best: about `5.1%`

## Hardware And MFU Denominator

Configured hardware:

```text
hardware = a40
peak_tflops_per_gpu = 149.7
mfu_gate_pct = 35.0
```

The 35% gate corresponds to:

```text
149.7 * 0.35 = 52.395 TFLOP/s/GPU
```

The current best row reached:

```text
49.86 TFLOP/s/GPU / 149.7 = 33.31% MFU
```

## Progression So Far

Historical bests:

| Stage | Best row | TFLOP/s/GPU | MFU | Median tok/s | Interpretation |
| --- | --- | ---: | ---: | ---: | --- |
| EP2 profiler-era | `b_e16_ep2_g2_mbs8_alltoall_baseline_profile` | 38.84 | 25.95% | 86,484.77 | EP2 all-to-all/profiler-era baseline |
| EP1 replicated clean | `b_e16_ep1_g2_mbs16_allgather_distopt_clean` | 48.15 | 32.16% | 100,284.62 | Removing EP all-to-all was the largest gain |
| EP1 MBS boundary clean | `b_e16_ep1_g2_mbs22_gbs176_distopt_clean` | 49.86 | 33.31% | 103,899.46 | Larger MBS helps until memory ceiling |

Improvement from old EP2 profiler-era best to current best:

```text
MFU:        25.95% -> 33.31%  (+7.36 points)
TFLOP/s:   38.84  -> 49.86   (+28.37%)
tokens/s:  86,485 -> 103,899 (+20.14%)
```

Improvement from first EP1 MBS16 clean best to current best:

```text
MFU:        32.16% -> 33.31%  (+1.15 points)
TFLOP/s:   48.15  -> 49.86   (+3.55%)
tokens/s:  100,285 -> 103,899 (+3.60%)
```

## Implemented Stage

Config file:

```text
configs/scaling/thesis_switch_moe_scaling_law_a40.yaml
```

New stage:

```text
a40_b_ladder_ep1_mbs_boundary_clean
```

Purpose:

- Repeat MBS16 as a noise-control row.
- Sweep E16 EP1 g2 MBS just above 16.
- Keep GBS = MBS * DP * 4, with DP=2, so each row uses 4 gradient
  accumulation microsteps.
- Keep clean measurement discipline and no profiler.

Stage settings:

```text
train_iters=200
warmup_iters=40
log_interval=20
parallelism=1
profiling.use_pytorch_profiler=false
profiling.record_memory_history=false
profiling.pytorch_profiler_collect_shapes=false
profiling.pytorch_profiler_collect_callstack=false
BRIDGE_MOE_TOKEN_DROP_METRICS=0
BRIDGE_THROUGHPUT_WINDOW_SIZE=80
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NVTE_FUSED_ATTN=1
CUDA_DEVICE_MAX_CONNECTIONS=unset
```

Common model/runtime shape:

```text
mixed_precision=bf16_mixed
model.transformer_impl=transformer_engine
model.attention_backend=auto
model.num_moe_experts=16
model.moe_token_dispatcher_type=allgather
model.moe_grouped_gemm=true
model.moe_permute_fusion=true
model.moe_router_fusion=true
model.moe_router_topk=1
model.moe_router_pre_softmax=true
model.moe_router_dtype=fp32
model.moe_expert_capacity_factor=null
model.moe_pad_expert_input_to_capacity=false
model.moe_shared_expert_overlap=false
model.gradient_accumulation_fusion=true
model.cross_entropy_loss_fusion=true
model.cross_entropy_fusion_impl=te
model.apply_rope_fusion=true
model.bias_dropout_fusion=true
model.persist_layer_norm=true
model.masked_softmax_fusion=true
ddp.use_distributed_optimizer=true
optimizer.use_distributed_optimizer=true
ddp.overlap_grad_reduce=true
ddp.overlap_param_gather=true
train.manual_gc=true
train.manual_gc_interval=100
```

Validation:

```bash
PYTHONPATH=src:. python -m unittest \
  tests.test_megatron_bridge_runtime_env \
  tests.test_megatron_bridge_recipe_overrides \
  tests.test_throughput_attempt_logs
```

Result:

```text
15 tests OK
```

Dry-run:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_a40.yaml \
  --stage a40_b_ladder_ep1_mbs_boundary_clean \
  --max-gpus 2 \
  --output-root outputs/a40_b_ladder_ep1_mbs_boundary_clean_dryrun_20260603_r1 \
  --dry-run \
  --parallelism 1 \
  --force
```

Dry-run result:

```text
6 rows generated successfully
all dry-run rows exit 0
generated MBS20 config had no CUDA_DEVICE_MAX_CONNECTIONS entry
```

Real run:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_a40.yaml \
  --stage a40_b_ladder_ep1_mbs_boundary_clean \
  --max-gpus 2 \
  --output-root outputs/a40_b_ladder_ep1_mbs_boundary_clean_real_20260603_r1 \
  --parallelism 1 \
  --force
```

## Real Run Artifacts

Output root:

```text
outputs/a40_b_ladder_ep1_mbs_boundary_clean_real_20260603_r1
```

Important files:

```text
outputs/a40_b_ladder_ep1_mbs_boundary_clean_real_20260603_r1/analysis/mfu_ranked_results.csv
outputs/a40_b_ladder_ep1_mbs_boundary_clean_real_20260603_r1/analysis/promotion_report.md
```

Promotion report summary:

```text
generated rows: 6
passing rows: 4
promoted rows: 0
failure counts: oom = 2
best row: b_e16_ep1_g2_mbs22_gbs176_distopt_clean
family status: tune
next action: focused MFU sweep
```

## MBS Boundary Results

| Variant | MBS | GBS | Status | TFLOP/s/GPU | MFU | Median tok/s | Median step | Max alloc | Max reserved | Max VRAM | Est 12B GPU-h |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `b_e16_ep1_g2_mbs22_gbs176_distopt_clean` | 22 | 176 | OK | 49.86 | 33.31% | 103,899.46 | 3.469 s | 42.607 GB | 44.590 GB | 96.47% | 64.165 |
| `b_e16_ep1_g2_mbs20_gbs160_distopt_clean` | 20 | 160 | OK | 49.39 | 32.99% | 102,845.13 | 3.186 s | 40.001 GB | 41.412 GB | 89.89% | 64.822 |
| `b_e16_ep1_g2_mbs18_gbs144_distopt_clean` | 18 | 144 | OK | 48.77 | 32.58% | 101,553.72 | 2.904 s | 37.368 GB | 38.304 GB | 83.46% | 65.647 |
| `b_e16_ep1_g2_mbs16_gbs128_distopt_control` | 16 | 128 | OK | 48.09 | 32.12% | 100,215.61 | 2.616 s | 34.804 GB | 39.288 GB | 85.49% | 66.523 |
| `b_e16_ep1_g2_mbs24_gbs192_distopt_clean` | 24 | 192 | OOM | | | | | | | | |
| `b_e16_ep1_g2_mbs26_gbs208_distopt_clean` | 26 | 208 | OOM | | | | | | | | |

OOM details:

```text
MBS24: torch.OutOfMemoryError in tensor_parallel/layers.py matmul.
       Tried to allocate 5.86 GiB with about 5.82 GiB free.
       Process had 38.60 GiB in use.

MBS26: torch.OutOfMemoryError in tensor_parallel/layers.py matmul.
       Tried to allocate 6.35 GiB with about 2.97 GiB free.
       Process had 41.44 GiB in use.
```

## Current Bottleneck Assessment

The bottleneck is now clearly the A40 memory boundary plus residual
launch/runtime overhead.

Evidence:

- Increasing MBS from 16 to 22 improves MFU monotonically.
- MBS22 reaches `33.31%` MFU but is very close to memory exhaustion.
- MBS24 and MBS26 OOM before producing useful timing.
- EP2 with corrected CUDA connection settings still peaked around `30.52%`
  MFU and is not the production path.
- No-distopt was previously slower and used more memory, so it remains the
  wrong direction for this shape.

MBS22 is probably the largest clean no-recompute E16 EP1 g2 row that fits on
this A40 setup.

## Current Production Candidate

Use this as the current A40 B-ladder production candidate until a better row is
proven:

```text
variant: b_e16_ep1_g2_mbs22_gbs176_distopt_clean
experts: 16
GPUs: 2
nodes: 1
TP: 1
PP: 1
CP: 1
EP: 1
ETP: 1
DP: 2
EDP: 2
MBS: 22
GBS: 176
gradient accumulation microsteps: 4
dispatcher: allgather/default
distributed optimizer: on
precision: bf16_mixed
profiler: off for ranking
CUDA_DEVICE_MAX_CONNECTIONS: unset
PYTORCH_CUDA_ALLOC_CONF: expandable_segments:True
```

Observed performance:

```text
median_tokens_per_second = 103,899.46
median_step_ms = 3,469.2
mean_model_tflops_per_gpu = 49.86
mean_mfu_pct_of_peak = 33.31
estimated_12b_gpu_hours = 64.165
```

## Recommended Next Experiment

The expert decision tree said that if the best larger-MBS row lands in the
`33.5-34.9%` band, run CUDA graph and CPU affinity probes. This row landed at
`33.31%`, just below that band but close enough that the same next step is
reasonable because MBS24 is a confirmed OOM.

Recommended next stage:

```text
a40_b_ladder_ep1_mbs22_runtime_overhead_clean
```

Suggested rows:

1. Repeat MBS22 clean control.
2. MBS22 with conservative attention-only CUDA graphs:
   `model.cuda_graph_impl=transformer_engine`,
   `model.cuda_graph_scope=[attn]`,
   `model.cuda_graph_warmup_steps=3`,
   `model.use_te_rng_tracker=true`,
   `rng.te_rng_tracker=true`.
3. MBS22 CPU-affinity diagnostic after inspecting `nvidia-smi topo -m`,
   `numactl -H`, and `lscpu -e=CPU,NODE,SOCKET,CORE`.
4. If more memory is needed for CUDA graphs, test MBS20 with the same graph
   settings, because it has lower memory pressure and still reached `32.99%`.

Memory-rescue options for a later pass:

- Precision-aware optimizer if Bridge exposes it:
  `optimizer.use_precision_aware_optimizer=true`,
  `optimizer.exp_avg_dtype=bf16`,
  `optimizer.exp_avg_sq_dtype=bf16`.
- Selective recompute only if needed:
  `model.recompute_granularity=selective`,
  `model.recompute_modules=[moe_act]`.

Avoid for the next pass:

- Full activation recompute; likely too expensive for a remaining `5.1%`
  throughput gap.
- E32 EP1; already OOM at MBS16.
- MBS24/26 without a memory-reduction lever.
- EP2 as the primary path.
- DeepEP during the 35% A40 push.

## Key Open Questions For Expert Review

1. Is MBS22 close enough to the memory ceiling that CUDA graphs should be tested
   first on MBS20 instead?
2. Which Bridge/Megatron CUDA graph flags are valid for attention-only graphing
   with this exact Bridge stack?
3. Can precision-aware optimizer realistically free enough memory for MBS24
   without destabilizing a from-scratch multilingual pretraining run?
4. Is selective `moe_act` recompute likely to preserve the MBS24 throughput
   gain, or would it erase the remaining 5.1% needed for 35% MFU?
5. Should the current production candidate use GBS176, or should MBS22 be
   treated only as a hardware-throughput row if final optimizer-equivalent
   training must keep GBS128?

## Bottom Line

The current A40 B-ladder best is E16 EP1 g2 MBS22 with distributed optimizer,
clean measurement, and no forced `CUDA_DEVICE_MAX_CONNECTIONS=1`.

It reaches `33.31%` MFU. MBS24 and MBS26 OOM, so the next optimization pass
should stop increasing MBS and instead target the remaining runtime overhead or
memory-reduction levers needed to close the last `1.69` MFU points.
