# A40 B-Ladder MoE Optimization Handoff

Date: 2026-06-03

Repo:
`/scratch/hpc-prf-merlin/joel/megatron_bridge/multilingual-moe-scaling-a40/multilingual-megatron-study`

Branch:
`scaling/multilingual-moe-scaling-a40`

## Purpose

This note is the current handoff for the A40 B-ladder Switch-MoE optimization
work. It replaces the older EP2 profiler-era status. The current best result is
from the new clean EP1 replicated-expert pass, not from the older all-rank
profiler run.

Goal:

- Optimize B-scale MoE configs on A40 GPUs.
- Focus on B-ladder MoE rows, especially E16/E32.
- Reach or exceed `35%` MFU if possible on A40.

Current result:

- Best measured row: `b_e16_ep1_g2_mbs16_allgather_distopt_clean`
- Current best MFU: `32.16%`
- Current best throughput: `48.15 TFLOP/s/GPU`
- Current best median throughput: `100,284.62 tokens/s`
- Current best median step time: `2.614 s`
- 35% MFU gate: not reached yet.

## Executive Summary

The expert recommendation to try EP1 replicated experts on A40 was validated.
Removing EP all-to-all and raising micro-batch size from 8 to 16 improved the
best A40 B-ladder result from the previous `25.95%` MFU profile-era result to
`32.16%` MFU.

The current best A40 production candidate is:

```text
E16, 2 GPUs, 1 node, EP1, TP1, PP1, CP1, MBS16, GBS128,
dispatcher allgather/default, distributed optimizer on,
clean measurement, no PyTorch profiler
```

The remaining gap to the 35% gate is small enough to justify one more focused
EP1 memory-bound sweep:

- 35% target at A40 BF16 peak: about `52.40 TFLOP/s/GPU`
- Current best: `48.15 TFLOP/s/GPU`
- Remaining gap: about `4.25 TFLOP/s/GPU`
- Remaining MFU gap: about `2.84` percentage points

E32 replicated-expert rows and MBS32 rows OOM on A40 in the current setup.
This makes the next likely direction a narrow E16 EP1 g2 sweep near the memory
boundary, not broader EP/DeepEP work.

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
48.15 TFLOP/s/GPU / 149.7 = 32.16% MFU
```

## Important Status Change

Old status, now superseded:

- Best old profile-era row: `b_e16_ep2_g2_mbs8_alltoall_baseline_profile`
- Old best: `38.84 TFLOP/s/GPU`, `25.95% MFU`, `86,484.77 tokens/s`
- Main interpretation then: EP2 all-to-all, profiler overhead, and MoE token
  movement were limiting.

Current status:

- Best new clean row: `b_e16_ep1_g2_mbs16_allgather_distopt_clean`
- New best: `48.15 TFLOP/s/GPU`, `32.16% MFU`, `100,284.62 tokens/s`
- Main interpretation now: removing EP all-to-all was the highest-value move.
  The remaining blocker is fitting larger micro-batches or reducing overhead
  without causing OOM or recompute regressions.

Improvement:

```text
MFU:        25.95% -> 32.16%  (+6.21 points)
TFLOP/s:   38.84  -> 48.15   (+23.97%)
tokens/s:  86,485 -> 100,285 (+15.96%)
```

## Repository Changes In Current Pass

Config file:

```text
configs/scaling/thesis_switch_moe_scaling_law_a40.yaml
```

New stages added:

```text
a40_b_ladder_ep1_replicated_mbs_clean
a40_b_ladder_ep2_cuda_connections_probe
```

Runtime matrix fix:

```text
src/multilingual_megatron/experiments/throughput/run_bridge_scaling_matrix.py
```

The matrix materialization logic now reapplies runtime env tombstones after the
base profile merge. This matters because the A40 base profile inherited:

```text
CUDA_DEVICE_MAX_CONNECTIONS=1
```

For the clean EP1 and EP2 unset rows, YAML entries such as:

```yaml
CUDA_DEVICE_MAX_CONNECTIONS:
```

now really remove the inherited value from generated row configs.

Focused test coverage:

```text
tests/test_throughput_attempt_logs.py
```

Added coverage for:

- EP1 clean stage shape and expert-plan expectations.
- EP2 CUDA connection probe covering unset and values greater than 1.

## Validation Completed

Unit tests:

```bash
PYTHONPATH=src:. python -m unittest \
  tests.test_megatron_bridge_runtime_env \
  tests.test_megatron_bridge_recipe_overrides \
  tests.test_throughput_attempt_logs
```

Result:

```text
14 tests OK
```

Dry-run 1:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_a40.yaml \
  --stage a40_b_ladder_ep1_replicated_mbs_clean \
  --max-gpus 2 \
  --output-root outputs/a40_b_ladder_ep1_replicated_mbs_clean_dryrun_20260603_r2 \
  --dry-run \
  --parallelism 1 \
  --force
```

Result:

```text
8 rows generated successfully
all dry-run rows exit 0
```

Dry-run 2:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_a40.yaml \
  --stage a40_b_ladder_ep2_cuda_connections_probe \
  --max-gpus 2 \
  --output-root outputs/a40_b_ladder_ep2_cuda_connections_probe_dryrun_20260603_r2 \
  --dry-run \
  --parallelism 1 \
  --force
```

Result:

```text
5 rows generated successfully
all dry-run rows exit 0
```

Generated config checks:

- EP1 clean generated configs do not contain inherited
  `CUDA_DEVICE_MAX_CONNECTIONS=1`.
- EP2 unset generated config does not contain `CUDA_DEVICE_MAX_CONNECTIONS`.
- EP2 fixed-value generated configs keep the requested values.

## Current Stage 1: EP1 Replicated Clean Measurement

Stage:

```text
a40_b_ladder_ep1_replicated_mbs_clean
```

Real output root:

```text
outputs/a40_b_ladder_ep1_replicated_mbs_clean_real_20260603_r2
```

Important files:

```text
outputs/a40_b_ladder_ep1_replicated_mbs_clean_real_20260603_r2/analysis/mfu_ranked_results.csv
outputs/a40_b_ladder_ep1_replicated_mbs_clean_real_20260603_r2/analysis/promotion_report.md
```

Real command:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_a40.yaml \
  --stage a40_b_ladder_ep1_replicated_mbs_clean \
  --max-gpus 2 \
  --output-root outputs/a40_b_ladder_ep1_replicated_mbs_clean_real_20260603_r2 \
  --parallelism 1 \
  --force
```

Clean measurement settings:

```text
profiling.use_pytorch_profiler=false
profiling.record_memory_history=false
profiling.pytorch_profiler_collect_shapes=false
profiling.pytorch_profiler_collect_callstack=false
train_iters=200
warmup_iters=40
log_interval=20
global_batch_size=128
```

Runtime environment additions:

```text
BRIDGE_MOE_TOKEN_DROP_METRICS=0
BRIDGE_THROUGHPUT_WINDOW_SIZE=80
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NVTE_FUSED_ATTN=1
```

For the EP1 clean rows, inherited `CUDA_DEVICE_MAX_CONNECTIONS=1` is removed.

Common model/runtime overrides:

```text
mixed_precision=bf16_mixed
model.transformer_impl=transformer_engine
model.attention_backend=auto
model.gradient_accumulation_fusion=true
model.cross_entropy_loss_fusion=true
model.cross_entropy_fusion_impl=te
model.apply_rope_fusion=true
model.bias_dropout_fusion=true
model.persist_layer_norm=true
model.masked_softmax_fusion=true
model.moe_grouped_gemm=true
model.moe_permute_fusion=true
model.moe_router_fusion=true
model.moe_router_topk=1
model.moe_router_pre_softmax=true
model.moe_router_dtype=fp32
model.moe_expert_capacity_factor=null
model.moe_pad_expert_input_to_capacity=false
model.moe_shared_expert_overlap=false
train.manual_gc=true
train.manual_gc_interval=100
```

EP1 row set:

| Variant | Experts | GPUs | MBS | GBS | DistOpt | Status |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `b_e16_ep1_g2_mbs16_allgather_distopt_clean` | 16 | 2 | 16 | 128 | on | OK |
| `b_e16_ep1_g2_mbs32_allgather_distopt_clean` | 16 | 2 | 32 | 128 | on | OOM |
| `b_e16_ep1_g2_mbs16_allgather_nodistopt_clean` | 16 | 2 | 16 | 128 | off | OK |
| `b_e16_ep1_g2_mbs32_allgather_nodistopt_clean` | 16 | 2 | 32 | 128 | off | OOM |
| `b_e32_ep1_g2_mbs16_allgather_distopt_clean` | 32 | 2 | 16 | 128 | on | OOM |
| `b_e32_ep1_g2_mbs16_allgather_nodistopt_clean` | 32 | 2 | 16 | 128 | off | OOM |
| `b_e16_ep1_g1_mbs32_allgather_nodistopt_clean` | 16 | 1 | 32 | 128 | off | OOM |
| `b_e32_ep1_g1_mbs16_allgather_nodistopt_clean` | 32 | 1 | 16 | 128 | off | OOM |

EP1 promotion report summary:

```text
generated rows: 8
passing rows: 2
promoted rows: 0
failure counts: oom = 6
family status: tune
next action: focused MFU sweep
```

EP1 passing row results:

| Variant | TFLOP/s/GPU | MFU | Median tok/s | Median step | Max alloc | Max reserved | Mean GPU util | Est 12B GPU-h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `b_e16_ep1_g2_mbs16_allgather_distopt_clean` | 48.15 | 32.16% | 100,284.62 | 2.614 s | 34.804 GB | 39.288 GB | 93.85% | 66.477 |
| `b_e16_ep1_g2_mbs16_allgather_nodistopt_clean` | 45.86 | 30.64% | 95,540.49 | 2.744 s | 41.784 GB | 42.987 GB | 95.27% | 69.778 |

Interpretation:

- Distributed optimizer is better for this A40 EP1 shape.
- No-distopt uses substantially more memory and is slower.
- MBS16 fits for E16 EP1 g2.
- MBS32 does not fit.
- E32 replicated experts do not fit at MBS16 on A40 in this current recipe.

## Current Stage 2: EP2 CUDA_DEVICE_MAX_CONNECTIONS Probe

Stage:

```text
a40_b_ladder_ep2_cuda_connections_probe
```

Purpose:

- Test the expert concern that EP2 overlap was paired with
  `CUDA_DEVICE_MAX_CONNECTIONS=1`.
- Megatron-Core MoE guidance indicates EP all-to-all overlap requires
  `CUDA_DEVICE_MAX_CONNECTIONS > 1` when using expert parallel overlap.
- The probe used the current best EP2 g2 shape and varied only the connection
  setting.

Real output root:

```text
outputs/a40_b_ladder_ep2_cuda_connections_probe_real_20260603_r1
```

Important files:

```text
outputs/a40_b_ladder_ep2_cuda_connections_probe_real_20260603_r1/analysis/mfu_ranked_results.csv
outputs/a40_b_ladder_ep2_cuda_connections_probe_real_20260603_r1/analysis/promotion_report.md
```

Real command:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_a40.yaml \
  --stage a40_b_ladder_ep2_cuda_connections_probe \
  --max-gpus 2 \
  --output-root outputs/a40_b_ladder_ep2_cuda_connections_probe_real_20260603_r1 \
  --parallelism 1 \
  --force
```

Common EP2 shape:

```text
experts=16
GPUs=2
nodes=1
tp=1
pp=1
cp=1
ep=2
etp=1
dp=2
edp=1
micro_batch_size=8
global_batch_size=128
dispatcher=alltoall
model.overlap_moe_expert_parallel_comm=true
model.delay_wgrad_compute=true
distributed optimizer=true
train_iters=100
warmup_iters=20
log_interval=10
```

EP2 connection probe results:

| Variant | CUDA_DEVICE_MAX_CONNECTIONS | TFLOP/s/GPU | MFU | Median tok/s | Median step | Max reserved | Est 12B GPU-h |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `b_e16_ep2_g2_mbs8_alltoall_conn8_clean` | `8` | 45.69 | 30.52% | 95,557.90 | 2.743 s | 29.360 GB | 69.766 |
| `b_e16_ep2_g2_mbs8_alltoall_conn_unset_clean` | unset | 45.64 | 30.49% | 95,345.89 | 2.749 s | 29.392 GB | 69.921 |
| `b_e16_ep2_g2_mbs8_alltoall_conn2_clean` | `2` | 44.90 | 29.99% | 93,716.57 | 2.797 s | 29.115 GB | 71.136 |
| `b_e16_ep2_g2_mbs8_alltoall_conn4_clean` | `4` | 44.89 | 29.98% | 94,461.20 | 2.775 s | 29.366 GB | 70.576 |
| `b_e16_ep2_g2_mbs8_alltoall_conn1_clean` | `1` | 43.75 | 29.23% | 91,679.58 | 2.859 s | 29.111 GB | 72.717 |

Interpretation:

- The expert concern was valid: forcing `CUDA_DEVICE_MAX_CONNECTIONS=1` hurts
  EP2 all-to-all overlap on this A40 setup.
- `8` was the best fixed value in this short probe.
- Unset was essentially tied with `8`.
- The gain from fixing this is real but not enough to beat EP1.
- Do not force `CUDA_DEVICE_MAX_CONNECTIONS=1` for future EP2 MoE A40 rows.

## Profiler Status

No PyTorch profiler traces were collected for the two current clean ranking
stages. That was intentional.

Clean ranking disabled:

```text
profiling.use_pytorch_profiler=false
profiling.record_memory_history=false
profiling.pytorch_profiler_collect_shapes=false
profiling.pytorch_profiler_collect_callstack=false
```

Reason:

- The previous profile-era run likely under-reported production MFU because
  profiler/tracing perturbs timings.
- The current goal was to rank real training throughput first.
- The clean EP1 result alone improved from `25.95%` to `32.16%` MFU.

Previous profiler context remains useful, but it is no longer the current
ranking source. Prior profiling indicated that the main issues were not
attention after the CUDA/TE fixes, but rather:

- synchronization and launch/runtime overhead,
- MoE token dispatch and permutation work,
- NCCL communication from EP all-to-all,
- insufficient useful BF16 GEMM fraction at small effective per-expert token
  sizes.

Current evidence strengthens that interpretation because EP1 removed the
expert-parallel all-to-all and immediately became the best row.

For the next pass, profiling should be narrow:

- Profile only the current best row.
- Profile only one or two next candidate rows around the MBS memory boundary.
- Keep final ranking runs clean.

## Current Bottleneck Assessment

The remaining performance problem is now different from the previous handoff.

Previously:

- Main blocker appeared to be EP2 all-to-all communication plus profiler
  overhead, with only `25.95%` MFU observed.

Now:

- EP1 removes the largest MoE communication tax and reaches `32.16%` MFU.
- Memory capacity is the immediate limiter:
  - E16 EP1 MBS32 OOMs.
  - E32 EP1 MBS16 OOMs.
  - E16 EP1 MBS16 fits with distopt and leaves moderate headroom.
- The next useful gain likely comes from finding the largest fitting E16 EP1
  micro-batch just above 16, or from reducing memory pressure without adding
  too much recompute.

Current best memory numbers:

```text
E16 EP1 g2 MBS16 distopt:
  max allocated = 34.804 GB
  max reserved  = 39.288 GB
  max VRAM used = 85.49%

E16 EP1 g2 MBS16 no-distopt:
  max allocated = 41.784 GB
  max reserved  = 42.987 GB
  max VRAM used = 92.99%
```

The no-distopt memory result argues against disabling distributed optimizer on
A40 for this row.

## DeepEP And NVSHMEM Status

Do not spend more immediate A40 time on DeepEP.

Current empirical status:

- A separate A40 DeepEP/NVSHMEM environment was explored.
- Bridge DeepEP training was not a viable route on this A40/SM80 setup.
- The current successful production-style rows use:

```text
model.moe_token_dispatcher_type=allgather/default for EP1
model.moe_token_dispatcher_type=alltoall for EP2 probe
```

They do not use DeepEP.

Rationale:

- DeepEP is mainly a Hopper/SM90-oriented path in current upstream guidance.
- A40 is Ampere, compute capability 8.6.
- The measured EP1 route is already better than the EP2/DeepEP direction for
  this B-scale MoE setup.

## A40 Production Candidate

Use this as the current A40 B-ladder production candidate until a better row
is proven:

```text
variant: b_e16_ep1_g2_mbs16_allgather_distopt_clean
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
MBS: 16
GBS: 128
dispatcher: allgather/default
distributed optimizer: on
precision: bf16_mixed
profiler: off for ranking
CUDA_DEVICE_MAX_CONNECTIONS: unset
PYTORCH_CUDA_ALLOC_CONF: expandable_segments:True
```

Observed performance:

```text
median_tokens_per_second = 100,284.62
median_step_ms = 2,614.0
mean_model_tflops_per_gpu = 48.15
mean_mfu_pct_of_peak = 32.16
estimated_12b_gpu_hours = 66.477
```

## Recommended Next Experiment

Run a focused E16 EP1 g2 micro-batch boundary sweep.

Reason:

- MBS16 fits and is current best.
- MBS32 OOMs.
- The 35% MFU target is only about `2.84` MFU points away.
- Increasing MBS may improve useful Tensor Core occupancy and reduce launch
  overhead per token, if memory allows.

Suggested next rows:

| Variant direction | Experts | GPUs | EP | MBS | GBS | DistOpt | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| E16 EP1 g2 MBS18 | 16 | 2 | 1 | 18 | 144 | on | divisibility-safe probe |
| E16 EP1 g2 MBS20 | 16 | 2 | 1 | 20 | 160 | on | likely useful if memory fits |
| E16 EP1 g2 MBS24 | 16 | 2 | 1 | 24 | 192 | on | memory-risk probe |

Keep clean ranking settings:

```text
profiling.use_pytorch_profiler=false
train_iters=160-240
warmup_iters=40
log_interval=20 or 50
parallelism=1 for final ranking
```

Then profile only:

```text
current best: E16 EP1 g2 MBS16 distopt
best new candidate from MBS18/20/24 if it beats MBS16 or gets close
```

## What Would Count As A Win

Near-term:

- Any clean E16 EP1 g2 row above `32.16%` MFU is useful.
- A row above `33.5%` MFU would indicate the 35% target is still plausible on
  A40 with more tuning.
- A row at or above `35.0%` MFU can be promoted for the A40 B-ladder production
  run.

If MBS18/20/24 all OOM or fail to improve:

- Treat `b_e16_ep1_g2_mbs16_allgather_distopt_clean` as the best current A40
  B-ladder row.
- Use A40 for cost-efficient throughput rather than insisting on the 35% MFU
  gate.
- Reserve higher MFU gates for larger model scales or H100.

## Key Open Questions For Expert Review

1. Is there a memory-reducing option that can let E16 EP1 g2 run MBS20 or MBS24
   without adding enough recompute to erase the MFU gain?
2. Are there Bridge/Megatron flags for reducing activation/logit memory in this
   exact B-scale recipe that are lower cost than activation recompute?
3. Is the remaining 2.84 MFU point gap likely launch/runtime overhead that
   cannot be closed at this model scale on A40?
4. Should E32 be dropped from A40 EP1 production because replicated experts
   OOM, and EP2 E32 has lower MFU?
5. For EP2 fallback rows, should `CUDA_DEVICE_MAX_CONNECTIONS` be left unset or
   pinned to `8`? The short probe slightly favors `8`, but unset is essentially
   tied.

## Bottom Line

The current A40 B-ladder best is no longer the old EP2 profile row. The best
validated configuration is E16 EP1 g2 MBS16 with distributed optimizer, clean
measurement, and no forced `CUDA_DEVICE_MAX_CONNECTIONS=1`.

It reaches `32.16%` MFU. The next pass should focus narrowly on fitting a
slightly larger E16 EP1 micro-batch on 2 A40 GPUs, then profile only the best
row(s) to explain the remaining gap to 35%.
