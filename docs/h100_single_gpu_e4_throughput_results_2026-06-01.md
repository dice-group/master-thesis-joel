# H100 Single-GPU E4 Throughput Results - 2026-06-01

## Scope

This note documents the current H100 local optimization state for the
multilingual thesis Switch-MoE ladder with four experts:

- Architecture family: `thesis_switch_moe`
- Expert count: `4`
- Hardware scope: single local H100
- Parallelism: `TP=1`, `PP=1`, `CP=1`, `EP=1`, `ETP=1`
- Sequence length: `2048`
- Global batch size: `128`
- Dispatcher: `model.moe_token_dispatcher_type=allgather`
- Router: `topk=1`, `router_dtype=fp32`, `router_pre_softmax=true`
- Precision: BF16 mixed unless explicitly marked FP8

The relevant matrix config is:

```text
configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml
```

The main run artifacts are under:

```text
outputs/pipeline_runs/h100_single_gpu_ep1_e4_batch_autotune/
outputs/pipeline_runs/h100_single_gpu_ep1_e4_selected_nsys/
outputs/pipeline_runs/h100_single_gpu_ep1_e4_selected_opt_sweep/
outputs/pipeline_runs/h100_single_gpu_ep1_e4_next_bottleneck_sweep/
```

## Promoted Configuration

The current promoted local H100 e4 baseline uses the same model/fusion settings
as the batch-autotuned rows, plus the loader-worker improvement:

```yaml
model.num_moe_experts=4
model.moe_token_dispatcher_type=allgather
model.overlap_moe_expert_parallel_comm=false
model.delay_wgrad_compute=false
dataset.num_workers=2
dataset.persistent_workers=true
dataset.pin_memory=true
```

The common stage-level fusions are enabled:

```yaml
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
```

CUDA graphs and FP8 are not promoted for this EP1/e4 setup.

## Current Promoted Baseline

These are the current safe promoted rows after loader-worker tuning:

| Ladder | GBS | MBS | GA | Tok/s/GPU | MFU | Reserved Memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A/e4 | 128 | 64 | 2 | 499512 | 27.10% | 65.41 GB |
| B/e4 | 128 | 32 | 4 | 248926 | 31.66% | 54.54 GB |
| C/e4 | 128 | 16 | 8 | 137414 | 34.42% | 50.48 GB |
| D/e4 | 128 | 8 | 16 | 80265 | 35.68% | 53.02 GB |

Loader-worker tuning improved throughput over the previous fixed-batch baseline
by:

- A/e4: `+4.27%`
- B/e4: `+2.55%`
- C/e4: `+0.46%`
- D/e4: `+0.56%`

Interpretation: data loading was worth fixing, especially for A/B, but it is
not the main remaining bottleneck for C/D.

## Profiler Diagnosis

Nsight on the selected e4 rows shows this is no longer a communication problem:

| Ladder | GPU Busy | Kernels | CUDA Runtime Calls | GEMM | Elementwise/Index | Copy | NCCL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A/e4 | 88.3% | 10682 | 30920 | 39.6% | 31.6% | 11.3% | 0.0% |
| B/e4 | 83.9% | 29816 | 88487 | 43.5% | 30.9% | 12.4% | 0.0% |
| C/e4 | 90.0% | 71918 | 202947 | 45.0% | 30.5% | 12.7% | 0.0% |
| D/e4 | 85.3% | 176086 | 489794 | 47.1% | 28.7% | 12.2% | 0.0% |

The active bottleneck is fragmented local MoE execution: many small
router/permutation/index/copy/elementwise kernels around the expert GEMMs. This
is why increasing MBS helps: it reduces gradient-accumulation microsteps and
therefore repeated local MoE launch overhead.

## Next-Bottleneck Sweep

Stage:

```text
h100_single_gpu_ep1_e4_next_bottleneck_sweep
```

Command:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_h100_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_single_gpu_ep1_e4_next_bottleneck_sweep \
  --stage h100_single_gpu_ep1_e4_next_bottleneck_sweep \
  --max-gpus 1 \
  --force
```

Results:

| Variant | Status | Tok/s/GPU | MFU | Reserved Memory | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| `e4_a_mbs128` | OOM | - | - | - | Do not chase for now |
| `e4_b_mbs64` | OOM | - | - | - | Needs memory relief or intermediate MBS |
| `e4_c_mbs32` | OK | 144623 | 36.29% | 84.21 GB | Best C, high memory |
| `e4_d_mbs16` | OK | 87735 | 38.77% | 78.13 GB | Best D, high memory |
| `e4_c_mbs32_cuda_graph_attn` | OK | 141508 | 35.61% | 84.21 GB | Slower than plain MBS32 |
| `e4_c_mbs32_cuda_graph_attn_router_preprocess` | OK | 142733 | 35.90% | 84.21 GB | Slower than plain MBS32 |
| `e4_c_mbs32_pad125` | OOM | - | - | - | Not viable at MBS32 |
| `e4_c_mbs32_alltoall_ep1` | OK | 143984 | 36.09% | 84.21 GB | Slightly slower than allgather |
| `e4_c_mbs32_fp8` | OK | 137807 | 34.60% | 80.20 GB | Lower memory, slower |
| `e4_d_mbs16_fp8` | OK | 84416 | 37.69% | 78.93 GB | Slower than BF16 |

B/e4 MBS64 also OOMed for the CUDA graph, pad125, alltoall EP1, and FP8
variants. The first FP8 attempt failed because
`model.moe_router_padding_for_fp8=true` is unsupported with the allgather
dispatcher; the flag was removed and the FP8 rows reran successfully for C/D.

## Decisions

- Lock D/e4 MBS8 as the safe low-memory baseline and D/e4 MBS16 as the
  high-throughput candidate.
- Keep C/e4 MBS16 as the safe low-memory baseline and C/e4 MBS32 as the
  high-throughput candidate.
- Keep B/e4 MBS32 for now. B/e4 MBS64 OOMs, so the next B improvement should
  test intermediate MBS or memory relief.
- Treat A/e4 as a small-model H100 utilization exception. A/e4 MBS128 OOMs,
  and A/e4 MBS64 remains below 35% MFU.
- Do not promote CUDA graphs for this shape. They work when the local MCore
  CUDA-graph import shim is disabled, but they are slower than plain BF16 MBS32.
- Do not promote alltoall EP1. It is slightly slower than allgather for C/e4.
- Do not promote FP8 for throughput. It runs after removing the unsupported
  router-padding flag, but it is slower than BF16 for C/D.
- Do not promote pad-to-capacity at the tested sizes; it OOMs.

## Next Work

The highest-value next optimization is memory relief, not more dispatcher or
graph tuning:

1. Test B/e4 intermediate MBS values such as MBS48 if the runner supports
   non-divisor gradient accumulation, or test GBS96/MBS48 as a systems
   ablation.
2. Test memory-reduction knobs that preserve throughput enough to enable larger
   MBS for B and reduce risk for C/D high-throughput rows.
3. Profile the best high-MBS C/D rows if they are candidates for promotion, to
   confirm whether the kernel mix shifts toward GEMM as expected.
4. For thesis reporting, keep both safe-memory and high-throughput rows because
   C/D high-MBS rows reserve 78-84 GB and may be less robust under longer
   training, validation, checkpointing, or less idle nodes.
