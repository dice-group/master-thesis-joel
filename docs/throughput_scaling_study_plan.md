# Throughput Scaling Study Plan

> Historical configuration reference: the retired scaling matrices in this document
> are preserved at Git revision `46775d9a23bc6b6934ebce0cd5180b4de832ef5c`.
> Recover them with `git show 46775d9a23bc6b6934ebce0cd5180b4de832ef5c:configs/scaling/<filename>`.
> Commands using those matrices require a separate checkout of that revision.

## Goal

Before launching longer T1.5 or larger training runs, measure how every
architecture family scales with model size and GPU count. The output should be
a throughput and cost matrix that answers:

- how fast each approach trains at each model scale
- where each approach hits a one-GPU memory or utilization wall
- how efficiently each approach uses 2, 4, 8, and multi-node GPU allocations
- how many GPU-hours a longer token budget would cost
- which architectures are worth promoting to real training runs

This is a measurement study, not a model-quality study. Runs should be short,
train-only, checkpoint-light, restartable, and cheap.

## Architecture Set

Include all current architecture families:

- `dense_gpt`
- `generic_moe`
- `qwen3_dense`
- `qwen3_30b_a3b_moe`
- `qwen3_235b_a22b_moe`
- `gemma3`
- `nemotron_hybrid`
- `kimi_k25_mla_moe`
- `deepseek_v3_mla_moe_mtp`

For sparse or hybrid models, report both total parameters and active
parameters/token. Fair comparison should not hide MoE total memory cost, but
training-time estimates should also expose active compute.

## Metrics To Record

Every probe row should include:

| Field | Meaning |
| --- | --- |
| `run_id` | Architecture family and scale label |
| `scale_label` | Example: `100m`, `300m`, `600m`, `1b3`, `2b7`, `8b`, `13b`, `27b` |
| `total_params` | Full trainable parameter count, including embeddings and all experts |
| `active_params` | Approximate active parameters/token |
| `non_embedding_params` | Useful when vocab size changes or dominates small models |
| `vocab_size` | Keep 128k for T1.5-style probes unless explicitly studying tokenizer effects |
| `seq_length` | Default 4096 |
| `num_layers`, `hidden_size`, `ffn_hidden_size` | Core shape |
| `num_experts`, `top_k` | MoE shape where applicable |
| `num_gpus`, `num_nodes` | Allocation size |
| `tp`, `pp`, `cp`, `ep`, `dp` | Parallelism plan |
| `micro_batch_size`, `global_batch_size` | Batch shape |
| `grad_accum_steps` | Derived from GBS, MBS, and data parallel size |
| `median_tok_s` | Main throughput metric |
| `median_step_ms` | Step latency |
| `max_allocated_gb` | Peak CUDA allocation |
| `oom_or_failed` | Failure classification |
| `estimated_12b_gpu_hours` | `12e9 / median_tok_s * num_gpus / 3600` |
| `estimated_100b_gpu_hours` | Same formula for larger planning |
| `scaling_efficiency` | Strong-scaling efficiency versus one-GPU baseline for the same model |

## Sparse Measurement Strategy

Do not run the full Cartesian product of architectures, sizes, and GPU counts.
Use staged sparse probing.

### Stage 0: Shape And Init Gate

Purpose: avoid wasting queue time on shapes that cannot instantiate.

For every architecture and size candidate:

- build the Megatron Bridge config
- count total and active parameters
- instantiate for one dry or one-step run
- record immediate config errors, missing kernels, and OOMs

This stage can use one GPU and tiny iteration counts. It should not tokenize new
data or run evaluation.

### Stage 1: One-GPU Model-Size Ladder

Purpose: measure the single-GPU throughput curve and memory wall for each
architecture.

Use this size ladder where the shape is meaningful for the architecture:

| Scale | Intent |
| --- | --- |
| `100m` | Existing T1 smoke anchor |
| `300m` | Small practical scaling point |
| `600m_active` | Current T1.5 target |
| `1b3` | First larger dense-style model |
| `2b7` | Near upper practical one-H100 dense training boundary |
| `6b_to_8b` | Probe only if memory policy allows it; likely OOM for dense Adam on one GPU |

For one GPU, stop increasing size for an architecture after two consecutive
OOMs or config failures. An OOM boundary is a valid result and should be
reported as such.

Recommended probe length:

- 10 warmup iterations
- 40 measured iterations
- no eval
- no benchmark stage
- no periodic checkpoint save
- fixed 4096 sequence length
- use the fastest stable attention path already found on Otus:
  `model.attention_backend=auto`, `NVTE_FUSED_ATTN=1`,
  `NVTE_FLASH_ATTN=0`, `NVTE_UNFUSED_ATTN=0`

This gives enough samples for a throughput estimate without spending meaningful
training compute.

### Stage 2: Multi-GPU Strong Scaling

Purpose: for a fixed model shape, measure how throughput improves as GPUs are
added.

For every architecture, run strong scaling at these shapes:

- `600m_active`: the current intended T1.5 class
- `largest_one_gpu_fit`: the largest shape that passed Stage 1
- `next_size_after_one_gpu_wall`: only on 2+ GPUs, to see whether model
  parallelism unlocks the next scale

GPU ladder:

| Allocation | Reason |
| --- | --- |
| 1 GPU | baseline |
| 2 GPUs, 1 node | tensor/expert parallel smoke |
| 4 GPUs, 1 node | intra-node scaling curve |
| 8 GPUs, 1 node | full-node efficiency |
| 16 GPUs, 2 nodes | only for shapes that scale well at 8 GPUs |
| 32 GPUs, 4 nodes | only for 13B/27B candidates that pass prior gates |

For dense models, prefer tensor parallelism first, then data parallelism after
the model fits. For MoE models, test expert parallelism once the single-node
path is stable. For hybrid Mamba/MLA/MTP models, keep the first multi-GPU probe
conservative and treat kernel or parallelism failures as first-class results.

### Stage 3: Weak Scaling / Promotion Candidates

Purpose: estimate whether larger models remain efficient when resources grow.

Only run this for architectures that pass Stage 2. Use a sparse diagonal
instead of all combinations:

| Approx scale | Suggested allocation |
| --- | --- |
| `600m_active` | 1 GPU |
| `1b3` to `2b7` | 2-4 GPUs |
| `6b_to_8b` | 4-8 GPUs |
| `13b` | 8-16 GPUs |
| `27b` | 16-32 GPUs |

This produces the curve the study needs without paying for every intermediate
grid point.

## Charts And Matrices

Generate these artifacts after every sweep:

1. `model_size_throughput_matrix.csv`
   One row per architecture and size on one GPU.

2. `gpu_scaling_matrix.csv`
   One row per architecture, size, and GPU count.

3. `training_time_estimates.csv`
   Estimated wall time and GPU-hours for 12B, 100B, and configurable token
   budgets.

4. `throughput_by_model_size.png`
   X-axis: active parameters or total parameters. Y-axis: median tok/s.

5. `memory_by_model_size.png`
   X-axis: total parameters. Y-axis: max allocated GB.

6. `gpu_scaling_efficiency.png`
   X-axis: GPU count. Y-axis: strong-scaling efficiency.

7. `cost_heatmap_12b.png`
   Rows: architectures. Columns: scale/GPU setting. Value: estimated GPU-hours.

8. `promotion_report.md`
   Human-readable summary with recommended next training candidates and known
   blockers.

## Implementation Plan

### 1. Add A Scale Registry

Extend `src/multilingual_megatron/pipeline/backends/megatron_bridge/study_bridge_recipes.py` so each architecture has a
family-specific scale registry rather than only fixed T1/T1.5 recipe functions.

The registry should expose:

- `architecture_family`
- `scale_label`
- `target_total_params`
- `target_active_params`
- generated Bridge recipe name
- generated tokenizer mapping
- recommended initial micro batch
- supported parallelism hints

The existing T1 and T1.5 recipes should become named entries in this registry,
not separate one-off logic.

### 2. Add A Scaling Sweep Driver

Add a new driver, for example:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_tokenizer_12b_fineweb200_otus \
  --matrix configs/scaling/otus_scaling_matrix.yaml \
  --output-root outputs/pipeline_runs/throughput_scaling_YYYYMMDD \
  --stage one_gpu
```

The driver should:

- materialize temporary resolved profiles
- submit Slurm jobs in bounded batches
- support `--stage init`, `--stage one_gpu`, `--stage strong`, and
  `--stage weak`
- skip completed rows
- retry lower micro batch after OOM when configured
- classify failures from logs
- write partial CSVs while jobs are still running
- never require long training runs

### 3. Add A Matrix Config

Create a declarative matrix file such as
`configs/scaling/otus_scaling_matrix.yaml` with:

- architecture families
- scale labels
- GPU ladders
- max walltime per probe
- warmup and measured iteration counts
- per-architecture exclusions
- promotion gates

The matrix config should be the source of truth for what gets measured.

### 4. Add Result Aggregation

Extend or reuse `multilingual_megatron.experiments.throughput.summarize_bridge_throughput` to aggregate
multiple probe roots into the required matrices and charts.

The aggregation should compute:

- median throughput after warmup
- memory peak
- estimated GPU-hours for arbitrary token budgets
- speedup versus one GPU
- scaling efficiency
- pass/fail classification

### 5. Keep The Probe Runtime Cheap

Default probe settings:

```text
train_iters = 50
warmup_excluded_iters = 10
eval_iters = 0
checkpoint save = disabled unless required for launcher correctness
seq_length = 4096
tokenized data = existing FineWeb T1.5 prefixes
```

For large multi-node probes, keep the first pass at 20-30 measured iterations.
Only rerun a point longer if the metric variance is too high or the result
would change a promotion decision.

## Promotion Rules

Promote an architecture/scale to a longer training candidate only if:

- the run is stable for at least 50 measured iterations
- memory headroom is at least 10-15 percent, or the micro batch is already at
  the intended conservative setting
- projected 12B wall time is acceptable for the study budget
- scaling efficiency is not collapsing when more GPUs are added
- the architecture is not blocked by missing critical kernels

Suggested first promotion categories:

- `green`: ready for 12B training
- `yellow`: technically runnable but needs kernel or memory optimization
- `red`: too slow, unstable, or blocked

## Current Known Blockers To Track

- Fused masked softmax is unavailable in the current environment:
  `scaled_masked_softmax_cuda` is missing.
- Forced Transformer Engine FlashAttention failed on Otus; TE auto/fused is
  currently the stable path.
- Gemma3 and Nemotron T1.5 OOM at micro batch 2 on one H100.
- Kimi and DeepSeek MLA/MoE/MTP paths are much slower than dense and standard
  MoE paths in the current one-GPU probes.
- Single-GPU MoE remains structurally inefficient because all experts live on
  one GPU while only top-k experts are active.
- Real multi-GPU MoE evaluation needs expert-parallel settings, not just data
  parallel scaling.

## Compute Budget Guardrails

The first sparse pass should stay below a small exploratory budget:

- one-GPU ladder: all architectures, short probes only
- strong scaling: only `600m_active`, `largest_one_gpu_fit`, and one unlocked
  larger shape per architecture
- weak scaling to 13B/27B: only after prior gates pass
- no run should be configured as a full token-budget training run

If a probe would require more than about 30-60 minutes wall time just to produce
a throughput estimate, treat that as a signal and either reduce measured
iterations or mark the point as impractical for the current study phase.

## Immediate Next Steps

1. Implement the scale registry and matrix config.
2. Implement `run_bridge_scaling_matrix.py` using the existing sweep driver as
   the starting point.
3. Add aggregation outputs for the matrices and charts above.
4. Run Stage 0 and Stage 1 on Otus.
5. Review the one-GPU memory and throughput curves.
6. Run Stage 2 only for shapes that passed the one-GPU gate.
7. Produce the promotion report before launching any longer training run.

## Implemented Entrypoints

The first implementation uses:

- `src/multilingual_megatron/pipeline/backends/megatron_bridge/scaling_registry.py` for Megatron-free scale metadata,
  recipe names, tokenizer mappings, and parameter estimates.
- `src/multilingual_megatron/pipeline/backends/megatron_bridge/study_bridge_recipes.py` for generated
  `*_scale_<label>_pretrain_config` Bridge recipes.
- `configs/scaling/otus_scaling_matrix.yaml` for the sparse Otus matrix.
- `multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix` for materialization,
  train-stage execution, failure classification, and aggregation.

Dry-run one row:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_tokenizer_12b_fineweb200_otus \
  --matrix configs/scaling/otus_scaling_matrix.yaml \
  --output-root outputs/pipeline_runs/throughput_scaling_dryrun \
  --stage init \
  --max-gpus 1 \
  --limit 1 \
  --dry-run \
  --force
```

Run the first real one-GPU probe pass:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_tokenizer_12b_fineweb200_otus \
  --matrix configs/scaling/otus_scaling_matrix.yaml \
  --output-root outputs/pipeline_runs/throughput_scaling_$(date +%Y%m%d) \
  --stage one_gpu \
  --max-gpus 1
```

Regenerate analysis after any partial run:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --base-profile bridge_arch_fair_t15_tokenizer_12b_fineweb200_otus \
  --matrix configs/scaling/otus_scaling_matrix.yaml \
  --output-root outputs/pipeline_runs/throughput_scaling_$(date +%Y%m%d) \
  --stage aggregate
```
