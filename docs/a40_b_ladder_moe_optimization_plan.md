# A40 B-Ladder MoE Optimization Plan

Status: `2026-06-03`

This branch now starts A40 optimization with the B ladder only. The first target
is the Switch-MoE B shape with expert counts `E={1,4,16,32}` and an explicit
A40 MFU gate of `35%`.

## Current Result After EP1 MBS Boundary Pass

The latest validated A40 result supersedes the earlier smoke/autoselect
baseline below. The current best row is:

```text
b_e16_ep1_g2_mbs22_gbs176_distopt_clean
```

Observed clean ranking result:

```text
experts = 16
GPUs = 2
EP = 1
MBS = 22
GBS = 176
distributed optimizer = on
median tokens/s = 103,899.46
median step = 3.469 s
model throughput = 49.86 TFLOP/s/GPU
MFU = 33.31%
max allocated = 42.607 GB
max reserved = 44.590 GB
```

The previous best EP2 profiler-era row was `25.95%` MFU. The EP1 replicated
expert pass therefore validated that removing expert-parallel all-to-all is the
highest-value A40 B-ladder change so far, and the follow-up MBS boundary sweep
showed that larger EP1 micro-batches improve MFU up to MBS22.

The 35% MFU gate is still not reached. MBS24 and MBS26 OOM, so the next planned
experiment should target runtime overhead and memory reduction rather than
larger micro-batches without a memory-saving lever.

## Historical Initial Plan

The sections below describe the initial B-ladder smoke/autoselect plan and the
first observations that led to the later EP1 clean pass.

The runnable matrix is:

```text
configs/scaling/thesis_switch_moe_scaling_law_a40.yaml
```

The B-only stages are:

| Stage | Purpose |
| --- | --- |
| `a40_b_ladder_shape_smoke` | Cheap launch, memory, and metadata smoke for B/E1, B/E4, B/E16, and B/E32 |
| `a40_b_ladder_mfu_autoselect` | Batch and parallelism sweep for B/E1, B/E4, B/E16, and B/E32 with `35%` MFU target |
| `a40_b_ladder_locked_confirm` | Placeholder confirmation stage for the selected B rows after the autoselect results are reviewed |

The 3-GPU EP1 rows use global batch `192` so they remain divisible by the
A40 node-local data-parallel size. The MFU-autoselect 6-GPU EP2 rows also use
global batch `192` for the same reason; the cheap shape-smoke 6-GPU row uses
global batch `96`.

The B ladder uses Transformer Engine with unfused attention on A40:

```text
model.attention_backend=unfused
NVTE_FUSED_ATTN=0
NVTE_UNFUSED_ATTN=1
```

This is intentional for the first A40 smoke/MFU pass. Existing A40 notes show
the TE fused-attention path can fail with mixed CUDA 12/13 runtime libraries,
so fused-attention rows should stay experimental until that runtime stack is
aligned.

Important scale note: the current runnable Bridge registry resolves
`thesis_b` as `12` layers, hidden size `768`, and about `190.3M` active
parameters. That is the existing runnable A40/H100 thesis scale label in this
branch. It differs from the smaller generated `multilingual_moe_v1` artifact
where ladder B is documented as `10` layers, hidden size `640`, and about
`135.2M` active parameters. Do not mix results from these two definitions
without first reconciling the scale registry.

## Preflight

Materialize the rows before submitting anything:

```bash
export A40_B_ROOT="outputs/pipeline_runs/a40_b_ladder_moe_$(date +%Y%m%d)"

PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_a40.yaml \
  --output-root "${A40_B_ROOT}_dryrun" \
  --stage a40_b_ladder_shape_smoke \
  --max-gpus 6 \
  --parallelism 1 \
  --force \
  --dry-run

PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_a40.yaml \
  --output-root "${A40_B_ROOT}_dryrun" \
  --stage a40_b_ladder_mfu_autoselect \
  --max-gpus 6 \
  --parallelism 1 \
  --force \
  --dry-run
```

## Stage 1: Shape Smoke

Run this first. It is intentionally short and should classify immediate config,
CUDA, NCCL, and memory-shape failures before the MFU sweep.

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_a40.yaml \
  --output-root "${A40_B_ROOT}" \
  --stage a40_b_ladder_shape_smoke \
  --max-gpus 6 \
  --parallelism 1 \
  --force
```

Avoid `--stop-on-failure` for the normal shape smoke because the intentionally
risky B/E32 EP1 row can OOM before the B/E32 EP2 fallback rows run. Use
`--stop-on-failure` only when debugging a specific launch failure.

Collect and aggregate after the smoke stage:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_a40.yaml \
  --output-root "${A40_B_ROOT}" \
  --stage a40_b_ladder_shape_smoke \
  --max-gpus 6 \
  --parallelism 1 \
  --collect-only
```

Observed A40 smoke result from `outputs/pipeline_runs/a40_b_ladder_moe_20260603_smoke`:

| Variant | GPUs | EP | GBS | MBS | Status | MFU % | TFLOP/s/GPU | Median tok/s | Max reserved GB |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `b_e1_ep1_g1_smoke` | 1 | 1 | 64 | 2 | ok | 18.34 | 27.45 | 30,741.37 | 8.779 |
| `b_e4_ep1_g1_smoke` | 1 | 1 | 64 | 2 | ok | 17.99 | 26.93 | 29,956.58 | 12.369 |
| `b_e16_ep1_g1_smoke` | 1 | 1 | 64 | 1 | ok | 15.06 | 22.54 | 24,927.64 | 25.554 |
| `b_e32_ep1_g1_smoke` | 1 | 1 | 64 | 1 | oom | 7.62 | 11.40 | 11,915.53 | 44.212 |
| `b_e16_ep2_g2_smoke` | 2 | 2 | 64 | 1 | ok | 12.95 | 19.39 | 44,431.94 | 15.779 |
| `b_e32_ep2_g2_smoke` | 2 | 2 | 64 | 1 | ok | 12.50 | 18.71 | 42,924.46 | 26.179 |
| `b_e32_ep2_g6_smoke` | 6 | 2 | 96 | 1 | ok | 9.02 | 13.50 | 94,641.38 | 26.156 |

None of the 8-step shape-smoke rows crossed the 35% MFU target. The immediate
optimization implication is that B/E32 needs EP2 or smaller memory pressure to
fit, while the next MFU work should tune batch size and attention/runtime
settings rather than promote any current shape-smoke row.

## Stage 2: MFU Autoselect

Run this only after the smoke rows are clean or have understandable fit
failures. This expands B-only candidates across micro-batch sizes and selected
EP/DP layouts.

The autoselect stage is high-MBS first. It now tests the largest valid
micro-batches before smaller fallback rows and filters invalid candidates where
`global_batch_size % (micro_batch_size * data_parallel_size) != 0`.

| Layout | Global batch | Data parallel | Highest valid MBS |
| --- | ---: | ---: | ---: |
| E1/E4/E16/E32, 1 GPU EP1 | 128 | 1 | 128 |
| E16/E32, 2 GPU EP2 | 128 | 2 | 64 |
| E1/E4, 3 GPU EP1 | 192 | 3 | 64 |
| E16/E32, 6 GPU EP2 | 192 | 6 | 32 |

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_a40.yaml \
  --output-root "${A40_B_ROOT}" \
  --stage a40_b_ladder_mfu_autoselect \
  --max-gpus 6 \
  --parallelism 3 \
  --force

PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_a40.yaml \
  --output-root "${A40_B_ROOT}" \
  --stage aggregate
```

Review:

```text
${A40_B_ROOT}/analysis/all_probe_results.csv
${A40_B_ROOT}/analysis/mfu_ranked_results.csv
${A40_B_ROOT}/analysis/batch_autotune_selection.csv
${A40_B_ROOT}/analysis/promotion_report.md
```

## Promotion Rules

Promote a B/E row only if:

- status is `ok`
- MFU is at least `35%` on the A40 denominator `149.7` TFLOP/s/GPU
- max reserved memory is at or below `40GB`
- token-drop metrics show no zero-kept tokens for production candidates
- the row is selected from the matrix output, not from a manual one-off launch

The autoselect stage keeps dropless routing settings by default:

```text
model.moe_expert_capacity_factor=null
model.moe_pad_expert_input_to_capacity=false
```

That is intentional. Rows should not win by silently dropping routed tokens.
