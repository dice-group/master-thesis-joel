# A40 Multi-Node Throughput Optimization Plan

## Goal

Use the currently available A40 nodes as a portable systems and throughput
optimization harness before moving the same study to H100. The A40 runs should
prove that multi-node Megatron Bridge training, Slurm launch wiring, NCCL,
metrics extraction, and architecture scaling sweeps work reliably.

This is not meant to produce final H100 MFU numbers. It should produce:

- validated A40 Slurm profiles and generated scaling configs
- A40-normalized MFU and throughput measurements
- stable multi-node launch behavior for 1, 3, and 6 GPUs during the current
  Stage 1/2 work
- a shortlist of dense-GPT and Generic Switch MoE parallelism patterns to retry
  on H100
- clear failure classifications for OOM, NCCL, invalid parallelism, and kernel
  issues

## Current Branch Scope

This branch is scoped to the phase-1 multilingual scaling-law architecture:

- `dense_gpt` for dense calibration and launcher/MFU baselines
- `generic_moe` for the Generic Switch MoE path used by the scaling study

Do not add or actively benchmark Kimi, DeepSeek, Qwen-MoE, GLM, or other
architecture-comparison rows on this branch. Historical notes may mention those
families only as prior context; they are not part of the current Stage 1/2 plan.

Current focus:

1. Stage 1: basis MFU tuning on dense GPT and Generic Switch MoE rows.
2. Stage 2: transfer checks across neighboring Generic Switch MoE sizes and EP
   settings.
3. Stage 3: mini scaling-law rehearsal, deferred.
4. Stage 4: H100 replay, deferred until H100 nodes are available.

## Hardware And Transfer Assumptions

Current A40 shape:

- partition: `gpu_a40`
- usable QoS: `nocont`
- GPUs per node: 3
- maximum planned nodes: 10
- maximum planned GPUs: 30
- MFU denominator: 149.7 dense BF16/FP16 Tensor TFLOP/s/GPU
- current node exception: `fpga1710` produced `nvmlInit_v2() failed:
  Driver/library version mismatch` during a 30-GPU NCCL startup; exclude it
  until the node image/driver stack is repaired

What transfers to H100:

- Slurm profile generation
- `srun` / `torchrun` / NCCL launch behavior
- dataset and tokenized-prefix reuse
- GPU monitor and throughput extraction
- strong-scaling and weak-scaling matrix logic
- parallelism search structure

What does not transfer directly:

- absolute MFU
- final micro-batch sweet spots
- H100 Transformer Engine / FP8 behavior
- topology-specific communication efficiency
- memory limits

## Implementation Surface

The A40 study uses these repo entrypoints:

- active branch: `scaling/multilingual-moe-scaling-study`
- base profile: `bridge_arch_fair_t15_a40_scaling_probe_fixture`
- matrix: `configs/scaling/a40_multinode_scaling_matrix.yaml`
- driver: `multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix`
- aggregate outputs: `outputs/pipeline_runs/a40_multinode_throughput_<date>/analysis/`
  and the focused result run
  `outputs/pipeline_runs/a40_mfu_push_20260522/analysis/`

The A40 base profile extends the existing Noctua2 scaling fixture and changes
only hardware/QoS-facing fields. The matrix owns the experiment design.

Runtime-safe A40 attention default:

- Use `model.transformer_impl=transformer_engine` with `model.attention_backend=unfused` for the active Stage 1/2 matrix defaults.
- Set `NVTE_FUSED_ATTN=0` and `NVTE_UNFUSED_ATTN=1` in the matrix default environment.
- Keep explicit fused-attention rows as experimental only. On 2026-05-22 the A40 `auto`/fused path failed inside TE fused attention with mixed CUDA 12/13 runtime libraries, so fused attention should not gate Stage 1/2 Generic Switch MoE promotion until the CUDA runtime stack is aligned.

## Result Snapshot: >40% MFU Reached

Status as of 2026-05-22: the focused A40 push crossed the target.

Canonical run directory:

```text
outputs/pipeline_runs/a40_mfu_push_20260522/
```

Canonical result artifacts:

- aggregate report:
  `outputs/pipeline_runs/a40_mfu_push_20260522/analysis/promotion_report.md`
- full probe table:
  `outputs/pipeline_runs/a40_mfu_push_20260522/analysis/all_probe_results.csv`
- scaling matrix:
  `configs/scaling/a40_multinode_scaling_matrix.yaml`

Best confirmed A40 row:

| family | scale | variant | GPUs | tok/s | step ms | TFLOP/s/GPU | MFU | GPU util | max VRAM | status |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dense_gpt` | `1b3` | `dense_1b3_g6_gbs120_gaf` | 6 | 66718.25 | 7367.1 | 61.94 | 41.38% | 96.27% | 51.44% | promote |

Dense rows that met or nearly met the target:

| family | scale | variant | GPUs | tok/s | TFLOP/s/GPU | MFU | GPU util | max VRAM | status |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dense_gpt` | `1b3` | `dense_1b3_g6_gbs120_gaf` | 6 | 66718.25 | 61.94 | 41.38% | 96.27% | 51.44% | promote |
| `dense_gpt` | `1b3` | `dense_1b3_g6_gbs96_distopt_gaf` | 6 | 66621.37 | 61.81 | 41.29% | 95.39% | 34.99% | promote |
| `dense_gpt` | `1b3` | `dense_1b3_g6_gbs96_gaf` | 6 | 65517.98 | 60.80 | 40.61% | 96.11% | 51.44% | promote |
| `dense_gpt` | `1b3` | `dense_1b3_g6_fit` | 6 | 64551.59 | 59.90 | 40.01% | 91.93% | 52.68% | promote |
| `dense_gpt` | `1b3` | `dense_1b3_g9_fit` | 9 | 96689.29 | 59.83 | 39.97% | 95.02% | 52.68% | promote |
| `dense_gpt` | `600m_active` | `dense_g6_mbs4_gbs192_no_recompute_distopt_gaf` | 6 | 89311.96 | 59.79 | 39.94% | 98.44% | 82.47% | promote |
| `dense_gpt` | `600m_active` | `dense_g6_mbs4_gbs384_gaf` | 6 | 89104.77 | 59.67 | 39.86% | 98.34% | 93.51% | promote |

Historical architecture-comparison rows from the same aggregate are not active
branch targets. The current branch uses the dense GPT winner only as a
calibration baseline and focuses sparse tuning on `generic_moe`.

The target was crossed by changing the optimization target from "more GPUs"
to "more compute-dense work per GPU":

1. Use 1.3B dense GPT instead of continuing to squeeze the 600M-active row.
   The larger GEMMs improved A40 tensor-core utilization and moved the dense
   lane from about `39.9%` to above `40%`.
2. Keep the winning allocation at 6 GPUs, not 15 or 30. The A40 6-GPU row has
   enough work per rank and avoids the extra communication overhead that was
   not helping MFU.
3. Enable gradient accumulation fusion for the dense rows. This was the most
   reliable low-risk runtime knob in the final margin sweep.
4. Increase the 1.3B global batch from `96` to `120`. This slightly improved
   overhead amortization while staying far below the A40 memory wall.
5. Keep the bad A40 node excluded. `fpga1710` had a driver/NVML mismatch in an
   earlier 30-GPU attempt; all promoted rows should continue to exclude it
   until the node is repaired.

What did not produce the final win:

- More A40 nodes by themselves. 9-GPU dense ran well, but its MFU was slightly
  below the 6-GPU winner.
- Pushing the 600M-active dense row harder. It reached `39.94%` with
  no-recompute/distributed-optimizer/GAF and `39.86%` with larger accumulation,
  but did not reliably cross `40%`.
- Treating non-study MLA/MoE rows as near-term MFU candidates. Historical
  Kimi and DeepSeek diagnostics are out of scope for this branch.
- Illegal tensor parallelism. TP3 is invalid for the current 16-head MLA rows
  and for the current 64000-vocabulary dense setup.

Operational tips for reproducing the result:

- Run the matrix driver, not manual one-off commands, so every promoted result
  has a stable row root and aggregate CSV entry.
- Use the A40 denominator `149.7` TFLOP/s/GPU. A row needs at least `59.88`
  TFLOP/s/GPU to claim `40%` MFU.
- Check both Megatron logs and GPU monitor CSVs. The promoted dense rows had
  high GPU utilization and zero skipped/nan iterations.
- Do not trust live step logs alone for final ranking. Wait for the driver to
  postprocess the row and update `analysis/all_probe_results.csv`.
- Keep row names precise. The current winner is
  `dense_1b3_g6_gbs120_gaf`, not the earlier `gbs96` row.
- Preserve the fixture/tokenizer setup for A40 launcher comparison; run a
  separate real-data confirmation before treating this as a final training
  recipe.


## Portable A40 To H100 Optimization Addendum

This branch keeps A40 as the immediate optimization target, but only for the
dense GPT calibration path and the Generic Switch MoE path. The work should
produce reusable launch, reporting, memory-fit, and parallelism recipes that can
be replayed on H100 later with hardware-specific profile and precision changes.

Canonical portable stages in `configs/scaling/a40_multinode_scaling_matrix.yaml`:

| Stage | Purpose | Expected use |
| --- | --- | --- |
| `portable_dense_small_screen` | Cheap dense GPT bring-up at `150m_active` and `300m` | Validate launcher, memory, and per-GPU throughput before expensive dense calibration rows |
| `portable_sparse_small_screen` | Generic Switch MoE basis at `150m_active`, `300m`, and `600m_active` | Test EP1 vs EP2, grouped GEMM, permute fusion, all-to-all dispatch, and memory-fit behavior |
| `mfu30_generic_moe_high_active_wave1` | High-active Generic Switch MoE first pass at new `1b3` scale | Run three parallel fit/MFU rows targeting `>=30%` A40 MFU |
| `mfu30_generic_moe_high_active_rescue` | High-active rescue after `1b3` EP2 OOM | Test 6-GPU selective recompute and 12-GPU EP4/TP2 sharding rows |
| `mfu30_generic_moe_high_active_rescue2` | Corrected no-TP 6-GPU rescue after the first selective row exposed list-syntax failure | Retest `1b3` E4/EP2 with selective `moe_act` recompute at `gbs=96` and `120` |
| `mfu30_generic_moe_high_active_fitdown` | Boundary search below the 1.3B-active A40 memory wall | Test `1b27_active` and `1b2_active` E4/EP2 no-TP rows before falling back to `600m_active` |
| `mfu30_generic_moe_high_active_narrow` | Narrow high-active no-TP search after 1536-wide fitdown OOM | Test 1280-wide `1b18_narrow_active` and `1b1_narrow_active` E4/EP2 rows |
| `mfu30_generic_moe_high_active_narrow_recompute` | Final high-active no-TP fit probe before dropping to 600M | Test stronger selective recompute on `1b1_narrow_active` |
| `mfu30_generic_moe_high_active_wave2` | High-active follow-up and `600m_active` transfer check | Launch only after a rescue/fitdown/narrow row has a clean candidate worth tuning |
| `mfu30_generic_moe_high_active_wave3` | High-risk E8, overlap, and DeepEP probes | Launch only after a Wave 1/2 row reaches the promotion region |
| `mfu40_moe_followup` | Generic Switch MoE follow-up at `600m_active` | Compare the best EP/batch/distributed-optimizer recipes against the A40 MFU gate |
| `dense_1b3_margin_sweep` | Reproduce the known `>40%` A40 dense winner | Confirm `dense_1b3_g6_gbs120_gaf` before using it as the H100 transfer baseline |

The `mfu30_generic_moe_high_active_*` stages use a `30.0` MFU gate and target
about `44.91 TFLOP/s/GPU` on the A40 denominator. The `mfu40_*` stages and the
`dense_1b3_*` stages use a `40.0` MFU gate. Stage 1/2 reports should still
keep below-gate Generic MoE rows if they explain fit, dispatch, or
synchronization bottlenecks.

Recommended execution order:

1. `launch_diag` with a low row limit.
2. `portable_dense_small_screen` on A40.
3. `dense_1b3_margin_sweep` to reproduce the known `~40%` dense row.
4. `portable_sparse_small_screen` on A40.
5. `mfu30_generic_moe_high_active_wave1` with `--parallelism 3`; collect and rank from `probe_result.json`.
6. `mfu30_generic_moe_high_active_rescue` if Wave 1 OOMs at `mbs=1`; this recorded that EP4 still OOMs and TP2+EP2 fits but has low early MFU.
7. `mfu30_generic_moe_high_active_rescue2` to retest the efficient no-TP EP2 path with corrected selective recompute syntax.
8. `mfu30_generic_moe_high_active_fitdown` if full `1b3` no-TP still OOMs; this is the practical next step after rescue2 because it keeps EP2 and avoids TP communication.
9. `mfu30_generic_moe_high_active_narrow` if the 1536-wide fitdown rows still OOM; this tests whether high active count can be retained by narrowing width rather than adding TP.
10. `mfu30_generic_moe_high_active_narrow_recompute` only if the narrow no-recompute rows miss by a small memory margin.
11. `mfu30_generic_moe_high_active_wave2` only if rescue2, fitdown, narrow, narrow-recompute, or TP2+EP2 has at least one clean fit row worth tuning.
12. `mfu30_generic_moe_high_active_wave3` only after a high-active row is near or above `30%` MFU.
13. `mfu40_moe_followup` only after the high-active recipe has a stable transfer target.
14. Stage 3 mini scaling-law rehearsal later.
15. Stage 4 H100 replay later with a separate H100 profile/matrix overlay.

### 2026-05-22 High-Active Generic MoE Findings

Artifacts:

- `outputs/pipeline_runs/a40_generic_moe_high_active_rescue_20260522/analysis/`
- `outputs/pipeline_runs/a40_generic_moe_high_active_rescue2_20260522/analysis/`
- `outputs/pipeline_runs/a40_generic_moe_high_active_fitdown_20260522/analysis/`
- `outputs/pipeline_runs/a40_generic_moe_high_active_narrow_20260522/analysis/`
- `outputs/pipeline_runs/a40_generic_moe_high_active_narrow_recompute_20260522/analysis/`

Result summary:

| Stage / row family | Outcome | Practical conclusion |
| --- | --- | --- |
| `1b3` E4/EP2 no-TP, `g6`, `mbs=1` | OOM, including corrected `moe_act` selective recompute | Full 1.329B-active no-TP is over the A40 44GB memory wall |
| `1b3` E4/EP4, `g12` | OOM | More EP alone does not solve the memory wall for this shape |
| `1b3` E4/TP2/EP2, `g12` | Completed, `15.24` TFLOP/s/GPU, `10.18%` A40 MFU, `19,272` tok/s, max allocated `35.21GB` | TP makes the row fit but is far below the `30%` MFU gate |
| `1b27_active` and `1b2_active`, 1536-wide E4/EP2 no-TP | OOM | Trimming layers at 1536 width is not enough |
| `1b18_narrow_active` and `1b1_narrow_active`, 1280-wide E4/EP2 no-TP | OOM | Narrowing to 1280 still misses the memory boundary without stronger recompute |
| `1b1_narrow_active` with `['moe','core_attn']` selective recompute | Fit first log point, `14.3` TFLOP/s/GPU, about `9.6%` A40 MFU; cancelled after measurement | Recompute can force fit but does not improve the MFU target |

Decision: stop chasing `>1B` active Generic Switch MoE MFU on A40 with the
current E4, `seq_length=4096`, BF16, distributed-optimizer recipe. The A40
path should use these runs as a boundary result, then move optimization back to
`600m_active` or a smaller high-active recipe that fits no-TP without heavy
recompute. Keep the high-active stages because they are useful H100 transfer
checks once larger-memory nodes are available.

Do not infer final H100 MFU from A40 absolute numbers. Use A40 to filter bad
parallelism, launch wiring, memory pressure, data-path overhead, and
logging/aggregation issues; use H100 for the final scientific runs.

Recommended next actions:

1. Reproduce `dense_1b3_g6_gbs120_gaf` as the dense calibration row.
2. Treat the high-active Generic MoE runs above as an A40 boundary result, not as
   promotion candidates.
3. Move Generic Switch MoE MFU tuning back to `600m_active` / `mfu40_moe_followup`
   where no-TP EP2 fit is plausible.
4. Replay the high-active stages on H100 only after H100 nodes are available.
5. Add one `K=100` data-path transfer check only after the compute-only Generic
   MoE row is stable.

## Historical >40% MFU Gap

This section is retained as the pre-result diagnosis that led to the focused
`a40_mfu_push_20260522` sweep. The gap described here was closed by the 1.3B
dense margin sweep above.

The A40 denominator used by the matrix is `149.7` dense BF16/FP16 Tensor
TFLOP/s/GPU. Therefore:

- 40% MFU requires `59.88` TFLOP/s/GPU.
- best fully completed row: `dense_gpt` `g6 mbs4 gbs192`, `59.06`
  TFLOP/s/GPU, `39.45%` MFU.
- best observed row before intentional early stop: `dense_gpt`
  `g6 mbs4 gbs192` with gradient accumulation fusion, about `59.40`
  TFLOP/s/GPU, `39.68%` MFU.

So the immediate gap is small: about `0.48` TFLOP/s/GPU from the best observed
row, or about `0.8%` relative throughput improvement. The problem is that the
remaining gap is behind the current A40 memory and recipe boundary, not behind
Slurm launch overhead.

What has already been ruled out as the main missing piece:

- More A40 nodes: dense GPT is nearly flat from 6 to 27 GPUs, around
  `57.2-57.8` TFLOP/s/GPU in completed strong-scaling rows.
- Simple runtime knobs: NCCL env tweaks, quieter logging, explicit fused
  attention, and TE CUDA graph did not push the row over 40%.
- Larger dense microbatch without memory work: `mbs5` and `mbs8` hit the A40
  memory wall.
- Qwen dense tensor parallelism on A40: TP2 fits but is much slower, and TP3 is
  illegal for the current 16-head Qwen shape.
- Current 600M-active MoE rows: the best MoE follow-up is far below the dense
  row, around `23.6%` MFU.

At that point, the most plausible ways to cross 40% on A40 were:

1. Reduce dense GPT memory pressure enough to test a larger effective
   microbatch or a no-recompute variant without OOM.
2. Make the logits/loss path cheaper or more memory efficient so the output
   projection does not cap microbatch size.
3. Test a slightly larger dense shape where GEMMs are more compute-dense, but
   only after a short fit probe; this may transfer better to H100 than more
   600M runtime tuning.
4. Keep the dense A40 winner as the portable launcher/data harness and pursue
   the last MFU points on H100 with H100-specific Transformer Engine and FP8
   settings.

Near-term decision: do not spend many more A40 hours on scheduler-only or
logging-only changes. The useful next work is recipe/memory work plus
architecture coverage.

## Executed Plan To Cross 40% MFU

This is the plan that was implemented by the focused A40 sweeps. The final
result is the `dense_1b3_g6_gbs120_gaf` row documented above.

The priority is to get one reliable `>40%` A40 row first, then reuse the same
measurement path for other architectures. Dense GPT is the only current family
close enough to justify this push.

### Phase A: Lock The Dense Baseline

Goal: turn the best observed dense result into a completed, reproducible row.

Add and run one confirmation row:

| label | family | GPUs | mbs | gbs | overrides | pass condition |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `dense_g6_gbs192_gaf_confirm` | `dense_gpt` | 6 | 4 | 192 | `model.gradient_accumulation_fusion=true` | completed run, MFU within noise of `39.68%` |

Reason: the current `39.68%` row was intentionally stopped after stable logs,
so the aggregate marks it as failed. Before optimizing further, make this a
normal completed result so later comparisons are clean.

### Phase B: Try Memory-Safe Work Increases

Goal: get the missing `0.48` TFLOP/s/GPU by increasing useful compute per step
without crossing the A40 memory wall.

Add these rows as a new focused stage, for example
`mfu40_dense_memory_recipe_sweep`:

| label | family | GPUs | mbs | gbs | overrides | risk | rationale |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `dense_g6_mbs3_gbs216_no_recompute_gaf` | `dense_gpt` | 6 | 3 | 216 | `model.recompute_modules=[]`, `model.gradient_accumulation_fusion=true` | medium | tests whether less recompute beats the MBS4 baseline while staying under memory |
| `dense_g6_mbs4_gbs192_no_recompute_distopt_gaf` | `dense_gpt` | 6 | 4 | 192 | `model.recompute_modules=[]`, `ddp.use_distributed_optimizer=true`, `optimizer.use_distributed_optimizer=true`, `model.gradient_accumulation_fusion=true` | high | attempts MBS4 without recompute by freeing optimizer state; stop quickly on OOM |
| `dense_g6_mbs4_gbs384_gaf` | `dense_gpt` | 6 | 4 | 384 | `model.gradient_accumulation_fusion=true` | low | same memory as current winner, more accumulation, tests overhead amortization |
| `dense_g9_mbs4_gbs288_gaf_confirm` | `dense_gpt` | 9 | 4 | 288 | `model.gradient_accumulation_fusion=true`, `--exclude=fpga1710` | low | checks whether the best knob survives beyond 2 nodes |

Stop conditions:

- Stop a row after the first real OOM stack trace.
- Stop after 20-30 measured iterations if live MFU is clearly below `39.7%`.
- Promote only rows with completed or stable live MFU above `40.0%`.

Do not reduce vocabulary size just to cross 40%; that would invalidate the
multilingual fair comparison. A smaller vocab is acceptable only as a diagnostic
to prove the logits path is the limiter.

### Phase C: Slightly Larger Dense Fit Probe

Goal: test whether a larger dense model produces better A40 MFU because the
GEMMs are more compute-dense.

Add only short fit probes first:

| label | family | scale | GPUs | starting parallelism | starting mbs | pass condition |
| --- | --- | --- | ---: | --- | ---: | --- |
| `dense_1b3_g6_fit` | `dense_gpt` | `1b3` | 6 | DP-only | 1 | fits and records valid throughput |
| `dense_1b3_g9_fit` | `dense_gpt` | `1b3` | 9 | DP-only, then TP3 only if needed | 1 | fits and has MFU near or above 600M |

If a 1.3B dense row fits and approaches 40%, run a batch sweep analogous to the
600M sweep. If it is slower or requires heavy tensor parallelism, keep 600M as
the A40 target and move the final MFU push to H100.

### Phase D: Promotion Gate

Promote a row as the A40 `>40%` winner only if:

- the run completes or has enough stable measured iterations to be rerun cleanly
- MFU is `>=40.0%` using the A40 denominator `149.7`
- no bad-node dependency is present; keep `--exclude=fpga1710`
- the row can be reproduced on at least one of `g6` or `g9`
- the same config can be expressed as a matrix row, not a one-off manual launch

After promotion, rerun only the winner at `g6`, `g9`, and one larger allocation
such as `g15` or `g27`. Do not re-expand the whole matrix.

## Architecture Coverage

Current active coverage is intentionally narrow:

| family | role | A40 status | current action |
| --- | --- | --- | --- |
| `dense_gpt` | dense calibration baseline | `1b3` rows crossed `40%` MFU | keep as the launcher and MFU calibration path |
| `generic_moe` | phase-1 Generic Switch MoE study path | EP2 + distributed optimizer fits, but historical MFU was far below dense | tune fit, dispatch, synchronization, and batch/EP transfer only |

Other architecture-comparison families are out of scope for this branch. Do not
add active Kimi, DeepSeek, Qwen-MoE, GLM, hybrid, or MLA rows here. If those
architectures are revisited, do that on a separate architecture-comparison
branch after the Generic Switch MoE path is stable.

## Stage 1 And Stage 2 Focus

Stage 1 should answer whether the basis rows launch, fit, and report valid MFU:

- dense GPT smoke and calibration rows
- Generic Switch MoE EP1 vs EP2 rows at `150m_active`
- Generic Switch MoE `300m` and `600m_active` memory-pressure rows

Stage 2 should answer whether the winning Generic Switch MoE recipe transfers
across nearby study-relevant configs:

- EP1 vs EP2
- `150m_active` vs `300m` vs `600m_active`
- compute-only fixture path vs one later `K=100` multilingual data path
- normal logging/checkpoint/eval cadence vs throughput-only cadence

Stage 3 mini scaling-law rehearsal and Stage 4 H100 replay are deferred.

## Staged Run Plan

Run one stage at a time. Aggregate after every stage. Do not run the full
matrix blindly.

### Stage 1: Basis MFU Tuning

Purpose: prove launch, memory fit, synchronization, and metric extraction for
the minimal basis set.

Rows:

- `launch_diag` with a low row limit
- `portable_dense_small_screen` for dense GPT smoke and fit
- `dense_1b3_margin_sweep` for the known `~40%` dense calibration row
- `portable_sparse_small_screen` for Generic Switch MoE EP1/EP2 and size checks

Promotion criteria:

- status `ok` or a clearly classified fit failure
- valid tokens/sec/GPU, TFLOP/s/GPU, MFU, GPU util, and VRAM metrics
- no recurring NCCL warnings or timeouts
- no illegal TP/EP/head/vocab layout reaches Slurm launch
- dense calibration reproduces the expected A40 MFU range

### Stage 2: Generic Switch MoE Transfer Checks

Purpose: test whether the best Generic Switch MoE recipe transfers to nearby
study configurations before Stage 3 or H100 work.

Rows:

- `mfu40_moe_followup` with Generic Switch MoE only
- EP1 vs EP2 at fixed scale where memory allows
- `150m_active`, `300m`, and `600m_active` neighbors
- one later `K=100` data-path check after compute-only rows are stable

Promotion criteria:

- best Generic MoE recipe is reproducible across at least two nearby rows
- multilingual data-path overhead is classified before any full study run
- checkpoint/eval/logging cadence does not hide MFU or synchronization issues
- promoted row is expressible as a matrix config, not a one-off manual launch

### Focused Dense Batch Sweep: `dense_600m_multinode_batch_sweep`

Purpose: optimize the first passing 6-GPU A40 configuration before spending
larger allocations.

Rows:

- family: `dense_gpt`
- scale: `600m_active`
- GPUs: `6`
- variants: `mbs1_gbs48`, `mbs2_gbs48`, `mbs4_gbs48`, `mbs4_gbs96`
- rejected boundary: `mbs8_gbs96` failed with OOM at about 42.6 GiB visible
  memory use before useful iteration metrics

Current result on `outputs/pipeline_runs/a40_multinode_throughput_20260521`:

| variant | tok/s | TFLOP/s/GPU | A40 MFU | max alloc | max reserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mbs1_gbs48` | 73040.96 | 48.71 | 32.54% | 16.924 GB | 18.103 GB |
| `mbs2_gbs48` | 77187.44 | 51.66 | 34.51% | 24.405 GB | 26.602 GB |
| `mbs4_gbs48` | 82492.29 | 55.20 | 36.87% | 39.370 GB | 39.502 GB |
| `mbs4_gbs96` | 86338.56 | 57.80 | 38.61% | 39.370 GB | 39.502 GB |

Decision: use `micro_batch_size=4` for this 600M dense A40 recipe. Use
`global_batch_size=96` on 6 GPUs, then scale global batch with GPU count so
`global_batch_size / (micro_batch_size * data_parallel_size)` remains integral.
Do not use `micro_batch_size=8` on A40 for this model without activation-memory
changes.

### Focused Dense Strong Scaling: `dense_600m_best_strong`

Purpose: promote the best 6-GPU dense setting to 3, 5, and 10 A40 nodes before
running the broader architecture matrix.

Rows:

- `9` GPUs: `mbs4_gbs144`
- `15` GPUs: `mbs4_gbs240`
- `27` GPUs: `mbs4_gbs432_excl1710`
- `30` GPUs: `mbs4_gbs480`, currently blocked by `fpga1710` driver/library
  mismatch

Run 9 GPUs first. Submit 15 next if 9 GPUs keeps MFU above the A40 gate and
shows no NCCL or data-loader instability. Use 27 GPUs while `fpga1710` is
excluded; reserve 30 GPUs for a repaired full-node pool.

Current result on `outputs/pipeline_runs/a40_multinode_throughput_20260521`:

| variant | GPUs | tok/s | TFLOP/s/GPU | A40 MFU | max alloc | max reserved | note |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `mbs4_gbs144` | 9 | 129103.88 | 57.57 | 38.46% | 39.370 GB | 39.502 GB | valid |
| `mbs4_gbs240` | 15 | 214834.56 | 57.46 | 38.38% | 39.370 GB | 39.502 GB | valid |
| `mbs4_gbs432_excl1710` | 27 | 385556.28 | 57.24 | 38.24% | 39.370 GB | 39.502 GB | valid, excludes `fpga1710` |
| `mbs4_gbs480` | 30 | n/a | n/a | n/a | n/a | n/a | NCCL startup failed on `fpga1710` |

Decision: the current best large A40 shape is 27 GPUs over 9 nodes with
`micro_batch_size=4`, `global_batch_size=432`, DP-only parallelism, and
`--exclude=fpga1710`. MFU is effectively flat from 6 to 27 GPUs, so this is a
good A40 harness for launcher, data, and recipe optimization before H100. The
30-GPU result should be retried only after `fpga1710` is fixed or replaced.

### Generic Switch MoE Memory And Fit Findings

Purpose: separate memory-fit failures from launch failures before optimizing
Generic Switch MoE throughput.

Relevant prior result on `outputs/pipeline_runs/a40_multinode_throughput_20260521`:

| family / variant | GPUs | tok/s | TFLOP/s/GPU | A40 MFU | max alloc | max reserved | note |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `generic_moe` default g3 | 3 | n/a | n/a | n/a | n/a | n/a | OOM at fused Adam state allocation near 42.28 GiB allocated |
| `generic_moe` `ep2_mbs1_gbs96_distopt` | 6 | 44785.42 | 29.77 | 19.89% | 23.650 GB | 25.139 GB | fits after EP2 + distributed optimizer |
| `generic_moe` `generic_ep2_g6_mbs2_gbs96_distopt` | 6 | 50585.79 | 33.56 | 22.42% | n/a | n/a | better fit, still far below dense |

Decision: do not retry the failing Generic MoE `g3` memory shape as a default.
Use `g6/ep2`, all-to-all dispatch, grouped GEMM, permute fusion, and
distributed optimizer for the memory-pressure rows. Keep an EP1 `150m_active`
row only as a small basis comparison, not as the expected study-scale recipe.

### Current Generic Switch MoE Follow-Up Probes

Purpose: tune only the phase-1 study MoE path after the basis screen passes.

Active follow-up rows are in `mfu40_moe_followup`:

| label | GPUs | EP | microbatch | global batch | purpose |
| --- | ---: | ---: | ---: | ---: | --- |
| `generic_ep1_g3_mbs2_gbs72_distopt` | 3 | 1 | 2 | 72 | EP1 transfer control at `600m_active` |
| `generic_ep2_g6_mbs2_gbs96_distopt` | 6 | 2 | 2 | 96 | current best Generic MoE baseline |
| `generic_ep2_g6_mbs2_gbs144_distopt` | 6 | 2 | 2 | 144 | tests larger global batch overhead amortization |

Promote a Generic MoE row only if it completes with valid metrics and improves
on the previous `22.42%` A40 MFU baseline or clearly diagnoses the remaining
dispatch/communication bottleneck. Do not add Kimi, DeepSeek, or Qwen-MoE rows
to this branch while Stage 1/2 are active.

### Deferred Stages

Stage 3 mini scaling-law rehearsal and Stage 4 H100 replay are intentionally
deferred. Do not run broad architecture coverage, 15/30-GPU promotion, or
all-family sanity stages from this branch until the Generic Switch MoE basis
recipe is stable.

## Commands

Set a run root once:

```bash
export A40_ROOT="outputs/pipeline_runs/a40_generic_moe_stage12_$(date +%Y%m%d)"
```

Dry-run the active Stage 1/2 rows before submitting Slurm jobs:

```bash
for STAGE in launch_diag portable_dense_small_screen dense_1b3_margin_sweep portable_sparse_small_screen mfu40_moe_followup; do
  PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
    --config configs/pipeline \
    --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
    --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
    --output-root "${A40_ROOT}_dryrun" \
    --stage "${STAGE}" \
    --max-gpus 6 \
    --dry-run \
    --force
done
```

Run Stage 1 first, aggregating after each stage:

```bash
for STAGE in launch_diag portable_dense_small_screen dense_1b3_margin_sweep portable_sparse_small_screen; do
  PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
    --config configs/pipeline \
    --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
    --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
    --output-root "${A40_ROOT}" \
    --stage "${STAGE}" \
    --max-gpus 6 \
    --parallelism 1 \
    --force \
    --stop-on-failure

  PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
    --config configs/pipeline \
    --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
    --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
    --output-root "${A40_ROOT}" \
    --stage aggregate
done
```

Run Stage 2 only after the Generic Switch MoE screen has clean metrics:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --output-root "${A40_ROOT}" \
  --stage mfu40_moe_followup \
  --max-gpus 6 \
  --parallelism 1 \
  --force

PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --output-root "${A40_ROOT}" \
  --stage aggregate
```

Do not submit deferred Stage 3/4 or broad architecture-comparison stages from
this branch.

## Artifacts To Review

Each probe row writes:

- `scaling_config.json`
- `probe_metadata.json`
- `scaling_driver.log`
- `throughput.csv`
- `probe_result.json`
- Slurm logs under `logs/train_runs/`
- GPU monitor CSVs when `nvidia-smi` is available

Aggregate artifacts:

- `analysis/all_probe_results.csv`
- `analysis/model_size_throughput_matrix.csv`
- `analysis/gpu_scaling_matrix.csv`
- `analysis/training_time_estimates.csv`
- `analysis/promotion_report.md`
- charts when matplotlib is available

## Stop Rules

Stop and fix before continuing if:

- generated Slurm scripts request the wrong partition or GRES
- 3-GPU single-node launch fails
- 6-GPU two-node launch fails with NCCL setup errors
- MFU is missing from completed logs
- GPU monitor CSVs are missing for Slurm jobs
- multiple rows fail from the same config-generation issue
- Generic Switch MoE follow-up rows do not improve or explain the prior `22.42%` MFU baseline

## Success Criteria

The A40 harness is ready for longer work when:

- `launch_diag` passes at 1, 3, and 6 GPUs
- at least one dense calibration row and the Generic Switch MoE basis rows complete at 3 and 6 GPUs
- A40-normalized MFU is reported with `peak_tflops_per_gpu=149.7`
- aggregate reports identify promoted, tune, blocked, and diagnostic Generic Switch MoE rows
- the same matrix-driver path can be reused later with an H100 matrix/profile

## Current Defaults

- Optimization goal: portable harness first
- GPU ceiling: gated to 6 GPUs for current Stage 1/2 work
- Architecture scope: dense GPT calibration plus Generic Switch MoE only
- No A40-only hacks outside A40 profile/matrix overrides
- No real token-budget training from this matrix; all rows are short train-only
  probes
