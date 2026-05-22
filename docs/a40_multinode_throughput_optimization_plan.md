# A40 Multi-Node Throughput Optimization Plan

## Goal

Use the currently available A40 nodes as a portable systems and throughput
optimization harness before moving the same study to H100. The A40 runs should
prove that multi-node Megatron Bridge training, Slurm launch wiring, NCCL,
metrics extraction, and architecture scaling sweeps work reliably.

This is not meant to produce final H100 MFU numbers. It should produce:

- validated A40 Slurm profiles and generated scaling configs
- A40-normalized MFU and throughput measurements
- stable multi-node launch behavior for 1, 3, 6, 9, 15, and 30 GPUs
- a shortlist of parallelism patterns to retry on H100
- clear failure classifications for OOM, NCCL, invalid parallelism, and kernel
  issues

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

- feature branch: `feature/a40-throughput-optimization`
- base profile: `bridge_arch_fair_t15_a40_scaling_probe_fixture`
- matrix: `configs/scaling/a40_multinode_scaling_matrix.yaml`
- driver: `pipeline_tools/run_bridge_scaling_matrix.py`
- aggregate outputs: `outputs/pipeline_runs/a40_multinode_throughput_<date>/analysis/`
  and the focused result run
  `outputs/pipeline_runs/a40_mfu_push_20260522/analysis/`

The A40 base profile extends the existing Noctua2 scaling fixture and changes
only hardware/QoS-facing fields. The matrix owns the experiment design.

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

Architecture comparison rows from the same aggregate:

| family | scale | variant | GPUs | tok/s | TFLOP/s/GPU | MFU | interpretation |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `glm_dense` | `600m_active` | `glm_600m_g6_fit` | 6 | 82177.66 | 49.29 | 32.92% | healthy dense proxy, below A40 dense GPT |
| `glm_dense` | `300m` | `glm_300m_g3_fit` | 3 | 100930.72 | 40.57 | 27.10% | good small-scale speed, not MFU target |
| `deepseek_v3_mla_moe_mtp` | `300m` | `deepseek_300m_ep2_g6_fit` | 6 | 75879.17 | 8.43 | 5.63% | runnable diagnostic; counted MFU is low |
| `kimi_k25_mla_moe` | `300m` | `kimi_300m_ep2_g6_fit` | 6 | 86343.93 | 6.99 | 4.67% | runnable diagnostic; high utilization but low counted MFU |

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
- Treating MLA/MoE rows as near-term MFU candidates. Kimi and DeepSeek 300M
  diagnostics ran, but their counted model TFLOP/s is much lower than dense.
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

This branch keeps A40 as the immediate optimization target, but structures the
work so the winning rows can be replayed on H100 with hardware-specific profile
and precision changes instead of new orchestration.

Canonical portable stages in `configs/scaling/a40_multinode_scaling_matrix.yaml`:

| Stage | Purpose | Expected use |
| --- | --- | --- |
| `portable_dense_small_screen` | Cheap dense/GLM/Qwen bring-up at `150m_active` and `300m` | Validate launcher, tokenizer family wiring, memory, and per-GPU throughput before expensive rows |
| `portable_sparse_small_screen` | Cheap MoE/MLA diagnostics at `150m_active` and `300m` | Test valid EP layouts, grouped GEMM, permute fusion, and sparse-path health without treating A40 sparse MFU as final |
| `dense_1b3_margin_sweep` | Reproduce the known `>40%` A40 dense winner | Confirm `dense_1b3_g6_gbs120_gaf` and controls before using it as the H100 transfer baseline |

The `mfu40_*` stages and the `dense_1b3_*` stages now use a `40.0` MFU gate.
Broader diagnostic stages keep the matrix default gate so partially useful rows
remain visible in reports.

Recommended execution order:

1. `launch_diag` with a low row limit.
2. `portable_dense_small_screen` on A40.
3. `portable_sparse_small_screen` on A40.
4. `dense_1b3_margin_sweep` to reproduce the known `~40%` row.
5. H100 replay later with a separate H100 profile/matrix overlay, retuning
   microbatch, global batch, Transformer Engine, FP8, and communication knobs.

Do not infer final H100 MFU from A40 absolute numbers. Use A40 to filter bad
parallelism, launch wiring, memory pressure, and logging/aggregation issues; use
H100 for the final throughput recipe.

Recommended next actions:

1. Rerun `dense_1b3_g6_gbs120_gaf` on real tokenized multilingual data, still
   on A40, to separate fixture-speed effects from sustained training behavior.
2. Confirm the same 1.3B dense recipe on H100 when nodes become available,
   then retune microbatch/global batch and Transformer Engine settings there.
3. Keep GLM as the next dense architecture comparison, but do not expect it to
   beat the current dense GPT row on A40 without further recipe work.
4. Fix MLA/MoE fit rows before throughput tuning: use legal TP/EP combinations
   and handle the 600M DeepSeek OOM path before trying MFU pushes.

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

The current scaling registry and matrix include these runnable families:

| family | type | A40 status | next action |
| --- | --- | --- | --- |
| `dense_gpt` | dense GPT baseline | best A40 family, about `39.7%` observed MFU | keep as the A40/H100 transfer harness |
| `qwen3_dense` | Qwen-style dense GQA/SwiGLU | fits with `mbs2` or `mbs3`; best `38.16%` MFU | keep for dense architecture comparison, but avoid TP2/TP3 on A40 |
| `generic_moe` | study MoE baseline | EP2 + distributed optimizer fits, but only `22.42%` MFU | use for MoE plumbing, not near-term MFU target |
| `qwen3_30b_a3b_moe` | Qwen MoE proxy | fits at 3 GPUs, `20.08%` MFU | lower priority unless H100 MoE behavior differs sharply |
| `qwen3_235b_a22b_moe` | Qwen large-MoE proxy | best current MoE, `23.63%` MFU after follow-up | keep as main Qwen MoE candidate |
| `gemma3` | Gemma-style dense/GQA proxy | 600M-active default g3 OOM | add TP/memory-fit diagnostics before promotion |
| `nemotron_hybrid` | hybrid attention/Mamba proxy | 600M-active default g3 OOM | add TP or smaller-scale fit diagnostics |
| `kimi_k25_mla_moe` | Kimi-style MLA + MoE proxy | 600M-active default g3 OOM | needs MLA/MoE memory-fit rows, likely TP+EP |
| `deepseek_v3_mla_moe_mtp` | DeepSeek-style MLA + MoE + MTP proxy | corrected EP3 row OOM on A40 | needs smaller scale or TP+EP diagnostics |
| `deepseek_v3_mla_moe` | DeepSeek-style MLA + MoE proxy, MTP off | newly wired as explicit MTP-off control | use only to isolate MTP fit/throughput cost |
| `glm_dense` | GLM-style dense proxy | newly wired for smoke and A40 fit rows | smoke first, then compare against dense/Qwen |

For DeepSeek, interpret the target as MLA + MoE + MTP. If a note says
DeepSeek "MTA", treat it as a naming correction unless a separate attention
variant is intentionally added later.

GLM is wired as `glm_dense`, a dense GLM-style proxy rather than a mislabeled
Qwen/Gemma row. The A40 throughput matrix currently reuses the existing `qwen3`
fixture tokenizer because the scaling driver starts at `train` and consumes the
already-tokenized fixture. GLM tokenizer/profile wiring is present for a
separate tokenization smoke before any tokenizer-faithful GLM throughput run.

## Expansion Plan For MLA, MoE, And GLM

Run this only after the dense `>40%` attempt has a clear winner or a clear
stopping point.

### Phase 1: MLA/MoE Fit Before MFU

Goal: make Kimi and DeepSeek rows fit reliably before optimizing throughput.

Add a dedicated MLA/MoE fit stage with small, bounded rows:

| label | family | scale | GPUs | parallelism | mbs | primary question |
| --- | --- | --- | ---: | --- | ---: | --- |
| `kimi_300m_ep2_g6_fit` | `kimi_k25_mla_moe` | `300m` | 6 | `tp1_ep2` | 1 | does Kimi MLA+MoE fit at reduced scale with legal EP for 8 experts? |
| `kimi_600m_tp3_ep3_g9_fit` | `kimi_k25_mla_moe` | `600m_active` | 9 | `tp3_ep3` | 1 | does TP+EP solve the A40 memory wall? |
| `deepseek_300m_ep2_g6_fit` | `deepseek_v3_mla_moe_mtp` | `300m` | 6 | `tp1_ep2` | 1 | does DeepSeek MLA+MoE+MTP fit at reduced scale with legal EP for 8 experts? |
| `deepseek_600m_tp3_ep3_g9_fit` | `deepseek_v3_mla_moe_mtp` | `600m_active` | 9 | `tp3_ep3` | 1 | does TP+EP solve the A40 memory wall? |
| `deepseek_600m_ep3_mtp_off_fit` | `deepseek_v3_mla_moe` | `600m_active` | 3 | `tp1_ep3` | 1 | isolates whether MTP causes the fit failure |

The MTP-off row is implemented as the separate `deepseek_v3_mla_moe` family. Do
not silently make the default DeepSeek row MTP-off.

### Phase 2: MoE Throughput After Fit

Goal: compare MoE approaches only after they fit.

For every MLA/MoE family that fits, run this sequence:

1. Increase microbatch from `1` to `2` if memory allows.
2. Sweep one global batch increase at fixed microbatch to amortize overhead.
3. Compare `alltoall` dispatcher plus `sequence_parallel=true` against the
   default only for rows that already fit.
4. Promote only if MFU improves materially and the row has valid active and
   total parameter accounting.

Expected A40 outcome: MoE probably will not beat dense A40 MFU immediately.
The purpose is to establish reliable fit, routing, expert parallelism, and
active-parameter accounting before H100.

### Phase 3: GLM Bring-Up

Goal: add GLM as a real architecture family, not as a mislabeled Qwen variant.

Implemented bring-up surface:

1. `glm_dense` target in `configs/architectures/targets.json`.
2. `glm_dense` scaling registry entry with TP-compatible head counts.
3. Study-local GLM dense recipe builder in `pipeline_tools/study_bridge_recipes.py`.
4. GLM tokenizer/profile wiring in fair-tier profiles.
5. Local smoke run `glm_dense_proxy` in `bridge_arch_smoke_local`.
6. A40 smoke/fit stage `glm_dense_smoke_fit`.

First GLM matrix rows should be conservative:

| label | family | scale | GPUs | parallelism | purpose |
| --- | --- | --- | ---: | --- | --- |
| `glm_100m_g1_smoke` | `glm_dense` | `100m` | 1 | DP-only | recipe and tokenizer sanity |
| `glm_300m_g3_fit` | `glm_dense` | `300m` | 3 | DP-only | A40 fit and metrics |
| `glm_600m_g6_fit` | `glm_dense` | `600m_active` | 6 | DP-only, TP only if needed | compare against dense/Qwen |

Only after dense GLM is reliable should a GLM MoE or hybrid variant be added.

## Staged Run Plan

Run one stage at a time. Aggregate after every stage. Do not run the full
matrix blindly.

### Stage 1: `launch_diag`

Purpose: prove CUDA, NCCL, Slurm, GPU visibility, and multi-node log capture.

Rows:

- family: `dense_gpt`
- scales: `100m`, `600m_active`
- GPUs: `1`, `3`, `6`
- iterations: 5, no warmup
- `preflight_cuda=true`
- `NCCL_DEBUG=INFO`

Stop if any of these fail:

- CUDA not visible
- wrong GPU count
- `srun` cannot launch across nodes
- NCCL rendezvous or communicator setup fails

### Stage 2: `core_fit`

Purpose: find the A40 memory and baseline throughput range for the core
families.

Rows:

- families: `dense_gpt`, `qwen3_dense`, `qwen3_235b_a22b_moe`
- scales: `100m`, `300m`, `600m_active`, `1b3`
- GPUs: `1`, `3`
- iterations: 50 with 10 warmup

Interpretation:

- one-GPU OOMs are valid memory-wall results
- three-GPU rows validate intra-node model/expert parallelism
- only clean rows should feed strong-scaling work

### Stage 3: `core_strong`

Purpose: measure strong scaling on the A40 topology.

Rows:

- families: `dense_gpt`, `qwen3_dense`, `qwen3_235b_a22b_moe`
- scales: `600m_active`, `1b3`
- GPUs: `3`, `6`, `9`
- iterations: 100 with 20 warmup

Parallelism candidates:

- dense families: `tp3`; one `600m_active` single-node DP-only diagnostic
- Qwen MoE: `ep3`, `ep6`, and `tp3_ep3` at 9 GPUs

Promotion criteria:

- status `ok`
- valid throughput metrics
- no recurring NCCL warnings or timeouts
- A40 MFU at least 25%, or clear scaling improvement worth further tuning
- scaling efficiency not collapsing versus smaller allocations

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

### Focused Qwen Dense Strong Scaling: `qwen_dense_600m_mbs2_strong`

Purpose: check whether the Qwen dense recipe can reuse the dense DP-only A40
shape.

Current result on `outputs/pipeline_runs/a40_multinode_throughput_20260521`:

| variant | GPUs | tok/s | TFLOP/s/GPU | A40 MFU | max alloc | max reserved | note |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `mbs4_gbs96` | 6 | n/a | n/a | n/a | n/a | n/a | OOM, tried to allocate another 3.91 GiB near 43.86 GiB used |
| `mbs4_gbs144` | 9 | n/a | n/a | n/a | n/a | n/a | OOM, same 3.91 GiB allocation failure |
| `mbs2_gbs96` | 6 | 75439.29 | 52.96 | 35.38% | 30.202 GB | 32.405 GB | valid |
| `mbs2_gbs144` | 9 | 112847.18 | 52.76 | 35.24% | 30.202 GB | 32.405 GB | valid |
| `mbs2_gbs240` | 15 | 187793.00 | 52.66 | 35.18% | 30.202 GB | 32.405 GB | valid |
| `mbs2_gbs432_excl1710` | 27 | 337074.39 | 52.54 | 35.10% | 30.202 GB | 32.405 GB | valid, excludes `fpga1710` |

Decision: Qwen dense should not use the dense-GPT MBS4 A40 recipe. Use
`micro_batch_size=2`, scale global batch with data parallel size, and exclude
`fpga1710`. This gives flat MFU from 6 to 27 GPUs, but about three MFU points
below the generic dense recipe.

### MoE Memory And Fit Findings

Purpose: separate memory-fit failures from launch failures before optimizing
MoE throughput.

Current result on `outputs/pipeline_runs/a40_multinode_throughput_20260521`:

| family / variant | GPUs | tok/s | TFLOP/s/GPU | A40 MFU | max alloc | max reserved | note |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen3_30b_a3b_moe` default g3 | 3 | 24066.89 | 30.06 | 20.08% | 26.805 GB | 27.525 GB | fits, below gate |
| `qwen3_235b_a22b_moe` default g3 | 3 | 31203.99 | 32.54 | 21.74% | 19.848 GB | 20.726 GB | best MoE fit so far, below gate |
| `generic_moe` default g3 | 3 | n/a | n/a | n/a | n/a | n/a | OOM at fused Adam state allocation near 42.28 GiB allocated |
| `generic_moe` `ep2_mbs1_gbs96_distopt` | 6 | 44785.42 | 29.77 | 19.89% | 23.650 GB | 25.139 GB | fits after EP2 + distributed optimizer |
| `gemma3` default g3 | 3 | n/a | n/a | n/a | n/a | n/a | OOM |
| `nemotron_hybrid` default g3 | 3 | n/a | n/a | n/a | n/a | n/a | OOM |
| `kimi_k25_mla_moe` default g3 | 3 | n/a | n/a | n/a | n/a | n/a | OOM |
| `deepseek_v3_mla_moe_mtp` default g3 | 3 | n/a | n/a | n/a | n/a | n/a | canceled/invalid signal after landing on `fpga1710`; rerun with exclusion |

Decision: the next MoE work should not retry generic MoE g3/EP1. For generic
MoE, use legal expert sharding such as `g6/ep2` and distributed optimizer, then
tune for MFU. For Qwen MoE, both tested 600M-active recipes fit but need a
focused MFU sweep before promotion.

### MFU >40 Follow-Up Probes

Purpose: try to push the strongest A40 rows above 40% MFU before moving the
same harness to H100.

Current result on `outputs/pipeline_runs/a40_multinode_throughput_20260521`:

| family / variant | GPUs | status | tok/s | TFLOP/s/GPU | A40 MFU | note |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| `dense_gpt` `dense_mbs4_gbs192` | 6 | ok | 88296.68 | 59.06 | 39.45% | best fully completed row |
| `dense_gpt` `dense_g6_gbs192_gaf` | 6 | stopped after stable logs | 88720.02 | 59.40 | 39.68% | best observed row; aggregate status is `failed` because it was intentionally canceled early |
| `dense_gpt` `dense_g6_gbs192_long` | 6 | stopped after stable logs | n/a | about 59.2 | about 39.5% | below target during live monitoring |
| `dense_gpt` `dense_g6_gbs192_nccl_bridge_env` | 6 | stopped after stable logs | 88050.52 | about 59.0 | about 39.4% | NCCL env did not improve the baseline |
| `dense_gpt` `dense_g9_gbs288_gaf` | 9 | stopped after stable logs | n/a | about 59.0 | about 39.4% | no useful improvement from 9 GPUs |
| `dense_gpt` `dense_g6_gbs192_attn_fused_explicit` | 6 | stopped after stable logs | n/a | about 59.3 | about 39.6% | explicit fused attention did not cross target |
| `dense_gpt` `dense_g6_gbs192_quiet_window40` | 6 | stopped after stable logs | 88529.26 | about 59.3 | about 39.6% | quieter logging did not cross target |
| `dense_gpt` `dense_g6_gbs192_cuda_graph_te` | 6 | failed | n/a | n/a | n/a | TE CUDA graph requires `model.use_te_rng_tracker=true` |
| `dense_gpt` `dense_g6_gbs192_cuda_graph_te_rng` | 6 | stopped after stable logs | n/a | about 58.3 | about 38.9% | fixed CUDA graph row was slower |
| `dense_gpt` `dense_mbs5_gbs120` | 6 | OOM | n/a | n/a | n/a | logits buffer allocation hit the A40 memory wall |
| `qwen3_dense` `qwen_mbs3_gbs108` | 6 | ok | 79088.91 | 55.60 | 37.14% | fits, below dense GPT |
| `qwen3_dense` `qwen_mbs3_gbs216` | 6 | ok | 81259.76 | 57.13 | 38.16% | best Qwen dense row |
| `qwen3_dense` MBS4 DP + distributed optimizer | 6 | OOM | n/a | n/a | n/a | optimizer sharding did not fix the activation/logits memory wall |
| `qwen3_dense` TP3 + sequence parallel | 6/9 | config error | n/a | n/a | n/a | Qwen has 16 attention heads, so TP3 is illegal |
| `qwen3_dense` TP2 + sequence parallel | 6 | stopped after stable logs | 46509.39 | 32.70 | 21.84% | fits but is far slower |
| `generic_moe` `generic_ep2_g6_mbs2_gbs96_distopt` | 6 | ok | 50585.79 | 33.56 | 22.42% | better fit, still far below dense |
| `qwen3_235b_a22b_moe` `qwen235_ep3_g3_mbs2_gbs72` | 3 | ok | 34054.11 | 35.37 | 23.63% | best MoE follow-up row |
| `qwen3_235b_a22b_moe` `qwen235_ep3_g3_mbs2_gbs144` | 3 | stopped after stable logs | 33025.04 | 34.75 | 23.21% | no improvement from larger global batch |
| `deepseek_v3_mla_moe_mtp` `deepseek_ep3_g3_mbs1_gbs72` | 3 | OOM | n/a | n/a | n/a | corrected rerun excludes bad-node ambiguity |

Decision: no tested A40 row crossed 40% MFU. The practical A40 winner is dense
GPT 600M active with DP-only parallelism, `micro_batch_size=4`,
`global_batch_size=192` on 6 GPUs, and optionally gradient accumulation fusion.
It reaches about 39.7% MFU, so the remaining gap to 40% is only about
0.5 TFLOP/s/GPU. More scheduler/runtime-only rows are unlikely to be worth
large allocations. The next meaningful attempts should be recipe or memory
changes that reduce the logits/activation pressure enough to raise useful work
per step, then the same recipe should be retried on H100 with H100-specific
Transformer Engine and FP8 settings.

### Stage 4: `promotion_15_30`

Purpose: spend 5 and 10 nodes only on rows that earned it.

Rows:

- core families only
- scales: `600m_active`, `1b3`
- GPUs: `15`, `30`
- iterations: 150 with 25 warmup

Run this only after reviewing `core_strong` artifacts. If 15 GPUs has poor
efficiency or launch instability, do not submit 30 GPU rows.

### Stage 5: `all_nine_sanity`

Purpose: expand coverage after launch is stable.

Rows:

- all nine architecture families
- scale: `600m_active`
- GPUs: `3`
- iterations: 50 with 10 warmup

This stage is a breadth sanity check, not a full optimization pass.

## Commands

Set a run root once:

```bash
export A40_ROOT="outputs/pipeline_runs/a40_multinode_throughput_$(date +%Y%m%d)"
```

Dry-run the launch diagnostics:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --output-root "${A40_ROOT}" \
  --stage launch_diag \
  --max-gpus 30 \
  --dry-run
```

Run the first stage:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --output-root "${A40_ROOT}" \
  --stage launch_diag \
  --max-gpus 30 \
  --parallelism 1 \
  --force \
  --stop-on-failure
```

Aggregate:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --output-root "${A40_ROOT}" \
  --stage aggregate
```

Then run stages in order:

```bash
for STAGE in core_fit core_strong promotion_15_30 all_nine_sanity; do
  python pipeline_tools/run_bridge_scaling_matrix.py \
    --config configs/pipeline \
    --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
    --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
    --output-root "${A40_ROOT}" \
    --stage "${STAGE}" \
    --max-gpus 30 \
    --parallelism 1 \
    --force

  python pipeline_tools/run_bridge_scaling_matrix.py \
    --config configs/pipeline \
    --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
    --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
    --output-root "${A40_ROOT}" \
    --stage aggregate
done
```

Do not run the loop unattended if `launch_diag` or `core_fit` has unresolved
failures.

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
- `promotion_15_30` rows show severe efficiency collapse at 15 GPUs

## Success Criteria

The A40 harness is ready for longer work when:

- `launch_diag` passes at 1, 3, and 6 GPUs
- at least one dense and one sparse core family complete at 3, 6, and 9 GPUs
- A40-normalized MFU is reported with `peak_tflops_per_gpu=149.7`
- aggregate reports identify promoted, tune, blocked, and diagnostic families
- the same matrix-driver path can be reused later with an H100 matrix/profile

## Current Defaults

- Optimization goal: portable harness first
- GPU ceiling: gated to 30 GPUs
- Architecture scope: core first, all nine after launch is stable
- No A40-only hacks outside A40 profile/matrix overrides
- No real token-budget training from this matrix; all rows are short train-only
  probes
