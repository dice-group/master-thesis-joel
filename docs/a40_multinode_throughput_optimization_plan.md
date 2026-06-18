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
- driver: `multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix`
- aggregate outputs: `outputs/pipeline_runs/a40_multinode_throughput_<date>/analysis/`
  and the focused result run
  `outputs/pipeline_runs/a40_mfu_push_20260522/analysis/`,
  the MoE-focused result run
  `outputs/pipeline_runs/a40_moe_push_20260522/analysis/`,
  and the MoE EP=1 replication probe
  `outputs/pipeline_runs/a40_moe_ep1_replication_20260523/analysis/`

The A40 base profile extends the existing Noctua2 scaling fixture and changes
only hardware/QoS-facing fields. The matrix owns the experiment design.

## MoE EP=1 Finding

Status as of 2026-05-23: for the Qwen3 235B-A22B-style `600m_active` MoE
probe on one 3x A40 node, `EP=1` is better than `EP=3`.

Follow-up local-compute sweep and Nsight kernel findings are documented in
[`docs/a40_moe_ep1_local_compute_results_2026-05-23.md`](a40_moe_ep1_local_compute_results_2026-05-23.md).

Final A40 MoE MFU push result from the same note:

- Best MFU: `ep1_e12_top4_mbs3_gbs108_cf055_no_pad`, `43.93%` MFU,
  `63,458.55 tok/s`, `30.907GB`.
- Treat `cf=0.55` as an A40 benchmark winner, not production-safe yet. It is
  likely winning by reducing routed expert work through token dropping.
- Keep safer baselines locked for comparison: `cf=0.75` and `cf=1.0`.
- Conservative profiled reference: `ep1_profile_e12_top4_mbs3_gbs108_cf075_no_pad`,
  exact Nsight CSV exported under
  `outputs/pipeline_runs/a40_moe_ep1_winner_exact_profile_20260523/analysis/nsys_csv/`.
- Caveat: `capacity_factor=0.55` must be quality-checked on real data because
  the short fixture logs did not expose an explicit dropped-token counter.
- Required production gate: compare `cf=1.0`, `cf=0.75`, `cf=0.65`, and
  `cf=0.55` with the same seed/data/token budget, and track routed, kept, and
  dropped expert assignments per MoE layer.

Canonical run directory:

```text
outputs/pipeline_runs/a40_moe_ep1_replication_20260523/
```

| variant | TP | PP | CP | EP | DP | MFU | TFLOP/s/GPU | tok/s | max alloc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_no_profile` | 1 | 1 | 1 | 3 | 3 | 25.70% | 38.47 | 37064.61 | 31.40 GB |
| `ep1_replicated_no_profile` | 1 | 1 | 1 | 1 | 3 | 30.14% | 45.11 | 43284.12 | 31.43 GB |

The Nsys comparison confirms the reason:

- `EP=3`: NCCL kernels were `33.0%` of GPU kernel time, about `39.0s`.
- `EP=1`: NCCL kernels fell to `4.1%`, about `3.7s`.

Interpretation: for this scale, the experts are small enough to replicate on
each A40. Expert parallelism mostly adds MoE token-dispatch communication, so
use `EP=1` unless memory forces sharding.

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

Recommended next actions:

1. Rerun `dense_1b3_g6_gbs120_gaf` on real tokenized multilingual data, still
   on A40, to separate fixture-speed effects from sustained training behavior.
2. Confirm the same 1.3B dense recipe on H100 when nodes become available,
   then retune microbatch/global batch and Transformer Engine settings there.
3. Keep GLM as the next dense architecture comparison, but do not expect it to
   beat the current dense GPT row on A40 without further recipe work.
4. Fix MLA/MoE fit rows before throughput tuning: use legal TP/EP combinations
   and handle the 600M DeepSeek OOM path before trying MFU pushes.


## Architecture Inclusion Push Results

Status as of 2026-05-22: the follow-up architecture push added GLM, Qwen
1.3B dense, MoE, MLA/MoE, Gemma, and Nemotron repair stages to the same A40
matrix path. The run did not beat the dense GPT A40 winner, but it established
which families are near the dense target and which need recipe or memory work
before meaningful MFU tuning.

Canonical run directory:

```text
outputs/pipeline_runs/a40_arch_push_20260522/
```

Canonical result artifacts:

- aggregate report:
  `outputs/pipeline_runs/a40_arch_push_20260522/analysis/promotion_report.md`
- full probe table:
  `outputs/pipeline_runs/a40_arch_push_20260522/analysis/all_probe_results.csv`
- updated scaling matrix:
  `configs/scaling/a40_multinode_scaling_matrix.yaml`

Best architecture rows from this push:

| family | scale | variant | GPUs | tok/s | TFLOP/s/GPU | MFU | interpretation |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `glm_dense` | `1b3` | `glm_1b3_g6_gbs120_gaf` | 6 | 59480.49 | 59.53 | 39.77% | closest new architecture row; below dense GPT winner |
| `qwen3_dense` | `1b3` | `qwen_1b3_g6_gbs120_gaf` | 6 | 68157.33 | 59.47 | 39.73% | best Qwen dense row; also below dense GPT winner |
| `qwen3_dense` | `1b3` | `qwen_1b3_g9_gbs180_gaf` | 9 | 101895.48 | 59.20 | 39.55% | scales throughput, but MFU falls slightly versus 6 GPUs |
| `glm_dense` | `1b3` | `glm_1b3_g9_gbs180_gaf` | 9 | 88324.51 | 58.94 | 39.37% | similar 9-GPU pattern to Qwen |
| `qwen3_dense` | `600m_active` | `qwen_600m_g6_mbs3_gbs216_gaf` | 6 | 80653.44 | 56.71 | 37.89% | healthy but less compute-dense than 1.3B |
| `glm_dense` | `600m_active` | `glm_600m_g6_mbs2_gbs192_gaf` | 6 | 89242.54 | 53.73 | 35.89% | useful dense comparison row |

MoE and repair-stage outcomes:

| family | scale | best variant or blocker | outcome |
| --- | --- | --- | --- |
| `qwen3_235b_a22b_moe` | `600m_active` | `qwen235_ep3_g3_mbs2_gbs72_gaf` | best MoE row: `23.46%` MFU, `35.11` TFLOP/s/GPU |
| `generic_moe` | `600m_active` | `generic_ep2_g6_mbs2_gbs96_distopt_gaf` | `22.10%` MFU; useful plumbing baseline, not dense-competitive |
| `qwen3_30b_a3b_moe` | `600m_active` | `qwen30_ep3_g3_mbs2_gbs72_gaf` | OOM on A40 |
| `kimi_k25_mla_moe` | `300m` | `kimi_300m_ep2_g6_mbs2_gbs144_gaf` | runs as diagnostic, `4.88%` counted MFU |
| `deepseek_v3_mla_moe_mtp` | `300m` | `deepseek_300m_ep2_g6_mbs2_gbs144_gaf` | runs as diagnostic, `5.87%` counted MFU |
| `deepseek_v3_mla_moe` | `300m` | `deepseek_mtp_off_300m_ep2_g6_mbs2_gbs144_gaf` | MTP-off control runs, `4.73%` counted MFU |
| Kimi/DeepSeek MLA 600M | `600m_active` | TP2+EP3 and EP6 repair rows | TP+EP conflicts with sequence-parallel/torch LayerNorm; EP-only rows OOM |
| `gemma3` | `300m` | `gemma_300m_g3_mbs1_fit` | runs as diagnostic, `6.75%` MFU |
| `gemma3` | `600m_active` | `gemma_600m_tp2_g6_mbs1_seqpar` | TP2 repair now fits, `5.08%` MFU, high GPU util but poor model FLOP rate |
| `nemotron_hybrid` | `300m` | `nemotron_300m_g3_mbs1_fit` | runs as diagnostic, `10.15%` MFU |
| `nemotron_hybrid` | `600m_active` | `nemotron_600m_tp2_g6_mbs1_seqpar` | TP2 repair now fits, `8.95%` MFU, still diagnostic |

Implementation lessons from this pass:

1. GLM and Qwen dense 1.3B are the only new families close to the A40 `40%`
   target. They should be kept for H100 transfer, but the dense GPT row remains
   the current A40 winner at `41.38%` MFU.
2. The 6-GPU shape is still the best MFU target. 9-GPU rows improve absolute
   tokens per second but lose a small amount of per-GPU MFU.
3. MoE rows are now runnable enough for plumbing and accounting work, but their
   counted MFU is much lower than dense on A40. Do not use them as the next A40
   `>40%` candidate without active-parameter/accounting and kernel work.
4. MLA/MoE 600M needs recipe-level work before throughput tuning. The current
   local stack cannot combine TP+EP without sequence parallel, while sequence
   parallel trips the torch LayerNorm path; EP-only fallback rows hit the A40
   memory wall.
5. Gemma and Nemotron 600M TP2 fit once sequence parallel is disabled, but
   their counted MFU is far below the dense target (`5.08%` and `8.95%`).
   Treat them as architecture-coverage diagnostics, not A40 MFU candidates.
6. The scaling driver now respects an explicit `model.sequence_parallel=` row
   override instead of unconditionally appending sequence parallel for TP/EP
   rows. This keeps fit-repair rows auditable and prevents hidden override
   conflicts.


## MoE-Only A40 Push Results

Status as of 2026-05-22: the MoE-only implementation pass added a dedicated
health, baseline, fusion/overlap, dispatcher, topology, active-compute,
MLA/MoE repair, and winner-push path to the A40 matrix. The best MoE row is
now materially better than the earlier MoE baseline, but still far below the
A40 dense `>40%` winner.

Canonical run directory:

```text
outputs/pipeline_runs/a40_moe_push_20260522/
```

Canonical result artifacts:

- aggregate report:
  `outputs/pipeline_runs/a40_moe_push_20260522/analysis/promotion_report.md`
- full probe table:
  `outputs/pipeline_runs/a40_moe_push_20260522/analysis/all_probe_results.csv`
- updated scaling matrix:
  `configs/scaling/a40_multinode_scaling_matrix.yaml`

Best confirmed MoE rows from this pass:

| family | scale | variant | GPUs | TFLOP/s/GPU | MFU | interpretation |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `qwen3_235b_a22b_moe` | `600m_active` | `qwen235_ep3_g3_ep_overlap_delay_wgrad` | 3 | 38.19 | 25.51% | current MoE winner; EP overlap plus delayed wgrad is the best tested knob |
| `qwen3_235b_a22b_moe` | `600m_active` | `qwen235_ep3_g3_ep_overlap` | 3 | 38.07 | 25.43% | nearly identical; EP communication overlap is the main gain |
| `qwen3_235b_a22b_moe` | `600m_active` | `qwen235_ep3_g3_force_balance` | 3 | 36.86 | 24.62% | useful secondary knob, but weaker than EP overlap |
| `qwen3_235b_a22b_moe` | `600m_active` | `qwen235_ep3_g3_router_fusion` | 3 | 35.01 | 23.39% | roughly neutral versus baseline |
| `generic_moe` | `600m_active` | `generic_ep2_g6_mbs2_gbs96_profile` | 6 | 34.01 | 22.72% | plumbing baseline; lower MFU than Qwen EP3 |
| `qwen3_235b_a22b_moe` | `1b3` | `qwen235_1b3_ep3_pp2_g6_mbs1_gbs96_ep_overlap_delay_wgrad` | 6 | 33.63 | 22.46% | larger PP2 topology is slower per GPU than 600M g3 |

Negative results that matter:

| variant | outcome | implication |
| --- | --- | --- |
| `qwen235_600m_ep3_g3_mbs3_gbs108_ep_overlap_delay_wgrad` | OOM | the winning overlap recipe is already near the A40 memory wall at mbs2 |
| `qwen235_600m_ep3_g3_mbs4_gbs144_ep_overlap_delay_wgrad` | OOM | larger microbatch is not the near-term path without memory work |
| `qwen235_1b3_ep3_pp3_g9_mbs1_gbs144_ep_overlap_delay_wgrad` | invalid parallelism | PP3 + VPP2 is not valid for the current 24-layer shape/settings |
| `generic_moe_g6_ep2_nccl` first attempt | Triton cache race | shared `TRITON_CACHE_DIR`/`TRITON_HOME` export plus disabling permute fusion for health fixed the immediate false-NCCL symptom |

Implementation changes from this pass:

1. Added MoE-specific matrix stages: `moe_a40_health_probe`,
   `moe_baseline_profile`, `moe_fusion_overlap_sweep`,
   `moe_dispatcher_sweep`, `moe_topology_parallel_folding_sweep`,
   `moe_active_compute_sweep`, `mla_moe_repair_lane`, and
   `moe_winner_push_sweep`.
2. Fixed dry-run safety in the scaling driver so dry-runs no longer write
   misleading `probe_result.json` files.
3. Fixed explicit dispatcher overrides so rows can set
   `model.moe_token_dispatcher_type=flex` without being overwritten by the
   default `alltoall` append.
4. Exported `TRITON_CACHE_DIR`, `TRITON_HOME`, and
   `PROOF_TRITON_CACHE_PARENT` through the Bridge training wrapper so Slurm
   ranks see the shared Triton cache settings.
5. Added Triton-cache and EP-overlap/VPP failure classification so root causes
   are not hidden as generic NCCL or failed statuses.

Current MoE diagnosis:

- The largest gain came from overlapping MoE expert-parallel communication.
  `delay_wgrad_compute=true` added only a small extra margin, but it is the
  current best row.
- More GPUs are not automatically better for MoE MFU on A40. The 1.3B PP2 g6
  row was slower than the 600M EP3 g3 row, despite using more GPUs and a larger
  model.
- The best MoE row is memory-constrained. `mbs3` and `mbs4` OOM with the best
  overlap recipe, while the successful mbs2 row already reserves about 93% of
  A40 VRAM.
- The current path to `>40%` MoE MFU is not another broad A40 sweep. It needs
  memory reduction or a different accounting/architecture setup: selective
  recompute, cheaper logits/loss memory, better PP/VPP combinations, or H100
  FP8/Transformer Engine behavior.
- Use the MoE A40 results as a launch and recipe-quality baseline. The dense
  GPT row remains the only confirmed A40 `>40%` MFU training row.

Recommended next MoE work:

1. Add a memory-reduction lane for the 600M EP3 winner: selective activation
   recompute, no checkpoint save, optimizer-state reductions where legal, and
   one mbs3 retry only after memory drops.
2. Add valid PP/VPP candidates only where the layer count divides cleanly.
   For 24 layers, PP2 with VPP2 is valid; PP3 needs a different VPP choice or
   no EP A2A overlap.
3. Revisit dispatcher `flex`/DeepEP only after the current alltoall winner is
   stable; do not spend large runs on dispatcher rows before fit is proven.
4. Treat MLA/MoE as a separate repair lane until 600M rows fit cleanly. Kimi
   and DeepSeek diagnostics should not be compared to Qwen MoE MFU until their
   active-parameter accounting and memory behavior are reliable.
5. On H100, start from `qwen235_ep3_g3_ep_overlap_delay_wgrad`, then retune
   microbatch, FP8/TE, and dispatcher settings rather than replaying the full
   A40 matrix.

The next executable lane is now encoded as
`moe_memory_dispatcher_push_sweep`. Run it in this order:

1. Memory rows on 3 GPUs: compare the mbs2 winner with selective recompute,
   then retry mbs3 with selective and full recompute. This tests whether A40
   memory headroom can be converted into a larger useful microbatch.
2. Dispatcher rows on 3 GPUs: test Flex/DeepEP with 12 and 20 SMs while keeping
   the same mbs2 baseline and EP-overlap/delayed-wgrad recipe. This isolates
   communication-dispatch improvements from memory changes.
3. Combined memory plus dispatcher row: retry mbs3 with selective recompute and
   Flex/DeepEP only after both ingredients are represented independently.
4. One 9-GPU row: scale the current mbs2 alltoall winner only after per-GPU
   behavior is understood. Do not move to 15+ GPUs until this row improves or
   at least preserves MFU.

Expected A40 ceiling: a good outcome is roughly `30-35%` MoE MFU. The dense
`>40%` result should not be treated as directly reachable for MoE on A40 unless
memory and dispatcher overheads improve materially.

Executed outcome for `moe_memory_dispatcher_push_sweep`:

| variant | GPUs | status | TFLOP/s/GPU | MFU | interpretation |
| --- | ---: | --- | ---: | ---: | --- |
| `qwen235_600m_ep3_g9_mbs2_gbs216_overlap_delay_wgrad` | 9 | ok | 36.60 | 24.45% | scales tokens/sec, but loses MFU versus the 3-GPU winner |
| `qwen235_600m_ep3_g3_mbs3_selective_recompute_overlap_delay_wgrad` | 3 | ok | 36.26 | 24.22% | mbs3 now fits, but recompute cost outweighs overhead amortization |
| `qwen235_600m_ep3_g3_mbs2_selective_recompute_overlap_delay_wgrad` | 3 | ok | 35.63 | 23.80% | reduces VRAM substantially, but slows the winner recipe |
| `qwen235_600m_ep3_g3_mbs3_full_recompute_fit` | 3 | ok | 26.81 | 17.91% | proves memory headroom, but full recompute is far too expensive |
| Flex/DeepEP rows | 3 | deepep_nvshmem_disabled | n/a | n/a | DeepEP v1 can be built/imported for SM86 only with NVSHMEM disabled, but Flex dispatch aborts because the runtime still needs NVSHMEM paths |

DeepEP follow-up on 2026-05-22: the official V2 path was not usable on A40 in
the current environment because it targets Hopper/SM90 plus newer CUDA/NCCL Gin
APIs. A patched legacy `v1.2.1+9af0e0d` build for `TORCH_CUDA_ARCH_LIST=8.6`
installed and imported, but first rejected EP=3; after adding a local EP=3
config entry, all three Flex rows failed inside DeepEP with
`NVSHMEM is disable during compilation`. Rebuilding the legacy path with
NVSHMEM exposed reached compile-time failures in Hopper/TMA/FP8/NVSHMEM-internal
code, so the current A40 setup does not have a working DeepEP Flex dispatcher.

Conclusion: the next A40 blocker is not just memory. Selective recompute makes
mbs3 fit but drops MFU; full recompute creates large memory headroom but is too
slow. Dispatcher optimization via DeepEP is blocked on a compatible NVSHMEM/EP
dispatcher build rather than on Python package availability. The current MoE
winner therefore remains `qwen235_ep3_g3_ep_overlap_delay_wgrad` at `25.51%`
MFU.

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
| `gemma3` | Gemma-style dense/GQA proxy | 600M-active TP2 repair fits at `5.08%` MFU | diagnostic only; needs recipe/kernel work before promotion |
| `nemotron_hybrid` | hybrid attention/Mamba proxy | 600M-active TP2 repair fits at `8.95%` MFU | diagnostic only; keep for H100 architecture coverage |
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
3. Study-local GLM dense recipe builder in `src/multilingual_megatron/pipeline/backends/megatron_bridge/study_bridge_recipes.py`.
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
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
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
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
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
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --output-root "${A40_ROOT}" \
  --stage aggregate
```

Then run stages in order:

```bash
for STAGE in core_fit core_strong promotion_15_30 all_nine_sanity; do
  PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
    --config configs/pipeline \
    --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
    --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
    --output-root "${A40_ROOT}" \
    --stage "${STAGE}" \
    --max-gpus 30 \
    --parallelism 1 \
    --force

  PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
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
