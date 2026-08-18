# Nemotron 3 Super L35 LatentMoE optimization handoff

## Current decision

This is the Stage 2 scaled Nemotron 3 Super LatentMoE hybrid: 35 main
decoder blocks with 16 Mamba, 16 LatentMoE, and 3 attention blocks; hidden
size 1536; 512 routed experts with Top-22 sigmoid routing; latent size 384;
1024-wide routed experts; a 2048-wide shared expert; sequence length 8192;
and repeated MTP depth 2 with weight 0.3. The exact unique-model ledger is
**1,142,423,296 active** and **7,693,401,856 total parameters**.

Keep architecture, router/load-balancing semantics, MTP, no-drop policy,
native-tokenizer/K200 data contract, GBS32, and ordinary FP32 AdamW states
fixed during strict systems comparisons.

The best valid one-node system result is **88,117.11 tokens/s aggregate** and
**15.260% logical 6N MFU** on four H100s. It uses BF16, TP1/PP1/CP1/EP4/ETP1,
MBS2/GBS32 (four accumulation microbatches), all-gather dispatch, grouped
GEMM with single grouped weights, the Transformer Engine operation fuser,
full block recomputation of 27 main blocks, and router fusion. Its 48-step
unprofiled run had finite loss/gradients, zero drops/skips/NaNs, 2.97495 s
median step time, and 3.616 GiB memory headroom.

The one-node result above is the historical optimization baseline, not the
final production measurement. Production completion and its evidence are
recorded below.

## Production status — completed 2026-08-18

The 69B Nemotron production continuation completed successfully; no training
job remains active. It used the frozen contract
`configs/stage2/nemotron3_super_l35/production_69b_wsd_rebranch_v1.json` with
native Nemotron/K200 data, sequence length 8192, GBS32, BF16, EP4/all-gather,
no token dropping, and the long WSD schedule.

- **Training result:** step **263,485 / 263,485**, 8,431,520 samples, exactly
  **69,071,011,840 token positions (69.071B)**.
- **Scientific continuation:** validated full-state source `iter_0093624`
  (before the prior cooldown), replayed under the long-WSD contract, then
  continued through the reservation handoff at step 254,479, tail step
  258,848, and final step 263,485.
- **Slurm:** reservation-tail job **2462697** and normal-queue job
  **2462698** both completed with exit code 0; the normal job was bound with
  `afterok:2462697`.
- **Health:** the final logged window (step 263,480) had loss **2.028159**,
  LR **4.528252e-6**, about **169–170 TFLOP/s/GPU**, zero skipped/NaN updates,
  and zero routed-token drops. Final model/optimizer/RNG/scheduler audits
  pass at step 263,485.
- **Evidence:** final checkpoint
  `outputs/pipeline_runs/otus_nemotron3_super_l35_69b_wsd_rebranch_v1_retry3/normal_queue/checkpoints/iter_0263485`,
  its full-state audit, and the `.training_complete` marker are present; the
  reservation handoff receipt is under
  `outputs/pipeline_runs/otus_nemotron3_super_l35_69b_wsd_rebranch_v1_retry3/reservation_tail/`.
  The bound continuation contract SHA-256 is
  `ca5dca3eeecc6a9b6e05af0959e50a2cf1b93589e3c1779d4a843812ddd6c5b9`.
- **Remaining work:** downstream evaluation, export/benchmarking, archival,
  and the final report. No further training steps are pending.

## Configuration map

The committed-style bundle is under `configs/stage2/nemotron3_super_l35/`:

- `architecture_nemotron3_super_latentmoe_7p69b_a1p14b_v1.json`: frozen
  architecture, tokenizer/data, routing, MTP, optimizer, and exact parameter
  ledger.
- `runtime_otus_h100_v1.json`: observed winner runtime, effective topology,
  selected setting, portability warnings, and profiler summary.
- `optimization_base_v1.json`: complete historical two-node campaign,
  including measured rejections and original evidence paths.
- `one_node_te_compute_opt_v1.json`: one-node Transformer Engine grouped-MLP
  and operation-fuser campaign.
- `premidnight_search_gpu1004_v1.json`: bounded MBS/precision search derived
  from the one-node base.
- `winner_gpu1004_v1.json`: authoritative profile containing the current
  block-27/router-fusion winner and its focused Nsight phase.
- `production_merlin_phase2_v1.json`: fail-closed production projection and
  missing readiness gates. It does not authorize or launch training.

The legacy profile copies used while reconstructing this campaign were removed
after this bundle was validated. The Stage 2 bundle is the sole reviewed
configuration authority; raw receipts and profiler evidence remain in the
preserved output roots listed below.

Executable recipe: `stage2_nemotron3_super_l35_pretrain_config` in
`src/multilingual_megatron/pipeline/backends/megatron_bridge/study_bridge_recipes.py`.
Campaign controller:
`src/multilingual_megatron/experiments/throughput/otus_stage2_mfu.py`.
Scientific context:
`external/research/master_thesis/docs/stage2_experimental_design_decisions.tex`,
especially S2-D14--S2-D17.

## What produced the improvement

- The fresh one-node BF16/full-recompute control reached 77,288.72 tok/s and
  13.385% MFU. Reducing recomputation to a measured memory-safe block count
  of 27 raised the matched result to 83,474.72 tok/s and 14.456% MFU.
- Router fusion on that block-27 setting reached 88,117.11 tok/s: **+5.56%**
  over the block-27 measurement and **+14.01%** over the fresh full-recompute
  control.
- The operation-fuser setting is viable only with the pinned isolated runtime.
  The winning profile enables fail-closed TE grouped-MLP and MTP/recompute
  guards; retain them when reproducing the setting.
- Block 27 is the current memory/performance boundary. Block 26 fell below the
  2 GiB headroom gate; blocks 28 and 30 were healthy but slower. Do not assume
  that less recomputation or a larger MBS is automatically faster or feasible.

## Current profiler finding

The valid late Nsight trace profiles the confirmed block-27 setting before
router fusion. Across the four GPUs it reports:

- 78.16% compute-class occupancy;
- 9.59% exposed communication;
- 12.25% idle time;
- NCCL AllGather as the largest exposed communication class;
- 25,262 CUDA synchronization calls with 7.392 s union duration; and
- roughly 253,000 `other_compute` kernels per GPU over the eight-step capture.

The controller labels the bottleneck `compute_kernel_efficiency`. “Compute”
here includes large numbers of small/elementwise/runtime kernels; it does not
mean that 78% of wall time is useful tensor-core model FLOPs. Likewise, summed
kernel durations are not wall time. Use interval-union/exposed timing from the
bottleneck report.

The winner log still emits the AccumulateGrad stream-mismatch warning. The
next profile must capture the exact router-fusion winner after long
confirmation; the existing trace cannot prove the winner's final critical
path.

## Important negative and non-promotable results

- The apparent 156,354.53 tok/s / 27.078% MBS3 result is **not valid evidence**.
  It changed GBS to 96, ran only eight steps, had 56.95% step-time CV, only
  1.492 GiB headroom, and was marked `throughput_evidence=false` and
  `valid=false`.
- One-node BF16 MBS4/full-uniform recomputation completed one cold step and
  then OOMed. MBS8 was dependency-blocked. One-node FP8 MBS2/MBS4/MBS8
  no-recompute gates OOMed before a promotable measurement.
- The earlier eight-GPU FP8 EP4/all-gather winner reached 115,724.09 tok/s but
  only 10.021% MFU. It is a different GPU count/runtime regime and is not the
  current per-GPU winner.
- On that earlier profile, attention/Mamba CUDA graphs improved only 1.23%,
  BF16 gradient-reduction transport 0.84%, the 200-Gb/s-only HCA filter 0.26%,
  and router fusion regressed 0.79%; all missed the 2% gate. DDP bucket
  padding, larger buckets, TE LayerNorm SM margins, and NCCL user buffers were
  neutral or negative.
- Wide native CUDA-graph scopes captured successfully but invalidated the
  required routed-assignment telemetry. Dynamic router/dispatch scopes should
  remain outside promotion evidence until telemetry is trustworthy.
- DeepEP variants did not produce a valid improvement for this model/runtime;
  most failed backend/runtime gates, while the short BF16 EP8 probe was slow.
  Do not treat backend initialization failures as performance results, but do
  not retry them before the stronger one-node compute bottleneck is resolved.
- MBS4 OOMs occurred at output/activation liveness boundaries, not merely
  allocator fragmentation. Selective `moe_act` recomputation did not repair
  the measured output-projection peak.

## Optimization lessons and guardrails

- Preserve GBS32 for strict comparisons. Increasing GBS/GA may amortize work,
  but it changes the scientific training contract and can create misleading
  headline throughput.
- Use unprofiled late windows for throughput/MFU. Nsight runs are diagnostic
  only.
- Require a new phase name and campaign root for every retry. The controller
  deliberately rejects unchanged retries with existing receipts.
- The winner depends on the effective conda runtime, not the loaded CUDA 12.6
  module label. Verify PyTorch CUDA, NCCL, TE, MCore override, and library paths
  from the process before comparing results.
- Keep `PROOF_REQUIRE_TE_GROUPED_MLP_FUSED=1` and
  `PROOF_ENABLE_MTP_FULL_RECOMPUTE_PADDING_MASK_COMPAT=1` fail-closed.
- GPU utilization near 100% does not imply high MFU. Small kernels,
  synchronization, recomputation, and launch overhead can keep the device busy
  without delivering useful model FLOPs.
- Do not compare aggregate tokens/s across four and eight GPUs without also
  reporting GPU count, per-GPU throughput, and the matching MFU denominator.

## Recommended continuation

1. Copy `winner_gpu1004_v1.json` to a new uniquely named profile. Replace the
   expired holder `2414565`, node, ports, campaign root, allocation end, and
   temporary paths. Do not overwrite the historical receipts.
2. Re-run `bf16_ep4_mbs2_gbs32_block27_routerfusion_measure48_v1` as two
   separate **512-step unprofiled** confirmations. Retain it only if both are
   healthy and within 3%.
3. Capture a late Nsight trace of that exact winner. Preserve GBS32 and all
   winner settings; change only profiling instrumentation.
4. If the stream warning remains, test exactly one runtime change:
   `PROOF_ALIGN_DDP_INIT_TO_ACTIVE_STREAM=1`. Require an eight-step health gate
   followed by a matched unprofiled A/B before promotion.
5. Only after stream alignment is proven, retry narrow Transformer Engine CUDA
   graphs for stable attention/Mamba scopes. Keep router and dynamic dispatch
   outside graphs initially.
6. Use the exact-winner trace to separate TE grouped-MLP GEMMs, recomputation,
   Mamba/attention, elementwise kernels, host synchronization, and DDP
   AllGather. Target the largest exposed wall-time component with one change.
7. After mock-data confirmation, repeat the winner on the native K200 manifest
   and run a measured two-node scale gate. Do not infer scale-out from ideal
   linear arithmetic.

Useful controller commands after creating a fresh holder-bound profile:

```bash
PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.throughput.otus_stage2_mfu \
  inventory --profile <new-profile.json>

PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.throughput.otus_stage2_mfu \
  dry-run --profile <new-profile.json> --phases <phase> [<phase> ...]
```

Inside an existing holder use the controller's adopted `srun --jobid` or
`ssh_extern` path recorded by that holder. Never submit nested Slurm jobs.

## Historical pre-production projection

The following estimates describe the pre-production optimization projection;
they are retained for provenance and are superseded by the completed run
status above.

The four-GPU winner needs 115,485.51 tok/s for 20% MFU, another 31.06% over
the current observation. For the recorded one-node reservation target it needs
133,238.06 tok/s minimum or 146,076.10 tok/s with the configured safety margin.
At the current derated rate, 69.071B tokens require approximately 229.20 wall
hours and 916.79 H100 GPU-hours, so the one-node result does not fit.

Perfect two-node linear scaling would project 176,234.22 tok/s and 114.60 wall
hours, but this is not measured evidence and preserves the same approximately
916.79 GPU-hour cost. Inter-node DDP/EP behavior may reduce scale efficiency.

At the time of this projection, long training was blocked by native K200 data,
LR calibration, winner confirmations, profiling, checkpoint/resume, real-data
health, scale testing, and authorization. Those gates were subsequently
closed by the production run documented above; only downstream evaluation and
archival remain.

## Preserved evidence

- Final campaign root:
  `outputs/pipeline_runs/otus_nemotron3_super_l35_gpu1004_block30_continuation_v1/`.
- Best phase: `bf16_ep4_mbs2_gbs32_block27_routerfusion_measure48_v1`.
- Best metrics:
  `outputs/pipeline_runs/otus_nemotron3_super_l35_gpu1004_block30_continuation_v1/bf16_ep4_mbs2_gbs32_block27_routerfusion_measure48_v1/metrics.json`.
- Longest block-27 confirmation:
  `bf16_ep4_mbs2_gbs32_block27_recompute_confirm256_v1` (without router
  fusion), 83,184.67 tok/s / 14.406% MFU.
- Profiler report:
  `outputs/pipeline_runs/otus_nemotron3_super_l35_gpu1004_block30_continuation_v1/profile_bf16_ep4_mbs2_gbs32_block27_recompute_late8_v1/bottleneck_report.json`.
- Nsight report:
  `outputs/pipeline_runs/otus_nemotron3_super_l35_gpu1004_block30_continuation_v1/profile_bf16_ep4_mbs2_gbs32_block27_recompute_late8_v1/nsys/profile_gpu1004.nsys-rep`.
- Historical two-node campaign:
  `outputs/pipeline_runs/otus_nemotron3_super_l35_mfu_v1/`.
- Transformer Engine commit: `f07a86029d3831d5512e26c3e0791566a72e14f0`.
- Effective Megatron Core override commit:
  `78901d8a71b92ed19e3e31e00815e6bde558e9de`.
- Bridge commit: `f79fe71e2093e65db3917d9e2ebed66456d4a3f2`.
- Checked-in Megatron-LM commit: `d0b3b775498a8ae6870075f1a5fc32bc260aa1b3`.
