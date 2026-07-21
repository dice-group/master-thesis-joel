# H100 A/B Ladder Launch Readiness

Date: 2026-06-27

This workflow gates the full A/B Stage 1 launch before spending the 8B/16B
token budgets. It keeps the scientific recipe fixed:

- Shared Stage 1 token-ramp policy: `GBS=32` before 0.5B tokens, `GBS=64`
  from 0.5B to 1B, and `GBS=128` afterwards.
- Calibration/tuning measures the plateau condition `GBS=128`, because A/B
  runs spend most useful training there.
- No token dropping, no pad-to-capacity, no top-k change, no tokenizer/data
  change, and no sequence-length change.
- Clean non-profiled rows are promotion evidence. Nsight rows are diagnostic.

## Phases

Use a fresh `OUT` directory for a new attempt:

```bash
OUT=outputs/pipeline_runs/h100_ab_ladder_launch_readiness_20260627 \
  bash scripts/launch_h100_ab_ladder_readiness_20260627.sh preflight
```

Run phases in order:

```bash
bash scripts/launch_h100_ab_ladder_readiness_20260627.sh submit-e16-e32-tune
bash scripts/launch_h100_ab_ladder_readiness_20260627.sh collect-e16-e32-tune

bash scripts/launch_h100_ab_ladder_readiness_20260627.sh submit-e16-e32-nsys
bash scripts/launch_h100_ab_ladder_readiness_20260627.sh collect-e16-e32-nsys

bash scripts/launch_h100_ab_ladder_readiness_20260627.sh submit-te-gemm-replay
bash scripts/launch_h100_ab_ladder_readiness_20260627.sh collect-te-gemm-replay

bash scripts/launch_h100_ab_ladder_readiness_20260627.sh submit-te-gemm-no-graph
bash scripts/launch_h100_ab_ladder_readiness_20260627.sh collect-te-gemm-no-graph

bash scripts/launch_h100_ab_ladder_readiness_20260627.sh submit-te-gemm-fp8
bash scripts/launch_h100_ab_ladder_readiness_20260627.sh collect-te-gemm-fp8

bash scripts/launch_h100_ab_ladder_readiness_20260627.sh submit-te-gemm-nsys
bash scripts/launch_h100_ab_ladder_readiness_20260627.sh collect-te-gemm-nsys

bash scripts/launch_h100_ab_ladder_readiness_20260627.sh submit-segment-smoke
bash scripts/launch_h100_ab_ladder_readiness_20260627.sh collect-segment-smoke

bash scripts/launch_h100_ab_ladder_readiness_20260627.sh submit-real-training-confirm
bash scripts/launch_h100_ab_ladder_readiness_20260627.sh collect-real-training-confirm

bash scripts/launch_h100_ab_ladder_readiness_20260627.sh report
```

Main report:

```text
outputs/pipeline_runs/h100_ab_ladder_launch_readiness_20260627/analysis/h100_ab_ladder_launch_readiness_report.md
```

## What Gets Tested

- `preflight`: no GPU. Materializes dry-run configs, validates the A/B
  production run matrix has `32` rows, checks A=8B and B=16B token budgets,
  verifies the `[32,64,128]` ramp smoke, and confirms the TP2 B/E32 and A/E32
  feasibility candidates exist.
- `submit-e16-e32-tune`: bounded clean H100 rows for the unresolved fixed-policy
  A/B bottlenecks: `A/E16`, `A/E32`, and `B/E32`, including TP2 vocab-sharding
  candidates for E32.
- `submit-e16-e32-nsys`: diagnostic Nsight rows for the same bottleneck family.
  The profiler output explains the bottleneck but is not used for MFU
  promotion.
- `submit-te-gemm-replay`: exclusive-node BF16 replay for the three current
  launch blockers: `A/E16`, `A/E32`, and `B/E32`. This checks whether the high
  CV / under-target rows were contaminated by co-runs. It is measurement
  hygiene, not an implementation optimization.
- `submit-te-gemm-no-graph`: actual BF16 config ablation for the same three
  rows. It disables the attention CUDA graph with `model.cuda_graph_impl=none`
  while keeping the fixed `GBS=128`, MBS, tokenizer, data, top-k, and dropless
  policy unchanged. Older local evidence showed attention graph capture was not
  a reliable win for A/E16 and A/E32, so this is the first low-risk config knob
  to re-test under launch-readiness conditions.
- `submit-te-gemm-fp8`: narrow FP8 feasibility branch for the same three rows at
  fixed `GBS=128` and the current legal MBS. Router padding for FP8 is disabled
  because previous allgather attempts failed with router-padding validation.
  This branch is rejected unless it beats the BF16 fixed-policy baseline cleanly.
- `submit-te-gemm-nsys`: exclusive-node Nsight diagnostics for the same BF16
  shapes. Use it to confirm whether the blocker remains TE/GEMM dominated after
  isolation.
- `submit-segment-smoke`: one real H100 segmented A/E4 run that exercises the
  ramped GBS segments, checkpoint handoff, and cooldown readout resolution.
- `submit-real-training-confirm`: the final acceptance pass for the currently
  accepted A/B MFU table. It runs all eight A/B production shapes
  (`A/B x E={1,4,16,32}`) through the real pipeline path from training to
  cooldown readout. It uses K200 data/tokenizer, the `[32,64,128]` token-ramp
  policy, one real checkpoint, no Nsight, no token dropping, and the selected
  B/E32 no-graph BF16 config.
  The confirmation token budget is intentionally longer than the tiny segment
  smoke so the final `GBS=128` plateau has enough iterations after checkpoint
  resume/autotune warmup for a stable MFU measurement.

## Gates

Do not start the full A/B ladder until the report says `launch_ready: yes`.

The gate requires:

- Static A/B production matrix is valid.
- Segmented checkpoint/cooldown smoke completes and all cooldown readout rows
  finish from real checkpoints.
- All eight accepted A/B MFU values are reproduced under real train-to-cooldown
  conditions within `1.0` MFU point, with step-time CV below about `5%`,
  except that `B/E32` is temporarily accepted at `>=25.00%` MFU as an explicit
  launch-risk decision on 2026-06-28.
- Dense rows disable the Transformer Engine op-fuser because the current TE
  operation-based API does not support the dense SwiGLU gated MLP path.
- Nsight diagnostics exist for the remaining bottleneck family, or any missing
  profiler evidence is explicitly accepted as a launch risk.

Accepted A/B confirmation table:

| row | accepted MFU | normal floor | launch floor | note |
| --- | ---: | ---: | ---: | --- |
| `A/E1` | `37.23%` | `36.23%` | `36.23%` |  |
| `A/E4` | `32.29%` | `31.29%` | `31.29%` |  |
| `A/E16` | `29.00%` | `28.00%` | `28.00%` |  |
| `A/E32` | `27.00%` | `26.00%` | `26.00%` |  |
| `B/E1` | `39.65%` | `38.65%` | `38.65%` |  |
| `B/E4` | `33.83%` | `32.83%` | `32.83%` |  |
| `B/E16` | `33.69%` | `32.69%` | `32.69%` |  |
| `B/E32` | `28.50%` | `27.50%` | `25.00%` | temporary accepted risk |

If a TP2 E32 row wins, update the production A/B row mapping before the long
run. Parallelism can change as a systems implementation detail only if the
architecture, tokenizer, sequence length, top-k, data, and dropless policy stay
unchanged.

## 2026-06-27 TE/GEMM Blocker Update

The latest probe update improved the historical blocker rows, but the values
now need final confirmation under real training conditions:

| row | current best | MFU | top profiler phase |
| --- | --- | ---: | --- |
| `A/E16` | `opt_a_e16_ep1_ag_gbs128_mbs64_exclusive_clean` | `29.00%` | `te_gemm` around `42.7%` |
| `A/E32` | `opt_a_e32_ep1_ag_gbs128_mbs64_exclusive_clean` | `27.00%` | `te_gemm` around `42.0%` |
| `B/E32` | `opt_b_e32_ep1_ag_gbs128_mbs32_no_graph_clean` | `28.50%` | `te_gemm` around `48.2%` |

Router and permutation phases are small, so the blocker is local Transformer
Engine GEMM / projection shape efficiency, not token dispatch. The TP2
vocab-sharding candidates were tested and rejected for now because they lowered
per-GPU proposal MFU (`A/E32 TP2 15.27%`, `B/E32 TP2 18.87%`).

Older local evidence matters:

- The old near-30% `A/E32` and `B/E32` systems-best rows used row-specific
  larger GBS amortization. That is not the Stage 1 production policy after the
  fixed token-ramp decision.
- The isolated BF16 replay alone should not be expected to improve MFU except
  through cleaner placement/noise. It exists to confirm the baseline before
  comparing real config ablations.
- The first actual BF16 config ablation is `model.cuda_graph_impl=none`, because
  older fixed-policy CUDA-graph evidence showed unstable or slower A/E16 and
  A/E32 rows.
- MBS-only memory-edge rows OOMed in the final vocab projection, and selective
  recompute did not fix that wall.
- Precision-aware optimizer replay gave tiny/no gains.
- Previous FP8 Stage 1 probes were slower in this runtime stack, and FP8 router
  padding is invalid with the allgather dispatcher. Therefore FP8 is only a
  bounded recheck here, not a promotion assumption.

External guidance is consistent with this order:

- NVIDIA Megatron Bridge performance guidance emphasizes increasing per-GPU
  tensor sizes/microbatch only when memory permits, using CUDA graphs for static
  components, and applying memory optimizations only when they unlock useful
  larger shapes: https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-guide.html
- NVIDIA Megatron-Core MoE guidance lists grouped GEMM, router fusion,
  permutation fusion, EP overlap, and FP8 as the relevant MoE optimization
  families; our local allgather rows already have the fusion stack enabled, so
  the next tests must target local GEMM/projection efficiency rather than
  routing: https://docs.nvidia.com/megatron-core/developer-guide/latest/api-guide/moe.html
- Megatron-Core exposes fused/vocab-parallel cross entropy support, which is why
  these rows keep `model.cross_entropy_loss_fusion=true` and
  `model.cross_entropy_fusion_impl=te`: https://docs.nvidia.com/megatron-core/developer-guide/latest/api-guide/fusions.html

Promotion rule for the TE/GEMM branch:

- Clean non-profiled rows are the only MFU promotion evidence.
- Nsight rows are diagnostic only.
- A branch must reach `>=30%` proposal MFU, CV `<5%`, no OOM, finite loss, and
  no token-drop pathology.
- If a row improves by less than `3%` relative throughput/MFU over two safe
  ablations, stop tuning that row and update the compute budget instead of
  spending more H100 time.
