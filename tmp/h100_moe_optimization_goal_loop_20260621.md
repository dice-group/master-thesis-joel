# H100 MoE Optimization Goal Loop

Date: 2026-06-21
Repo: `/scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study`

This is the controlled execution plan for optimizing the Stage 1 H100 MoE runs. It is intentionally sequential to avoid uncontrolled compute spend. Do not run a broad factorial sweep until the earlier gates pass.

Codex is allowed to submit the named short H100 Slurm jobs in this goal loop when the user asks it to run the experiments. The allowed jobs are the prepared Phase -1/0/1/2 stages below, capped at `00:20:00` walltime per job. Codex should not submit production-length training, full A-D/K sweeps, FP8/DeepEP/memory-staircase stages, or any job longer than 20 minutes without a new explicit user instruction.

## Fixed Scientific Constraints

Keep fixed for Stage 1 production:

- Ladders: A/B/C/D, active parameters `92.8M`, `190.3M`, `349.2M`, `589.8M`
- Experts: `E={1,4,16,32}`, with dense `E=1` as control
- Languages: `K={1,16,50,200}`
- Sequence length: `2048`
- Tokenizer: thesis K200 64k SentencePiece
- Routing: Switch-style top-1
- Training/eval validity: near-dropless, aggregate drop rate `<0.1%`, no systematic language-level dropping
- MFU denominator: H100 SXM dense BF16 peak `989.5e12 FLOP/s/GPU`

Do not optimize by changing top-k, tokenizer, sequence length, language mixture, per-row drop/capacity policy, or NVIDIA 2:4 structured sparsity.

## Current Budget Problem

Current measured Stage 1 raw estimate:

| Group | Current raw H100h | Share |
| --- | ---: | ---: |
| Dense / E=1 | 552.2 | 13% |
| E=4 | 762.0 | 18% |
| E=16 | 1098.2 | 26% |
| E=32 | 1827.5 | 43% |
| Total | 4239.9 | 100% |

Optimization target:

- Raw Stage 1: about `3.4k` H100h
- With 25% overhead: about `4.2k` H100h

Planning MFU targets:

| Approach | Target MFU |
| --- | ---: |
| Dense / E=1 | 40.0% |
| E=4 | 31.5% |
| E=16 | 26.5% |
| E=32 | 18.5% |

Highest leverage rows:

| Priority | Row | Current MFU | Stage 1 contribution | Target |
| ---: | --- | ---: | ---: | --- |
| 1 | D/E32 EP4 alltoall MBS4 | 10.47% | ~1215 H100h | >=16%, stretch 18.5% |
| 2 | D/E16 EP2 alltoall MBS8 | 17.75% | ~717 H100h | >=22%, stretch 26.5% |
| 3 | C/E32 EP2 alltoall MBS8 | 16.18% | ~465 H100h | 18.5-20% |
| 4 | B/E32 EP1 allgather | 17.82% | ~115 H100h | >=20%, stretch 22-24% |

Dense is already good enough and should only be used as a hardware/control check.

## Compute-Spend Guardrails

Use short clean probes first. At `GBS=128`, `seq=2048`, `240` iterations equals about `62.9M` tokens. Based on current selected throughput, approximate 240-iteration costs are:

| Row | Approx H100h / 240 clean iters |
| --- | ---: |
| D/E1 dense control | 0.15 |
| B/E32 EP1 | 0.11 |
| C/E32 EP2 | 0.23 |
| D/E16 EP2 | 0.35 |
| D/E32 EP4 | 0.60 |

Hard cap before production lock:

- Phase -1 + Phase 0: `<=8` H100h
- Phase 1 local E32: `<=5` H100h
- Phase 2 EP communication: `<=15` H100h
- Phase 3 memory staircase: `<=15` H100h
- Phase 4 secondary cleanup: `<=10` H100h
- Final lock confirmation: `<=20` H100h
- Total optimization cap before production: `<=75` H100h

Stop early whenever a phase hits its pass gate. Do not spend remaining cap just because it exists.

Execution guardrails for Codex-submitted runs:

- Maximum Slurm walltime per job: `00:20:00`.
- Submit only named stages from this document.
- Parallel submission is allowed within one phase, but do not mix phases before the previous phase's gate has been checked.
- After submission, monitor `squeue`/collection state until jobs finish or time out.
- Collect and report real `tok/s/GPU`, proposal MFU, memory, step-time CV, routing/drop metrics, and NCCL evidence before moving to the next phase.
- If any row times out, OOMs, or fails setup, stop and diagnose instead of submitting the next phase.

## Phase -1: Transport and Topology Sanity

Purpose: prove EP2/EP4 jobs use the expected intra-node GPU communication path before tuning model flags.

Rows:

1. D/E32 EP4 alltoall MBS4
2. D/E16 EP2 alltoall MBS8
3. C/E32 EP2 alltoall MBS8

Diagnostic env only:

```text
unset NCCL_IB_DISABLE
unset NCCL_NET
unset NCCL_NET_PLUGIN
unset FI_PROVIDER
unset NCCL_P2P_DISABLE
unset NCCL_P2P_LEVEL

NCCL_DEBUG=INFO
NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH,NET,P2P
NCCL_DEBUG_FILE=${RUN_DIR}/nccl_%h_%p.log
```

Gate:

- NCCL logs show no forced Socket fallback for intra-node EP communicators.
- P2P/NVLink topology is visible where expected.
- No NCCL setup warnings, rank skew, or hangs.

Failure action:

- Fix launcher GPU binding, Slurm task layout, CUDA-visible device ordering, container NCCL/HPC-X stack, or node exclusivity.
- Do not proceed to model tuning until this is clean.

## Phase 0: Clean Baseline Reproduction

Purpose: establish clean, non-profiled baseline throughput and stability.

Rows:

1. D/E1 dense control
2. B/E32 EP1
3. C/E32 EP2
4. D/E16 EP2
5. D/E32 EP4

Run rules:

- No Nsys for promotion throughput.
- `160-240` iterations.
- `32-48` warmup iterations.
- No validation, no checkpointing.
- Exclusive/isolated node if possible.
- Median throughput over the final `12` log points (`log_interval=8`, roughly
  96 training iterations). The first `20`-point window still captured
  short-run drift in these 240-iteration probes.

Metrics:

- tokens/s/GPU
- proposal MFU
- Megatron MFU if available
- step p50/p90/p99 and CV
- max allocated/reserved memory
- GPU power and utilization
- aggregate drop rate and per-language drops
- tokens per expert / expert load skew
- aux loss and router stability

Gate:

- CV `<5%`
- no OOM/NCCL/setup errors
- memory below `84GB`, ideally `10-15%` production headroom
- drop rate `<0.1%`
- dense D stays around `40%+` MFU

Failure action:

- Fix measurement and runtime hygiene before any tuning.

## Phase 1: Local E32 Optimization

Purpose: isolate local MoE overhead without EP communication.

Anchor row:

```text
B/E32 EP1 allgather
```

Run sequence, stop as soon as the gate passes:

| Step | Test | Promote only if |
| ---: | --- | --- |
| 1 | BF16 MBS16 clean reference | reproduces current baseline |
| 2 | BF16 MBS32 | faster and memory-safe |
| 3 | BF16 MBS32, GBS256 diagnostic | improves throughput enough to justify recipe-wide GBS discussion |
| 4 | FP8 blockwise/current-scaling, router FP32 | loss/routing stable and clean MFU improves |
| 5 | CUDA graph attention-only | stable and clean MFU improves |

Required flags to verify:

```text
model.moe_grouped_gemm=true
model.moe_router_fusion=true
model.moe_permute_fusion=true
model.moe_router_dtype=fp32
model.cross_entropy_loss_fusion=true
model.cross_entropy_fusion_impl=te
```

Gate:

- Near-term: B/E32 `>=20%` MFU.
- Stretch: `22-24%` MFU.

Current B/E32 evidence from `outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621`:

- Phase 0 B/E32 EP1 MBS16 baseline: `181937.05 tok/s/GPU`, `21.00%`
  proposal MFU, `62.915GB` reserved.
- Phase 1 B/E32 EP1 MBS16/32 rows were externally cancelled and are diagnostic
  only. The corrected collector/checker marks them `cancelled`, not `ok`.
- Diagnostic signal: MBS32 reached `219551.09-230679.34 tok/s/GPU`
  (`25.34-26.62%` proposal MFU), but reserved `92.608GB`, above the `84GB`
  memory gate and with job cancellation evidence.
- Conclusion: do not promote MBS32. Treat B/E32 as passing the near-term gate
  through Phase 0 MBS16, while stretch needs either a clean isolated rerun or a
  memory-relief path.

Transfer:

- Apply successful local settings to A/B E32.
- Use the result to interpret the local compute portion of C/D E32.
- Reuse only non-confounding settings for E4/E16 EP1.

Failure action:

- If B/E32 cannot exceed `18.5-20%` after these steps, revise the E32 budget upward. Do not burn compute on A/E32.

## Phase 2: EP Communication Optimization

Purpose: reduce exposed all-to-all and communication overhead for C/D EP rows.

Start with D/E32 because it dominates the budget. Transfer only after D/E32 behavior is understood.

### Phase 2A: D/E32 EP4

Run sequence:

| Step | Test | Gate |
| ---: | --- | --- |
| 1 | alltoall, overlap off, clean transport | baseline reproduces |
| 2 | alltoall, overlap on, `delay_wgrad_compute=true`, `CUDA_DEVICE_MAX_CONNECTIONS=8` | >=10% tok/s improvement or clear overlap evidence |
| 3 | same as step 2 with GBS256 diagnostic | improves enough to justify recipe-wide GBS discussion |
| 4 | MBS8 only through memory staircase | faster and memory-safe |

Current D/E32 evidence from `outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621`:

- Phase 0 D/E32 EP4 baseline: `40143.33 tok/s/GPU`, `14.36%` proposal MFU.
- Phase 2 D/E32 EP4 GBS128 overlap: rejected (`21578.83 tok/s/GPU`,
  `7.72%` proposal MFU, `92.365GB` reserved, CV `5.273%`).
- Phase 2 D/E32 EP4 GBS256 overlap: rejected (`41945.72 tok/s/GPU`,
  `15.00%` proposal MFU, only `+4.49%` throughput, `84.024GB` reserved).
- Phase 2D D/E32 baseline Nsys: diagnostic only, job `1896518` completed
  cleanly. The profile is dominated by communication:
  - communication: `55.25%`
  - torch elementwise: `15.17%`
  - TE GEMM: `13.85%`
  - dispatch/permute: `5.59%`
  - top kernel: `ncclDevKernel_SendRecv` at `54.9%`
- Phase 3 D/E32 EP2 alltoall MBS4 GBS128: failed with CUDA OOM before usable
  throughput evidence.
- Phase 3 D/E32 EP2 alltoall MBS4 GBS256 overlap: failed with CUDA OOM before
  usable throughput evidence.
- Phase 3 D/E32 EP4 flex/DeepEP MBS4 GBS128: failed before training because
  the installed DeepEP build reports `NVSHMEM is disable during compilation`.
- Phase 3 D/E32 EP2 alltoall MBS4 GBS128 with distributed optimizer +
  precision-aware optimizer completed, but failed the memory gate:
  `41475.20 tok/s/GPU`, `14.83%` proposal MFU, CV `1.231%`, and `91.337GB`
  reserved.
- Phase 3 D/E32 EP2 alltoall MBS4 GBS256 overlap with distributed optimizer +
  precision-aware optimizer timed out at the 20-minute cap and failed the
  memory gate: `47256.14 tok/s/GPU`, `16.90%` proposal MFU, CV `1.480%`,
  and `96.056GB` reserved.
- Conclusion: plain EP all-to-all overlap with current BF16 shape is not enough
  for D/E32. EP2 can produce a useful MFU signal only with aggressive
  optimizer-state relief, but it is still not production-safe because memory is
  too high and the faster GBS256 row times out. The installed DeepEP stack is
  not usable for this experiment. The next D/E32 path should be a lower-memory
  systems path such as recipe-wide FP8 validation or a corrected
  DeepEP/NVSHMEM environment, not more dense-kernel tuning.

Near-term gate:

- D/E32 `>=16%` MFU.

Stretch gate:

- D/E32 `>=18.5%` MFU.

### Phase 2B: D/E16 EP2

Run only after Phase 2A identifies transport/overlap behavior.

Tests:

- alltoall overlap off clean baseline
- alltoall overlap on
- GBS256 diagnostic
- MBS16 only if memory relief makes it safe

Gate:

- Near-term: `>=22%` MFU.
- Stretch: `26.5%` MFU.

Current D/E16 evidence from
`outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621`:

- Phase 0 D/E16 EP2 baseline: `59505.15 tok/s/GPU`, `21.28%` proposal MFU,
  but failed memory gate at `86.346GB` reserved.
- Phase 2 D/E16 EP2 GBS128 overlap: `67669.27 tok/s/GPU`, `24.20%` proposal
  MFU, `+13.72%` throughput over baseline, CV `1.432%`, but failed memory gate
  at `96.087GB` reserved.
- Phase 2 D/E16 EP2 GBS256 overlap: `69730.27 tok/s/GPU`, `24.94%` proposal
  MFU, `+17.18%` throughput over baseline, CV `1.548%`, but failed memory gate
  at `95.074GB` reserved.
- Phase 3 D/E16 EP2 GBS256 overlap + distributed optimizer:
  `67944.63 tok/s/GPU`, `24.30%` proposal MFU, CV `0.803%`, but still failed
  memory gate at `90.717GB` reserved.
- Phase 3 D/E16 EP2 GBS256 overlap + distributed optimizer +
  precision-aware optimizer: `70255.40 tok/s/GPU`, `25.13%` proposal MFU,
  `+18.07%` throughput over Phase 0 baseline, CV `1.305%`, and passed memory
  gate at `79.369GB` reserved.
- Decision: D/E16 now has a promotable near-term candidate. The precision-aware
  optimizer row fixes the memory gate while preserving the overlap/GBS
  throughput gain. Use it for budget recomputation unless a later clean
  confirmation contradicts it.

### Phase 2C: C/E32 EP2

Run after D/E32 and D/E16 decisions.

Use the dedicated C/E32-only subset stage
`h100_k200_ad_phase2_c_e32_overlap` so C/E32 can be measured without passing
through D/E16 memory-gated rows.

Tests:

- alltoall overlap off/on
- GBS256 diagnostic
- MBS16 only if memory-safe

Gate:

- `18.5-20%` MFU.

Current C/E32 evidence from `outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621`:

- Phase 0 baseline: `80117.36 tok/s/GPU`, `16.96%` proposal MFU,
  `75.676GB` reserved.
- Phase 2 C/E32 GBS128 overlap: health pass but optimization fail,
  `46728.82 tok/s/GPU`, `9.89%` proposal MFU.
- Phase 2 C/E32 GBS256 overlap: health pass and optimization pass,
  `92614.02 tok/s/GPU`, `19.61%` proposal MFU, `+15.598%` throughput over
  baseline, `76.261GB` reserved.
- Decision: C/E32 GBS256 overlap is the current candidate for lock/profile and
  confirms that EP2 overlap plus larger GBS can transfer at C scale.

### Phase 2D: Nsys on Winners Only

Profile only:

1. clean baseline
2. best clean winner

Nsys success evidence:

- reduced exposed NCCL/alltoall time
- communication overlapped with compute
- no large CPU/API gaps
- expert GEMMs and fused MoE kernels are visible

Current C/E32 winner profile:

- Stage: `h100_k200_ad_phase2_c_e32_nsys_winner`.
- Row: C/E32 EP2 alltoall, MBS8, GBS256, EP overlap enabled.
- Slurm job `1896488` completed with exit `0:0` in `00:10:04`.
- Nsys status: `ok`.
- Profile artifact:
  `outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/h100_k200_ad_phase2_c_e32_nsys_winner/thesis_switch_moe/thesis_c/g2/phase2_c_e32_ep2_a2a_mbs8_gbs256_overlap_nsys/nsys/profile.nsys-rep`
- Phase summary:
  - communication: `37.85%`
  - torch elementwise: `18.81%`
  - TE GEMM: `17.80%`
  - dispatch/permute: `14.62%`
  - attention: `4.54%`
  - optimizer: `1.30%`
  - router: `0.27%`
- Top kernels:
  - `ncclDevKernel_SendRecv`: `37.6%`
  - `ncclDevKernel_AllGather_RING_LL`: `12.8%`
- Interpretation: C/E32 now passes the near-term MFU gate in clean
  non-profiled mode (`19.61%` proposal MFU), but the diagnostic profile still
  shows exposed communication and dispatch/permutation as the remaining wall.
  The next C/E32 improvements should focus on reducing collectives/dispatch
  overhead, not dense Transformer GEMM tuning.

## Phase 3: Memory Relief Staircase

Use only if a larger MBS is likely faster but OOMs or lacks production headroom.

Targets in order:

1. D/E32 MBS8
2. D/E16 MBS16
3. C/E32 MBS16

Staircase:

1. allocator hygiene:
   ```text
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
   ```
2. precision-aware optimizer if supported:
   ```text
   optimizer.use_precision_aware_optimizer=true
   optimizer.exp_avg_dtype=bf16
   optimizer.exp_avg_sq_dtype=bf16
   ```
3. FP8 with router FP32
4. selective recompute:
   ```text
   model.recompute_granularity=selective
   model.recompute_modules=['moe_act']
   ```
5. add `core_attn` only if needed

Do not use full-layer recompute unless every cheaper option fails and the throughput gain remains positive.

Gate:

- larger MBS improves tok/s/GPU by at least `5%`
- CV `<5%`
- memory headroom remains production-safe
- routing/drop metrics remain healthy

Reject:

- any row that only fits but does not improve clean throughput

## Phase 4: Secondary E4 / E16 EP1 Cleanup

Do only after D/E32, D/E16, and C/E32 are resolved.

Targets:

- D/E4 EP1
- C/E4 EP1
- A/B/C E16 EP1

Actions:

- Transfer local MoE settings from B/E32 when non-confounding.
- Test MBS-only changes at fixed GBS.
- Use CUDA graph/FP8 only if already beneficial in B/E32 and acceptable recipe-wide.

Gate:

- E4 near `31.5%` MFU.
- E16 EP1 stable near or above `26.5%` where memory allows.

## Phase 5: Lock Production Table

Purpose: materialize final A-D/E rows for Stage 1.

Rows:

- all 16 ladder/expert rows for K200 data path first

Gate:

- final clean non-profiled table exists
- proposal MFU and tokens/s/GPU recorded
- step CV `<5%`
- memory safe
- routing/drop healthy
- revised Stage 1 budget accepted

Budget acceptance:

- Green: raw Stage 1 `<=3.4k` H100h, overhead `<=4.2k`.
- Yellow: D/E32 `>=16%`, D/E16 `>=22%`, C/E32 `>=18.5%`, but total budget slightly above target. Accept if reservation owner agrees.
- Red: D/E32 `<16%` after transport and overlap are clean. Budget E32 separately or reduce production-risk assumptions.

## Phase 6: K Transfer Validation

Purpose: prove the locked systems settings transfer across `K={1,16,50,200}` without routing pathologies.

Minimal validation:

- one short clean run per K for the most fragile locked rows:
  - D/E32
  - D/E16
  - B/E32

Gate:

- no K-specific throughput collapse
- drop rate `<0.1%`
- no systematic language-level dropping
- expert load skew acceptable

Do not tune per K. If a K-specific issue appears, fix the recipe globally or mark the issue before production.

## Global Stop Rules

Stop optimizing and lock or revise budget when any condition holds:

1. Stage 1 budget target is met.
2. The near-term acceptable gates are met and the reservation owner accepts the revised budget.
3. Two consecutive safe ablations on the same row improve tok/s/GPU by `<3%`.
4. The only remaining gains require a scientific confounder.
5. Faster rows have unstable routing, drop issues, CV `>=5%`, memory too close to OOM, or NCCL fragility.

## Immediate Next Action

Do not launch a broad sweep.

Completed evidence so far:

- Phase -1 transport/topology passed.
- Phase 0 clean baselines are collected.
- B/E32 EP1 has a clean usable baseline at `21.00%` proposal MFU.
- C/E32 EP2 has a clean promoted candidate at `19.61%` proposal MFU and an
  Nsys profile showing communication/dispatch as the remaining bottleneck.
- D/E32 EP4 overlap did not pass (`15.00%` best, memory at the gate).
- D/E16 EP2 has a near-term promotable precision-aware candidate at `25.13%`
  proposal MFU and `79.369GB` reserved memory.
- D/E32 now has a near-term promotable candidate from Phase 3E:
  `phase3e_d_e32_ep4_a2a_mbs8_gbs128_precision_recompute_moe_act`, with
  `49362.41 tok/s/GPU`, `17.65%` proposal MFU, `61.849GB` reserved, and
  `4.336%` step-time CV.
- D/E32 FP8 current-scaling probe did not improve the row. EP4 FP8 completed
  but was slower than BF16 (`13.65%` vs `14.36%` proposal MFU), and both EP2
  FP8 rows timed out with `95GB+` reserved memory.
- The faster D/E32 Phase 3E precision-only row reached `19.14%` proposal MFU,
  but is not promoted from this run because `5.496%` step-time CV violates the
  `<5%` health gate.

Current next action:

- Do not submit more broad stages blindly.
- Do not rerun the same D/E32 shapes immediately. The near-term D/E32 target is
  met; further D/E32 work is stretch optimization only.
- Do not retry FP8 current scaling for D/E32 in the same shape. It is now a
  negative systems ablation, not a production candidate.
- The remaining high-leverage stretch options are a corrected DeepEP/NVSHMEM
  stack or a clean confirmation of the faster precision-only row if node jitter
  is suspected.
- For current compute planning, use the health-gated D/E32 recompute row and
  move attention to completing/validating the missing lower-risk lock rows.

## Prepared Matrix Stages

Implemented short H100 stages in
`configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml`:

| Goal-loop phase | Stage name | Rows |
| --- | --- | ---: |
| Phase -1 transport/topology | `h100_k200_ad_phase_minus1_transport_topology` | 3 |
| Phase 0 clean baselines | `h100_k200_ad_phase0_clean_baselines` | 5 |
| Phase 1 B/E32 local BF16 | `h100_k200_ad_phase1_b_e32_local_bf16` | 3 |
| Phase 2 EP overlap | `h100_k200_ad_phase2_ep_overlap` | 6 |
| Phase 2 C/E32 EP overlap subset | `h100_k200_ad_phase2_c_e32_overlap` | 2 |
| Phase 2D C/E32 winner Nsys | `h100_k200_ad_phase2_c_e32_nsys_winner` | 1 |
| Phase 2 D/E16 EP overlap subset | `h100_k200_ad_phase2_d_e16_overlap` | 2 |
| Phase 2D D/E32 baseline Nsys | `h100_k200_ad_phase2_d_e32_nsys_baseline` | 1 |
| Phase 3 D/E16 memory relief | `h100_k200_ad_phase3_d_e16_memory_relief` | 2 |
| Phase 3 D/E32 communication layout | `h100_k200_ad_phase3_d_e32_comm_layout` | 3 |
| Phase 3 D/E32 EP2 memory relief | `h100_k200_ad_phase3_d_e32_ep2_memory_relief` | 2 |
| Phase 3D D/E32 FP8 memory probe | `h100_k200_ad_phase3_d_e32_fp8_memory_probe` | 3 |
| Phase 3E D/E32 EP4 MBS8 precision probe | `h100_k200_ad_phase3e_d_e32_ep4_mbs8_precision_probe` | 2 |
| Phase 4 missing lock rows | `h100_k200_ad_phase4_missing_lock_rows` | 11 |
| Phase 4B missing lock refinement | `h100_k200_ad_phase4b_missing_lock_refine` | 10 |
| Phase 4C dense/E4 cleanup | `h100_k200_ad_phase4c_dense_e4_cleanup` | 11 |

Manual commands and gates are in `tmp/h100_moe_goal_loop_phase01_runbook_20260621.md`.

## Post-Run Analysis Tools

Use these tools after manually submitted jobs have been collected:

- `multilingual_megatron.experiments.throughput.check_h100_moe_phase01`
  validates Phase -1 transport, Phase 0 baseline gates, Phase 1 B/E32 local
  decisions, and Phase 2 overlap decisions against the matching Phase 0
  baseline.
- `multilingual_megatron.experiments.throughput.recompute_h100_scaling_budget`
  recomputes Stage 1 GPU-hours from measured `tok/s/GPU` and keeps EP2/EP4
  logical GPU-hours separate from wall-hours.
  Latest refresh after Phase 3E reports `3396.364` logical H100
  GPU-hours under
  `outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/budget/`.
  Diagnostic Nsys rows, rows above the memory gate, and rows with
  `step_time_cv_pct >= 5` are excluded from measured winner selection by
  default.
- `multilingual_megatron.experiments.thesis.select_thesis_h100_local_configs`
  materializes the candidate production lock table. Its default planning gates
  are Dense/E1 `40.0%`, E4 `31.5%`, E16 `26.5%`, and E32 `18.5%` proposal MFU.
  Use `--mfu-gate-profile near-term --allow-incomplete` only for intermediate
  goal-loop decisions before final lock.

## Latest State After Phase 4B

Phase 4 and Phase 4B were run as bounded real H100 jobs and collected under:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621
```

Stage integrity:

- `h100_k200_ad_phase4_missing_lock_rows` dry-runs and collects exactly `11`
  rows.
- `h100_k200_ad_phase4b_missing_lock_refine` dry-runs and collects exactly `10`
  rows.
- The YAML tail was repaired after a bad Phase4B insertion had temporarily
  nested Phase4 and Phase3 FP8 variants under the wrong stage.

Phase 4B real-job outcome:

- Jobs `1896976-1896985` all reached terminal state.
- Completed: A/E1 MBS64, A/E1 MBS80, A/E32 MBS64, B/E1 MBS64, C/E4 MBS32,
  D/E4 MBS16 confirm.
- Failed as expected at memory edge: A/E4 MBS96 OOM, A/E16 MBS96 OOM, B/E4
  MBS64 OOM.
- D/E4 MBS24 failed during MoE metric all-reduce with `Failed to CUDA calloc
  async 608 bytes`; treat this as memory-edge CUDA/NCCL fallout, not a
  promotable communication result.

Useful new evidence:

| Row | Tok/s/GPU | Proposal MFU | Max reserved | Step CV | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| A/E1 MBS64 | 673545.73 | 37.90% | 59.844GB | 0.062% | health pass, below dense gate |
| A/E32 MBS64 | 431051.55 | 24.26% | 71.762GB | 1.661% | locked |
| B/E1 MBS64 | 340889.47 | 39.34% | 92.161GB | 0.131% | memory reject |
| C/E4 MBS32 | 144539.46 | 30.60% | 84.207GB | 0.561% | slightly below MFU gate and memory gate |
| D/E4 MBS16 confirm | 87119.97 | 31.16% | 78.127GB | 0.470% | health pass, just below E4 gate |

Latest near-term lock selector:

```text
locked=9/16
missing=thesis_a_e1,thesis_a_e4,thesis_a_e16,thesis_b_e1,thesis_b_e4,thesis_c_e4,thesis_d_e4
```

Locked rows:

```text
A/E32, B/E16, B/E32, C/E1, C/E16, C/E32, D/E1, D/E16, D/E32
```

Latest measured budget:

```text
3416.024 logical H100 GPU-hours
```

This budget uses measured health-passing winners for all 16 logical A-D/E rows.
The stricter selector still keeps seven rows unlocked because they miss planning
MFU gates by small margins or exceed memory gates. The next controlled work
should be narrow: fix lower-risk dense/E4 near misses, not rerun D/E32 broadly.

## Latest State After Phase 4C

Phase4C was run as bounded real H100 jobs under:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621
```

Execution:

- Submitted jobs `1896986-1896996`, all single-GPU H100 jobs capped at
  `00:20:00`.
- All eleven jobs completed with exit `0:0`; no Phase4C jobs remain in
  `squeue`.
- Collection and checker artifacts are under:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase4c_dense_e4_cleanup_check.md
```

Useful new evidence:

| Row | Tok/s/GPU | Proposal MFU | Max reserved | Step CV | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| A/E1 MBS64 GBS256 | 676369.73 | 38.06% | 59.844GB | 0.113% | health pass, below dense gate |
| A/E4 MBS80 GBS160 | 515422.73 | 29.00% | 81.290GB | 0.661% | health pass, below E4 gate |
| A/E16 MBS64 GBS256 | 486442.75 | 27.37% | 68.046GB | 0.985% | locked |
| B/E1 MBS32 GBS256 | 343480.08 | 39.64% | 47.089GB | 0.216% | health pass, below dense gate |
| B/E4 MBS48 GBS192 | 255816.80 | 29.52% | 79.650GB | 0.511% | health pass, below E4 gate |
| C/E4 MBS28 GBS168 | 143896.61 | 30.47% | 74.763GB | 0.546% | health pass, below E4 gate |
| D/E4 MBS18 GBS144 | 85292.61 | 30.50% | 84.907GB | 0.537% | memory reject |

Updated selector:

```text
locked=10/16
missing=thesis_a_e1,thesis_a_e4,thesis_b_e1,thesis_b_e4,thesis_c_e4,thesis_d_e4
```

Locked rows:

```text
A/E16, A/E32, B/E16, B/E32, C/E1, C/E16, C/E32, D/E1, D/E16, D/E32
```

Updated measured budget:

```text
3402.992 logical H100 GPU-hours
```

Decision:

- The measured compute budget is now effectively at the `3.4k` raw target.
- Phase4C locked A/E16 and improved the measured winners for A/E1, A/E4, B/E1,
  B/E4, and C/E4, but the strict selector still keeps dense A/B and E4 A/B/C/D
  unlocked because they miss the planning MFU gates.
- Stop this loop before launching additional rows. The next step should be a
  human decision: accept the measured budget with E4 near-gate rows, or prepare
  one explicitly bounded E4-only systems ablation.
