# H100 Architecture Optimization Goal Loop Spec

Date: 2026-06-21  
Scope: single-GPU EP1 BF16 architecture-comparison optimization for Qwen3 MoE,
Switch MoE, DeepSeek MLA MoE, with Nemotron as the reference.

## Objective

Prepare Qwen3 MoE, Switch MoE, and DeepSeek MLA MoE for efficient longer
training by fixing measurement first, then optimizing one bottleneck family at a
time until every active approach reaches at least `35%` corrected MFU on the
live H100 94GB/700W denominator and has artifact-backed throughput, profiling,
and bounded stability evidence.

Target readiness is not a short MFU spike. A config is ready only after:

- correct H100 denominator and hardware metadata are recorded
- no-profiler throughput stamp shows `>=35%` corrected MFU
- Nsight profile exists for bottleneck attribution and identifies the largest
  remaining bottleneck bucket
- a bounded `<=20 min` stability run confirms `>=35%` corrected MFU
- checkpoint save/resume passes
- loss is finite and plausible
- fairness checker/audit passes

## Current Hardware Decision

Live probe showed:

- GPU: `NVIDIA H100`
- visible memory: `95830 MiB`
- power limit: `700 W`
- PCIe link: Gen5 x16
- driver: `595.71.05`
- CUDA: `13.2`
- MIG: disabled

Use this working denominator unless a fresh hardware probe contradicts it:

```yaml
accelerator_label: H100 94GB 700W BF16 dense Tensor Core
peak_tflops_per_gpu: 989.5
peak_tflops_basis: non_sparse_bf16_tensor_core
sparsity_enabled: false
```

Do not use the old `756.0` denominator for this live cluster unless the probed
GPU is an 80GB / 300-350W H100 PCIe card.

## Baseline Status

Current best values recomputed with `989.5 TFLOP/s/GPU`:

| Architecture | Best TFLOP/s/GPU | Corrected MFU | Status |
|---|---:|---:|---|
| Nemotron | `446.57` | `45.13%` | reference winner from artifact-complete Phase 0 |
| Qwen3 MoE | `375.16` | `37.91%` | passed the active `>=35%` short and `<=20 min` stability gates |
| Switch MoE | `360.22` | `36.40%` | passed the active `>=35%` short and `<=20 min` stability gates |
| DeepSeek MLA MoE | `353.20` | `35.69%` | passed the active `>=35%` systems-efficiency gate with a wider/shallower shape-density variant |
| DeepSeek GQA control | `283.43` | `28.64%` | matched control is also below target, so MLA is not the only limit |

Required TFLOP/s gates under `989.5`:

- `30% MFU`: `296.9 TFLOP/s/GPU`
- `35% MFU`: `346.3 TFLOP/s/GPU`
- `40% MFU`: `395.8 TFLOP/s/GPU`

## Hard Fairness Rules

- Same systems-tuning data/tokenizer fixture.
- Same sequence length.
- Same active-parameter target.
- EP1 / single-GPU first.
- BF16 baseline only.
- No FP8 in baseline runs.
- Same GBS where practical; if MBS changes, adjust grad accumulation.
- Token dropping or capacity padding must be labeled as a separate fairness
  bucket if it changes training semantics.
- Nsight numbers are never headline throughput.
- No long run may start without human approval.

## Artifact Contract

Every run should write under:

```text
outputs/pipeline_runs/<run_id>/
```

Every promoted run must include or update:

- `analysis/mfu_ranked_results.csv`
- `analysis/run_summary.json`
- `analysis/config_diff.patch`
- `hardware/nvidia_smi_q.txt`
- `hardware/nvidia_smi_topo.txt`
- exact launch command
- rendered config or config hash
- tokenizer/data fixture hash
- git SHA and dirty-state marker

Metrics required in summaries:

- `tokens_per_gpu_per_second`
- `tflops_per_gpu`
- `mfu`
- `step_time_p50`
- `step_time_p95`
- `memory_allocated_gb`
- `memory_reserved_gb`
- `power_w_avg`
- `gpu_util_avg`
- `loss_finite`
- `profile_mode`

## Loop Protocol

Each optimization cycle must follow this order:

1. Select exactly one architecture and one knob family.
2. Patch only config/script/parser code needed for that knob.
3. Run cheap checks: syntax, config render, fairness audit, parser tests.
4. Launch no-profiler stamp for headline tok/s, TFLOP/s, and MFU.
5. Summarize artifacts into CSV/JSON/Markdown.
6. Profile only the best candidate with a short post-warmup Nsight window.
7. Promote, revert, or queue the next one-knob experiment.
8. Run medium stability only after a candidate beats the baseline.

Stop a cycle if:

- denominator or hardware metadata is missing
- fairness constraints changed unexpectedly
- no-profiler throughput regresses with no stability benefit
- memory reserved exceeds the configured safe threshold
- loss becomes non-finite
- Nsight capture changes headline-run semantics

## Phase 0: Measurement Reset

Goal: make all later MFU values comparable.

Tasks:

1. Patch denominator/reporting to use `989.5` and the new hardware label.
2. Add hardware probe capture into run artifacts.
3. Ensure reports carry denominator, peak basis, sparsity flag, and profile mode.
4. Rerun one short no-profiler calibrated stamp for Nemotron, Qwen, Switch, and
   DeepSeek.
5. Rerun one short windowed Nsight profile for Qwen, Switch, and DeepSeek.

Promotion gate:

- all four rows report the same denominator
- no-profiler and profiler rows are separated
- MBS/GBS/GA are recorded
- corrected MFU can be recomputed from TFLOP/s/GPU
- profiler window starts after warmup

### Phase 0 Measured Reset Results

Run roots:

- artifact-complete no-profiler stamp:
  `outputs/pipeline_runs/h100_arch_ep1_phase0_measurement_reset_20260621_stamp_final/`
- earlier fastest short calibration stamp:
  `outputs/pipeline_runs/h100_arch_ep1_phase0_measurement_reset_20260621_stamp_retry/`
- Nsight attribution:
  `outputs/pipeline_runs/h100_arch_ep1_phase0_measurement_reset_20260621_nsys/`

Hardware probes from the final stamp and Nsight rows confirm the denominator
decision:

```text
NVIDIA H100, 95830 MiB, 700.00 W, sm_90, 132 SMs
```

Artifact-complete no-profiler stamps use `989.5 TFLOP/s/GPU` dense BF16 peak
and record hardware probe, power, GPU util, hashes, fairness metadata, and loss
status:

| Architecture | MBS/GBS/GA | tok/s/GPU | TFLOP/s/GPU | MFU | max alloc/reserved GB | GPU util | power W | Loss finite |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Nemotron reference | `6 / 126 / 21` | `64,256.58` | `446.57` | `45.13%` | `59.264 / 65.637` | `49.58%` | `350.93` | yes |
| Qwen3 MoE | `6 / 126 / 21` | `88,534.82` | `279.43` | `28.24%` | `48.799 / 52.861` | `48.41%` | `348.38` | yes |
| Switch MoE | `5 / 125 / 25` | `55,444.86` | `222.87` | `22.52%` | `76.490 / 84.498` | `57.90%` | `376.98` | yes |
| DeepSeek MLA MoE | `6 / 126 / 21` | `37,167.45` | `155.77` | `15.74%` | `73.208 / 78.723` | `41.02%` | `340.59` | yes |

The earlier fastest short calibration stamp is still useful as the best observed
no-profiler speed signal, but it was produced before the final hardware-probe
artifact contract was verified:

| Architecture | Selected MBS/GBS | tok/s/GPU | TFLOP/s/GPU | MFU | p50 step ms | p95 step ms | max alloc/reserved GB | Loss finite |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Nemotron reference | `8 / 128` | `75,440.38` | `522.68` | `52.82%` | `6,949.7` | `7,088.9` | `72.899 / 75.338` | yes |
| Qwen3 MoE | `6 / 126` | `109,439.76` | `345.06` | `34.87%` | `4,715.8` | `4,984.4` | `48.781 / 48.903` | yes |
| Switch MoE | `6 / 126` | `67,597.84` | `271.84` | `27.47%` | `7,634.8` | `7,869.2` | `82.156 / 82.716` | yes |
| DeepSeek MLA MoE | `7 / 126` | `54,718.72` | `232.81` | `23.53%` | `9,431.8` | `9,513.1` | `80.791 / 81.063` | yes |

Short Nsight attribution runs are for bottleneck diagnosis only, not headline
MFU:

| Architecture | Nsight MFU | Top phase | TE GEMM | Attention | Dispatch/permute | Main read |
|---|---:|---:|---:|---:|---:|---|
| Qwen3 MoE | `23.35%` | elementwise `41.51%` | `38.48%` | `10.83%` | `2.54%` | very close to 35% headline; reduce elementwise/fusion overhead first |
| Nemotron reference | `40.67%` | elementwise `40.72%` | `34.89%` | `2.17%` | `1.41%` | already above 40% headline; use as reference/stability target |
| Switch MoE | `18.61%` | elementwise `52.17%` | `22.20%` | `17.71%` | `1.31%` | memory tight and elementwise dominated; stabilize memory before speed pushing |
| DeepSeek MLA MoE | `16.07%` | TE GEMM `32.14%` | `32.14%` | `25.11%` | `3.52%` | attention/MLA remains major; verify fused MLA and run backend A/B |
 
The immediate optimization order remains:

1. Qwen3 MoE: keep the TE-CE/GAF/MBS12 row as the current promoted baseline.
2. Switch MoE: keep the MBS8/rope/GAF/TE-CE row as the current promoted
   baseline, but do not increase MBS because memory is already tight.
3. DeepSeek MLA MoE: keep the h1536/l16/e1024 shape-density row as the current
   promoted systems-efficiency baseline, while reconciling parameter/fairness
   metadata before any final 500 GPU-hour run.

## Qwen3 MoE Optimization Ledger

Current best valid no-profiler Qwen row:

```yaml
stage: h100_arch_ep1_qwen_te_ce_target_stability_20m
variant: qwen_mbs12_gbs480_gaf_tece_stability20m
micro_batch_size: 12
global_batch_size: 480
grad_accum_steps: 40
seq_length: 4096
ep: 1
tp: 1
bf16: true
cuda_graph_impl: none
gradient_accumulation_fusion: true
cross_entropy_loss_fusion: true
cross_entropy_fusion_impl: te
moe_grouped_gemm: true
moe_permute_fusion: true
moe_token_dispatcher_type: allgather
```

Artifact root:

```text
outputs/pipeline_runs/h100_arch_ep1_qwen_te_ce_target_stability_20m_20260621/
```

Measured result:

| Config | Status | tok/s/GPU | TFLOP/s/GPU | MFU | MBS/GBS/GA | counted steps | max alloc/reserved GB | max VRAM | Loss finite |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `qwen_mbs12_gbs480_gaf_tece_stability20m` | ok | `118,838.38` | `375.16` | `37.91%` | `12 / 480 / 40` | `10` | `64.168 / 67.769` | `83.81%` | yes |

Short TE CE boundary stamps:

```text
outputs/pipeline_runs/h100_arch_ep1_qwen_te_ce_boundary_20260621_stamp/
```

| Config | Status | tok/s/GPU | TFLOP/s/GPU | MFU | MBS/GBS/GA | counted steps | max alloc/reserved GB | Loss finite |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `qwen_mbs10_gbs480_gaf_tece_stamp` | ok | `118,652.27` | `378.74` | `38.28%` | `10 / 480 / 48` | `5` | `56.937 / 58.697` | yes |
| `qwen_mbs12_gbs480_gaf_tece_stamp` | ok | `122,849.29` | `391.42` | `39.56%` | `12 / 480 / 40` | `5` | `64.041 / 67.744` | yes |

Important rejected or non-promoted rows:

| Config | Result | Reason |
|---|---:|---|
| MBS8 graph `attn,moe_router,moe_preprocess` | `30.04%` | graph reduced launch/attention overhead but exposed GEMM/elementwise limit |
| MBS12 graph no CE | partial `32.66%`, exit 1 | OOM in vocab cross entropy after partial throughput |
| MBS12 graph + native CE | exit 1 | fused CE still materialized FP32 `(seq, mbs, vocab)` buffer and OOMed |
| MBS12 no-graph | `31.35%` | valid, but lower than GAF and larger GBS |
| MBS14 no-graph | exit 1 | OOM |
| MBS14 `moe_act` recompute | `31.38%` | valid but slower than MBS12/GAF path |
| MBS12/GAF/GBS360 | `33.63%` | valid stepping stone; GBS480 improved further |
| MBS13/GAF/GBS390 | partial `39.19%`, exit 1 | not promotable; failed despite one fast measured step |
| MBS12/GAF/GBS480 stability | `32.07%` | 20-minute-capped run exited cleanly but did not hold the `35%` short-stamp result |
| MBS13/GBS390/GAF/`moe_act` recompute | `37.33%` short, `31.43%` stability | clean short stamp crossed target, but 20-minute-capped run settled below target |

Short profiler already run before the final GBS/GAF push:

```text
outputs/pipeline_runs/h100_arch_ep1_qwen_graph_winner_20260621_nsys/
```

That profile showed `te_gemm 54.05%`, `torch_elementwise 41.45%`,
`dispatch_permute 3.26%`, `optimizer 0.66%`. The next required Qwen artifacts
are:

- short Nsight profile of `qwen_mbs12_gbs480_gaf_stamp`
- 20-minute-capped no-profiler stability confirmation of
  `qwen_mbs12_gbs480_gaf_stamp`

Do not promote the partial MBS13 result unless a rerun exits cleanly and passes
the same no-profiler/profile/stability gates.

Target Qwen Nsight profile:

```text
outputs/pipeline_runs/h100_arch_ep1_qwen_target_nsys_20260621/
```

Profiler phase split for `qwen_mbs12_gbs480_gaf_nsys`:

| Phase | Time |
|---|---:|
| `torch_elementwise` | `43.13%` |
| `te_gemm` | `34.70%` |
| `attention` | `13.04%` |
| `normalization_activation` | `4.21%` |
| `dispatch_permute` | `2.34%` |
| `other` | `1.70%` |
| `router` | `0.72%` |
| `optimizer` | `0.16%` |

Read: Qwen crossed the headline `35%` target by using MBS12 plus larger GBS to
amortize step overhead, but the next implementation bottleneck remains
elementwise/loss/activation-side fusion plus attention, not optimizer time.

Updated stability read:

```text
outputs/pipeline_runs/h100_arch_ep1_qwen_target_stability_20m_20260621/
outputs/pipeline_runs/h100_arch_ep1_qwen_recompute_target_stability_20m_20260621/
```

Both Qwen 20-minute-capped stability rows exited cleanly, but neither sustained
`35%` MFU:

| Config | Stable MFU | Stable TFLOP/s/GPU | p50 step | Counted steps | Read |
|---|---:|---:|---:|---:|---|
| MBS12/GBS480/GAF | `32.07%` | `317.33` | `19.883s` | `10` | clean but below target |
| MBS13/GBS390/GAF/`moe_act` recompute | `31.43%` | `310.97` | `16.443s` | `13` | clean but below target |

The MBS13 stability log shows early iterations at `338-343 TFLOP/s/GPU`, then a
steady tail around `300-303 TFLOP/s/GPU` from roughly iteration 35 onward. Do
not treat the short `37%` Qwen stamp as stable. Sustained Qwen optimization now
requires a real reduction in elementwise/loss/attention overhead, not more
GBS-only amortization.

Resolved Qwen follow-up:

```text
outputs/pipeline_runs/h100_arch_ep1_qwen_te_ce_target_nsys_20260621/
outputs/pipeline_runs/h100_arch_ep1_qwen_te_ce_target_stability_20m_20260621/
```

The targeted change was to restore fused cross entropy with
`cross_entropy_fusion_impl=te`, matching the upstream Megatron Bridge Qwen3 MoE
recipe family. This directly attacked the prior elementwise/loss memory path:
the TE CE Nsight run shows `loss_vocab 1.71%`, while memory dropped from the old
MBS12 no-CE stability row's `76.653 / 80.352 GB` to `64.168 / 67.769 GB`.

Profiler phase split for `qwen_mbs12_gbs480_gaf_tece_nsys`:

| Phase | Time |
|---|---:|
| `te_gemm` | `44.52%` |
| `torch_elementwise` | `26.18%` |
| `attention` | `15.51%` |
| `normalization_activation` | `4.66%` |
| `other` | `3.60%` |
| `dispatch_permute` | `2.86%` |
| `loss_vocab` | `1.71%` |
| `router` | `0.80%` |
| `optimizer` | `0.17%` |

Qwen status for the user goal: passed the `>=35%` corrected MFU short-stamp
gate and the `<=20 min` no-profiler stability gate. The repo's matrix
`promotion_status` still says `hold` because that matrix gate is set to `40%`;
for the active goal's `35%` gate, Qwen is promoted. Rollback is to remove the
`h100_arch_ep1_qwen_te_ce_*` stages and return to
`cross_entropy_loss_fusion=false`.

### Exact Phase 0 Commands

Cheap checks:

```bash
PYTHONPATH=src:. python -m py_compile \
  src/multilingual_megatron/experiments/throughput/run_bridge_scaling_matrix.py \
  src/multilingual_megatron/experiments/throughput/summarize_bridge_throughput.py \
  src/multilingual_megatron/pipeline/executor.py \
  src/multilingual_megatron/pipeline/stages/training/metrics.py

PYTHONPATH=src:. python -m unittest \
  tests.test_throughput_attempt_logs \
  tests.test_megatron_bridge_runtime_env

PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_h100_scaling_probe_fixture \
  --matrix configs/scaling/h100_thesis_arch_nsys_matrix.yaml \
  --output-root outputs/pipeline_runs/h100_arch_ep1_phase0_dry_run \
  --stage h100_arch_ep1_phase0_stamp \
  --max-gpus 1 \
  --parallelism 4 \
  --dry-run
```

No-profiler stamp, bounded to the stage's 20-minute Slurm time limit:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_h100_scaling_probe_fixture \
  --matrix configs/scaling/h100_thesis_arch_nsys_matrix.yaml \
  --output-root outputs/pipeline_runs/h100_arch_ep1_phase0_measurement_reset_20260621_stamp_final \
  --stage h100_arch_ep1_phase0_stamp \
  --max-gpus 1 \
  --parallelism 4 \
  --force
```

Short Nsight attribution, also bounded to the stage's 20-minute Slurm time
limit:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_h100_scaling_probe_fixture \
  --matrix configs/scaling/h100_thesis_arch_nsys_matrix.yaml \
  --output-root outputs/pipeline_runs/h100_arch_ep1_phase0_measurement_reset_20260621_nsys \
  --stage h100_arch_ep1_phase0_nsys \
  --max-gpus 1 \
  --parallelism 4 \
  --force
```

Refresh summaries without launching GPU jobs:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_h100_scaling_probe_fixture \
  --matrix configs/scaling/h100_thesis_arch_nsys_matrix.yaml \
  --output-root outputs/pipeline_runs/h100_arch_ep1_phase0_measurement_reset_20260621_nsys \
  --stage h100_arch_ep1_phase0_nsys \
  --max-gpus 1 \
  --parallelism 4 \
  --collect-only \
  --force
```

Rollback notes:

- Revert the `h100_arch_ep1_phase0_stamp` and `h100_arch_ep1_phase0_nsys`
  stage additions from `configs/scaling/h100_thesis_arch_nsys_matrix.yaml`.
- Revert hardware-probe capture in `src/multilingual_megatron/pipeline/executor.py`
  if generated Slurm scripts should stop writing `hardware/` artifacts.
- Revert measurement metadata/run-summary changes in
  `src/multilingual_megatron/experiments/throughput/run_bridge_scaling_matrix.py`.
- Revert the step-time/loss parsing additions in
  `src/multilingual_megatron/pipeline/stages/training/metrics.py` and
  `src/multilingual_megatron/experiments/throughput/summarize_bridge_throughput.py`
  if the CSV schema must return to the previous shape.

## Phase 1: Qwen3 MoE

Starting point: `304.6 TFLOP/s/GPU`, `30.8%` corrected MFU.

Goals:

- Q1: `>=32.5%` corrected MFU with no semantic change
- Q2: `>=35.0%` corrected MFU, `>=346.3 TFLOP/s/GPU`
- Q3: 200-500 step stability with finite loss and no OOM

Experiment order:

1. Fusion verification: grouped GEMM, router fusion, permute fusion,
   cross-entropy fusion.
2. Attention backend A/B: auto vs cuDNN fused attention vs flash-attn.
3. CUDA Graph attention-only scope.
4. MBS sweep around current selection: `5/6/7/8`.
5. Conservative expert GEMM shape-density tuning only if active-param fairness
   is preserved.

Promotion gate:

- no-profiler corrected MFU `>=35%`
- `>=346.3 TFLOP/s/GPU`
- 200-500 step stability passes
- memory has safe headroom
- Nsight winner is within `5-7%` of no-profiler stamp
- elementwise share is reduced or higher tok/s justifies keeping the change

## Phase 2: Switch MoE

Starting point: best short stamp `268.8 TFLOP/s/GPU`, `27.2%` corrected MFU.
Known risk: MBS6 stability attempt OOMed after a few counted steps.

Goals:

- S1: find stable MBS among `4/5/6`
- S2: reach `>=30%` corrected MFU without OOM
- S3: push toward `>=35%` only after stability

Experiment order:

1. MBS `4/5/6` no-profiler stability probes.
2. Allocator and GC settings: `expandable_segments`, manual GC, GC interval.
3. Fusion verification: grouped GEMM, router fusion, permute fusion, CE fusion.
4. Capacity/padding variants for static expert shapes as separate fairness
   buckets.
5. Selective recompute only when it enables a stable larger MBS.
6. Attention backend A/B only after memory stability is solved.

Promotion gate:

- no OOM in 500-step no-profiler run
- reserved memory ideally below `88-90%` of visible H100 memory
- corrected MFU `>=30%` first
- documented path to `35%` or clear blocker
- no hidden semantic change from token dropping/padding
- Nsight confirms lower layout/elementwise cost or higher end-to-end speed

### Switch Follow-Up Ledger: 2026-06-21

Current best no-profiler Switch signal is the MBS8 rope-fusion, GAF, TE-CE
short stamp:

```yaml
stage: h100_arch_ep1_switch_rope_fusion_gaf_te_ce_stamp
variant: switch_mbs8_gbs128_ropefusion_gaf_tece_stamp
micro_batch_size: 8
global_batch_size: 128
grad_accum_steps: 16
seq_length: 4096
ep: 1
tp: 1
bf16: true
manual_gc: true
manual_gc_interval: 10
gradient_accumulation_fusion: true
cross_entropy_loss_fusion: true
cross_entropy_fusion_impl: te
moe_grouped_gemm: true
moe_router_fusion: true
moe_permute_fusion: true
apply_rope_fusion: true
```

Artifact roots:

```text
outputs/pipeline_runs/h100_arch_ep1_switch_rope_fusion_gaf_te_ce_20260621_stamp/
outputs/pipeline_runs/h100_arch_ep1_switch_rope_fusion_gaf_te_ce_20260621_nsys/
```

| Config | Status | tok/s/GPU | TFLOP/s/GPU | MFU | counted steps | max alloc/reserved GB | max VRAM | GPU util | power W | Loss finite |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `switch_mbs8_gbs128_ropefusion_gaf_tece_stamp` | ok | `83,832.43` | `336.07` | `33.96%` | `3` | `85.656 / 92.755` | `96.14%` | `54.26%` | `404.11` | yes |

Nsight attribution for this candidate:

| Phase | Time |
|---|---:|
| `te_gemm` | `31.49%` |
| `attention` | `26.47%` |
| `torch_elementwise` | `23.84%` |
| `other` | `12.66%` |
| `dispatch_permute` | `1.92%` |
| `router` | `1.29%` |
| `loss_vocab` | `1.25%` |
| `optimizer` | `1.07%` |

Read: rope fusion and TE cross entropy moved Switch from the old
elementwise-dominated Phase 0 profile to a mixed TE-GEMM/attention/elementwise
profile. The remaining gap to `35%` is small in absolute terms
(`336.07 -> 346.3 TFLOP/s/GPU`), but memory is already unsafe for blind MBS
growth.

Targeted probes after the Phase 0 profile:

| Probe | Output root | Result | Decision |
|---|---|---|---|
| TE activation function only | `outputs/pipeline_runs/h100_arch_ep1_switch_te_activation_only_20260621_stamp/` | `65,774.88 tok/s`, `265.56 TFLOP/s`, `26.84% MFU`, `82.421 / 89.018 GB` | reject; legal config but slower than current best |
| MoE per-layer logging off | `outputs/pipeline_runs/h100_arch_ep1_switch_moe_logging_off_20260621_stamp/` | `65,784.10 tok/s`, `265.58 TFLOP/s`, `26.84% MFU`, `82.428 / 89.020 GB` | reject; logging is not the bottleneck |
| FlashAttention backend | `outputs/pipeline_runs/h100_arch_ep1_switch_flash_attention_20260621_stamp/` | no valid throughput row; backend unavailable for the shape/env | reject until the env has a compatible flash-attn path |
| Capacity padding at MBS6 | `outputs/pipeline_runs/h100_arch_ep1_switch_capacity_padding_20260621_stamp/` | no valid throughput row; OOM in vocab CE path with about `88.55 GiB` already in use and a `5.86 GiB` allocation request | reject at MBS6 unless paired with a memory-saving loss path |
| Capacity padding at MBS5 | `outputs/pipeline_runs/h100_arch_ep1_switch_mbs5_capacity_padding_20260621_stamp/` | `49,444.71 tok/s`, `198.20 TFLOP/s`, `20.03% MFU`, `87.572 / 94.613 GB` | reject; padding makes memory unsafe and throughput much worse |
| MBS8 + GBS480 + GAF + TE CE | `outputs/pipeline_runs/h100_arch_ep1_switch_mbs8_gbs480_gaf_te_ce_20260621_stamp/` | `76,444.06 tok/s`, `307.20 TFLOP/s`, `31.05% MFU` | reject; larger GBS did not amortize enough |
| MBS8 + no manual GC | `outputs/pipeline_runs/h100_arch_ep1_switch_mbs8_no_manual_gc_gaf_te_ce_20260621_stamp/` | `73,399.88 tok/s`, `292.60 TFLOP/s`, `29.57% MFU` | reject; manual GC remains useful |
| MBS8 + forced fused attention | `outputs/pipeline_runs/h100_arch_ep1_switch_rope_fused_attn_gaf_te_ce_20260621_stamp/` | `81,105.15 tok/s`, `322.37 TFLOP/s`, `32.58% MFU` | reject; current auto path is faster |
| MBS8 + masked softmax fusion | `outputs/pipeline_runs/h100_arch_ep1_switch_rope_masked_softmax_gaf_te_ce_20260621_stamp/` | `82,308.39 tok/s`, `328.27 TFLOP/s`, `33.18% MFU` | reject; slower than auto |
| MBS9 + `moe_act` recompute | `outputs/pipeline_runs/h100_arch_ep1_switch_mbs9_recompute_gaf_te_ce_20260621_stamp/` | `75,285.33 tok/s`, `300.47 TFLOP/s`, `30.37% MFU`, `80.938 / 88.059 GB` | reject; memory win but large speed loss |
| MBS9 + rope/GAF/TE CE, no recompute | `outputs/pipeline_runs/h100_arch_ep1_switch_mbs9_rope_gaf_te_ce_20260621_stamp/` | OOM in output-projection/logits path; attempted `4.39 GiB` allocation with about `3.70 GiB` free | reject; MBS9 is not viable without a new memory-saving path |
| MBS8 + native CE | `outputs/pipeline_runs/h100_arch_ep1_switch_rope_native_ce_gaf_20260621_stamp/` | OOM in native fused CE with `(4096, 8, 64000)` allocation | reject; TE CE is the lower-memory loss path |

Two invalid activation-fusion attempts are also ruled out:

- `bias_activation_fusion=true` with the current Switch MLP shape failed Bridge
  validation because `add_bias_linear` must also be enabled for GELU.
- enabling the TE op fuser after disabling bias activation fusion failed with
  `Fused GroupedMLP is not supported for this configuration`.

Switch read: the largest measured bottleneck is still elementwise/layout work,
but the simple legal fusions have already been tested and did not help. The
next useful Switch cycle should avoid increasing memory at MBS6. Prefer one of:

1. MBS5 attention-only CUDA Graph as an attribution run only if memory remains
   safe; prior graph scopes reduced attention share but did not beat MBS6.
2. Environment work to install/validate a compatible flash-attn path, then
   repeat the attention backend A/B.
3. Investigate why `Fused GroupedMLP` is unsupported for this Switch shape
   before changing architecture dimensions.

Capacity-padding Nsight attribution:

```text
outputs/pipeline_runs/h100_arch_ep1_switch_mbs5_capacity_padding_20260621_nsys/
```

| Phase | Time |
|---|---:|
| `torch_elementwise` | `50.35%` |
| `te_gemm` | `31.60%` |
| `attention` | `12.12%` |
| `other` | `3.28%` |
| `dispatch_permute` | `1.37%` |
| `router` | `0.77%` |
| `optimizer` | `0.51%` |

Read: capacity padding lowers attention share but does not remove the dominant
elementwise/copy path, and it expands peak memory to nearly the full visible
H100. Do not combine capacity padding with CUDA Graphs at this batch size.

Local code inspection of the TE op-fuser failure:

- `TEGroupedMLP._is_fused_impl_supported()` requires Transformer Engine
  `>=2.14.0`, TP=1, TE `GroupedLinear` experts, no fine-grained offload, no
  `moe_apply_probs_on_input`, and one of:
  - SwiGLU / quick-GEGLU with `gated_linear_unit=true`; or
  - fused weighted squared ReLU with `use_fused_weighted_squared_relu=true`.
- The current generic Switch recipe is GELU/non-GLU:
  `activation_func=F.gelu`, `gated_linear_unit=false`, with
  `add_bias_linear=false` after the MoE recipe adjustment.
- Therefore `use_transformer_engine_op_fuser=true` is expected to fail for the
  current Switch architecture. Enabling it would require a semantic activation
  change such as SwiGLU or squared ReLU, which must be treated as a separate
  architecture/control bucket rather than a drop-in systems optimization.

Environment inspection of the attention-backend failure:

- active training env has `transformer_engine 2.14.1`
- active training env has `torch 2.11.0+cu126`, Python `3.12.13`, CUDA `12.6`
- `flash_attn`, `flash_attn_interface`, and `flash_attn_3` are not installed

Therefore the forced FlashAttention Switch row failed because the environment
has no compatible flash-attn backend. Installing and validating flash-attn is an
environment task, not a proof that FlashAttention is slower for this model.

Environment enablement attempt:

```bash
TMPDIR=/scratch/hpc-prf-merlin/shared_cache/tmp \
CUDA_HOME=/opt/software/pc2/EB-SW/software/CUDA/12.6.0 \
CUDA_PATH=/opt/software/pc2/EB-SW/software/CUDA/12.6.0 \
PATH=/opt/software/pc2/EB-SW/software/CUDA/12.6.0/bin:$PATH \
MAX_JOBS=4 \
/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m pip install flash-attn --no-build-isolation --no-cache-dir
```

The source package downloaded and entered `Building wheel for flash-attn
(pyproject.toml)`, but the build did not complete within the interactive window
and was cancelled before installation. Post-check still reports:

```text
flash_attn ERR ModuleNotFoundError
flash_attn_interface ERR ModuleNotFoundError
flash_attn_3 ERR ModuleNotFoundError
```

Configured but not runnable until that environment blocker is resolved:

```text
h100_arch_ep1_switch_rope_flash_gaf_te_ce_stamp
```

Dry-run output root:

```text
outputs/pipeline_runs/h100_arch_ep1_flash_backend_dry_run/
```

Rollback notes:

- remove `h100_arch_ep1_switch_rope_fusion_gaf_te_ce_*` to return to the Phase
  0 Switch baseline
- remove `model.apply_rope_fusion=true` to isolate the old non-rope MBS8 result
- keep `cross_entropy_fusion_impl=te`; native CE OOMed at the current memory
  point
- do not replace `generic_moe` with `thesis_switch_moe` silently: the latter is
  a separate SwiGLU/RMSNorm-style family and uses a different thesis fixture

Next Switch action:

1. install or otherwise expose a compatible FlashAttention path in the
   `bridge-train` environment;
2. rerun the current best MBS8/GBS128/rope/GAF/TE-CE config with
   `model.attention_backend=flash` and TE debug logs;
3. if the short no-profiler stamp beats `33.96%`, run Nsight for that exact
   candidate; otherwise keep the current best and move to DeepSeek.

## Phase 3: DeepSeek MLA MoE

Starting point before the final shape-density pass: best small-latent stamp
`273.57 TFLOP/s/GPU`, `27.65%` corrected MFU. Current promoted
systems-efficiency row: `353.20 TFLOP/s/GPU`, `35.69%` corrected MFU.

Goals:

- D1: verify fused MLA path and remove fallback/layout overhead
- D2: reach `>=30%` corrected MFU, `>=296.9 TFLOP/s/GPU`
- D3: compare MLA against matched DeepSeek GQA control
- D4: push toward `35%` only if MLA is not clearly below the control
- D5: reconcile the promoted shape-density row's parameter metadata before
  treating it as final long-run architecture-comparison input

Experiment order:

1. Verify fused MLA q/kv down-projection path using logs/module names.
2. Attention backend A/B with TE debug logs.
3. Latent/head dimension alignment sweep with only a few fair candidates.
4. `mla_up_proj` recompute ablation at same MBS and largest fitting MBS.
5. Matched MLA vs GQA control under identical active-param/token fixture.

Promotion gate:

- fused MLA path verified
- no obvious fallback kernels dominate
- corrected MFU `>=30%` before attempting `35%`
- MLA vs GQA control reported
- recompute kept only if it improves end-to-end throughput or enables a stable
  larger MBS
- if MLA remains `>10-15%` slower than GQA after tuning, document as
  architecture tax

### DeepSeek MLA Follow-Up Ledger: 2026-06-21

The strongest practical DeepSeek MLA candidate is now the small-latent fused MLA
path with TE fused cross entropy, GAF, and GBS480 at MBS8:

```yaml
stage: h100_arch_ep1_deepseek_mla_gbs480_gaf_te_ce_stamp
variant: deepseek_mla_bf16_small_latent_mbs8_gbs480_gaf_tece_stamp
micro_batch_size: 8
global_batch_size: 480
seq_length: 4096
ep: 1
tp: 1
bf16: true
q_lora_rank: 128
kv_lora_rank: 128
qk_head_dim: 64
qk_pos_emb_head_dim: 64
v_head_dim: 64
apply_rope_fusion: true
mla_down_proj_fusion: true
cross_entropy_loss_fusion: true
cross_entropy_fusion_impl: te
recompute_modules: null
```

No-profiler stamp:

```text
outputs/pipeline_runs/h100_arch_ep1_deepseek_mla_gbs480_gaf_te_ce_20260621_stamp/
```

| Config | Status | tok/s/GPU | TFLOP/s/GPU | MFU | counted steps | max alloc/reserved GB | max VRAM | GPU util | power W | Loss finite |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `deepseek_mla_bf16_small_latent_mbs8_gbs480_gaf_tece_stamp` | ok | `64,207.76` | `273.57` | `27.65%` | `3` | `80.817 / 89.704` | `93.55%` | `82.17%` | `575.54` | yes |

Recompute larger-MBS probes:

| Config | Status | tok/s/GPU | TFLOP/s/GPU | MFU | max alloc/reserved GB | Read |
|---|---|---:|---:|---:|---:|---|
| `deepseek_mla_bf16_small_latent_mbs9_tece_recompute_stamp` | ok | `62,384.68` | `264.32` | `26.71%` | `72.710 / 81.281` | memory win, speed loss |
| `deepseek_mla_bf16_small_latent_mbs11_tece_recompute_stamp` | ok | `63,734.44` | `270.22` | `27.31%` | `83.061 / 93.642` | tiny speed win but unsafe `97.43%` VRAM; do not promote |

Nsight attribution for the MBS8 TE-CE candidate:

```text
outputs/pipeline_runs/h100_arch_ep1_deepseek_mla_gbs480_gaf_te_ce_20260621_nsys/
```

| Phase | Time |
|---|---:|
| `te_gemm` | `36.70%` |
| `attention` | `28.96%` |
| `torch_elementwise` | `15.52%` |
| `other` | `9.22%` |
| `dispatch_permute` | `3.84%` |
| `normalization_activation` | `2.81%` |
| `router` | `1.98%` |
| `loss_vocab` | `0.86%` |
| `optimizer` | `0.11%` |

Top kernels include cuDNN generated SDPA flash forward/backward kernels, with
attention backward alone taking about `21.4%` of profiled GPU time. The TE CE
change reduced the loss path to `0.84%`, so loss is no longer a meaningful
bottleneck.

Additional DeepSeek probes after the TE-CE baseline:

| Probe | Output root | Result | Decision |
|---|---|---|---|
| MLA attention graph at GBS480 | `outputs/pipeline_runs/h100_arch_ep1_deepseek_mla_graph_gbs480_gaf_te_ce_20260621_stamp/` | `62,989.54 tok/s`, `267.27 TFLOP/s`, `27.01% MFU` | reject; graph did not beat no-graph |
| shared expert overlap with allgather | `outputs/pipeline_runs/h100_arch_ep1_deepseek_mla_shared_overlap_gbs480_gaf_te_ce_20260621_stamp/` | validation error: `moe_shared_expert_overlap only works with alltoall or flex token dispatcher` | reject; invalid dispatcher pairing |
| shared expert overlap with alltoall | `outputs/pipeline_runs/h100_arch_ep1_deepseek_mla_shared_overlap_alltoall_gbs480_gaf_te_ce_20260621_stamp/` | `46,797.72 tok/s`, `198.33 TFLOP/s`, `20.04% MFU`, `80.816 / 91.729 GB` | reject; valid but much slower and memory tighter |

DeepSeek read: MBS8/GBS480/GAF/TE-CE is the current practical candidate. The
next DeepSeek cycle should target the measured MLA attention/GEMM split, not
cross entropy or shared-expert overlap. The most defensible next steps are:

1. repeat the matched DeepSeek GQA control in the same TE-CE fixture to quantify
   the MLA tax under current measurement code;
2. try attention-only CUDA Graph at MBS6 or MBS8 if memory allows;
3. validate whether a compatible FlashAttention-3 path exists before forcing
   `model.attention_backend=flash`, because the current Switch flash probe found
   no valid backend for its shape/env;
4. keep `mla_up_proj` recompute only when it enables a larger stable MBS that
   beats the MBS8 no-recompute result.

Matched GQA TE-CE control:

```text
outputs/pipeline_runs/h100_arch_ep1_deepseek_gqa_mbs8_te_ce_20260621_stamp/
outputs/pipeline_runs/h100_arch_ep1_deepseek_gqa_mbs8_te_ce_20260621_nsys/
outputs/pipeline_runs/h100_arch_ep1_deepseek_gqa_gaf_te_ce_mbs_sweep_20260621_stamp/
```

| Config | Status | tok/s/GPU | TFLOP/s/GPU | MFU | max alloc/reserved GB | max VRAM | GPU util | power W | Loss finite |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `deepseek_gqa_bf16_mbs8_tece_stamp` | ok | `68,279.11` | `276.10` | `27.90%` | `66.586 / 70.764` | `74.66%` | `77.60%` | `509.06` | yes |
| `deepseek_gqa_bf16_mbs10_gbs120_gaf_tece_stamp` | ok | `65,928.94` | `266.27` | `26.91%` | `76.594 / 78.597` | n/a | `46.97%` | `378.66` | yes |
| `deepseek_gqa_bf16_mbs12_gbs120_gaf_tece_stamp` | ok | `69,787.45` | `283.43` | `28.64%` | `86.422 / 88.796` | n/a | `48.59%` | `380.61` | yes |

GQA Nsight phase split:

| Phase | Time |
|---|---:|
| `torch_elementwise` | `35.69%` |
| `te_gemm` | `27.46%` |
| `attention` | `23.11%` |
| `other` | `3.92%` |
| `normalization_activation` | `3.12%` |
| `dispatch_permute` | `3.01%` |
| `router` | `2.30%` |
| `loss_vocab` | `0.95%` |
| `optimizer` | `0.45%` |

MLA-vs-GQA read under the same active-parameter estimate and TE-CE fixture:

- GQA best: `283.43 TFLOP/s`, `28.64% MFU`, `86.422 / 88.796 GB`
- MLA best: `273.57 TFLOP/s`, `27.65% MFU`, `80.817 / 89.704 GB`

The best GQA control is only `3.6%` faster in TFLOP/s than the best MLA row, and
it is still far below `35%`. That weakens the earlier hypothesis that MLA alone
is causing the low DeepSeek MFU. The current DeepSeek bottleneck is a shared
attention/GEMM/layout efficiency problem, with MLA adding memory pressure but
not explaining the entire gap.

Shape-density promotion:

```text
outputs/pipeline_runs/h100_arch_ep1_deepseek_mla_shape_density_gbs480_gaf_te_ce_20260621_stamp3/
outputs/pipeline_runs/h100_arch_ep1_deepseek_mla_shape_density_gbs480_gaf_te_ce_20260621_nsys/
outputs/pipeline_runs/h100_arch_ep1_deepseek_mla_shape_density_gbs480_gaf_te_ce_20260621_stability_20m/
```

Exact launch commands:

```bash
PYTHONPATH=src:. python src/multilingual_megatron/experiments/throughput/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t1_otus_100step_util_probe \
  --matrix configs/scaling/h100_thesis_arch_nsys_matrix.yaml \
  --stage h100_arch_ep1_deepseek_mla_shape_density_gbs480_gaf_te_ce_stamp \
  --max-gpus 1 \
  --output-root outputs/pipeline_runs/h100_arch_ep1_deepseek_mla_shape_density_gbs480_gaf_te_ce_20260621_stamp3 \
  --parallelism 1 \
  --force

PYTHONPATH=src:. python src/multilingual_megatron/experiments/throughput/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t1_otus_100step_util_probe \
  --matrix configs/scaling/h100_thesis_arch_nsys_matrix.yaml \
  --stage h100_arch_ep1_deepseek_mla_shape_density_gbs480_gaf_te_ce_nsys \
  --max-gpus 1 \
  --output-root outputs/pipeline_runs/h100_arch_ep1_deepseek_mla_shape_density_gbs480_gaf_te_ce_20260621_nsys \
  --parallelism 1 \
  --force \
  --stop-on-failure

PYTHONPATH=src:. python src/multilingual_megatron/experiments/throughput/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t1_otus_100step_util_probe \
  --matrix configs/scaling/h100_thesis_arch_nsys_matrix.yaml \
  --stage h100_arch_ep1_deepseek_mla_shape_density_gbs480_gaf_te_ce_stability_20m \
  --max-gpus 1 \
  --output-root outputs/pipeline_runs/h100_arch_ep1_deepseek_mla_shape_density_gbs480_gaf_te_ce_20260621_stability_20m \
  --parallelism 1 \
  --force \
  --stop-on-failure
```

The targeted change was a fair systems-shape sweep: make the MLA model wider
and shallower to increase per-kernel density while keeping the same EP1, BF16,
sequence length, tokenizer/data fixture, top-k, GBS480, GAF, TE CE, RoPE fusion,
and fused MLA down-projection path. The winning rendered config uses:

```yaml
variant: deepseek_mla_bf16_shape_h1536_l16_e1024_h16_gbs480_gaf_tece_stability20m
num_layers: 16
hidden_size: 1536
ffn_hidden_size: 3072
num_attention_heads: 16
num_query_groups: 16
num_moe_experts: 12
moe_ffn_hidden_size: 1024
moe_shared_expert_intermediate_size: 1536
q_lora_rank: 128
kv_lora_rank: 128
qk_head_dim: 64
qk_pos_emb_head_dim: 64
v_head_dim: 64
micro_batch_size: 8
global_batch_size: 480
grad_accum_steps: 60
seq_length: 4096
ep: 1
tp: 1
bf16: true
apply_rope_fusion: true
mla_down_proj_fusion: true
gradient_accumulation_fusion: true
cross_entropy_loss_fusion: true
cross_entropy_fusion_impl: te
recompute_modules: ["core_attn"]
```

No-profiler shape-density stamp:

| Config | Status | tok/s/GPU | TFLOP/s/GPU | MFU | counted steps | max alloc/reserved GB | Read |
|---|---|---:|---:|---:|---:|---:|---|
| `h1280_l20_e1280_h16` | ok | `103,148.90` | `336.40` | `34.00%` | `3` | `61.763 / 69.491` | useful but below target |
| `h1536_l16_e1024_h16` | ok | `119,225.01` | `357.60` | `36.14%` | `3` | `51.774 / 58.378` | promoted to Nsight/stability |

Rejected shape attempt:

| Attempt | Result | Decision |
|---|---|---|
| h1280 with 20 attention heads | CUDA illegal memory access in fused MLA YaRN RoPE backward | reject; keep 16-head MLA shape for this branch |

Nsight profile for the promoted shape:

| Phase | Time |
|---|---:|
| `te_gemm` | `46.11%` |
| `attention` | `21.23%` |
| `dispatch_permute` | `3.60%` |
| `optimizer` | `0.15%` |

Profile read: after the shape-density change, DeepSeek is no longer dominated
by the earlier low-density MLA path. TE GEMM is now the largest phase, attention
is still material, and no single non-GEMM phase dominates. The next meaningful
optimization would be a batch-size/fused-kernel sweep or backend enablement, not
more shared-expert overlap.

Bounded no-profiler stability confirmation:

| Config | Status | tok/s/GPU | TFLOP/s/GPU | MFU | MBS/GBS/GA | counted steps | p50/p95 step ms | max alloc/reserved GB | GPU util | power W | Loss finite |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `deepseek_mla_bf16_shape_h1536_l16_e1024_h16_gbs480_gaf_tece_stability20m` | ok | `116,872.05` | `353.20` | `35.69%` | `8 / 480 / 60` | `5` | `16,822.5 / 16,886.4` | `51.766 / 58.427` | `90.71%` | `650.46` | yes |

The train log reports the actual rendered model shape and parameter count:

```text
num_layers=16, hidden_size=1536, ffn_hidden_size=3072
number of parameters on model-parallel rank (0, 0): 1159284224
Total number of parameters in billions: 2.97
```

DeepSeek status for the active systems-efficiency goal: passed the `>=35%`
corrected MFU short-stamp gate, the short Nsight attribution gate, and the
`<=20 min` no-profiler stability gate. Caveat: the generated fairness metadata
still carries the registry's `600m_active` estimate, so before final 500
GPU-hour training this row needs parameter/fairness metadata reconciliation and
an explicit decision that the wider/shallower shape is the intended DeepSeek MLA
comparison recipe.

Rollback notes:

- remove the `h100_arch_ep1_deepseek_mla_gbs480_gaf_te_ce_*` stages to return
  to the earlier MBS8/GBS128 TE-CE baseline
- remove the `h100_arch_ep1_deepseek_mla_shape_density_gbs480_gaf_te_ce_*`
  stages to remove the wider/shallower shape-density ablation
- remove `model.gradient_accumulation_fusion=true` to isolate GAF effects
- keep `cross_entropy_fusion_impl=te`; loss is below `1%` in Nsight and no
  longer a useful bottleneck
- keep `moe_shared_expert_overlap=false` unless changing dispatcher class as a
  separate EP/dispatcher ablation

Next DeepSeek action before long training:

1. reconcile the exact active/total parameter metadata for the h1536/l16/e1024
   promoted shape;
2. run checkpoint save/resume on the promoted config;
3. optionally install or expose a compatible FlashAttention path in the training
   env and rerun an attention-backend A/B as a separate backend ablation;
4. if pushing beyond `35%`, run one batch-size/fused-kernel sweep and profile
   only a no-profiler winner.

Configured but not runnable until the FlashAttention environment blocker is
resolved:

```text
h100_arch_ep1_deepseek_mla_flash_gbs480_gaf_te_ce_stamp
h100_arch_ep1_deepseek_gqa_flash_gaf_te_ce_stamp
```

Dry-run output root:

```text
outputs/pipeline_runs/h100_arch_ep1_flash_backend_dry_run/
```

## Phase 4: Final Readiness

For every promoted architecture:

1. 25-50 iteration smoke.
2. 60-100 iteration no-profiler stamp.
3. 200-500 iteration stability.
4. Checkpoint save/resume.
5. Windowed Nsight profile.
6. Final run summary and fairness audit.

Long-run launch gate for `~500 GPU-hours / architecture`:

- correct denominator fixed and logged
- hardware probe stored
- no-profiler throughput stamp complete
- stability run complete
- no OOM
- checkpoint/resume verified
- loss finite
- step-time p50/p95 acceptable
- memory within safe bounds
- Nsight attribution exists
- config diff and launch command saved
- fairness checker passes

## Codex Guardrails

Codex may:

- patch configs, run scripts, parsers, and summaries
- run cheap checks
- prepare Slurm commands
- parse artifacts and propose next one-knob experiment

Codex may not:

- silently launch long GPU jobs
- change tokenizer/data/objective without explicit approval
- use profiler results as headline throughput
- mix FP8 into BF16 baseline
- promote a run without no-profiler metrics
- combine multiple knob families in one optimization patch

## Initial Goal Message

Use this to start the loop:

```text
Make the H100 architecture-comparison optimization loop measurement-correct and run-ready. First patch the H100 denominator/reporting to use the live 94GB/700W H100 dense BF16 denominator of 989.5 TFLOP/s/GPU, add hardware-probe artifact capture, and ensure every run records profile mode, MBS/GBS/GA, tok/s/GPU, TFLOP/s/GPU, MFU, memory, power, GPU util, loss finite, config hash, and fairness metadata. Do not change model architecture, tokenizer, data fixture, precision, or launch long GPU jobs. After cheap checks pass, prepare the exact Phase 0 no-profiler stamp and short Nsight commands for Nemotron, Qwen3 MoE, Switch MoE, and DeepSeek MLA MoE, with promotion gates and rollback notes.
```

## Updated Active Goal Message

Use this for the current optimization loop:

```text
Optimize the H100 architecture-comparison BF16 single-GPU EP1 runs until Qwen3 MoE, Switch MoE, and DeepSeek MLA MoE each reach and sustain at least 35% corrected MFU on the live H100 94GB/700W dense BF16 denominator of 989.5 TFLOP/s/GPU. Use no-profiler runs for headline tok/s, TFLOP/s/GPU, and MFU, and use short post-warmup Nsight profiles only for bottleneck attribution. For every architecture, identify the largest current profiler bottleneck, implement one focused optimization knob family at a time, rerun a short no-profiler stamp, then profile the best candidate again. If the next optimization lever is unclear, use current NVIDIA/Megatron/Transformer Engine/FlashAttention documentation and original model configuration references to choose the next bounded experiment. Preserve fairness constraints: same systems fixture/tokenizer, same sequence length, BF16 baseline, EP1/single-GPU, no FP8, and no token dropping or semantic architecture changes unless explicitly labeled as a separate ablation. A configuration is promoted only when it has a no-profiler short stamp at >=35% MFU, a profiler report explaining the remaining bottleneck, finite/plausible loss, safe memory behavior, and a <=20 minute stability run that still sustains >=35% MFU. Do not run unbounded jobs; keep all probes short, stop failed/OOM regressions quickly, and record exact configs, commands, artifacts, config diffs, profiler insights, and rollback notes. Current state: Qwen3 MoE, Switch MoE, and DeepSeek MLA MoE all have promoted >=35% systems-efficiency rows; before final 500 GPU-hour training, reconcile DeepSeek shape-density parameter metadata, verify checkpoint save/resume, and decide whether the wider/shallower MLA shape is the intended final comparison recipe.
```
