# Noctua2 A100 MoE Optimization Runbook

Current promoted A100 baseline, as of 2026-05-24:

```text
stage: mfu_winner_bottleneck_nextpass
variant: ep2_mbs2_rope_bias_norm_fusions
scale: 1b3
parallelism: TP1 PP1 CP1 EP2 ETP1, DP4 EDP2
batching: MBS2, GBS192, sequence length 4096
MoE: 8 experts, topk1, capacity_factor 1.0, no expert input padding
loss: Transformer Engine fused cross entropy
communication: CUDA_DEVICE_MAX_CONNECTIONS=8, overlap+delay-wgrad enabled
extra fusions: RoPE, bias/dropout, persistent norm, masked softmax
result: 114.56 TFLOP/s/GPU, 36.72% A100 MFU, 141570.64 median tok/s
```

Keep this as the A100 throughput baseline unless a future clean row beats it.
For actual pretraining, keep `capacity_factor=1.0` as the current
quality-gated candidate and verify dropped tokens on real multilingual data.
The A40 `capacity_factor=0.55` result is documented as a benchmark upper
bound, not a direct A100 replacement. The prior A100 comm-sweep baseline was
`107.09` TFLOP/s/GPU, `34.32%` MFU without the extra fusion overrides.

This runbook prepares the A100 continuation of the A40 MoE throughput work
without submitting jobs. The first objective is not architecture novelty. It is
to reproduce the strongest A40 MoE recipe on A100, then isolate whether A100
memory headroom, NVLink locality, larger microbatches, and EP communication
overlap can move the Qwen3-style Switch MoE baseline to at least 30% MFU.

## Hardware Assumptions

- Regular Noctua2 `gpu` nodes expose 4x A100 GPUs per node.
- The `dgx` node exposes 8x A100 GPUs, but it should be treated separately
  because the current scaling launcher inherits the base profile partition.
- The prepared default path uses the regular `gpu` partition and keeps the
  main EP groups inside one 4-GPU node where possible.
- A separate 3-GPU-per-node matrix exists only for the EP=3, DP=3 diagnostic
  because the launcher uses one global `max_gpus_per_node` value per matrix.

## Prepared Matrices

- `configs/scaling/noctua2_a100_moe_optimization_matrix.yaml`
  - normal 4x-A100 node path
  - A40 parity, EP=1 communication-free diagnostics, EP=2/4 layout sweep,
    microbatch headroom, CUDA connection sweep, expert-count sweep,
    aux/capacity sweep, and 8-GPU DP scale-out
- `configs/scaling/noctua2_a100_moe_ep3_3pernode_matrix.yaml`
  - 3 GPUs per node only
  - compares EP=3, DP=3 against EP=9, DP=1 on 9 GPUs
  - includes the exact 3/6/9 expert-count sweep under EP=3
  - the EP=9 row is a negative control because its EP group crosses nodes

## Submit Order

Run dry-runs first, then submit in this order after approval:

1. `a40_parity_first`
   - confirms the exact A40 winning recipe on A100
   - expected allocation: 1 node, 3 GPUs, about 2 hours
2. `single_node_ep_layout`
   - isolates local MoE, replicated expert DP, EP=2/DP=2, and EP=4
   - expected allocation: up to 1 node, 4 GPUs, about 2 hours
3. `microbatch_headroom`
   - tests whether A100 memory lets us amortize MoE overhead with MBS 3-4
   - expected allocation: 1 node, 4 GPUs, about 2 hours
4. `cuda_connections_overlap`
   - sweeps `CUDA_DEVICE_MAX_CONNECTIONS=1/8/32` with TP=PP=CP=1
   - expected allocation: 1 node, 4 GPUs, about 2 hours
5. `expert_count_balance` and `capacity_balance`
   - tunes tokens per expert, padding/capacity, and aux balance
   - expected allocation: 1 node, 4 GPUs, about 2 hours each
6. `dp_scaleout`
   - scales the best 4-GPU row to 8 GPUs as EP=4, DP=2
   - expected allocation: 2 nodes, 8 GPUs, about 2.5 hours
7. `ep3_dp3_vs_ep9`
   - uses the 3-GPU-per-node matrix to test EP=3, DP=3 versus EP=9, DP=1
   - expected allocation: 3 nodes, 9 GPUs, about 2.5 hours
8. `expert_count_ep3`
   - exact 3/6/9 expert-count sweep while EP=3 is node-local
   - expected allocation: 1 node, 3 GPUs, about 2 hours

## Dry-Run Commands

These commands materialize configs and Slurm launch scripts only. They do not
call `sbatch`.

```bash
/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-noctua2/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_noctua2_scaling_probe_fixture \
  --matrix configs/scaling/noctua2_a100_moe_optimization_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_moe_prep_20260523 \
  --stage a40_parity_first \
  --max-gpus 4 \
  --dry-run

/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-noctua2/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_noctua2_scaling_probe_fixture \
  --matrix configs/scaling/noctua2_a100_moe_optimization_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_moe_prep_20260523 \
  --stage single_node_ep_layout \
  --max-gpus 4 \
  --dry-run

/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-noctua2/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_noctua2_scaling_probe_fixture \
  --matrix configs/scaling/noctua2_a100_moe_ep3_3pernode_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_moe_ep3_prep_20260523 \
  --stage ep3_dp3_vs_ep9 \
  --max-gpus 9 \
  --dry-run

/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-noctua2/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_noctua2_scaling_probe_fixture \
  --matrix configs/scaling/noctua2_a100_moe_ep3_3pernode_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_moe_ep3_prep_20260523 \
  --stage expert_count_ep3 \
  --max-gpus 3 \
  --dry-run
```

## Submit Commands After Approval

Remove `--dry-run` and add `--stop-on-failure` for the first wave:

```bash
/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-noctua2/bin/python \
  -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_noctua2_scaling_probe_fixture \
  --matrix configs/scaling/noctua2_a100_moe_optimization_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_moe_prep_20260523 \
  --stage a40_parity_first \
  --max-gpus 4 \
  --stop-on-failure
```

Then continue with `single_node_ep_layout`, `microbatch_headroom`,
`cuda_connections_overlap`, `expert_count_balance`, `capacity_balance`, and
finally `dp_scaleout`. Use the EP3 3-per-node matrix only after the 4-GPU rows
show that EP all-to-all is still limiting.

## Evaluation Gates

For each row, compare:

- MFU, using A100 BF16 peak of 312 TFLOP/s per GPU
- tokens/sec/GPU and median step time
- exposed all-to-all time, target less than 10-15% of step time
- GPU SM utilization and CPU launch gaps
- expert load balance, target max/mean tokens per expert below 1.15-1.25
- whether larger microbatch improves MFU without recompute

The first practical target on A100 is at least 30% MFU for the Switch MoE
baseline. If the 4-GPU single-node rows remain below that after memory,
dispatcher, and overlap sweeps, the next optimization step should prioritize
DGX/H100-style dispatcher paths rather than adding more regular A100 nodes.

## 2026-05-23 EP4 Parity Rerun

The first corrected 4-GPU A100 rerun used the Qwen3-style Switch MoE
`600m_active` fixture with TP=1, PP=1, CP=1, EP=4, global batch 96, microbatch
2, sequence length 4096, and 80 train iterations.

Fixes required on Noctua2:

- Copied the existing Qwen3 Megatron GPT fixture and tokenizer from Otus into
  `outputs/pipeline_runs/bridge_arch_fair_t1_noctua2_100step_optimized/`.
- Added `scripts/runtime/python_noctua2_bridge_train.sh` so Transformer Engine
  imports use the conda sysroot loader instead of the older system GLIBC.
- Exported `PYTHON_EXEC` through Slurm scripts so `torch.distributed.run`
  worker ranks also launch through the wrapper.
- Added `model.moe_router_pre_softmax=true`; Megatron requires this when
  `model.moe_router_topk=1`.

Completed jobs:

| variant | job | node | result | median tok/s | mean TFLOP/s/GPU | A100 MFU | max alloc | max reserved |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ep4_g4_overlap` | `32822998` | `n2gpu1223` | completed | 170105.55 | 65.90 | 21.12% | 18.501 GB | 21.510 GB |
| `ep4_g4_no_overlap_control` | `32822999` | `n2gpu1218` | completed | 173100.90 | 66.75 | 21.39% | 18.455 GB | 20.913 GB |

Interpretation:

- The A100 environment and recipe are now runnable and reproducible.
- Absolute model TFLOP/s/GPU is much higher than the A40 MoE baseline, but the
  A100-normalized MFU remains below the 30% target because the A100 denominator
  is 312 TFLOP/s/GPU.
- No-overlap was slightly faster at microbatch 2, so overlap should be
  re-tested only after increasing microbatch size.
- Microbatch 3 should be tested next. Microbatch 4 may not fit on the current
  Noctua2 A100 nodes if they are 40 GB parts rather than 80 GB parts.

## 2026-05-23 Microbatch Headroom Rerun

The follow-up `microbatch_headroom` sweep reused the same corrected 4-GPU EP4
Switch MoE setup and increased global batch size with microbatch 3. Microbatch
4 was submitted once with overlap enabled and failed before the first measured
training window due to GPU memory pressure.

Completed jobs:

| variant | job | node | result | median tok/s | mean TFLOP/s/GPU | A100 MFU | max alloc | max reserved | mean GPU util |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ep4_g4_mbs3_gbs144` | `32823430` | `n2gpu1223` | completed | 202441.69 | 77.89 | 24.97% | 23.744 GB | 28.110 GB | 81.76% |
| `ep4_g4_mbs3_gbs144_no_overlap` | `32823433` | `n2gpu1218` | completed | 202556.41 | 77.59 | 24.87% | 23.692 GB | 27.139 GB | 86.45% |

Cancelled or failed rows:

| variant | job | node | result | reason |
| --- | ---: | --- | --- | --- |
| `ep4_g4_mbs4_gbs192` | `32823431` | `n2gpu1218` | failed | CUDA OOM on rank 3 while allocating a `(4096, 4, 64000)` fp32 logits buffer, 3.91 GiB; GPU reported 39.49 GiB total capacity |
| `ep2_dp2_g4_mbs4_gbs192` | `32823432` | `n2gpu1218` | cancelled | cancelled after the EP4 microbatch 4 OOM established the memory limit |
| `ep4_g4_mbs4_gbs192_no_overlap` | `32823434` | none assigned | cancelled | cancelled after the EP4 microbatch 4 OOM established the memory limit |

Interpretation:

- The current Noctua2 A100 allocation is effectively A100 40 GB, not A100
  80 GB. Microbatch 4 is not a safe default for this model/config without
  reducing activation or logits memory.
- Microbatch 3 improves the EP4 MoE baseline from about 21.1-21.4% MFU to about
  24.9-25.0% MFU, which is the best confirmed A100 MoE result so far.
- Overlap and no-overlap are effectively tied at microbatch 3. Overlap is
  slightly better on computed TFLOP/s/GPU, while no-overlap has slightly higher
  median tokens/sec and higher mean GPU utilization. This is not yet enough
  evidence to prefer one globally.
- The remaining gap to the 30% MFU target is about 5 percentage points. Since
  simple batch growth hit the 40 GB memory ceiling, the next optimization pass
  should target memory reduction and dispatcher/communication efficiency.

Recommended next steps:

1. Keep `ep4_g4_mbs3_gbs144` as the current reproducible A100 Switch MoE
   baseline.
2. Investigate the logits/cross-entropy memory path that materializes the
   `(4096, 4, 64000)` fp32 buffer. Prefer a true fused CE path or avoiding
   TorchInductor materialization before retrying microbatch 4.
3. Run the CUDA connection sweep at microbatch 3 for both overlap and
   no-overlap: `CUDA_DEVICE_MAX_CONNECTIONS=1`, `8`, and `32`.
4. Run the EP-local diagnostic (`EP=1`) and EP layout rows (`EP=2/DP=2`,
   optionally EP3 on 3 GPUs) at microbatch 3 to separate dispatcher all-to-all
   limits from expert GEMM size limits.
5. Only retry microbatch 4 with selective recompute or allocator changes after
   a memory-specific fix is in place; otherwise it will mostly reproduce the
   same OOM on 40 GB A100.

## 2026-05-23 Profiling Diagnostics

Short 45-iteration profiling rows were run after the clean microbatch 3
headroom measurements. PyTorch profiler captured all four ranks around steps
25-28. These throughput summaries are intentionally lower and should not
replace the clean MFU baseline above.

The first profiler attempt completed, but Bridge wrote traces to the shared
`external/Megatron-Bridge/nemo_experiments/default/torch_profile/` directory,
so later rows could overwrite earlier traces. The scaling matrix runner now
adds a per-row `logger.tensorboard_dir` whenever
`profiling.use_pytorch_profiler=true`, which keeps trace artifacts under each
row root.

Completed corrected profiler jobs:

| variant | job | node | result | profiler window | median tok/s | mean TFLOP/s/GPU | A100 MFU | trace dir |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| `ep4_mbs3_overlap_pytorch_allranks` | `32823915` | `n2gpu1218` | completed | steps 25-28, ranks 0-3 | 197384.38 | 65.33 | 20.94% | `outputs/pipeline_runs/noctua2_a100_moe_prep_20260523/profiling_diagnostics/qwen3_235b_a22b_moe/600m_active/g4/ep4_mbs3_overlap_pytorch_allranks/torch_profile/` |
| `ep4_mbs3_no_overlap_pytorch_allranks` | `32823922` | `n2gpu1223` | completed | steps 25-28, ranks 0-3 | 191178.53 | 64.20 | 20.58% | `outputs/pipeline_runs/noctua2_a100_moe_prep_20260523/profiling_diagnostics/qwen3_235b_a22b_moe/600m_active/g4/ep4_mbs3_no_overlap_pytorch_allranks/torch_profile/` |

The forced rerun of `ep4_mbs3_overlap_timers_l2` as job `32823891` was
cancelled after it wedged before the first logged training iteration. The
earlier timer run `32823871` completed and remains usable for high-level timer
context, but the PyTorch traces are the primary profiling artifacts.

First-pass trace breakdown across all four ranks:

| bucket | overlap total | no-overlap total | interpretation |
| --- | ---: | ---: | --- |
| total CUDA kernel time | 38.77 s | 38.17 s | similar total GPU work in the profiled window |
| NCCL kernels | 8.39 s | 8.17 s | raw all-to-all cost is material, roughly one fifth of kernel time |
| CPU all-to-all annotations | 14.75 s | 13.84 s | all-to-all launches/annotations are frequent; exposed cost must be inspected in the timeline |
| GEMM kernels | 9.89 s | 9.78 s | expert/dense matmul is the largest useful-compute bucket |
| attention kernels | 5.69 s | 5.68 s | attention is stable and not the main differentiator |
| Triton/router/permute-like kernels | 4.92 s | 4.78 s | router/permute path is large enough to tune |
| CPU synchronize calls | 10.86 s | 17.20 s | no-overlap shows more synchronization overhead in this trace |
| CUDA launch overhead | 2.10 s | 1.90 s | launch overhead is non-trivial at this model size |

Interpretation:

- The current best clean A100 MoE result is still
  `ep4_g4_mbs3_gbs144`: 202441.69 median tok/s, 77.89 TFLOP/s/GPU, and 24.97%
  A100-normalized MFU.
- Microbatch 3 is the largest confirmed safe microbatch on these 40 GB A100s.
  Microbatch 4 fails due to the large fp32 logits/cross-entropy allocation.
- Expert-parallel all-to-all is important, but it is not the only bottleneck.
  GEMMs, Triton router/permute kernels, memory movement, and CPU synchronization
  together explain why overlap alone does not lift MFU toward 30%.
- Overlap remains slightly favored in the corrected profile, but the clean
  mbs3 runs are effectively tied. The next optimization rows should therefore
  sweep overlap together with CUDA connection count and EP layout.

Recommended next steps:

1. Preserve `ep4_g4_mbs3_gbs144` as the clean baseline: about 25% MFU.
2. Run the `CUDA_DEVICE_MAX_CONNECTIONS={1,8,32}` sweep at microbatch 3 and
   compare profiler-visible synchronization/all-to-all exposure.
3. Re-run EP layout diagnostics at microbatch 3: `EP=1`, `EP=2/DP=2`,
   `EP=4/DP=1`. This separates dispatcher limits from expert GEMM size.
4. Fix the logits/cross-entropy memory path before retrying microbatch 4.
   The OOM path materializes a `(4096, 4, 64000)` fp32 buffer.
5. After the best single-node row is selected, scale as repeated EP groups:
   `EP=4, DP=2` on 8 GPUs before considering cross-node EP.

## 2026-05-23 EP1 Replication Probe

The A40 branch showed that `EP=1` can beat small-model EP rows by removing
expert all-to-all. The same diagnostic was repeated on Noctua2 A100 with the
Qwen MoE `600m_active` recipe on one 4-GPU node.

| variant | job | result | median tok/s | mean TFLOP/s/GPU | A100 MFU | max alloc | note |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `ep1_dp4_mbs2_gbs96` | `32824034` | completed | 184816.69 | 70.27 | 22.52% | 31.598 GB | stable EP1 diagnostic |
| `ep1_dp4_mbs3_gbs144` | `32824033` | OOM | n/a | n/a | n/a | n/a | fp32 logits/cross-entropy buffer exhausted 40 GB A100 |
| `ep1_dp4_mbs3_gbs144_distopt` | `32824038` | cancelled | n/a | n/a | n/a | n/a | distributed optimizer reached the training loop but stayed stuck at iteration 0 |
| `ep1_dp4_mbs3_gbs144_pytorch_allranks` | `32824043` | cancelled/OOM path | n/a | n/a | n/a | n/a | replaced with the mbs2 profiler row |

Conclusion: EP1 removes most MoE all-to-all exposure, but on 40 GB A100 it
does not beat the current EP4 microbatch-3 baseline because replicated experts
consume too much memory. EP1 can only run `mbs2`, while EP4 fits `mbs3`.

The valid EP1 profiler row is:

| variant | job | node | result | profiler window | median tok/s | mean TFLOP/s/GPU | A100 MFU | trace dir |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| `ep1_mbs2_pytorch_allranks` | `32824071` | `n2gpu1218` | completed | steps 25-28, ranks 0-3 | 174762.67 | 57.23 | 18.34% | `outputs/pipeline_runs/noctua2_a100_moe_prep_20260523/ep1_profile_diagnostics/qwen3_235b_a22b_moe/600m_active/g4/ep1_mbs2_pytorch_allranks/torch_profile/` |

The profiler-row MFU is lower than the clean run because the short profiler
window includes profiler export/overhead. Use the clean `ep1_dp4_mbs2_gbs96`
row for throughput and the profiler row for bottleneck attribution.

First-pass trace comparison across all four ranks:

| bucket | EP1 mbs2 | EP4 mbs3 overlap | interpretation |
| --- | ---: | ---: | --- |
| total CUDA kernel time | 24.52 s | 38.77 s | EP1 uses a smaller microbatch and has less total profiled GPU work |
| NCCL kernels | 0.67 s / 2.7% | 8.39 s / 21.6% | EP1 removes the expert all-to-all bottleneck but still has DP collectives |
| GEMM kernels | 9.58 s / 39.1% | 9.91 s / 25.6% | GEMM dominates once all-to-all is removed |
| attention kernels | 3.92 s / 16.0% | 5.69 s / 14.7% | attention remains stable and scales with tokens |
| Triton/router/permute-like kernels | 2.75 s / 11.2% | 4.12 s / 10.6% | router/permute work is still material without EP all-to-all |
| elementwise kernels | 3.37 s / 13.8% | 4.90 s / 12.6% | elementwise overhead is a major small-model tax |
| copy/cat kernels | 1.71 s / 7.0% | 2.45 s / 6.3% | memory movement remains visible |

Practical decision:

1. Keep `ep4_g4_mbs3_gbs144` as the current A100 baseline: 202441.69 median
   tok/s, 77.89 TFLOP/s/GPU, 24.97% MFU.
2. Do not pursue EP1 as the main A100 recipe at this model size unless the
   memory path is fixed enough to fit `mbs3`; its communication advantage is
   outweighed by replicated-expert memory pressure.
3. Next work should target the memory and fused-loss path first, then rerun EP1
   `mbs3` and EP4 `mbs4`. Without that, EP layout changes mostly move the
   bottleneck between NCCL and underfilled local compute.

## 2026-05-23 Larger-GEMM MFU Breakthrough

The next pass moved from the 600M-active shape to the `1b3` Qwen3-style Switch
MoE shape to increase useful GEMM work. This keeps sequence length 4096, vocab
64000, BF16, top-k 1 routing, grouped GEMM, permute/router fusion, all-to-all
dispatcher, no expert input padding, and one 4xA100 node.

The stable winner is:

```text
scale: 1b3
total params: about 3.03B
active/non-embedding params: about 1.22B
layers: 16
hidden: 1536
ffn: 3072
heads: 24
kv heads: 12
experts: 8
topk: 1
seq length: 4096
TP/PP/CP/EP/ETP: 1/1/1/2/1
DP/EDP: 4/2
global batch: 192
microbatch: 2
capacity factor: 1.0
cross entropy: Transformer Engine fused CE
```

Clean 100-iteration results:

| variant | job | node | result | median tok/s | mean TFLOP/s/GPU | A100 MFU | max alloc | max reserved | mean GPU util |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ep2_mbs2_experts8_cap100_te_ce` | `32824685` | `n2gpu1219` | completed | 130140.41 | 105.34 | 33.76% | 26.572 GB | 28.477 GB | 86.49% |

Important failed or weaker controls:

| variant | result | observation |
| --- | --- | --- |
| `ep2_mbs2_experts8_cap100` with native CE | OOM after reaching about 31.8% MFU | failed around iteration 70 on the large logits/cross-entropy allocation |
| `ep2_mbs3_experts8_cap100` with native CE | OOM immediately | microbatch 3 still exceeds 40 GB A100 headroom |
| `ep2_mbs3_experts8_cap100_te_ce` | OOM after reaching 36.75% parsed partial MFU | TE fused CE improves throughput enough to cross 35% transiently, but MBS3 still hits the output projection/logits memory cliff on 40 GB A100 |
| `ep2_mbs2_experts12_cap100` with native CE | OOM immediately | 12 experts adds memory pressure without fitting the target batch |
| `tp2_sp_ep2_mbs2_experts8_cap100_native_ce` | terminated after one log point | only 51.2 TFLOP/s/GPU at iteration 10; TP/SP overhead dominates this model size |
| `tp2_sp_ep2_mbs2_experts8_cap100_te_ce` | terminated before training signal | no evidence that TP2 is competitive here |

Interpretation:

- The 30% MFU target is achievable on Noctua2 A100 40 GB for this MoE class,
  but only after increasing the model/GEMM size and using the TE fused CE path.
- TE fused CE is the key stability fix for the `1b3` TP1/EP2/MBS2 recipe. It
  removes the native CE/logits memory cliff while keeping TP=1.
- TP2+sequence parallel is not attractive for this 1.2B-active shape. It
  reduces shard memory, but it cuts throughput far below target.
- EP2/DP2 is the right single-node compromise for this A100 setup: less EP
  communication than EP4, enough memory to fit MBS2, and larger useful GEMMs
  than the 600M-active rows.

## 2026-05-23 Winner Profiling

A short all-rank PyTorch profiler row was run on the stable winner:

| variant | job | node | result | profiler window | median tok/s | mean TFLOP/s/GPU | A100 MFU | trace dir |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| `ep2_mbs2_experts8_cap100_te_ce_pytorch_allranks` | `32824745` | `n2gpu1219` | completed | steps 25-28, ranks 0-3 | 127775.39 | 88.10 | 28.24% | `outputs/pipeline_runs/noctua2_a100_moe_prep_20260523/mfu_winner_profile/qwen3_235b_a22b_moe/1b3/g4/ep2_mbs2_experts8_cap100_te_ce_pytorch_allranks/torch_profile/` |

Use the clean 100-iteration run for throughput. The profiler row is lower
because step 30 includes trace export overhead; before the profiler window,
iterations 10-20 again reported about 114 TFLOP/s/GPU.

CUDA kernel-time breakdown across all four ranks:

| bucket | total | share | interpretation |
| --- | ---: | ---: | --- |
| GEMM | 23.88 s | 35.1% | largest useful-compute bucket; larger model shape is what lifted MFU |
| attention | 13.26 s | 19.5% | fused attention is substantial but not the limiting differentiator |
| elementwise/norm | 12.68 s | 18.6% | still a large small-kernel tax |
| NCCL | 9.50 s | 14.0% | EP all-to-all remains exposed, mainly `SendRecv`, but is no longer dominant |
| copy/memory movement | 4.56 s | 6.7% | cat/copy kernels remain visible |
| router/permute kernels | 1.92 s | 2.8% | fused router/permute works; CPU annotations are still larger than kernel time |
| other kernels | 2.20 s | 3.2% | includes TE CE kernel and miscellaneous reductions |

Selected CPU/runtime overhead across all four ranks:

| bucket | total | main source |
| --- | ---: | --- |
| router/permute CPU annotations | 16.60 s | `_moe_chunk_sort`, `_moe_permute_mask_map`, router backward |
| all-to-all CPU annotations | 14.19 s | `_AllToAll`, `_AllToAllBackward`, `c10d::alltoall_base_` |
| synchronization | 12.85 s | `cudaEventSynchronize`, `cudaStreamSynchronize` |
| launch/runtime | 6.02 s | `cudaLaunchKernel`, `cuLaunchKernelEx` |

Practical decision:

1. Promote `1b3 / TP1 PP1 CP1 EP2 ETP1 / DP4 EDP2 / MBS2 / experts8 /
   topk1 / cap1.0 / TE fused CE` as the current A100 MoE baseline.
2. Use clean throughput from the non-profiler run: 105.34 TFLOP/s/GPU and
   33.76% MFU.
3. Keep the profiler traces for bottleneck analysis. The remaining headroom is
   mainly better GEMM occupancy, lower elementwise/copy tax, and lower exposed
   NCCL/synchronization overhead.
4. Next high-value experiments are CUDA graphs after shape stability, an NSYS
   overlap view for the same winner row, and a memory-safe attempt at MBS3 only
   if the CE/logits and activation headroom can be improved further.

## 2026-05-23 A40 Pull-In Assessment

The latest A40 branch commits added a final EP1 local-compute push and a
capacity quality gate. The headline A40 number is:

```text
EP1 DP3 TP1 PP1 CP1
600m_active
12 experts
topk 4
MBS 3
GBS 108
capacity_factor 0.55
no padding
43.93% A40 MFU
```

That is an important benchmark result, but it should not replace the A100
baseline directly. The A40 note explicitly marks `capacity_factor=0.55` as a
performance upper bound until validation loss and token-drop counters are
checked. Lower capacity can improve MFU by dropping routed expert assignments,
which reduces actual expert work and may harm training quality.

What transfers to A100:

- Use the new matrix-level `eval_interval` and `eval_iters` support when
  comparing capacity factors.
- Enable `BRIDGE_MOE_TOKEN_DROP_METRICS=1` for capacity-factor validation.
- Treat low capacity factors as benchmark/diagnostic rows first, not as
  production pretraining defaults.
- Compare `cf=1.0`, `0.75`, `0.65`, and `0.55` under the same seed, data, and
  token budget before changing a promoted recipe.

What does not transfer directly:

- The A40 winner is `EP=1`, `topk=4`, `600m_active`; the A100 winner is
  `EP=2`, `topk=1`, `1b3`, and relies on TE fused CE for memory stability.
- A40's low-capacity result is partly a memory/compute-reduction path. A100's
  current win came from larger useful GEMMs and stable fused CE, not from
  reducing routed work.
- Blindly moving the A100 baseline from `cf=1.0` to `cf=0.55` would make MFU
  less comparable to real pretraining quality.

Decision:

1. Keep the promoted A100 baseline unchanged:
   `1b3 / TP1 PP1 CP1 EP2 ETP1 / DP4 EDP2 / MBS2 / experts8 / topk1 /
   cf1.0 / TE fused CE`.
2. Add an optional A100 quality-validation stage,
   `mfu_winner_capacity_quality_validation`, that mirrors the A40 gate with
   `cf=1.0`, `0.75`, `0.65`, and `0.55`, validation enabled, and token-drop
   counters enabled.
3. Only promote lower A100 capacity factors if validation loss and drop
   metrics stay close to `cf=1.0` or `cf=0.75`.

## 2026-05-23 Focused Ablation Queue

The broad search should stop after the `34.32%` MFU winner. The next work is a
small ordered ablation queue:

1. `mfu_winner_mbs3_probe`
   - exact promoted winner, but `MBS=3`, `GBS=288`
   - keeps `8 experts`, `topk1`, `capacity_factor=1.0`, no padding, `EP=2`,
     TE fused CE
   - result: OOM at the output projection/logits path after iteration 70
   - parser captured a partial post-warmup upper bound of `114.65`
     TFLOP/s/GPU, `36.75%` MFU, and `143448.41` median tok/s, with peak
     memory `29.871GB` allocated and `32.252GB` reserved before the late OOM
   - decision: do not promote MBS3 on A100 40 GB until the logits/CE memory
     path has more headroom; keep MBS2 as the stable baseline
2. `mfu_winner_comm_nextpass`
   - stable `MBS=2` winner with `CUDA_DEVICE_MAX_CONNECTIONS=1/8/32`
   - compares overlap+delay-wgrad against no-overlap controls
   - result: `conn8_overlap_delay` wins and is promoted
   - keep `CUDA_DEVICE_MAX_CONNECTIONS=8` with overlap+delay-wgrad enabled as
     the default A100 setting for this shape
3. `mfu_winner_cuda_graph_nextpass`
   - attention-only CUDA graph probe with `model.cuda_graph_impl=transformer_engine`
     and `model.cuda_graph_scope=attn`
   - requires `model.use_te_rng_tracker=true`; without it Bridge fails before
     training with a Transformer Engine RNG tracker assertion
   - includes overlap and no-overlap controls because delay-wgrad interacts with
     graph capture
4. `mfu_winner_capacity_quality_validation`
   - quality-gated capacity sweep for `cf=1.25`, `1.0`, and `0.75`
   - validation and `BRIDGE_MOE_TOKEN_DROP_METRICS=1` are required before any
     low-capacity row can replace the `cf=1.0` baseline

Do not restart TP2/SP for this shape unless the objective changes to fitting a
larger model. Prior TP2/SP evidence showed lower memory but unacceptable MFU.

### Communication Sweep Results

All rows use the same `1b3` Qwen3-style Switch MoE shape: TP1 PP1 CP1 EP2
ETP1, DP4 EDP2, MBS2, GBS192, 8 experts, topk1, `capacity_factor=1.0`, no
expert input padding, TE fused CE, grouped GEMM, router fusion, and permute
fusion.

| variant | status | median tok/s | TFLOP/s/GPU | A100 MFU | max alloc | max reserved | decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `ep2_mbs2_conn8_overlap_delay` | ok | 132174.56 | 107.09 | 34.32% | 26.575 GB | 28.425 GB | promote |
| `ep2_mbs2_conn32_overlap_delay` | ok | 130669.10 | 105.67 | 33.87% | 26.570 GB | 28.469 GB | hold |
| `ep2_mbs2_conn1_overlap_delay` | ok | 130420.98 | 105.13 | 33.70% | 26.570 GB | 28.456 GB | prior-equivalent |
| `ep2_mbs2_conn1_no_overlap` | ok | 128573.39 | 103.41 | 33.15% | 26.267 GB | 28.467 GB | hold |
| `ep2_mbs2_conn8_no_overlap` | ok | 126199.64 | 102.19 | 32.75% | 26.267 GB | 28.465 GB | hold |

Interpretation:

1. `CUDA_DEVICE_MAX_CONNECTIONS=8` is the best tested A100 communication
   setting for this EP2/MBS2 shape.
2. Overlap+delay-wgrad is required; both no-overlap controls are slower even
   though their allocated memory is slightly lower.
3. The improvement is modest but real: `34.32%` MFU versus the prior promoted
   `33.76%` baseline, and it is memory-stable for 100 iterations.
4. Remaining path to `35%+` is likely CUDA graphs/attention launch overhead or
   a memory fix that makes MBS3 stable, not more broad EP/TP searching.

### CUDA Graph First Result

The first attention-only CUDA graph row was rerun after adding the required
Transformer Engine RNG tracker flag:

| variant | status | median tok/s | TFLOP/s/GPU | A100 MFU | max alloc | max reserved | decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `ep2_mbs2_attn_cuda_graph_overlap_delay` | ok | 131448.82 | 106.30 | 34.07% | 26.575 GB | 29.704 GB | hold |
| `ep2_mbs2_attn_cuda_graph_no_overlap` | ok | 128283.96 | 103.74 | 33.25% | 26.267 GB | 28.991 GB | hold |

Interpretation:

1. Attention-only CUDA graph capture is valid on this shape and logs `16`
   graphable layers, but it does not beat the promoted non-graph
   `conn8_overlap_delay` row.
2. Reserved memory increases from about `28.425GB` to `29.704GB`, which is not
   useful while MBS3 is already memory-limited.
3. Keep CUDA graphs as an analysis path for launch overhead, but do not promote
   attention-only graphing unless a later graph scope beats `34.32%` MFU.

## 2026-05-24 Current-Winner Bottleneck Profile

The `conn8_overlap_delay` winner was re-profiled under the exact promoted
communication settings before adding new fusion overrides.

Profiler row:

```text
stage: mfu_winner_profile
variant: ep2_mbs2_conn8_overlap_delay_pytorch_allranks
median tok/s: 130150.10
profiler TFLOP/s/GPU: 89.08
profiler MFU: 28.55%
trace dir: outputs/pipeline_runs/noctua2_a100_moe_prep_20260523/mfu_winner_profile/qwen3_235b_a22b_moe/1b3/g4/ep2_mbs2_conn8_overlap_delay_pytorch_allranks/torch_profile/
```

Use the clean non-profiler row for throughput. This profile is only for kernel
attribution. Kernel-time buckets across all four ranks:

| bucket | total | share | main observation |
| --- | ---: | ---: | --- |
| GEMM | 22.48 s | 32.09% | useful compute is still too small a share |
| attention | 13.75 s | 19.63% | already cuDNN fused SDPA, mostly bprop |
| elementwise/copy | 13.09 s | 18.69% | many small PyTorch add/mul/copy/cat kernels |
| NCCL | 12.54 s | 17.90% | mainly EP send/recv plus all-reduce/all-gather |
| norm | 3.21 s | 4.59% | TE RMSNorm fwd/bwd kernels visible but not dominant alone |
| router/permute | 1.94 s | 2.77% | router fusion and permute fusion are working |
| memcpy/memset | 0.46 s | 0.66% | not the main issue |
| other | 2.58 s | 3.68% | CE, softmax, optimizer, reductions |

Decision from this profile:

1. Do not chase FlashAttention blindly; the profile already shows cuDNN fused
   SDPA kernels and attention-only CUDA graphs were slower.
2. Attack the elementwise/copy and norm bucket with missing fusion flags.
3. Try larger expert FFN only as a memory-headroom experiment, because the
   profile still needs a larger GEMM share.
4. Keep `CUDA_DEVICE_MAX_CONNECTIONS=8` plus overlap+delay-wgrad; NCCL is
   visible but the previous comm sweep already found this best.

## 2026-05-24 Bottleneck Nextpass Results

Stage: `mfu_winner_bottleneck_nextpass`.

All successful rows use the same base as the prior winner:
`1b3 / TP1 PP1 CP1 EP2 ETP1 / DP4 EDP2 / MBS2 / GBS192 / 8 experts /
topk1 / cap1.0 / no padding / TE fused CE / grouped GEMM / router fusion /
permute fusion / alltoall / CUDA_DEVICE_MAX_CONNECTIONS=8 /
overlap+delay-wgrad`.

| variant | status | median tok/s | TFLOP/s/GPU | A100 MFU | max alloc | max reserved | decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `ep2_mbs2_rope_bias_norm_fusions` | ok | 141570.64 | 114.56 | 36.72% | 26.541 GB | 28.412 GB | promote |
| `ep2_mbs2_explicit_fused_attn` | ok | 132525.36 | 107.07 | 34.32% | 26.571 GB | 28.425 GB | equivalent control |
| `ep2_mbs2_flash_attn_backend` | failed | n/a | n/a | n/a | n/a | n/a | TE reported no available dot-product attention backend |
| `ep2_mbs2_moe_ffn4096` | OOM | partial 132610.28 | n/a | n/a | 32.595 GB | 34.030 GB | hold; too little 40GB headroom |

Promoted fusion overrides:

```text
model.apply_rope_fusion=true
model.bias_dropout_fusion=true
model.persist_layer_norm=true
model.masked_softmax_fusion=true
```

Interpretation:

1. The bottleneck pass achieved the target: the stable A100 MoE row moved from
   `34.32%` to `36.72%` MFU without increasing memory.
2. `attention_backend=auto` was already selecting the right fused attention
   path; explicit fused attention is numerically equivalent.
3. FlashAttention is not runnable for this TE/input combination under the
   current Noctua2 environment.
4. Increasing expert FFN to `4096` raises memory pressure too much for
   40 GB A100 at this batch/sequence length. Revisit only with recompute,
   lower MBS, 80 GB A100, or H100/H200.
5. Next action is `mfu_winner_fusion_profile` to confirm whether the promoted
   fusion row reduced elementwise/copy, norm, or attention time in the trace.

### Fusion Winner Profile

The promoted fusion row was profiled with the same all-rank PyTorch profiler
window:

```text
stage: mfu_winner_fusion_profile
variant: ep2_mbs2_rope_bias_norm_fusions_pytorch_allranks
median tok/s: 134591.57
profiler TFLOP/s/GPU: 93.97
profiler MFU: 30.12%
trace dir: outputs/pipeline_runs/noctua2_a100_moe_prep_20260523/mfu_winner_fusion_profile/qwen3_235b_a22b_moe/1b3/g4/ep2_mbs2_rope_bias_norm_fusions_pytorch_allranks/torch_profile/
```

Again, use the clean non-profiler row for throughput. The profile confirms the
source of the gain:

| bucket | before share | after share | before total | after total | interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| GEMM | 32.09% | 33.38% | 22.48 s | 25.56 s | useful compute share rises slightly |
| attention | 19.63% | 18.00% | 13.75 s | 13.79 s | similar absolute time, lower share |
| elementwise/copy | 18.69% | 11.43% | 13.09 s | 8.76 s | main improvement from fusion pass |
| NCCL | 17.90% | 24.28% | 12.54 s | 18.60 s | now the largest exposed bucket in profile |
| norm | 4.59% | 4.31% | 3.21 s | 3.30 s | mostly unchanged |
| router/permute | 2.77% | 2.75% | 1.94 s | 2.11 s | already small |
| memcpy/memset | 0.66% | 0.61% | 0.46 s | 0.47 s | unchanged |
| other | 3.68% | 5.22% | 2.58 s | 4.00 s | includes fused RoPE and CE/optimizer kernels |

The profile also shows rank-level NCCL imbalance: ranks 1 and 2 spend about
`30-37%` of profiled GPU kernel time in NCCL, while ranks 0 and 3 are about
`9-13%`. Therefore the next focused follow-up is
`mfu_winner_fusion_comm_nextpass`, which re-tests `CUDA_DEVICE_MAX_CONNECTIONS`
and overlap/no-overlap after enabling the fusions.

### Fusion Communication Follow-Up

Stage: `mfu_winner_fusion_comm_nextpass`.

The fusion-specific communication sweep did not beat the promoted
`CUDA_DEVICE_MAX_CONNECTIONS=8` plus overlap+delay-wgrad row.

| variant | status | median tok/s | TFLOP/s/GPU | A100 MFU | max alloc | max reserved | decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `ep2_mbs2_rope_bias_norm_fusions` | ok | 141570.64 | 114.56 | 36.72% | 26.541 GB | 28.412 GB | keep promoted |
| `ep2_mbs2_fusions_conn32_overlap_delay` | ok | 140589.94 | 113.60 | 36.41% | 26.542 GB | 28.383 GB | close but lower |
| `ep2_mbs2_fusions_conn1_overlap_delay` | ok | 135312.93 | 109.47 | 35.09% | 26.542 GB | 28.379 GB | hold |
| `ep2_mbs2_fusions_conn8_no_overlap` | ok | 134481.10 | 109.23 | 35.01% | 26.234 GB | 28.370 GB | hold |

Decision:

1. Keep `CUDA_DEVICE_MAX_CONNECTIONS=8`.
2. Keep `model.overlap_moe_expert_parallel_comm=true`.
3. Keep `model.delay_wgrad_compute=true`.
4. The remaining NCCL imbalance is real in the profiler, but the simple
   connection/no-overlap knobs do not improve end-to-end throughput. The next
   communication path needs deeper dispatcher/rank-placement work, not another
   small `CUDA_DEVICE_MAX_CONNECTIONS` sweep.

## 2026-05-24 Targeted Validation After 36.72% Baseline

After the fusion winner, broad MoE tuning stopped. The follow-up work checked
only the remaining risks: capacity quality, dropless comparison, topology/rank
placement, and a light NCCL algorithm/protocol sweep.

### Topology Check

Topology job `32826055` ran on `n2gpu1218` with `CUDA_VISIBLE_DEVICES=0,1,2,3`.
`nvidia-smi topo -m` showed `NV4` for every GPU-to-GPU pair. Native
`nccl-tests` binaries were not available in `PATH`, so the helper
`multilingual_megatron.experiments.throughput.a100_nccl_topology_sweep` used torch/NCCL pair benchmarks.

Representative 256 MiB all-to-all bandwidths:

| GPU pair | effective GB/s |
| --- | ---: |
| `0-1` | 111.70 |
| `0-2` | 111.79 |
| `0-3` | 111.49 |
| `1-2` | 111.96 |
| `1-3` | 111.82 |
| `2-3` | 111.71 |

Decision: topology does not explain the profiled NCCL imbalance. All local
pairs are effectively equivalent NVLink pairs for this node type.

### Rank Placement Sweep

All rows use the promoted fusion settings:
`1b3 / TP1 PP1 CP1 EP2 ETP1 / DP4 EDP2 / MBS2 / GBS192 / 8 experts /
topk1 / cap1.0 / no padding / TE fused CE / grouped GEMM / router fusion /
permute fusion / RoPE/bias-dropout/persistent-norm/masked-softmax fusions /
alltoall / CUDA_DEVICE_MAX_CONNECTIONS=8 / overlap+delay-wgrad`.

| variant | rank order | median tok/s | TFLOP/s/GPU | A100 MFU | max alloc | max reserved | decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `ep2_mbs2_rank_order_0123_pairs_01_23` | `0,1,2,3` | 140980.59 | 114.29 | 36.63% | 26.539 GB | 28.328 GB | keep default |
| `ep2_mbs2_rank_order_0213_pairs_02_13` | `0,2,1,3` | 140261.46 | 112.99 | 36.21% | 26.546 GB | 28.406 GB | hold |
| `ep2_mbs2_rank_order_0312_pairs_03_12` | `0,3,1,2` | 140091.56 | 112.96 | 36.20% | 26.543 GB | 28.374 GB | hold |

Decision: keep the default `CUDA_VISIBLE_DEVICES=0,1,2,3`. Rank placement did
not improve over the clean `36.72%` promoted run.

### Capacity Quality Validation

These rows ran 200 iterations with validation every 50 iterations and
`BRIDGE_MOE_TOKEN_DROP_METRICS=1`. They include
`dataset.num_workers=0` and `dataset.persistent_workers=false`; the first
quality attempt failed during validation because worker processes aborted after
CUDA initialization.

| capacity mode | median tok/s | TFLOP/s/GPU | A100 MFU | max reserved | final val loss | final PPL | last-20 train drop | final train drop | decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cf=0.75`, no padding | 134841.96 | 110.11 | 35.29% | 27.930 GB | 0.1790036 | 1.196025 | 25.76% | 25.61% | reject; too many drops |
| `cf=1.0`, no padding | 132851.10 | 107.69 | 34.52% | 28.303 GB | 0.1780650 | 1.194903 | 6.05% | 5.91% | best quality/perf candidate |
| `cf=1.25`, no padding | 130044.65 | 105.13 | 33.70% | 28.666 GB | 0.1782212 | 1.195090 | 1.90% | 1.23% | hold; slower, no quality gain |
| dropless | 131373.06 | 106.25 | 34.06% | 35.916 GB | 0.1781980 | 1.195062 | 0.00% | 0.00% | hold; high memory |

Decision:

1. Keep `cf=1.0` no-padding as the current A100 training candidate, but gate it
   on real multilingual drop-rate and loss/perplexity checks. The fixture shows
   quality similar to dropless, but a final train drop rate near `5.9%` is not
   something to assume safe at corpus scale.
2. Do not promote `cf=0.75` despite higher MFU. A final train drop rate near
   `25.6%` is too high for pretraining quality.
3. Do not promote `cf=1.25`; it lowers drops to about `1.2%` final but is
   slower than both `cf=1.0` and dropless on this fixture.
4. Dropless validates the quality baseline but reserves `35.916GB`, leaving too
   little 40 GB A100 headroom for longer runs, MBS3, or larger shapes.

### NCCL Algorithm And Protocol Sweep

| variant | status | median tok/s | TFLOP/s/GPU | A100 MFU | max reserved | decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| promoted default | ok | 141570.64 | 114.56 | 36.72% | 28.412 GB | keep |
| `NCCL_ALGO=Ring`, `NCCL_PROTO=Simple` | ok | 140884.61 | 113.86 | 36.49% | 28.366 GB | hold |
| `NCCL_ALGO=Ring`, `NCCL_PROTO=LL128` | ok | 140150.23 | 113.46 | 36.36% | 28.374 GB | hold |
| `NCCL_ALGO=Tree`, `NCCL_PROTO=Simple` | failed | n/a | n/a | n/a | n/a | invalid for AllGather int8 |

Decision: do not force NCCL algo/proto for the baseline. Keep the default NCCL
algorithm selection with `CUDA_DEVICE_MAX_CONNECTIONS=8`.

### Current State

The promoted A100 throughput baseline remains
`ep2_mbs2_rope_bias_norm_fusions` at `114.56 TFLOP/s/GPU`, `36.72%` MFU, and
`141570.64` median tok/s. The best real pretraining candidate is the same
configuration with `capacity_factor=1.0`, no padding, and a mandatory quality
gate for dropped tokens on the actual multilingual corpus.

The remaining bottlenecks are no longer broad MoE layout issues:

1. Communication exposure remains visible in profiler, but topology, rank
   order, connection count, overlap, and light NCCL proto/algorithm knobs do
   not beat the baseline.
2. MBS3 remains the main performance path, but it needs a real memory fix in
   the output projection/logits/CE path.
3. Capacity dropping is the main quality risk to validate before long
   multilingual pretraining.
