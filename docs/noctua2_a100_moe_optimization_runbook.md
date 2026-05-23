# Noctua2 A100 MoE Optimization Runbook

Current promoted A100 baseline, as of 2026-05-23:

```text
stage: mfu_winner_comm_nextpass
variant: ep2_mbs2_conn8_overlap_delay
scale: 1b3
parallelism: TP1 PP1 CP1 EP2 ETP1, DP4 EDP2
batching: MBS2, GBS192, sequence length 4096
MoE: 8 experts, topk1, capacity_factor 1.0, no expert input padding
loss: Transformer Engine fused cross entropy
communication: CUDA_DEVICE_MAX_CONNECTIONS=8, overlap+delay-wgrad enabled
result: 107.09 TFLOP/s/GPU, 34.32% A100 MFU, 132174.56 median tok/s
```

Keep this as the A100 baseline unless a lower-capacity validation run proves
comparable validation loss and acceptable dropped-assignment metrics, or a
future CUDA-graph/profiled attention run beats it cleanly. The A40
`capacity_factor=0.55` result is documented as a benchmark upper bound, not a
direct A100 replacement. The prior A100 baseline was `105.34` TFLOP/s/GPU,
`33.76%` MFU with the same model shape and `CUDA_DEVICE_MAX_CONNECTIONS=1`.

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
  pipeline_tools/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_noctua2_scaling_probe_fixture \
  --matrix configs/scaling/noctua2_a100_moe_optimization_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_moe_prep_20260523 \
  --stage a40_parity_first \
  --max-gpus 4 \
  --dry-run

/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-noctua2/bin/python \
  pipeline_tools/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_noctua2_scaling_probe_fixture \
  --matrix configs/scaling/noctua2_a100_moe_optimization_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_moe_prep_20260523 \
  --stage single_node_ep_layout \
  --max-gpus 4 \
  --dry-run

/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-noctua2/bin/python \
  pipeline_tools/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_noctua2_scaling_probe_fixture \
  --matrix configs/scaling/noctua2_a100_moe_ep3_3pernode_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_moe_ep3_prep_20260523 \
  --stage ep3_dp3_vs_ep9 \
  --max-gpus 9 \
  --dry-run

/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-noctua2/bin/python \
  pipeline_tools/run_bridge_scaling_matrix.py \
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
  pipeline_tools/run_bridge_scaling_matrix.py \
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
- Added `pipeline_tools/python_noctua2_bridge_train.sh` so Transformer Engine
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
   - includes overlap and no-overlap controls because delay-wgrad interacts with
     graph capture
4. `mfu_winner_capacity_quality_validation`
   - quality-gated capacity sweep for `cf=1.25`, `1.0`, `0.75`, `0.65`, and
     `0.55`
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
