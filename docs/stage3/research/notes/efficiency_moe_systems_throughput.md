# Systems-level throughput optimization for small fine-grained MoE in Megatron-Core / Megatron Bridge on H100 (as of Oct 2026)

Scope: ~0.3-1.5B-active, 128-512-expert MoE models (top-8, optional shared expert, optional `moe_latent_size`, optional Gated DeltaNet layers) on 4-8 H100s, 1-2 nodes. Local sources were read only: Bridge checkout `external/Megatron-Bridge` at commit `f79fe71e` (2026-07-12), its Megatron-LM submodule at `d0b3b77549` (2026-06-04), and the Stage 2 configs under `configs/stage2/`.

## Q1. Why are the Stage 2 runs at only ~13-17% MFU (1.14B active, 128 experts, EP4, TP=PP=1, MBS2/GBS64, seq 4096)?

### Takeaway
The measured ~12.9% is "logical 6N" MFU. That metric omits attention-score FLOPs, which add about 30% at 4k for this geometry, so the full-model MFU is about 16-17%. The rest of the gap is structural to small fine-grained MoE. An NVIDIA Nsight profile of the winning run shows only about 45% of time in compute kernels, about 32% in exposed communication (mostly the DeepEP combine) and about 23% idle, with rank 0 idle about 35% of the time. Small expert GEMMs, many launches, dropless dynamic shapes and a very large vocabulary make it worse.

### Cited Findings
**What has already been measured locally** (`configs/stage2/qwen3_l33/results_one_node_otus_v1.json`, mock data, BF16, 1 node with 4 H100 SXM5 94GB, EP4, MBS2/GBS64, GA32)
- Baseline all-to-all dispatcher with permute fusion and grouped GEMM: 44.8k tok/s aggregate, 7.75% logical-6N MFU, 5852 ms per step.
- Adding router, operator and activation fusion: 52.2k tok/s, 9.02% MFU, +16.5%. Not promoted because the plateau-stability gate failed.
- Flex dispatcher with DeepEP (20 SMs) plus the fusions: 74.6k tok/s aggregate, about 18.6k tok/s/GPU, 12.89% MFU, 3516 ms per step. This is +66% over the control and +43% over fused all-to-all, and it is the current one-node winner.
  - `cuda_graph_impl=none`
  - `overlap_moe_expert_parallel_comm=false`
  - `delay_wgrad_compute=false`
- Nsight comparison (diagnostic only, not throughput evidence):

  | Run | Compute | Exposed comm | Idle | Notes |
  |---|---|---|---|---|
  | Baseline | 54.7% | 32.7% | 12.6% | 22.8 s of NCCL SendRecv |
  | DeepEP winner | 45.0% | 32.0% | 23.1% | DeepEP combine 18.4 s vs dispatch 5.3 s; rank 0 idle 35.1% vs 18.6-19.3% on other ranks |

- Rejected or failed optimizations:
  - `overlap_grad_reduce=true` failed before the first update: "a parameter whose gradient was None".
  - Two-node EP4/DP2 with MBS4/GA8 ran out of memory (OOM) at about 85-87 GiB in use.
  - FP8 blockwise is blocked because Transformer Engine needs a CUDA ≥12.9 PyTorch build and the stack is torch 2.11+cu126 (`configs/stage2/qwen3_l33/runtime_otus_h100_v1.json`). FP8 current scaling is "experimental_not_promoted".
- Two-node production profile: flex+DeepEP, `overlap_moe_expert_parallel_comm: true`, `hybrid_ep_ranks_per_nvlink_domain: 4`, and `NCCL_NET_GDR_LEVEL=LOC` (`configs/stage2/qwen3_l33/production_merlin_phase2_2node_69b_v1.json`).
- The final configs `qwen3_l33/final_training_20260911.json` and `deepseek_v3_mla_moe/final_training_20260911.json` carry only budget and launch settings (1 node, 4 H100). Their systems flags are inherited from the calibration/LR-selection bundles under `outputs/stage2_preparation_*`. Across Stage 2 configs, `cuda_graph_impl: "none"` appears about 109 times and `async_save: "false"` about 75 times (grep of `configs/stage2`).
- Qwen L33 geometry (`architecture_qwen3_moe_8p44b_a1p14b_v1.json`):

  | Parameter | Value |
  |---|---|
  | hidden | 1280 |
  | layers | 33 |
  | `moe_ffn_hidden_size` | 480 |
  | experts / top-k | 128 / 8 |
  | attention heads / KV groups | 20 / 4, kv_channels 128 |
  | vocab | 151,936, untied |
  | embedding params | 389M |
  | shared expert | none |

**General causes, from the NVIDIA Megatron-Core MoE report** ([arXiv 2603.07685](https://arxiv.org/html/2603.07685v2))
- GEMMs take about 70% of execution time in dense Llama-3 405B but under 50% in DeepSeek-V3 (MoE).
- Routing and permutation still cost about 9% of layer time after optimization.
- Fine-grained experts produce many small GEMMs that underuse the SMs.
- MoE launches more kernels per FLOP, and the host-side launch cost leaves the GPU idle between kernels.
- Dropless MoE has dynamic shapes that force host-device synchronizations.
- EP all-to-all can take 20-60% of training time before optimization: about 20% with EP64 inside an NVL72 domain, 40-60% across H100 nodes.
- Reserving 20 SMs for DeepEP costs about 20% of GEMM efficiency (same report).
- The Megatron-LM MoE README says "EP All-to-All can consume 30-40% of training time without optimization" (local `3rdparty/Megatron-LM/megatron/core/transformer/moe/README.md`, also on [GitHub](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/README.md)).

### Inferences
These are my own calculations and are not verified against measurements.
- **The MFU denominator understates useful work.**
  - 6N for 1.14B active ≈ 6.84 GFLOP/token.
  - Causal attention core ≈ 6·L·s·d_attn = 6·33·4096·2560 ≈ 2.1 GFLOP/token, so the total is ≈ 8.9 GFLOP/token.
  - At 18.6k tok/s/GPU that is ≈ 166 TFLOP/s, about 16.8% of the 989 TFLOP/s dense BF16 peak, versus 12.9% for logical 6N. This explains the "13-17%" spread.
  - Report both numbers. Bridge's "Model TFLOP/s/GPU" counts attention.
- **The LM head is a large fixed cost.**
  - Output layer = 151,936 × 1280 ≈ 194M params ≈ 17% of active FLOPs.
  - Cross-entropy over a 152k vocab at MBS2×4096 tokens materializes 8192×151,936 logits per microbatch, about 2.5 GB in BF16 and more in FP32.
  - Fused cross-entropy and possibly a smaller multilingual vocab matter more here than for 7B+ models.
- **Expert GEMMs are small.**
  - Per microbatch per GPU: 8192 tokens × top-8 = 65,536 routed assignments, spread over 32 local experts, so about 2,048 rows per expert.
  - The shapes are about [2048 × 1280] × [1280 × 960] for fc1 (gated) and [2048 × 480] × [480 × 1280] for fc2. That is roughly 2-5 GFLOP per GEMM, well below the size where H100 grouped GEMM reaches high efficiency.
  - Raising MBS, or keeping EP small, raises rows per expert.
- **GA32 with MBS2 means 32 forward-backward passes per optimizer step.** Per-microbatch CPU and launch overhead is therefore paid 32 times. Without CUDA graphs, at hidden 1280 the kernels are short enough that launch gaps are probably a large part of the 23% idle time.
- **Rank-0 idle (35% vs 19%) indicates rank-specific work or imbalance.** Candidates are logging, timers, data loading or MoE stats on rank 0, or routed-load imbalance (real data is not force-balanced, unlike NVIDIA's benchmarks). Check this first.
- **Comparison point.** NVIDIA's Qwen3-30B-A3B H100 FP8 result is 205 model TFLOP/s/GPU, about 20.7% of BF16 peak or about 10% of FP8 peak (Q3). So 16-17% full-model BF16 MFU at 1.1B active on 4 GPUs is not far off NVIDIA's own H100 fine-grained MoE numbers. Remaining headroom is probably 1.2-1.6×, not 3×.

### Gaps
- No public H100 MFU data for MoE models below 3B active.
- No published breakdown of the share of time spent in router, permute and LM head for hidden ≈1k models.

## Q2. Prioritized optimization checklist (flags, expected gains, caveats)

### Takeaway
The largest remaining levers are listed below in order of expected value. Grouped GEMM, permute/router fusion and flex+DeepEP are already enabled.

1. Find and fix the rank-0 idle and the cost of the DeepEP combine.
2. Use CUDA graphs for the attention, router and preprocess scopes, or for full MoE layers via a capacity-factor/paged-stash setup.
3. Overlap EP all-to-all across microbatches (`--overlap-moe-expert-parallel-comm --delay-wgrad-compute`).
4. Use fused cross-entropy (TE implementation) and manual GC.
5. Use larger MBS where memory allows, with selective recompute or offload instead of full recompute.
6. Use FP8 blockwise once the CUDA 12.9+ stack exists.
7. Use FP8 dispatch, latent MoE and other architecture-level reductions in communication volume.

### Cited Findings
**Megatron-LM's "general performance flags", which the README says to enable on almost all workloads** ([MoE README](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/README.md); local copy as of 2026-06):
- `--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend deepep` (or `hybridep`)
- `--moe-grouped-gemm --moe-router-fusion --moe-permute-fusion`
- `--cross-entropy-loss-fusion --cross-entropy-fusion-impl te`
- `--use-distributed-optimizer --overlap-param-gather --overlap-grad-reduce --tp-comm-overlap`
- `--manual-gc --manual-gc-interval 10` (the best-practice table gives 100)
- Environment variables: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and `NCCL_NVLS_ENABLE=0`.

**Bottleneck-to-fix table from the same README**

| Bottleneck | Fixes |
|---|---|
| CPU overhead (gaps between kernels in nsys) | `--manual-gc --manual-gc-interval 100`; `--cuda-graph-impl transformer_engine --cuda-graph-modules attn moe_router moe_preprocess`; larger MBS / smaller TP |
| Communication | `--overlap-grad-reduce`, `--overlap-param-gather`, `--overlap-moe-expert-parallel-comm --delay-wgrad-compute`, VPP for PP |
| Memory | `--recompute-granularity selective --recompute-modules ...` (low overhead); `--fine-grained-activation-offloading --offload-modules expert_fc1 moe_act ...` (medium); `--optimizer-cpu-offload` (medium) |
| Compute | fusions; `--fp8-format e4m3 --fp8-recipe blockwise` |

**Parallelism guidance** ([MoE README](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/README.md))
- Minimize model parallelism and maximize DP.
- Keep EP×TP inside NVLink.
- Prefer EP over TP for expert layers; "Mixtral 8x7B EP8×TP1 outperforms EP4×TP2".
- When EP = num_experts, local permutation is eliminated.
- Use CP only for sequences of 8k or more.
- MoE Parallel Folding decouples attention TP×CP×DP×PP from MoE ETP×EP×EDP×PP ([arXiv 2504.14960](https://arxiv.org/abs/2504.14960)). That paper reports 49.3% MFU for Mixtral 8x22B and 39.0% for Qwen2-57B-A14B on H100, scaling to 1,024 GPUs.

**EP A2A overlap** (`--overlap-moe-expert-parallel-comm --delay-wgrad-compute`, MCore v0.14+)
- It merges the forward and backward of adjacent microbatches to hide dispatch and combine ([MoE README](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/README.md)).
- Local code constraints (`megatron/core/transformer/transformer_config.py` around lines 2399-2440):
  - EP > 1; dispatcher must be `alltoall` or `flex`; bf16/fp16; torch ≥2.6.
  - No full recompute, no `recompute_method`, no `recompute_num_layers`, and `"moe"` not in `recompute_modules`.
  - `moe_shared_expert_overlap` must be off.
  - MTP must be absent or 1 layer; VPP is required if PP > 1.
  - The README also requires `CUDA_DEVICE_MAX_CONNECTIONS>1`.
- Measured effect: with DeepEP plus 1F1B overlap on DeepSeek-V3 H100, expert communication drops from 30-40% of iteration time to under 5% (93% overlap) ([arXiv 2603.07685](https://arxiv.org/html/2603.07685v2)).
- Stage 2 configs show 27 occurrences of `recompute_granularity: full`. Any profile with full recompute cannot use this overlap.

**DeepEP vs HybridEP on H100** (dispatch/combine latency in µs, [arXiv 2603.07685](https://arxiv.org/html/2603.07685v2))

| EP | HybridEP dispatch | All-to-all dispatch | HybridEP combine | All-to-all combine |
|---|---|---|---|---|
| 8 | 661 | 1265 | 624 | 1277 |
| 16 | 1485 | 5774 | 1688 | 5628 |

- HybridEP uses TMA/IBGDA and fewer SMs; communication SMs drop from 8-32 to 1-4 on NVLink systems (same report).
- HybridEP has been supported on H100 since MCore v0.15 (README "What's New").
- NVIDIA's H100 Qwen3-30B-A3B performance recipe uses `moe_flex_dispatcher_backend="hybridep"` with EP16 (local `scripts/performance/configs/qwen/qwen3_workload_base_configs.py`, `QWEN3_30B_A3B_PRETRAIN_CONFIG_H100_BF16_V1`).
- Config knobs: `moe_deepep_num_sms` (default 20) and `moe_hybridep_num_sms` (`transformer_config.py`).

**CUDA graphs**
- Implementations: `--cuda-graph-impl` = `local`, `transformer_engine` or `full_iteration`.
- Scopes / modules (`CudaGraphScope` in `megatron/core/transformer/enums.py`):
  - `attn`
  - `mlp` (dense only)
  - `moe` (drop-and-pad MoE only)
  - `moe_router`
  - `moe_preprocess` (requires `moe_router`)
  - `mamba`
  - `full_iteration`
- In dropless MoE without `--moe-expert-capacity-factor` and `--moe-pad-expert-input-to-capacity`, the MoE layers cannot be captured, but attention can (README).
- NVIDIA's H100 BF16 Qwen3-30B-A3B recipe uses `cuda_graph_impl="transformer_engine"`, `cuda_graph_scope=["moe_router","moe_preprocess"]`; its GB200 recipe adds `"attn"` (local perf configs).
- Partial CUDA graphs gave a 10% end-to-end speedup on DeepSeek-V3 (GB200) for about 7 GB extra memory. Without PP the graph count is L×2 ([arXiv 2603.07685](https://arxiv.org/html/2603.07685v2)).
- **Paged stash** (newer):
  - Flags: `moe_paged_stash`, `moe_paged_stash_page_size=64`, `moe_paged_stash_buffer_size_factor_cuda=1.10`.
  - Requires `moe_expert_rank_capacity_factor`, a per-rank capacity where tokens over budget are dropped. Not compatible with `cpu_offloading` or with offloading `expert_fc1`/`moe_act` (`transformer_config.py` around lines 876 and 1140-1160, 1683-1695).
  - It is meant for static-shape, graphable MoE. Memory drops from O(layers × worst_case) to O(worst_case + actual) ([arXiv 2603.07685](https://arxiv.org/html/2603.07685v2)).
  - No measured speedup has been published.
  - It breaks the "zero routed-token drops" health gate unless the capacity is set high enough.
- Expert token alignment for FP8 and CUDA graphs is 128 tokens per expert. The FP8 routing-map padding flag is `--moe-router-padding-for-fp8` ([arXiv 2603.07685](https://arxiv.org/html/2603.07685v2), README).

**FP8 on Hopper**
- Recommended recipe: `--fp8-format e4m3 --fp8-recipe blockwise --fp8-param-gather --moe-router-padding-for-fp8` (README).
- Expected gain is about 10-25% end-to-end for large MoE ([arXiv 2603.07685](https://arxiv.org/html/2603.07685v2)).
- FP8 also halves the EP dispatch volume (README).
- Keep the router, embeddings, LM head and optimizer in higher precision. `--moe-router-dtype fp32` is recommended (README and report).
- Locally blocked by the cu126 PyTorch build (`runtime_otus_h100_v1.json`).

**Memory techniques** ([arXiv 2603.07685](https://arxiv.org/html/2603.07685v2))
- Fine-grained recompute of `mla_up_proj`, `layernorm` and `moe_act` saved 42.4 GB on DeepSeek-V3 with under 5% compute overhead.
- Recomputing SDPA costs about 18% extra compute, so disable core-attention recompute first.
- Memory-efficient permutation saved about 26 GB.
- The precision-aware optimizer (`--use-precision-aware-optimizer`, BF16 moments) halves optimizer-state memory.
- Activation offloading:
  - Qwen3-235B: enabled a TP2→TP1 change for +15% throughput.
  - DeepSeek-V3: −1.6% throughput for −10.7% memory.
- Valid `offload_modules`: `attn_norm`, `qkv_linear`, `core_attn`, `attn_proj`, `mlp_norm`, `expert_fc1`, `moe_act` (local `transformer_config.py`).

**Shared expert overlap**
- `--moe-shared-expert-overlap` overlaps shared-expert compute with dispatch (README). It is mutually exclusive with `overlap_moe_expert_parallel_comm` (local config assertions).

**DP communication**
- `--overlap-grad-reduce`, `--overlap-param-gather`, and BF16 grad reduce via `grad_reduce_in_fp32=False`; NVIDIA Qwen3 perf recipes set this (local `qwen3_llm_pretrain.py:set_qwen3_common_configs`).
- `--fp8-param-gather` halves the param all-gather (README).

### Inferences
Prioritized checklist for Stage 2-class models (1 node, EP4, DP1; 2 nodes, EP4×DP2). The speedups are my estimates, not measurements.

1. **Profile rank 0 vs other ranks (0 cost).**
   - Rank 0 is idle 35% vs 19% elsewhere.
   - Check: per-step MoE stats/logging (`moe_per_layer_logging`, `log_interval`, timers level), tensorboard writes, rank-0 data loading, and token-load imbalance (inspect `tokens_per_expert` per rank).
   - Possible gain is 5-15% if the cause is host-side work on rank 0 (unverified).
2. **Add TE CUDA graphs for router and preprocess, then add attn.**
   - Flags: `cuda_graph_impl="transformer_engine"`, `cuda_graph_scope=["attn","moe_router","moe_preprocess"]`, `cuda_graph_warmup_steps≈3`.
   - This mirrors the NVIDIA H100/GB200 Qwen3-30B-A3B recipes.
   - Expect about 5-10% at hidden 1280, where launch overhead dominates. NVIDIA's measured figure is 10% on DSV3 GB200.
   - Caveats: needs `te_rng_tracker`. The attn scope costs memory, and the local graph-capture memory budget is about 16 GiB of headroom. Six Stage 2 configs already try `transformer_engine` with scope `attn`, so check their outcomes in the ledgers.
3. **Enable EP A2A overlap (`overlap_moe_expert_parallel_comm=true`, `delay_wgrad_compute=true`) on one node.**
   - The 32% exposed communication is the biggest bucket, and NVIDIA reports 93% hiding on DSV3.
   - At EP4 over NVLink the absolute communication is small, but the DeepEP combine (18.4 s) is exposed. Expect 10-25%.
   - Caveats: forbids full recompute and shared-expert overlap. Memory rises because two microbatches are in flight. Combining with CUDA graphs may need a recent MCore.
4. **Try HybridEP vs DeepEP and tune SM counts.**
   - Try `moe_flex_dispatcher_backend="hybridep"`. Sweep `moe_deepep_num_sms` / `moe_hybridep_num_sms` over 8/16/24.
   - Fewer communication SMs means more SMs for GEMM (DeepEP with 20 SMs costs about 20% GEMM efficiency).
   - For two-node runs, HybridEP's advantage over all-to-all grows with EP (Q2 table).
5. **Turn on `cross_entropy_loss_fusion=True` with `cross_entropy_fusion_impl="te"`.**
   - The vocab is 152k and the LM head is about 17% of FLOPs.
   - Expect a few percent of throughput plus several GB of memory, which can be spent on a larger MBS. 12 Stage 2/src occurrences currently have `cross_entropy_loss_fusion=False`.
6. **Use `manual_gc=True, manual_gc_interval=10-100`.** This removes Python GC jitter, about 1-5%. Also set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
7. **Raise MBS to 4 if memory allows (keeping GBS fixed means GA16).**
   - This doubles rows per expert GEMM and halves per-microbatch overhead.
   - Free memory via selective recompute (`recompute_granularity="selective"`, `recompute_modules=["layernorm","moe_act"]`), `fine_grained_activation_offloading` of `expert_fc1`/`moe_act`, and the precision-aware optimizer.
   - Avoid full recompute, which costs about 33% compute and blocks EP overlap.
8. **Re-evaluate EP size.**
   - 8.4B total parameters fit on one H100 with distributed-optimizer sharding across DP4: BF16 weights plus grads about 34 GB, FP32 master plus Adam about 100 GB sharded /4, about 25 GB.
   - EP1/DP4 removes the all-to-all entirely but keeps 128 small local experts per GPU, and that memory estimate is tight.
   - EP2/DP2 is a middle option.
   - NVIDIA guidance is to minimize model parallelism.
   - This is the most important experiment for one-node runs (unverified; requires a memory check with `--fake-init-process-group`).
9. **Fix `overlap_grad_reduce` for DP>1.**
   - The "gradient None" failure usually means a parameter that never gets a gradient, such as an unused or frozen weight or an expert bias. Find it and either exclude it or set `requires_grad=False`.
   - Then enable `overlap_grad_reduce`/`overlap_param_gather` with `use_distributed_optimizer` for the 2-node runs.
10. **FP8 blockwise.** Rebuild the stack on cu129+ PyTorch with TE. Expect about 10-25% at large scale, probably less at hidden 1280, where GEMMs are latency-bound.
11. **Architecture-level options.** Use latent MoE (Q4), a smaller vocab, or fewer, larger experts if the scientific design allows.

### Gaps
- No public per-flag ablation for models around 1B active. All NVIDIA numbers are for 30B+ models.
- The interaction of CUDA graphs with `overlap_moe_expert_parallel_comm` in the pinned MCore version was not verified.
- Whether `moe_paged_stash` plus full-layer MoE graphs works with flex/DeepEP on H100 was not verified.

## Q3. NVIDIA's published MoE performance numbers on H100

### Takeaway
NVIDIA's own H100 MoE numbers are 158-368 model TFLOP/s/GPU, about 16-37% of BF16 dense peak. Nemotron-3-Nano reaches 323 TF/s with FP8. Small-active models (A3B) reach about 205-323 TF/s with FP8 at 8-16 GPUs, so even NVIDIA's best H100 fine-grained MoE runs are around 20-33% of BF16 peak.

### Cited Findings
**Megatron Bridge performance summary** (26.04 NeMo container; local `docs/performance-summary.md`, [online](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/docs/performance-summary.md)). All MoE benchmarks force-balance tokens and are dropless.

| Model | GPUs | Precision | GBS / MBS | Seq | Parallelism | Tokens/s/GPU | Model TFLOP/s/GPU |
|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | 16 H100 | FP8 | 1024 / 1 | 4096 | TP1 PP1 EP16 | 8,901 | 205 |
| Nemotron-3-Nano | 16 H100 | FP8 | 1024 / 1 | 8192 | EP8 | 14,507 | 323 |
| GPT-OSS-120B | 64 H100 | BF16 | 1280 / 1 | 4096 | PP4 EP8 | 5,810 | 158 |
| Qwen3-235B-A22B | 256 H100 | FP8 | — | — | TP2 PP8 VP4 EP32 | 1,686 | 250 |

- For comparison, Qwen3-30B-A3B on 8× B200 with MXFP8 reaches 26,859 tok/s/GPU (618 TF/s).

**H100 recipe detail** (local `scripts/performance/configs/qwen/`)
- `QWEN3_30B_A3B_PRETRAIN_CONFIG_H100_BF16_V1`:
  - 16 GPUs, GBS 1024, EP16
  - `moe_a2a_overlap=False`
  - `cuda_graph_impl="transformer_engine"`, `cuda_graph_scope=["moe_router","moe_preprocess"]`
  - `moe_flex_dispatcher_backend="hybridep"`, flex dispatcher
- Common settings: `bias_activation_fusion=True`, no recompute, `moe_router_fusion=True`, `grad_reduce_in_fp32=False`, `moe_router_force_load_balancing=True`.

**Megatron-Core report Table 11** ([arXiv 2603.07685](https://arxiv.org/html/2603.07685v2))

| Model | GPUs | Precision | Model TF/s/GPU | Tokens/s/GPU |
|---|---|---|---|---|
| DeepSeek-V3 | 1,024 H100 | FP8-blockwise | 368 | 1,412 |
| Qwen3-235B | 256 H100 | BF16 | 320 | 2,132 |
| DeepSeek-V3 | GB300 | MXFP8 | 1,233 | — |

**MoE Parallel Folding** ([arXiv 2504.14960](https://arxiv.org/abs/2504.14960)): 49.3% MFU for Mixtral 8x22B and 39.0% for Qwen2-57B-A14B on H100. These are coarse-grained, large-hidden models.

### Inferences
- Against a 989 TF/s H100 BF16 dense peak:
  - Qwen3-30B-A3B FP8: 205 TF/s ≈ 20.7%
  - Nemotron-3-Nano FP8: 323 TF/s ≈ 32.7%
  - GPT-OSS BF16: 158 TF/s ≈ 16%
  - Qwen3-235B BF16: 320 TF/s ≈ 32%
- The Stage 2 full-model ≈16.8% BF16 at 1.14B active is in the same range. A realistic target is about 22-28% full-model MFU (about 25-30k tok/s/GPU), not the 40-50% of coarse MoE.
- These benchmarks force-balance routing, so real routing loses more.

### Gaps
- No published H100 numbers for MoE models with under 3B active or under 2k hidden.
- The 26.04 table has no H100 BF16 Qwen3-30B-A3B row, although a BF16 recipe exists.

## Q4. Latent MoE (Nemotron 3 Super) efficiency

### Takeaway
LatentMoE projects tokens from d to ℓ before routing and expert compute. That reduces all-to-all volume and per-expert weight size by about d/ℓ (about 4× for Super, 4096→1024). NVIDIA reinvests the savings in more experts and higher top-k. No isolated training-throughput ablation is published.

### Cited Findings
- Tokens are projected d→ℓ for routing and expert computation. This cuts routed-parameter loads and all-to-all traffic by d/ℓ, "typically about 4×". Total experts and top-k are increased by the same factor ([Nemotron 3 white paper / arXiv 2512.20856](https://arxiv.org/html/2512.20856v1)).
- Super uses d=4096 → ℓ=1024, with all-to-all routing traffic about 4× lower than standard MoE. NVIDIA recommends EP over TP for it ([NVIDIA Nemotron 3 Super deployment guide](https://docs.nvidia.com/nemotron/0.1.0/usage-cookbook/Nemotron-3-Super/AdvancedDeploymentGuide/README.html)).
- The Megatron-Core report states all-to-all volume and per-expert weights shrink by α=d/ℓ via `--moe-latent-size`. It gives no specific measured savings ([arXiv 2603.07685](https://arxiv.org/html/2603.07685v2)).
- The Nemotron 3 Super paper is [arXiv 2604.12374](https://arxiv.org/pdf/2604.12374). Its exact efficiency measurements could not be extracted.
- Local Megatron: `moe_latent_size: Optional[int]` ("Latent projection dimension for MoE"). Stage 2 configs contain `moe_latent_size: 384` (6 occurrences; `configs/stage2/nemotron3_super_l35`).

### Inferences
- For a hidden 1280 model with ℓ=384 (α≈3.3), DeepEP dispatch and combine bytes fall by about 3.3×. The combine is the measured bottleneck locally, so this is directly relevant.
- Expert GEMMs, however, get even smaller (K=384), which hurts GEMM efficiency. The d↔ℓ projections add two dense GEMMs per layer.
- At EP4 within NVLink, the net throughput gain is unclear (unverified). At 2 nodes with EP across InfiniBand it should help more.

### Gaps
- No published tokens/s ablation of latent vs standard MoE at equal active parameters, for any scale.

## Q5. Gated DeltaNet vs attention throughput at 4k in Megatron

### Takeaway
Megatron-Core's `GatedDeltaNet` (`megatron/core/ssm/gated_delta_net.py`) depends on the FLA Triton kernels `chunk_gated_delta_rule` and `causal_conv1d`. At 4k, attention's quadratic cost is small, so hybrid GDN layers are a modeling choice, not a training-throughput win. I found no reliable published 4k tokens/s comparison.

### Cited Findings
- The local Megatron GDN imports `fla.ops.gated_delta_rule.chunk_gated_delta_rule`, `fla.modules.convolution.causal_conv1d` and `fla.modules.l2norm`, and raises an error if `flash-linear-attention` is not installed (`gated_delta_net.py` lines 43-54, 105-107). GDN has CUDA-graph scope `mamba` for hybrid layers (`enums.py`).
- The Gated DeltaNet paper ([arXiv 2412.06464](https://arxiv.org/abs/2412.06464)) reports training-throughput comparisons with Transformer++ and Mamba2. I could not extract the figures (PDF parsing failed).
- AMD Primus logs about 183k tok/s/GPU for a pure 300M GDN on MI300X at seq 2048 ([AMD Primus GDN guide](https://rocm.docs.amd.com/projects/primus/en/latest/04-technical-guides/hybrid-models/gdn-guide.html)). This is a different hardware stack, with no matched attention baseline.
- The share of FLOPs in SDPA is only 10-15% at short sequences, versus 69% at 64k. cuDNN SDPA on Hopper at 4k reaches 553 TF/s forward and 422 TF/s backward ([arXiv 2603.07685](https://arxiv.org/html/2603.07685v2)).

### Inferences
- At 4k, the Stage 2 attention core is about 23% of FLOPs (Q1 estimate), and cuDNN/FA3 runs it at 40-55% of peak, so attention is not the bottleneck.
- Replacing 75% of attention layers with GDN would save at most about 15% of FLOPs. FLA Triton kernels usually reach lower utilization than FA3, so the expected net gain at 4k is about zero or negative (unverified).
- Hybrid GDN matters for long-context and inference efficiency, not 4k pretraining throughput. If used, capture the GDN and Mamba layers in CUDA graphs.

### Gaps
- No primary 4k H100 tokens/s data for GDN vs FA3 in Megatron.
- I could not extract the Gated DeltaNet paper's throughput figure.

## Q6. Data pipeline, checkpointing, profiling

### Takeaway
At about 19k tok/s/GPU, the data pipeline is rarely the bottleneck once the index is built. Index building is paid at startup (the local budget allows 600 s). Use async `torch_dist` checkpoints. Profile with nsys over a few steps, using per-rank comparison and NVTX ranges.

### Cited Findings
- Stage 2 configs budget `initial_index_build_allowance_seconds: 600` (`final_training_20260911.json`). About 75 configs set `async_save: "false"` (grep).
- Megatron-Core supports packed sequences. NVIDIA cites 40-60% lower memory and 1.5-2× throughput versus padding in RL with variable lengths ([arXiv 2603.07685](https://arxiv.org/html/2603.07685v2)). Pretraining with fixed-length concatenated documents has no padding to remove.
- The README profiling workflow is: find a feasible mapping, possibly with `--fake-init-process-group` on one GPU, then profile and classify the bottleneck as memory, communication, CPU or compute. CPU overhead appears in Nsight Systems as gaps between GPU kernels ([MoE README](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/README.md)).
- The local Nsight campaign found that profiling one 2-node run was invalid because the report failed to generate. Nsight timing is "diagnostic only" (`results_one_node_otus_v1.json`).

### Inferences
**Checkpointing**
- With `async_save=True` and `ckpt_format="torch_dist"`, save stalls drop to the time needed to copy state to host. For an 8.4B model with FP32 optimizer state (about 100+ GB per node), a synchronous save can take minutes.
- At a save every few thousand steps (`segment_max_updates` 6000-7000), the overhead is already small, so expect under 1% savings. It matters more for frequent saves.

**Profiling workflow**
1. Bridge `profiling` config, or Megatron `--profile --profile-step-start/end --profile-ranks 0 1 2 3`, under `nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi`. Capture 2-3 steps after warmup on all ranks.
2. Look at per-rank gaps, DeepEP combine waits, and the CPU timeline for Python GC, logging and dataloader.
3. Use `--timing-log-level 2` timers for the forward-backward, optimizer and grad-sync split.
4. The PyTorch profiler is useful for kernel-level op attribution, but its overhead is higher.

**Data pipeline**
- Keep `num_workers≥2` and pinned memory.
- Pre-build the GPT dataset indices once, cache them and reuse them across segments (the cost is paid at startup).

### Gaps
- No measured local async-checkpoint overhead.
- Exact Bridge field names for nsys integration were not verified in this pass.
