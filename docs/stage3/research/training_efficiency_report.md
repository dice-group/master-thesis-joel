# Fix BF16 overlap before buying FP8

**The biggest wins per GPU-hour come from experimental design and BF16 overlap work, not lower precision.** Stage 2's ~13% logical-6N MFU is **~16.8% counting attention**, already within NVIDIA's own H100 fine-grained MoE range (16-33% of BF16 peak), so headroom is **~1.2-1.6x** (~25-30k tok/s/GPU at 1.14B active). It sits in exposed communication (32% of step time, mostly DeepEP combine) and idle time (23%; rank 0 at 35%). **FP8 is a no for ablations**: blocked locally (cu126 torch), ~0-20% at hidden ~1.3k, and its 0.1-0.25% loss gap matches ablation near-ties. **Engram tables need custom code**: Megatron has no sharded sparse embedding, and a plain 2D `nn.Parameter` gets replicated in the DDP grad buffer and silently orthogonalised by Muon. Design levers: WSD trunk + (1-sqrt) cooldown branches, 3-point LR brackets, paired seeds, per-language BPB bootstrapped over documents. **V** = verified (local measurement, code, or primary source); **E** = estimate.

## Twelve levers ranked by expected gain per engineering hour

Already on (V): grouped GEMM + permute/router fusion + flex+DeepEP gave **+66%** over the all-to-all control (`configs/stage2/qwen3_l33/results_one_node_otus_v1.json`).

| # | Technique | Expected gain | Megatron/Bridge config | Caveat | V/E |
|---|---|---|---|---|---|
| 1 | Find the cause of rank-0 idle (35% vs 19% on other ranks) | 5-15% | nsys on all ranks; then lower `log_interval`, timers level, `moe_per_layer_logging`; inspect `tokens_per_expert` per rank | Cause unknown | Idle V; gain E |
| 2 | EP all-to-all overlap across microbatches | 10-25% (NVIDIA hides 93% of EP comm on DSV3 ([MCore MoE](https://arxiv.org/html/2603.07685v2))) | `overlap_moe_expert_parallel_comm=True`, `delay_wgrad_compute=True`, `CUDA_DEVICE_MAX_CONNECTIONS>1` | No full recompute (27 Stage 2 configs), no shared-expert overlap; more memory | E |
| 3 | Partial CUDA graphs | 5-10% (10% on DSV3 GB200, V) | `cuda_graph_impl="transformer_engine"`, `cuda_graph_scope=["attn","moe_router","moe_preprocess"]` (the NVIDIA H100 Qwen3-30B recipe omits `attn`); `mamba` scope for GDN | Dropless MoE not capturable; ~7 GB; interaction with #2 unverified | E |
| 4 | Replace full recompute with selective recompute, then raise MBS | Removes ~33% recompute FLOPs; doubles rows per expert | `recompute_granularity="selective"`, `recompute_modules=["layernorm","moe_act"]`; `fine_grained_activation_offloading` for `expert_fc1`/`moe_act` | 2-node MBS4 OOMed (V) | E |
| 5 | HybridEP vs DeepEP, plus comm-SM sweep | DeepEP's 20 SMs cost ~20% GEMM efficiency ([MCore MoE](https://arxiv.org/html/2603.07685v2)) | `moe_flex_dispatcher_backend="hybridep"`; `moe_deepep_num_sms` / `moe_hybridep_num_sms` ∈ {8,16,24} | No HybridEP-vs-DeepEP data at EP4 | E |
| 6 | Fused TE cross-entropy | A few % plus GBs of memory (152k vocab, LM head ≈17% of FLOPs) | `cross_entropy_loss_fusion=True`, `cross_entropy_fusion_impl="te"` | Currently `False` in 12 places | E |
| 7 | GC and allocator settings | 1-5% | `manual_gc=True, manual_gc_interval=100`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | — | E |
| 8 | BF16 Adam moments | ~50% less optimizer memory, ~0 overhead | `use_precision_aware_optimizer=True`, `exp_avg_dtype=exp_avg_sq_dtype=bf16`, FP32 master | Muon compatibility not verified | V ([MCore MoE §4.1.6](https://arxiv.org/html/2603.07685v1)) |
| 9 | Revisit EP choice | Unknown; can remove the all-to-all entirely | At a ~300M-active proxy, try EP1/DP4 and EP2/DP2 vs EP4 (memory check with `--fake-init-process-group`) | EP1 gives 4× fewer rows/expert | E |
| 10 | Fix `overlap_grad_reduce` for DP>1 | Hides DP reduction on 2-node runs | `overlap_grad_reduce`, `overlap_param_gather`, `grad_reduce_in_fp32=False` | Fails: a param gets no gradient | Failure V; fix E |
| 11 | Latent MoE | All-to-all bytes ÷ d/ℓ (≈3.3× for 1280→384) | `moe_latent_size=384` | Smaller expert GEMMs; no published throughput ablation | Volume V ([Nemotron 3](https://arxiv.org/html/2512.20856v1)); net E |
| 12 | Async checkpoints | <1% at current save cadence; more with large tables | `async_save=True`, `ckpt_format="torch_dist"` | `false` in ~75 configs | E |

Gated DeltaNet is **not a throughput lever at 4k** (attention ≈23% of FLOPs; FLA kernels below FA3), net ~0 or negative (E): ablate it for modelling only. Report 6N and attention-inclusive MFU; count table params as zero FLOPs.

## FP8 verdict: blocked now, low payoff later

| Question | Answer |
|---|---|
| Runs on H100? | The `tensorwise`, `blockwise` and `delayed` recipes do. MXFP8 and NVFP4 are Blackwell-only (V, `transformer_config.py`). |
| Runs locally? | **No.** Blockwise needs a CUDA ≥12.9 torch build and the stack is torch 2.11+cu126. Current scaling is marked "experimental_not_promoted" (V, `runtime_otus_h100_v1.json`). |
| Speedup at our shapes | **0-20% end to end (E).** Expert GEMMs (M≈512-2048, K≈1280-1536, N≈960-1024) sit at ~220-280 FLOP/B, at or below the BF16 ridge of ~295, so FP8 mostly saves bytes. torchao measures speedup <1 at small shapes ([torchao](https://docs.pytorch.org/ao/stable/workflows/training.html)). NVIDIA reports 10-25% only for large MoE ([MCore MoE](https://arxiv.org/html/2603.07685v1)). |
| Quality risk | Relative loss gap of 0.1-0.25% ([DeepSeek-V3](https://arxiv.org/html/2412.19437v2), [Ling 2.0](https://arxiv.org/pdf/2510.22115), [Nemotron-H](https://arxiv.org/html/2504.03624v4)). That is ≈0.003-0.006 nats, comparable to ablation near-ties. FP8 also narrows the stable LR region ([2405.18710](https://arxiv.org/pdf/2405.18710)). |
| Muon + FP8 | Unvalidated. One preprint reports NaN within ~100 steps ([2604.15416](https://arxiv.org/pdf/2604.15416)). The local Muon has no FP8 code paths (V). |
| GDN and tables | Only the GDN projections can run in FP8; the recurrence cannot (V, `gated_delta_net.py`). Tables are gather-bound, so FP8 gives nothing there. |

**Verdict:** run every arm in **identical BF16** with BF16 Adam moments. Revisit FP8 only for a final long run, and adopt it only if a TE `GroupedLinear` microbenchmark on our shapes, a 1-node A/B (**≥15%**), and a paired 5-10B-token run on two finalists (ranking preserved, gap ≤0.25%) all pass. Recipe then: `fp8="e4m3"`, `fp8_recipe="blockwise"`, `first_last_layers_bf16` (1/1; 2/2 hybrids), `moe_router_padding_for_quantization=True`, `moe_router_dtype="fp32"`, no `fp8_param_gather` under Muon.

## Engram tables need a custom sharded op, not an nn.Parameter

Reference (V, [Engram](https://arxiv.org/html/2601.07372)): 2/3-gram suffixes, 8 hash heads, prime-sized tables at layers ~2 and ~L/2, sigmoid gate, zero-init causal conv; row-sharded with all-to-all; tables on **Adam, 5× LR, WD 0**, backbone on Muon. Its "<3% overhead" is an *inference* number; the only measured *training* overhead is **-4.6% to -8.3%** on A100 ([Over-Encoding](https://arxiv.org/html/2501.16975)).

| Component | Exists locally? | Build |
|---|---|---|
| Hashing | No; demo hashes on CPU in NumPy ([demo](https://raw.githubusercontent.com/deepseek-ai/Engram/main/engram_demo_v1.py)) | Dataloader or GPU int64 hash on the full sequence (handles CP, EOD reset). Primes coprime with and far from multiples of V ([LongCat](https://arxiv.org/html/2601.21204)); per-script namespaces; no lowercasing/NFKC where case or diacritics matter |
| Sharded lookup | **No** | Custom `autograd.Function`: unique → bucket by owner → all-to-all → gather → all-to-all back; backward segment-sum (hot 2-grams) → reverse all-to-all → owner-side update. Launch on a side stream at forward start (indices depend only on tokens) |
| Fused sparse optimizer | No (FBGEMM external) | Option A: table outside Megatron DDP, updated by [FBGEMM TBE](https://docs.pytorch.org/FBGEMM/fbgemm_gpu/python-api/tbe_ops_training.html) fused backward+Adam/row-wise Adagrad, or Triton sparse Adam. Option B prototype: `allreduce=False` expert path, expert-DP size 1 (untested) |
| Module | ModuleSpec system exists | Custom gate + conv submodule in the orchestration repo, with no edit to `3rdparty/` |
| Optimizer routing | **Yes:** `ParamKey`/`ParamGroupOverride`, `is_embedding_or_output_parameter`, `muon_scalar_optimizer='adam'` (V) | Override `*engram*table*` → `{optimizer: adam, max_lr: 5·lr, wd_mult: 0}`. Dense W_K, W_V stay on Muon; conv and norms go to Adam |
| Checkpoint | `ShardedTensor.from_rank_offsets` and async strategies exist (V) | Custom `sharded_state_dict` for weights and optimizer state |
| Width-muP | Yes, width-only (`use_mup`, `mup_base_hidden_size`) (V) | Tables keep a constant LR (embedding-like). Test that hypothesis with a 3-point bracket |

**Muon pitfalls (V code; E consequence):** (1) Muon sends a param to Adam only if non-2D or flagged, so an unflagged table **is silently Newton-Schulz-orthogonalised**; (2) the flag also enrols it in `decoupled_lr`; (3) dense Adam moves untouched rows via momentum and WD shrinks them, lazy Adam does not: record the choice; (4) decide whether the table grad norm enters global clipping.

**Memory budget** (E; W = GPUs holding shards):

| Scheme | B/param | 1B table | 5B table |
|---|---|---|---|
| Megatron default (replicated BF16 + grad; dist-opt shards only the 12 B of optimizer state) | 6 rep. + 12/W | 6 GB + 12/W per GPU | 30 GB + 60/W per GPU ✗ |
| Row-sharded, FP32 master + Adam | 14-16 | 4 GB/GPU on 4 | 18-20 GB/GPU on 4 |
| Row-sharded, BF16 weights + BF16 m,v + stochastic rounding | 6 | 1.5 GB/GPU on 4 | 7.5 GB/GPU on 4 |
| Row-sharded, BF16 + row-wise Adagrad | ~2 | 0.5 GB/GPU | 2.5 GB/GPU |

At ~300M active, **0.5-2B tables fit in HBM with FP32 Adam**; no offload. Size by Engram's U-curve optimum (20-25% of sparse budget), LongCat's ≤50% cap, and its finding that 280M-active models lose beyond total/active ≈30 ([LongCat](https://arxiv.org/html/2601.21204)).

## Ablation protocol: one trunk, three brackets, paired seeds

| Element | Rule | Source |
|---|---|---|
| HP transfer | Width-muP on; depth fixed per family (no CompleteP in Megatron). Re-bracket LR per arm when expert count/granularity is ablated: transfer is disputed ([2508.09752](https://arxiv.org/abs/2508.09752) vs [2601.20205](https://arxiv.org/abs/2601.20205)) | V |
| LR search | {0.5, 1, 2}× transferred LR instead of 7 rates, scored **after cooldown** (post-decay optima up to 4× larger ([OpenEuroLLM](https://arxiv.org/html/2608.28308v2))); extend on an edge | V; 2.3× saving E |
| Schedule | `lr_decay_style="WSD"`, `lr_wsd_decay_style="minus_sqrt"`; one trunk per variant, 2-3 branches (25/50/100%); 20% cooldown at ~2k updates, 5% only for long runs ([Hägele](https://arxiv.org/html/2405.18392v3)); rank only cooled checkpoints | V |
| Proxy validity | Single small scale gets ~80% of data decisions ([DataDecide](https://arxiv.org/abs/2504.11393v1)), but MoE/memory gains grow with compute ([Ling EL](https://arxiv.org/abs/2507.17702)): use **~100/300/700M-active rungs, ≥20 tokens/active param**, report compute-equivalent gain C_dense(L)/C_variant | V; ladder E |
| Noise | Seed std ≈ **0.0027 nats** at 50M (up to 3× at high LR), eval std ≈ 0.0006 ([OpenEuroLLM](https://arxiv.org/html/2608.28308v2)). Same data order and eval set; 2 seeds on baseline/finalists; more when \|Δ\| < 3σ_diff | V |
| Metrics | Per-language BPB on fixed held-out docs, bootstrapped over docs; per-tier macro + worst tier; likelihood-form tasks screened for monotonicity/SNR ([FineTasks](https://huggingfacefw-blogpost-fine-tasks.hf.space/), [Signal & Noise](https://allenai.org/blog/signal-noise)); report total/active/embedding/memory params separately | V |
| Controls | Identical precision, tokenizer, data and token count across arms. Log per-language n-gram hit and collision rates | — |
| Stop / promote | Drop an arm if its gain is below 1.0 by more than 2σ on two rungs. Promote if the gain is above 1.0 by more than 2σ and does not shrink with scale | E |

**Budget split (E):** 5% systems/microbenchmarks, 15% LR brackets, 55% ladders (4-6 arms × 3 rungs × 1-2 seeds × 2-3 branches), 25% close-call reserve. Cap branches: they were 78.6% of OpenEuroLLM's compute.

## First two weeks

| Day | Step | Exit criterion |
|---|---|---|
| 1-2 | nsys all ranks of the Stage 2 winner; fix rank-0 idle; add attention-inclusive MFU | Rank-0 idle within ±5% of others |
| 2-4 | One-at-a-time A/B of #2, #3, #5, #6, #7 on the K200 ~300M-active proxy | Keep changes ≥3% that pass the loss gate; target ≥1.2× |
| 4-5 | EP1/2/4 check on proxy; fix `overlap_grad_reduce` | EP chosen; DP overlap on 2 nodes |
| 5-8 | Engram v0: hashing, `ShardedHashedEmbedding` (Option A, Triton sparse Adam first, TBE later), ModuleSpec, ParamKey override, sharded checkpoint | Grads match dense reference; Muon never sees table; restore at different W |
| 8-9 | Engram benchmark at 0.5/1/2B tables: step-time overhead, all-to-all time, lookup bandwidth (target >1.5 TB/s), HBM use | Overhead ≤8% (E) |
| 9-11 | Muon vs AdamW sanity check plus a 3-point LR bracket for the baseline and for the table group (×{1,5,10}) with 20% cooldowns | LR centred; table multiplier chosen |
| 11-14 | Rung-1 (~100M) pilots for experts {128, 256}, latent on/off, memory {0, 20%}, with 2 seeds on the baseline | σ estimated; ladder budget frozen |

## Conclusion

The campaign's dominant costs are not FLOP problems: exposed EP communication and host idle outweigh GEMM precision at hidden ~1.3k, and stable-phase LR sweeps plus single-seed, single-scale comparisons waste more GPU-hours than any kernel saves. The Engram table is the one place naive Megatron usage fails outright, so the sharded sparse op is on the critical path for every memory ablation. Measure, don't assume: HybridEP vs DeepEP at EP4, latent MoE's net throughput at small hidden, and whether Engram gains need a token threshold at proxy scale (the ladder detects this).
